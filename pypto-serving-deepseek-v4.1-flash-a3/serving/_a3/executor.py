# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared worker executor using one native resident Prefill/Decode session."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

from serving._support.executor import ModelExecutor

from .bindings import A3Bindings
from .config import A3Config
from .source import KernelSource
from .cache import CachePlan
from .runner import A3Runner
from .session import NativeSession


class DeepSeekV41A3Executor(ModelExecutor):
    def __init__(self, kv_cache_manager=None, *, platform="a2a3", device_ids=(), pypto_build_dir=None,
                 graph_dir=None, slab_rows=128):
        super().__init__(kv_cache_manager)
        if platform != "a2a3":
            raise ValueError("A3 W8A8 executor requires the a2a3 platform")
        if len(device_ids) != 16 or len(set(device_ids)) != 16:
            raise ValueError("A3 executor requires one allocated 16-rank DP4/TP4/EP16 world")
        self.source = KernelSource.resolve()
        self.bindings = A3Bindings(self.source)
        self.device_ids = tuple(device_ids)
        self.runners = {}
        self.closed = False
        self.build_dir = Path(pypto_build_dir) if pypto_build_dir else Path(tempfile.mkdtemp(prefix="a3-serving-"))
        # Graph artifacts may be reused across restarts: an explicit argument
        # or the A3_GRAPH_DIR environment variable both work.
        env_graph_dir = os.environ.get("A3_GRAPH_DIR")
        self.graph_dir = Path(graph_dir) if graph_dir else (Path(env_graph_dir) if env_graph_dir else None)
        self.slab_rows = int(os.environ.get("A3_PREFILL_MOE_SLAB_ROWS", slab_rows))

    @property
    def supports_device_embedding(self):
        return True

    @property
    def requires_restart(self):
        return self.closed or any(runner.failed for runner in self.runners.values())

    @property
    def max_prefill_requests_per_partition(self):
        return 32

    @property
    def max_prefill_tokens_per_partition(self):
        return self.source.network_capacity()

    def register_model(self, model_id, record):
        if self.closed or model_id in self.runners:
            raise ValueError("A3 executor is closed or model already registered")
        extra = record.runtime_model.extra
        if extra.get("family") != "deepseek_v41_a3":
            raise ValueError("A3 executor and loaded checkpoint/source pairing differ")
        config = A3Config.from_source(self.source, max_num_seqs=record.runtime.max_batch_size,
                             max_context=record.runtime.max_seq_len,
                             step_tokens=record.runtime.max_num_batched_tokens * max(record.runtime.kv_cache_groups[0].num_partitions, 1),
                             chunk_tokens=record.runtime.max_prefill_tokens_per_request,
                             active_dp=record.runtime.kv_cache_groups[0].num_partitions)
        self.bindings.require_generation()
        # Cache plan derives from the model's own native cache templates
        # (host.prepare_resident_inputs with zero tokens), not the retired
        # prefill_prepare.checkpoint_cache byte-arena ABI.
        host = self.source.module("host")
        weights_checkpoint = self.source.module("weights").Checkpoint(extra["model_dir"])
        from models.deepseek_v4_1_flash_a3.weights import ResidentWeights
        from models.deepseek_v4_1_flash_a3.engram import HostEngram
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(weights_checkpoint.root / "tokenizer.json"))
        resident = ResidentWeights(weights_checkpoint)
        engram = HostEngram(weights_checkpoint, tokenizer)
        templates = host.prepare_resident_inputs(
            resident, [], 16, max_seq_len=config.max_context, engram=engram, request_id=0,
            request_slots=config.slots_per_dp,
            window_chunk_capacity=self.source.config.PREFILL_MAX_TOKENS)
        cache_state = {name: templates[name] for name in (
            "window_cache", "window_scales", "compressed_cache", "compressed_scales",
            "index_cache", "index_scales", "state_cache")}
        plan = CachePlan.from_native_templates(self.source, cache_state, config)
        if tuple(record.runtime.kv_cache_groups) != plan.groups:
            raise ValueError("Worker cache ownership differs from scheduler group geometry")
        session = NativeSession(self.source, extra["model_dir"], self.device_ids,
                                self.build_dir / model_id, config, record.config.vocab_size, plan,
                                graph_dir=self.graph_dir, cache_dir=self.build_dir / "graphs",
                                chunk_tokens=config.chunk_tokens, slab_rows=self.slab_rows)
        self.runners[model_id] = A3Runner(self.source, config, plan, session, record.config.vocab_size)
        return plan.groups[0].num_blocks

    def cache_group_sizes(self, model_id):
        return {group.name: group.num_blocks for group in self.runners[model_id].cache_plan.groups}

    def _runner(self, model):
        if self.closed:
            raise RuntimeError("A3 executor is closed")
        if model.config.model_id not in self.runners:
            raise RuntimeError("A3 model has no registered resident session")
        return self.runners[model.config.model_id]

    def run_prefill(self, model, batch):
        return self._runner(model).run(batch, "prefill")

    def run_decode(self, model, batch):
        return self._runner(model).run(batch, "decode")

    def release_finished_requests(self, request_ids):
        first_error = None
        for runner in self.runners.values():
            try:
                runner.release_finished_requests(request_ids)
            except Exception as error:
                first_error = first_error or error
        if first_error:
            raise first_error

    def close(self):
        first_error = None
        for runner in self.runners.values():
            try:
                runner.close()
            except Exception as error:
                first_error = first_error or error
        if first_error:
            raise first_error
        self.runners.clear()
        self.closed = True