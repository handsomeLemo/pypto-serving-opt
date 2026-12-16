# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A3 configuration validation on the shared offline and HTTP CLI route."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from serving._support.parallel import ParallelConfig

from .bindings import A3Bindings
from .config import A3Config
from .source import KernelSource

logger = logging.getLogger(__name__)


def add_cli_arguments(parser):
    parser.add_argument("--a3-active-dp-partitions", type=int, default=None,
        help="A3: route to the first N native DP partitions; all 16 EP ranks still execute. "
             "Default: all native DP partitions. This does not change TP or native topology.")
    parser.add_argument("--prefill-moe-slab-rows", type=int, choices=(64, 128, 256, 512, 1024, 2048),
        default=None,
        help="A3: MoE slab rows for the compiled Prefill artifact (default 128). "
             "A cached graph directory compiled with another slab size is rejected; start "
             "without it (or a fresh one) so the graphs recompile. A3_PREFILL_MOE_SLAB_ROWS, "
             "when set in the worker environment, still takes precedence over this flag.")
    parser.add_argument("--a3-prefill-policy", type=str,
        choices=("legacy", "mixed_sjf", "grouped"),
        default="legacy",
        help="A3: prefill admission policy. legacy keeps FIFO admission order; "
             "mixed_sjf reorders the waiting queue short-first (with aging); "
             "grouped additionally runs the batch-level DP placement planner "
             "(short/long DP soft grouping) on top of the short-first order.")


def validate_options(args, devices, source):
    if args.platform != "a2a3":
        raise ValueError("Eco-Tech A3 W8A8 requires --platform a2a3")
    C = source.config
    topology = source.supported_topology()
    if (args.data_parallel_size, args.tensor_parallel_size, args.expert_parallel_size) != (
            topology["dp"], topology["tp"], topology["ep"]):
        raise ValueError("Selected A3 resident network requires the model's 16-rank DP/TP/EP topology")
    if not args.enable_chunked_prefill:
        raise ValueError("A3 requires --enable-chunked-prefill for bounded native dispatches")
    if args.enable_prefix_caching:
        raise ValueError("A3 prefix caching is unsupported; use --no-enable-prefix-caching")
    if getattr(args, "speculative_config", None) or getattr(args, "num_speculative_tokens", None):
        raise ValueError("A3 speculative decoding, MTP and DSpark are unsupported")
    if getattr(args, "pd_role", None):
        raise ValueError("A3 disaggregated Prefill/Decode is unsupported")
    if args.dtype != "bfloat16" or args.kv_cache_dtype not in ("auto", "bfloat16"):
        raise ValueError("A3 W8A8 compute requires BF16 activations/KV; weights retain checkpoint INT8")
    if args.block_size != C.BLOCK_SIZE:
        raise ValueError(f"A3 requires its native --block-size {C.BLOCK_SIZE}")
    config = A3Config.from_source(
        source, max_num_seqs=args.max_num_seqs, max_context=args.max_model_len,
        step_tokens=args.max_num_batched_tokens * max(args.data_parallel_size, 1),
        chunk_tokens=args.long_prefill_token_threshold,
        active_dp=getattr(args, "a3_active_dp_partitions", None))
    config.rank_map(devices)
    parallel = ParallelConfig(data_parallel_size=config.dp, tensor_parallel_size=config.tp,
                              expert_parallel_size=config.ep, enable_expert_parallel=True,
                              placement_mode="overlapped", devices=devices,
                              data_parallel_routing=args.data_parallel_routing or "least_pending_tokens")
    return config, parallel


def build_engine_config(args, model_dir, raw, devices):
    source = KernelSource.resolve()
    config, parallel = validate_options(args, devices, source)
    logger.warning(config.capacity_log())
    A3Bindings(source).require_generation()
    from serving._support.config_types import RuntimeConfig
    from serving._support.cli_main import _build_profile_config
    from serving.engine.async_engine import EngineConfig
    from .cache import CachePlan

    # Cache plan from the model's native cache templates, matching the executor.
    host = source.module("host")
    model_weights = source.module("weights")
    checkpoint = model_weights.Checkpoint(model_dir)
    resident = model_weights.ResidentWeights(checkpoint)
    from models.deepseek_v4_1_flash_a3.engram import HostEngram
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(checkpoint.root / "tokenizer.json"))
    engram = HostEngram(checkpoint, tokenizer)
    templates = host.prepare_resident_inputs(
        resident, [], 16, max_seq_len=config.max_context, engram=engram, request_id=0,
        request_slots=config.slots_per_dp,
        window_chunk_capacity=source.config.PREFILL_MAX_TOKENS)
    cache_state = {name: templates[name] for name in (
        "window_cache", "window_scales", "compressed_cache", "compressed_scales",
        "index_cache", "index_scales", "state_cache")}
    plan = CachePlan.from_native_templates(source, cache_state, config)
    slab_rows = getattr(args, "prefill_moe_slab_rows", None)
    if slab_rows is not None and slab_rows != 128:
        logger.warning("A3 Prefill MoE slab rows override: %d (default 128); the Prefill graph "
                       "must be compiled or recompiled with this size", slab_rows)
    executor_kwargs = {"slab_rows": slab_rows} if slab_rows is not None else {}
    runtime = RuntimeConfig(page_size=args.block_size, max_batch_size=config.max_num_seqs,
        max_seq_len=config.max_context, device="cpu", kv_dtype="bfloat16", weight_dtype="bfloat16",
        max_num_batched_tokens=config.step_tokens, max_prefill_tokens_per_request=config.chunk_tokens,
        requires_homogeneous_prefill_decode=True, supports_async_scheduling=True, kv_cache_groups=plan.groups)
    return EngineConfig(model_id=args.served_model_name or Path(model_dir).name, model_dir=model_dir,
        worker_shutdown_timeout=180.0,
        platform="a2a3", device_id=devices[0], device_ids=tuple(devices), parallel_config=parallel,
        executor_cls="PyptoDeepSeekV41A3Executor", runtime_config=runtime,
        profile_config=_build_profile_config(args), max_num_running_reqs=config.max_num_seqs,
        max_num_waiting_reqs=getattr(args, "max_num_waiting_reqs", None),
        max_num_scheduled_tokens=config.step_tokens, long_prefill_token_threshold=config.chunk_tokens,
        executor_kwargs=executor_kwargs,
        enable_prefix_cache=False, async_scheduling=_async_scheduling_from_env(), enable_chunk_prefill=args.enable_chunked_prefill,
        prefill_policy=getattr(args, "a3_prefill_policy", "legacy"),
        idle_batch_wait_seconds=float(os.environ.get("A3_IDLE_BATCH_WAIT_SECONDS", "0.100")))


def _async_scheduling_from_env() -> bool:
    """Async scheduling gate (A3_ASYNC_SCHEDULING=1, default off).

    The engine pipeline (depth-2 in-flight steps) is contract-safe on A3: the
    worker loop is FIFO single-result and the resident image is only touched
    inside one step's execution. Default remains off until benchmarked.
    """
    return os.environ.get("A3_ASYNC_SCHEDULING", "0") == "1"