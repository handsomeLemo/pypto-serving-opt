# Copyright (c) PyPTO Contributors.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Service-owned resident session over the model's packed generation graphs.

Model is the source of truth: the session is a thin shell over the model's own
``PackedSession`` (``models/deepseek_v4_1_flash_a3/packed.py``), which natively
drives multi-request packed prefill/decode waves — staging, per-rank uploads,
token counts and per-owner logits readback are all model code, untouched by
serving. The session only:

* opens the resident graph pair via ``generation.open_resident_graphs``
  (old-model ABI: ``prefill_slab_rows`` + ``request_slots``, no ``packed_inputs``);
* binds a ``RequestLedger`` for scheduler-owned page/state accounting;
* exposes ``execute(phase, contract, payloads, handles)`` → ``(N, vocab)``
  CPU float logits, one row per wave request in contract order;
* records per-wave evidence (dispatch receipts + HBM samples).
"""

from __future__ import annotations

from dataclasses import asdict
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace

import torch
from concurrent.futures import ThreadPoolExecutor

from .source import integration_identity
from .telemetry import HBMSampler
from .weights import A3Checkpoint

logger = logging.getLogger(__name__)


class NativeSession:
    """Run both serving phases over the model's packed session."""

    def __init__(self, source, checkpoint, devices, directory, config, vocabulary, cache_plan,
                 *, graph_dir=None, cache_dir=None, chunk_tokens=None, slab_rows=128):
        self.source, self.config, self.vocabulary = source, config, vocabulary
        self.cache_plan = cache_plan
        self.devices = tuple(devices)
        self.checkpoint_dir = str(Path(checkpoint).resolve())
        self.ledger = self.graphs = self.session = self.hbm = None
        self._logit_host = None
        self._decode_page_rows: dict[str, tuple] = {}
        self._graph_ctx = None
        self._packed_prefill = False
        self.closed, self.calls, self.predecessor = False, 0, None
        self.receipts = []
        self._model_handles = {}
        # Session 层三小项 (default off):
        #   DSV41_PREFILL_BUFFER_REUSE=1 — P3: persistent padded_embedding image.
        self._prefill_buffer_reuse = os.environ.get("DSV41_PREFILL_BUFFER_REUSE", "0") == "1"
        self._embedding_buffer = None
        base = Path(directory)
        base.mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix="session-", dir=base))
        self.receipt_path = self.directory / "serving-dispatches.jsonl"
        logger.warning("A3 service evidence directory: %s", self.directory)

        C = source.config
        self.model_config = C
        self._tp = config.tp
        self._dp = config.dp
        # Model topology must be bound before importing graph modules.
        source.topology.configure(config.tp, config.dp, config.ep, checkpoint=self.checkpoint_dir)
        self._model = dict(
            generation=source.module("generation"),
            replay=source.module("replay"),
            host=source.module("host"),
            utils=source.module("utils"),
        )
        self.identity = A3Checkpoint(checkpoint, source).identity()
        manifest = dict(kernel=source.audit(), integration=integration_identity(), checkpoint=self.identity,
            config=asdict(config), ranks=config.rank_map(devices),
            versions={name: version(name) for name in ("torch", "pypto", "transformers", "safetensors", "tokenizers")},
            environment={name: os.environ.get(name) for name in (
                "PYPTO_A3_STATE_DIR", "HCCL_HOST_SOCKET_PORT_RANGE", "HCCL_NPU_SOCKET_PORT_RANGE",
                "PTO2_RING_HEAP", "PTO2_RING_TASK_WINDOW", "PTO2_RING_DEP_POOL")})
        self._write("run-manifest.json", manifest)
        try:
            self.hbm = HBMSampler(devices, self.directory)
            self._open_graphs(graph_dir, cache_dir, chunk_tokens, slab_rows)
        except BaseException:
            try:
                self.close()
            except Exception:
                logger.exception("A3 init cleanup failed")
            raise

    # -- graph lifecycle --------------------------------------------------

    def _open_graphs(self, graph_dir, cache_dir, chunk_tokens, slab_rows):
        generation = self._model["generation"]
        checkpoint = A3Checkpoint(self.checkpoint_dir, self.source).checkpoint
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(Path(self.checkpoint_dir) / "tokenizer.json"))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        self.tokenizer = tokenizer
        config = self.config
        C = self.model_config
        # Prefill capacity: aligned to 16 rows, bounded by the model constant.
        chunk = chunk_tokens or config.chunk_tokens
        prefill_capacity = (min(chunk, C.PREFILL_MAX_TOKENS) + 15) // 16 * 16
        self._options_capacity = prefill_capacity
        # Decode capacity: every scheduled DP group may contribute one row per
        # request slot; the graph pads per-group rows to the DP token budget.
        decode_capacity = C.DECODE_INPUT_MAX_TOKENS
        # Graph artifacts: reuse a validated graph_dir or compile fresh, using
        # the model's own driver entry (model is the source of truth).
        from models.deepseek_v4_1_flash_a3.driver import compile_generation_graphs, load_manifest
        if graph_dir is None:
            root = Path(cache_dir) if cache_dir else (
                Path(os.environ.get("PYPTO_SERVING_CACHE_DIR",
                    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
                    / "pypto-deepseek-v41-a3")))
            root.mkdir(parents=True, exist_ok=True)
            graph_dir = Path(tempfile.mkdtemp(prefix="graphs-", dir=root))
            logger.warning("A3_RESERVING_GRAPHS %s", graph_dir)
            compile_generation_graphs(
                graph_dir / "prefill", graph_dir / "decode",
                devices=",".join(map(str, self.devices)),
                context=config.max_context, prefill_capacity=prefill_capacity,
                prefill_slab_rows=slab_rows, decode_capacity=decode_capacity,
                request_slots=config.slots_per_dp, checkpoint=self.checkpoint_dir)
        else:
            graph_dir = Path(graph_dir)
            prefill_manifest = graph_dir / "prefill" / "a3_manifest.json"
            decode_manifest = graph_dir / "decode" / "a3_manifest.json"
            if not (prefill_manifest.is_file() and decode_manifest.is_file()):
                # Explicit cache directory without complete artifacts:
                # compile into it so later restarts find a complete cache.
                logger.warning("A3_GRAPH_DIR %s incomplete; compiling artifacts into it", graph_dir)
                graph_dir.mkdir(parents=True, exist_ok=True)
                staging = Path(tempfile.mkdtemp(prefix="graphs-", dir=graph_dir))
                compile_generation_graphs(
                    staging / "prefill", staging / "decode",
                    devices=",".join(map(str, self.devices)),
                    context=config.max_context, prefill_capacity=prefill_capacity,
                    prefill_slab_rows=slab_rows, decode_capacity=decode_capacity,
                    request_slots=config.slots_per_dp, checkpoint=self.checkpoint_dir)
                for phase in ("prefill", "decode"):
                    dst = graph_dir / phase
                    if dst.exists():
                        shutil.rmtree(dst)
                    (staging / phase).rename(dst)
                staging.rmdir()
        prefill_dir, decode_dir = Path(graph_dir) / "prefill", Path(graph_dir) / "decode"
        prefill = load_manifest(prefill_dir, mode="prefill", capacity=prefill_capacity,
                                request_slots=config.slots_per_dp)
        decode = load_manifest(decode_dir, mode="decode", capacity=decode_capacity,
                               request_slots=config.slots_per_dp)
        if prefill["history_capacity"] != config.max_context or decode["history_capacity"] != config.max_context:
            raise ValueError("Both graphs must match the configured A3 context")
        self.window_chunk_capacity = prefill["window_chunk_capacity"]
        options = SimpleNamespace(
            runtime_dir=prefill_dir, decode_runtime_dir=decode_dir, profile_all_steps=None,
            capacity=prefill_capacity, decode_capacity=decode_capacity,
            context_capacity=config.max_context, max_new_tokens=1,
            window_chunk_capacity=self.window_chunk_capacity,
        )
        # Old-model ABI: single-DP prefill image layout (2 images per prefill
        # input: 1 idle template + 1 active input). Multi-request packing
        # within a DP is handled by the model's PackedSession natively.
        # Packed per-DP image layout: one prefill collective advances every
        # active DP group (mainline, 12-09). Single-image layout retired;
        # requires the packed prefill artifact (per-DP images prefill_<name>[1 + dp]).
        self._packed_prefill = True
        logger.warning(
            "A3_PACKED_PREFILL enabled: packed per-DP prefill dispatch "
            "(requires the packed per-DP prefill artifact)")
        from models.deepseek_v4_1_flash_a3.engram import HostEngram
        from models.deepseek_v4_1_flash_a3.weights import Checkpoint as ModelCheckpoint, ResidentWeights
        weights = ResidentWeights(checkpoint)
        # The model's HostEngram is a plain host-side object; tables stream from
        # checkpoint files on demand. No shared-memory host storage wrapper.
        self.engram = HostEngram(checkpoint, tokenizer)
        self.host = None
        memory = SimpleNamespace(phase="prepare", sample=lambda: None)
        report = {}
        from models.deepseek_v4_1_flash_a3.packed import open_packed_session
        self._graph_ctx = open_packed_session(
            options, list(self.devices), weights, self.engram, memory, report,
            request_slots=config.slots_per_dp,
        )
        self.session = self._graph_ctx.__enter__()
        self.graphs = self.session.graphs
        self._graph_memory = memory
        self._graph_report = report
        self._write("resource-initialization.json", dict(
            graph_dir=str(graph_dir), request_slots=config.slots_per_dp,
            prefill_capacity=prefill_capacity, decode_capacity=decode_capacity,
            initialization_seconds=report.get("initialization_seconds"),
            resident_weights_shared=report.get("resident_weights_shared"),
            resident_caches_shared=report.get("resident_caches_shared")))

    # -- evidence ---------------------------------------------------------

    def _write(self, name, value):
        (self.directory / name).write_text(json.dumps(value, indent=2, default=str) + "\n")

    def bind_ledger(self, ledger):
        self.ledger = ledger

    def _record(self, receipt):
        receipt.update(unix_seconds=time.time(), hbm=self.hbm.summary(),
            peak_per_dp=list(self.ledger.peak_per_dp),
            live_per_dp=[sum(state.handle.dp == dp for state in self.ledger.requests.values())
                         for dp in range(self.config.dp)])
        self.receipts[:] = [receipt]
        # Release runs on the FIFO device lane (single recorder); jsonl lines
        # are written whole by construction.
        with self.receipt_path.open("a") as stream:
            stream.write(json.dumps(receipt, default=str) + "\n")

    # -- packed session (model-native driver) -----------------------------

    @property
    def packed_session(self):
        """The model's PackedSession bound to the resident graph pair."""
        return self.session

    # -- wave execution ---------------------------------------------------

    def _wave_groups(self, input_contract, handles):
        """Group a wave's handles by DP partition; only one DP may own rows per call."""
        config = self.config
        by_dp = {}
        for handle in handles:
            by_dp.setdefault(handle.dp, []).append(handle)
        return by_dp

    def _prefill_wave(self, input_contract, handles, wave_tokens):
        """Execute one Prefill collective under the model protocol."""
        return self._prefill_wave_packed(input_contract, handles, wave_tokens)


    def _prefill_wave_packed(self, input_contract, handles, wave_tokens):
        """Execute one Prefill collective over the packed per-DP image layout.

        Every active DP group stages its own capacity window into its dedicated
        prefill image (``prefill_<name>[1 + dp]``); idle groups keep the idle
        template. One run() advances all active groups (JH dea3676 protocol),
        so a step's prefills execute in parallel instead of serially. The
        prefill program reads its row counts from the staged inputs
        (query_start_loc/logit_rows); the shared counts tensors belong to the
        decode program, which resets them on every decode wave.
        """
        logger.warning("A3_STAGE prefill_wave_packed enter tokens=%s", wave_tokens)
        graphs = self.graphs
        runtime = graphs.runtime
        ranks = graphs.ranks
        host_io = graphs.host_io
        weights = graphs.weights
        C = self.model_config
        config = self.config
        index = 0  # prefill program
        engines = {engine["dp_rank"]: engine for engine in input_contract["DP_engines"]}
        active = sorted(dp for dp, group in engines.items() if group["active"])
        if not active:
            raise ValueError("Packed prefill wave has no active DP group")
        handles_by_dp = {}
        for handle in handles:
            handles_by_dp.setdefault(handle.dp, []).append(handle)
        if set(handles_by_dp) != set(active):
            raise ValueError("Packed prefill handles and active DP groups disagree")
        capacity = self._prefill_capacity
        constants = self._constants()
        per_dp = {}
        for dp in active:
            requests = sorted(engines[dp]["requests"], key=lambda request: request["request_slot"])
            dp_handles = sorted(handles_by_dp[dp], key=lambda handle: handle.slot)
            by_slot = {handle.slot: handle for handle in dp_handles}
            if [request["request_slot"] for request in requests] != [handle.slot for handle in dp_handles]:
                raise ValueError("Packed prefill requests and handles disagree within a DP group")
            dp_handles = [by_slot[request["request_slot"]] for request in requests]
            total = sum(len(request["token_ids"]) for request in requests)
            if total > capacity:
                raise ValueError(f"DP {dp} prefill tokens {total} exceed the packed graph capacity {capacity}")
            logger.warning("A3_STAGE packed_metadata dp=%d tokens=%d", dp, total)
            ids = torch.tensor([token for request in requests for token in request["token_ids"]],
                               dtype=torch.int64)
            values = self._packed_prefill_metadata(requests, dp_handles, capacity)
            # Embedding is a full-capacity image in the model protocol (host.py pads
            # it); pad this DP's rows so the shared prefill buffer copies cleanly.
            embedding = weights.lookup_rows(ids)
            if self._prefill_buffer_reuse:
                padded_embedding = self._padded_embedding_buffer(
                    capacity, embedding.shape[1], embedding.dtype)
                padded_embedding[:total] = embedding
            else:
                padded_embedding = torch.zeros((capacity, embedding.shape[1]), dtype=embedding.dtype)
                padded_embedding[:total] = embedding
            values["embedding"] = padded_embedding
            values["engram_lookup"] = self._engram_packed(requests, dp_handles)
            image = 1 + dp
            fields = {}
            for name, value in values.items():
                if name not in ranks[0][dp * config.tp] or name in constants:
                    continue
                buffers = host_io.get("prefill_" + name)
                if buffers is not None:
                    buffers[image].copy_(value)
                    fields[name] = buffers[image]
                else:
                    fields[name] = value
            per_dp[dp] = (fields, total)
        upload_bytes = sum(value.numel() * value.element_size()
                           for fields, _ in per_dp.values() for value in fields.values())
        logger.warning("A3_WAVE_UPLOAD_BEGIN phase=prefill packed dps=%s bytes=%d", active, upload_bytes)
        upload_started = time.perf_counter()
        pool = ThreadPoolExecutor(max_workers=8)
        try:
            futures = []
            for rank in range(16):
                group = rank // config.tp
                if group in per_dp:
                    fields, _ = per_dp[group]
                    futures.append(pool.submit(
                        lambda rank=rank, fields=fields: [runtime.copy_to(
                            ranks[index][rank][name].data_ptr, value.data_ptr(),
                            value.numel() * value.element_size(), worker_id=rank)
                            for name, value in fields.items()]))
                elif idle_inputs is not None:
                    template = idle_inputs[0]
                    idle_fields = {name: template[name] for name in template
                                   if name in ranks[index][rank] and name not in constants}
                    skip_payload = group not in dirty
                    payload = {name: value for name, value in idle_fields.items()
                               if not (skip_payload and name in ("embedding", "engram_lookup"))}
                    futures.append(pool.submit(
                        lambda rank=rank, payload=payload: [runtime.copy_to(
                            ranks[index][rank][name].data_ptr, value.data_ptr(),
                            value.numel() * value.element_size(), worker_id=rank)
                            for name, value in payload.items()]))
            for future in futures:
                future.result()
        finally:
            pool.shutdown(wait=True)
        logger.warning("A3_WAVE_UPLOAD_DONE phase=prefill packed seconds=%.2f", time.perf_counter() - upload_started)
        host_io["prefill_dirty_groups"] = tuple(active)
        for tensor in self._counts().values():
            tensor.zero_()
        packed_tokens = sum(total for _, total in per_dp.values())
        logger.warning("A3_WAVE_GRAPH_BEGIN phase=prefill packed dps=%s tokens=%d", active, packed_tokens)
        self._run_program(index)
        logger.warning("A3_WAVE_GRAPH_DONE phase=prefill packed seconds=%.2f", time.perf_counter() - upload_started)
        # The graph writes output row r = hidden_states[logit_row_indices[r]]
        # (entries < 0 zero the row), so each DP's requests occupy that owner's
        # output rows 0..n-1 in slot order; concatenate in DP-major order to
        # match the input contract row order.
        parts = []
        for dp in active:
            fields, total = per_dp[dp]
            owner = dp * config.tp
            rows = torch.arange(len(engines[dp]["requests"]), dtype=torch.int64)
            parts.append(self._collect_logits(owner, rows, index=0))
        return torch.cat(parts, dim=0)

    # -- session 层三小项 ----------------------------------------------

    def _padded_embedding_buffer(self, capacity, hidden, dtype):
        """P3: persistent padded-embedding image (DSV41_PREFILL_BUFFER_REUSE=1)."""
        buf = self._embedding_buffer
        if buf is None or buf.shape != (capacity, hidden) or buf.dtype != dtype:
            buf = torch.zeros((capacity, hidden), dtype=dtype)
            self._embedding_buffer = buf
        return buf

    def _constants(self):
        graphs = self.graphs
        cache_names = set(self._model["utils"].DECODE_CACHE_NAMES.values())
        return set(graphs.weights.tensor_layouts) | cache_names | {"freqs_cos", "freqs_sin"}

    def _counts(self):
        """The graph's inherited shared host tensors for per-rank token counts."""
        arguments = self.graphs.arguments
        return {name: arguments[1][name] for name in ("moe_num_tokens", "attention_num_tokens")}

    def _run_program(self, index):
        graphs = self.graphs
        program_args = [graphs.arguments[index][name] for name in graphs.names[index]]
        self._graph_memory.phase = "decode" if index else "prefill"
        graphs.runtime.run(graphs.programs[index], *program_args, config=graphs.config)

    def _stage_token(self, weights, engram, handle, state, owner, row, lookup_row):
        """Fill one request's live decode row, adapting the model's stage_token.

        The model's DecodeInputs.stage_token fills request row 0 of BOTH active
        images (the owner rank reads image 2, same-DP peers read image 1);
        serving fills its slot row with this request's committed position and
        Engram lookup instead of the image-local zero request index. Cache
        addresses come from the ledger's allocated page tables via the model's
        own window_metadata/paged_slots helpers — never from slot arithmetic.
        """
        utils = self._model["utils"]
        decode_inputs = self.graphs.decode_inputs
        # Packed layout: only this request's DP group has its own two active
        # images (owner reads 2+2*dp, TP peers read 1+2*dp).
        active_images = decode_inputs.active_fields(handle.dp)
        position = len(state.history) - 1
        token = state.history[-1]
        ids = torch.tensor([token], dtype=torch.int64)
        pos = torch.tensor([position], dtype=torch.int32)
        zero = torch.zeros(1, dtype=torch.int32)
        state_pages = self.ledger.requests[handle.request_id].pages
        # This request's own 1-row page tables (logical page order).
        # Cached on the session per request: state_pages is immutable during
        # decode (admit/extend_pages write-once), so rebuild the int32 rows only
        # when the page tuple changes, not every step.
        cached = self._decode_page_rows.get(handle.request_id)
        if cached is None:
            cached = self._decode_page_rows[handle.request_id] = (
                torch.tensor(state_pages["a3_window_swa"], dtype=torch.int32).reshape(1, -1),
                torch.tensor(state_pages["a3_compressed_kv"], dtype=torch.int32).reshape(1, -1),
            )
        window_row, c2a_row = cached
        slot, window, _ = utils.window_metadata(pos, zero, window_row)
        c1a_slot = utils.paged_slots(pos, zero, window_row)
        # publish_only_complete=True: odd positions publish -1, matching the
        # model's pair-wise compressed-row protocol.
        compressed_slot = utils.paged_slots(pos, zero, c2a_row,
                                            self.model_config.BLOCK_SIZE, 2, True)
        state_page = state_pages["a3_compressor_state"][0]
        embedding = weights.lookup_rows(ids)
        for fields in active_images:
            fields["x_hc"][row].copy_(embedding[0])
            fields["engram_lookup"][:, row].copy_(lookup_row)
            fields["position_ids"][row].copy_(pos[0])
            fields["window_slots"][row].copy_(slot[0])
            fields["window_indices"][row].copy_(window[0])
            fields["c1a_compressed_slots"][row].copy_(c1a_slot[0])
            fields["c2a_compressed_slots"][row].copy_(compressed_slot[0])
            fields["token_to_req_indices"][row] = row
            end = row + 1
            fields["query_start_loc"][row + 1] = end
            fields["query_start_loc"][end + 1:] = end
            fields["logit_row_indices"][row] = row
            fields["state_block_table"][row, 0] = state_page

    # -- helpers ----------------------------------------------------------

    def _collect_logits(self, owner, request_rows, *, index=0):
        """Copy the owner rank's full [16, vocab] logit image back and select rows.

        Both graphs write logits output row r = hidden_states[logit_row_indices[r]]
        (a -1 entry zeroes its row), so a wave's requests occupy output rows
        0..n-1 (prefill's logit_rows list per-request last-token rows; decode's
        logit_row_indices[row] = row). The model's own host_io["logits"] is a
        (max_new_tokens, vocab) per-step buffer — too small for the 16-row
        image — so the session keeps its own full-size host buffer.
        """
        graphs = self.graphs
        runtime, ranks = graphs.runtime, graphs.ranks
        if self._logit_host is None:
            self._logit_host = torch.empty((16, self.vocabulary), dtype=torch.float32)
        logit_buffer = self._logit_host
        n = len(request_rows)
        runtime.copy_from(logit_buffer.data_ptr(), ranks[index][owner]["logits"].data_ptr,
                          n * self.vocabulary * logit_buffer.element_size(), worker_id=owner)
        logger.warning("A3_LOGITS_COPY_DONE index=%d", index)
        logits = logit_buffer[:n]
        if os.environ.get("A3_CHECK_LOGITS", "1") == "1" and not torch.isfinite(logits).all():
            raise FloatingPointError("A3 wave produced nonfinite logits")
        return logits.contiguous()
    
    def _decode_wave(self, input_contract, handles):
        """Execute one Decode step for one DP group using the model's decode path."""
        graphs = self.graphs
        runtime = graphs.runtime
        ranks, names, arguments = graphs.ranks, graphs.names, graphs.arguments
        host_io = graphs.host_io
        decode_inputs = graphs.decode_inputs
        weights, engram = graphs.weights, graphs.engram
        C = self.model_config
        config = self.config
        index = 1  # decode program
        by_dp = {}
        for handle in handles:
            by_dp.setdefault(handle.dp, []).append(handle)
        if len(by_dp) != 1:
            raise ValueError(f"A3 decode program executes one DP group per call; got {sorted(by_dp)}")
        owner_dp = next(iter(by_dp))
        owner = owner_dp * config.tp
        handles = sorted(handles, key=lambda h: h.slot)
        states = [self.ledger.requests[h.request_id] for h in handles]
        # Engram lookup rows: one per request, at its committed position.
        # ENGRAM_K lives in the model's engram/weights modules, not config.
        engram_k = int(self.engram.primes.shape[1]) * C.FLASH.engram_head_dim
        lookup = torch.zeros((len(C.FLASH.engram_layer_ids), C.MAX_BATCH_PER_DP, engram_k),
                             dtype=torch.bfloat16)
        for row, (handle, state) in enumerate(zip(handles, states)):
            engram_rows = engram.lookup([state.history[-1]], 1, len(state.history) - 1,
                                        request_id=self._engram_request_id(handle))
            lookup[:, row, :] = engram_rows[:, 0, :]
        # Stage every request row into the decode input image (slot-major).
        for row, (handle, state) in enumerate(zip(handles, states)):
            self._stage_token(weights, engram, handle, state, owner, row, lookup[:, row, :])
        uploads = ThreadPoolExecutor(max_workers=16)
        try:
            futures = [uploads.submit(decode_inputs.upload, runtime, rank, owner)
                       for rank in range(16) if rank // config.tp != owner_dp]
            for rank in range(owner, owner + config.tp):
                decode_inputs.upload(runtime, rank, owner)
            for future in futures:
                future.result()
        finally:
            uploads.shutdown(wait=True)
        counts = self._counts()
        for name, tensor in counts.items():
            tensor.zero_()
            tensor[owner:owner + config.tp] = len(handles)
        logger.warning("A3_WAVE_GRAPH_BEGIN phase=decode rows=%d", len(handles))
        decode_started = time.perf_counter()
        self._run_program(index)
        logger.warning("A3_WAVE_GRAPH_DONE phase=decode seconds=%.2f", time.perf_counter() - decode_started)
        return self._collect_logits(owner, slice(0, len(handles)), index=1)

    # -- helpers ----------------------------------------------------------

    def _engram_request_id(self, handle):
        # Model Engram history is keyed by request identity in the serving path.
        return handle.request_id

    def _engram_packed(self, requests, handles):
        """One packed Engram lookup image for the wave's requests."""
        engram = self.engram
        M = self.model_config.FLASH
        layers = len(M.engram_layer_ids)
        capacity = self._prefill_capacity
        width = engram.primes.shape[1] * M.engram_head_dim
        # Old-model ABI: HostEngram.lookup only (no lookup_into). Allocate the
        # full-capacity buffer, then copy each request's rows into the slice.
        result = torch.zeros((layers, capacity, width), dtype=torch.bfloat16)
        offset = 0
        for request, handle in zip(requests, handles, strict=True):
            tokens = request["token_ids"]
            start = request.get("initial_context_length", 0)
            rows = engram.lookup(tokens, len(tokens), start, request_id=handle.request_id)
            result[:, offset:offset + len(tokens)] = rows
            offset += len(tokens)
        return result

    def _packed_prefill_metadata(self, requests, handles, capacity):
        """Pack multi-request paged metadata into one model prefill input set."""
        utils = self._model["utils"]
        C = self.model_config
        M = C.FLASH
        block = C.BLOCK_SIZE
        config = self.config
        total = sum(len(request["token_ids"]) for request in requests)
        positions, request_ids = [], []
        # Fixed-width tables: the buffers are (request_slots, width) images, so
        # every row must be padded to the template width with -1 (unallocated
        # logical pages). Graph addressing (utils.paged_slots):
        #   window pages cover BLOCK_SIZE source tokens (ratio 1, width 65);
        #   compressed/index pages cover 2*BLOCK_SIZE source tokens (ratio 2,
        #   width 33) — both pools share one scheduler group, so one row of
        #   allocated page ids addresses both.
        window_width = (config.max_context + block - 1) // block
        compressed_width = (config.max_context + 2 * block - 1) // (2 * block)
        slots = config.slots_per_dp
        table = torch.full((slots, window_width), -1, dtype=torch.int32)
        c2a_table = torch.full((slots, compressed_width), -1, dtype=torch.int32)
        state_block_table = torch.full((slots, 1), -1, dtype=torch.int32)
        for row, request in enumerate(requests):
            tokens = request["token_ids"]
            start = request["initial_context_length"]
            positions.extend(range(start, start + len(tokens)))
            request_ids.extend([row] * len(tokens))
            handle = handles[row]
            state = self.ledger.requests[handle.request_id]
            # Allocated page ids in logical page order (the ledger grows a
            # request's page list as its token span grows). Never derive
            # pages from slot arithmetic: the graph writes exactly the pages
            # these tables name, so they must match what the scheduler
            # allocated and what the runner resets on completion.
            window_ids = torch.tensor(state.pages["a3_window_swa"], dtype=torch.int32)
            compressed_ids = torch.tensor(state.pages["a3_compressed_kv"], dtype=torch.int32)
            table[row, : len(window_ids)] = window_ids
            c2a_table[row, : len(compressed_ids)] = compressed_ids
            # Compressor protocol: block = state_block_table[request_row, 0].
            state_block_table[row, 0] = state.pages["a3_compressor_state"][0]
        pos = torch.tensor(positions, dtype=torch.int32)
        req = torch.tensor(request_ids, dtype=torch.int32)
        # RoPE tables are [2, rows, dim//2] full constants (profile order:
        # base, compressed). The graph gathers rows internally by position_ids,
        # so the host uploads the whole table — never index it by positions.
        freqs_cos, freqs_sin = self._rope_tables()
        window_table = table

        def pad_rows(value, fill=-1):
            result = torch.full((capacity, *value.shape[1:]), fill, dtype=value.dtype)
            result[: value.shape[0]] = value
            return result

        window_slots, window_indices, _ = utils.window_metadata(pos, req, window_table)
        c2a_slots = utils.paged_slots(pos, req, c2a_table, block, 2, True)
        c1a_slots = window_slots
        # Per-request query boundaries in the packed capacity window.
        starts = [0]
        for request in requests:
            starts.append(starts[-1] + len(request["token_ids"]))
        query_starts = torch.tensor(starts + [starts[-1]] * (self.config.slots_per_dp - len(requests)),
                                    dtype=torch.int32)
        # Logit rows: the last token row of each request in packed order.
        logit_rows = torch.full((16,), -1, dtype=torch.int32)
        for row, request in enumerate(requests):
            logit_rows[row] = starts[row + 1] - 1
        values = {
            "position_ids": pad_rows(pos, -1).repeat(2, 1),
            "freqs_cos": freqs_cos, "freqs_sin": freqs_sin,
            "window_slots": pad_rows(window_slots, -1).repeat(2, 1),
            "window_indices": pad_rows(window_indices, -1).repeat(2, 1, 1),
            "c2a_compressed_slots": pad_rows(c2a_slots, -1),
            "c1a_compressed_slots": pad_rows(c1a_slots, -1),
            "token_to_req_indices": pad_rows(req, -1).repeat(2, 1),
            "query_start_loc": query_starts.repeat(2, 1),
            "c2a_index_block_table": c2a_table,
            "c1a_index_block_table": table,
            "logit_rows": logit_rows,
            "state_block_table": state_block_table,
            "identity_rows": pad_rows(torch.arange(total, dtype=torch.int32), -1),
            "replay_rows": pad_rows(torch.arange(total, dtype=torch.int32), -1),
            "counts": torch.tensor([total, total], dtype=torch.int32),
        }
        return values

    @property
    def _prefill_capacity(self):
        return self._options_capacity

    @property
    def packed_prefill(self):
        """True when the resident graphs use the packed per-DP prefill layout."""
        return self._packed_prefill

    @property
    def packed_decode(self):
        """True when one collective advances every active DP group's decode rows."""
        return self.session.packed_decode if self.session is not None else False

    @property
    def _window_pages_per_slot(self):
        utils = self._model["utils"]
        cache = self.graphs.host_cache[0]["window_cache"]
        slots = self.config.slots_per_dp
        return (cache.shape[1] - 1) // slots

    def _rope_tables(self):
        """Full RoPE tables as graph constants, validated by the model helper."""
        tables = self.graphs.rope_tables
        # Reuse the model's own validation (shape/coverage/dtype checks).
        return self._model["host"].prepare_forward_rope_tables(self.config.max_context, tables)

    # -- session contract -------------------------------------------------

    def execute(self, phase, input_contract, rank_payloads, handles):
        """Model-native dispatch: prefill or decode one step via PackedSession.

        ``advance_batch`` returns ``{handle: token}`` for sampled_ids=True
        (sampled token id per handle) or ``{handle: logits}`` for False.
        Serving samples host-side with greedy argmax, so logits are the
        expected output; the packed session handles staging, per-rank
        uploads, token counts and readback as model code.
        """
        if self.closed:
            raise RuntimeError("A3 native session is closed after teardown")
        logger.warning("A3_STAGE execute phase=%s owners=%s", phase, [h.request_id for h in handles])
        begin = time.perf_counter()
        try:
            queries = []
            for h, request in zip(handles, contract_requests(input_contract, handles), strict=True):
                model_handle = self._model_handles.get(h.request_id)
                if model_handle is None:
                    prompt_length = request["prompt_length"]
                    model_handle = self.session.admit(h.request_id, h.dp, prompt_length)
                    self._model_handles[h.request_id] = model_handle
                queries.append((model_handle, list(request["token_ids"])))
            result = self.session.advance_batch(phase, queries, sampled_ids=False)
            model_handles = [self._model_handles[h.request_id] for h in handles]
            rows = [result.get(mh) for mh in model_handles]
            # Chunked prefill: a handle whose chunk does not complete the prompt
            # yields no logit row; its output row is never consumed by the worker,
            # so pad with zeros in wave order.
            if any(row is None for row in rows):
                reference = next((row for row in rows if row is not None),
                                 torch.zeros(self.vocabulary, dtype=torch.float32))
                rows = [row if row is not None else torch.zeros_like(reference) for row in rows]
            output = torch.stack(rows)
            self.calls += 1
            self._record(dict(phase=phase, seconds=time.perf_counter() - begin,
                              owners=[asdict(h) for h in handles], actual_rows=len(handles)))
            return output
        except BaseException:
            try:
                self.close()
            except Exception:
                logger.exception("Failed to tear down a failed A3 native session")
            raise


    def advance_batch(self, phase, queries, *, sampled_ids=True):
        """Model-native multi-request dispatch: prefill or decode one step.

        Queries: ``(handle, token_ids)`` pairs in caller order. Returns sampled
        token ids keyed by handle (sampled_ids=True) or logit rows keyed by
        handle (False). PackedSession owns the protocol; the session is a
        thin evidence-and-lifecycle shell over it.
        """
        if self.closed:
            raise RuntimeError("A3 native session is closed after teardown")
        return self.session.advance_batch(phase, queries, sampled_ids=sampled_ids)

    def clear_request(self, handle):
        if self.closed or self.graphs is None:
            return
        model_handle = self._model_handles.pop(handle.request_id, None)
        if model_handle is not None:
            self.session.release(model_handle)
        # Host-side Engram history for the request identity.
        self.engram.history.pop(self._engram_request_id(handle), None)
        self._decode_page_rows.pop(handle.request_id, None)
        if self.ledger is not None:
            state = self.ledger.requests.get(handle.request_id)
            self._record(dict(phase="release", owner=asdict(handle),
                              committed_length=len(state.history) if state else None,
                              epoch=state.epoch if state else None, native_state_cleared=True,
                              session_closed=self.closed))

    def close(self):
        if self.closed:
            return
        errors = []
        self.closed = True
        if self._graph_ctx is not None:
            try:
                self._graph_ctx.__exit__(None, None, None)
            except Exception as error:
                errors.append(error)
        try:
            self.hbm.close()
        except Exception as error:
            errors.append(error)
        self._write("cleanup.json", dict(closed=True, errors=[repr(e) for e in errors], calls=self.calls))
        if errors:
            raise RuntimeError("Failed to close all A3 service resources") from errors[0]


def contract_requests(input_contract, handles):
    """Extract per-handle token_ids from the A3 DP_engines contract."""
    engines = {engine["dp_rank"]: engine for engine in input_contract["DP_engines"]}
    for handle in handles:
        engine = engines[handle.dp]
        request = next(r for r in engine["requests"] if r["request_slot"] == handle.slot)
        yield request