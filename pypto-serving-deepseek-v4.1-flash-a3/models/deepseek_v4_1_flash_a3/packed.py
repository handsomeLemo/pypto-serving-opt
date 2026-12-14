# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Execute caller-selected batches on the resident A3 Prefill and Decode graphs."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
import os
import sys
import time

from serving._support import probe

import torch

from . import config as C
from .utils import paged_slots, prepare_decode_inputs, sliding_page_table, window_metadata


@dataclass(frozen=True, eq=False)
class RequestHandle:
    """Opaque session-local identity. A reused name or slot receives a new handle."""

    request_id: str
    dp: int
    slot: int


@dataclass
class _History:
    handle: RequestHandle
    prompt_length: int
    committed: int = 0
    pages: list[int] = field(default_factory=list)


def _page_runs(blocks, limit):
    """Coalesce owned adjacent pages, keeping copies within the reset image."""
    start = end = 0
    for page in sorted(blocks):
        if page != end or end - start == limit:
            if start < end:
                yield start, end
            start = page
        end = page + 1
    if start < end:
        yield start, end


class PackedSession:
    """A synchronous execution context for one scheduler thread."""

    def __init__(self, graphs, slots, context, capacities, *, history_pool_pages=None):
        self.graphs = graphs
        self.slots = slots
        self.context = context
        self.capacities = capacities
        self._window_stride = (graphs.host_cache[0]["window_cache"].shape[1] - 1) // slots
        self.history = {}
        self._idle_values = {}
        self._active_dps = [set(), set()]
        self._stage_sets = None
        self._idle_prefill_staged = set()
        self.failed = False
        # A3_PACKED_DECODE=1 opts one collective into advancing every active
        # DP group's decode rows (replay.py dp_groups layout); default off keeps
        # the single-image owner protocol byte-identical.
        decode_inputs = getattr(graphs, "decode_inputs", None)
        self._packed_decode = bool(getattr(decode_inputs, "dp_groups", 1) > 1)
        self._pages_per_slot = (context + C.BLOCK_SIZE - 1) // C.BLOCK_SIZE
        self._free_pages = None
        if history_pool_pages is not None and history_pool_pages < slots * self._pages_per_slot:
            self._free_pages = [deque(range(history_pool_pages)) for _ in range(C.DP_SIZE)]

    def _stage_set(self, dp):
        """Per-DP private host staging sets (A3_PACKED_STAGE_PAR).

        One set per DP so the four prefill groups can stage concurrently;
        each set mirrors every bound prefill host buffer plus the logit_rows
        field. Host RAM only, allocated lazily.
        """
        sets = self._stage_sets
        if sets is None:
            pre = getattr(self.graphs, "stage_sets", None)
            if pre is not None:
                return pre[dp]
            g = self.graphs
            sets = []
            for _d in range(C.DP_SIZE):
                s = {name: torch.empty_like(g.host_io["prefill_" + name][1])
                     for name in g.host_io["idle_inputs"][0]}
                s["logit_rows"] = torch.empty_like(g.host_io["prefill_logit_rows"][1])
                sets.append(s)
            # Assign the complete list atomically: parallel stage threads may
            # race the first call; double-building is harmless (last wins).
            self._stage_sets = sets
        return sets[dp]

    @property
    def packed_decode(self):
        """True when one collective advances every active DP group's decode rows."""
        return self._packed_decode

    def _ready(self):
        if self.failed:
            raise RuntimeError("Close the packed session after a failed device operation")

    def admit(self, request_id, dp, prompt_length):
        self._ready()
        if not isinstance(request_id, str) or not request_id or request_id in self.history:
            raise ValueError("Expected a unique live request ID")
        if type(dp) is not int or not 0 <= dp < C.DP_SIZE:
            raise ValueError("Invalid DP owner")
        if type(prompt_length) is not int or not 1 <= prompt_length <= self.context:
            raise ValueError("Invalid prompt length")
        occupied = {r.handle.slot for r in self.history.values() if r.handle.dp == dp}
        slot = next((i for i in range(self.slots) if i not in occupied), None)
        if slot is None:
            raise ValueError("DP request slots exhausted")
        handle = RequestHandle(request_id, dp, slot)
        self.history[request_id] = _History(handle, prompt_length)
        return handle

    def _lookup(self, handle):
        record = self.history.get(handle.request_id)
        if record is None or record.handle is not handle:
            raise ValueError("Expired or foreign request handle")
        return record

    def release(self, handle):
        """Finish or cancel one request after its last synchronous dispatch."""
        self._ready()
        record = self._lookup(handle)
        g = self.graphs
        def reset_rank(rank):
            for name, initial in g.host_cache[rank].items():
                target = g.ranks[0][rank][name]
                blocks = [handle.slot] if name == "state_cache" else record.pages
                if name.startswith("window") and self._window_stride < self._pages_per_slot:
                    stride = self._window_stride
                    begin = handle.slot * stride
                    blocks = range(begin, begin + min(stride, len(record.pages)))
                page_image = g.host_io.get("reset_" + name)
                limit = 32 if page_image is None else page_image.nbytes // initial[0, 0].nbytes
                runs = list(_page_runs(blocks, limit))
                for source in range(initial.shape[0]):
                    for begin, end in runs:
                        region = initial[source, begin:end]
                        image = region if page_image is None else page_image
                        offset = region.data_ptr() - initial.data_ptr()
                        g.runtime.copy_to(target.data_ptr, image.data_ptr(), region.nbytes,
                                          dst_offset=offset, worker_id=rank)
        try:
            owner = handle.dp * C.TP_SIZE
            with ThreadPoolExecutor(max_workers=C.TP_SIZE) as workers:
                list(workers.map(reset_rank, range(owner, owner + C.TP_SIZE)))
        except BaseException:
            self.failed = True
            raise
        g.engram.history.pop(handle, None)
        if self._free_pages is not None:
            self._free_pages[handle.dp].extend(record.pages)
        del self.history[handle.request_id]

    def advance_batch(self, phase, queries, *, sampled_ids=False):
        """Run (handle, token IDs) pairs in caller order. Return sampled rows keyed by handle."""
        self._ready()
        if phase not in ("prefill", "decode"):
            raise ValueError("Expected prefill or decode")
        index = int(phase == "decode")
        capacity = self.capacities[index]
        groups = [[] for _ in range(C.DP_SIZE)]
        seen = set()
        queries = list(queries)
        if not queries:
            raise ValueError("Empty dispatch")
        for handle, tokens in queries:
            record = self._lookup(handle)
            tokens = tuple(tokens)
            if handle in seen or not tokens or any(type(t) is not int or not 0 <= t < C.FLASH.vocab_size for t in tokens):
                raise ValueError("Invalid or repeated query")
            end = record.committed + len(tokens)
            if index and (len(tokens) != 1 or record.committed < record.prompt_length):
                raise ValueError("Decode requires completed Prefill and one new token")
            if end > self.context or (not index and end > record.prompt_length):
                raise ValueError("Query exceeds the admitted history")
            groups[handle.dp].append((record, tokens))
            seen.add(handle)
        if any(sum(len(ids) for _, ids in group) > capacity for group in groups):
            raise ValueError("Batch exceeds the artifact token capacity on a DP owner")
        if self._free_pages is not None:
            for dp, group in enumerate(groups):
                needed = sum((r.committed + len(ids) + C.BLOCK_SIZE - 1) // C.BLOCK_SIZE - len(r.pages)
                             for r, ids in group)
                if needed > len(self._free_pages[dp]):
                    raise ValueError(f"DP {dp} history page pool exhausted")
        # All admission errors above leave the session reusable. Failure during staging or execution
        # may have changed Engram history or device caches. Do not retry against that state.
        try:
            result = self._dispatch(groups, index, capacity, sampled_ids=sampled_ids)
        except BaseException:
            self.failed = True
            raise
        for group in groups:
            for record, ids in group:
                record.committed += len(ids)
        return {handle: result[handle] for handle, _ in queries if handle in result}

    def _inputs(self, group, index, capacity, *, stage_set=None):
        g = self.graphs
        # Prefill and Decode share the same packed positions, page maps and cache allocations.
        template = g.host_io["idle_inputs"][0]
        table = torch.full_like(template["c1a_index_block_table"], -1)
        half = torch.full_like(template["c2a_index_block_table"], -1)
        state = torch.full_like(template["state_block_table"], -1)
        lengths, ids, positions, owners, lookups, sampled = [], [], [], [], [], []
        if not index:
            # Equal-length rows retain caller order. Sample selection remains keyed by handle.
            group = sorted(group, key=lambda item: len(item[1]), reverse=True)
        # Slim staging (mainline, 12-09): direct-write prefill staging.
        slim = not index
        if slim and stage_set is None:
            # Slim staging (ported from old-clone R4): write the two largest
            # payload inputs directly into the resident upload buffers instead of
            # a per-wave zero-fill/cat/full-image-copy chain. The graph gates
            # every token row on counts/identity_rows, so stale tail rows are
            # never read. A3_PACKED_SLIM=0 restores the legacy materialization.
            eng_field = g.host_io["prefill_engram_lookup"][1]
            emb_field = g.host_io["prefill_embedding"][1]
            slim_off = 0
        elif slim:
            slim_off = 0
        else:
            eng_field = emb_field = None
            slim_off = 0
        for row, (record, tokens) in enumerate(group):
            handle = record.handle
            start = record.committed
            end = start + len(tokens)
            needed = (end + C.BLOCK_SIZE - 1) // C.BLOCK_SIZE
            # Logical history stays ordered even if another request owns intervening physical pages.
            if self._free_pages is None:
                base = handle.slot * self._pages_per_slot
                record.pages.extend(range(base + len(record.pages), base + needed))
            else:
                free = self._free_pages[handle.dp]
                record.pages.extend(free.popleft() for _ in range(needed - len(record.pages)))
            physical = torch.tensor(record.pages, dtype=torch.int32)
            table[row, :needed] = physical
            n_half = (end // 2 + C.BLOCK_SIZE - 1) // C.BLOCK_SIZE
            half[row, :n_half] = physical[:n_half]
            state[row, 0] = handle.slot
            if slim:
                if stage_set is not None:
                    eng_field = stage_set["engram_lookup"]
                    emb_field = stage_set["embedding"]
                else:
                    eng_field = g.host_io["prefill_engram_lookup"][1]
                    emb_field = g.host_io["prefill_embedding"][1]
                rows = g.engram.lookup(tokens, len(tokens), start, request_id=handle)
                eng_field[:, slim_off:slim_off + len(tokens)] = rows
                slim_off += len(tokens)
            else:
                lookups.append(g.engram.lookup(tokens, len(tokens), start, request_id=handle))
            ids.extend(tokens)
            positions.extend(range(start, end))
            owners.extend([row] * len(tokens))
            lengths.append(len(ids))
            if end >= record.prompt_length:
                sampled.append((handle, len(ids) - 1))
        count = len(ids)
        values = dict(g.host_io["idle_inputs"][0 if not index else 1])
        pos = torch.tensor(positions, dtype=torch.int32)
        req = torch.tensor(owners, dtype=torch.int32)
        window_table = sliding_page_table(table, state[:, 0], pages_per_slot=self._window_stride)
        slots, window, _ = window_metadata(pos, req, window_table)
        c1a_slots = slots if window_table is table else paged_slots(pos, req, table)
        compressed = paged_slots(pos, req, half, C.BLOCK_SIZE, 2, True)
        def pad(value, fill=-1):
            out = torch.full((capacity, *value.shape[1:]), fill, dtype=value.dtype)
            out[:value.shape[0]] = value
            return out
        starts = torch.tensor([0, *lengths, *([count] * (self.slots - len(group)))], dtype=torch.int32)
        initial = torch.zeros((capacity, C.FLASH.hc_mult), dtype=torch.float32)
        initial[:, 0] = 1
        if slim:
            emb_field[:count] = g.weights.lookup_rows(torch.tensor(ids, dtype=torch.int64))
            values.update(embedding=emb_field, initial_pre=initial, engram_lookup=eng_field,
                          c2a_index_block_table=half, c1a_index_block_table=table,
                          state_block_table=state, c1a_compressed_slots=pad(c1a_slots),
                          c2a_compressed_slots=pad(compressed))
        else:
            emb = g.weights.lookup_rows(torch.tensor(ids, dtype=torch.int64))
            engram = torch.zeros((2, capacity, template["engram_lookup"].shape[-1]), dtype=torch.bfloat16)
            if lookups:
                engram[:, :count] = torch.cat(lookups, dim=1)
            values.update(embedding=pad(emb, 0), initial_pre=initial, engram_lookup=engram,
                          c2a_index_block_table=half, c1a_index_block_table=table,
                          state_block_table=state, c1a_compressed_slots=pad(c1a_slots),
                          c2a_compressed_slots=pad(compressed))
        for name, value in (("window_slots", pad(slots)), ("window_indices", pad(window)),
                            ("position_ids", pad(pos)), ("token_to_req_indices", pad(req)),
                            ("query_start_loc", starts)):
            values[name] = torch.stack((value, value))
        if index:
            # Decode lowering expects the Prefill field name. Rank-specific rows
            # are staged later, so use the idle row map here.
            values.update(logit_rows=template["logit_rows"],
                          freqs_cos=g.rope_tables[0], freqs_sin=g.rope_tables[1])
            values = prepare_decode_inputs(values)
        else:
            order = pad(torch.arange(count, dtype=torch.int32))
            values.update(counts=torch.tensor([count, count], dtype=torch.int32),
                          identity_rows=order, replay_rows=order)
        return values, sampled, count

    def _dispatch(self, groups, index, capacity, *, sampled_ids):
        g = self.graphs
        selections = []
        sample_dp_mask = 0
        t_dispatch = time.perf_counter()
        _wall_dispatch = int(time.time() * 1000)
        t_stage = 0.0
        t_upload = 0.0
        t_stage_copy = 0.0
        per_dp_ms = []
        selections, sample_dp_mask, t_stage, t_upload, per_dp_ms, t_stage_copy = \
            self._dispatch_serial(groups, index, capacity)
        self._active_dps[index] = {dp for dp, group in enumerate(groups) if group}
        args = [sample_dp_mask if name == "sample_dp_mask" else g.arguments[index][name] for name in g.names[index]]
        _wall_run_begin = int(time.time() * 1000)
        t_host = time.perf_counter()
        g.runtime.run(g.programs[index], *args, config=g.config)
        t_run = time.perf_counter()
        _wall_run_end = int(time.time() * 1000)
        result = {}
        for rank, handles in selections:
            if sampled_ids:
                output = g.host_io["packed_sampled_ids"][:len(handles)]
                src = g.ranks[index][rank]["sampled_ids"]
                g.runtime.copy_from(output.data_ptr(), src.data_ptr, output.nbytes, worker_id=rank)
                result.update(zip(handles, output[:, 0].tolist(), strict=True))
            else:
                logits = g.host_io["logits"][0]
                src = g.ranks[index][rank]["logits"]
                for row, handle in enumerate(handles):
                    g.runtime.copy_from(logits.data_ptr(), src.data_ptr, logits.nbytes,
                                        src_offset=row * logits.nbytes, worker_id=rank)
                    result[handle] = logits.clone()
        _wall_end = int(time.time() * 1000)
        probe.debug("A3_PACKED phase=%s stage=%.0fms stage_copy=%.0fms upload=%.0fms run=%.0fms readback=%.0fms "
                    "total=%.0fms count=%d active=%s wall_dispatch=%d wall_run_begin=%d "
                    "wall_run_end=%d wall_end=%d dp[%s]" % (
                        "decode" if index else "prefill", t_stage * 1e3, t_stage_copy * 1e3, t_upload * 1e3,
                        (t_run - t_host) * 1e3, (time.perf_counter() - t_run) * 1e3,
                        (time.perf_counter() - t_dispatch) * 1e3,
                        sum(len(ids) for group in groups for _, ids in group),
                        ",".join(str(dp) for dp, group in enumerate(groups) if group),
                        _wall_dispatch, _wall_run_begin, _wall_run_end, _wall_end,
                        " ".join(per_dp_ms)))
        return result

    def _dispatch_serial(self, groups, index, capacity):
        """Legacy staging loop: one DP group at a time (A3_PACKED_STAGE_PAR=0)."""
        g = self.graphs
        selections = []
        sample_dp_mask = 0
        t_stage = 0.0
        t_stage_copy = 0.0
        t_upload = 0.0
        per_dp_ms = []
        with ThreadPoolExecutor(max_workers=C.TP_SIZE) as workers:
            for dp, group in enumerate(groups):
                owner = dp * C.TP_SIZE
                # Both graph images start idle. Clear a DP exactly once after
                # it leaves a batch; an idle DP has no live rows or output slots.
                if not group and dp not in self._active_dps[index]:
                    continue
                _t0 = time.perf_counter()
                if group:
                    values, sampled, count = self._inputs(group, index, capacity)
                else:
                    if index not in self._idle_values:
                        self._idle_values[index] = self._inputs([], index, capacity)
                    values, sampled, count = self._idle_values[index]
                _t1 = time.perf_counter()
                t_stage += _t1 - _t0
                per_dp_ms.append(f"{dp}=st{int((_t1 - _t0) * 1e3)}/up{0}")
                rows_per_rank = C.LOGIT_ROWS_PER_RANK
                if not index and sampled:
                    sample_dp_mask |= 1 << dp
                for lane in range(C.TP_SIZE):
                    start = lane * rows_per_rank
                    outputs = sampled[start:start + rows_per_rank]
                    if outputs:
                        selections.append((owner + lane, [handle for handle, _ in outputs]))
                if index:
                    _tsc = time.perf_counter()
                    if self._packed_decode:
                        # Packed decode: each active DP group stages its own
                        # peer/owner image pair (replay.py active_fields); one
                        # collective advances every active group.
                        for lane, fields in enumerate(g.decode_inputs.active_fields(dp)):
                            for name, field in fields.items():
                                if name == "logit_row_indices":
                                    self._stage_logit_rows(field, sampled, lane - 1)
                                else:
                                    field.copy_(values[name])
                    else:
                        for image, fields in enumerate(g.decode_inputs.fields[1:], 1):
                            for name, field in fields.items():
                                if name == "logit_row_indices":
                                    self._stage_logit_rows(field, sampled, image - 2)
                                else:
                                    field.copy_(values[name])
                    for name in ("moe_num_tokens", "attention_num_tokens"):
                        g.arguments[index][name][owner:owner + C.TP_SIZE] = count
                    t_stage_copy += time.perf_counter() - _tsc
                    _tu = time.perf_counter()
                    list(workers.map(lambda rank: g.decode_inputs.upload_packed(g.runtime, rank, owner),
                                     range(owner, owner + C.TP_SIZE)))
                    t_upload += time.perf_counter() - _tu
                else:
                    _tu = time.perf_counter()
                    self._upload_prefill_group(owner, values, sampled, workers)
                    t_upload += time.perf_counter() - _tu
                per_dp_ms[-1] = f"{dp}=st{int((_t1 - _t0) * 1e3)}/up{int((time.perf_counter() - _t1) * 1e3)}"
        return selections, sample_dp_mask, t_stage, t_upload, per_dp_ms, t_stage_copy
    def _stage_prefill_dp(self, dp, group, capacity):
        """Stage one prefill DP group into its private host set. Thread-safe:
        distinct groups touch disjoint requests, per-DP page pools and sets.

        The two large slim fields are written in-place by _inputs(stage_set);
        every other per-wave field must be copied into the set explicitly, or
        the device reads stale/zeroed rows (observed as AICore vector faults).
        """
        sset = self._stage_set(dp)
        t0 = time.perf_counter()
        if group:
            values, sampled, count = self._inputs(group, 0, capacity, stage_set=sset)
            for name, value in values.items():
                if name in sset and value is not sset[name]:
                    sset[name].copy_(value)
        else:
            if 0 not in self._idle_values:
                self._idle_values[0] = self._inputs([], 0, capacity)
            if dp not in self._idle_prefill_staged:
                for name, value in self._idle_values[0][0].items():
                    if name in sset:
                        sset[name].copy_(value)
                self._idle_prefill_staged.add(dp)
            sampled, count = [], 0
        return (sset, sampled, count), int((time.perf_counter() - t0) * 1e3)

    def _upload_prefill_dp(self, dp, staged_item):
        """Upload one active DP quartet from its private set plus per-lane rows."""
        g = self.graphs
        sset, sampled, count = staged_item
        owner = dp * C.TP_SIZE
        rows = sset["logit_rows"]
        for lane in range(C.TP_SIZE):
            self._stage_logit_rows(rows, sampled, lane)
            rank = owner + lane
            for name, field in sset.items():
                if name == "logit_rows":
                    continue
                dst = g.ranks[0][rank][name]
                g.runtime.copy_to(dst.data_ptr, field.data_ptr(), field.nbytes, worker_id=rank)
            target = g.ranks[0][rank]["logit_rows"]
            g.runtime.copy_to(target.data_ptr, rows.data_ptr(), rows.nbytes, worker_id=rank)

    @staticmethod
    def _stage_logit_rows(field, sampled, lane):
        field.fill_(-1)
        if lane >= 0:
            start = lane * C.LOGIT_ROWS_PER_RANK
            for row, (_, source) in enumerate(sampled[start:start + C.LOGIT_ROWS_PER_RANK]):
                field[row] = source

    def _upload_prefill_group(self, owner, values, sampled, workers):
        g = self.graphs
        inputs = {}
        for name in g.host_io["idle_inputs"][0]:
            if name == "logit_rows":
                continue
            field = g.host_io["prefill_" + name][1]
            value = values[name]
            if tuple(field.shape) != tuple(value.shape) or field.dtype != value.dtype:
                raise ValueError(f"Packed tensor {name} differs from its bound graph")
            if value is not field:
                field.copy_(value)
            inputs[name] = field
        def upload_rank(rank):
            for name, field in inputs.items():
                dst = g.ranks[0][rank][name]
                g.runtime.copy_to(dst.data_ptr, field.data_ptr(), field.nbytes, worker_id=rank)

        # Upload the common input to TP peers, then provide each sampling rank its own row map.
        list(workers.map(upload_rank, range(owner, owner + C.TP_SIZE)))
        rows = g.host_io["prefill_logit_rows"][1]
        for lane in range(C.TP_SIZE):
            self._stage_logit_rows(rows, sampled, lane)
            rank = owner + lane
            target = g.ranks[0][rank]["logit_rows"]
            g.runtime.copy_to(target.data_ptr, rows.data_ptr(), rows.nbytes, worker_id=rank)


@contextmanager
def open_packed_session(args, devices, weights, engram, memory, report, *, request_slots):
    """Bind a matched graph pair. All request operations must use the same worker thread."""
    from .driver import load_manifest
    from .generation import open_resident_graphs

    manifests = [load_manifest(path, mode=phase, capacity=capacity, request_slots=request_slots,
                               attention_format=weights.checkpoint.attention_format)
                 for path, phase, capacity in ((args.runtime_dir, "prefill", args.capacity),
                                               (args.decode_runtime_dir, "decode", args.decode_capacity))]
    if any(m["history_capacity"] != args.context_capacity for m in manifests):
        raise ValueError("History capacity differs from the compiled graph pair")
    if manifests[0]["window_chunk_capacity"] != manifests[1]["window_chunk_capacity"]:
        raise ValueError("Sliding-window chunk capacity differs between compiled graphs")
    args.window_chunk_capacity = manifests[0]["window_chunk_capacity"]
    if manifests[0]["history_pool_pages"] != manifests[1]["history_pool_pages"]:
        raise ValueError("History pool capacity differs between compiled graphs")
    args.history_pool_pages = manifests[0]["history_pool_pages"]
    with open_resident_graphs(
        args, devices, weights, engram, memory, report,
        prefill_slab_rows=manifests[0]["moe_slab_rows"], request_slots=request_slots,
        packed_decode=True,
    ) as graphs:
        session = PackedSession(graphs, request_slots, args.context_capacity, (args.capacity, args.decode_capacity),
                                history_pool_pages=args.history_pool_pages)
        try:
            yield session
        finally:
            session.failed = True
            for record in session.history.values():
                engram.history.pop(record.handle, None)
