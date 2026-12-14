# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Packed request isolation and page-table lowering on a single DP owner."""

import ctypes
from types import SimpleNamespace

import pytest
import torch

from models.deepseek_v4_1_flash_a3 import config as c
from models.deepseek_v4_1_flash_a3.host import prepare_prefill_inputs
from models.deepseek_v4_1_flash_a3.packed import PackedSession
from models.deepseek_v4_1_flash_a3.replay import DecodeInputs
from models.deepseek_v4_1_flash_a3.weights import ENGRAM_K


def test_packed_page_boundary_and_recycled_handle():
    from models.deepseek_v4_1_flash_a3.utils import DECODE_CACHE_NAMES

    slots, context, cap = 2, 256, 128
    template = prepare_prefill_inputs(torch.empty(0, c.FLASH.hidden_size), cap, max_seq_len=context,
                                      request_slots=slots)
    cache = {name: template[name] for name in DECODE_CACHE_NAMES.values()}
    writes = []
    reset_images = {"reset_" + name: value[0, 0].clone() for name, value in cache.items()}
    graphs = SimpleNamespace(
        host_io={"idle_inputs": (template, {}), **reset_images}, host_cache=[cache] * 16,
        ranks=[[{k: SimpleNamespace(data_ptr=v.data_ptr()) for k, v in cache.items()} for _ in range(16)]],
        runtime=SimpleNamespace(copy_to=lambda dst, src, size, **kw: writes.append((dst, src, size, kw))),
        weights=SimpleNamespace(lookup_rows=lambda ids: torch.zeros(len(ids), c.FLASH.hidden_size)),
        engram=SimpleNamespace(lookup=lambda ids, n, offset, **kw: torch.zeros(2, n, 6144), history={}),
    )
    session = PackedSession(graphs, slots, context, (cap, 16))
    a = session.admit("a", 0, 129)
    b = session.admit("b", 0, 2)
    old, live = session.history["a"], session.history["b"]
    session._inputs([(old, [11] * cap)], 0, cap)
    old.committed = cap
    values, samples, count = session._inputs([(old, [33]), (live, [22, 23])], 0, cap)
    assert count == 3 and samples == [(b, 1), (a, 2)]
    assert values["counts"].tolist() == [3, 3]
    assert values["query_start_loc"][0].tolist() == [0, 2, 3]
    assert values["state_block_table"].flatten().tolist() == [1, 0]
    assert values["window_slots"][0, :3].tolist() == [live.pages[0] * 128, live.pages[0] * 128 + 1, old.pages[1] * 128]
    assert set(old.pages).isdisjoint(live.pages)
    live_pages = live.pages.copy()
    session.release(a)
    expected = {
        (rank, value.data_ptr(), region.data_ptr() - value.data_ptr(), region.nbytes)
        for rank in range(c.TP_SIZE) for name, value in cache.items()
        for source in range(value.shape[0]) for page in ([a.slot] if name == "state_cache" else old.pages)
        for region in (value[source, page],)
    }
    assert len(writes) == len(expected)
    assert {(kw["worker_id"], dst, kw["dst_offset"], n) for dst, _, n, kw in writes} == expected
    for dst, src, size, kw in writes:
        assert ctypes.string_at(src, size) == ctypes.string_at(dst + kw["dst_offset"], size)
    new = session.admit("a", 0, 1)
    with pytest.raises(ValueError, match="Expired"):
        session.advance_batch("decode", [(a, [1])])
    replacement = session.history["a"]
    session._inputs([(replacement, [44])], 0, cap)
    assert replacement.pages == [old.pages[0]] and set(replacement.pages).isdisjoint(live_pages)
    assert new is not a and live.pages == live_pages

    graphs.rope_tables = template["freqs_cos"], template["freqs_sin"]
    replacement.committed = replacement.prompt_length
    decode_values, selected, count = session._inputs([(replacement, [45])], 1, 16)
    assert count == 1 and selected == [(new, 0)]
    assert decode_values["logit_row_indices"].tolist() == [-1] * c.LOGIT_ROWS_PER_RANK
    assert decode_values["position_ids"][0].item() == replacement.prompt_length


@pytest.mark.parametrize("finish_b", [True, False])
def test_packed_prefill_returns_completed_requests_and_expires_released_handles(finish_b):
    capacity = c.BLOCK_SIZE
    context = 2 * c.BLOCK_SIZE
    slots = 2
    template = prepare_prefill_inputs(
        torch.empty(0, c.FLASH.hidden_size, dtype=torch.bfloat16),
        capacity, max_seq_len=context, request_slots=slots,
    )
    fields = (
        "embedding", "position_ids", "logit_rows", "engram_lookup", "window_slots", "window_indices",
        "c1a_index_block_table", "c2a_index_block_table", "state_block_table",
    )
    inputs = {name: template[name] for name in fields}
    staging = {"prefill_" + name: torch.stack((value, value)) for name, value in inputs.items()}
    device_inputs = [{name: value.clone() for name, value in inputs.items()} for _ in range(c.TP_SIZE)]
    device_logits = torch.zeros(slots, 3, dtype=torch.float32)
    initial_cache = torch.zeros(1, slots * context // capacity + 1, capacity, dtype=torch.bfloat16)
    device_cache = initial_cache.clone()
    ranks = [{name: SimpleNamespace(data_ptr=field.data_ptr()) for name, field in image.items()}
             for image in device_inputs]
    ranks[0]["logits"] = SimpleNamespace(data_ptr=device_logits.data_ptr())
    ranks[0]["window_cache"] = SimpleNamespace(data_ptr=device_cache.data_ptr())

    def copy_to(dst, src, size, *, worker_id, dst_offset=0):
        ctypes.memmove(dst + dst_offset, src, size)

    def copy_from(dst, src, size, *, worker_id, src_offset=0):
        ctypes.memmove(dst, src + src_offset, size)

    def run(program, sample_dp_mask, *, config):
        owner = device_inputs[0]
        assert sample_dp_mask == int((owner["logit_rows"] >= 0).any())
        cache = device_cache.flatten()
        for index, row in enumerate(owner["logit_rows"][:slots].tolist()):
            if row >= 0:
                device_logits[index, 0] = owner["position_ids"][0, row]
                device_logits[index, 1] = owner["embedding"][row, 0]
                device_logits[index, 2] = cache[owner["window_indices"][0, row, 0]]
        destinations = owner["window_slots"][0]
        active = destinations >= 0
        cache[destinations[active]] = owner["embedding"][active, 0]

    def embed(ids):
        return ids[:, None].expand(-1, c.FLASH.hidden_size).to(torch.bfloat16)

    graphs = SimpleNamespace(
        host_io={"idle_inputs": (inputs, {}), "logits": torch.empty(1, 3), **staging},
        host_cache=[{"window_cache": initial_cache}] + [{} for _ in range(c.TP_SIZE - 1)], ranks=[ranks],
        runtime=SimpleNamespace(copy_to=copy_to, copy_from=copy_from, run=run),
        weights=SimpleNamespace(lookup_rows=embed),
        engram=SimpleNamespace(lookup=lambda ids, n, offset, **kw: torch.zeros(2, n, ENGRAM_K), history={}),
        programs=("prefill",), arguments=({"sample_dp_mask": 0},), names=(("sample_dp_mask",),), config=None,
    )
    session = PackedSession(graphs, slots, context, (capacity, 16))
    a = session.admit("a", 0, capacity + 1)
    b = session.admit("b", 0, 2 if finish_b else 3)
    assert session.advance_batch("prefill", [(a, [11] * capacity)]) == {}
    with pytest.raises(ValueError, match="completed Prefill"):
        session.advance_batch("decode", [(a, [99])])
    completed = session.advance_batch("prefill", [(a, [33]), (b, [22, 23])])
    assert list(completed) == ([a, b] if finish_b else [a])
    assert completed[a].tolist() == [capacity, 33, 11]
    if finish_b:
        assert completed[b].tolist() == [1, 23, 0]
    session.release(a)
    replacement = session.admit("a", 0, 1)
    with pytest.raises(ValueError, match="Expired"):
        session.advance_batch("decode", [(a, [1])])
    queries = [(replacement, [44])]
    if not finish_b:
        queries.append((b, [24]))
    completed = session.advance_batch("prefill", queries)
    assert completed[replacement].tolist() == [0, 44, 0]
    if not finish_b:
        assert completed[b].tolist() == [2, 24, 22]


@pytest.mark.parametrize("phase", [0, 1])
def test_packed_sampling_spans_two_tp_ranks_per_dp(phase):
    slots = 32
    assert c.TP_SIZE == 4
    padded = torch.full((c.LOGIT_ROWS_PER_RANK,), -1, dtype=torch.int32)
    table = torch.zeros((slots, 1), dtype=torch.int32)
    prefill_rows = [padded.clone() for _ in range(c.EP_SIZE)]
    decode = DecodeInputs(dict(logit_row_indices=padded, c1a_index_block_table=table),
                          window_pages_per_slot=1, packed_lanes=2)
    decode_images = [decode.images[0].clone() for _ in range(c.EP_SIZE)]
    decode.devices = {i: SimpleNamespace(data_ptr=image.data_ptr()) for i, image in enumerate(decode_images)}
    outputs = [torch.empty((len(padded), c.SAMPLED_IDS_PAD), dtype=torch.int32) for _ in range(c.EP_SIZE)]

    def copy_to(dst, src, size, *, worker_id):
        ctypes.memmove(dst, src, size)

    def copy_from(dst, src, size, *, worker_id):
        ctypes.memmove(dst, src, size)

    def run(program, *flags, config):
        if not phase:
            expected_mask = sum(1 << dp for dp in range(c.DP_SIZE)
                                if any((row >= 0).any() for row in prefill_rows[dp*c.TP_SIZE:(dp+1)*c.TP_SIZE]))
            assert flags == (expected_mask,)
        else:
            assert not flags
        for rank, out in enumerate(outputs):
            rows = decode_images[rank][:padded.nbytes].view(torch.int32) if phase else prefill_rows[rank]
            out[:, 0] = rows + rank * 1000

    device_ranks = [
        {"logit_rows": SimpleNamespace(data_ptr=rows.data_ptr()),
         "sampled_ids": SimpleNamespace(data_ptr=out.data_ptr())}
        for rows, out in zip(prefill_rows, outputs, strict=True)
    ]
    graphs = SimpleNamespace(
        host_io={"idle_inputs": ({"logit_rows": padded}, {}), "prefill_logit_rows": torch.stack((padded, padded)),
                 "packed_sampled_ids": torch.empty_like(outputs[0])},
        host_cache=[{"window_cache": torch.empty(1, slots + 1)}],
        ranks=(device_ranks, device_ranks), decode_inputs=decode, config=None, programs=(0, 1),
        names=(("sample_dp_mask",), ()),
        arguments=({"sample_dp_mask": 0}, {name: torch.zeros(c.EP_SIZE) for name in ("moe_num_tokens", "attention_num_tokens")}),
        runtime=SimpleNamespace(copy_to=copy_to, copy_from=copy_from, run=run),
    )
    session = PackedSession(graphs, slots, c.BLOCK_SIZE, (slots, slots))
    session._inputs = lambda group, index, capacity: (
        {"c1a_index_block_table": table}, [(handle, row) for row, handle in enumerate(group)], len(group),
    )
    groups = [list(range(dp * slots, (dp + 1) * slots)) for dp in range(c.DP_SIZE)]
    actual = session._dispatch(groups, phase, slots, sampled_ids=True)
    expected = {handle: (dp * c.TP_SIZE + row // len(padded)) * 1000 + row
                for dp, group in enumerate(groups) for row, handle in enumerate(group)}
    assert actual == expected
    if not phase:
        # On the next dispatch only the last DP finishes prompts. No bit may survive
        # from a previous dispatch, and both owner lanes still supply sixteen rows.
        partial = [[] for _ in groups]
        partial[-1] = groups[-1]
        result = session._dispatch(partial, phase, slots, sampled_ids=True)
        assert result == {handle: expected[handle] for handle in groups[-1]}
    for rank in range(c.EP_SIZE):
        if rank % c.TP_SIZE in (2, 3):
            assert outputs[rank][:, 0].tolist() == [rank * 1000 - 1] * len(padded)
