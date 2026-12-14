# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate packed Prefill Indexer results against independent request-local Torch references."""

import argparse
import json
import runpy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_a3"

import pypto.language as pl
from golden import ScalarSpec, TensorSpec, ratio_allclose, run

from .activation_quant import quantize_projection_activation
from .dsl_types import B_DYN, CMP_BLOCKS_DYN, INDEX_BLOCKS_DYN, INDEX_POOL_BLOCKS_DYN, ORI_BLOCKS_DYN, TABLE_DYN, T_DYN
from .prefill_indexer import (
    D, HEAD_DIM, IDX_PACKED, IDX_SCALES, INDEX_DIM, INDEX_H, INDEX_QUERY_WIDTH, INDEX_TOPK, Q_LORA, ROPE_DIM,
    golden_prefill_indexer, golden_select_candidate_block_pool, index_pool_block_capacity, prefill_indexer,
    project_index_weights, published_pool_covers_history,
)
from .quant import dequantize_mxfp4_cache, dequantize_mxfp8_cache, quantize_mxfp4_cache, quantize_mxfp8_cache
from .sparse_attention import KEY_TILE, LOCAL_H, TOKEN_TILE, attend_packed, golden_paged_sparse_attention


# Logical table capacity, followed by (request slot, visible compressed keys) for each query.
CASES = {
    "packed-short": (1048576, [(2, n) for n in (0, 1, 511, 512, 513, 1023, 1024, 1025)]),
    "packed-mixed": (1048576, [(2, n) for n in (32767, 32768, 32769, 33005)] +
                     [(0, n) for n in (511, 512, 513, 2047, 2048, 2049)]),
    "interleaved": (4096, [(1, 2047), (0, 2048), (1, 2049), (2, 4095), (0, 1025), (1, 1)]),
    "scan-tail": (4096, [(1, 100)] * 256 + [(1, 3500), (1, 1005)] +
                  [(0, 660)] + [(0, 72)] * 255 + [(0, 2305)]),
    "same-bucket": (65536, [(slot, n + slot) for n in (1023, 1024, 2048, 4095) for slot in (2, 0)]),
    "mixed-buckets": (65536, [(1, 0), (0, 65535), (2, 16383), (1, 512), (0, 65536),
                              (2, 16384), (1, 513), (2, 16385), (0, 32769)]),
    "c2a-mixed-buckets": (65536, [(2, 511), (1, 16385), (0, 32769), (2, 512),
                                  (0, 32768), (1, 16384), (2, 513), (0, 65025)]),
    "pool-interleaved": (65536, [(2, 65535), (0, 513), (2, 65536), (0, 1025), (2, 32769)]),
    "c2a-packed": (524288, [(2, n) for n in (0, 1, 511, 512, 513)] + [(1, 32768), (1, 32769)]),
    "pool-sparse": (1048576, [(1, 33005), (1, 33117), (0, 1048573), (0, 1048576)]),
    "pool-holes": (1048576, [(2, 0), (2, 513), (2, 32769), (1, 1048573)]),
    "pool-dense": (8192, [(1, 511), (1, 513), (1, 8001), (0, 8192)]),
    # A dense filtered consumer straddles the score-bank boundary. Keep dirty inactive rows.
    "pool-two-bands": (32768, [(0, 16383), (0, 16384), (0, 16385)] +
                       [(0, 32643 + i) for i in range(126)]),
    "pool-two-bands-clean": (32768, [(0, 24449 + i) for i in range(128)]),
    # The consumer sees a different candidate list per row on the same compiled page table.
    "pool-long-boundaries": (1048576, [(2, n) for n in (32767, 32768, 32769, 40955, 40960)] +
                             [(0, n) for n in (65535, 65536, 65537, 131071, 131072, 131073)]),
    "pool-long-holes": (131072, [(1, n) for n in (65533, 65535, 65536, 65537, 65538)] +
                        [(0, n) for n in (40953, 40954, 40955, 40956, 40957, 40958)]),
    "pool-long-sparse": (1048576, [(2, 40921 + i) for i in range(32)] +
                         [(1, 1048513 + i) for i in range(64)]),
    # One request has a single full pool among short and partial panels. Another
    # has only short pools on the same graph and must bypass query preparation.
    "pool-row-skew": (131072, [(2, 40921 + i) for i in range(19)] +
                      [(1, 131045 + i) for i in range(11)]),
    "pool-row-skew-far": (1048576, [(0, 1048557 + i) for i in range(16)]),
    "pool-short-only": (131072, [(0, 131057 + i) for i in range(8)]),
    "published-covered": (32768, [(0, 512), (0, 16383), (0, 16384)]),
    "published-partial": (32768, [(0, 16384), (1, 16385)]),
    "published-pool": (65536, [(2, 32767), (2, 32768), (2, 32769), (1, 1025), (1, 513)]),
    "published-long-reindex": (131072, [(2, 40955 + i) for i in range(5)] +
                              [(0, 131067 + i) for i in range(5)]),
    "published-interleaved": (65536, [(2, 32769), (1, 512), (2, 33005), (1, 1025), (2, 65535)]),
    "many-slots": (65536, [(32, 32769), (1, 1025), (31, 16385), (32, 33005), (34, 0), (1, 513)]),
    "request-tile-boundary": (65536, [(31, 512), (-1, 0), (0, 129), (31, 513), (-1, 0), (30, 512)]),
    "stream-ties": (65536, [(1, 32767), (1, 32768), (1, 32769), (1, 33280)]),
    "band-ties": (131072, [(2, 65535), (0, 16383), (2, 65536), (0, 16384), (2, 65537)]),
    # One request spans multiple score bands. Seven rows exercise a partial
    # four-query group, and adjacent rows use a partial page followed by a full page.
    "dense-page-tail": (65536, [(1, n) for n in (16401, 32768, 32769, 33024, 49151, 49281, 49391)]),
    "c2a-dense-page-tail": (65536, [(1, n) for n in (16401, 32768, 32769, 33024, 49151, 49281, 49391)]),
    "dense-band-ties": (65536, [(1, n) for n in (32769, 33023, 33024, 49153, 49281)]),
    "stream-empty-prefix": (65536, [(1, 0)] * 64 + [(1, 32769)]),
    "c2a-stream-short-prefix": (65536, [(1, 512)] * 64 + [(1, 32769)]),
    "c1a-million": (1048576, [(1, 1048575), (1, 1048576)]),
    "c2a-million": (524288, [(2, 512), (1, 524287), (1, 524288)]),
    "empty": (4096, []),
}
# Four contiguous runs cross a 16K score band with a partial last page.
# Permuting the request order also checks the per-request decoded-key offsets.
PACKED_LONG_CASES = {
    f"{mode}-packed-long-{kind}": (32768, [(slot, 16417 + 129 * slot + i) for slot in (2, 0, 1, 3) for i in range(32)])
    for mode in ("c1a", "c2a") for kind in ("balanced", "ties", "hole")
}
# Cover an odd number of bands, buffer reuse on a fourth band, and the
# 32-request window that fits in a single 16K score band. All have a page tail.
for mode in ("c1a", "c2a"):
    # A full tile fits in Top-K only when its maximum does. One request has a
    # 513-key outlier between two short rows; the other requests can skip more.
    prefix_runs = [(slot, 513 if slot == 1 and row == 300 else
                    (min(512, row + 1) if row < 512 else 513 + row - 512))
                   for slot in range(3) for row in range(1024)]
    PACKED_LONG_CASES[f"{mode}-workload-short-prefix"] = (2048, prefix_runs)
    PACKED_LONG_CASES[f"{mode}-workload-short-prefix-hole"] = (2048, prefix_runs)
    for batch, visible, case_name in ((8, 33025, "three-bands"), (16, 49281, "four-bands-ties"),
                                      (32, 12289, "one-band")):
        runs = [(slot, visible + 3 * slot + i) for slot in reversed(range(batch)) for i in range(128 // batch)]
        table_width = (visible + 3 * batch + 128 // batch + 127) // 128 * 128
        PACKED_LONG_CASES[f"{mode}-b{batch}-{case_name}"] = (table_width, runs)
# Cover packed C2A requests with different cache scales, a partial batch,
# score ties, an unused page after an odd live page count, and logical ID 65535.
C2A_INTERVAL_CASES = {
    "c2a-b8-interval-tail": (8, 16, 49408, 49153),
    "c2a-b9-interval-scale": (9, 16, 65536, 65390),
    "c2a-b16-interval-ties": (16, 8, 65536, 65400),
    "c2a-b32-interval-last": (32, 4, 65536, 65533),
    "c2a-b9-mixed-scale-tail": (9, 16, 65536, 49177),
    "c2a-b32-alternating-scales": (32, 4, 65536, 65529),
}
WIDE_SCALE_SLOTS = {
    "c2a-b9-mixed-scale-tail": (8,),
    "c2a-b32-alternating-scales": tuple(range(0, 32, 2)),
}
for case_name, (batch, rows_per_request, table_width, visible) in C2A_INTERVAL_CASES.items():
    runs = [(slot, min(65536, visible + (slot % 3) + row))
            for slot in range(batch) for row in range(rows_per_request)]
    PACKED_LONG_CASES[case_name] = (table_width, runs)
# A wide table whose active IDs have a nonzero origin. Compare physical indices
# and C1A candidate rows even when interior pages are missing or scores tie.
for mode in ("c1a", "c2a"):
    for name, peak in (("bands", 16401), ("mixed-ties", 17025), ("dense", 1153), ("long-hole", 16513),
                       ("permuted-hole", 16513)):
        runs = [(slot, peak + row + slot) for slot in (64, 61, 63, 62) for row in range(32)]
        PACKED_LONG_CASES[f"{mode}-workload-{name}"] = (32768, runs)
    # The direct path also handles unaligned, interleaved rows and missing physical pages.
    PACKED_LONG_CASES[f"{mode}-workload-direct-hole"] = (
        2048, [((1, 66, 34)[row % 3], (0, 1, 127, 128, 129, 511, 512)[row % 7]) for row in range(137)],
    )
    # A span wider than the resident limit uses the general request schedule.
    PACKED_LONG_CASES[f"{mode}-workload-interleaved"] = (
        2048, [(lane, 1025 + row) for row in range(64) for lane in (0, 32, 1, 33)],
    )
    # Nonuniform run sizes and a candidate count starting in the middle of a cache line.
    PACKED_LONG_CASES[f"{mode}-workload-offset"] = (
        4096, [(0, 129 + row) for row in range(4)]
        + [(slot, 2053 + row) for slot in (39, 35, 37, 33) for row in range(32)],
    )
    # Exercise smaller resident score bands, ties at band boundaries and dirty inactive rows.
    for name, active_slots, rows_per_slot, visible in (
        ("wide-bands", 64, 8, 17101), ("wide-ties", 128, 4, 16513),
        ("wide-dense", 64, 8, 2191), ("wide-hole", 64, 8, 16441),
        ("wide-dense-hole", 64, 8, 2191), ("wide-late-hole", 64, 16, 17101),
        ("wide-all-hole", 64, 8, 16441), ("wide-most-hole", 64, 8, 16441),
    ):
        runs = [(slot + 2, visible + slot % 5 + row) for slot in range(active_slots) for row in range(rows_per_slot)]
        PACKED_LONG_CASES[f"{mode}-workload-{name}"] = (32768, runs)
    for name, visible in (("short-tail-slots", 1031), ("long-tail-slots", 16401)):
        runs = [(slot, visible + slot + row) for slot in range(8) for row in range(32)]
        PACKED_LONG_CASES[f"{mode}-workload-{name}"] = (32768, runs)
    # Last 32 query positions of four 32K prompts, with the driver's other eight slots empty.
    ratio = 2 if mode == "c2a" else 1
    runs = [(slot, pos // ratio) for slot in range(4) for pos in range(32768 - 31, 32769)]
    PACKED_LONG_CASES[f"{mode}-workload-b4-32k"] = (32768 // ratio, runs)
    # A single query chunk crosses three K bands. Band 3 reuses band 1's key bank
    # while its Top-K state must already include the first two bands.
    runs = [(slot, 32769 + slot * 23 + row) for slot in (2, 0, 3, 1) for row in range(32)]
    PACKED_LONG_CASES[f"{mode}-workload-three-bands"] = (65536, runs)
    # Three query chunks (384 + 384 + 16 rows) cross three K bands. The partial chunk
    # must keep its own ranking state when scores and decoded keys wrap separately.
    runs = [(slot, 32769 + slot * 23 + row) for slot in (2, 0, 3, 1) for row in range(196)]
    PACKED_LONG_CASES[f"{mode}-workload-score-ring"] = (65536, runs)
    # Equal-sized runs in shuffled owner order. The maxima sit at the start of each
    # run, and the live page counts span zero, an odd page, and multiple score bands.
    peaks = (0, 513, 32769, 129)
    runs = [(slot, max(0, peaks[slot] - row)) for slot in (2, 0, 3, 1) for row in range(32)]
    for kind in ("tail", "ties", "hole"):
        PACKED_LONG_CASES[f"{mode}-workload-ragged-{kind}"] = (33024, runs)
    for batch in (16, 32):
        # Different rows of the same request can finish on either side of a band boundary.
        peaks = (0, 513, 16386, 32770, 65538, 131072, 1025, 2049)
        runs = [(slot, max(0, peaks[slot % len(peaks)] - row)) for slot in reversed(range(batch))
                for row in range(128 // batch)]
        PACKED_LONG_CASES[f"{mode}-workload-ragged-b{batch}"] = (131200, runs)
CASES.update(PACKED_LONG_CASES)
FULL_BATCH_CASES = {
    f"{mode}-b{batch}-{history}": (batch, history == "mixed", 2 if mode == "c2a" else 1)
    for mode in ("c1a", "c2a")
    for batch in (1, 4, 8, 16, 32)
    for history in (("cold", "mixed") if batch >= 16 else ("cold",))
}
HEAD_CASES = {f"heads-{rows}": rows for rows in (127, 128, 129, 256, 8192)}
_POOL = False
_C2A = False
_ATTEND = False
_PUBLISHED = False


@pl.jit(auto_scope=False)
def check_indexer(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    latent: pl.Tensor[[T_DYN, Q_LORA], pl.BF16],
    requests: pl.Tensor[[T_DYN], pl.INT32],
    lengths: pl.Tensor[[T_DYN], pl.INT32],
    cache: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, IDX_PACKED], pl.UINT8],
    scales: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, IDX_SCALES], pl.UINT8],
    table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    wq: pl.Tensor[[Q_LORA, INDEX_QUERY_WIDTH], pl.INT8],
    wscale: pl.Tensor[[1, INDEX_QUERY_WIDTH], pl.FP32],
    wp: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND],
    ids: pl.InOut[pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    counts: pl.InOut[pl.Tensor[[T_DYN], pl.INT32]],
    indices: pl.InOut[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
    attn_q: pl.Tensor[[T_DYN, LOCAL_H * HEAD_DIM], pl.BF16],
    wi: pl.Tensor[[T_DYN, 128], pl.INT32],
    window: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, HEAD_DIM], pl.UINT8],
    ws: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, HEAD_DIM // 32], pl.BF16],
    compressed: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, HEAD_DIM // 2], pl.UINT8],
    cs: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, HEAD_DIM // 16], pl.BF16],
    sink: pl.Tensor[[LOCAL_H], pl.FP32],
    attended: pl.InOut[pl.Tensor[[T_DYN, LOCAL_H * HEAD_DIM], pl.BF16]],
    active: pl.Scalar[pl.INT32],
):
    x.bind_dynamic(0, T_DYN)
    table.bind_dynamic(0, B_DYN)
    table.bind_dynamic(1, TABLE_DYN)
    ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
    compressed.bind_dynamic(0, CMP_BLOCKS_DYN)
    window.bind_dynamic(0, ORI_BLOCKS_DYN)
    payload, scales_q = quantize_projection_activation(latent, active, Q_LORA, True, True)
    initial = pl.system.task_dummy(deps=[])
    if _PUBLISHED:
        first_output = pl.create_tensor([pl.tensor.dim(x, 0), INDEX_TOPK], dtype=pl.INT32)
        initial = prefill_indexer(
            x, payload, scales_q, requests, lengths, cache, scales, table, sin, cos, wq, wscale, wp,
            ids, counts, first_output, active, initial, pool=False, c2a=False,
        )
    selected = pl.array.create(1, pl.TASK_ID)
    if _PUBLISHED and published_pool_covers_history(lengths, active, pl.tensor.dim(table, 1), pl.tensor.dim(ids, 1)):
        selected[0] = prefill_indexer(
            x, payload, scales_q, requests, lengths, cache, scales, table, cos, sin, wq, wscale, wp,
            ids, counts, indices, active, initial, pool=False, c2a=False,
        )
    else:
        selected[0] = prefill_indexer(
            x, payload, scales_q, requests, lengths, cache, scales, table, cos, sin, wq, wscale, wp,
            ids, counts, indices, active, initial, pool=_POOL, c2a=_C2A,
        )
    if _ATTEND:
        if active > 0:
            live = pl.cast(pl.min(active, pl.tensor.dim(x, 0)), pl.INT32)
            indices_ready = selected[0]
            attend_packed(
                attn_q, wi, window, ws, indices, compressed, cs, sink, attended,
                live, indices_ready, KEY_TILE, TOKEN_TILE, 0,
            )
    return ids, counts, indices, attended


def _full_batch_fixture(batch, mixed, ratio, generator):
    """Pack 8192 fresh rows and give every request distinct shuffled physical pages."""
    chunk = 8192 // batch
    # Keep the reserved logical width identical for cold and continuation workloads.
    width = (65536 + chunk) // ratio
    prefixes = [({0: 65536, 1: 32768}.get(slot % 16, 0) if mixed else 0) for slot in range(batch)]
    runs = [(slot, (prefix + step) // ratio) for slot, prefix in enumerate(prefixes)
            for step in range(1, chunk + 1)]
    page_counts = [((prefix + chunk) // ratio + 127) // 128 for prefix in prefixes]
    pages = sum(page_counts)
    permutation = torch.randperm(pages, generator=generator, dtype=torch.int32)
    table = torch.full((batch, width // 128), -1, dtype=torch.int32)
    start = 0
    for slot, count in enumerate(page_counts):
        table[slot, :count] = permutation[start:start + count]
        start += count
    return width, runs, pages, table


def make_specs(case):
    generator = torch.Generator().manual_seed(7991)
    if case in FULL_BATCH_CASES:
        width, runs, pages, table = _full_batch_fixture(*FULL_BATCH_CASES[case], generator)
        tail = 0
    else:
        width, runs = CASES[case]
        # A wide logical table with a bounded physical cache exercises paging without large fixtures.
        pages = 263
        permutation = torch.randperm(pages, generator=generator)
        logical = torch.arange(width // 128)
        slots = max(3, max((slot + 1 for slot, _ in runs), default=0))
        table = torch.stack([permutation[(logical + slot * 29) % pages] for slot in range(slots)]).int()
        if case.endswith("-tail-slots"):
            table = F.pad(table, (0, 0, 0, 4), value=-1)
        if case.endswith("-b4-32k"):
            table = F.pad(table, (0, 0, 0, 8), value=-1)
        if case in WIDE_SCALE_SLOTS:
            # Separate physical pages so a wide scale cannot also change a narrow request's cache.
            split = pages // 2
            for slot in range(slots):
                offset, count = (split, pages - split) if slot in WIDE_SCALE_SLOTS[case] else (0, split)
                table[slot] = permutation[offset + (logical + slot * 29) % count]
        dense = case in {"pool-sparse", "pool-two-bands-clean", "dense-page-tail", "c2a-dense-page-tail", "dense-band-ties"}
        if case in PACKED_LONG_CASES:
            dense = not case.endswith("-hole")
        if case == "pool-long-holes":
            keep = table[:, (0, 258)].clone()
            table.fill_(-1)
            table[:, (0, 258)] = keep
            table[:, 259] = pages
        if case == "pool-two-bands":
            table[0, 128] = -1
            table[0, 254] = pages
        if case == "c2a-b8-interval-tail":
            table[:, -1] = -1
        if "-workload-ragged-" in case:
            for slot in range(slots):
                peak = max(length for owner, length in runs if owner == slot)
                table[slot, (peak + 127) // 128:] = -1
            if case.endswith("-hole"):
                table[2, 128] = pages
        elif case.endswith("-permuted-hole"):
            table[61, 18] = -1
            table[64, 128] = pages
        elif case.endswith("-wide-late-hole"):
            # A later request is missing its final partial page and a page in the second band.
            table[50, 133] = -1
            table[51, 85] = pages
        elif case.endswith("-wide-most-hole"):
            # Fewer than 512 live keys, all in the second band.
            live_pages = table[:, 80:82].clone()
            table.fill_(-1)
            table[:, 80:82] = live_pages
        elif case.endswith("-wide-all-hole"):
            table.fill_(-1)
        elif not dense:
            table[:, 1] = -1
            table[:, 4] = pages
        tail = 2
    n = len(runs)
    rows = n + tail

    def random(*shape):
        return torch.randn(shape, generator=generator).bfloat16()

    if case == "stream-ties":
        table.fill_(-1)
        for page in (0, 253, 255, 256, 257, 259):
            table[1, page] = permutation[page]
    cache, scales = quantize_mxfp4_cache(random(pages, 128, 1, INDEX_DIM), 32, "e8m0", round_to_even=True)
    if case in C2A_INTERVAL_CASES:
        # Vary key magnitudes across MXFP4 groups and requests before comparing exact physical Top-K.
        spread = 7 if case == "c2a-b9-interval-scale" else 4
        exponents = torch.arange(scales.numel(), dtype=torch.int32) % spread + 125
        scales = exponents.to(torch.uint8).reshape_as(scales)
        if case in WIDE_SCALE_SLOTS:
            physical = table[list(WIDE_SCALE_SLOTS[case])].unique().long()
            wide = (124 + torch.arange(128 * IDX_SCALES) % 7).to(torch.uint8).reshape(1, 128, 1, IDX_SCALES)
            scales[physical] = wide
    latent = random(rows, Q_LORA)
    if case.startswith(("pool-two-bands", "pool-long-")):
        latent[0].zero_()
    if case in {"stream-ties", "band-ties", "dense-band-ties"} or (case in PACKED_LONG_CASES and case.endswith("-ties")):
        latent.zero_()
    req = torch.tensor([slot for slot, _ in runs] + [-1] * tail, dtype=torch.int32)
    lengths = torch.tensor([length for _, length in runs] + [width] * tail, dtype=torch.int32)
    capacity = index_pool_block_capacity(width)
    ids = torch.full((rows, capacity), -17, dtype=torch.int32)
    counts = torch.full((rows,), -17, dtype=torch.int32)
    if _POOL and not _PUBLISHED:
        for token, (_, length) in enumerate(runs):
            blocks = (length + 7) // 8
            stride = 1 if case == "pool-dense" else max(2, blocks // 93)
            selected = sorted(set(range(0, blocks, stride)) | {blocks - 1}) if blocks else []
            if case.startswith("pool-two-bands"):
                # Include the partial last block and sample both sides of the split.
                selected = torch.linspace(0, blocks - 1, min(blocks, capacity), dtype=torch.float64).long().tolist()
            if case.startswith("pool-long-"):
                limit = 320 if case == "pool-long-sparse" and length < 65536 else capacity
                selected = torch.linspace(0, blocks - 1, min(blocks, limit), dtype=torch.float64).long().tolist()
                if token % 5 == 1:
                    # Reuse the same scratch with a much shorter row and a partial last block.
                    selected = selected[-37:]
                if token % 7 == 2:
                    selected = []
            if case == "pool-holes" and blocks > 4:
                selected = sorted(set(selected) | {0, 16, 64}) if blocks > 64 else selected
                selected = [block for block in selected if block < blocks - 1]
            if case in {"pool-row-skew", "pool-row-skew-far", "pool-short-only"}:
                size = (0, 1, 37, 63, 64, 16, 17, 8)[token % 8]
                if case.startswith("pool-row-skew") and token < 19:
                    size = {0: capacity, 4: 65, 8: 127, 11: 129}.get(token, size)
                selected = torch.linspace(0, blocks - 1, size, dtype=torch.float64).long().tolist() if size else []
                if 4 <= size <= 64:
                    # Unsorted IDs, a negative ID, a missing page and a block past the causal tail.
                    selected[0:3] = [-1, 16, blocks]
                    selected.reverse()
                elif size > 64:
                    selected[0] = 16
            if case.startswith("pool-row-skew") and token == 0:
                latent[token].zero_()
            ids[token, :len(selected)] = torch.tensor(selected)
            counts[token] = len(selected)
    angle = torch.randn((rows, ROPE_DIM // 2), generator=generator)
    window, ws = quantize_mxfp8_cache(random(1, 128, 1, HEAD_DIM))
    compressed_pages = pages if _ATTEND else 1
    compressed, cs = quantize_mxfp4_cache(random(compressed_pages, 128, 1, HEAD_DIM), 16, "bf16")
    values = dict(
        x=random(rows, D), latent=latent, requests=req, lengths=lengths, cache=cache, scales=scales, table=table,
        cos=angle.cos(), sin=angle.sin(), wq=torch.randint(-8, 9, (Q_LORA, INDEX_QUERY_WIDTH),
                                                           dtype=torch.int8, generator=generator),
        wscale=torch.full((1, INDEX_QUERY_WIDTH), 0.002), wp=random(D, INDEX_H).mul_(0.125),
        ids=ids, counts=counts, indices=torch.full((rows, INDEX_TOPK), -17, dtype=torch.int32),
        attn_q=random(rows, LOCAL_H * HEAD_DIM), wi=torch.arange(128, dtype=torch.int32).repeat(rows, 1),
        window=window.view(torch.uint8), ws=ws, compressed=compressed, cs=cs, sink=torch.zeros(LOCAL_H),
        attended=torch.full((rows, LOCAL_H * HEAD_DIM), -17, dtype=torch.bfloat16),
    )
    return [TensorSpec(k, list(v.shape), v.dtype, init_value=v) for k, v in values.items()] + [
        ScalarSpec("active", torch.int32, n),
    ]


def golden(t):
    n = int(t["active"])
    if _PUBLISHED or (not _C2A and not _POOL):
        t["ids"].fill_(-1)
        t["counts"].zero_()
    keys = dequantize_mxfp4_cache(t["cache"], t["scales"], 32, "e8m0").bfloat16()
    for slot in t["requests"][:n].unique().tolist():
        rows = torch.where(t["requests"][:n] == slot)[0]
        lengths = t["lengths"][rows]
        if _PUBLISHED:
            initial_scores, _ = golden_prefill_indexer(
                t["x"][rows], t["latent"][rows], torch.zeros_like(lengths), keys, t["table"][slot:slot + 1],
                lengths, t["wq"], t["wscale"], t["wp"], t["sin"][rows], t["cos"][rows],
            )
            ids, counts = golden_select_candidate_block_pool(initial_scores, lengths)
            t["ids"][rows] = F.pad(ids, (0, t["ids"].shape[1] - ids.shape[1]), value=-1)
            t["counts"][rows] = counts
        scores, chosen = golden_prefill_indexer(
            t["x"][rows], t["latent"][rows], torch.zeros_like(lengths), keys, t["table"][slot:slot + 1],
            lengths, t["wq"], t["wscale"], t["wp"], t["cos"][rows], t["sin"][rows], c2a=_C2A,
            pool_block_ids=t["ids"][rows] if _POOL else None, pool_block_counts=t["counts"][rows] if _POOL else None,
        )
        t["indices"][rows] = chosen
        if not _C2A and not _POOL:
            ids, counts = golden_select_candidate_block_pool(scores, lengths)
            t["ids"][rows] = F.pad(ids, (0, t["ids"].shape[1] - ids.shape[1]), value=-1)
            t["counts"][rows] = counts
    if _ATTEND and n:
        window = dequantize_mxfp8_cache(t["window"].view(torch.float8_e4m3fn), t["ws"]).bfloat16()
        compressed = dequantize_mxfp4_cache(t["compressed"], t["cs"], 16, "bf16").bfloat16()
        q = t["attn_q"][:n].reshape(n, LOCAL_H, HEAD_DIM)
        expected = golden_paged_sparse_attention(q, window, t["wi"][:n], compressed, t["indices"][:n], t["sink"])
        t["attended"][:n] = expected.flatten(1)


@pl.jit(auto_scope=False)
def check_index_weights(
    x: pl.Tensor[[T_DYN, D], pl.BF16], wp: pl.Tensor[[D, INDEX_H], pl.BF16, pl.ND],
    projected: pl.Out[pl.Tensor[[T_DYN, INDEX_H], pl.BF16]], active: pl.Scalar[pl.INT32],
):
    x.bind_dynamic(0, T_DYN)
    project_index_weights(x, wp, projected, active)
    return projected


def _head_weight_specs(rows):
    gen = torch.Generator().manual_seed(91738)
    return [
        TensorSpec("x", [rows, D], torch.bfloat16, init_value=lambda: torch.randn(rows, D, generator=gen).bfloat16()),
        TensorSpec("wp", [D, INDEX_H], torch.bfloat16, init_value=lambda: torch.randn(D, INDEX_H, generator=gen).bfloat16()),
        TensorSpec("projected", [rows, INDEX_H], torch.bfloat16, init_value=0),
        ScalarSpec("active", torch.int32, rows),
    ]


def _golden_head_weights(t):
    t["projected"][:] = (t["x"].float() @ t["wp"].float()).bfloat16()


def _same_bf16_bits(actual, expected, **_):
    differences = (actual.view(torch.int16) != expected.view(torch.int16)).sum().item()
    return differences == 0, f"{differences}/{actual.numel()} differing BF16 head weights"


# Numerical validation alone cannot detect a return to decoding every key per query.
POOL_TRACE_ROUTES = {
    "pool-long-holes": ("prefill_pool_pair_scores", "prefill_pool_candidate_scores"),
    "pool-long-sparse": ("prefill_pool_candidate_scores",),
    "pool-row-skew": ("prefill_pool_candidate_scores", "prefill_pool_direct_rows"),
    "pool-row-skew-far": ("prefill_pool_gather", "prefill_index_paged_topk"),
    "pool-short-only": ("prefill_pool_direct_rows",),
}


def _check_pool_trace(root, expected):
    root = Path(root)
    kernels = runpy.run_path(str(root / "kernel_config.py"))["KERNELS"]
    names = {kernel["func_id"]: kernel["name"] for kernel in kernels}
    tasks = json.loads((root / "dfx_outputs" / "deps.json").read_text())["tasks"]
    executed = {names[kernel] for task in tasks for kernel in task["kernel_ids"] if kernel >= 0}
    missing = [prefix for prefix in expected if not any(name.startswith(prefix) for name in executed)]
    forbidden = []
    if "prefill_pool_gather" not in expected:
        forbidden.extend(name for name in executed if name.startswith("prefill_pool_gather")
                         and not name.startswith("prefill_pool_gather_scores"))
    if expected == ("prefill_pool_direct_rows",):
        forbidden.extend(name for name in executed if name.startswith(
            ("prefill_index_query", "c1a_mx_projection", "prefill_index_mx_scores", "prefill_pool_candidate_scores",
             "prefill_index_cube_scores", "prefill_index_paged_topk")))
    if missing or forbidden:
        raise AssertionError(f"candidate consumer routing regression: missing={missing}, unexpected={forbidden}")


def main():
    global _POOL, _C2A, _ATTEND, _PUBLISHED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, *FULL_BATCH_CASES, *HEAD_CASES), default="interleaved")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--sim", action="store_true", help="Use the A3 simulator")
    parser.add_argument("--output")
    parser.add_argument("--runtime-dir", help="replay a compatible precompiled validation graph")
    parser.add_argument("--golden-data")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    args = parser.parse_args()
    torch.set_num_threads(4)
    _PUBLISHED = args.case.startswith("published-")
    _POOL = args.case.startswith("pool-") or _PUBLISHED
    _C2A, _ATTEND = args.case.startswith("c2a-"), args.attention
    exact = ratio_allclose(atol=0, rtol=0, max_error_ratio=0)
    cfg = dict(backend_type="a2a3", execution_mode=args.sim, device_id=args.device, ring_heap=1024 * 1024**2,
               enable_chip_swimlane=args.enable_chip_swimlane)
    verify_route = args.case in POOL_TRACE_ROUTES and not (args.compile_only or args.sim)
    if verify_route:
        cfg["enable_dep_gen"] = True
    if args.output:
        cfg.update(save_kernels=True, save_kernels_dir=args.output)
    if args.case in HEAD_CASES:
        if args.attention:
            parser.error("--attention requires a full Indexer case")
        program, specs, reference = check_index_weights, _head_weight_specs(HEAD_CASES[args.case]), _golden_head_weights
        comparisons = dict(projected=_same_bf16_bits)
    else:
        program, specs, reference = check_indexer, make_specs(args.case), golden
        comparisons = dict(ids=exact, counts=exact, indices=exact,
                           attended=ratio_allclose(atol=0.003, rtol=0.015, max_error_ratio=0.001))
    result = run(
        program,
        specs,
        golden_fn=reference,
        config=cfg,
        compare_fn=comparisons,
        golden_data=args.golden_data,
        save_data=args.save_data,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
    if verify_route:
        _check_pool_trace(result.work_dir, POOL_TRACE_ROUTES[args.case])


if __name__ == "__main__":
    main()
