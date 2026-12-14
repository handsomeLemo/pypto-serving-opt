# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Single-slot Decode with persistent positions and paged cache coordinates.

The position argument has an InOut ABI at both DSL boundaries. The layer
kernels and their schedule are shared with the ordinary Decode graph.
"""

import pypto.language as pl
import pypto.language.distributed as pld

from .decode_fwd import (
    ATTN_PARTIAL_WIDTH,
    AUX_WIDTH,
    BLOCK_SIZE,
    B_DYN,
    C2A_SOURCE_COUNT,
    COMPRESSED_CACHE_GROUP,
    D,
    DECODE_CAPACITY,
    ENGRAM_K,
    EP_SIZE,
    ExecutionFlag,
    FWD_C1A_TABLE_DYN,
    FWD_C2A_TABLE_DYN,
    FWD_CMP_BLOCKS_DYN,
    FWD_INDEX_BLOCKS_DYN,
    FWD_ORI_BLOCKS_DYN,
    FWD_STATE_BLOCKS_DYN,
    GROUP_LOGIT_ROWS,
    HC_DIM,
    HC_MULT,
    HEAD_DIM,
    INDEX_CACHE_GROUP,
    INDEX_DIM,
    INDEX_H,
    INDEX_SOURCE_COUNT,
    KV_OUT,
    KV_SOURCE_COUNT,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    LOCAL_T_DYN,
    MAX_LOGIT_ROWS,
    MIX_HC,
    MOE_INTER,
    MOE_TOKENS,
    N_EXPERTS,
    N_LAYERS,
    N_LOCAL_EXPERTS,
    O_GROUP_IN,
    O_LORA,
    Q_LORA,
    QA_KV_DTYPE,
    Q_START_DYN,
    ROPE_DIM,
    ROPE_ROWS_DYN,
    ROUTED_RECV_ROWS,
    ROUTE_T_DYN,
    SAMPLED_IDS_PAD,
    SIGNAL_PAD,
    STATE_CAPACITY,
    STATE_WIDTH,
    SWA_LAYER_COUNT,
    TOPK,
    TP_SIZE,
    T_DYN,
    VOCAB,
    VOCAB_PER_TP,
    WINDOW_CACHE_GROUP,
    decode_decoder,
    decode_encoder,
    final_output,
    retire_prefill_signals,
)


@pl.jit.inline
def advance_single_position(
    state: pl.Tensor[[T_DYN], pl.INT32],
    count: pl.Tensor[[EP_SIZE], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    positions: pl.Tensor[[DECODE_CAPACITY], pl.INT32],
):
    """Advance the active request once. Inactive lanes retain the padding sentinel."""
    for core in pl.spmd(1, name_hint="replay_advance_position"):
        n = pl.read(count, [rank])
        for row in pl.range(DECODE_CAPACITY):
            pos = pl.cast(-1, pl.INT32)
            if row < n:
                pos = pl.cast(pl.read(state, [row]) + 1, pl.INT32)
                pl.write(state, [row], pos)
            pl.write(positions, [row], pos)
    return positions


@pl.jit.inline
def single_paged_rows(
    positions: pl.Tensor[[DECODE_CAPACITY], pl.INT32],
    full_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    half_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    window_pages: pl.Scalar[pl.INT32],
    win_slot: pl.Tensor[[DECODE_CAPACITY], pl.INT64],
    win_indices: pl.Tensor[[DECODE_CAPACITY, BLOCK_SIZE], pl.INT32],
    full_slot: pl.Tensor[[DECODE_CAPACITY], pl.INT64],
    half_slot: pl.Tensor[[DECODE_CAPACITY], pl.INT64],
):
    """Build single-slot SWA and both compression-family coordinates from the bound page banks."""
    for row in pl.spmd(DECODE_CAPACITY, name_hint="replay_window_indices"):
        pos = pl.read(positions, [row])
        length = pl.min(pos + 1, BLOCK_SIZE)
        first = pos + 1 - length
        indices = pl.create_tensor([1, BLOCK_SIZE], dtype=pl.INT32)
        indices[:, :] = pl.full([1, BLOCK_SIZE], dtype=pl.INT32, value=-1)
        for lane in pl.range(BLOCK_SIZE):
            if lane < length:
                logical = first + lane
                page = logical // BLOCK_SIZE
                physical = pl.read(full_table, [0, page])
                if window_pages < pl.tensor.dim(full_table, 1):
                    physical = pl.cast(page % window_pages, pl.INT32)
                pl.write(indices, [0, lane], pl.cast(physical * BLOCK_SIZE + logical % BLOCK_SIZE, pl.INT32))
        win_indices[row:row + 1, :] = indices
    for core in pl.spmd(1, name_hint="replay_publish_slots"):
        for row in pl.range(DECODE_CAPACITY):
            pos = pl.read(positions, [row])
            ws = pl.cast(-1, pl.INT64)
            fs = pl.cast(-1, pl.INT64)
            hs = pl.cast(-1, pl.INT64)
            if pos >= 0:
                page = pos // BLOCK_SIZE
                physical = pl.read(full_table, [0, page])
                fs = pl.cast(physical * BLOCK_SIZE + pos % BLOCK_SIZE, pl.INT64)
                if window_pages < pl.tensor.dim(full_table, 1):
                    physical = pl.cast(page % window_pages, pl.INT32)
                ws = pl.cast(physical * BLOCK_SIZE + pos % BLOCK_SIZE, pl.INT64)
                if pos % 2 == 1:
                    half = pos // 2
                    hp = pl.read(half_table, [0, half // BLOCK_SIZE])
                    hs = pl.cast(hp * BLOCK_SIZE + half % BLOCK_SIZE, pl.INT64)
            pl.write(win_slot, [row], ws)
            pl.write(full_slot, [row], fs)
            pl.write(half_slot, [row], hs)
    return win_slot, win_indices, full_slot, half_slot


@pl.jit(auto_scope=False)
def l2_decode_fwd(
    engram_lookup: pl.Tensor[[2, LOCAL_T_DYN, ENGRAM_K], pl.BF16],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    engram_rotation: pl.Tensor[[D // 32, 32, 32], pl.FP32],
    x_hc: pl.InOut[pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[LOCAL_T_DYN, HC_MULT], pl.FP32]],
    hc_attn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    q_norm_weight: pl.Tensor[[N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wkv: pl.Tensor[[N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    kv_norm_weight: pl.Tensor[[N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    swa_wo_a: pl.Tensor[[SWA_LAYER_COUNT * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16],
    swa_wo_b: pl.Tensor[[SWA_LAYER_COUNT, LOCAL_O_WIDTH, D], pl.BF16],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, BLOCK_SIZE], pl.INT32],
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.UINT8]],
    window_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16]
    ],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // 2], pl.UINT8]],
    compressed_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16]
    ],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.InOut[pl.Tensor[[T_DYN], pl.INT32]],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8]
    ],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.ND],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.ND],
    hc_ffn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8],
    routed_w2: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, D, MOE_INTER], pl.INT8],
    routed_w3: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8],

    shared_w13: pl.Tensor[[N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w2: pl.Tensor[[N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    recv_meta: pld.DistributedTensor[[EP_SIZE, N_LOCAL_EXPERTS], pl.INT32],
    recv_x: pld.DistributedTensor[[ROUTED_RECV_ROWS, D], pl.INT8],
    recv_weights: pld.DistributedTensor[[ROUTED_RECV_ROWS, AUX_WIDTH], pl.FP32],
    arrived: pld.DistributedTensor[[EP_SIZE, SIGNAL_PAD], pl.INT32],
    data_arrived: pld.DistributedTensor[
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32
    ],
    routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32
    ],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wq_a_scale: pl.Tensor[[N_LAYERS * (1), Q_LORA], pl.FP32],
    wq_b_scale: pl.Tensor[[N_LAYERS * (1), LOCAL_H * HEAD_DIM], pl.FP32],
    wkv_scale: pl.Tensor[[N_LAYERS * (1), HEAD_DIM], pl.FP32],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (1), INDEX_H * INDEX_DIM], pl.FP32],
    routed_w1_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    routed_w2_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), D], pl.FP32],
    routed_w3_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32],
    shared_w1_scale: pl.Tensor[[N_LAYERS * (1), MOE_INTER], pl.FP32],
    shared_w2_scale: pl.Tensor[[N_LAYERS * (1), D], pl.FP32],
    shared_w3_scale: pl.Tensor[[N_LAYERS * (1), MOE_INTER], pl.FP32],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    output_window: pld.DistributedTensor[[DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], pl.BF16],
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    ffn_window: pld.DistributedTensor[[DECODE_CAPACITY, D], pl.BF16],
    ffn_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
):
    compressed_token_rope_cos = pl.create_tensor([DECODE_CAPACITY, ROPE_DIM // 2], dtype=pl.FP32)
    compressed_token_rope_sin = pl.create_tensor([DECODE_CAPACITY, ROPE_DIM // 2], dtype=pl.FP32)
    positions = pl.create_tensor([DECODE_CAPACITY], dtype=pl.INT32)
    win_slot = pl.create_tensor([DECODE_CAPACITY], dtype=pl.INT64)
    win_indices = pl.create_tensor([DECODE_CAPACITY, BLOCK_SIZE], dtype=pl.INT32)
    full_slot = pl.create_tensor([DECODE_CAPACITY], dtype=pl.INT64)
    half_slot = pl.create_tensor([DECODE_CAPACITY], dtype=pl.INT64)
    advance_single_position(position_ids, attention_num_tokens, rank, positions)
    single_paged_rows(positions, c1a_index_block_table, c2a_index_block_table,
                      pl.cast(pl.tensor.dim(window_cache_pool, 0) // N_LAYERS - 1, pl.INT32),
                      win_slot, win_indices, full_slot, half_slot)
    encoder_hidden, encoder_pre_mix, token_cos, token_sin = decode_encoder(
                                                                engram_lookup, engram_wkv, engram_weight, engram_rotation, x_hc, pre_mix, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight, wq_a, q_norm_weight, wq_b, wkv, kv_norm_weight, attn_sink, wo_a, wo_b, swa_wo_a, swa_wo_b, freqs_cos, freqs_sin, compressed_token_rope_cos, compressed_token_rope_sin, win_slot, win_indices, window_cache_pool, window_cache_scale_pool, compressed_cache_pool, compressed_cache_scale_pool, token_to_req_indices, positions, index_cache_pool, index_cache_scale_pool, c2a_index_block_table, c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv, query_start_loc, state_block_table, state_cache_pool, compressor_norm_weight, half_slot, index_wk, index_norm_weight, index_wq_b, index_weights_proj, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight, gate_weight, correction_bias, routed_w1, routed_w2, routed_w3,  shared_w13, shared_w2, recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived, moe_num_tokens, attention_num_tokens, rank, wq_a_scale, wq_b_scale, wkv_scale, index_wq_b_scale, routed_w1_scale, routed_w2_scale, routed_w3_scale, shared_w1_scale, shared_w2_scale, shared_w3_scale, output_window, output_arrived, ffn_window, ffn_arrived,
                                                            )
    result = decode_decoder(
                 encoder_hidden, encoder_pre_mix, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight, wq_a, q_norm_weight, wq_b, wkv, kv_norm_weight, attn_sink, wo_a, wo_b, token_cos, token_sin, win_slot, win_indices, window_cache_pool, window_cache_scale_pool, compressed_cache_pool, compressed_cache_scale_pool, token_to_req_indices, positions, index_cache_pool, index_cache_scale_pool, c1a_index_block_table, c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv, query_start_loc, state_block_table, state_cache_pool, compressor_norm_weight, full_slot, index_wk, index_norm_weight, index_wq_b, index_weights_proj, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight, gate_weight, correction_bias, routed_w1, routed_w2, routed_w3,  shared_w13, shared_w2, recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived, moe_num_tokens, attention_num_tokens, rank, wq_a_scale, wq_b_scale, wkv_scale, index_wq_b_scale, routed_w1_scale, routed_w2_scale, routed_w3_scale, shared_w1_scale, shared_w2_scale, shared_w3_scale, output_window, output_arrived, ffn_window, ffn_arrived,
             )
    retire_prefill_signals(result, output_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE)
    retire_prefill_signals(result, ffn_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE)
    final_logits, final_sampled_ids = final_output(
        result, encoder_pre_mix, final_norm_weight, lm_head_weight,
        logit_row_indices, logits, sampled_ids,
        hidden_window, hidden_done, logits_window, logits_done,
        rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, 1, 1,
    )
    return final_logits, final_sampled_ids


@pl.jit.host
def l3_decode_fwd(
    engram_lookup: pl.Tensor[[EP_SIZE, 2, LOCAL_T_DYN, ENGRAM_K], pl.BF16],
    engram_wkv: pl.Tensor[[EP_SIZE, 2, ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    engram_weight: pl.Tensor[[EP_SIZE, 2, HC_MULT, D], pl.FP32],
    engram_rotation: pl.Tensor[[EP_SIZE, D // 32, 32, 32], pl.FP32],
    x_hc: pl.InOut[pl.Tensor[[EP_SIZE, LOCAL_T_DYN, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[EP_SIZE, LOCAL_T_DYN, HC_MULT], pl.FP32]],
    hc_attn_fn: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[EP_SIZE, N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[EP_SIZE, N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), Q_LORA], pl.FP32],
    q_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[EP_SIZE, N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), LOCAL_H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[EP_SIZE, N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), HEAD_DIM], pl.FP32],
    kv_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[EP_SIZE, N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[EP_SIZE, N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[EP_SIZE, N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    swa_wo_a: pl.Tensor[[EP_SIZE, SWA_LAYER_COUNT * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16],
    swa_wo_b: pl.Tensor[[EP_SIZE, SWA_LAYER_COUNT, LOCAL_O_WIDTH, D], pl.BF16],
    freqs_cos: pl.Tensor[[EP_SIZE, 2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[EP_SIZE, 2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    window_indices: pl.Tensor[[EP_SIZE, T_DYN, BLOCK_SIZE], pl.INT32],
    window_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.UINT8]
    ],
    window_cache_scale_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16]
    ],
    compressed_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // 2], pl.UINT8]
    ],
    compressed_cache_scale_pool: pl.InOut[
        pl.Tensor[
            [EP_SIZE, FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16
        ]
    ],
    token_to_req_indices: pl.Tensor[[EP_SIZE, T_DYN], pl.INT32],
    position_ids: pl.InOut[pl.Tensor[[EP_SIZE, T_DYN], pl.INT32]],
    index_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // 2], pl.UINT8]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8]
    ],
    c2a_index_block_table: pl.Tensor[[EP_SIZE, B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[EP_SIZE, B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[EP_SIZE, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c2a_compressor_wgate: pl.Tensor[[EP_SIZE, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c1a_compressor_wkv: pl.Tensor[[EP_SIZE, D, HEAD_DIM], pl.BF16],
    query_start_loc: pl.Tensor[[EP_SIZE, Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[EP_SIZE, B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[
        pl.Tensor[[EP_SIZE, FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]
    ],
    compressor_norm_weight: pl.Tensor[[EP_SIZE, KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[EP_SIZE, T_DYN], pl.INT64],
    index_wk: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16],
    index_norm_weight: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    index_wq_b_scale: pl.Tensor[
        [EP_SIZE, INDEX_SOURCE_COUNT * (1), INDEX_H * INDEX_DIM], pl.FP32
    ],
    index_weights_proj: pl.Tensor[[EP_SIZE, INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16],
    hc_ffn_fn: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[EP_SIZE, N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[EP_SIZE, N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[EP_SIZE, N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[EP_SIZE, N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[EP_SIZE, N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[
        [EP_SIZE, N_LAYERS * N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8
    ],
    routed_w1_scale: pl.Tensor[
        [EP_SIZE, N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32
    ],
    routed_w2: pl.Tensor[
        [EP_SIZE, N_LAYERS * N_LOCAL_EXPERTS, D, MOE_INTER], pl.INT8
    ],
    routed_w2_scale: pl.Tensor[
        [EP_SIZE, N_LAYERS * (N_LOCAL_EXPERTS * (1)), D], pl.FP32
    ],
    routed_w3: pl.Tensor[
        [EP_SIZE, N_LAYERS * N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8
    ],
    routed_w3_scale: pl.Tensor[
        [EP_SIZE, N_LAYERS * (N_LOCAL_EXPERTS * (1)), MOE_INTER], pl.FP32
    ],

    shared_w13: pl.Tensor[[EP_SIZE, N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[EP_SIZE, N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), D], pl.FP32],
    shared_w3_scale: pl.Tensor[[EP_SIZE, N_LAYERS * (1), MOE_INTER], pl.FP32],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    final_norm_weight: pl.Tensor[[EP_SIZE, D], pl.BF16],
    lm_head_weight: pl.Tensor[[EP_SIZE, VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Out[pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    execute_layers: ExecutionFlag = 1,
):
    """Run SWA with base RoPE and C2A/C1A with compressed-profile RoPE.

    freqs_cos/sin are resident full FP32 half-width tables with profile order
    base, compressed. Their row capacity is independent of T and must cover
    all active absolute positions. The encoder gathers token rows at p and
    C2A publication rows at p-1 for completed pairs, identity otherwise, once.
    C1A attention and publication reuse compressed token rows at p, including
    index keys. Shared row buffers remain live through decoder completion.

    The c2a_* and c1a_* metadata address separate compression families. At
    position p, their visible lengths include the current publication and
    equal (p+1)//2 and p+1. Incomplete C2A pairs use write slot -1.
    Page ids and slots are relative to each source's slice of the packed
    cache pools, with BLOCK_SIZE compressed rows per page. Sources within
    one family share a page mapping; the two families may use different
    page ids and table widths. Index and main KV caches share that mapping.
    Visible lengths are derived once on device from position_ids and reused
    across layers. Host paging helpers lower allocator tables into slots
    without allocating physical pages.

    token_to_req_indices is the single token-to-request map for both families.
    query_start_loc contains packed request offsets. Padding uses -1 for
    positions, request IDs and physical rows, and zero for visible lengths.
    Prefill uses the same named family tables and slots and derives lengths
    from separate encoder/replay token sequences. state_block_table contains
    source-local block IDs shared by the three C2A sources; block zero is valid,
    -1 is inactive.

    Window pools contain 40 equal layer slices. Compressed and index-key pools
    contain four M.kv_source_layer_ids slices; index-query weights retain eight
    M.index_source_layer_ids slices. C1A Reindex reads layer-20 keys. C2A state
    has three source slices, each with caller-owned request slots. Native
    prefill caches alias these pools by flattening their source/page dimensions.

    attention_num_tokens is per rank; TP peers supply equal group counts.
    Each TP4 group uses padded 80-row x_hc/pre_mix slabs and equal valid counts.
    Idle ranks use zero counts, -1 publication slots and empty query ranges;
    they still participate in EP collectives. Each new token starts from its
    embedding and identity pre-mix. After layer 39, final HC collapse and
    RMSNorm feed the TP-sharded LM head and greedy sampler. logit_row_indices
    selects up to MAX_LOGIT_ROWS rank-local rows; -1 produces zero logits and
    sampled ID zero, which the caller ignores, including on idle ranks.
    x_hc/pre_mix retain the final layer state; logits and sampled_ids are outputs.

    Retain cache allocations and page ownership until runtime completion, then
    commit lengths before the next call. Completed forwards clear MoE signals;
    use persistent=True with reset_persistent_windows=False for serialized calls.
    Reset a reused request slot in all C2A sources after its users complete. Restore or reset mutated state before retrying failed
    calls. Engram consumes host lookup rows; vision and DSpark require no inputs here.
    """
    x_hc.bind_dynamic(1, LOCAL_T_DYN)
    pre_mix.bind_dynamic(1, LOCAL_T_DYN)
    window_cache_pool.bind_dynamic(1, FWD_ORI_BLOCKS_DYN)
    window_cache_scale_pool.bind_dynamic(1, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(1, FWD_CMP_BLOCKS_DYN)
    compressed_cache_scale_pool.bind_dynamic(1, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(1, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(1, FWD_INDEX_BLOCKS_DYN)
    state_cache_pool.bind_dynamic(1, FWD_STATE_BLOCKS_DYN)
    c2a_compressed_slots.bind_dynamic(1, T_DYN)
    c1a_compressed_slots.bind_dynamic(1, T_DYN)
    c2a_index_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(2, FWD_C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, B_DYN)
    c1a_index_block_table.bind_dynamic(2, FWD_C1A_TABLE_DYN)
    position_ids.bind_dynamic(1, T_DYN)
    freqs_cos.bind_dynamic(2, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(2, ROPE_ROWS_DYN)
    recv_meta_buffer = pld.alloc_window_buffer([EP_SIZE, N_LOCAL_EXPERTS], dtype=pl.INT32)
    recv_x_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, D], dtype=pl.INT8)
    recv_weights_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
    arrived_buffer = pld.alloc_window_buffer([EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
    data_arrived_buffer = pld.alloc_window_buffer(
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32
    )
    routed_output_buffer = pld.alloc_window_buffer([MOE_TOKENS * TOPK, D], dtype=pl.BF16)
    combine_arrived_buffer = pld.alloc_window_buffer(
        [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32
    )
    output_window_buffer = pld.alloc_window_buffer([DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    output_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    ffn_window_buffer = pld.alloc_window_buffer([DECODE_CAPACITY, D], dtype=pl.BF16)
    ffn_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    head_hidden_buffer = pld.alloc_window_buffer([GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    head_hidden_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    head_logits_buffer = pld.alloc_window_buffer([MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
    head_logits_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        recv_meta = pld.window(recv_meta_buffer, [EP_SIZE, N_LOCAL_EXPERTS], dtype=pl.INT32)
        recv_x = pld.window(recv_x_buffer, [ROUTED_RECV_ROWS, D], dtype=pl.INT8)
        recv_weights = pld.window(recv_weights_buffer, [ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
        arrived = pld.window(arrived_buffer, [EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
        data_arrived = pld.window(
            data_arrived_buffer,
            [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD],
            dtype=pl.INT32,
        )
        routed_output = pld.window(routed_output_buffer, [MOE_TOKENS * TOPK, D], dtype=pl.BF16)
        combine_arrived = pld.window(
            combine_arrived_buffer,
            [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD],
            dtype=pl.INT32,
        )
        output_window = pld.window(output_window_buffer, [DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
        output_arrived = pld.window(output_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        ffn_window = pld.window(ffn_window_buffer, [DECODE_CAPACITY, D], dtype=pl.BF16)
        ffn_arrived = pld.window(ffn_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        head_hidden = pld.window(head_hidden_buffer, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
        head_hidden_done = pld.window(head_hidden_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        head_logits = pld.window(head_logits_buffer, [MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
        head_logits_done = pld.window(head_logits_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        if execute_layers != 0:
            l2_decode_fwd(
                engram_lookup[rank], engram_wkv[rank], engram_weight[rank], engram_rotation[rank],
                x_hc[rank], pre_mix[rank],
                hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], attn_norm_weight[rank],
                wq_a[rank], q_norm_weight[rank], wq_b[rank], wkv[rank], kv_norm_weight[rank], attn_sink[rank],
                wo_a[rank], wo_b[rank], swa_wo_a[rank], swa_wo_b[rank],
                freqs_cos[rank], freqs_sin[rank],
                window_slots[rank], window_indices[rank],
                window_cache_pool[rank], window_cache_scale_pool[rank],
                compressed_cache_pool[rank], compressed_cache_scale_pool[rank],
                token_to_req_indices[rank], position_ids[rank],
                index_cache_pool[rank], index_cache_scale_pool[rank],
                c2a_index_block_table[rank], c1a_index_block_table[rank],
                c2a_compressor_wkv[rank], c2a_compressor_wgate[rank], c1a_compressor_wkv[rank],
                query_start_loc[rank], state_block_table[rank], state_cache_pool[rank],
                compressor_norm_weight[rank], c2a_compressed_slots[rank], c1a_compressed_slots[rank],
                index_wk[rank], index_norm_weight[rank], index_wq_b[rank], index_weights_proj[rank],
                hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank],
                ffn_norm_weight[rank], gate_weight[rank], correction_bias[rank],
                routed_w1[rank], routed_w2[rank], routed_w3[rank],
                shared_w13[rank], shared_w2[rank],
                recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived,
                moe_num_tokens, attention_num_tokens, rank,
                wq_a_scale[rank], wq_b_scale[rank], wkv_scale[rank], index_wq_b_scale[rank],
                routed_w1_scale[rank], routed_w2_scale[rank], routed_w3_scale[rank],
                shared_w1_scale[rank], shared_w2_scale[rank], shared_w3_scale[rank],
                final_norm_weight[rank], lm_head_weight[rank], logit_row_indices[rank],
                logits[rank], sampled_ids[rank],
                head_hidden, head_hidden_done, head_logits, head_logits_done,
                output_window, output_arrived,
                ffn_window, ffn_arrived,
                device=rank,
            )
    return logits, sampled_ids


l3_device_step = l3_decode_fwd
