# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile the sequence-parallel mHC residual for a partially occupied TP slab."""

import pypto.language as pl
import torch

from golden import TensorSpec, run
from models.deepseek_v4_1_flash_a3.hc import D, HC_MULT, prefill_sp_post
from models.deepseek_v4_1_flash_a3.prefill_fwd import HC_DIM, _pad_moe_round_output


@pl.jit(auto_scope=False)
def _partial_slab(
    sublayer: pl.Tensor[[8, D], pl.BF16],
    residual: pl.Tensor[[8, HC_MULT, D], pl.FP32],
    post_mix: pl.Tensor[[8, HC_MULT], pl.FP32],
    residual_mix: pl.Tensor[[8, HC_MULT, HC_MULT], pl.FP32],
    next_pre: pl.InOut[pl.Tensor[[8, HC_MULT], pl.FP32]],
    output: pl.Out[pl.Tensor[[8, HC_MULT, D], pl.FP32]],
):
    prefill_sp_post(sublayer, residual, post_mix, residual_mix, output, next_pre, 1, 11)
    return next_pre, output


def test_partial_slab_lowers_with_runtime_worker_count(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    specs = [
        TensorSpec("sublayer", [8, D], torch.bfloat16),
        TensorSpec("residual", [8, HC_MULT, D], torch.float32),
        TensorSpec("post_mix", [8, HC_MULT], torch.float32),
        TensorSpec("residual_mix", [8, HC_MULT, HC_MULT], torch.float32),
        TensorSpec("next_pre", [8, HC_MULT], torch.float32),
        TensorSpec("output", [8, HC_MULT, D], torch.float32),
    ]
    result = run(
        _partial_slab, specs, compile_only=True,
        config={"backend_type": "a2a3", "execution_mode": False},
    )
    assert result.passed, result.error


@pl.jit(auto_scope=False)
def _pad_rounds(
    hidden: pl.InOut[pl.Tensor[[512, HC_DIM], pl.FP32]],
    pre: pl.InOut[pl.Tensor[[512, HC_MULT], pl.FP32]],
    counts: pl.Tensor[[8], pl.INT32],
):
    for slab in pl.range(8):
        active = pl.read(counts, [slab])
        if active < 32:
            begin = slab * 64 + 16
            ready = pl.system.task_dummy(deps=[])
            _pad_moe_round_output(hidden, pre, begin, 32, active, ready)
    return hidden, pre


def test_round_padding_preserves_mixes_and_adjacent_slabs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    counts = torch.tensor([0, 1, 2, 15, 16, 17, 31, 32], dtype=torch.int32)
    rows = torch.arange(1, 513, dtype=torch.float32)[:, None]
    hidden = rows.expand(-1, HC_DIM).contiguous()
    pre = rows * HC_MULT + torch.arange(HC_MULT)

    def reference(tensors):
        for slab, active in enumerate(counts.tolist()):
            begin = slab * 64 + 16
            tensors["hidden"][begin + active:begin + 32].zero_()
            if active == 0:
                tensors["pre"][begin + 16:begin + 32] = tensors["pre"][begin].clone()

    result = run(
        _pad_rounds, [TensorSpec("hidden", list(hidden.shape), hidden.dtype, init_value=hidden),
                      TensorSpec("pre", list(pre.shape), pre.dtype, init_value=pre),
                      TensorSpec("counts", [8], counts.dtype, init_value=counts)],
        golden_fn=reference, rtol=0, atol=0, config={"backend_type": "a2a3", "execution_mode": True},
    )
    assert result.passed, result.error
