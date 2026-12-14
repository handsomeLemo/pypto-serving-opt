"""Exercise physical page compaction and multiple softmax stripes on a small cache."""

import os

import pypto.language as pl
import pytest
import torch

from golden import ScalarSpec, TensorSpec, run
from models.deepseek_v4_1_flash_a3.quant import dequantize_mxfp4_cache, dequantize_mxfp8_cache
from models.deepseek_v4_1_flash_a3.sparse_attention import (
    HEAD_DIM, INDEX_TOPK, LOCAL_H, _attend_selected_pages, _prefill_shared_budgets,
    golden_selected_attention,
)


ROWS = 35
PAGES = 9
PAGE = 128


@pl.jit(auto_scope=False)
def _budget_probe(cases: pl.Tensor[[5, 3], pl.INT32], output: pl.Out[pl.Tensor[[5, 3], pl.INT32]]):
    for row in pl.range(5):
        active = pl.read(cases, [row, 0])
        win = pl.cast(pl.read(cases, [row, 1]), pl.INDEX)
        cmp = pl.cast(pl.read(cases, [row, 2]), pl.INDEX)
        dense, compact, stripe = _prefill_shared_budgets(active, win, cmp)
        pl.write(output, [row, 0], pl.cast(dense, pl.INT32))
        pl.write(output, [row, 1], pl.cast(compact, pl.INT32))
        pl.write(output, [row, 2], pl.cast(stripe, pl.INT32))
    return output


def test_page_aligned_budget_includes_live_pipeline_and_stripe_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cases = torch.tensor([[8, 66, 258], [8192, 131, 515], [8192, 66, 1026],
                          [256, 129, 16386], [8192, 1048576, 1048576]], dtype=torch.int32)

    def reference(tensors):
        for i, (n, wp, cp) in enumerate(cases.tolist()):
            workers = min(n, 24)
            pipeline = workers * 3 * (128 * HEAD_DIM * 2 + LOCAL_H * (128 * 6 + HEAD_DIM * 4))
            remaining = 160 * 2**20 - 256 * 8 - 64 * 1024 - pipeline - 4*n
            banks = (wp + 2047)//2048 + (cp + 2047)//2048
            compact = remaining - 4 * (banks * 2048 * (workers + 2) + wp + cp + 2 + n * (128 + INDEX_TOPK))
            batch = min(n, (64 * 2**20) // (4 * LOCAL_H * HEAD_DIM))
            stripe = compact - batch * 4 * (LOCAL_H * (HEAD_DIM + 2) + 128 + INDEX_TOPK)
            tensors["output"][i] = torch.tensor([max(0, v)//(2*HEAD_DIM*PAGE)*PAGE
                                                 for v in (remaining, compact, stripe)])

    specs = [TensorSpec("cases", list(cases.shape), torch.int32, init_value=cases),
             TensorSpec("output", [5, 3], torch.int32)]
    device = os.environ.get("A3_TEST_DEVICE")
    result = run(_budget_probe, specs, golden_fn=reference,
                 config=dict(backend_type="a2a3", execution_mode=device is None, device_id=int(device or 0)))
    assert result.passed, result.error


@pl.jit(auto_scope=False)
def _selected_pages(
    q: pl.Tensor[[ROWS, LOCAL_H * HEAD_DIM], pl.BF16],
    wi: pl.Tensor[[ROWS, PAGE], pl.INT32],
    w: pl.Tensor[[PAGES, PAGE, 1, HEAD_DIM], pl.UINT8],
    ws: pl.Tensor[[PAGES, PAGE, 1, HEAD_DIM // 32], pl.BF16],
    ci: pl.Tensor[[ROWS, INDEX_TOPK], pl.INT32],
    c: pl.Tensor[[PAGES, PAGE, 1, HEAD_DIM // 2], pl.UINT8],
    cs: pl.Tensor[[PAGES, PAGE, 1, HEAD_DIM // 16], pl.BF16],
    sink: pl.Tensor[[LOCAL_H], pl.FP32],
    y: pl.Out[pl.Tensor[[ROWS, LOCAL_H * HEAD_DIM], pl.BF16]],
    workspace_pages: pl.Scalar[pl.INT32],
):
    ready = pl.system.task_dummy(deps=[])
    _attend_selected_pages(q, wi, w, ws, ci, c, cs, sink, y, ROWS, ready,
                           pl.cast(workspace_pages, pl.INDEX) * PAGE, 4 * PAGE)
    return y


@pytest.mark.parametrize("workspace_pages", [4, 2 * PAGES], ids=["striped", "shared"])
def test_disjoint_requests_masks_and_softmax_stripes(tmp_path, monkeypatch, workspace_pages):
    monkeypatch.chdir(tmp_path)
    gen = torch.Generator().manual_seed(20261202)
    q = (torch.randn(ROWS, LOCAL_H * HEAD_DIM, generator=gen) * 0.5).bfloat16()
    sink = torch.linspace(-4, 3, LOCAL_H)
    w = torch.randint(0, 256, (PAGES, PAGE, 1, HEAD_DIM), dtype=torch.uint8, generator=gen)
    w.masked_fill_(w.bitwise_and(127) == 127, 0)
    c = torch.randint(0, 256, (PAGES, PAGE, 1, HEAD_DIM // 2), dtype=torch.uint8, generator=gen)
    ws = torch.randint(1, 8, (PAGES, PAGE, 1, HEAD_DIM // 32), generator=gen).bfloat16() / 1024
    cs = torch.randint(1, 8, (PAGES, PAGE, 1, HEAD_DIM // 16), generator=gen).bfloat16() / 16
    wi = torch.randint(0, 3 * PAGE, (ROWS, PAGE), generator=gen, dtype=torch.int32)
    ci = torch.randint(0, 4 * PAGE, (ROWS, INDEX_TOPK), generator=gen, dtype=torch.int32)
    # The same directory worker sees rows from two disjoint requests. Keep
    # duplicates, holes within a key tile, source-only rows and a sink-only row.
    wi[24:] += 6 * PAGE
    ci[24:] += 5 * PAGE
    wi[:, 1] = wi[:, 0]
    ci[:, ::7] = -1
    wi[::4] = -1
    ci[::5] = -1
    # Equal endpoints alone do not prove a 128-row run. Make the middle key
    # dominate one head so that dropping its mask or substituting it is visible.
    wi[1:4] = PAGE + 17 + torch.arange(PAGE)
    middle = int(wi[1, 63])
    wi[2, 63] = -1
    wi[3, 63] = wi[3, 62]
    w.view(-1, HEAD_DIM)[middle] = 0x60  # E4M3FN 32.0
    ws.view(-1, HEAD_DIM // 32)[middle] = 1 / 32
    q[1:4, :HEAD_DIM] = 4
    ci[1:4] = -1
    values = dict(q=q, wi=wi, w=w, ws=ws, ci=ci, c=c, cs=cs, sink=sink)

    def reference(tensors):
        w_bf16 = dequantize_mxfp8_cache(w.view(torch.float8_e4m3fn), ws).bfloat16()
        c_bf16 = dequantize_mxfp4_cache(c, cs, 16, "bf16").bfloat16()
        expected = golden_selected_attention(q.view(ROWS, LOCAL_H, HEAD_DIM), w_bf16, wi,
                                             c_bf16, ci, sink, key_tile=128)
        tensors["y"][:] = expected.flatten(1)

    def check(actual, expected, **_):
        torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.03)
        assert torch.count_nonzero(actual[0]) == 0
        return True, ""

    specs = [TensorSpec(n, list(t.shape), t.dtype, init_value=t) for n, t in values.items()]
    specs.append(TensorSpec("y", list(q.shape), q.dtype))
    specs.append(ScalarSpec("workspace_pages", torch.int32, workspace_pages))
    device = os.environ.get("A3_TEST_DEVICE")
    result = run(_selected_pages, specs, golden_fn=reference, compare_fn={"y": check},
                 config=dict(backend_type="a2a3", execution_mode=device is None, device_id=int(device or 0)))
    assert result.passed, result.error
