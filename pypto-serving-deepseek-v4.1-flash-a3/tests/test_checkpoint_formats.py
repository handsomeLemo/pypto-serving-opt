# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Regression checks for mixed-precision ModelScope exports."""

import json
import struct
import subprocess
import sys

import pytest
import torch

from models.deepseek_v4_1_flash_a3.checkpoint_format import AttentionFormat
from models.deepseek_v4_1_flash_a3.weights import Checkpoint, forward_weight_layouts


def test_mixed_projection_layouts_and_metadata():
    config = {"quantization_config": {"quant_method": "ascend"},
              "text_config": {"num_hidden_layers": 2, "rms_norm_eps": 1e-20}}
    description = {"model_quant_type": "W8A8_DYNAMIC"}
    for layer in range(2):
        for name in ("wq_a", "wkv"):
            description[f"layers.{layer}.attn.{name}.weight"] = "FLOAT"
    precision = AttentionFormat.from_metadata(config, description)
    assert precision == AttentionFormat("BF16", 1e-20)
    layouts = forward_weight_layouts(attention_format=precision)
    for name in ("wq_a", "wkv"):
        shape, dtype = layouts[name]
        assert shape[-2:] == (16, 16) and dtype == torch.bfloat16
    assert layouts["wq_b"][0][-2:] == (16, 32)
    assert layouts["wq_b"][1] == torch.int8
    description["layers.1.attn.wkv.weight"] = "W8A8_DYNAMIC"
    with pytest.raises(ValueError, match="inconsistent Q-A/KV"):
        AttentionFormat.from_metadata(config, description)


def test_e8m0_selected_rows_match_float32_encoding(tmp_path):
    name = "layers.1.engram.embed.scale"
    header = json.dumps({name: {"dtype": "F8_E8M0", "shape": [3, 2], "data_offsets": [0, 6]}}).encode()
    header += b" " * (-len(header) % 8)
    shard = tmp_path / "scale.safetensors"
    shard.write_bytes(struct.pack("<Q", len(header)) + header + bytes([0, 1, 126, 127, 254, 255]))
    checkpoint = Checkpoint.__new__(Checkpoint)
    checkpoint.root = tmp_path
    checkpoint.weight_map = {name: shard.name}
    checkpoint._headers = {}
    checkpoint._row_tables = {}
    expected = torch.tensor([[2.**-127, 2.**-126], [0.5, 1.0], [2.**127, float("nan")]])
    rows = torch.tensor([[2, 0], [0, 1]])
    torch.testing.assert_close(checkpoint.tensor_rows(name, rows), expected[rows], rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(checkpoint.tensor(name), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("request_slots,history_pool_pages", [(1, 2), (32, 8)])
def test_graph_reuse_checks_projection_precision(tmp_path, request_slots, history_pool_pages):
    from models.deepseek_v4_1_flash_a3.driver import load_manifest, manifest

    precision = AttentionFormat("BF16", 1e-20)
    info = manifest("prefill", 256, 256, request_slots=request_slots,
                    history_pool_pages=history_pool_pages, attention_format=precision)
    (tmp_path / "a3_manifest.json").write_text(json.dumps(info))
    assert load_manifest(tmp_path, mode="prefill", request_slots=request_slots, attention_format=precision) == info
    assert info["history_pool_pages"] == history_pool_pages
    with pytest.raises(ValueError, match="incompatible qa_kv_dtype"):
        load_manifest(tmp_path, mode="prefill", request_slots=request_slots, attention_format=AttentionFormat())
    with pytest.raises(ValueError, match="incompatible rms_norm_eps"):
        load_manifest(tmp_path, mode="prefill", request_slots=request_slots,
                      attention_format=AttentionFormat("BF16", 1e-6))


def test_compile_pair_preserves_checkpoint_and_packed_geometry(tmp_path, monkeypatch):
    from models.deepseek_v4_1_flash_a3 import driver

    commands = []
    monkeypatch.setattr(driver.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))
    checkpoint = tmp_path / "ModelScope checkpoint"
    driver.compile_generation_graphs(
        tmp_path / "prefill", tmp_path / "decode", devices="0,1,2,3", context=1048576,
        prefill_capacity=256, prefill_slab_rows=64, decode_capacity=32, request_slots=32,
        window_chunk_capacity=256, history_pool_pages=8192, checkpoint=checkpoint,
    )
    assert len(commands) == 2
    for cmd in commands:
        options = dict(zip(cmd[4::2], cmd[5::2]))
        assert options["--checkpoint"] == str(checkpoint)
        assert options["--history-pool-pages"] == "8192"
        assert options["--request-slots-per-dp"] == "32"
        assert options["--context-capacity"] == "1048576"
        assert options["--swa-chunk-capacity"] == "256"
    assert commands[1][-2:] == ["--decode-capacity", "32"]


@pytest.mark.parametrize("module", ["verify_long_context", "verify_packed_history"])
def test_validation_cli_selects_checkpoint_before_binding_kernels(tmp_path, module):
    (tmp_path / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "ascend"},
        "text_config": {"num_hidden_layers": 1, "rms_norm_eps": 1e-20},
    }))
    (tmp_path / "quant_model_description.json").write_text(json.dumps({
        "model_quant_type": "W8A8_DYNAMIC",
        "layers.0.attn.wq_a.weight": "FLOAT", "layers.0.attn.wkv.weight": "FLOAT",
    }))
    script = """
import runpy, sys
module, checkpoint = sys.argv[1:]
sys.argv = [module, '--checkpoint', checkpoint, '--help']
try:
    runpy.run_module('models.deepseek_v4_1_flash_a3.' + module, run_name='__main__')
except SystemExit as error:
    assert error.code == 0
from models.deepseek_v4_1_flash_a3 import config as C
assert C.ATTENTION_FORMAT.input_dtype == 'BF16'
assert C.ATTENTION_FORMAT.rms_norm_eps == 1e-20
"""
    result = subprocess.run([sys.executable, "-c", script, module, str(tmp_path)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
