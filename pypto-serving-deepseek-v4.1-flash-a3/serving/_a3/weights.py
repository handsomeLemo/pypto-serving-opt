# Copyright (c) PyPTO Contributors.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Checkpoint admission delegated to the model package (model is the source of truth).

The model's ``weights.Checkpoint`` owns every checkpoint contract: W8A8_DYNAMIC
quantization, the F8_E8M0 Engram scale decoding, the BF16/INT8 attention format
selection (``AttentionFormat.from_metadata``), tensor headers and rotation
pairing. Serving must not duplicate those rules; this adapter only forwards
the quantization gate and records identity for the run manifest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .source import KernelSource


class A3Checkpoint:
    """Wrap the model's Checkpoint for admission-time validation."""

    def __init__(self, directory, source: KernelSource):
        self.directory = Path(directory).resolve()
        self.source = source
        self.raw = json.loads((self.directory / "config.json").read_text())
        quant = self.raw.get("quantization_config", {})
        if quant.get("quant_method") != "ascend":
            raise ValueError("A3 requires an ascend/W8A8_DYNAMIC checkpoint; FP8/FP4 is incompatible")
        if quant.get("model_quant_type") not in (None, "W8A8_DYNAMIC"):
            raise ValueError("A3 requires an ascend/W8A8_DYNAMIC checkpoint; FP8/FP4 is incompatible")
        self.text = self.raw["text_config"]
        # Bind the topology to this checkpoint BEFORE importing model kernels:
        # importing any model module evaluates topology.current(), which
        # permanently binds the process topology and locks out a later
        # checkpoint-specific attention-format selection.
        source.topology.configure(4, None, 16, checkpoint=str(self.directory))
        # The model's Checkpoint performs every pairing check (attention format,
        # E8M0 Engram scales, rotation payloads, per-tensor headers).
        self.checkpoint = source.module("weights").Checkpoint(self.directory)

    @property
    def attention_format(self):
        return self.checkpoint.attention_format

    def validate(self):
        """Trigger the model's own full checkpoint validation; identity stays ours."""
        import os

        if os.environ.get("DSV41_TORCH_EAGER_EXECUTOR"):
            return dict(identity=self.identity(), validation="eager-mode metadata-only")
        receipt = dict(
            attention_format=str(getattr(self.checkpoint.attention_format, "input_dtype", "unknown")),
            weight_tensors=len(self.checkpoint.weight_map),
            identity=self.identity(),
            validation="delegated to models.deepseek_v4_1_flash_a3.weights.Checkpoint",
        )
        return receipt

    def identity(self):
        names = ("config.json", "quant_model_weights.safetensors.index.json", "tokenizer.json",
                 "quant_model_description.json", "aurora_export_manifest.json")
        return {name: hashlib.sha256((self.directory / name).read_bytes()).hexdigest()
                for name in names if (self.directory / name).is_file()}
