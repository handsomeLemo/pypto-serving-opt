# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Attention precision recorded by Ascend W8A8 checkpoint exporters."""

from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class AttentionFormat:
    input_dtype: str = "I8"
    rms_norm_eps: float = 1e-6

    @classmethod
    def from_metadata(cls, config, description):
        quant = config.get("quantization_config", {})
        declarations = {v for v in (quant.get("model_quant_type"), description.get("model_quant_type"))
                        if v is not None}
        if quant.get("quant_method") != "ascend" or declarations != {"W8A8_DYNAMIC"}:
            raise ValueError("checkpoint must use Ascend W8A8_DYNAMIC quantization")
        text = config["text_config"]
        formats = {description.get(f"layers.{layer}.attn.{name}.weight")
                   for layer in range(text["num_hidden_layers"]) for name in ("wq_a", "wkv")}
        if formats in ({"W8A8_DYNAMIC"}, {None}):
            # The original all-INT8 graph uses a fixed RMSNorm epsilon.
            return cls()
        if formats != {"FLOAT"}:
            raise ValueError("inconsistent Q-A/KV quantization in checkpoint description")
        eps = text["rms_norm_eps"]
        if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("invalid checkpoint RMSNorm epsilon")
        return cls("BF16", eps)

    @classmethod
    def read(cls, root):
        path = Path(root).expanduser()
        return cls.from_metadata(json.loads((path / "config.json").read_text()),
                                 json.loads((path / "quant_model_description.json").read_text()))
