# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Sampling capabilities shared by request admission and worker routing.

Also carries the pure stop-token rule shared by host and device samplers
(moved here from the now-deleted stop_rules.py).
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SamplingCapabilities:
    prefill_stop_mask: Literal["host", "device"] = "host"
    decode_stop_mask: Literal["host", "device"] = "host"
    honor_min_tokens: bool = True
    greedy_only: bool = False

    def stop_mask_on_device(self, phase: Literal["prefill", "decode"]) -> bool:
        return getattr(self, f"{phase}_stop_mask") == "device"


def sampling_capabilities(executor_cls: str, num_speculative_tokens: int) -> SamplingCapabilities:
    """Declare the stop-mask path for each serving executor configuration."""
    if executor_cls == "PyptoDeepSeekV41A3Executor":
        if num_speculative_tokens:
            raise ValueError("A3 speculative decoding is unsupported")
        return SamplingCapabilities(greedy_only=True)
    if executor_cls == "PyptoDeepSeekV4DSparkExecutor":
        return SamplingCapabilities(prefill_stop_mask="device", decode_stop_mask="device")
    if executor_cls == "PyptoDeepSeekV4Executor":
        # The V4 MTP fused sampler does not yet accept a stop-token mask.
        return SamplingCapabilities(honor_min_tokens=num_speculative_tokens == 0)
    if executor_cls == "PyptoDeepSeekV41Executor":
        # The V4.1 DSpark target sampler does not yet accept a stop-token mask.
        return SamplingCapabilities(
            honor_min_tokens=num_speculative_tokens == 0,
            greedy_only=num_speculative_tokens == 5,
        )
    if executor_cls == "PyptoQwen14BExecutor":
        return SamplingCapabilities()
    raise ValueError(f"sampling capabilities are not declared for {executor_cls!r}")


def blocked_token_ids(
    stop_token_ids: tuple[int, ...], remaining_tokens: int, offset: int = 0
) -> tuple[int, ...]:
    """Tokens forbidden at a candidate position after ``offset`` drafts."""
    return stop_token_ids if offset < remaining_tokens else ()
