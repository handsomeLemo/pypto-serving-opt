# Copyright (c) PyPTO Contributors.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Rank payload lowering retained for the resident session ABI.

The retired adapter lowered a 16-rank ``cache_ABI`` payload per dispatch for
the old lib's byte-arena kernel contract. The resident session now packs
metadata directly from the ledger through the model's own helpers, so this
module only preserves the runner ABI (a per-rank tuple) without the retired
kernel payload shape.
"""

from __future__ import annotations


def rank_metadata(source, cache_plan, ledger, chunks):
    """Validate the wave once; the resident session builds its own payloads."""
    config = ledger.config
    ledger.input_contract(tuple(chunks))  # Reject an over-capacity collective.
    return tuple({} for _ in range(config.ep))
