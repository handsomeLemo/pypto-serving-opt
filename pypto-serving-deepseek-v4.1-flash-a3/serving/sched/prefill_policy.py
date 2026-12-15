# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pure short-first prefill ordering helpers.

Kept free of any ``torch`` / ``kv_cache`` import so the ordering rule can be
unit-tested without an NPU runtime. The scheduler adapts these helpers to its
own ``Request`` objects; here they only depend on a structural protocol.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, TypeVar

_T = TypeVar("_T", bound="_RequestLike")


class _RequestLike(Protocol):
    request_id: str
    num_prefill_tokens: int
    arrival_time: float


def short_first_sort_key(
    defer_count: Mapping[str, int],
    max_defer_steps: int,
    request: _RequestLike,
) -> tuple[int, float, float]:
    """Ordering key: aging-first, then length, then arrival order.

    A request deferred for ``>= max_defer_steps`` prefill waves is "aged" and
    sorts ahead of the rest, ordered oldest-first (arrival time) so the
    longest-waiting request is served first regardless of length. Non-aged
    requests keep short-prompt-first ordering with arrival-time tie-break.
    """
    if defer_count.get(request.request_id, 0) >= max_defer_steps:
        return (0, request.arrival_time, 0.0)
    return (1, float(request.num_prefill_tokens), request.arrival_time)


def reorder_waiting_short_first(
    waiting: Sequence[_T],
    defer_count: Mapping[str, int],
    max_defer_steps: int,
) -> list[_T]:
    """Return ``waiting`` ordered for admission, with aging protection.

    Short prompts (few ``num_prefill_tokens``) sort before long prompts so a
    long request at the head of the queue cannot delay the short requests
    behind it by consuming the per-DP prefill window first. Requests deferred
    for ``>= max_defer_steps`` prefill waves sort ahead of the rest, oldest
    first, so the longest-waiting request is served before newer arrivals.
    """
    return sorted(
        waiting,
        key=lambda request: short_first_sort_key(
            defer_count, max_defer_steps, request
        ),
    )
