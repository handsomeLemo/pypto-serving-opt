# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Short-first prefill ordering (pure; no torch / NPU dependency)."""

from dataclasses import dataclass

from serving.sched.prefill_policy import (
    reorder_waiting_short_first,
    short_first_sort_key,
)


@dataclass
class _Req:
    request_id: str
    num_prefill_tokens: int
    arrival_time: float


def _ids(requests) -> list[str]:
    return [r.request_id for r in requests]


def test_short_first_moves_long_head_behind_shorts():
    waiting = [
        _Req("long", 8192, 1.0),
        _Req("s1", 512, 2.0),
        _Req("s2", 512, 3.0),
        _Req("s3", 1024, 4.0),
    ]
    ordered = reorder_waiting_short_first(waiting, {}, max_defer_steps=8)
    assert _ids(ordered) == ["s1", "s2", "s3", "long"]


def test_equal_length_keeps_arrival_order():
    waiting = [
        _Req("a", 512, 10.0),
        _Req("b", 512, 5.0),
        _Req("c", 512, 7.0),
    ]
    ordered = reorder_waiting_short_first(waiting, {}, max_defer_steps=8)
    assert _ids(ordered) == ["b", "c", "a"]


def test_aging_moves_deferred_long_ahead_of_shorts():
    waiting = [
        _Req("old_long", 8192, 1.0),
        _Req("s1", 512, 2.0),
        _Req("s2", 512, 3.0),
    ]
    ordered = reorder_waiting_short_first(
        waiting, {"old_long": 8}, max_defer_steps=8
    )
    assert ordered[0].request_id == "old_long"


def test_short_first_sort_key_positions():
    assert short_first_sort_key({}, 8, _Req("x", 100, 1.0)) == (True, 100, 1.0)
    assert short_first_sort_key({"x": 8}, 8, _Req("x", 100, 1.0)) == (False, 100, 1.0)
