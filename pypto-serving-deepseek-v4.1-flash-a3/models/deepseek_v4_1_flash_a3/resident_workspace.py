# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Runtime heap sizing shared by the native graph pair and the service."""


def validate_ring2_mib(value):
    if value is not None and (type(value) is not int or value <= 0 or value & (value - 1)):
        raise ValueError("--resident-ring2-mib must be a positive power of two in MiB")


def resident_ring_heap(prefill_capacity, history_capacity, slab_rows, *, ring2_mib=None):
    from . import config as C  # Bind graph topology only after CLI configuration.

    validate_ring2_mib(ring2_mib)
    gib = 1024 ** 3
    # Beyond the full candidate pool a 128-query reindex can stage a 512 MiB
    # compact-key tensor while its producers and score buffers remain live.
    full_pool = C.FLASH.candidate_topk_blocks * C.FLASH.candidate_block_size
    long_reindex = history_capacity > full_pool and prefill_capacity >= 128
    if ring2_mib is None:
        # The wide TP1 receiver allocates the hidden payload from actual route counts.
        # A 2 GiB heap leaves room for its persistent EP communication window.
        compact_receive = C.TP_SIZE == 1 and slab_rows >= C.TP1_COMPACT_RECV_MIN_ROWS
        ring2_mib = 4096 if slab_rows >= 128 and not compact_receive else 2048
    return (4 * gib, 4 * gib, ring2_mib * 1024**2, (2 if long_reindex else 1) * gib)
