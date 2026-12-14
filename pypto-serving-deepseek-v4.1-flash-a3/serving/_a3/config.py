# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A3 topology and independent serving capacity controls."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .source import KernelSource


def resolve_engine_runtime(engine, runtime):
    """Apply A3 contracts to programmatic engines as well as the public CLI."""
    if engine.enable_prefix_cache:
        raise ValueError("A3 prefix caching is unsupported; set enable_prefix_cache=False")
    if runtime.num_speculative_tokens:
        raise ValueError("A3 speculative decoding is unsupported")
    # A3 worker is a FIFO single-result loop and the engine's depth-2 pipeline
    # never stages two steps into the resident image at once, so engine-level
    # async scheduling is contract-safe. Opt-in stays on EngineConfig.
    # async_scheduling (A3_ASYNC_SCHEDULING gate in _a3.cli).
    return replace(runtime, requires_homogeneous_prefill_decode=True, supports_async_scheduling=True)


@dataclass(frozen=True)
class A3Config:
    max_num_seqs: int
    max_context: int
    step_tokens: int
    chunk_tokens: int
    slots_per_dp: int
    dispatch_tokens_per_dp: int
    decode_capacity: int = 16
    dp: int = 4
    tp: int = 4
    ep: int = 16
    active_dp: int | None = None

    def __post_init__(self):
        if (self.dp, self.tp, self.ep) not in ((4, 4, 16),):
            raise ValueError("A3 resident driver requires DP4/TP4/EP16")
        for name in ("max_num_seqs", "max_context", "step_tokens", "chunk_tokens", "slots_per_dp",
                     "dispatch_tokens_per_dp"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.scheduled_dp) is not int or not 1 <= self.scheduled_dp <= self.dp:
            raise ValueError("Active DP partitions must fit the native topology")
        if self.max_num_seqs > self.scheduled_dp * self.slots_per_dp or self.slots_per_dp > 32:
            raise ValueError("A3 global capacity must fit at most 32 slots per DP partition")
        if self.chunk_tokens > min(self.dispatch_tokens_per_dp, self.step_tokens):
            raise ValueError("Prefill chunk exceeds the kernel dispatch or scheduling token budget")

    @classmethod
    def from_source(cls, source: KernelSource, *, max_num_seqs: int, max_context: int,
                    step_tokens: int, chunk_tokens: int | None = None, dp: int = 4, tp: int = 4, active_dp: int | None = None) -> A3Config:
        # Context limit and dispatch capacity are model-owned constants now.
        limit = source.config.FLASH.max_position_embeddings
        capacity = source.network_capacity()
        if type(max_context) is not int or not 0 < max_context <= limit:
            raise ValueError(f"A3 context must be in [1, {limit}], including generated tokens")
        active = dp if active_dp is None else active_dp
        if type(active) is not int or not 1 <= active <= dp:
            raise ValueError("Active DP partitions must fit the native topology")
        return cls(max_num_seqs, max_context, step_tokens,
                   min(capacity, step_tokens) if chunk_tokens is None else chunk_tokens,
                   (max_num_seqs + active - 1) // active, capacity, dp=dp, tp=tp, active_dp=active)

    @property
    def scheduled_dp(self):
        return self.dp if self.active_dp is None else self.active_dp

    @property
    def topology(self):
        return dict(dp=self.dp, tp=self.tp, ep=self.ep, pp=1, pcp=1, dcp=1)

    def rank_map(self, devices):
        if len(devices) != self.ep or len(set(devices)) != self.ep:
            raise ValueError("Require exactly 16 distinct allocated logical devices")
        return tuple(dict(rank=rank, dp_rank=rank // self.tp, tp_rank=rank % self.tp,
                          ep_owner=rank, device=device) for rank, device in enumerate(devices))

    def capacity_log(self):
        return (f"A3 capacity: per_active_dp={self.slots_per_dp}, native_dp={self.dp}, active_dp={self.scheduled_dp}, "
                f"global_max_num_seqs={self.max_num_seqs}, step_tokens={self.step_tokens}, "
                f"dispatch_tokens_per_dp={self.dispatch_tokens_per_dp}, chunk_tokens={self.chunk_tokens}, "
                f"context={self.max_context}")