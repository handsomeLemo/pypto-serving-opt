# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import logging
import os
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto

from serving._support.config_types import KVCacheGroupSpec
from serving.constraints import ConstraintSpec
from serving.memory.kv_cache import KVCacheCapacityError, KvCacheManager
from serving.sched.prefill_policy import reorder_waiting_short_first
from serving.sched.prefill_plan import PlannerConfig, RequestSpec, plan
from serving.sched.phase_cost import PhaseCostModel, choose

# A3 model-side per-partition dispatch limit (models/deepseek_v4_1_flash_a3/config.py
# PREFILL_MAX_TOKENS). The A5 4096 contract is superseded: the A3 native graphs
# compile and validate at 8192-token prefill capacity, and the A3 session caps
# every dispatch at A3Config.dispatch_tokens_per_dp = 8192.
MAX_PREFILL_TOKENS_PER_DP = 8192
_MAX_REQUESTS_PER_DP = 12
_DP_SIZE = 4


def _validate_dp_capacity(partitions, token_counts, *, phase, dp_size):
    """Mirror of the A5 model-side dispatch-capacity contract (npu_runner.py:779).

    Enforces the per-DP request-count and prefill-token bounds that the model
    layer owns, independent of any scheduler-side batching choice.
    """
    requests = [0] * dp_size
    tokens = [0] * dp_size
    for partition, count in zip(partitions, token_counts):
        if type(partition) is not int or not 0 <= partition < dp_size:
            raise ValueError(f"requests require an explicit DP cache partition in [0, {dp_size})")
        requests[partition] += 1
        tokens[partition] += count
    if any(count > _MAX_REQUESTS_PER_DP for count in requests):
        raise ValueError("V4.1 lib supports at most 12 requests per DP partition")
    if phase == "prefill" and any(count > MAX_PREFILL_TOKENS_PER_DP for count in tokens):
        raise ValueError(
            f"V4.1 A3 lib supports at most {MAX_PREFILL_TOKENS_PER_DP} prefill tokens per DP partition"
        )


logger = logging.getLogger(__name__)


class RequestStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    PREEMPTED = auto()
    FINISHED_EOS = auto()
    FINISHED_LENGTH = auto()
    FINISHED_STOP = auto()
    FINISHED_ABORTED = auto()
    FINISHED_PREFILL = auto()

    @property
    def is_finished(self) -> bool:
        return self in (
            RequestStatus.FINISHED_EOS,
            RequestStatus.FINISHED_LENGTH,
            RequestStatus.FINISHED_STOP,
            RequestStatus.FINISHED_ABORTED,
            RequestStatus.FINISHED_PREFILL,
        )


class RequestQueueFull(ValueError):
    """The configured active-plus-waiting admission capacity is exhausted."""


@dataclass
class SchedulerConfig:
    dp_rank: int = 0
    max_num_running_reqs: int = 32
    max_num_scheduled_tokens: int = 4096
    long_prefill_token_threshold: int = 2048
    max_prefill_tokens_per_request: int | None = None
    prefill_chunk_size_choices: tuple[int, ...] = ()
    max_seq_len: int = 4096
    # Feature flags
    enable_prefix_cache: bool = True
    enable_chunk_prefill: bool = True
    num_speculative_tokens: int = 0
    supports_chunked_prefill_with_speculation: bool = True
    speculative_prefix_cache_replay_tokens: int = 0
    requires_homogeneous_prefill_decode: bool = False
    # Async (pipelined) scheduling: schedule step N+1 before step N's sampled
    # token returns, advancing request state optimistically via placeholders.
    async_scheduling: bool = False
    # Prefill-only execution retains cache until explicitly finished.
    stop_after_prefill: bool = False
    # Bounded backlog beyond active slots; None preserves unbounded admission.
    max_num_waiting_reqs: int | None = None
    # Packed prefill admission (A3_PACKED_PREFILL=1): one prefill collective
    # advances every DP group, each group bounded by its own
    # --max-num-batched-tokens window. The step-level admission budget
    # scales with the DP count so a fresh burst is admitted in one step
    # instead of being throttled by a single group's window.
    dp_size: int = 1
    packed_prefill_admission: bool = False
    # Backfill admission (A3_PACKED_PREFILL_BACKFILL=1): a busy DP group's
    # window slack (window minus its in-flight chunk) may admit new
    # requests in the same wave instead of idling until the backlog
    # drains. Off preserves the demand-proportional status quo.
    packed_prefill_backfill: bool = False
    # Packed prefill per-DP token budgets (A3_PACKED_PREFILL_DP_BUDGETS):
    # dp rank -> per-step prefill token budget. Listed groups override the
    # uniform window/dp split; unlisted groups keep the even share.
    packed_prefill_dp_budgets: dict[int, int] | None = None
    # Short-first prefill ordering (A3 --a3-prefill-policy=mixed_sjf): reorder
    # the waiting queue in prefill waves so short prompts complete prefill
    # before long prompts that would otherwise consume the per-DP window first.
    # "legacy" (default) keeps FIFO admission order.
    prefill_policy: str = "legacy"
    # Aging guard for the short-first policy: a request deferred for this many
    # prefill waves jumps the queue so a continuous stream of short prompts
    # cannot starve a long prompt.
    prefill_sjf_max_defer_steps: int = 3
    # P/D phase selection (A3_PHASE_POLICY): "legacy" keeps the round-robin
    # tie-break; "adaptive" picks prefill/decode by measured step cost with a
    # prefill anti-starvation urgency term (age vs ttft_target).
    phase_policy: str = "legacy"
    phase_cost_ewma_alpha: float = 0.1
    phase_cost_min_samples: int = 8
    # Cold start: the first N confirmed steps per phase are discarded, since a
    # cold NPU/model can be several times slower than steady state.
    phase_cost_warmup_steps: int = 8
    # Prefill is learned only from steps packing at least this fraction of the
    # step budget, so per-token cost reflects a real (full) step, not one whose
    # fixed overhead dominates.
    phase_cost_min_prefill_frac: float = 0.5
    phase_ttft_target_ms: float = 0.0
    phase_deadband: float = 0.05
    # KV-cache admission watermark (A3_PHASE_KV_WATERMARK): when cache
    # utilization reaches this fraction, waiting prefill admission is deferred
    # so running decode can finish and free blocks instead of forcing preemption.
    # Only gates NEW prefill admission, never running prefill completion.
    phase_kv_watermark: float = 0.9

    def step_token_budget(self) -> int:
        """Per-step admission token budget.

        Legacy single-image layout: --max-num-batched-tokens gates the whole
        step. Packed prefill: every DP group advances in the same collective,
        so the budget scales with the DP count while each group keeps its
        own --max-num-batched-tokens window.
        """
        budget = self.max_num_scheduled_tokens
        if self.packed_prefill_admission:
            budget *= max(self.dp_size, 1)
        return budget

    @property
    def per_dp_prefill_window(self) -> int:
        """Per-DP-group prefill token share per step (packed prefill).

        --max-num-batched-tokens divided evenly across the DP groups: each
        group's prefill requests share window/dp tokens per collective, so
        all groups progress together instead of one group monopolizing
        the step budget.
        """
        return self.max_num_scheduled_tokens // max(self.dp_size, 1)

    def dp_prefill_budget(self, dp: int) -> int:
        """Per-DP-group prefill token budget for one step (packed prefill).

        Explicit per-group budgets (A3_PACKED_PREFILL_DP_BUDGETS="0:8192,1:4096")
        override the uniform window/dp split for the listed groups;
        unlisted groups keep the even share.
        """
        budgets = self.packed_prefill_dp_budgets
        if budgets and dp in budgets:
            return budgets[dp]
        return self.per_dp_prefill_window

    def __post_init__(self) -> None:
        if not isinstance(self.dp_size, int) or isinstance(self.dp_size, bool) or self.dp_size < 1:
            raise ValueError("dp_size must be a positive integer")
        budgets = self.packed_prefill_dp_budgets
        if budgets is not None:
            if not isinstance(budgets, dict) or not budgets:
                raise ValueError(
                    "packed_prefill_dp_budgets must be a non-empty mapping when specified")
            for dp, budget in budgets.items():
                if not 0 <= dp < self.dp_size:
                    raise ValueError(
                        f"packed_prefill_dp_budgets dp {dp} outside [0, {self.dp_size})")
                if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
                    raise ValueError(
                        f"packed_prefill_dp_budgets[{dp}] must be a positive integer")
        if self.prefill_policy not in ("legacy", "mixed_sjf", "grouped"):
            raise ValueError("prefill_policy must be 'legacy', 'mixed_sjf', or 'grouped'")
        if (
            not isinstance(self.prefill_sjf_max_defer_steps, int)
            or isinstance(self.prefill_sjf_max_defer_steps, bool)
            or self.prefill_sjf_max_defer_steps < 1
        ):
            raise ValueError("prefill_sjf_max_defer_steps must be a positive integer")
        if self.max_num_waiting_reqs is not None and (
            type(self.max_num_waiting_reqs) is not int or self.max_num_waiting_reqs < 0
        ):
            raise ValueError("max_num_waiting_reqs must be a non-negative integer or None")
        if (
            not isinstance(self.speculative_prefix_cache_replay_tokens, int)
            or isinstance(self.speculative_prefix_cache_replay_tokens, bool)
        ):
            raise ValueError("speculative_prefix_cache_replay_tokens must be a non-boolean integer")
        if self.num_speculative_tokens < 0:
            raise ValueError("num_speculative_tokens must be non-negative")
        if self.speculative_prefix_cache_replay_tokens < 0:
            raise ValueError("speculative_prefix_cache_replay_tokens must be non-negative")
        if self.num_speculative_tokens + 1 > self.max_num_scheduled_tokens:
            raise ValueError(
                "max_num_scheduled_tokens must fit one decode token plus "
                "num_speculative_tokens"
            )
        if (
            self.max_prefill_tokens_per_request is not None
            and self.max_prefill_tokens_per_request <= 0
        ):
            raise ValueError("max_prefill_tokens_per_request must be positive when specified")
        valid_prefill_chunk_size = (
            isinstance(self.long_prefill_token_threshold, int)
            and not isinstance(self.long_prefill_token_threshold, bool)
            and self.long_prefill_token_threshold in self.prefill_chunk_size_choices
        )
        if self.prefill_chunk_size_choices and not valid_prefill_chunk_size:
            choices = ", ".join(str(size) for size in self.prefill_chunk_size_choices)
            raise ValueError(
                f"long_prefill_token_threshold must be one of ({choices}), "
                f"got {self.long_prefill_token_threshold}"
            )

    def validate_cache_groups(self, groups: Sequence[KVCacheGroupSpec]) -> None:
        """Require enough replay to rebuild non-EAGLE rolling history."""
        if (
            not groups
            or not self.enable_prefix_cache
            or self.num_speculative_tokens <= 0
            or any(group.is_eagle_group for group in groups)
        ):
            return
        minimum_replay = max(1, *(group.sliding_window or 0 for group in groups))
        if self.speculative_prefix_cache_replay_tokens < minimum_replay:
            raise ValueError(
                "Grouped speculative/MTP prefix caching requires an EAGLE cache group "
                f"or speculative_prefix_cache_replay_tokens >= {minimum_replay} "
                "to rebuild the full rolling window"
            )


@dataclass
class Request:
    request_id: str
    prompt_token_ids: list[int]
    max_new_tokens: int
    min_tokens: int = 0
    arrival_time: float = field(default_factory=time.time)
    status: RequestStatus = RequestStatus.WAITING
    num_computed_tokens: int = 0
    output_token_ids: list[int] = field(default_factory=list)
    stop_strings: tuple[str, ...] = ()
    eos_token_id: int | None = None
    ignore_eos: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int | None = None
    seed: int | None = None
    constraint_spec: ConstraintSpec | None = None
    cached_block_ids: list[int] = field(default_factory=list)
    allocated_block_ids: list[int] = field(default_factory=list)
    allocated_group_block_ids: dict[str, list[int]] = field(default_factory=dict)
    cache_partition: int | None = None
    block_hashes: list[bytes] = field(default_factory=list)
    group_block_hashes: dict[str, list[bytes]] = field(default_factory=dict)
    num_blocks_cached: int = 0  # Track how many blocks have been published to prefix cache
    num_group_blocks_cached: dict[str, int] = field(default_factory=dict)
    # Fixed from the complete prompt, not the latest confirmed/in-flight chunk.
    # Externally populated requests keep their allocator-owned checkpoint policy.
    group_checkpoint_boundary: int | None = None
    # Earliest valid KV position after a model skips the beginning of a
    # prefill chunk. Keep this across decode so partial pages stay unpublished.
    group_cache_valid_from: dict[str, int] = field(default_factory=dict)
    prefix_cache_metrics_recorded: bool = False
    # Async scheduling: tokens scheduled optimistically but not yet sampled.
    # Stands in for output tokens still in flight so the next schedule() advances
    # correctly; decremented as real tokens are applied in update_from_output.
    num_output_placeholders: int = 0
    # Async scheduling must not turn a terminal prefill into a decode wave until
    # the worker has initialized request-local decode state and confirmed the
    # prefill result.  This is a per-request barrier, so unrelated ready requests
    # can continue to use the depth-2 pipeline.
    terminal_prefill_in_flight: bool = False
    prefill_complete: bool = False
    scheduling_held: bool = False
    cache_reservation_id: str = ""
    requires_initial_step: bool = False
    num_replay_tokens: int = 0

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_prefill_tokens(self) -> int:
        return self.num_prompt_tokens + self.num_replay_tokens

    @property
    def prefill_token_ids(self) -> list[int]:
        if self.num_replay_tokens:
            return self.prompt_token_ids + self.output_token_ids[:self.num_replay_tokens]
        return self.prompt_token_ids

    @property
    def num_tokens(self) -> int:
        # Placeholders count as (not-yet-materialised) output tokens so that
        # num_new_tokens_needed and is_prefill stay consistent when the next step
        # is scheduled before the in-flight token has been appended.
        return self.num_prompt_tokens + len(self.output_token_ids) + self.num_output_placeholders

    @property
    def num_new_tokens_needed(self) -> int:
        return self.num_tokens - self.num_computed_tokens

    @property
    def is_prefill(self) -> bool:
        return self.num_computed_tokens < self.num_prefill_tokens

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids


@dataclass
class ScheduledRequest:
    request: Request
    num_new_tokens: int
    is_prefill: bool
    num_computed_tokens: int = 0
    block_ids: list[int] = field(default_factory=list)
    block_ids_by_group: dict[str, list[int]] = field(default_factory=dict)
    cache_partition: int | None = None
    resumed_from_preemption: bool = False
    group_blocks_retained: bool = False


@dataclass
class SchedulerOutput:
    scheduled_requests: list[ScheduledRequest] = field(default_factory=list)
    preempted_requests: list[Request] = field(default_factory=list)
    rejected_requests: dict[str, str] = field(default_factory=dict)
    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0
    prefix_cache_queries: int = 0
    prefix_cache_hits: int = 0
    prefix_cache_query_tokens: int = 0

    @property
    def is_empty(self) -> bool:
        return len(self.scheduled_requests) == 0


@dataclass
class RequestOutput:
    request_id: str
    new_token_id: int | None = None
    finished: bool = False
    finish_reason: str = ""
    num_output_tokens: int | None = None
    prefill_finished: bool = False


_PREFILL_BUDGET_EPSILON = 1


def split_prefill_budgets(demand: dict[int, int], budget: int) -> dict[int, int]:
    """Demand-proportional split of one step's prefill token budget.

    Contention-free groups get their full demand; groups with no prefill
    backlog get no budget. Under contention the window splits by demand
    share so every group progresses at the same token rate.

    Per-DP hard cap (12-09 fix): the A3 lib's dispatch contract allows at
    most MAX_PREFILL_TOKENS_PER_DP prefill tokens per partition per step
    (_validate_dp_capacity). Without the cap, a single hot partition's
    proportional share can exceed the cap (e.g. all 12 concurrent 8K
    requests on one partition -> share = 32768) and the validator aborts
    the engine loop with a ValueError. Clamp every share.
    """
    total = sum(demand.values())
    if total and total > budget:
        budgets = {
            dp: max(_PREFILL_BUDGET_EPSILON, budget * d // total)
            for dp, d in demand.items()
        }
    else:
        budgets = dict(demand)
    return {
        dp: min(share, MAX_PREFILL_TOKENS_PER_DP)
        for dp, share in budgets.items()
    }


class Scheduler:
    """Continuous batching scheduler with chunked prefill and preemption."""

    def __init__(self, config: SchedulerConfig, kv_cache_manager: KvCacheManager) -> None:
        self.config = config
        self.kv_cache_manager = kv_cache_manager
        self.config.validate_cache_groups(self.kv_cache_manager.group_specs)
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.requests: dict[str, Request] = {}
        # Per-request consecutive prefill-wave deferrals for the short-first
        # policy; reset on admission, used as the aging guard.
        self._sjf_defer_count: dict[str, int] = {}
        # Kernels with a homogeneous P/D contract keep each external dispatch
        # in one phase. Rotate the preferred phase so a long
        # chunked prefill cannot starve already-ready decode work (and vice
        # versa). Decode goes first when both kinds of work initially coexist.
        self._next_grouped_cache_phase = "decode"
        self.phase_cost = PhaseCostModel(
            alpha=self.config.phase_cost_ewma_alpha,
            min_samples=self.config.phase_cost_min_samples,
            warmup_steps=self.config.phase_cost_warmup_steps,
            min_prefill_frac=self.config.phase_cost_min_prefill_frac,
        )

    def add_request(self, request: Request) -> None:
        previous = self.requests.get(request.request_id)
        if previous is not None and not previous.status.is_finished:
            raise ValueError(f"request {request.request_id!r} is already active")
        if self.config.max_num_waiting_reqs is not None:
            limit = self.config.max_num_running_reqs + self.config.max_num_waiting_reqs
            active = sum(not item.status.is_finished for item in self.requests.values())
            if active >= limit:
                raise RequestQueueFull(f"request capacity exhausted: active limit "
                                       f"{self.config.max_num_running_reqs}, waiting limit "
                                       f"{self.config.max_num_waiting_reqs}")
        prompt_len = len(request.prompt_token_ids)
        max_seq_len = self.config.max_seq_len
        if prompt_len > max_seq_len:
            # vLLM-style: reject rather than silently truncate. A prompt that
            # cannot fit max_seq_len can never be served, so failing loudly is
            # safer than silently dropping the tail of the prompt.
            raise ValueError(
                f"Request {request.request_id} prompt length {prompt_len} "
                f"exceeds max_seq_len {max_seq_len}; request rejected."
            )
        # Cap generation so prompt + generated tokens never exceed max_seq_len
        # (vLLM-style: effective max_tokens = max_seq_len - prompt_len). This
        # keeps every request within the KV-cache capacity budgeted per request
        # and avoids overflow-driven preemption.
        remaining = max_seq_len - prompt_len
        if remaining <= 0:
            raise ValueError(
                f"Request {request.request_id} prompt length {prompt_len} "
                f"leaves no room for generation within max_seq_len {max_seq_len}; "
                f"request rejected."
            )
        if request.max_new_tokens > remaining:
            logger.warning(
                "Request %s: capping max_new_tokens %d -> %d to fit max_seq_len %d "
                "(prompt_len=%d).",
                request.request_id, request.max_new_tokens, remaining,
                max_seq_len, prompt_len,
            )
            request.max_new_tokens = remaining
        if request.min_tokens > request.max_new_tokens:
            raise ValueError(
                f"Request {request.request_id} min_tokens {request.min_tokens} exceeds "
                f"available generation tokens {request.max_new_tokens}"
            )
        if not self.config.enable_prefix_cache:
            rejection = self._single_prefill_rejection(request)
            if rejection is not None:
                raise ValueError(rejection)
        if self.config.enable_prefix_cache:
            if self.kv_cache_manager.has_groups:
                request.group_checkpoint_boundary = self.kv_cache_manager.group_prefix_cache_boundary(
                    request.num_prompt_tokens,
                    replay_tokens=self.config.speculative_prefix_cache_replay_tokens,
                )
                request.group_block_hashes = self.kv_cache_manager.compute_group_block_hashes(
                    request.prompt_token_ids
                )
            else:
                request.block_hashes = self.kv_cache_manager.compute_block_hashes(
                    request.prompt_token_ids
                )
        request.status = RequestStatus.WAITING
        self.waiting.append(request)
        self.requests[request.request_id] = request

    def admit_prefilled(
        self,
        *,
        reservation_id: str,
        request_id: str,
        prompt_token_ids: list[int],
        first_token: int,
        max_new_tokens: int,
        min_tokens: int = 0,
        ignore_eos: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        seed: int | None = None,
        stop_strings: tuple[str, ...] = (),
        eos_token_id: int | None = None,
        constraint_spec: ConstraintSpec | None = None,
    ) -> tuple[Request, RequestOutput]:
        """Admit an externally populated cache lease without replaying Prefill."""
        if request_id in self.requests:
            raise ValueError(f"request {request_id!r} already exists in the scheduler")
        reservation = self.kv_cache_manager.group_cache_reservation(reservation_id)
        if reservation is None or reservation.request_id != request_id:
            raise ValueError("Decode adoption does not match the cache reservation")
        if len(prompt_token_ids) + max_new_tokens > reservation.token_capacity:
            raise ValueError("Decode request exceeds its cache reservation capacity")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if not 0 <= min_tokens <= max_new_tokens:
            raise ValueError("min_tokens must be within the generation limit")
        reservation = self.kv_cache_manager.adopt_group_cache(reservation_id)
        request = Request(
            request_id=request_id,
            prompt_token_ids=list(prompt_token_ids),
            max_new_tokens=max_new_tokens,
            min_tokens=min_tokens,
            ignore_eos=ignore_eos,
            status=RequestStatus.RUNNING,
            num_computed_tokens=len(prompt_token_ids),
            output_token_ids=[int(first_token)],
            stop_strings=tuple(stop_strings),
            eos_token_id=eos_token_id,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            constraint_spec=constraint_spec,
            allocated_group_block_ids={
                name: list(block_ids)
                for name, block_ids in reservation.block_ids_by_group.items()
            },
            cache_partition=reservation.partition,
            cache_reservation_id=reservation_id,
            requires_initial_step=True,
            group_block_hashes={
                name: list(reservation.prefix_block_hashes.get(name, ()))
                for name in self.kv_cache_manager.group_names
            },
            num_group_blocks_cached=dict(reservation.published_block_counts),
        )
        self.requests[request_id] = request
        self.running.append(request)
        output = RequestOutput(request_id=request_id, new_token_id=int(first_token), num_output_tokens=1)
        finish = self._check_finish(request)
        if finish is not None:
            request.status = finish
            output.finished = True
            output.finish_reason = finish.name
            self._free_request_blocks(request)
            self.running.remove(request)
        return request, output

    def finish_prefilled_request(self, request_id: str) -> None:
        """Finish a Prefill-only request and release its retained resources."""
        request = self.requests.get(request_id)
        if request is None or not request.prefill_complete:
            raise ValueError("request has not completed Prefill")
        request.prefill_complete = False
        request.scheduling_held = False
        request.status = RequestStatus.FINISHED_PREFILL
        self._free_request_blocks(request)
        self.running = [item for item in self.running if item.request_id != request_id]

    def hold_request(self, request_id: str) -> None:
        request = self.requests.get(request_id)
        if request is None or request.status.is_finished:
            raise ValueError("cannot hold an absent or finished request")
        if request.scheduling_held:
            raise RuntimeError("request is already held")
        request.scheduling_held = True

    def resume_request(self, request_id: str) -> None:
        request = self.requests.get(request_id)
        if request is None or not request.scheduling_held:
            raise ValueError("request is not held")
        if request.prefill_complete:
            raise RuntimeError("completed Prefill must be explicitly finished")
        request.scheduling_held = False

    def abort_request(self, request_id: str) -> None:
        request = self.requests.get(request_id)
        if request is None:
            return
        request.status = RequestStatus.FINISHED_ABORTED
        self._free_request_blocks(request)
        self.running = [r for r in self.running if r.request_id != request_id]
        self.waiting = deque(r for r in self.waiting if r.request_id != request_id)
        self._sjf_defer_count.pop(request_id, None)
        del self.requests[request_id]

    def finish_request(self, request_id: str, status: RequestStatus) -> None:
        """Mark a request finished, releasing resources only on the first finish."""
        request = self.requests.get(request_id)
        if request is None:
            return
        was_finished = request.status.is_finished
        request.status = status
        if was_finished:
            return
        self._free_request_blocks(request)
        self.running = [r for r in self.running if r.request_id != request_id]
        self._sjf_defer_count.pop(request_id, None)

    def has_work(self) -> bool:
        return len(self.running) > 0 or len(self.waiting) > 0

    def _use_short_first(self, grouped_phase: str | None) -> bool:
        """Whether a short-first waiting reorder applies to this wave."""
        return (
            self.config.prefill_policy in ("mixed_sjf", "grouped")
            and self.config.packed_prefill_admission
            and grouped_phase == "prefill"
        )

    def _use_planned_placement(self) -> bool:
        """Whether the batch-level DP planner (A3 §5.3) steers waiting
        admission this wave. It always runs on top of the short-first reorder."""
        return (
            self.config.prefill_policy == "grouped"
            and self.config.packed_prefill_admission
        )

    def _plan_waiting_partitions(
        self,
        dp_prefill_used: Mapping[int, int],
        dp_prefill_count: Mapping[int, int],
    ) -> dict[str, int]:
        """Run the read-only planner over the current waiting cohort and return
        request_id -> preferred DP. Only the DP choice is used; the planner's
        chunk is a scoring estimate (its per-request cap mirrors
        ``_prefill_chunk_limit``) and is NOT reused for real admission, which
        still goes through KV/slot/budget checks with fallback to load_hint."""
        specs = [
            RequestSpec(
                request_id=req.request_id,
                num_prefill_tokens=req.num_prefill_tokens,
                arrival_time=req.arrival_time,
                bound_dp=req.cache_partition,
                max_output_tokens=max(req.max_new_tokens, 1),
            )
            for req in self.waiting
        ]
        config = PlannerConfig(
            dp_size=self.config.dp_size,
            per_dp_window=self.config.per_dp_prefill_window,
            # Per-request chunk cap (NOT the per-DP window): a single request
            # is clamped by _limit_scheduled_tokens to
            # min(max_prefill_tokens_per_request, long_prefill_token_threshold),
            # so the planner must use that same cap or it over-estimates how
            # much one request progresses in a single wave.
            per_request_chunk=self._prefill_chunk_limit() or self.config.per_dp_prefill_window,
        )
        initial = [dp_prefill_used.get(dp, 0) for dp in range(self.config.dp_size)]
        # Running prefill backlog per DP, AFTER Phase 1 has already consumed
        # this wave's chunk (dp_prefill_used). This is what will run before a
        # newly placed waiting request in future prefill waves (running-first).
        running_remaining = [0] * self.config.dp_size
        for request in self.running:
            if not request.is_prefill or request.cache_partition is None:
                continue
            p = request.cache_partition
            if p < 0 or p >= self.config.dp_size:
                continue
            running_remaining[p] += max(
                0, request.num_prefill_tokens - request.num_computed_tokens
            )
        for p in range(self.config.dp_size):
            running_remaining[p] = max(0, running_remaining[p] - initial[p])
        # Rows Phase 1 already dispatched on each DP this wave; they consume
        # part of the per-DP request cap (12), so the planner fills only the
        # remaining rows instead of the full cap from scratch.
        running_count = [dp_prefill_count.get(dp, 0) for dp in range(self.config.dp_size)]
        result = plan(
            specs, config,
            initial_dp_used=initial,
            running_prefill_remaining=running_remaining,
            running_prefill_count=running_count,
        )
        return {r.request_id: r.dp for r in result.outcome.per_request if r.dp is not None}

    def _packed_prefill_budgets(self) -> dict[int, int]:
        """Per-DP prefill token budgets for this step (packed prefill).

        Demand-proportional split of --max-num-batched-tokens: a group's
        share tracks its actual prefill backlog (running chunked prefill);
        groups with no requests get no budget. Static per-group budgets
        (A3_PACKED_PREFILL_DP_BUDGETS) override the dynamic split.
        """
        if self.config.packed_prefill_backfill:
            # Backfill: every group holds its full window as budget, so a
            # busy group's slack (window minus its in-flight chunk) can
            # admit new work in the same wave instead of idling a wave.
            window = self.config.per_dp_prefill_window
            budgets = {dp: window for dp in range(self.config.dp_size)}
            budgets.update(self.config.packed_prefill_dp_budgets or {})
            return budgets
        demand: dict[int, int] = {}
        for request in self.running:
            if (
                request.is_prefill
                and request.cache_partition is not None
                and request.num_new_tokens_needed > 0
            ):
                dp = request.cache_partition
                demand[dp] = demand.get(dp, 0) + request.num_new_tokens_needed
        total = sum(demand.values())
        budget = self.config.max_num_scheduled_tokens
        budgets = split_prefill_budgets(demand, budget)
        budgets.update(self.config.packed_prefill_dp_budgets or {})
        return budgets

    def schedule(self, *, allow_reject_stalled: bool = True) -> SchedulerOutput:
        output = SchedulerOutput()
        token_budget = self.config.step_token_budget()
        # Per-DP prefill tokens already committed to this step's batch; the
        # packed-prefill window cap keeps each group within
        # --max-num-batched-tokens so dispatches() never trips on overflow.
        dp_prefill_used: dict[int, int] = {}
        # Rows dispatched per DP in Phase 1 (running prefill), for the planner's
        # per-DP request cap (12). Kept separate from the token window.
        dp_prefill_count: dict[int, int] = {}
        # Dynamic per-DP prefill budgets (packed prefill): each group's share
        # tracks its actual prefill backlog, so idle groups hold no budget
        # and busy groups split the window by demand.
        dp_prefill_budgets: dict[int, int] = (
            self._packed_prefill_budgets()
            if self.config.packed_prefill_admission else {}
        )
        grouped_phase = self._grouped_cache_phase()
        self._step_count = getattr(self, "_step_count", 0) + 1
        logger.debug(
            "[dsv41-step] step=%d dp_rank=%d waiting=%d running=%d",
            self._step_count,
            self.config.dp_rank,
            len(self.waiting),
            len(self.running),
        )

        # Phase 1: schedule RUNNING requests (decode or resumed prefill)
        scheduled_req_ids: set[str] = set()
        num_scheduled_tokens: dict[str, int] = {}
        running_to_keep: list[Request] = []
        stalled_non_recomputable: list[tuple[Request, str]] = []
        for request in self.running:
            # A request later in this snapshot may have been preempted while
            # scheduling an earlier request. Do not schedule it again from the
            # stale iteration snapshot.
            if request.status is RequestStatus.PREEMPTED:
                continue
            if request.terminal_prefill_in_flight:
                running_to_keep.append(request)
                continue
            if request.prefill_complete:
                running_to_keep.append(request)
                continue
            if request.scheduling_held:
                running_to_keep.append(request)
                continue
            if grouped_phase is not None and request.is_prefill != (grouped_phase == "prefill"):
                running_to_keep.append(request)
                continue
            num_new = request.num_new_tokens_needed
            if num_new <= 0:
                running_to_keep.append(request)
                continue

            num_new = self._limit_scheduled_tokens(request, token_budget)
            if (
                self.config.packed_prefill_admission
                and request.is_prefill
                and request.cache_partition is not None
            ):
                num_new = min(
                    num_new,
                    dp_prefill_budgets.get(
                        request.cache_partition, self.config.per_dp_prefill_window)
                    - dp_prefill_used.get(request.cache_partition, 0),
                )

            if num_new <= 0:
                running_to_keep.append(request)
                continue

            is_prefill = request.is_prefill
            # _limit_scheduled_tokens bounded num_new by the remaining context;
            # after the positive check above, this remainder cannot be negative.
            speculative_tokens = (
                min(
                    self.config.num_speculative_tokens,
                    self.config.max_seq_len - request.num_computed_tokens - num_new,
                )
                if not is_prefill and request.temperature <= 0.0
                else 0
            )
            scheduled_tokens = num_new + speculative_tokens
            if scheduled_tokens > token_budget:
                running_to_keep.append(request)
                continue

            if not self._try_allocate_request_blocks(request, scheduled_tokens):
                preempted = self._preempt_lowest_priority(
                    request, scheduled_req_ids, num_scheduled_tokens, output
                )
                if preempted is None:
                    reason = self._recompute_rejection(request)
                    if reason is not None:
                        stalled_non_recomputable.append((request, reason))
                    running_to_keep.append(request)
                    continue
                token_budget += preempted.get("returned_tokens", 0)
                output.preempted_requests.append(preempted["request"])
                if not self._try_allocate_request_blocks(request, scheduled_tokens):
                    running_to_keep.append(request)
                    continue

            all_block_ids = request.cached_block_ids + request.allocated_block_ids
            output.scheduled_requests.append(
                ScheduledRequest(
                    request=request,
                    num_new_tokens=num_new,
                    is_prefill=is_prefill,
                    num_computed_tokens=request.num_computed_tokens,
                    block_ids=list(all_block_ids),
                    block_ids_by_group={
                        name: list(block_ids)
                        for name, block_ids in request.allocated_group_block_ids.items()
                    },
                    cache_partition=request.cache_partition,
                )
            )
            scheduled_req_ids.add(request.request_id)
            num_scheduled_tokens[request.request_id] = scheduled_tokens
            if is_prefill:
                output.num_prefill_tokens += num_new
                if request.cache_partition is not None:
                    dp_prefill_used[request.cache_partition] = (
                        dp_prefill_used.get(request.cache_partition, 0) + num_new
                    )
                    dp_prefill_count[request.cache_partition] = (
                        dp_prefill_count.get(request.cache_partition, 0) + 1
                    )
            else:
                output.num_decode_tokens += scheduled_tokens
            token_budget -= scheduled_tokens
            running_to_keep.append(request)

        # Victims that appeared earlier in the iteration may already be in
        # running_to_keep. They now live in the waiting queue and must not be
        # retained in both queues.
        self.running = [
            request
            for request in running_to_keep
            if request.status is not RequestStatus.PREEMPTED
        ]
        if (
            allow_reject_stalled
            and stalled_non_recomputable
            and not output.scheduled_requests
            and not any(
                request.num_output_placeholders or request.terminal_prefill_in_flight
                for request in self.running
            )
        ):
            # No running request can free a block or produce an in-flight result.
            # Requests whose state or complete context cannot be reconstructed
            # by local recompute must be rejected rather than spin forever.
            victim, reason = stalled_non_recomputable[-1]
            self.abort_request(victim.request_id)
            output.rejected_requests[victim.request_id] = (
                f"Request {victim.request_id} cannot allocate KV blocks; {reason}"
            )

        # Keep grouped-cache commands single-phase. Prefill may run in the next
        # scheduler step, after the round-robin selector rotates away from decode.
        if grouped_phase == "decode":
            logger.debug(
                "[dsv41-step-detail] step=%d early_return grouped_phase=%s "
                "waiting=%d running=%d",
                self._step_count,
                grouped_phase,
                len(self.waiting),
                len(self.running),
            )
            return output

        # Phase 2: schedule WAITING requests (new prefill)
        waiting_before: set[str] | None = None
        if self._use_short_first(grouped_phase):
            # Short-first: a long prompt at the head of the queue must not
            # consume the per-DP window before the short prompts behind it can
            # complete. Reorder the queue for this wave; requests still waiting
            # after it accumulate deferrals that force them ahead (aging).
            waiting_before = {request.request_id for request in self.waiting}
            self.waiting = deque(
                reorder_waiting_short_first(
                    self.waiting,
                    self._sjf_defer_count,
                    self.config.prefill_sjf_max_defer_steps,
                )
            )
        planned_partition: dict[str, int] | None = None
        if (
            self._use_planned_placement()
            and grouped_phase == "prefill"
            and self.waiting
        ):
            planned_partition = self._plan_waiting_partitions(dp_prefill_used, dp_prefill_count)
        load_hint = (
            self._build_partition_profile()
            if self.kv_cache_manager.has_groups else None
        )
        preempted_this_step = {
            request.request_id for request in output.preempted_requests
        }
        remaining_waiting: deque[Request] = deque()
        while self.waiting and token_budget > 0:
            if len(self.running) >= self.config.max_num_running_reqs:
                break

            request = self.waiting.popleft()
            # Keep a victim PREEMPTED until any older in-flight result has
            # drained. Re-admitting it in this same schedule() call would make
            # that stale result indistinguishable from output for the restarted
            # request under the depth-2 async pipeline.
            if request.request_id in preempted_this_step:
                remaining_waiting.append(request)
                continue

            # Prefix cache lookup
            if self.config.enable_prefix_cache:
                if self.kv_cache_manager.has_groups:
                    (
                        request.allocated_group_block_ids,
                        request.num_computed_tokens,
                        request.cache_partition,
                    ) = self.kv_cache_manager.acquire_group_prefix_blocks(
                        request.request_id,
                        request.group_block_hashes,
                        max_cache_hit_tokens=request.group_checkpoint_boundary,
                    )
                    request.num_group_blocks_cached = (
                        self.kv_cache_manager.published_group_block_counts(
                            request.num_computed_tokens
                        )
                        if request.num_computed_tokens
                        else {}
                    )
                    if request.num_computed_tokens:
                        logger.info(
                            "prefix_cache_hit request_id=%s prefix_cache_hit_tokens=%d",
                            request.request_id,
                            request.num_computed_tokens,
                        )
                    cached_blocks = []
                else:
                    cached_blocks = self.kv_cache_manager.get_computed_blocks(
                        request.prompt_token_ids
                    )
                    if cached_blocks:
                        request.cached_block_ids = [b.block_id for b in cached_blocks]
                        request.num_computed_tokens = (
                            len(cached_blocks) * self.kv_cache_manager.block_size
                        )
                        # Mark cached blocks as already published.
                        request.num_blocks_cached = len(cached_blocks)
            else:
                cached_blocks = []

            grouped_prefix_hit = (
                self.kv_cache_manager.has_groups and request.num_computed_tokens > 0
            )

            rejection = self._single_prefill_rejection(request)
            if rejection is not None:
                self._release_waiting_prefix_blocks(request)
                request.status = RequestStatus.FINISHED_ABORTED
                self.requests.pop(request.request_id, None)
                output.rejected_requests[request.request_id] = rejection
                continue

            num_new = self._limit_scheduled_tokens(request, token_budget)
            if (
                self.config.packed_prefill_admission
                and request.cache_partition is not None
            ):
                num_new = min(
                    num_new,
                    dp_prefill_budgets.get(
                        request.cache_partition, self.config.per_dp_prefill_window)
                    - dp_prefill_used.get(request.cache_partition, 0),
                )

            if num_new <= 0:
                # Full prefix-cache hit: leave 1 token for prefill so the
                # output uses the SAME kernel as the cold run (prefill, not
                # decode), producing identical first generated token.
                if request.num_computed_tokens >= request.num_prompt_tokens:
                    request.num_computed_tokens = max(0, request.num_prompt_tokens - 1)
                    num_new = 1
                else:
                    self._release_waiting_prefix_blocks(request)
                    remaining_waiting.append(request)
                    continue

            allocated = False
            if planned_partition and request.cache_partition is None:
                planned_dp = planned_partition.get(request.request_id)
                if planned_dp is not None:
                    request.cache_partition = planned_dp
                    allocated = self._try_allocate_request_blocks(request, num_new)
                    if not allocated:
                        request.cache_partition = None
            if not allocated:
                allocated = self._try_allocate_request_blocks(
                    request, num_new, load_hint=load_hint
                )
            if not allocated and grouped_prefix_hit:
                # A grouped hit is rank-local. If its partition cannot hold the
                # uncached suffix, release the hit and retry cold so an idle
                # partition can admit the request instead of repeatedly
                # selecting the same capacity-constrained cached partition.
                hit_partition = request.cache_partition
                self._release_waiting_prefix_blocks(request)
                cold_num_new = self._limit_scheduled_tokens(request, token_budget)
                if cold_num_new > 0:
                    allocated = self._try_allocate_request_blocks(
                        request,
                        cold_num_new,
                        load_hint=load_hint,
                    )
                    if allocated:
                        logger.info(
                            "prefix_cache_fallback request_id=%s "
                            "cached_partition=%s cold_partition=%s",
                            request.request_id,
                            hit_partition,
                            request.cache_partition,
                        )
                        num_new = cold_num_new

            if not allocated:
                self._release_waiting_prefix_blocks(request)
                remaining_waiting.append(request)
                break

            if self.config.enable_prefix_cache and not request.prefix_cache_metrics_recorded:
                cacheable_tokens = (
                    request.num_prompt_tokens // self.kv_cache_manager.block_size
                ) * self.kv_cache_manager.block_size
                output.prefix_cache_queries += cacheable_tokens
                output.prefix_cache_query_tokens += request.num_prompt_tokens
                output.prefix_cache_hits += min(
                    cacheable_tokens,
                    request.num_computed_tokens,
                )
                request.prefix_cache_metrics_recorded = True

            if self.config.packed_prefill_admission and request.cache_partition is not None:
                # Fresh allocations learn their DP group here; chunk the
                # prompt to the group's token window remainder so the
                # packed-prefill dispatch validation never trips.
                room = (
                    dp_prefill_budgets.get(
                        request.cache_partition, self.config.per_dp_prefill_window)
                    - dp_prefill_used.get(request.cache_partition, 0)
                )
                num_new = min(num_new, room)
                if num_new <= 0:
                    self._release_waiting_prefix_blocks(request)
                    remaining_waiting.append(request)
                    continue
                dp_prefill_used[request.cache_partition] = (
                    dp_prefill_used.get(request.cache_partition, 0) + num_new
                )
                # Refresh the admission profile in-loop: the snapshot was
                # taken at step entry, so a fresh burst would otherwise
                # all pile onto the same idle partition (all-zero scores,
                # lowest-index tie-break). Bump the assigned partition's
                # load so the next admission spreads to an idle group.
                # Record what actually landed in the window (num_new),
                # not the full backlog: a chunked first slice that was
                # truncated to fit this wave's remainder must not cost
                # the hint its unscheduled tail too.
                if load_hint is not None:
                    load_hint[request.cache_partition] = (
                        load_hint.get(request.cache_partition, 0.0)
                        + num_new
                    )
            request.status = RequestStatus.RUNNING
            self.running.append(request)
            all_block_ids = request.cached_block_ids + request.allocated_block_ids
            output.scheduled_requests.append(
                ScheduledRequest(
                    request=request,
                    num_new_tokens=num_new,
                    is_prefill=True,
                    num_computed_tokens=request.num_computed_tokens,
                    block_ids=list(all_block_ids),
                    block_ids_by_group={
                        name: list(block_ids)
                        for name, block_ids in request.allocated_group_block_ids.items()
                    },
                    cache_partition=request.cache_partition,
                )
            )
            output.num_prefill_tokens += num_new
            token_budget -= num_new

        remaining_waiting.extend(self.waiting)
        self.waiting = remaining_waiting

        if waiting_before is not None:
            # Aging: requests still waiting were deferred another prefill wave;
            # admitted (or rejected) requests reset their counter. This only runs
            # on prefill waves, so intermediate decode steps do not count as a
            # missed prefill opportunity.
            for request in self.waiting:
                self._sjf_defer_count[request.request_id] = (
                    self._sjf_defer_count.get(request.request_id, 0) + 1
                )
            for request_id in waiting_before - {r.request_id for r in self.waiting}:
                self._sjf_defer_count.pop(request_id, None)

        # [dsv41-step-detail] per-step phase / token / request breakdown
        try:
            n_req = len(output.scheduled_requests)
            n_pre = sum(1 for sr in output.scheduled_requests if sr.is_prefill)
            n_dec = n_req - n_pre
            dec_tokens = output.num_decode_tokens
            pre_tokens = output.num_prefill_tokens
            req_ids = [sr.request.request_id for sr in output.scheduled_requests]
            dp_reqs = [0] * _DP_SIZE
            for sr in output.scheduled_requests:
                p = getattr(sr.request, "cache_partition", None)
                if isinstance(p, int) and 0 <= p < _DP_SIZE:
                    dp_reqs[p] += 1
            logger.debug(
                "[dsv41-step-detail] step=%d dp_reqs=%s prefill_reqs=%d decode_reqs=%d "
                "prefill_tokens=%d decode_tokens=%d total_tokens=%d req_ids=%s",
                self._step_count,
                dp_reqs,
                n_pre,
                n_dec,
                pre_tokens,
                dec_tokens,
                pre_tokens + dec_tokens,
                req_ids,
            )
        except Exception:
            pass

        # Per-wave DP distribution: which requests each DP group runs this
        # step, prefill and decode alike. One line per step, request:tokens per
        # group, so admission spread and group skew are directly visible.
        try:
            per_dp: dict[int, list[str]] = {p: [] for p in range(_DP_SIZE)}
            for sr in output.scheduled_requests:
                p = getattr(sr.request, "cache_partition", None)
                if not isinstance(p, int) or not (0 <= p < _DP_SIZE):
                    continue
                tag = "P" if sr.is_prefill else "D"
                per_dp[p].append(f"{sr.request.request_id}:{sr.num_new_tokens}{tag}")
            logger.info(
                "[dsv41-dp-wave] step=%d phase=%s dp0=%s dp1=%s dp2=%s dp3=%s",
                self._step_count,
                grouped_phase,
                per_dp[0], per_dp[1], per_dp[2], per_dp[3],
            )
        except Exception:
            pass

        # A5 model-side per-DP dispatch limits, applied per scheduler batch.
        partitions = [sr.cache_partition for sr in output.scheduled_requests]
        token_counts = [sr.num_new_tokens for sr in output.scheduled_requests]
        phase = "prefill" if any(sr.is_prefill for sr in output.scheduled_requests) else "decode"
        _validate_dp_capacity(partitions, token_counts, phase=phase, dp_size=_DP_SIZE)

        return output

    def _release_waiting_prefix_blocks(self, request: Request) -> None:
        """Roll back prefix-cache references when a waiting request is deferred."""
        self._free_request_blocks(request)
        request.num_computed_tokens = 0
        request.num_blocks_cached = 0
        request.num_group_blocks_cached = {}

    def _prefill_chunk_limit(self) -> int | None:
        """Return the configured per-request prefill limit before step budget."""
        limits: list[int] = []
        if self.config.max_prefill_tokens_per_request is not None:
            limits.append(self.config.max_prefill_tokens_per_request)
        if self.config.enable_chunk_prefill and self.config.long_prefill_token_threshold > 0:
            limits.append(self.config.long_prefill_token_threshold)
        return min(limits) if limits else None

    def _single_prefill_dispatch_limit(self) -> int:
        """Return the largest prompt that can be guaranteed to run in one step."""
        limit = self._prefill_chunk_limit()
        if limit is None:
            return self.config.max_num_scheduled_tokens
        return min(limit, self.config.max_num_scheduled_tokens)

    def _requires_single_prefill_dispatch(self) -> bool:
        """Return whether unfinished prefill must fit in one scheduler step."""
        return (
            not self.config.enable_chunk_prefill
            or (
                self.config.num_speculative_tokens > 0
                and not self.config.supports_chunked_prefill_with_speculation
            )
        )

    def _single_prefill_rejection(self, request: Request) -> str | None:
        """Return an admission error when the uncached prompt cannot run in one step."""
        if not self._requires_single_prefill_dispatch():
            return None
        uncached_tokens = max(1, request.num_prefill_tokens - request.num_computed_tokens)
        single_dispatch_limit = self._single_prefill_dispatch_limit()
        if uncached_tokens <= single_dispatch_limit:
            return None
        if not self.config.enable_chunk_prefill:
            return (
                f"Request {request.request_id} uncached prompt length {uncached_tokens} exceeds "
                f"the effective single-dispatch prefill limit {single_dispatch_limit} while "
                "chunked prefill is disabled."
            )
        return (
            f"Request {request.request_id} uncached prompt length {uncached_tokens} requires "
            "chunked prefill, which is not supported with speculative decoding for this model; "
            f"the single-dispatch limit is {single_dispatch_limit}. Disable speculative "
            "decoding or shorten the uncached prompt suffix."
        )

    def _recompute_rejection(self, request: Request) -> str | None:
        """Return why the committed context cannot be recovered by cold prefill."""
        if request.constraint_spec is not None:
            return "constrained recompute preemption is not supported"
        if request.cache_reservation_id:
            return "external Prefill cannot be recomputed locally"
        if self._requires_single_prefill_dispatch():
            # Prefix entries can be evicted before recovery. Include every
            # committed output token and do not rely on the current cache hit.
            replay_tokens = request.num_prompt_tokens + len(request.output_token_ids)
            limit = self._single_prefill_dispatch_limit()
            if replay_tokens > limit:
                return f"replay length {replay_tokens} exceeds the single-dispatch prefill limit {limit}"
        return None

    def _limit_scheduled_tokens(
        self,
        request: Request,
        token_budget: int,
    ) -> int:
        """Apply per-request prefill limits and the remaining step budget."""
        needed = request.num_new_tokens_needed
        limit = token_budget
        if request.is_prefill:
            chunk_limit = self._prefill_chunk_limit()
            if chunk_limit is not None:
                limit = min(limit, chunk_limit)
            if self._requires_single_prefill_dispatch() and needed > limit:
                return 0
        return max(0, min(needed, limit, self.config.max_seq_len - request.num_computed_tokens))

    def _phase_workload(self) -> tuple[int, int, int, float]:
        """Read-only (prefill_n, decode_n, prefill_tokens, oldest_prefill_wait_ms).

        Mirrors the async guards in _grouped_cache_phase so the counts agree
        with has_prefill/has_decode; allocates/frees no KV and mutates nothing.
        """
        now = time.time()
        prefill_n = decode_n = 0
        prefill_tokens = 0
        oldest_arrival = None
        for request in self.running:
            if request.status is RequestStatus.PREEMPTED:
                continue
            if (request.terminal_prefill_in_flight
                    or request.prefill_complete
                    or request.scheduling_held):
                continue
            if request.num_new_tokens_needed <= 0:
                continue
            if request.is_prefill:
                prefill_n += 1
                prefill_tokens += max(
                    0, request.num_prefill_tokens - request.num_computed_tokens
                )
                if oldest_arrival is None or request.arrival_time < oldest_arrival:
                    oldest_arrival = request.arrival_time
            else:
                decode_n += 1
        for request in self.waiting:
            prefill_n += 1
            prefill_tokens += max(
                0, request.num_prefill_tokens - request.num_computed_tokens
            )
            if oldest_arrival is None or request.arrival_time < oldest_arrival:
                oldest_arrival = request.arrival_time
        oldest_wait_ms = max(
            0.0, (now - oldest_arrival) * 1000.0
        ) if oldest_arrival is not None else 0.0
        return prefill_n, decode_n, prefill_tokens, oldest_wait_ms

    def _choose_phase(self) -> str:
        if self.config.phase_policy != "adaptive":
            return self._next_grouped_cache_phase
        prefill_n, decode_n, prefill_tokens, oldest_wait = self._phase_workload()
        return choose(
            prefill_n, decode_n, prefill_tokens, self.phase_cost,
            legacy_phase=self._next_grouped_cache_phase,
            oldest_prefill_wait_ms=oldest_wait,
            ttft_target_ms=self.config.phase_ttft_target_ms,
            step_token_budget=self.config.step_token_budget(),
            deadband=self.config.phase_deadband,
        )

    def _grouped_cache_phase(self) -> str | None:
        """Choose one homogeneous kernel phase and rotate fairly."""
        if not self.config.requires_homogeneous_prefill_decode:
            return None
        has_running_prefill = any(
            request.status is not RequestStatus.PREEMPTED
            and not request.terminal_prefill_in_flight
            and not request.prefill_complete
            and not request.scheduling_held
            and request.is_prefill
            and request.num_new_tokens_needed > 0
            for request in self.running
        )
        can_admit_waiting_prefill = bool(self.waiting) and (
            len(self.running) < self.config.max_num_running_reqs
        ) and (
            self.kv_cache_manager.usage < self.config.phase_kv_watermark
        )
        has_prefill = has_running_prefill or can_admit_waiting_prefill
        has_decode = any(
            request.status is not RequestStatus.PREEMPTED
            and not request.terminal_prefill_in_flight
            and not request.prefill_complete
            and not request.scheduling_held
            and not request.is_prefill
            and request.num_new_tokens_needed > 0
            for request in self.running
        )
        if not has_prefill and not has_decode:
            return None

        if has_prefill and has_decode:
            phase = self._choose_phase()
        elif has_prefill:
            phase = "prefill"
        else:
            phase = "decode"

        # Rotate on selection rather than completion. If the selected phase
        # cannot allocate cache this pass, the other phase still gets a chance
        # on the next schedule() call.
        self._next_grouped_cache_phase = "decode" if phase == "prefill" else "prefill"
        return phase

    def advance_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        """Optimistically advance state for a just-scheduled step (async mode).

        Called right after ``schedule()`` and before the worker result returns,
        so the next ``schedule()`` sees consistent state and does not re-schedule
        the same slot. For each scheduled request:

        - ``num_computed_tokens += num_new_tokens`` (the tokens this step covers),
          mirroring what ``update_from_output`` does synchronously.
        - decode requests reserve one ``num_output_placeholders`` for the token
          this step will sample but that is not yet known. Prefill chunks that do
          not complete the prompt sample nothing, so they add no placeholder;
          the chunk that completes the prompt reserves one (its first generated
          token), matching the sync path where that token is appended.

        The reconciliation in ``update_from_output`` removes the placeholder and
        applies the real token when the result arrives.
        """
        if not self.config.async_scheduling:
            return
        for scheduled in scheduler_output.scheduled_requests:
            request = scheduled.request
            if scheduled.block_ids_by_group:
                if scheduled.cache_partition is None:
                    raise RuntimeError("Grouped async step has no cache partition")
                self.kv_cache_manager.retain_group_block_snapshot(
                    scheduled.block_ids_by_group,
                    scheduled.cache_partition,
                )
                scheduled.group_blocks_retained = True
            completes_prompt = (
                request.num_computed_tokens + scheduled.num_new_tokens
                >= request.num_prefill_tokens
            )
            request.num_computed_tokens += scheduled.num_new_tokens
            # Do NOT publish prefix-cache blocks here: this runs at dispatch,
            # before the worker confirms the KV was computed. A failed/timed-out
            # step would leave block hashes published for uncomputed KV, which a
            # later same-prompt request could hit via get_computed_blocks().
            # Publication is deferred to _reconcile_async_output (confirmed result).
            # A step samples a token iff it is a decode step or the prefill chunk
            # that completes the prompt.
            if not scheduled.is_prefill or completes_prompt:
                # Reserve the MAXIMUM tokens this step can emit. Speculative /MTP
                # decode returns a variable count (1 .. 1+num_speculative_tokens)
                # that is only known once the worker replies, so we optimistically
                # reserve the upper bound — matching the block allocation that
                # schedule() already made for num_new + speculative_tokens — and
                # subtract the shortfall in _reconcile_async_output.
                reserved = 1 + self._speculative_tokens_for(request, scheduled)
                request.num_output_placeholders += reserved
                request.num_computed_tokens += reserved - 1
            if (
                scheduled.is_prefill
                and completes_prompt
                and self.config.num_speculative_tokens > 0
            ):
                request.terminal_prefill_in_flight = True

    def _speculative_tokens_for(
        self, request: "Request", scheduled: "ScheduledRequest"
    ) -> int:
        """Extra tokens beyond the first that a sampling step may emit.

        Mirrors the accounting ``schedule()`` uses when allocating blocks: only
        greedy decode steps get speculative capacity.
        """
        if scheduled.is_prefill or request.temperature > 0.0:
            return 0
        # Use the dispatch snapshot: async advancement may already have changed
        # the live request. Never reserve KV or placeholders beyond the ceiling.
        return max(0, min(
            self.config.num_speculative_tokens,
            self.config.max_seq_len - scheduled.num_computed_tokens - scheduled.num_new_tokens,
        ))

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        new_token_ids: dict[str, int | list[int]],
    ) -> list[RequestOutput]:
        """Update request states after model execution. Returns outputs for finished/streaming."""
        outputs: list[RequestOutput] = []

        for scheduled in scheduler_output.scheduled_requests:
            request = scheduled.request
            # Async pipelining: a request that finished (EOS/length/stop), was
            # aborted, or was preempted at step N may still have step N+1 in
            # flight. Discard that stale result — the request has left `running`
            # (blocks freed) or had its computed-token/placeholder state reset,
            # so applying tokens/advancing state would corrupt bookkeeping.
            #
            # NOTE: the PREEMPTED check is correct while max_in_flight == 2 —
            # after preempting a request with an in-flight step, the batch queue
            # is full, so that step is drained (and discarded here) before the
            # next schedule() can re-admit the request to RUNNING. If pipeline
            # depth grows past 2, switch to a per-request scheduling epoch to
            # also catch the preempt -> re-RUNNING case.
            if request.status.is_finished or request.status is RequestStatus.PREEMPTED:
                self._release_scheduled_group_blocks(scheduled)
                continue
            if (
                scheduled.is_prefill
                and self.config.enable_prefix_cache
                and self.kv_cache_manager.has_groups
            ):
                request.group_cache_valid_from = self.kv_cache_manager.group_cache_valid_from_after_prefill(
                    scheduled.num_computed_tokens + scheduled.num_new_tokens,
                    scheduled.num_new_tokens,
                    request.group_cache_valid_from,
                )
            if (
                scheduled.is_prefill
                and scheduled.num_computed_tokens + scheduled.num_new_tokens
                >= request.num_prefill_tokens
            ):
                request.terminal_prefill_in_flight = False
            token_value = new_token_ids.get(request.request_id)
            token_ids = (
                []
                if token_value is None
                else [int(token_value)]
                if isinstance(token_value, int)
                else [int(token_id) for token_id in token_value]
            )
            if self.config.async_scheduling:
                # num_computed_tokens and block caching were already advanced in
                # advance_after_schedule(); here we only apply the real sampled
                # token(s) and release the matching placeholder(s).
                self._reconcile_async_output(request, scheduled, token_ids, outputs)
            elif scheduled.is_prefill:
                request.num_computed_tokens += scheduled.num_new_tokens
                self._cache_completed_blocks(request)
                if request.num_computed_tokens < request.num_prefill_tokens:
                    continue
                for token_id in token_ids:
                    request.output_token_ids.append(token_id)
                    output = RequestOutput(
                        request_id=request.request_id,
                        new_token_id=token_id,
                        num_output_tokens=len(request.output_token_ids),
                        prefill_finished=self.config.stop_after_prefill,
                    )
                    outputs.append(output)
                    if self.config.stop_after_prefill:
                        request.prefill_complete = True
                        break
                    if self._check_finish(request) is not None:
                        break
            else:
                retained_tokens = 0
                for token_id in token_ids:
                    request.output_token_ids.append(token_id)
                    retained_tokens += 1
                    outputs.append(RequestOutput(
                        request_id=request.request_id, new_token_id=token_id,
                        num_output_tokens=len(request.output_token_ids),
                    ))
                    if self._check_finish(request) is not None:
                        break
                request.num_computed_tokens += retained_tokens
                self._cache_completed_blocks(request)

        finished_ids: list[str] = []
        for request in self.running:
            if request.status.is_finished:
                continue
            if request.prefill_complete:
                continue
            finish_reason = self._check_finish(request)
            if finish_reason is not None:
                request.status = finish_reason
                finished_ids.append(request.request_id)
                for out in reversed(outputs):
                    if out.request_id == request.request_id:
                        out.finished = True
                        out.finish_reason = finish_reason.name
                        break
                else:
                    outputs.append(RequestOutput(
                        request_id=request.request_id,
                        finished=True,
                        finish_reason=finish_reason.name,
                    ))

        for req_id in finished_ids:
            request = self.requests.get(req_id)
            if request is not None:
                self._free_request_blocks(request)
            self.running = [r for r in self.running if r.request_id != req_id]

        return outputs

    def _reconcile_async_output(
        self,
        request: "Request",
        scheduled: "ScheduledRequest",
        token_ids: list[int],
        outputs: list["RequestOutput"],
    ) -> None:
        """Apply the real sampled token(s) for an optimistically-scheduled step.

        ``advance_after_schedule`` already advanced ``num_computed_tokens`` and
        reserved ``num_output_placeholders`` for the token(s) this step would
        sample. Here — now that the worker has CONFIRMED the step — we:

        - release the placeholder(s) reserved for this step,
        - publish the now-computed prefix-cache blocks (deferred from dispatch so
          a failed/timed-out step never leaves hashes for uncomputed KV), and
        - append the real token(s) that came back, emitting RequestOutputs.

        A prefill chunk that did not complete the prompt sampled nothing (no
        placeholder was reserved and ``token_ids`` is empty), so it emits nothing
        but still publishes its confirmed blocks.

        A single-token (Qwen) step reserves exactly one slot, so the release
        matches one-for-one. Speculative / MTP decode reserves a context-bounded
        estimate because the accepted count is unknown at dispatch. An earlier
        rejection can move this step's actual start back and allow more tokens
        than reserved. Reconcile both directions to match the synchronous path.
        """
        # This step reserved placeholders iff it sampled: a decode step, or a
        # prefill chunk that completed the input, including a replayed suffix.
        # Use this step's range because a later chunk may already be in flight.
        sampled_this_step = (
            not scheduled.is_prefill
            or scheduled.num_computed_tokens + scheduled.num_new_tokens >= request.num_prefill_tokens
        )
        reserved = (
            1 + self._speculative_tokens_for(request, scheduled)
            if sampled_this_step
            else 0
        )

        # Publish confirmed blocks through the exact physical table used by this
        # step. A newer in-flight chunk may already have advanced the request's
        # rolling table, so consulting current manager state here is incorrect.
        confirmed_tokens = scheduled.num_computed_tokens + scheduled.num_new_tokens
        try:
            if self.kv_cache_manager.has_groups:
                if scheduled.cache_partition is None:
                    raise RuntimeError("Grouped async step has no cache partition")
                request.num_group_blocks_cached = (
                    self.kv_cache_manager.cache_group_blocks_from_snapshot(
                        request.group_block_hashes,
                        confirmed_tokens,
                        request.num_group_blocks_cached,
                        scheduled.block_ids_by_group,
                        scheduled.cache_partition,
                        request_id=request.request_id,
                        valid_from=request.group_cache_valid_from,
                        checkpoint_boundary=request.group_checkpoint_boundary,
                    )
                )
            else:
                self._cache_completed_blocks(request, confirmed_tokens)
        finally:
            self._release_scheduled_group_blocks(scheduled)

        retained_tokens = 0
        for token_id in token_ids:
            request.output_token_ids.append(token_id)
            retained_tokens += 1
            outputs.append(RequestOutput(
                request_id=request.request_id, new_token_id=token_id,
                num_output_tokens=len(request.output_token_ids),
            ))
            if self._check_finish(request) is not None:
                # Tokens after a finish are dropped (mirrors the sync path), so
                # they must not count as retained.
                break

        if reserved:
            # Release every placeholder this step reserved.
            request.num_output_placeholders = max(
                0, request.num_output_placeholders - reserved
            )
            # Adjust only this step's speculative positions, preserving its
            # base KV work and every other in-flight step's reservation.
            accepted_speculative = max(0, retained_tokens - 1)
            request.num_computed_tokens += accepted_speculative - (reserved - 1)

    def _release_scheduled_group_blocks(self, scheduled: ScheduledRequest) -> None:
        if not scheduled.group_blocks_retained:
            return
        if scheduled.cache_partition is None:
            raise RuntimeError("Retained grouped async step has no cache partition")
        self.kv_cache_manager.release_group_block_snapshot(
            scheduled.block_ids_by_group,
            scheduled.cache_partition,
        )
        scheduled.group_blocks_retained = False

    def discard_scheduled_request(self, scheduled: ScheduledRequest) -> None:
        """Drop one failed/stale async step without publishing its KV hashes."""
        self._release_scheduled_group_blocks(scheduled)

    def _check_finish(self, request: Request) -> RequestStatus | None:
        if not request.output_token_ids:
            return None
        last_token = request.output_token_ids[-1]
        if not request.ignore_eos and request.eos_token_id is not None and last_token == request.eos_token_id:
            return RequestStatus.FINISHED_EOS
        if len(request.output_token_ids) >= request.max_new_tokens:
            return RequestStatus.FINISHED_LENGTH
        return None

    def _blocks_needed(self, request: Request, num_new_tokens: int) -> int:
        current_total_tokens = request.num_computed_tokens + num_new_tokens
        current_blocks = len(request.cached_block_ids) + len(request.allocated_block_ids)
        block_size = self.kv_cache_manager.block_size
        needed_blocks = (current_total_tokens + block_size - 1) // block_size
        return max(0, needed_blocks - current_blocks)

    def _try_allocate_blocks(self, request: Request, num_blocks: int) -> bool:
        if num_blocks <= 0:
            return True
        if self.kv_cache_manager.num_free_blocks < num_blocks:
            return False
        block_ids = self.kv_cache_manager.allocate_block_ids(num_blocks)
        if block_ids is None:
            return False
        request.allocated_block_ids.extend(block_ids)
        return True

    def _partition_demand(self, request: Request) -> int:
        """Remaining work for one request, in tokens."""
        if request.is_prefill:
            return max(1, request.num_new_tokens_needed)
        return 1

    def _build_partition_profile(self) -> dict[int, float]:
        """Per-partition projected token load for one admission round.

        Bound requests (running + waiting that already own a partition) are
        counted where they live. Unbound new requests stay out of the profile
        until this round scores them, so partition choice is not biased by
        the same request twice.
        """
        profile: dict[int, float] = {}
        for partition in range(self.kv_cache_manager.group_partition_count):
            profile[partition] = 0.0
        for req in self.running:
            p = req.cache_partition
            if p is None:
                continue
            profile[p] = profile.get(p, 0.0) + self._partition_demand(req)
        for req in self.waiting:
            p = req.cache_partition
            if p is None:
                continue
            profile[p] = profile.get(p, 0.0) + self._partition_demand(req)
        if os.environ.get("DSV41_DPLB") != "1":
            return profile
        # DPLB joint scoring: queue + token + kv pressure.
        # score[p] = queue_pressure[p] + token_pressure[p] + kv_pressure[p]
        gpc = self.kv_cache_manager.group_partition_count
        token_scale = float(self.config.max_num_scheduled_tokens) or 8192.0
        queue: dict[int, int] = {p: 0 for p in range(gpc)}
        waiting_by_p: dict[int, int] = {p: 0 for p in range(gpc)}
        for req in self.running:
            p = req.cache_partition
            if p is not None:
                queue[p] += 1
        for req in self.waiting:
            p = req.cache_partition
            if p is not None:
                queue[p] += 1
                waiting_by_p[p] += 1
        pools = list(self.kv_cache_manager._group_pools.values())
        score: dict[int, float] = {}
        for p in range(gpc):
            token_pressure = profile[p] / token_scale
            kv_pressure = 0.0
            if pools and waiting_by_p[p] > 0:
                pool = pools[0]
                bpp = pool.blocks_per_partition
                if bpp > 0:
                    usage = 1.0 - pool.num_free_blocks_in(p) / bpp
                    kv_pressure = 6.0 * waiting_by_p[p] * max(0.0, usage - 0.5)
            score[p] = queue[p] + token_pressure + kv_pressure
        return score


    def _try_allocate_request_blocks(
        self, request: Request, num_new_tokens: int,
        load_hint: Mapping[int, float] | None = None,
    ) -> bool:
        """Grow either grouped or generic cache blocks for one scheduling step."""
        if self.kv_cache_manager.has_groups:
            total_tokens = request.num_computed_tokens + num_new_tokens
            try:
                request.allocated_group_block_ids = self.kv_cache_manager.ensure_group_blocks(
                    request.request_id,
                    total_tokens,
                    partition=request.cache_partition,
                    load_hint=load_hint,
                )
                request.cache_partition = self.kv_cache_manager.group_request_partition(
                    request.request_id
                )
            except KVCacheCapacityError:
                return False
            return True
        return self._try_allocate_blocks(request, self._blocks_needed(request, num_new_tokens))

    def _preempt_lowest_priority(
        self,
        exclude: Request,
        scheduled_req_ids: set[str],
        num_scheduled_tokens: dict[str, int],
        output: SchedulerOutput,
    ) -> dict | None:
        """Preempt the lowest-priority running request to free blocks.

        If the victim was already scheduled in this iteration, it is removed
        from the scheduled output and its token budget is returned.
        """
        if not self.running:
            return None
        # Preserve requests whose state or complete replay cannot be recovered
        # before releasing any KV pages.
        candidates = [
            r
            for r in self.running
            if r.request_id != exclude.request_id and self._recompute_rejection(r) is None
            and not r.prefill_complete and not r.scheduling_held
        ]
        if self.kv_cache_manager.has_groups:
            # Grouped pools cannot borrow another partition's physical pages.
            # Preserve FCFS progress: a younger blocked request must not evict
            # the older request whose completion can free its required capacity.
            candidates = [
                request
                for request in candidates
                if request.arrival_time >= exclude.arrival_time
                and (exclude.cache_partition is None or request.cache_partition == exclude.cache_partition)
            ]
        if not candidates:
            return None
        victim = max(candidates, key=lambda r: r.arrival_time)

        returned_tokens = 0
        if victim.request_id in scheduled_req_ids:
            scheduled_req_ids.discard(victim.request_id)
            returned_tokens = num_scheduled_tokens.pop(victim.request_id, 0)
            output.scheduled_requests = [
                s for s in output.scheduled_requests if s.request.request_id != victim.request_id
            ]
            if victim.is_prefill:
                output.num_prefill_tokens -= returned_tokens
            else:
                output.num_decode_tokens -= returned_tokens

        self._free_request_blocks(victim)
        victim.status = RequestStatus.PREEMPTED
        # The committed output is part of the model context on restart.
        victim.num_replay_tokens = len(victim.output_token_ids)
        victim.num_computed_tokens = 0
        victim.cached_block_ids = []
        victim.allocated_block_ids = []
        victim.allocated_group_block_ids = {}
        victim.cache_partition = None
        victim.num_blocks_cached = 0
        victim.num_group_blocks_cached = {}
        # Async: drop any optimistic placeholder so the re-queued request restarts
        # from a clean prefill state (its in-flight step's result, if any, is
        # discarded engine-side since the request left `running`).
        victim.num_output_placeholders = 0
        victim.terminal_prefill_in_flight = False
        self.running = [r for r in self.running if r.request_id != victim.request_id]
        self.waiting.appendleft(victim)
        return {"request": victim, "returned_tokens": returned_tokens}

    def _free_request_blocks(self, request: Request) -> None:
        self.kv_cache_manager.release_blocks_by_ids(
            request.cached_block_ids,
            request.allocated_block_ids,
        )
        request.cached_block_ids = []
        request.allocated_block_ids = []
        if request.allocated_group_block_ids:
            if request.cache_reservation_id:
                self.kv_cache_manager.release_group_cache(request.cache_reservation_id)
                request.cache_reservation_id = ""
            else:
                self.kv_cache_manager.release_all_group_requests(request.request_id)
            request.allocated_group_block_ids = {}
        request.cache_partition = None
        request.num_group_blocks_cached = {}
        request.group_cache_valid_from = {}

    def _cache_completed_blocks(
        self,
        request: Request,
        num_computed_tokens: int | None = None,
    ) -> None:
        """Register completed blocks in the prefix cache."""
        if not self.config.enable_prefix_cache:
            return
        confirmed_tokens = (
            request.num_computed_tokens
            if num_computed_tokens is None
            else num_computed_tokens
        )
        if self.kv_cache_manager.has_groups:
            request.num_group_blocks_cached = self.kv_cache_manager.cache_group_blocks(
                request.request_id,
                request.group_block_hashes,
                confirmed_tokens,
                request.num_group_blocks_cached,
                valid_from=request.group_cache_valid_from,
                checkpoint_boundary=request.group_checkpoint_boundary,
            )
            return
        total_blocks_computed = min(
            confirmed_tokens // self.kv_cache_manager.block_size,
            len(request.block_hashes),
        )
        already_cached = request.num_blocks_cached
        if total_blocks_computed <= already_cached:
            return  # Nothing new to cache
        all_block_ids = request.cached_block_ids + request.allocated_block_ids
        self.kv_cache_manager.cache_block_ids(
            all_block_ids,
            request.block_hashes,
            already_cached,
            total_blocks_computed,
        )
        request.num_blocks_cached = total_blocks_computed
