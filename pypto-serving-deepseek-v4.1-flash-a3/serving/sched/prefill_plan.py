# Copyright (c) PyPTO Contributors.
# A3 batch-level DP placement planner (pure CPU, read-only prototype).
#
# Implements the single-wave greedy placement from design doc §5.3 C/E. The
# waiting cohort is already reordered by the scheduler via
# `reorder_waiting_short_first()` (aged-first, then short-first); this planner
# trusts that order and does NOT re-sort — the admission order the simulator
# sees is exactly the admission order the scheduler will use.
#
# Each candidate policy places the cohort in ONE prefill wave. A prefill wave
# has hard capacity caps, so the immediate decision is made by this wave:
#   * per-DP token window (``per_dp_window``, minus Phase-1 ``initial_dp_used``)
#   * per-request chunk cap (``per_request_chunk``)
#   * per-DP request-count cap (``max_reqs_per_dp``, 12 per §5.5)
#   * global token budget (``global_token_budget``)
# The full multi-wave decode tail is intentionally NOT replayed. DP choice uses
# the doc's F/M/E keys (F = local first-token estimate, M = long/short group
# match, E = remaining window, W/C = load ratio).
#
# ``F`` is a local completion estimate: it counts the prefill waves until the
# request's first token, and adds the waves needed to drain the DP's running
# prefill backlog (``running_prefill_remaining``) that runs first in future
# waves. Without the backlog term, F would only distinguish "completes this
# wave" from "later", and would wrongly treat a DP whose window is open this
# wave but whose running backlog is long as a good target for a long request.
#
# The planner is a DP-hint provider, not a first-wave admission authority:
# requests it cannot place (``deferred``) get no hint and the scheduler falls
# back to DPLB, so they are excluded from the score rather than penalised as
# "waiting one more wave" (which the scheduler would not honour). Because the
# mean is scored over the placed set only, candidate comparison gates on the
# deferred count first: a policy that defers more requests would score a
# different (smaller) set and cannot be compared to MIXED by mean alone.
#
# Deliberately free of torch/NPU so it can be unit-tested without a device.

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class RequestSpec:
    """A waiting request reduced to the fields the planner needs.

    ``max_output_tokens`` is carried for API compatibility but is not read by
    the single-wave planner (no decode tail is replayed). Keep it marked as an
    assumption in any experiment log.
    """

    request_id: str
    num_prefill_tokens: int
    arrival_time: float = 0.0
    bound_dp: int | None = None
    max_output_tokens: int = 1


@dataclass
class PlannerConfig:
    dp_size: int = 4
    per_dp_window: int = 8192
    per_request_chunk: int = 8192
    # Capacity caps of a single prefill wave (see module docstring).
    max_reqs_per_dp: int = 12
    global_token_budget: int = 0  # 0 -> dp_size * per_dp_window
    max_theta_samples: int = 8


@dataclass(frozen=True)
class Policy:
    """theta=None -> mixed (no grouping); otherwise shorts (<=theta) prefer
    ``short_dps`` and longs prefer the complement."""

    theta: int | None = None
    short_dps: frozenset[int] | None = None


MIXED: Policy = Policy()


@dataclass(frozen=True)
class PlanEntry:
    request_id: str
    dp: int
    chunk: int
    # Extra prefill waves until this request's first token (0 = this wave).
    first_token_epoch: int
    completes_this_wave: bool


@dataclass
class PlanOutcome:
    # Placed requests only. ``deferred`` requests carry no DP assignment and are
    # excluded from mean/max_first_token: the planner only steers the requests
    # it can place, and the scheduler falls back to DPLB for the rest (which may
    # still admit them this wave). ``deferred`` is kept as a diagnostic output.
    per_request: list[PlanEntry]
    mean_first_token: float
    max_first_token: int
    first_wave_tokens: int
    deferred: tuple[str, ...]


@dataclass
class PlanResult:
    policy: Policy
    outcome: PlanOutcome


def _proper_nonempty_subsets(universe: Iterable[int]) -> list[frozenset[int]]:
    us = sorted(set(universe))
    n = len(us)
    result: list[frozenset[int]] = []
    for bits in range(1, (1 << n) - 1):  # skip empty and the full set
        result.append(frozenset(us[i] for i in range(n) if (bits >> i) & 1))
    return result


def _sample(seq: Sequence[int], k: int) -> list[int]:
    n = len(seq)
    if n <= k or k <= 1:
        return list(seq)
    step = (n - 1) / (k - 1)
    return [seq[round(i * step)] for i in range(k)]


def enumerate_candidates(specs: Sequence[RequestSpec], config: PlannerConfig) -> list[Policy]:
    lengths = sorted({s.num_prefill_tokens for s in specs})
    thetas = lengths[:-1] if len(lengths) > 1 else []
    if len(thetas) > config.max_theta_samples:
        thetas = _sample(thetas, config.max_theta_samples)
    dps = list(range(config.dp_size))
    candidates: list[Policy] = [MIXED]
    for theta in thetas:
        for mask in _proper_nonempty_subsets(dps):
            candidates.append(Policy(theta=theta, short_dps=mask))
    return candidates


def _group_matches(spec: RequestSpec, dp: int, policy: Policy) -> int:
    """0 when the request lands in its length-preference group, else 1 (M)."""
    if policy.theta is None or policy.short_dps is None:
        return 0
    is_short = spec.num_prefill_tokens <= policy.theta
    in_short = dp in policy.short_dps
    return 0 if is_short == in_short else 1


def _extra_waves(remaining: int, per_request_chunk: int) -> int:
    """Additional prefill waves until ``remaining`` tokens drain at
    ``per_request_chunk`` per wave. 0 when already done."""
    if remaining <= 0 or per_request_chunk <= 0:
        return 0
    return (remaining + per_request_chunk - 1) // per_request_chunk


def _choose_dp(
    spec: RequestSpec,
    dp_used: list[int],
    dp_count: list[int],
    config: PlannerConfig,
    policy: Policy,
    running_remaining: list[int],
) -> int | None:
    """Pick the DP for one unbound request using the doc §5.3C key.

    F(i,p) is a local estimate: the number of extra prefill waves until i's
    first token given the chunk it would take on p this wave (0 = completes
    now), plus the waves to drain p's running prefill backlog (which runs first
    in future waves). M is the long/short group match, E the remaining window
    after the chunk, W_after/C the post-chunk load ratio. An already-bound
    request keeps its DP (checked against the wave's caps only)."""
    window = config.per_dp_window
    if spec.bound_dp is not None:
        d = spec.bound_dp
        room_ok = dp_used[d] < window
        count_ok = config.max_reqs_per_dp <= 0 or dp_count[d] < config.max_reqs_per_dp
        return d if room_ok and count_ok else None

    best: int | None = None
    best_key: tuple | None = None
    for d in range(config.dp_size):
        room = window - dp_used[d]
        if room <= 0:
            continue
        if config.max_reqs_per_dp > 0 and dp_count[d] >= config.max_reqs_per_dp:
            continue
        chunk = min(spec.num_prefill_tokens, config.per_request_chunk, room)
        if chunk <= 0:
            continue
        remaining_after = spec.num_prefill_tokens - chunk
        f = _extra_waves(remaining_after, config.per_request_chunk)
        if remaining_after > 0:
            # Not finishing this wave: future prefill waves first drain the DP's
            # running backlog (running-first), so a backlogged DP delays i.
            f += _extra_waves(running_remaining[d], config.per_dp_window)
        if policy.theta is None or policy.short_dps is None:
            key: tuple = (f, (dp_used[d] + chunk) / window, d)
        else:
            m = _group_matches(spec, d, policy)
            if spec.num_prefill_tokens <= policy.theta:
                # short: compact packing -> smaller remaining window preferred.
                key = (f, m, room - chunk, d)
            else:
                # long: spread the backlog after the same completion time.
                key = (f, m, (dp_used[d] + chunk) / window, d)
        if best_key is None or key < best_key:
            best_key = key
            best = d
    return best


def _place(
    specs: Sequence[RequestSpec],
    config: PlannerConfig,
    policy: Policy,
    initial_dp_used: Sequence[int] | None = None,
    running_prefill_remaining: Sequence[int] | None = None,
    running_prefill_count: Sequence[int] | None = None,
) -> PlanOutcome:
    """One prefill wave of greedy placement, in the given (already-reordered)
    order, subject to the wave's capacity caps.

    ``running_prefill_remaining[d]`` is the prefill backlog still to run on DP
    d AFTER Phase 1 of this wave; it feeds F so a backlogged DP is not treated
    as free just because its window is open this wave. ``running_prefill_count[d]``
    is the number of requests Phase 1 already dispatched on DP d this wave; it
    occupies rows of ``max_reqs_per_dp`` so the planner only fills the remaining
    rows, matching the per-dispatch request cap the model layer enforces."""
    window = config.per_dp_window
    dp_size = config.dp_size
    init = list(initial_dp_used) if initial_dp_used is not None else []
    dp_used = [
        max(0, min(init[d], window)) if d < len(init) else 0 for d in range(dp_size)
    ]
    rem = list(running_prefill_remaining) if running_prefill_remaining is not None else []
    running_remaining = [max(0, rem[d]) if d < len(rem) else 0 for d in range(dp_size)]
    cnt = list(running_prefill_count) if running_prefill_count is not None else []
    dp_count = [max(0, cnt[d]) if d < len(cnt) else 0 for d in range(dp_size)]
    global_budget = config.global_token_budget or (window * dp_size)
    global_used = 0

    entries: list[PlanEntry] = []
    deferred: list[RequestSpec] = []
    for spec in specs:
        dp = _choose_dp(spec, dp_used, dp_count, config, policy, running_remaining)
        if dp is None:
            deferred.append(spec)
            continue
        room = window - dp_used[dp]
        chunk = min(spec.num_prefill_tokens, config.per_request_chunk, room)
        chunk = min(chunk, global_budget - global_used)
        if chunk <= 0:
            deferred.append(spec)
            continue
        dp_used[dp] += chunk
        dp_count[dp] += 1
        global_used += chunk
        remaining = spec.num_prefill_tokens - chunk
        entries.append(
            PlanEntry(
                request_id=spec.request_id,
                dp=dp,
                chunk=chunk,
                first_token_epoch=_extra_waves(remaining, config.per_request_chunk),
                completes_this_wave=remaining <= 0,
            )
        )

    # Hint-only semantics: deferred requests are not scored. They get no DP
    # hint, the scheduler falls back to DPLB (which may still admit them this
    # wave), so penalising them as "one more wave" would not match reality.
    epochs = [e.first_token_epoch for e in entries]
    mean = sum(epochs) / len(epochs) if epochs else 0.0
    return PlanOutcome(
        per_request=entries,
        mean_first_token=mean,
        max_first_token=max(epochs, default=0),
        first_wave_tokens=sum(e.chunk for e in entries),
        deferred=tuple(s.request_id for s in deferred),
    )


def _wins(outcome: PlanOutcome, mixed: PlanOutcome) -> bool:
    """Grouping is adopted only when it does not defer more requests than
    MIXED and strictly lowers mean first-token epoch without worsening the
    tail (§5.3E).

    The mean is scored over the placed set only (deferred is hint-only). A
    candidate that defers more requests would shrink that scored set and could
    lower the mean by scoring fewer, easier requests rather than by placing
    better, so the deferred count is a hard gate before the epoch terms."""
    eps = 1e-9
    return (
        len(outcome.deferred) <= len(mixed.deferred)
        and outcome.mean_first_token < mixed.mean_first_token - eps
        and outcome.max_first_token <= mixed.max_first_token
    )


def _better(a: PlanOutcome, b: PlanOutcome) -> bool:
    # Deferred count dominates: a candidate that places fewer requests is
    # strictly worse, so it cannot game the mean by scoring a smaller set.
    return (
        len(a.deferred),
        a.mean_first_token,
        a.max_first_token,
        -a.first_wave_tokens,
    ) < (len(b.deferred), b.mean_first_token, b.max_first_token, -b.first_wave_tokens)


def plan(
    specs: Sequence[RequestSpec],
    config: PlannerConfig,
    initial_dp_used: Sequence[int] | None = None,
    running_prefill_remaining: Sequence[int] | None = None,
    running_prefill_count: Sequence[int] | None = None,
) -> PlanResult:
    mixed_outcome = _place(
        specs, config, MIXED,
        initial_dp_used=initial_dp_used,
        running_prefill_remaining=running_prefill_remaining,
        running_prefill_count=running_prefill_count,
    )
    best_outcome = mixed_outcome
    best_policy = MIXED
    for cand in enumerate_candidates(specs, config):
        if cand.theta is None:
            continue
        outcome = _place(
            specs, config, cand,
            initial_dp_used=initial_dp_used,
            running_prefill_remaining=running_prefill_remaining,
            running_prefill_count=running_prefill_count,
        )
        if _wins(outcome, mixed_outcome) and _better(outcome, best_outcome):
            best_outcome = outcome
            best_policy = cand
    return PlanResult(policy=best_policy, outcome=best_outcome)
