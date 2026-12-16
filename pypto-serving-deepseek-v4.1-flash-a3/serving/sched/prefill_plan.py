# Copyright (c) PyPTO Contributors.
# A3 batch-level DP placement planner (pure CPU, read-only prototype).
#
# This module is NOT wired into Scheduler.schedule() yet. It reproduces, on a
# shadow state, the homogeneous P/D rotation the real scheduler runs
# (`Scheduler._grouped_cache_phase`), so a candidate placement can be scored
# before any KV block is allocated. It is deliberately free of torch/NPU so it
# can be unit-tested without a device.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence


@dataclass(frozen=True)
class RequestSpec:
    """A waiting request reduced to the fields the planner needs.

    ``max_output_tokens`` is the only unknown: it bounds the decode tail the
    shadow simulator must play out. Use ``max_new_tokens`` from the engine and
    keep the value marked as an assumption in any experiment log.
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
    max_theta_samples: int = 8

    # Shadow cost model. A prefill dispatch is treated as a fixed-cost wave;
    # a decode dispatch costs ``decode_base + per_row * resident_decode_rows``.
    # The per-row term is what makes TPOT visible: in the homogeneous P/D
    # contract one decode dispatch advances every resident decoding request, so
    # its wall time grows with the resident decode batch. With per_row == 0 the
    # model collapses to "1 epoch per dispatch" and TPOT is constant.
    prefill_wave_cost: float = 1.0
    decode_wave_base_cost: float = 1.0
    decode_wave_per_row_cost: float = 1.0


@dataclass(frozen=True)
class Policy:
    """theta=None -> mixed (no grouping); otherwise shorts (<=theta) prefer
    ``short_dps`` and longs prefer the complement."""

    theta: int | None = None
    short_dps: frozenset[int] | None = None


MIXED: Policy = Policy()


@dataclass
class SimPerRequest:
    request_id: str
    first_token_epoch: float
    last_token_epoch: float
    decode_tokens: int
    dp: int | None


@dataclass
class SimOutcome:
    per_request: list[SimPerRequest]
    mean_first_token: float
    max_first_token: float
    mean_decode_span: float
    max_decode_span: float
    mean_tpot: float
    max_tpot: float


@dataclass
class PlanResult:
    policy: Policy
    outcome: SimOutcome


@dataclass
class _Seq:
    spec: RequestSpec
    remaining_prefill: int
    dp: int | None
    decoding: bool
    out_left: int
    first_token_epoch: float | None = None
    last_token_epoch: float | None = None
    decode_tokens: int = 0


def _sjf_order(specs: Sequence[RequestSpec]) -> list[RequestSpec]:
    """Cohort order: short-first, arrival-time tie-break. Aging is handled by
    the scheduler before this planner runs, so it is intentionally not here."""
    return sorted(specs, key=lambda s: (s.num_prefill_tokens, s.arrival_time))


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


def _placement_order(spec: RequestSpec, policy: Policy, config: PlannerConfig) -> list[int]:
    """DP candidates in preference order for one unbound request."""
    all_dps = list(range(config.dp_size))
    if policy.theta is None or policy.short_dps is None:
        return all_dps
    is_short = spec.num_prefill_tokens <= policy.theta
    preferred = sorted(policy.short_dps) if is_short else sorted(
        set(all_dps) - set(policy.short_dps)
    )
    rest = [d for d in all_dps if d not in preferred]
    return preferred + rest


def _choose_dp(
    seq: _Seq, used: list[int], policy: Policy, config: PlannerConfig
) -> int | None:
    window = config.per_dp_window
    if seq.dp is not None:
        return seq.dp if used[seq.dp] < window else None
    # Most room (least used) among the preferred tier; fall back to any group
    # with room so a full preferred group does not strand a request.
    order = _placement_order(seq.spec, policy, config)
    candidates = [d for d in order if used[d] < window]
    if not candidates:
        return None
    return min(candidates, key=lambda d: used[d])


def simulate(
    specs: Sequence[RequestSpec],
    config: PlannerConfig,
    policy: Policy,
    initial_dp_used: Sequence[int] | None = None,
) -> SimOutcome:
    running: list[_Seq] = []
    waiting: list[_Seq] = [
        _Seq(s, s.num_prefill_tokens, s.bound_dp, False, max(s.max_output_tokens - 1, 0))
        for s in _sjf_order(specs)
    ]
    time = 0.0
    pending: str = "prefill"
    first_prefill = True

    while running or waiting:
        has_prefill = any(not r.decoding and r.remaining_prefill > 0 for r in running) or bool(
            waiting
        )
        has_decode = any(r.decoding and r.out_left > 0 for r in running)
        if not has_prefill and not has_decode:
            break
        if has_prefill and has_decode:
            phase = pending
            pending = "decode" if phase == "prefill" else "prefill"
        elif has_prefill:
            phase = "prefill"
        else:
            phase = "decode"

        if phase == "prefill":
            if first_prefill:
                init = list(initial_dp_used) if initial_dp_used is not None else []
                used = [init[dp] if dp < len(init) else 0 for dp in range(config.dp_size)]
                first_prefill = False
            else:
                used = [0] * config.dp_size
            completed: list[_Seq] = []
            for r in running:
                if r.decoding or r.remaining_prefill <= 0 or r.dp is None:
                    continue
                room = config.per_dp_window - used[r.dp]
                if room <= 0:
                    continue
                take = min(r.remaining_prefill, config.per_request_chunk, room)
                r.remaining_prefill -= take
                used[r.dp] += take
                if r.remaining_prefill == 0:
                    r.decoding = True
                    completed.append(r)
            i = 0
            while i < len(waiting):
                seq = waiting[i]
                dp = _choose_dp(seq, used, policy, config)
                if dp is None:
                    i += 1
                    continue
                room = config.per_dp_window - used[dp]
                take = min(seq.remaining_prefill, config.per_request_chunk, room)
                seq.dp = dp
                seq.remaining_prefill -= take
                used[dp] += take
                if seq.remaining_prefill == 0:
                    seq.decoding = True
                    completed.append(seq)
                running.append(seq)
                waiting.pop(i)
            time += config.prefill_wave_cost
            for r in completed:
                r.first_token_epoch = time
                if r.out_left == 0:
                    r.last_token_epoch = time
        else:
            rows = [r for r in running if r.decoding and r.out_left > 0]
            finished: list[_Seq] = []
            for r in rows:
                r.out_left -= 1
                r.decode_tokens += 1
                if r.out_left == 0:
                    finished.append(r)
            time += config.decode_wave_base_cost + config.decode_wave_per_row_cost * len(rows)
            for r in finished:
                r.last_token_epoch = time

    per_request: list[SimPerRequest] = []
    for r in sorted(running + waiting, key=lambda r: r.spec.arrival_time):
        per_request.append(
            SimPerRequest(
                request_id=r.spec.request_id,
                first_token_epoch=r.first_token_epoch if r.first_token_epoch is not None else time,
                last_token_epoch=r.last_token_epoch if r.last_token_epoch is not None else time,
                decode_tokens=r.decode_tokens,
                dp=r.dp,
            )
        )

    firsts = [p.first_token_epoch for p in per_request]
    spans = [p.last_token_epoch - p.first_token_epoch for p in per_request]
    tputs = [s / max(1, p.decode_tokens) for s, p in zip(spans, per_request)]

    def _mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    return SimOutcome(
        per_request=per_request,
        mean_first_token=_mean(firsts),
        max_first_token=max(firsts, default=0.0),
        mean_decode_span=_mean(spans),
        max_decode_span=max(spans, default=0.0),
        mean_tpot=_mean(tputs),
        max_tpot=max(tputs, default=0.0),
    )


def _wins(outcome: SimOutcome, mixed: SimOutcome) -> bool:
    """Grouping is adopted only when it strictly lowers TTFT and does not
    degrade decode/TPOT relative to mixed."""
    eps = 1e-9
    return (
        outcome.mean_first_token < mixed.mean_first_token - eps
        and outcome.max_first_token <= mixed.max_first_token + eps
        and outcome.mean_tpot <= mixed.mean_tpot + eps
        and outcome.max_tpot <= mixed.max_tpot + eps
    )


def _better(a: SimOutcome, b: SimOutcome) -> bool:
    return (
        a.mean_first_token,
        a.max_first_token,
        a.mean_tpot,
        a.max_tpot,
    ) < (b.mean_first_token, b.max_first_token, b.mean_tpot, b.max_tpot)


def plan(
    specs: Sequence[RequestSpec],
    config: PlannerConfig,
    initial_dp_used: Sequence[int] | None = None,
) -> PlanResult:
    mixed_outcome = simulate(specs, config, MIXED, initial_dp_used=initial_dp_used)
    best_outcome = mixed_outcome
    best_policy = MIXED
    for cand in enumerate_candidates(specs, config):
        if cand.theta is None:
            continue
        outcome = simulate(specs, config, cand, initial_dp_used=initial_dp_used)
        if _wins(outcome, mixed_outcome) and _better(outcome, best_outcome):
            best_outcome = outcome
            best_policy = cand
    return PlanResult(policy=best_policy, outcome=best_outcome)