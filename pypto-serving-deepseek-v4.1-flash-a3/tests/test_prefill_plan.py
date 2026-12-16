# Copyright (c) PyPTO Contributors.
"""Batch-level DP placement planner (pure; no torch / NPU dependency)."""

from serving.sched import prefill_plan as pp
from serving.sched.prefill_plan import (
    MIXED,
    PlannerConfig,
    Policy,
    RequestSpec,
    enumerate_candidates,
    plan,
    simulate,
)


def _conf(**kw):
    cfg = dict(
        dp_size=2,
        per_dp_window=20,
        per_request_chunk=20,
        max_theta_samples=8,
        prefill_wave_cost=1.0,
        decode_wave_base_cost=1.0,
        decode_wave_per_row_cost=1.0,
    )
    cfg.update(kw)
    return PlannerConfig(**cfg)


def _first(outcome, request_id):
    for r in outcome.per_request:
        if r.request_id == request_id:
            return r.first_token_epoch
    raise KeyError(request_id)


def test_sjf_short_gets_first_token_earlier():
    specs = [
        RequestSpec("long", 50, arrival_time=1.0, max_output_tokens=1),
        RequestSpec("short", 10, arrival_time=2.0, max_output_tokens=1),
    ]
    outcome = simulate(specs, _conf(dp_size=1, per_dp_window=10, per_request_chunk=10), MIXED)
    assert _first(outcome, "short") < _first(outcome, "long")


def test_mixed_spreads_by_most_room():
    specs = [
        RequestSpec("a", 20, arrival_time=1.0, max_output_tokens=1),
        RequestSpec("b", 20, arrival_time=2.0, max_output_tokens=1),
    ]
    outcome = simulate(specs, _conf(dp_size=2, per_dp_window=100), MIXED)
    dps = {r.request_id: r.dp for r in outcome.per_request}
    assert dps["a"] != dps["b"]


def test_single_length_plan_is_mixed():
    specs = [
        RequestSpec("a", 10, arrival_time=1.0, max_output_tokens=1),
        RequestSpec("b", 10, arrival_time=2.0, max_output_tokens=1),
    ]
    result = plan(specs, _conf())
    assert result.policy.theta is None


def test_enumerate_candidate_count():
    specs = [
        RequestSpec("l10", 10, 0.0),
        RequestSpec("l20", 20, 0.0),
        RequestSpec("l30", 30, 0.0),
        RequestSpec("l40", 40, 0.0),
    ]
    # 4 distinct lengths -> 3 thetas -> 1 + 14*3 = 43 candidates (dp_size=4).
    cands = enumerate_candidates(specs, _conf(dp_size=4))
    assert len(cands) == 1 + 14 * 3


def test_tpot_is_load_sensitive():
    specs = [
        RequestSpec("a", 10, arrival_time=1.0, max_output_tokens=4),
        RequestSpec("b", 10, arrival_time=2.0, max_output_tokens=4),
    ]
    flat = simulate(
        specs,
        _conf(dp_size=1, per_dp_window=100, decode_wave_per_row_cost=0.0),
        MIXED,
    )
    sensitive = simulate(
        specs,
        _conf(dp_size=1, per_dp_window=100, decode_wave_per_row_cost=1.0),
        MIXED,
    )
    assert sensitive.mean_tpot > flat.mean_tpot


def test_wins_rejects_tpot_degradation():
    def out(first, tpot):
        return pp.SimOutcome(
            per_request=[], mean_first_token=first, max_first_token=first,
            mean_decode_span=0.0, max_decode_span=0.0,
            mean_tpot=tpot, max_tpot=tpot,
        )

    mixed = out(10.0, 1.0)
    assert not pp._wins(out(9.0, 2.0), mixed)   # faster TTFT but worse TPOT
    assert pp._wins(out(9.0, 1.0), mixed)       # faster TTFT, TPOT unchanged
    assert not pp._wins(out(10.0, 0.5), mixed)  # TPOT better but TTFT not strictly better


def test_initial_dp_used_limits_first_wave():
    specs = [RequestSpec("short", 5, arrival_time=1.0, max_output_tokens=1)]
    cfg = _conf(dp_size=1, per_dp_window=10, per_request_chunk=10)
    full = simulate(specs, cfg, MIXED, initial_dp_used=[10])
    empty = simulate(specs, cfg, MIXED)
    # A full window on the first wave defers admission to the next prefill wave.
    assert _first(full, "short") > _first(empty, "short")


def test_plan_never_worse_than_mixed():
    specs = [
        RequestSpec("s1", 4, arrival_time=1.0, max_output_tokens=3),
        RequestSpec("s2", 4, arrival_time=2.0, max_output_tokens=3),
        RequestSpec("s3", 4, arrival_time=3.0, max_output_tokens=3),
        RequestSpec("l1", 60, arrival_time=4.0, max_output_tokens=3),
        RequestSpec("l2", 60, arrival_time=5.0, max_output_tokens=3),
    ]
    cfg = _conf(dp_size=2, per_dp_window=20)
    result = plan(specs, cfg)
    mixed = simulate(specs, cfg, MIXED)
    if result.policy.theta is None:
        assert abs(result.outcome.mean_first_token - mixed.mean_first_token) < 1e-9
    else:
        assert result.outcome.mean_first_token < mixed.mean_first_token - 1e-9
        assert result.outcome.max_first_token <= mixed.max_first_token + 1e-9
        assert result.outcome.mean_tpot <= mixed.mean_tpot + 1e-9
        assert result.outcome.max_tpot <= mixed.max_tpot + 1e-9