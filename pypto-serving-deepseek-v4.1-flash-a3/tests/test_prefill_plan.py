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
)


def _conf(**kw):
    cfg = dict(
        dp_size=2,
        per_dp_window=20,
        per_request_chunk=20,
        max_reqs_per_dp=12,
        global_token_budget=0,
        max_theta_samples=8,
    )
    cfg.update(kw)
    return PlannerConfig(**cfg)


def _placed(outcome):
    return {r.request_id: r.dp for r in outcome.per_request}


def _first(outcome, request_id):
    for r in outcome.per_request:
        if r.request_id == request_id:
            return r.first_token_epoch
    raise KeyError(request_id)


def test_preserves_given_order_no_resort():
    # A long request ahead of a short one must be admitted first when the
    # window cannot hold both — the planner trusts the caller's order and does
    # not re-sort short-first (§5.3A).
    specs = [
        RequestSpec("long", 20, arrival_time=1.0),
        RequestSpec("short", 5, arrival_time=2.0),
    ]
    outcome = pp._place(specs, _conf(dp_size=1, per_dp_window=20), MIXED)
    assert "long" in _placed(outcome)
    assert "short" in outcome.deferred


def test_single_wave_respects_token_window():
    # A single wave can admit at most window tokens; the second request fits a
    # partial chunk instead of exceeding the budget.
    specs = [
        RequestSpec("a", 15, arrival_time=1.0),
        RequestSpec("b", 15, arrival_time=2.0),
    ]
    outcome = pp._place(specs, _conf(dp_size=1, per_dp_window=20), MIXED)
    assert outcome.first_wave_tokens == 20
    entries = {r.request_id: r for r in outcome.per_request}
    assert entries["a"].completes_this_wave
    assert not entries["b"].completes_this_wave
    assert entries["b"].chunk == 5


def test_single_wave_respects_req_count_cap():
    # per-DP request cap stops admission even when the token window has room.
    specs = [
        RequestSpec("a", 1, arrival_time=1.0),
        RequestSpec("b", 1, arrival_time=2.0),
        RequestSpec("c", 1, arrival_time=3.0),
    ]
    outcome = pp._place(
        specs, _conf(dp_size=1, per_dp_window=100, max_reqs_per_dp=2), MIXED
    )
    placed = _placed(outcome)
    assert len(placed) == 2
    assert "c" in outcome.deferred


def test_mixed_spreads_equal_completion():
    # Equal F -> the load-ratio tiebreak spreads the two requests across DPs.
    specs = [
        RequestSpec("a", 10, arrival_time=1.0),
        RequestSpec("b", 10, arrival_time=2.0),
    ]
    outcome = pp._place(specs, _conf(dp_size=2, per_dp_window=100), MIXED)
    assert _placed(outcome)["a"] != _placed(outcome)["b"]


def test_grouped_prefers_group_match():
    # A short request with F=0 on both groups lands in the short group (M=0).
    policy = Policy(theta=10, short_dps=frozenset({0}))
    specs = [RequestSpec("s", 5, arrival_time=1.0)]
    outcome = pp._place(specs, _conf(dp_size=2, per_dp_window=100), policy)
    assert _placed(outcome)["s"] == 0


def test_completion_beats_group_match():
    # F dominates M: a request that only completes this wave on the "wrong"
    # group still goes there instead of waiting a wave for its preferred group.
    policy = Policy(theta=100, short_dps=frozenset({1}))
    specs = [RequestSpec("s", 20, arrival_time=1.0)]
    outcome = pp._place(
        specs,
        _conf(dp_size=2, per_dp_window=100, per_request_chunk=20),
        policy,
        initial_dp_used=[0, 90],
    )
    # dp1 (preferred) only has 10 free -> chunk 10 -> F=1, M=0.
    # dp0 (non-preferred) takes the full 20 -> F=0, M=1. F dominates M.
    assert _placed(outcome)["s"] == 0
    assert _first(outcome, "s") == 0


def test_single_length_plan_is_mixed():
    specs = [
        RequestSpec("a", 10, arrival_time=1.0),
        RequestSpec("b", 10, arrival_time=2.0),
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


def test_initial_dp_used_limits_first_wave():
    specs = [RequestSpec("short", 5, arrival_time=1.0)]
    cfg = _conf(dp_size=1, per_dp_window=10, per_request_chunk=10)
    full = pp._place(specs, cfg, MIXED, initial_dp_used=[10])
    empty = pp._place(specs, cfg, MIXED)
    # Full window -> deferred this wave -> first token at least one wave later.
    assert "short" in full.deferred
    assert _first(empty, "short") == 0
    assert full.max_first_token > empty.max_first_token


def test_deferred_requests_are_scored():
    # Deferred requests are not dropped from mean/max (§5.3D: "不能漏掉未准入
    # 的长请求").
    specs = [
        RequestSpec("a", 20, arrival_time=1.0),
        RequestSpec("b", 1, arrival_time=2.0),
    ]
    outcome = pp._place(specs, _conf(dp_size=1, per_dp_window=20), MIXED)
    assert outcome.deferred  # b has no room after a fills the window
    assert outcome.mean_first_token > 0.0


def test_plan_never_worse_than_mixed():
    specs = [
        RequestSpec("s1", 4, arrival_time=1.0),
        RequestSpec("s2", 4, arrival_time=2.0),
        RequestSpec("s3", 4, arrival_time=3.0),
        RequestSpec("l1", 60, arrival_time=4.0),
        RequestSpec("l2", 60, arrival_time=5.0),
    ]
    cfg = _conf(dp_size=2, per_dp_window=20)
    result = plan(specs, cfg)
    mixed = pp._place(specs, cfg, MIXED)
    if result.policy.theta is None:
        assert abs(result.outcome.mean_first_token - mixed.mean_first_token) < 1e-9
    else:
        assert result.outcome.mean_first_token < mixed.mean_first_token - 1e-9
        assert result.outcome.max_first_token <= mixed.max_first_token
