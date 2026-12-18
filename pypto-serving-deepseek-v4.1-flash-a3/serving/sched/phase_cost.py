from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PhaseCostModel:
    """Measured per-token prefill cost and per-step decode cost (service_ms).

    Learned only from confirmed worker results; optimistic (unconfirmed) state
    never reaches observe(). Three guards keep the estimate meaningful:

    - warmup: the first ``warmup_steps`` confirmed steps of each phase are
      discarded, because a cold NPU/model can be several times slower than
      steady state and would seed the EWMA too high.
    - near-full filter: prefill is only learned from steps that pack at least
      ``min_prefill_frac`` of the step budget, so the per-token cost reflects
      the marginal cost of a real (full) prefill step instead of a small step
      whose fixed overhead dominates.
    - error/timed-out steps carry no service_ms and are skipped upstream.
    """

    alpha: float = 0.1
    min_samples: int = 8
    warmup_steps: int = 8
    min_prefill_frac: float = 0.5
    p_token_ema_ms: float | None = None   # ms per prefill token
    d_ema_ms: float | None = None         # ms per decode step
    p_samples: int = 0
    d_samples: int = 0
    p_seen: int = 0
    d_seen: int = 0

    def observe(self, phase: str, service_ms: float | None,
                num_prefill_tokens: int | None = None,
                *, step_token_budget: int | None = None) -> None:
        if service_ms is None or service_ms <= 0:
            return
        if phase == "prefill":
            if num_prefill_tokens is None or num_prefill_tokens <= 0:
                return
            self.p_seen += 1
            if self.p_seen <= self.warmup_steps:
                return  # cold start
            if (step_token_budget is not None and self.min_prefill_frac > 0
                    and num_prefill_tokens < self.min_prefill_frac * step_token_budget):
                return  # too small to be representative
            token_ms = service_ms / num_prefill_tokens
            self.p_token_ema_ms = token_ms if self.p_token_ema_ms is None \
                else (1.0 - self.alpha) * self.p_token_ema_ms + self.alpha * token_ms
            self.p_samples += 1
        elif phase == "decode":
            self.d_seen += 1
            if self.d_seen <= self.warmup_steps:
                return  # cold start
            self.d_ema_ms = service_ms if self.d_ema_ms is None \
                else (1.0 - self.alpha) * self.d_ema_ms + self.alpha * service_ms
            self.d_samples += 1

    def reliable(self) -> bool:
        return self.p_samples >= self.min_samples and self.d_samples >= self.min_samples


def choose(prefill_n, decode_n, prefill_tokens, cost, *, legacy_phase,
           oldest_prefill_wait_ms, ttft_target_ms, step_token_budget, deadband):
    """Tie-break when both prefill and decode are runnable.

    cost_p scales with the token load the upcoming prefill step will actually
    pack (min(backlog, step budget)); cost_d is the TTFT stall of deferring
    prefill, amplified by how many SLOs the oldest prefill has overshot its
    ttft_target. Falls back to legacy (round-robin) while the model is cold or
    the two sides sit within the deadband.
    """
    if decode_n == 0:
        return "prefill"
    if prefill_n == 0:
        return "decode"
    if not cost.reliable():
        return legacy_phase

    step_tokens = min(prefill_tokens, step_token_budget)
    cost_p = decode_n * step_tokens * cost.p_token_ema_ms

    # urgency = how many SLOs past its ttft_target the oldest prefill has
    # fallen. Zero at/below the target, ramps linearly after: a request that
    # has waited 2x target contributes a 1x lateness penalty to deferring it.
    urgency = 0.0
    if ttft_target_ms > 0 and oldest_prefill_wait_ms > ttft_target_ms:
        urgency = (oldest_prefill_wait_ms - ttft_target_ms) / ttft_target_ms
    cost_d = prefill_n * cost.d_ema_ms * (1.0 + urgency)

    span = max(cost_p, cost_d)
    if span > 0 and abs(cost_p - cost_d) <= deadband * span:
        return legacy_phase
    return "prefill" if cost_p < cost_d else "decode"
