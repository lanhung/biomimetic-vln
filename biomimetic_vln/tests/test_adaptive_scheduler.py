"""Unit tests for the Risk-Aware Adaptive Lookahead Scheduler (Theorem 1 & 2 verification)."""

from __future__ import annotations

import numpy as np

from biomimetic_vln.core.adaptive_scheduler import AdaptiveLookaheadScheduler


def test_newsvendor_static_corridor_quantile() -> None:
    """With zero preemption hazard (mu=0), tau* must match the 1/(1+gamma) Newsvendor quantile."""
    sched = AdaptiveLookaheadScheduler(gamma_stale=0.3333, beta_waste=0.0, prior_hazard_rate=0.0, alpha_min=0.0)
    sched._hazard_alpha = 0.0
    # Empirical uniform latencies 1..10s -> 1/(1+0.3333) = 0.75 quantile ~ 7.5-8.0s
    for x in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]:
        sched.observe_latency(x)
    dec = sched.compute_optimal_alpha(skill_duration_sec=12.0)
    assert 7.0 <= dec.lead_time_sec <= 8.5, f"Expected Newsvendor ~75th pct lead time, got {dec.lead_time_sec}"
    assert 0.25 <= dec.alpha <= 0.45


def test_high_hazard_suppresses_speculative_lookahead() -> None:
    """When dynamic obstacle preemption hazard is high, scheduler automatically shifts alpha -> 1.0."""
    sched = AdaptiveLookaheadScheduler(gamma_stale=0.35, beta_waste=8.0, alpha_min=0.15)
    for _ in range(10):
        sched.observe_latency(6.0)
    low_hazard = sched.compute_optimal_alpha(skill_duration_sec=8.0, local_hazard_boost=0.0)
    high_hazard = sched.compute_optimal_alpha(skill_duration_sec=8.0, local_hazard_boost=0.45)
    assert high_hazard.alpha > low_hazard.alpha
    assert high_hazard.alpha >= 0.95, f"Expected near-1.0 conservative alpha under high hazard, got {high_hazard.alpha}"


def test_fast_cloud_waits_late_to_avoid_staleness() -> None:
    """When S2 is fast (L ~ 1.0s) relative to skill duration (8.0s), alpha* waits late (~0.85)."""
    sched = AdaptiveLookaheadScheduler(gamma_stale=0.4, beta_waste=5.0, prior_hazard_rate=0.02)
    for _ in range(10):
        sched.observe_latency(1.0)
    dec = sched.compute_optimal_alpha(skill_duration_sec=8.0)
    assert dec.alpha >= 0.80, f"Fast cloud should launch late to prevent staleness, got alpha={dec.alpha}"


def test_online_regret_beats_fixed_alpha_under_stochastic_latency() -> None:
    """Over stochastic log-normal latency + dynamic hazard regimes, adaptive alpha* beats fixed extremes."""
    rng = np.random.default_rng(42)
    sched = AdaptiveLookaheadScheduler(gamma_stale=0.35, beta_waste=6.0)
    T_k = 6.0
    regret_adaptive = 0.0
    regret_fixed_early = 0.0
    regret_fixed_none = 0.0
    mu = 0.12
    for _ in range(80):
        L = float(rng.lognormal(mean=np.log(2.5), sigma=0.45))
        dec = sched.compute_optimal_alpha(skill_duration_sec=T_k)
        tau_a = dec.lead_time_sec
        tau_early = 0.75 * T_k
        tau_none = 0.0
        for name, tau in [("a", tau_a), ("e", tau_early), ("n", tau_none)]:
            preempted = rng.random() < (1.0 - np.exp(-mu * tau))
            loss = max(0.0, L - tau) + 0.35 * max(0.0, tau - L) + (6.0 if preempted else 0.0)
            if name == "a":
                regret_adaptive += loss
                sched.observe_latency(L)
                sched.observe_skill_outcome(T_k, preempted)
            elif name == "e":
                regret_fixed_early += loss
            else:
                regret_fixed_none += loss

    assert regret_adaptive < regret_fixed_early
    assert regret_adaptive < regret_fixed_none
