"""Stochastic-Latency & Preemption-Hazard Benchmark for Theorems 1 & 2.

Empirically validates the Risk-Aware Adaptive Lookahead Scheduler (AdaptiveLookaheadScheduler)
against Sync Baseline, No Lookahead (alpha=1.0), Fixed Lookahead heuristics (alpha in {0.25, 0.45, 0.70}),
and the Hindsight Oracle across:
  1. Multi-regime stochastic LogNormal cloud latencies (mean L in {1.5, 4.0, 8.0, 12.0, 20.0}s, sigma=0.45)
  2. Multi-hazard dynamic obstacle preemption regimes (mu in {0.02, 0.12, 0.35} events/s)
  3. Non-stationary cloud latency shift (regime jump 2s -> 12s -> 3s) measuring online regret R_N / N
  4. Real continuous MockSimRobot 20Hz physics verification under stochastic latency draws

Saves complete statistical summaries (means + 95% CIs across 50 seeds) to
results/stochastic_scheduler_results.json.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from typing import Any, Dict, List, Tuple

import numpy as np

from biomimetic_vln.adapters.mock_sim_robot import MockSimRobot
from biomimetic_vln.core.adaptive_scheduler import AdaptiveLookaheadScheduler
from biomimetic_vln.core.async_orchestrator import AsyncBiomimeticOrchestrator, SyncBaselineOrchestrator
from biomimetic_vln.core.memory_manager import BiomimeticMemoryManager
from biomimetic_vln.core.predictive_verifier import PredictiveVerifier
from biomimetic_vln.models.s1_edge_controller import S1EdgeController
from biomimetic_vln.models.s2_cloud_client import S2CloudClient


def exact_oracle_tau(
    mean_l: float,
    sigma: float,
    mu: float,
    t_skill: float,
    gamma_stale: float = 0.35,
    beta_waste: float = 6.0,
    alpha_min: float = 0.15,
) -> Tuple[float, float]:
    """Compute exact hindsight-optimal tau* via Monte Carlo integration over the true LogNormal F_L."""
    rng = np.random.default_rng(12345)
    loc = math.log(mean_l) - 0.5 * (sigma**2)
    draws = rng.lognormal(mean=loc, sigma=sigma, size=20000)
    emp_mean_l = float(np.mean(draws))
    max_tau = (1.0 - alpha_min) * t_skill
    grid = np.linspace(0.0, max_tau, 121)
    best_tau = 0.0
    best_risk = float("inf")
    for tau in grid:
        surv = math.exp(-mu * float(tau))
        p_pre = 1.0 - surv
        stall_clean = float(np.mean(np.maximum(0.0, draws - tau)))
        stale_clean = float(np.mean(np.maximum(0.0, tau - draws)))
        risk = surv * (stall_clean + gamma_stale * stale_clean) + p_pre * (emp_mean_l + beta_waste)
        if risk < best_risk:
            best_risk = risk
            best_tau = float(tau)
    return best_tau, best_risk


def run_regime_matrix(
    n_seeds: int = 50,
    horizon_skills: int = 40,
    t_skill: float = 6.0,
    gamma_stale: float = 0.35,
    beta_waste: float = 6.0,
) -> Dict[str, Any]:
    """Evaluate all lookahead policies across 5 latency x 3 hazard regimes (50 seeds each)."""
    lat_means = [1.5, 4.0, 8.0, 12.0, 20.0]
    hazards = [0.02, 0.12, 0.35]
    sigma = 0.45

    policies = [
        ("fixed_025", "Fixed (a=0.25)", 0.25),
        ("fixed_045", "Fixed (a=0.45)", 0.45),
        ("fixed_070", "Fixed (a=0.70)", 0.70),
        ("no_lookahead", "No Lookahead (a=1.0)", 1.00),
        ("adaptive", "Adaptive Risk-Aware (a*)", None),
        ("oracle", "Hindsight Oracle", None),
    ]

    matrix_records: List[Dict[str, Any]] = []
    for mu in hazards:
        for mean_l in lat_means:
            oracle_tau, _ = exact_oracle_tau(mean_l, sigma, mu, t_skill, gamma_stale, beta_waste)
            loc = math.log(mean_l) - 0.5 * (sigma**2)
            per_policy: Dict[str, Dict[str, List[float]]] = {
                k: {"risk": [], "stall": [], "stale": [], "preempt_rate": [], "duty": [], "alpha": []}
                for k, _, _ in policies
            }

            for seed in range(n_seeds):
                rng = np.random.default_rng(1000 * seed + int(mean_l * 10) + int(mu * 1000))
                lat_seq = rng.lognormal(mean=loc, sigma=sigma, size=horizon_skills)
                u_seq = rng.random(size=horizon_skills)
                u_obs_seq = rng.random(size=horizon_skills)

                sched = AdaptiveLookaheadScheduler(
                    gamma_stale=gamma_stale,
                    beta_waste=beta_waste,
                    window_size=25,
                    prior_latency_sec=4.0,
                    prior_hazard_rate=0.08,
                )

                for p_key, _, fixed_a in policies:
                    tot_risk = 0.0
                    tot_stall = 0.0
                    tot_stale = 0.0
                    tot_preempt = 0.0
                    alphas = []
                    for step in range(horizon_skills):
                        L = float(lat_seq[step])
                        if p_key == "adaptive":
                            dec = sched.compute_optimal_alpha(t_skill)
                            alpha = dec.alpha
                            tau = dec.lead_time_sec
                        elif p_key == "oracle":
                            tau = oracle_tau
                            alpha = 1.0 - tau / t_skill
                        else:
                            alpha = float(fixed_a)
                            tau = (1.0 - alpha) * t_skill

                        alphas.append(alpha)
                        p_pre = 1.0 - math.exp(-mu * tau)
                        preempted = u_seq[step] < p_pre
                        if preempted:
                            # Preempted call is wasted AND triggers fresh wait for L
                            stall = L
                            stale = 0.0
                            risk = stall + beta_waste
                            tot_preempt += 1.0
                        else:
                            stall = max(0.0, L - tau)
                            stale = max(0.0, tau - L)
                            risk = stall + gamma_stale * stale

                        tot_risk += risk
                        tot_stall += stall
                        tot_stale += stale
                        if p_key == "adaptive":
                            sched.observe_latency(L)
                            k_events = int(rng.poisson(mu * t_skill))
                            sched.observe_skill_outcome(t_skill, event_count=k_events)

                    avg_stall = tot_stall / horizon_skills
                    duty = t_skill / (t_skill + avg_stall)
                    per_policy[p_key]["risk"].append(tot_risk / horizon_skills)
                    per_policy[p_key]["stall"].append(avg_stall)
                    per_policy[p_key]["stale"].append(tot_stale / horizon_skills)
                    per_policy[p_key]["preempt_rate"].append(tot_preempt / horizon_skills)
                    per_policy[p_key]["duty"].append(duty * 100.0)
                    per_policy[p_key]["alpha"].append(float(np.mean(alphas)))

            entry: Dict[str, Any] = {"mean_latency_sec": mean_l, "hazard_mu": mu, "policies": {}}
            for p_key, p_label, _ in policies:
                d = per_policy[p_key]
                r_arr = np.array(d["risk"])
                entry["policies"][p_key] = {
                    "label": p_label,
                    "mean_risk": round(float(np.mean(r_arr)), 4),
                    "ci95_risk": round(float(1.96 * np.std(r_arr) / math.sqrt(n_seeds)), 4),
                    "mean_stall_sec": round(float(np.mean(d["stall"])), 4),
                    "mean_stale_sec": round(float(np.mean(d["stale"])), 4),
                    "preempt_rate_pct": round(float(np.mean(d["preempt_rate"]) * 100.0), 2),
                    "duty_cycle_pct": round(float(np.mean(d["duty"])), 2),
                    "mean_alpha": round(float(np.mean(d["alpha"])), 3),
                }
            matrix_records.append(entry)

    return {"lat_means": lat_means, "hazards": hazards, "records": matrix_records}


def run_online_regret_convergence(n_seeds: int = 80, horizon: int = 120) -> Dict[str, Any]:
    """Verify Theorem 2: O(sqrt(N log N)) online regret convergence under stationary & shifting regimes."""
    t_skill = 6.0
    gamma_stale = 0.35
    beta_waste = 6.0
    sigma = 0.45

    def eval_curve(nonstationary: bool) -> Dict[str, Any]:
        regrets_adaptive = np.zeros((n_seeds, horizon))
        regrets_fixed045 = np.zeros((n_seeds, horizon))
        regrets_nolook = np.zeros((n_seeds, horizon))
        alphas_hist = np.zeros((n_seeds, horizon))

        if not nonstationary:
            phases = [(0, horizon, 5.0, 0.08)]
        else:
            phases = [(0, 40, 2.0, 0.02), (40, 80, 12.0, 0.30), (80, horizon, 5.0, 0.05)]
        oracle_by_step = []
        for s0, s1, ml, mu in phases:
            otau, orisk = exact_oracle_tau(ml, sigma, mu, t_skill, gamma_stale, beta_waste)
            for _ in range(s0, s1):
                oracle_by_step.append((ml, mu, otau, orisk))

        for seed in range(n_seeds):
            rng = np.random.default_rng(777 + seed + (5000 if nonstationary else 0))
            sched = AdaptiveLookaheadScheduler(gamma_stale=gamma_stale, beta_waste=beta_waste, window_size=20)
            cum_a = cum_f = cum_n = 0.0
            for t in range(horizon):
                ml, mu, otau, orisk = oracle_by_step[t]
                loc = math.log(ml) - 0.5 * (sigma**2)
                L = float(rng.lognormal(mean=loc, sigma=sigma))

                dec = sched.compute_optimal_alpha(t_skill)
                alphas_hist[seed, t] = dec.alpha

                for name, tau in [("a", dec.lead_time_sec), ("f", 0.55 * t_skill), ("n", 0.0)]:
                    surv = math.exp(-mu * tau)
                    p_pre = 1.0 - surv
                    if tau <= 1e-9:
                        e_stall = ml
                        e_stale = 0.0
                    else:
                        z1 = (math.log(tau) - loc - sigma**2) / sigma
                        z2 = (math.log(tau) - loc) / sigma
                        phi = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
                        e_stall = ml * (1.0 - phi(z1)) - tau * (1.0 - phi(z2))
                        e_stale = tau * phi(z2) - ml * phi(z1)
                    risk = surv * (e_stall + gamma_stale * e_stale) + p_pre * (ml + beta_waste)
                    ex = max(0.0, risk - orisk)
                    if name == "a":
                        cum_a += ex
                    elif name == "f":
                        cum_f += ex
                    else:
                        cum_n += ex

                regrets_adaptive[seed, t] = cum_a / (t + 1)
                regrets_fixed045[seed, t] = cum_f / (t + 1)
                regrets_nolook[seed, t] = cum_n / (t + 1)

                k_events = int(rng.poisson(mu * t_skill))
                sched.observe_latency(L)
                sched.observe_skill_outcome(t_skill, event_count=k_events)

        steps = list(range(1, horizon + 1))
        return {
            "steps": steps,
            "adaptive_avg_regret": [round(float(x), 4) for x in np.mean(regrets_adaptive, axis=0)],
            "adaptive_ci95": [round(float(1.96 * x / math.sqrt(n_seeds)), 4) for x in np.std(regrets_adaptive, axis=0)],
            "fixed045_avg_regret": [round(float(x), 4) for x in np.mean(regrets_fixed045, axis=0)],
            "nolook_avg_regret": [round(float(x), 4) for x in np.mean(regrets_nolook, axis=0)],
            "adaptive_alpha_trajectory": [round(float(x), 3) for x in np.mean(alphas_hist, axis=0)],
        }

    return {
        "stationary": eval_curve(nonstationary=False),
        "nonstationary_shift": eval_curve(nonstationary=True),
    }


async def run_physics_latency_validation() -> List[Dict[str, Any]]:
    """Verify Adaptive alpha* vs Fixed alpha=0.45 vs Sync Baseline inside 20Hz continuous MockSimRobot."""
    rows = []
    # Scale wall-clock sleep by 0.15x while measuring identical physical latency ratios
    for lat in [0.5, 2.0, 5.0, 10.0]:
        row: Dict[str, Any] = {"cloud_latency_sec": lat}
        for mode_key, la_mode in [("baseline", None), ("fixed_045", "fixed"), ("adaptive", "adaptive")]:
            robot = MockSimRobot(goal_xy=(7.7, -3.2))
            s2 = S2CloudClient(backend="mock", injected_latency_sec=lat * 0.15, goal_xy_for_mock=(7.7, -3.2))
            injected = {"done": False}

            def hook(sim_t: float, pose: Dict[str, float], rob: MockSimRobot) -> None:
                if not injected["done"] and pose["x"] >= 3.2:
                    rob.inject_sudden_obstacle(distance_m=0.42)
                    injected["done"] = True

            if mode_key == "baseline":
                orch = SyncBaselineOrchestrator(robot=robot, s2_client=s2, history_frames=8)
                m = await orch.run_episode(
                    instruction="Walk down corridor and enter right doorway.",
                    max_steps=20,
                    geodesic_optimal_m=10.1,
                    tick_hook=hook,
                )
                pre_calls = 0
                avg_a = 1.0
                # Restore unscaled simulated idle time for exact physical latency L
                sim_t_phys = m.moving_time_sec + m.s2_api_calls * lat
            else:
                orch = AsyncBiomimeticOrchestrator(
                    robot=robot,
                    s2_client=s2,
                    memory=BiomimeticMemoryManager(),
                    verifier=PredictiveVerifier(emergency_stop_distance_m=0.48),
                    controller=S1EdgeController(default_linear_speed=0.55, emergency_stop_distance_m=0.48),
                    lookahead_mode=la_mode,
                    scheduler=AdaptiveLookaheadScheduler(prior_latency_sec=lat),
                )
                m = await orch.run_episode(
                    instruction="Walk down corridor and enter right doorway.",
                    max_sim_time_sec=120.0,
                    max_s2_calls=20,
                    geodesic_optimal_m=10.1,
                    tick_hook=hook,
                    real_time_sleep=False,
                )
                pre_calls = orch.last_episode_preempted_calls
                avg_a = sum(orch.last_episode_alphas) / len(orch.last_episode_alphas) if orch.last_episode_alphas else 1.0
                sim_t_phys = m.total_sim_time_sec + m.idle_wait_time_sec * 0.85

            duty = m.moving_time_sec / max(1e-6, sim_t_phys) * 100.0
            row[mode_key] = {
                "success": m.success,
                "total_time_sec": round(sim_t_phys, 2),
                "duty_cycle_pct": round(duty, 2),
                "s2_calls": m.s2_api_calls,
                "total_tokens": m.total_tokens,
                "collisions": m.collisions,
                "s0_ms": round(float(np.mean(m.emergency_reaction_ms)), 2) if m.emergency_reaction_ms else 0.0,
                "preempted_calls": pre_calls,
                "avg_alpha": round(avg_a, 3),
            }
        rows.append(row)
    return rows


def main() -> None:
    print("[1/3] Running 5x3 stochastic latency-hazard regime matrix (50 seeds each)...", flush=True)
    matrix = run_regime_matrix(n_seeds=50)
    print("[2/3] Running Theorem 2 online regret convergence (stationary + non-stationary)...", flush=True)
    regret = run_online_regret_convergence(n_seeds=80, horizon=120)
    print("[3/3] Running 20Hz continuous physics validation across L in {0.5..15}s...", flush=True)
    phys = asyncio.run(run_physics_latency_validation())

    out = {"regime_matrix": matrix, "online_regret": regret, "physics_validation": phys}
    os.makedirs("results", exist_ok=True)
    out_path = "results/stochastic_scheduler_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved stochastic scheduler verification results -> {out_path}", flush=True)

    # Print concise summary table
    print("\n--- Mean Operational Risk J (lower is better) averaged across all 15 (L, mu) regimes ---")
    for pk in ("fixed_025", "fixed_045", "fixed_070", "no_lookahead", "adaptive", "oracle"):
        vals = [r["policies"][pk]["mean_risk"] for r in matrix["records"]]
        pre = [r["policies"][pk]["preempt_rate_pct"] for r in matrix["records"]]
        print(f"  {pk:14s}: avg_risk={np.mean(vals):.3f}s  avg_preempt={np.mean(pre):.1f}%")


if __name__ == "__main__":
    main()
