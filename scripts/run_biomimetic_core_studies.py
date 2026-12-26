"""Controlled Biomimetic Core Studies:
  Study A: Long-Horizon 50-Step Active Forgetting Benchmark (200 trajectories x 4 policies).
  Study B: Live 3D Habitat Foveated Retinal Mosaic + Forgetting Policy Ablation (DeepSeek-V4.1-Flash).
  Study C: Official R2R-CE Explicit-STOP Episodic Goal-Completion Gate (17DRP5sb8fy + All 11 Val-Unseen Houses).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from typing import Any, Dict, List

import numpy as np

from biomimetic_vln.adapters.habitat_robot_adapter import Habitat3DRobotAdapter
from biomimetic_vln.core.adaptive_scheduler import AdaptiveLookaheadScheduler
from biomimetic_vln.core.async_orchestrator import AsyncBiomimeticOrchestrator
from biomimetic_vln.core.foveated_vision import build_foveated_mosaic, estimate_vit_tokens
from biomimetic_vln.core.memory_manager import BiomimeticMemoryManager
from biomimetic_vln.core.predictive_verifier import PredictiveVerifier
from biomimetic_vln.core.schemas import (
    ExpectedOutcome,
    FoveatedObservation,
    PredictiveSkillCommand,
    WakeupEvent,
)
from biomimetic_vln.models.s1_edge_controller import S1EdgeController
from biomimetic_vln.models.s2_cloud_client import S2CloudClient
from scripts.run_openrouter_benchmark import MODEL_REGISTRY, make_dynamic_obstacle_hook


def _eval_forgetting_regime(n_trials: int, horizon: int, n_landmarks: int) -> Dict[str, Any]:
    rng = np.random.default_rng(2026 + n_landmarks)
    policies = [
        ("Unbounded (No Forgetting)", "unbounded", 12, 100000),
        ("Naive FIFO Forgetting", "fifo", 12, 2800),
        ("Uniform Subsampling (k=4)", "uniform", 12, 2800),
        ("Surprise-Driven Forgetting (Ours)", "surprise", 12, 2800),
    ]
    results: Dict[str, Any] = {}

    for label, pol, max_nodes, max_chars in policies:
        recalls = []
        top_k_recalls = []
        origin_kept = []
        forgetting_rates = []
        tok_step5 = []
        tok_step50 = []
        nodes_step50 = []

        for t in range(n_trials):
            mm = BiomimeticMemoryManager(
                working_memory_capacity=3,
                episodic_max_nodes=max_nodes,
                episodic_surprise_threshold=0.6,
                max_prompt_chars=max_chars,
                forgetting_policy=pol,
                uniform_stride=4,
            )
            lm_steps = {1} | set(rng.choice(np.arange(3, horizon - 1), size=n_landmarks - 1, replace=False).tolist())
            lm_surprises: Dict[int, float] = {}

            dummy_obs = FoveatedObservation(
                timestamp=0.0,
                pose={"x": 0.0, "y": 0.0, "yaw": 0.0},
                peripheral_b64="",
                fovea_crops=[],
                local_obstacle_map={"front_m": 2.5, "left_m": 1.5, "right_m": 1.5},
            )
            mm.update_sensory(dummy_obs)

            for step in range(1, horizon + 1):
                is_lm = step in lm_steps
                if step == 1:
                    reason = "TOPOLOGY_CHANGE"
                    surprise = 0.99
                    summ = "Origin landmark: living room entrance doorway"
                    lm_surprises[step] = surprise
                elif is_lm:
                    reason = "PREDICTION_ERROR" if rng.random() < 0.45 else "TOPOLOGY_CHANGE"
                    surprise = float(rng.uniform(0.65, 0.98))
                    summ = f"Key junction/obstacle landmark #{step} at hall turn"
                    lm_surprises[step] = surprise
                else:
                    reason = "SKILL_COMPLETED"
                    surprise = float(rng.uniform(0.08, 0.42))
                    summ = f"Mundane straight corridor step {step}"

                evt = WakeupEvent(
                    reason=reason,
                    surprise_score=surprise,
                    error_details=summ,
                    actual_displacement_m=1.2,
                )
                cmd = PredictiveSkillCommand(
                    skill_id=f"s{step}",
                    skill_type="FOLLOW_CORRIDOR",
                    params={"speed": 0.55},
                    expected_outcome=ExpectedOutcome(
                        target_displacement_m=1.2,
                        expected_front_clearance_m=1.5,
                        trigger_condition="DISTANCE_REACHED",
                        timeout_sec=5.0,
                    ),
                    progress_summary=summ,
                    is_task_complete=False,
                )
                mm.record_transition(evt, cmd, {"x": float(step), "y": 0.0, "yaw": 0.0})

                if step == 5:
                    ctx5 = mm.build_prompt_context("Walk to the kitchen and stop near the fridge.", evt, dummy_obs, path_length_m=step * 1.2)
                    tok_step5.append(len(ctx5) / 4.0 + (5 * 414 if pol == "unbounded" else 96))
                if step == horizon:
                    ctx50 = mm.build_prompt_context("Walk to the kitchen and stop near the fridge.", evt, dummy_obs, path_length_m=step * 1.2)
                    tok_step50.append(len(ctx50) / 4.0 + (horizon * 414 if pol == "unbounded" else 96))

            kept_steps = {n.step for n in mm.episodic_nodes}
            recalls.append(len(kept_steps & lm_steps) / float(len(lm_steps)) * 100.0)
            top_m = set(sorted(lm_surprises.keys(), key=lambda s: lm_surprises[s], reverse=True)[: min(max_nodes, n_landmarks)])
            top_k_recalls.append(len(kept_steps & top_m) / float(len(top_m)) * 100.0)
            origin_kept.append(100.0 if 1 in kept_steps else 0.0)
            forgetting_rates.append(mm.stats["forgotten_events"] / float(horizon) * 100.0)
            nodes_step50.append(len(mm.episodic_nodes))

        results[label] = {
            "landmark_recall_pct": round(float(np.mean(recalls)), 2),
            "landmark_recall_std": round(float(np.std(recalls)), 2),
            "top_surprise_recall_pct": round(float(np.mean(top_k_recalls)), 2),
            "origin_retained_pct": round(float(np.mean(origin_kept)), 1),
            "forgetting_rate_pct": round(float(np.mean(forgetting_rates)), 1),
            "tokens_step5": round(float(np.mean(tok_step5)), 1),
            "tokens_step50": round(float(np.mean(tok_step50)), 1),
            "growth_50_over_5": round(float(np.mean(tok_step50) / max(np.mean(tok_step5), 1.0)), 2),
            "episodic_nodes_step50": round(float(np.mean(nodes_step50)), 2),
        }

    return {"n_trials": n_trials, "horizon": horizon, "n_landmarks": n_landmarks, "policies": results}


def run_study_a_forgetting(n_trials: int = 200, horizon: int = 50, n_landmarks: int = 8) -> Dict[str, Any]:
    """Study A: Compare Active Forgetting policies in standard (8 landmarks) & overflow (16 > 12) regimes."""
    std = _eval_forgetting_regime(n_trials=n_trials, horizon=horizon, n_landmarks=n_landmarks)
    overflow = _eval_forgetting_regime(n_trials=n_trials, horizon=horizon, n_landmarks=16)
    std["overflow_16_landmarks"] = overflow
    return std


async def run_study_b_habitat_mosaic_forgetting(api_key: str) -> Dict[str, Any]:
    """Study B: Live 10-episode Habitat ablation for Unified Foveated Mosaic + FIFO vs Surprise Forgetting."""
    spec = MODEL_REGISTRY["deepseek-v4.1-flash"]
    data = json.load(open("results/habitat_episodes.json"))
    episodes = data["episodes"]
    scenes = data["scenes"]

    variants = [
        ("ours_foveated_mosaic", True, "surprise", 12),
        ("ablation_fifo_forgetting", True, "fifo", 3),
    ]
    out_records: Dict[str, List[Dict[str, Any]]] = {}

    for vname, use_mosaic, fpol, max_nodes in variants:
        recs: List[Dict[str, Any]] = []
        print(f"\n=== Study B Variant: {vname} (mosaic={use_mosaic}, forgetting={fpol}, M={max_nodes}) ===", flush=True)
        for ep in episodes:
            sinfo = scenes[ep["scene_name"]]
            robot = Habitat3DRobotAdapter(
                glb_path=sinfo["glb_path"],
                floor_y=float(ep["floor_y"]),
                start_pose=ep["start_pose"],
                goal_xy=tuple(ep["goal_xy"]),
                waypoints_2d=ep.get("waypoints_2d", []),
                floor_samples_2d=sinfo["floor_samples_2d"],
                width=640,
                height=480,
            )
            hook = None
            if ep.get("inject_dynamic_obstacle"):
                hook, _ = make_dynamic_obstacle_hook(ep, inject_after_dist_m=1.6)
            client = S2CloudClient(
                backend="openai_compatible",
                api_base_url="https://openrouter.ai/api/v1",
                model_name=spec.openrouter_id,
                api_key=api_key,
                timeout_sec=60.0,
                max_retries=2,
                temperature=0.1,
                max_tokens=spec.max_tokens,
                reasoning_effort=spec.reasoning_effort,
                vision_only_mode=True,
                use_foveated_mosaic=use_mosaic,
                use_json_response_format=spec.use_json_format,
                input_price_per_m=spec.input_price_per_m,
                output_price_per_m=spec.output_price_per_m,
                max_budget_usd=0.5,
            )
            mem = BiomimeticMemoryManager(
                working_memory_capacity=3,
                episodic_max_nodes=max_nodes,
                forgetting_policy=fpol,
            )
            orch = AsyncBiomimeticOrchestrator(
                robot=robot,
                s2_client=client,
                memory=mem,
                verifier=PredictiveVerifier(emergency_stop_distance_m=0.48),
                controller=S1EdgeController(default_linear_speed=0.55, emergency_stop_distance_m=0.48),
                control_hz=20.0,
                use_foveated_vision=True,
                use_bounded_memory=True,
                use_async_execution=True,
                goal_success_radius_m=1.50,
                auto_stop_on_goal=True,
                method_name=vname,
                lookahead_mode="adaptive",
                scheduler=AdaptiveLookaheadScheduler(),
            )
            m = await orch.run_episode(
                instruction=ep["instruction"],
                scene_name=ep["scene_name"],
                episode_id=ep["episode_id"],
                max_sim_time_sec=200.0,
                max_s2_calls=14,
                geodesic_optimal_m=float(ep.get("geodesic_distance_m", ep.get("geodesic_optimal_m", 5.0))),
                goal_hint_fn=lambda p: robot.get_coarse_goal_hint(p),
                tick_hook=hook,
                real_time_sleep=True,
            )
            rec = m.model_dump()
            rec["duty_cycle_pct"] = round(100.0 * m.moving_time_sec / max(m.total_sim_time_sec, 1e-6), 2)
            rec["memory_stats"] = mem.stats
            recs.append(rec)
            print(
                f"  {ep['episode_id']:22s} | SR={int(m.success)} SPL={m.spl:.3f} "
                f"calls={m.s2_api_calls:2d} tok={m.total_tokens:5d} peak={m.peak_prompt_tokens:4d} "
                f"duty={rec['duty_cycle_pct']:5.1f}% time={m.total_sim_time_sec:4.1f}s "
                f"forgot={mem.stats['forgotten_events']} ${m.total_cost_usd:.4f}",
                flush=True,
            )
        out_records[vname] = recs

    summary = {}
    for vname, recs in out_records.items():
        summary[vname] = {
            "n": len(recs),
            "sr_pct": round(100.0 * float(np.mean([r["success"] for r in recs])), 1),
            "spl": round(float(np.mean([r["spl"] for r in recs])), 3),
            "calls": round(float(np.mean([r["s2_api_calls"] for r in recs])), 2),
            "tokens": round(float(np.mean([r["total_tokens"] for r in recs])), 1),
            "peak_prompt_tokens": round(float(np.mean([r["peak_prompt_tokens"] for r in recs])), 1),
            "time_s": round(float(np.mean([r["total_sim_time_sec"] for r in recs])), 2),
            "duty_pct": round(float(np.mean([r["duty_cycle_pct"] for r in recs])), 1),
            "collisions": round(float(np.mean([r["collisions"] for r in recs])), 2),
            "cost_usd": round(float(np.mean([r["total_cost_usd"] for r in recs])), 5),
            "total_cost_usd": round(float(np.sum([r["total_cost_usd"] for r in recs])), 4),
        }
    return {"summary": summary, "records": out_records}


async def run_study_c_r2rce_stop_gate(
    api_key: str,
    episodes_json: str,
    max_episodes: int,
    output_path: str,
    scenes_filter: str = "",
) -> None:
    """Study C: Official R2R-CE with Unified Foveated Mosaic + Biomimetic Episodic Stop Gate."""
    spec = MODEL_REGISTRY["deepseek-v4.1-flash"]
    raw = json.load(open(episodes_json))
    episodes = raw["episodes"][:max_episodes]
    if scenes_filter:
        allowed = {s.strip() for s in scenes_filter.split(",") if s.strip()}
        episodes = [e for e in episodes if e["scene_name"] in allowed]
    episodes = sorted(episodes, key=lambda e: (e["scene_name"], e["episode_id"]))

    floor_by_scene: Dict[str, List[List[float]]] = {}
    if "floor_samples_2d" in raw:
        for e in episodes:
            floor_by_scene[e["scene_name"]] = raw["floor_samples_2d"]
    elif "floor_samples_by_scene" in raw:
        floor_by_scene = raw["floor_samples_by_scene"]

    records: List[Dict[str, Any]] = []
    if os.path.exists(output_path):
        records = json.load(open(output_path)).get("records", [])
    done_ids = {r["episode_id"] for r in records}
    total_spend = sum(float(r.get("total_cost_usd", 0.0)) for r in records)

    print(f"=== Study C Episodic Stop Gate | {episodes_json} | eps={len(episodes)} | resumed={len(records)} ===", flush=True)
    for ep in episodes:
        if ep["episode_id"] in done_ids:
            continue
        robot = Habitat3DRobotAdapter(
            glb_path=ep["glb_path"],
            floor_y=float(ep["floor_y"]),
            start_pose=ep["start_pose"],
            goal_xy=tuple(ep["goal_xy"]),
            floor_samples_2d=floor_by_scene.get(ep["scene_name"]),
            width=640,
            height=480,
        )
        client = S2CloudClient(
            backend="openai_compatible",
            api_base_url="https://openrouter.ai/api/v1",
            model_name=spec.openrouter_id,
            api_key=api_key,
            timeout_sec=60.0,
            max_retries=2,
            temperature=0.1,
            max_tokens=320,
            reasoning_effort=spec.reasoning_effort,
            vlnce_language_only=True,
            use_foveated_mosaic=True,
            enable_episodic_stop_gate=True,
            use_json_response_format=True,
            input_price_per_m=spec.input_price_per_m,
            output_price_per_m=spec.output_price_per_m,
            max_budget_usd=1.0,
        )
        mem = BiomimeticMemoryManager(forgetting_policy="surprise")
        orch = AsyncBiomimeticOrchestrator(
            robot=robot,
            s2_client=client,
            memory=mem,
            verifier=PredictiveVerifier(emergency_stop_distance_m=0.45),
            controller=S1EdgeController(default_linear_speed=0.55, emergency_stop_distance_m=0.45),
            control_hz=20.0,
            use_foveated_vision=True,
            use_bounded_memory=True,
            use_async_execution=True,
            goal_success_radius_m=float(ep.get("goal_radius_m", 3.0)),
            auto_stop_on_goal=False,
            method_name="DeepSeek-V4.1 [Biomimetic Mosaic + Episodic Stop]",
            lookahead_mode="adaptive",
            scheduler=AdaptiveLookaheadScheduler(),
        )
        t0 = time.monotonic()
        m = await orch.run_episode(
            instruction=ep["instruction"],
            scene_name=ep["scene_name"],
            episode_id=ep["episode_id"],
            max_sim_time_sec=60.0,
            max_s2_calls=18,
            geodesic_optimal_m=float(ep.get("geodesic_optimal_m", 6.0)),
            goal_hint_fn=None,
            real_time_sleep=True,
        )
        min_d = float(orch.last_episode_min_dist_m)
        rec = m.model_dump()
        rec.update(
            {
                "mode": "ours_mosaic_stop",
                "model_short_id": spec.short_id,
                "goal_radius_m": float(ep.get("goal_radius_m", 3.0)),
                "navigation_error_m": round(float(m.distance_to_goal_m), 3),
                "min_dist_to_goal_m": round(min_d, 3),
                "oracle_success": bool(min_d <= float(ep.get("goal_radius_m", 3.0))),
                "stopped_by_s2": bool(orch.last_episode_stopped_by_s2),
                "duty_cycle_pct": round(100.0 * m.moving_time_sec / max(m.total_sim_time_sec, 1e-6), 2),
                "memory_stats": mem.stats,
            }
        )
        records.append(rec)
        done_ids.add(ep["episode_id"])
        total_spend += float(m.total_cost_usd)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"n_records": len(records), "total_cost_usd": round(total_spend, 5), "records": records}, f, indent=2)
        print(
            f"  [{len(records):2d}] {ep['episode_id']:32s} | StrictSR={int(m.success)} OSR={int(rec['oracle_success'])} "
            f"SPL={m.spl:.3f} NE={rec['navigation_error_m']:5.2f}m stop={int(rec['stopped_by_s2'])} "
            f"calls={m.s2_api_calls:2d} tok={m.total_tokens:5d} duty={rec['duty_cycle_pct']:5.1f}% "
            f"${m.total_cost_usd:.4f} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )

    sr_strict = 100.0 * float(np.mean([r["success"] for r in records]))
    sr_3m = 100.0 * float(np.mean([r["navigation_error_m"] <= 3.0 for r in records]))
    osr = 100.0 * float(np.mean([r["oracle_success"] for r in records]))
    spl = float(np.mean([r["spl"] for r in records]))
    tok = float(np.mean([r["total_tokens"] for r in records]))
    duty = float(np.mean([r["duty_cycle_pct"] for r in records]))
    stops = 100.0 * float(np.mean([r["stopped_by_s2"] for r in records]))
    print(
        f"=== SUMMARY ({len(records)} eps): StrictSR={sr_strict:.1f}% | SPL={spl:.3f} | "
        f"SR@3m={sr_3m:.1f}% | OSR={osr:.1f}% | Stopped={stops:.1f}% | Tok={tok:.0f} | Duty={duty:.1f}% | Spend=${total_spend:.4f} ===",
        flush=True,
    )


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=["a", "b", "c"], required=True)
    parser.add_argument("--episodes-json", default="results/mp3d_17DRP5sb8fy_r2rce_episodes.json")
    parser.add_argument("--max-episodes", type=int, default=24)
    parser.add_argument("--scenes", default="")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    if args.study == "a":
        res = run_study_a_forgetting()
        out = args.output or "results/study_a_forgetting_benchmark.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(json.dumps(res, indent=2))
    elif args.study == "b":
        api_key = os.environ["OPENROUTER_API_KEY"].strip()
        res = await run_study_b_habitat_mosaic_forgetting(api_key)
        out = args.output or "results/study_b_mosaic_forgetting_habitat.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print("\n=== STUDY B SUMMARY ===")
        print(json.dumps(res["summary"], indent=2))
    elif args.study == "c":
        api_key = os.environ["OPENROUTER_API_KEY"].strip()
        out = args.output or "results/study_c_r2rce_17DRP5_stop_gate.json"
        await run_study_c_r2rce_stop_gate(api_key, args.episodes_json, args.max_episodes, out, args.scenes)


if __name__ == "__main__":
    asyncio.run(main())
