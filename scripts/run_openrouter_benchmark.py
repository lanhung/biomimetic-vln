"""Multi-Model OpenRouter Benchmark Suite on Real 3D Habitat Photogrammetry Scans.

Evaluates 9 live multimodal models (Qwen3-VL 8B/30B/235B scaling ladder, DeepSeek-V4.1-Flash,
GLM-5.3-Flash, Kimi-K3.1-Pro 2.8T, plus Anthropic Claude Sonnet 5.6, Fable 5.2, and Opus 5.6)
across all 10 verified real-3D Habitat episodes under:
  - Setting A ("waypoint"): Geodesic waypoint compass (fair systems & ablation benchmark)
  - Setting B ("compass"): Coarse straight-line PointNav compass (NO waypoint oracle;
    tests genuine visual doorway/corridor/furniture reasoning from foveated vs. full-res views)

Supports 6-way systematic ablations including Adaptive Risk-Aware Lookahead (alpha*) vs.
Fixed Lookahead (alpha=0.45), crash-resilient checkpointing, and hard USD budget guard.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from biomimetic_vln.adapters.habitat_robot_adapter import Habitat3DRobotAdapter
from biomimetic_vln.core.async_orchestrator import (
    AsyncBiomimeticOrchestrator,
    SyncBaselineOrchestrator,
)
from biomimetic_vln.core.memory_manager import BiomimeticMemoryManager
from biomimetic_vln.core.predictive_verifier import PredictiveVerifier
from biomimetic_vln.models.s1_edge_controller import S1EdgeController
from biomimetic_vln.models.s2_cloud_client import BudgetExceededError, S2CloudClient
from scripts.run_habitat_benchmark import make_dynamic_obstacle_hook


@dataclass(frozen=True)
class ModelSpec:
    short_id: str
    openrouter_id: str
    family: str
    params_label: str
    is_open_weight: bool
    input_price_per_m: float
    output_price_per_m: float
    reasoning_effort: Optional[str] = None
    max_tokens: int = 240
    use_json_format: bool = True


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "qwen3-vl-8b": ModelSpec(
        short_id="qwen3-vl-8b",
        openrouter_id="qwen/qwen3-vl-8b-instruct",
        family="Qwen3-VL (CN Open)",
        params_label="8B Dense",
        is_open_weight=True,
        input_price_per_m=0.10,
        output_price_per_m=0.40,
        reasoning_effort=None,
        max_tokens=220,
    ),
    "qwen3-vl-30b": ModelSpec(
        short_id="qwen3-vl-30b",
        openrouter_id="qwen/qwen3-vl-30b-a3b-instruct",
        family="Qwen3-VL (CN Open)",
        params_label="30B-A3B",
        is_open_weight=True,
        input_price_per_m=0.15,
        output_price_per_m=0.60,
        reasoning_effort=None,
        max_tokens=220,
    ),
    "qwen3-vl-235b": ModelSpec(
        short_id="qwen3-vl-235b",
        openrouter_id="qwen/qwen3-vl-235b-a22b-instruct",
        family="Qwen3-VL (CN Open)",
        params_label="235B-A22B",
        is_open_weight=True,
        input_price_per_m=0.20,
        output_price_per_m=0.88,
        reasoning_effort=None,
        max_tokens=220,
    ),
    "glm-5.3-flash": ModelSpec(
        short_id="glm-5.3-flash",
        openrouter_id="z-ai/glm-5.3-flash",
        family="GLM (CN Open)",
        params_label="GLM-5.3-Flash",
        is_open_weight=True,
        input_price_per_m=0.042,
        output_price_per_m=0.184,
        reasoning_effort="low",
        max_tokens=420,
    ),
    "deepseek-v4.1-flash": ModelSpec(
        short_id="deepseek-v4.1-flash",
        openrouter_id="deepseek/deepseek-v4.1-flash",
        family="DeepSeek (CN Open)",
        params_label="552B-A8/16B",
        is_open_weight=True,
        input_price_per_m=0.05,
        output_price_per_m=0.48,
        reasoning_effort="none",
        max_tokens=260,
    ),
    "deepseek-v4.1-think": ModelSpec(
        short_id="deepseek-v4.1-think",
        openrouter_id="deepseek/deepseek-v4.1-flash",
        family="DeepSeek (CN Open, CoT)",
        params_label="552B-A8/16B (CoT)",
        is_open_weight=True,
        input_price_per_m=0.05,
        output_price_per_m=0.48,
        reasoning_effort="low",
        max_tokens=900,
    ),
    "kimi-k3.1-pro": ModelSpec(
        short_id="kimi-k3.1-pro",
        openrouter_id="moonshotai/kimi-k3.1-pro",
        family="Kimi (CN Open)",
        params_label="2.8T MoE",
        is_open_weight=True,
        input_price_per_m=0.23,
        output_price_per_m=8.99,
        reasoning_effort="low",
        max_tokens=900,
    ),
    "claude-sonnet-5.6": ModelSpec(
        short_id="claude-sonnet-5.6",
        openrouter_id="anthropic/claude-sonnet-5.6",
        family="Anthropic (Frontier)",
        params_label="Sonnet 5.6",
        is_open_weight=False,
        input_price_per_m=2.00,
        output_price_per_m=10.00,
        reasoning_effort="low",
        max_tokens=900,
        use_json_format=False,
    ),
    "claude-fable-5.2": ModelSpec(
        short_id="claude-fable-5.2",
        openrouter_id="anthropic/claude-fable-5.2",
        family="Anthropic (Frontier)",
        params_label="Fable 5.2",
        is_open_weight=False,
        input_price_per_m=8.00,
        output_price_per_m=40.00,
        reasoning_effort="low",
        max_tokens=900,
        use_json_format=False,
    ),
    "claude-opus-5.6": ModelSpec(
        short_id="claude-opus-5.6",
        openrouter_id="anthropic/claude-opus-5.6",
        family="Anthropic (Frontier)",
        params_label="Opus 5.6",
        is_open_weight=False,
        input_price_per_m=4.00,
        output_price_per_m=20.00,
        reasoning_effort="low",
        max_tokens=900,
        use_json_format=False,
    ),
}


async def run_episode_variant(
    spec: ModelSpec,
    method_key: str,
    guidance_mode: str,
    ep: Dict[str, Any],
    floor_samples_2d: Optional[List[List[float]]],
    api_key: str,
    api_base_url: str,
    max_s2_calls: int,
    remaining_budget_usd: float,
    dry_run: bool = False,
) -> Dict[str, Any]:
    robot = Habitat3DRobotAdapter(
        glb_path=ep["glb_path"],
        floor_y=ep["floor_y"],
        start_pose=ep["start_pose"],
        goal_xy=tuple(ep["goal_xy"]),
        waypoints_2d=ep["waypoints_2d"],
        floor_samples_2d=floor_samples_2d,
        width=640,
        height=480,
    )

    vision_only = guidance_mode == "compass"
    goal_hint_fn = robot.get_coarse_goal_hint if vision_only else robot.get_waypoint_hint

    s2_client = S2CloudClient(
        backend="mock" if dry_run else "openai_compatible",
        api_base_url=api_base_url,
        model_name=spec.openrouter_id,
        api_key=api_key,
        timeout_sec=90.0,
        max_retries=2,
        temperature=0.05,
        max_tokens=spec.max_tokens,
        reasoning_effort=spec.reasoning_effort,
        vision_only_mode=vision_only,
        use_json_response_format=spec.use_json_format,
        input_price_per_m=spec.input_price_per_m,
        output_price_per_m=spec.output_price_per_m,
        max_budget_usd=remaining_budget_usd,
        goal_xy_for_mock=tuple(ep["goal_xy"]),
    )
    hook, obs_state = make_dynamic_obstacle_hook(ep)

    preempted_calls = 0
    avg_alpha = 0.0

    if method_key == "baseline":
        orch = SyncBaselineOrchestrator(
            robot=robot,
            s2_client=s2_client,
            history_frames=4,
            image_resize=(448, 336),
            goal_success_radius_m=1.50,
            method_name="Baseline (Full-Res + 4-Frame + Sync)",
        )
        metrics = await orch.run_episode(
            instruction=ep["instruction"],
            scene_name=ep["scene_name"],
            episode_id=ep["episode_id"],
            max_steps=max(max_s2_calls, 18),
            geodesic_optimal_m=ep["geodesic_distance_m"],
            goal_hint_fn=goal_hint_fn,
            tick_hook=hook,
        )
        episodic_nodes = []
    else:
        cfg_map = {
            "ours": ("Ours (Biomimetic S2-S1-S0 + Adaptive a*)", True, True, True, "adaptive"),
            "fixed_alpha": ("Fixed Lookahead (a=0.45)", True, True, True, "fixed"),
            "wo_fovea": ("w/o Foveated Vision", False, True, True, "adaptive"),
            "wo_memory": ("w/o Bounded Memory", True, False, True, "adaptive"),
            "wo_async": ("w/o Predictive Async", True, True, False, "none"),
        }
        m_name, use_fov, use_mem, use_async, la_mode = cfg_map[method_key]
        mem = BiomimeticMemoryManager(working_memory_capacity=3, episodic_max_nodes=12)
        orch = AsyncBiomimeticOrchestrator(
            robot=robot,
            s2_client=s2_client,
            memory=mem,
            verifier=PredictiveVerifier(emergency_stop_distance_m=0.48),
            controller=S1EdgeController(default_linear_speed=0.55, emergency_stop_distance_m=0.48),
            use_foveated_vision=use_fov,
            use_bounded_memory=use_mem,
            use_async_execution=use_async,
            full_image_resize=(640, 480),
            unbounded_history_frames=4,
            goal_success_radius_m=1.50,
            method_name=m_name,
            lookahead_mode=la_mode,
        )
        metrics = await orch.run_episode(
            instruction=ep["instruction"],
            scene_name=ep["scene_name"],
            episode_id=ep["episode_id"],
            max_sim_time_sec=200.0,
            max_s2_calls=max_s2_calls,
            geodesic_optimal_m=ep["geodesic_distance_m"],
            goal_hint_fn=goal_hint_fn,
            tick_hook=hook,
            real_time_sleep=not dry_run,
        )
        preempted_calls = orch.last_episode_preempted_calls
        avg_alpha = (
            sum(orch.last_episode_alphas) / len(orch.last_episode_alphas)
            if orch.last_episode_alphas
            else 1.0
        )
        episodic_nodes = [
            {"x": n.x, "y": n.y, "reason": n.reason, "surprise": n.surprise_score, "summary": n.summary}
            for n in mem.episodic_nodes
        ]

    traj = robot.pose_history[::5]
    if robot.pose_history and traj[-1] != robot.pose_history[-1]:
        traj.append(robot.pose_history[-1])

    rec = metrics.model_dump()
    rec["method_key"] = method_key
    rec["guidance_mode"] = guidance_mode
    rec["model_short_id"] = spec.short_id
    rec["vlm_model"] = spec.openrouter_id
    rec["model_family"] = spec.family
    rec["params_label"] = spec.params_label
    rec["is_open_weight"] = spec.is_open_weight
    rec["dynamic_obstacle_injected"] = bool(obs_state["injected"])
    rec["preempted_speculative_calls"] = preempted_calls
    rec["avg_lookahead_alpha"] = round(avg_alpha, 4)
    rec["trajectory_2d"] = [[round(p["x"], 3), round(p["y"], 3)] for p in traj]
    rec["episodic_nodes"] = episodic_nodes
    return rec


async def main() -> None:
    parser = argparse.ArgumentParser(description="OpenRouter Multi-Model 3D Habitat VLN Benchmark")
    parser.add_argument("--episodes", default="results/habitat_episodes.json")
    parser.add_argument("--output", default="results/openrouter_multimodel_results.json")
    parser.add_argument("--api-url", default="https://openrouter.ai/api/v1")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "qwen3-vl-8b",
            "qwen3-vl-30b",
            "qwen3-vl-235b",
            "glm-5.3-flash",
            "deepseek-v4.1-flash",
            "deepseek-v4.1-think",
            "kimi-k3.1-pro",
            "claude-sonnet-5.6",
            "claude-fable-5.2",
            "claude-opus-5.6",
        ],
    )
    parser.add_argument("--methods", nargs="+", default=["ours", "baseline"])
    parser.add_argument(
        "--ablation-models",
        nargs="*",
        default=["qwen3-vl-235b", "deepseek-v4.1-flash"],
    )
    parser.add_argument("--guidance-modes", nargs="+", default=["compass", "waypoint"])
    parser.add_argument("--episode-indices", nargs="*", type=int, default=None)
    parser.add_argument("--max-calls", type=int, default=14)
    parser.add_argument("--max-budget-usd", type=float, default=22.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not args.dry_run and not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable is required unless --dry-run is set.")

    with open(args.episodes, "r", encoding="utf-8") as f:
        ds = json.load(f)
    episodes = ds["episodes"]
    if args.episode_indices:
        episodes = [episodes[i] for i in args.episode_indices if i < len(episodes)]

    results: List[Dict[str, Any]] = []
    done_keys = set()
    spent_usd = 0.0
    if os.path.exists(args.output) and not args.dry_run:
        try:
            prev = json.load(open(args.output, "r", encoding="utf-8"))
            results = prev.get("runs", [])
            for r in results:
                done_keys.add((r["model_short_id"], r["guidance_mode"], r["method_key"], r["episode_id"]))
                spent_usd += float(r.get("total_cost_usd", 0.0))
        except Exception:  # noqa: BLE001
            pass

    plan: List[tuple[ModelSpec, str, str, Dict[str, Any]]] = []
    for m_id in args.models:
        if m_id not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model '{m_id}'. Available: {list(MODEL_REGISTRY.keys())}")
        spec = MODEL_REGISTRY[m_id]
        for g_mode in args.guidance_modes:
            methods_for_run = list(args.methods)
            if g_mode == "compass" and m_id in (args.ablation_models or []):
                for ab in ("fixed_alpha", "wo_fovea", "wo_memory", "wo_async"):
                    if ab not in methods_for_run:
                        methods_for_run.append(ab)
            for ep in episodes:
                for mk in methods_for_run:
                    plan.append((spec, g_mode, mk, ep))

    print(
        f"Planned {len(plan)} runs across {len(args.models)} models, "
        f"{len(episodes)} real 3D episodes, budget cap=${args.max_budget_usd:.2f} "
        f"(already spent=${spent_usd:.4f}, dry_run={args.dry_run})",
        flush=True,
    )

    for idx, (spec, g_mode, mk, ep) in enumerate(plan, start=1):
        key = (spec.short_id, g_mode, mk, ep["episode_id"])
        if key in done_keys:
            print(f"[{idx}/{len(plan)}] SKIP cached {key}", flush=True)
            continue

        remaining = max(0.0, args.max_budget_usd - spent_usd)
        if not args.dry_run and remaining <= 0.02:
            print(f"STOPPING: budget cap reached (${spent_usd:.4f} / ${args.max_budget_usd:.2f}).", flush=True)
            break

        print(
            f"[{idx}/{len(plan)}] model={spec.short_id} mode={g_mode} method={mk} "
            f"ep={ep['episode_id']} (gdist={ep['geodesic_distance_m']}m, dyn={ep['inject_dynamic_obstacle']})...",
            flush=True,
        )
        t0 = time.monotonic()
        floor_samples = ds.get("scenes", {}).get(ep["scene_name"], {}).get("floor_samples_2d")
        try:
            rec = await run_episode_variant(
                spec=spec,
                method_key=mk,
                guidance_mode=g_mode,
                ep=ep,
                floor_samples_2d=floor_samples,
                api_key=api_key,
                api_base_url=args.api_url,
                max_s2_calls=args.max_calls,
                remaining_budget_usd=remaining,
                dry_run=args.dry_run,
            )
        except BudgetExceededError as exc:
            print(f"BUDGET GUARD TRIGGERED: {exc}", flush=True)
            break

        dt_wall = time.monotonic() - t0
        ep_cost = float(rec.get("total_cost_usd", 0.0))
        spent_usd += ep_cost
        results.append(rec)
        done_keys.add(key)

        avg_lat = (
            sum(c["latency_sec"] for c in rec["call_logs"]) / max(1, len(rec["call_logs"]))
            if rec["call_logs"]
            else 0.0
        )
        fb_calls = sum(1 for c in rec["call_logs"] if c.get("json_parse_fallback"))
        print(
            f"   -> SR={int(rec['success'])} SPL={rec['spl']:.3f} dist={rec['distance_to_goal_m']:.2f}m "
            f"calls={rec['s2_api_calls']} (fb={fb_calls}) avgLat={avg_lat:.2f}s tok={rec['total_tokens']:,} "
            f"cost=${ep_cost:.4f} (cum=${spent_usd:.4f}) wall={dt_wall:.1f}s coll={rec['collisions']}",
            flush=True,
        )

        if not args.dry_run:
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "api_url": args.api_url,
                        "total_cost_usd": round(spent_usd, 6),
                        "runs": results,
                    },
                    f,
                    indent=2,
                )


if __name__ == "__main__":
    asyncio.run(main())
