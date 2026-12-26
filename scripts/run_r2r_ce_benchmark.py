"""Official R2R-CE / RxR-CE Pure Natural-Language & Unseen HM3D Benchmark Runner.

Supports two ICML evaluation suites:
  1. `--benchmark r2rce`: Strict Vision-and-Language Navigation in Continuous Environments (VLN-CE).
     - Pure natural-language instructions (NO GPS, NO compass, NO geodesic waypoints).
     - Explicit VLM STOP required (`auto_stop_on_goal=False`).
     - Official R2R-CE metrics: SR (3.0 m), OSR (Oracle Success Rate, min_dist <= 3.0 m),
       SPL, NE (Navigation Error), TL (Trajectory Length), S2 Calls, Tokens, Duty Cycle, Cost USD.
     - Works out-of-the-box on the 50-episode public Matterport3D 17DRP5sb8fy suite AND accepts any
       standard `--episodes-gz .../R2R_VLNCE_v1-3/val_unseen/val_unseen.json.gz --scenes-dir .../mp3d`
       once institutional Matterport3D scans are downloaded.
  2. `--benchmark hm3d`: Unseen multi-house generalization across 3 photorealistic HM3D v0.2 homes
     (00337-CFVBbU9Rsyb, 00770-NBg5UqG3di3, 00861-GLAQ4DNUx5U; 30 episodes) under pure-visual compass mode.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import math
import os
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from biomimetic_vln.adapters.habitat_robot_adapter import Habitat3DRobotAdapter
from biomimetic_vln.core.adaptive_scheduler import AdaptiveLookaheadScheduler
from biomimetic_vln.core.async_orchestrator import (
    AsyncBiomimeticOrchestrator,
    SyncBaselineOrchestrator,
)
from biomimetic_vln.core.memory_manager import BiomimeticMemoryManager
from biomimetic_vln.core.predictive_verifier import PredictiveVerifier
from biomimetic_vln.models.s1_edge_controller import S1EdgeController
from biomimetic_vln.models.s2_cloud_client import BudgetExceededError, S2CloudClient
from scripts.run_openrouter_benchmark import MODEL_REGISTRY, ModelSpec


def _quat_to_2d_yaw(q: List[float]) -> float:
    qx, qy, qz, qw = [float(v) for v in q]
    fx = -2.0 * (qx * qz + qw * qy)
    fz = -(1.0 - 2.0 * (qx * qx + qy * qy))
    return float(math.atan2(-fz, fx))


def _resolve_mp3d_glb(scenes_dir: str, scene_rel: str) -> Optional[str]:
    """Locate a Matterport3D Habitat .glb across common download_mp.py extraction layouts."""
    scene_id = os.path.basename(os.path.dirname(scene_rel))
    candidates = [
        os.path.join(scenes_dir, scene_rel),
        os.path.join(scenes_dir, scene_rel.replace("mp3d/", "", 1)),
        os.path.join(scenes_dir, scene_id, f"{scene_id}.glb"),
        os.path.join(scenes_dir, "mp3d", scene_id, f"{scene_id}.glb"),
        os.path.join(scenes_dir, "v1", "scans", scene_id, "habitat", f"{scene_id}.glb"),
        os.path.join(scenes_dir, "v1", "tasks", "mp3d", scene_id, f"{scene_id}.glb"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def load_external_r2rce_gz(
    episodes_gz: str,
    scenes_dir: str,
    max_episodes: int = 100,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[List[float]]]]:
    """Load official R2R_VLNCE_v1-3 / RxR split with deterministic round-robin scene stratification."""
    with gzip.open(episodes_gz, "rt", encoding="utf-8") as f:
        data = json.load(f)
    raw_eps = data.get("episodes", [])
    by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_trajs: Dict[str, set] = defaultdict(set)
    overflow_by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for ep in raw_eps:
        scene_rel = ep["scene_id"]  # e.g. 'mp3d/2azQ1b91cZZ/2azQ1b91cZZ.glb'
        glb_path = _resolve_mp3d_glb(scenes_dir, scene_rel)
        if not glb_path:
            continue
        sp = ep["start_position"]
        gp = ep["goals"][0]["position"]
        instr = ep["instruction"]["instruction_text"].strip()
        scene_name = os.path.basename(os.path.dirname(glb_path))
        traj_id = int(ep.get("trajectory_id", ep["episode_id"]))
        entry = {
            "episode_id": f"r2rce_{ep['episode_id']}",
            "r2r_episode_id": int(ep["episode_id"]),
            "trajectory_id": traj_id,
            "source_split": os.path.basename(episodes_gz).replace(".json.gz", ""),
            "scene_name": scene_name,
            "glb_path": glb_path,
            "floor_y": float(sp[1]),
            "start_pose": {
                "x": float(sp[0]),
                "y": float(-sp[2]),
                "yaw": _quat_to_2d_yaw(ep["start_rotation"]),
            },
            "goal_xy": [float(gp[0]), float(-gp[2])],
            "goal_radius_m": float(ep["goals"][0].get("radius", 3.0)),
            "geodesic_optimal_m": float(ep.get("info", {}).get("geodesic_distance", 6.0)),
            "instruction": instr,
            "reference_path_2d": [[float(p[0]), float(-p[2])] for p in ep.get("reference_path", [])],
        }
        # Prioritize unique trajectories first per scene for maximum route diversity
        if traj_id not in seen_trajs[scene_name]:
            seen_trajs[scene_name].add(traj_id)
            by_scene[scene_name].append(entry)
        else:
            overflow_by_scene[scene_name].append(entry)

    if not by_scene:
        raise FileNotFoundError(
            f"No matching MP3D .glb files found under {scenes_dir} for {episodes_gz}. "
            "Ensure licensed MP3D scans are extracted as <scenes_dir>/<scene_id>/<scene_id>.glb."
        )

    # Round-robin across sorted scene IDs so --max-episodes covers all 11 val_unseen scenes evenly
    ordered_scenes = sorted(by_scene.keys())
    queues = {s: by_scene[s] + overflow_by_scene[s] for s in ordered_scenes}
    episodes: List[Dict[str, Any]] = []
    idx = 0
    while len(episodes) < max_episodes:
        added_any = False
        for s in ordered_scenes:
            if idx < len(queues[s]):
                episodes.append(queues[s][idx])
                added_any = True
                if len(episodes) >= max_episodes:
                    break
        if not added_any:
            break
        idx += 1

    return episodes, {}


def make_client(
    spec: ModelSpec,
    api_key: str,
    api_base: str,
    max_budget_usd: float,
    vlnce_language_only: bool,
    vision_only_mode: bool,
) -> S2CloudClient:
    return S2CloudClient(
        backend="openai_compatible",
        api_base_url=api_base,
        model_name=spec.openrouter_id,
        api_key=api_key,
        timeout_sec=60.0,
        max_retries=2,
        temperature=0.1,
        max_tokens=spec.max_tokens,
        reasoning_effort=spec.reasoning_effort,
        extra_headers={
            "HTTP-Referer": "https://github.com/lanhung/biomimetic-vln",
            "X-Title": "Biomimetic-VLN ICML VLN-CE Benchmark",
        },
        vision_only_mode=vision_only_mode,
        vlnce_language_only=vlnce_language_only,
        use_json_response_format=spec.use_json_format,
        input_price_per_m=spec.input_price_per_m,
        output_price_per_m=spec.output_price_per_m,
        max_budget_usd=max_budget_usd,
    )


async def run_single_episode(
    spec: ModelSpec,
    mode: str,
    benchmark: str,
    ep: Dict[str, Any],
    floor_samples: Optional[List[List[float]]],
    api_key: str,
    api_base: str,
    remaining_budget: float,
    max_s2_calls: int,
    max_sim_time_sec: float,
) -> Dict[str, Any]:
    is_r2rce = benchmark == "r2rce"
    goal_radius = float(ep.get("goal_radius_m", 3.0)) if is_r2rce else 1.4

    robot = Habitat3DRobotAdapter(
        glb_path=ep["glb_path"],
        floor_y=float(ep["floor_y"]),
        start_pose=ep["start_pose"],
        goal_xy=tuple(ep["goal_xy"]),
        waypoints_2d=ep.get("waypoints_2d", []),
        floor_samples_2d=floor_samples,
        width=640,
        height=480,
    )

    client = make_client(
        spec=spec,
        api_key=api_key,
        api_base=api_base,
        max_budget_usd=remaining_budget,
        vlnce_language_only=is_r2rce,
        vision_only_mode=(not is_r2rce),
    )

    goal_hint_fn = None if is_r2rce else (lambda p: robot.get_coarse_goal_hint(p))
    geod = float(ep.get("geodesic_optimal_m", 6.0))

    if mode == "baseline":
        orch = SyncBaselineOrchestrator(
            robot=robot,
            s2_client=client,
            controller=S1EdgeController(default_linear_speed=0.55),
            control_hz=20.0,
            history_frames=4,
            image_resize=(480, 360),
            goal_success_radius_m=goal_radius,
            auto_stop_on_goal=(not is_r2rce),
            method_name=f"{spec.short_id} [Sync Baseline]",
        )
        m = await orch.run_episode(
            instruction=ep["instruction"],
            scene_name=ep["scene_name"],
            episode_id=ep["episode_id"],
            max_steps=max_s2_calls,
            geodesic_optimal_m=geod,
            goal_hint_fn=goal_hint_fn,
        )
        min_dist_m = float(orch.last_episode_min_dist_m)
        stopped_by_s2 = bool(orch.last_episode_stopped_by_s2)
        preempted = 0
        alphas: List[float] = []
    else:
        lookahead_mode = "fixed" if mode == "fixed_alpha" else "adaptive"
        orch = AsyncBiomimeticOrchestrator(
            robot=robot,
            s2_client=client,
            memory=BiomimeticMemoryManager(),
            verifier=PredictiveVerifier(emergency_stop_distance_m=0.45),
            controller=S1EdgeController(default_linear_speed=0.55, emergency_stop_distance_m=0.45),
            control_hz=20.0,
            use_foveated_vision=True,
            use_bounded_memory=True,
            use_async_execution=True,
            goal_success_radius_m=goal_radius,
            auto_stop_on_goal=(not is_r2rce),
            method_name=f"{spec.short_id} [Ours Adaptive α*]" if lookahead_mode == "adaptive" else f"{spec.short_id} [Fixed α=0.45]",
            lookahead_mode=lookahead_mode,
            fixed_lookahead_alpha=0.45,
            scheduler=AdaptiveLookaheadScheduler(),
        )
        m = await orch.run_episode(
            instruction=ep["instruction"],
            scene_name=ep["scene_name"],
            episode_id=ep["episode_id"],
            max_sim_time_sec=max_sim_time_sec,
            max_s2_calls=max_s2_calls,
            geodesic_optimal_m=geod,
            goal_hint_fn=goal_hint_fn,
            real_time_sleep=True,
        )
        min_dist_m = float(orch.last_episode_min_dist_m)
        stopped_by_s2 = bool(orch.last_episode_stopped_by_s2)
        preempted = int(orch.last_episode_preempted_calls)
        alphas = [round(a, 3) for a in orch.last_episode_alphas]

    osr = bool(min_dist_m <= goal_radius)
    rec = m.model_dump()
    rec.update(
        {
            "benchmark": benchmark,
            "model_short_id": spec.short_id,
            "openrouter_id": spec.openrouter_id,
            "model_family": spec.family,
            "mode": mode,
            "source_split": ep.get("source_split", "unseen"),
            "goal_radius_m": goal_radius,
            "navigation_error_m": round(float(m.distance_to_goal_m), 3),
            "min_dist_to_goal_m": round(min_dist_m, 3),
            "oracle_success": osr,
            "stopped_by_s2": stopped_by_s2,
            "preempted_calls": preempted,
            "alphas": alphas,
            "duty_cycle_pct": round(100.0 * m.moving_time_sec / max(m.total_sim_time_sec, 1e-6), 2),
            "fallback_calls": sum(1 for c in m.call_logs if c.json_parse_fallback),
            "mean_s2_latency_sec": round(
                sum(c.latency_sec for c in m.call_logs) / max(len(m.call_logs), 1), 3
            ),
            "trajectory_2d": [[round(p["x"], 3), round(p["y"], 3)] for p in robot.pose_history[::4]],
        }
    )
    return rec


async def main() -> None:
    parser = argparse.ArgumentParser(description="Official R2R-CE & Unseen HM3D Benchmark Runner")
    parser.add_argument("--benchmark", choices=["r2rce", "hm3d"], default="r2rce")
    parser.add_argument("--episodes-json", default=None, help="Pre-extracted episodes JSON cache")
    parser.add_argument("--episodes-gz", default=None, help="Official R2R_VLNCE_v1-3/.../val_unseen.json.gz")
    parser.add_argument("--scenes-dir", default=None, help="Directory containing licensed MP3D <scene>/<scene>.glb")
    parser.add_argument("--models", default="deepseek-v4.1-flash,glm-5.3-flash")
    parser.add_argument("--modes", default="ours,baseline")
    parser.add_argument("--scenes", default=None, help="Optional comma-separated scene_name filter")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=50)
    parser.add_argument("--max-s2-calls", type=int, default=22)
    parser.add_argument("--max-sim-time", type=float, default=75.0)
    parser.add_argument("--max-budget-usd", type=float, default=6.0)
    parser.add_argument("--api-base", default="https://openrouter.ai/api/v1")
    parser.add_argument("--output", required=True)
    parser.add_argument("--dry-run", action="store_true", help="Verify scene/episode loading without API calls")
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key and not args.dry_run:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")

    # Load episodes + floor caches
    floor_by_scene: Dict[str, List[List[float]]] = {}
    if args.episodes_gz and args.scenes_dir:
        episodes, floor_by_scene = load_external_r2rce_gz(args.episodes_gz, args.scenes_dir, args.start_index + args.max_episodes)
        episodes = episodes[args.start_index : args.start_index + args.max_episodes]
        bench_title = f"External R2R-CE ({os.path.basename(args.episodes_gz)})"
    else:
        default_json = (
            "results/mp3d_17DRP5sb8fy_r2rce_episodes.json"
            if args.benchmark == "r2rce"
            else "results/hm3d_unseen_episodes.json"
        )
        ep_json = args.episodes_json or default_json
        with open(ep_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        bench_title = raw.get("benchmark", args.benchmark)
        episodes = raw["episodes"][args.start_index : args.start_index + args.max_episodes]
        if "floor_samples_2d" in raw:
            for e in episodes:
                floor_by_scene[e["scene_name"]] = raw["floor_samples_2d"]
        elif "floor_samples_by_scene" in raw:
            floor_by_scene = raw["floor_samples_by_scene"]

    if args.scenes:
        allowed_scenes = {s.strip() for s in args.scenes.split(",") if s.strip()}
        episodes = [e for e in episodes if e["scene_name"] in allowed_scenes]
    # Group by scene so each 3D mesh is loaded once per worker process
    episodes = sorted(episodes, key=lambda e: (e["scene_name"], e["episode_id"]))

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    scene_counts: Dict[str, int] = defaultdict(int)
    for e in episodes:
        scene_counts[e["scene_name"]] += 1

    # Load existing checkpoint for crash-resilient resume
    records: List[Dict[str, Any]] = []
    if os.path.exists(args.output):
        with open(args.output, "r", encoding="utf-8") as f:
            prev = json.load(f)
            records = prev.get("records", [])
    done_keys = {(r["model_short_id"], r["mode"], r["episode_id"]) for r in records}
    total_spend = sum(float(r.get("total_cost_usd", 0.0)) for r in records)

    print(
        f"=== {bench_title} | models={model_ids} | modes={modes} | episodes={len(episodes)} "
        f"| scenes={len(scene_counts)} | resumed={len(records)} | spent=${total_spend:.4f}/${args.max_budget_usd:.2f} ===",
        flush=True,
    )
    print(f"    Per-scene distribution: {dict(sorted(scene_counts.items()))}", flush=True)
    if args.dry_run:
        print("=== DRY-RUN OK (no API calls executed) ===", flush=True)
        return

    def save_ckpt() -> None:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "benchmark": bench_title,
                    "benchmark_type": args.benchmark,
                    "total_cost_usd": round(total_spend, 6),
                    "n_records": len(records),
                    "records": records,
                },
                f,
                indent=2,
            )

    for ep in episodes:
        for mid in model_ids:
            spec = MODEL_REGISTRY[mid]
            for mode in modes:
                key = (mid, mode, ep["episode_id"])
                if key in done_keys:
                    continue
                rem_budget = args.max_budget_usd - total_spend
                if rem_budget <= 0.01:
                    print(f"[BUDGET GUARD] Reached ${total_spend:.4f}; stopping cleanly.", flush=True)
                    save_ckpt()
                    return
                t0 = time.monotonic()
                try:
                    rec = await run_single_episode(
                        spec=spec,
                        mode=mode,
                        benchmark=args.benchmark,
                        ep=ep,
                        floor_samples=floor_by_scene.get(ep["scene_name"]),
                        api_key=api_key,
                        api_base=args.api_base,
                        remaining_budget=rem_budget,
                        max_s2_calls=args.max_s2_calls,
                        max_sim_time_sec=args.max_sim_time,
                    )
                except BudgetExceededError as exc:
                    print(f"[BUDGET GUARD] {exc}", flush=True)
                    save_ckpt()
                    return
                except Exception as exc:  # noqa: BLE001
                    print(f"[WARN] {mid} {mode} {ep['episode_id']} failed: {exc}", flush=True)
                    continue

                records.append(rec)
                done_keys.add(key)
                total_spend += float(rec.get("total_cost_usd", 0.0))
                save_ckpt()
                dt = time.monotonic() - t0
                print(
                    f"  [{len(records)}] {mid:18s} | {mode:8s} | {ep['episode_id']:32s} | "
                    f"SR={int(rec['success'])} OSR={int(rec['oracle_success'])} SPL={rec['spl']:.3f} "
                    f"NE={rec['navigation_error_m']:.2f}m stop={int(rec['stopped_by_s2'])} "
                    f"calls={rec['s2_api_calls']:2d} tok={rec['total_tokens']:6d} "
                    f"duty={rec['duty_cycle_pct']:5.1f}% ${rec['total_cost_usd']:.4f} ({dt:.1f}s)",
                    flush=True,
                )

    print(f"=== COMPLETE: {len(records)} runs saved to {args.output} | total spend=${total_spend:.4f} ===", flush=True)


if __name__ == "__main__":
    from typing import Tuple  # noqa: F401
    asyncio.run(main())
