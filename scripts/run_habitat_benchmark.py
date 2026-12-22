"""Real-VLM + Real-3D-Scene Benchmark Suite (Habitat Photogrammetry Scans + Qwen2.5-VL / Qwen3-VL).

Runs controlled apples-to-apples navigation evaluations across:
- Real 3D scanned indoor scenes: apartment_1, skokloster-castle, van-gogh-room
- Real open-source multimodal VLMs: Qwen2.5-VL-3B-Instruct (primary) & Qwen3-VL-2B-Instruct (cross-model)
- 5 systematic methods/ablations:
  1. Baseline (Full-Res + 4-Frame History + Sync)
  2. Ablation: w/o Foveated Vision
  3. Ablation: w/o Bounded Memory
  4. Ablation: w/o Predictive Async
  5. Ours (Full Biomimetic S2-S1-S0)

Saves complete per-episode telemetry, trajectories, and qualitative visual frames to results/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw

from biomimetic_vln.adapters.habitat_robot_adapter import Habitat3DRobotAdapter
from biomimetic_vln.core.async_orchestrator import (
    AsyncBiomimeticOrchestrator,
    SyncBaselineOrchestrator,
)
from biomimetic_vln.core.foveated_vision import FoveatedVisionProcessor
from biomimetic_vln.core.memory_manager import BiomimeticMemoryManager
from biomimetic_vln.core.predictive_verifier import PredictiveVerifier
from biomimetic_vln.models.s1_edge_controller import S1EdgeController
from biomimetic_vln.models.s2_cloud_client import S2CloudClient


def make_dynamic_obstacle_hook(ep: Dict[str, Any], inject_after_dist_m: float = 1.6):
    """Inject a real 3D obstacle crate mid-episode on designated dynamic-obstacle episodes."""
    state = {"injected": False, "cleared": False, "inject_xy": None, "inject_time": None}
    sx, sy = ep["start_pose"]["x"], ep["start_pose"]["y"]

    def hook(sim_t: float, pose: Dict[str, float], robot: Habitat3DRobotAdapter) -> None:
        if not ep.get("inject_dynamic_obstacle", False):
            return
        dist_from_start = ((pose["x"] - sx) ** 2 + (pose["y"] - sy) ** 2) ** 0.5
        if not state["injected"] and dist_from_start >= inject_after_dist_m:
            sec = robot.get_obstacle_sectors()
            if sec["front_m"] > 1.15:
                robot.inject_sudden_obstacle(distance_m=0.42)
                state["injected"] = True
                state["inject_xy"] = (pose["x"], pose["y"])
                state["inject_time"] = sim_t
        elif state["injected"] and not state["cleared"]:
            # Clear transient obstacle after robot backs up or rotates >35 deg away (simulating transient human/cart)
            ix, iy = state["inject_xy"]
            moved_away = ((pose["x"] - ix) ** 2 + (pose["y"] - iy) ** 2) ** 0.5
            if moved_away > 0.35 or (sim_t - state["inject_time"]) > 8.0:
                robot.clear_dynamic_obstacles()
                state["cleared"] = True

    return hook, state


def save_qualitative_fovea_visual(
    robot: Habitat3DRobotAdapter,
    vision: FoveatedVisionProcessor,
    out_dir: str,
    prefix: str,
) -> Dict[str, Any]:
    """Capture crisp RGB + annotated foveal ROI overlay + peripheral + crops for paper figures."""
    os.makedirs(out_dir, exist_ok=True)
    rgb, depth = robot.get_rgbd()
    sec = robot.get_obstacle_sectors()
    obs = vision.process(rgb, depth, robot.get_pose(), robot.get_timestamp(), sec)

    # Full RGB with ROI bounding boxes
    img_full = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img_full)
    h, w = rgb.shape[:2]
    colors = [(255, 70, 50), (30, 200, 255)]
    for i, crop in enumerate(obs.fovea_crops):
        x1, y1, x2, y2 = crop.bbox_norm
        box = [int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)]
        draw.rectangle(box, outline=colors[i % len(colors)], width=4)
        draw.text((box[0] + 6, max(4, box[1] + 4)), f"ROI-{i+1}: {crop.label} ({crop.depth_m:.1f}m)", fill=colors[i % len(colors)])

    img_full.save(os.path.join(out_dir, f"{prefix}_full_rois.png"))

    import base64, io
    Image.open(io.BytesIO(base64.b64decode(obs.peripheral_b64))).save(os.path.join(out_dir, f"{prefix}_peripheral_112.png"))
    for i, crop in enumerate(obs.fovea_crops):
        Image.open(io.BytesIO(base64.b64decode(crop.image_b64))).save(
            os.path.join(out_dir, f"{prefix}_fovea_crop_{i+1}.png")
        )
    return {
        "prefix": prefix,
        "pose": robot.get_pose(),
        "sectors": sec,
        "rois": [{"label": c.label, "bbox_norm": c.bbox_norm, "depth_m": c.depth_m} for c in obs.fovea_crops],
    }


async def run_single_variant(
    method_key: str,
    ep: Dict[str, Any],
    floor_samples_2d: Optional[List[List[float]]],
    api_base_url: str,
    model_name: str,
    max_s2_calls: int = 10,
    max_sim_time_sec: float = 220.0,
    capture_dir: Optional[str] = None,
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

    if capture_dir is not None and method_key == "ours":
        save_qualitative_fovea_visual(robot, FoveatedVisionProcessor(), capture_dir, f"{ep['episode_id']}_start")

    s2_client = S2CloudClient(
        backend="openai_compatible",
        api_base_url=api_base_url,
        model_name=model_name,
        timeout_sec=120.0,
        max_retries=1,
        temperature=0.05,
        max_tokens=180,
    )
    hook, obs_state = make_dynamic_obstacle_hook(ep)

    if method_key == "baseline":
        orch = SyncBaselineOrchestrator(
            robot=robot,
            s2_client=s2_client,
            history_frames=4,
            image_resize=(336, 252),
            goal_success_radius_m=1.50,
            method_name="Baseline (Full-Res + 4-Frame + Sync)",
        )
        metrics = await orch.run_episode(
            instruction=ep["instruction"],
            scene_name=ep["scene_name"],
            episode_id=ep["episode_id"],
            max_steps=max(max_s2_calls, 14),
            geodesic_optimal_m=ep["geodesic_distance_m"],
            goal_hint_fn=robot.get_waypoint_hint,
            tick_hook=hook,
        )
        episodic_nodes = []
    else:
        cfg_map = {
            "ours": ("Ours (Biomimetic S2-S1-S0)", True, True, True),
            "wo_fovea": ("w/o Foveated Vision", False, True, True),
            "wo_memory": ("w/o Bounded Memory", True, False, True),
            "wo_async": ("w/o Predictive Async", True, True, False),
        }
        m_name, use_fov, use_mem, use_async = cfg_map[method_key]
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
        )
        metrics = await orch.run_episode(
            instruction=ep["instruction"],
            scene_name=ep["scene_name"],
            episode_id=ep["episode_id"],
            max_sim_time_sec=max(max_sim_time_sec, 300.0),
            max_s2_calls=max_s2_calls,
            geodesic_optimal_m=ep["geodesic_distance_m"],
            goal_hint_fn=robot.get_waypoint_hint,
            tick_hook=hook,
            real_time_sleep=True,
        )
        episodic_nodes = [
            {"x": n.x, "y": n.y, "reason": n.reason, "surprise": n.surprise_score, "summary": n.summary}
            for n in mem.episodic_nodes
        ]

    # Downsample trajectory cleanly for storage & plotting
    traj = robot.pose_history[::5]
    if robot.pose_history and traj[-1] != robot.pose_history[-1]:
        traj.append(robot.pose_history[-1])

    rec = metrics.model_dump()
    rec["method_key"] = method_key
    rec["vlm_model"] = model_name
    rec["dynamic_obstacle_injected"] = bool(obs_state["injected"])
    rec["trajectory_2d"] = [[round(p["x"], 3), round(p["y"], 3)] for p in traj]
    rec["episodic_nodes"] = episodic_nodes
    return rec


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", default="results/habitat_episodes.json")
    parser.add_argument("--output", default="results/real_vlm_habitat_results.json")
    parser.add_argument("--api-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen2.5-vl-3b-instruct")
    parser.add_argument("--methods", nargs="+", default=["ours", "wo_fovea", "wo_memory", "wo_async", "baseline"])
    parser.add_argument("--episode-indices", nargs="*", type=int, default=None)
    parser.add_argument("--max-calls", type=int, default=10)
    parser.add_argument("--capture-dir", default="figures/qualitative")
    args = parser.parse_args()

    with open(args.episodes, "r", encoding="utf-8") as f:
        ds = json.load(f)

    episodes = ds["episodes"]
    if args.episode_indices:
        episodes = [episodes[i] for i in args.episode_indices if i < len(episodes)]

    results: List[Dict[str, Any]] = []
    # Resume support if partial output already exists
    done_keys = set()
    if os.path.exists(args.output):
        try:
            prev = json.load(open(args.output, "r", encoding="utf-8"))
            results = prev.get("runs", [])
            for r in results:
                done_keys.add((r["vlm_model"], r["method_key"], r["episode_id"]))
        except Exception:  # noqa: BLE001
            pass

    total_runs = len(episodes) * len(args.methods)
    run_idx = 0

    for ep in episodes:
        for method_key in args.methods:
            run_idx += 1
            key = (args.model, method_key, ep["episode_id"])
            if key in done_keys:
                print(f"[{run_idx}/{total_runs}] SKIP cached {key}", flush=True)
                continue

            print(
                f"[{run_idx}/{total_runs}] Running model={args.model} method={method_key} ep={ep['episode_id']} "
                f"(gdist={ep['geodesic_distance_m']}m, dyn_obs={ep['inject_dynamic_obstacle']})...",
                flush=True,
            )
            t0 = time.monotonic()
            floor_samples = ds.get("scenes", {}).get(ep["scene_name"], {}).get("floor_samples_2d")
            rec = await run_single_variant(
                method_key=method_key,
                ep=ep,
                floor_samples_2d=floor_samples,
                api_base_url=args.api_url,
                model_name=args.model,
                max_s2_calls=args.max_calls,
                capture_dir=args.capture_dir,
            )
            dt_wall = time.monotonic() - t0
            results.append(rec)
            done_keys.add(key)

            print(
                f"   -> success={rec['success']} SPL={rec['spl']:.3f} dist={rec['distance_to_goal_m']:.2f}m "
                f"calls={rec['s2_api_calls']} tokens={rec['total_tokens']:,} "
                f"wall={dt_wall:.1f}s sim={rec['total_sim_time_sec']:.1f}s "
                f"coll={rec['collisions']} estops={rec['emergency_stops']}",
                flush=True,
            )

            # Persist after every single run for crash resilience
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump({"model": args.model, "runs": results}, f, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
