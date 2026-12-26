"""Prepare deterministic 11-scene Official R2R-CE v1.3 Val-Unseen episode & NavMesh floor cache.

Uses habitat_sim.PathFinder in an isolated process to extract exact navigable floor samples
for all 11 official R2R-CE val_unseen Matterport3D houses and selects stratified unique-trajectory
episodes evenly across all 11 buildings.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import habitat_sim
import numpy as np


VAL_UNSEEN_SCENES = [
    "2azQ1b91cZZ",
    "8194nk5LbLH",
    "EU6Fwq7SyZv",
    "QUCTc6BB5sX",
    "TbHJrupSAjP",
    "X7HyMhZNoso",
    "Z6MFQCViBuw",
    "oLBMNvg9in8",
    "pLe4wQe7qrG",
    "x8F5xyUWy9e",
    "zsNo4HB9uLZ",
]


def quat_to_2d_yaw(q: List[float]) -> float:
    qx, qy, qz, qw = [float(v) for v in q]
    fx = -2.0 * (qx * qz + qw * qy)
    fz = -(1.0 - 2.0 * (qx * qx + qy * qy))
    return float(math.atan2(-fz, fx))


def sample_navmesh_floor(nav_path: str, n_samples: int = 3500, seed: int = 42) -> Tuple[float, List[List[float]]]:
    pf = habitat_sim.PathFinder()
    if not pf.load_nav_mesh(nav_path):
        raise RuntimeError(f"Failed to load navmesh: {nav_path}")
    pf.seed(seed)
    pts: List[List[float]] = []
    for _ in range(n_samples):
        p = pf.get_random_navigable_point()
        if np.all(np.isfinite(p)):
            pts.append([round(float(p[0]), 3), round(float(-p[2]), 3), round(float(p[1]), 3)])
    return round(float(pf.navigable_area), 2), pts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 11-scene R2R-CE val_unseen JSON cache")
    parser.add_argument(
        "--episodes-gz",
        default="/home/antigravity/datasets/vlnce/R2R_VLNCE_v1-3/val_unseen/val_unseen.json.gz",
    )
    parser.add_argument(
        "--scenes-dir",
        default="/home/antigravity/datasets/mp3d_val_unseen/mp3d",
    )
    parser.add_argument(
        "--obj-dir",
        default="/home/antigravity/datasets/mp3d_val_unseen/obj",
    )
    parser.add_argument("--max-episodes", type=int, default=100)
    parser.add_argument("--n-floor-samples", type=int, default=3500)
    parser.add_argument("--output", default="results/r2rce_val_unseen_episodes.json")
    args = parser.parse_args()

    floor_samples_by_scene: Dict[str, List[List[float]]] = {}
    navigable_area_by_scene: Dict[str, float] = {}
    glb_by_scene: Dict[str, str] = {}

    import glob as _glob
    for idx, scene_id in enumerate(VAL_UNSEEN_SCENES):
        glb_path = os.path.join(args.scenes_dir, scene_id, f"{scene_id}.glb")
        nav_path = os.path.join(args.scenes_dir, scene_id, f"{scene_id}.navmesh")
        obj_matches = sorted(_glob.glob(os.path.join(args.obj_dir, scene_id, "matterport_mesh", "*", "*.obj")))
        mesh_path = obj_matches[0] if obj_matches else glb_path
        if not os.path.exists(mesh_path) or not os.path.exists(nav_path):
            raise FileNotFoundError(f"Missing {mesh_path} or {nav_path}")
        area, pts = sample_navmesh_floor(nav_path, n_samples=args.n_floor_samples, seed=200 + idx)
        floor_samples_by_scene[scene_id] = pts
        navigable_area_by_scene[scene_id] = area
        glb_by_scene[scene_id] = mesh_path
        print(f"  [{idx+1:2d}/11] {scene_id}: area={area:6.1f} m^2, mesh={os.path.basename(mesh_path)}", flush=True)

    with gzip.open(args.episodes_gz, "rt", encoding="utf-8") as f:
        raw_eps = json.load(f)["episodes"]

    # Group by scene; prioritize unique trajectories and single-floor navigable episodes first
    unique_by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    overflow_by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_traj: Dict[str, set] = defaultdict(set)

    for ep in raw_eps:
        scene_id = os.path.basename(os.path.dirname(ep["scene_id"]))
        if scene_id not in glb_by_scene:
            continue
        sp = ep["start_position"]
        gp = ep["goals"][0]["position"]
        traj_id = int(ep.get("trajectory_id", ep["episode_id"]))
        entry = {
            "episode_id": f"r2rce_vu_{scene_id}_{ep['episode_id']}",
            "r2r_episode_id": int(ep["episode_id"]),
            "trajectory_id": traj_id,
            "source_split": "val_unseen",
            "scene_name": scene_id,
            "glb_path": glb_by_scene[scene_id],
            "floor_y": round(float(sp[1]), 4),
            "goal_floor_y": round(float(gp[1]), 4),
            "start_pose": {
                "x": round(float(sp[0]), 4),
                "y": round(float(-sp[2]), 4),
                "yaw": round(float(quat_to_2d_yaw(ep["start_rotation"])), 4),
            },
            "goal_xy": [round(float(gp[0]), 4), round(float(-gp[2]), 4)],
            "goal_radius_m": float(ep["goals"][0].get("radius", 3.0)),
            "geodesic_optimal_m": round(float(ep.get("info", {}).get("geodesic_distance", 6.0)), 4),
            "instruction": ep["instruction"]["instruction_text"].strip(),
            "reference_path_2d": [[round(float(p[0]), 3), round(float(-p[2]), 3)] for p in ep.get("reference_path", [])],
        }
        if traj_id not in seen_traj[scene_id]:
            seen_traj[scene_id].add(traj_id)
            unique_by_scene[scene_id].append(entry)
        else:
            overflow_by_scene[scene_id].append(entry)

    # Round-robin across all 11 scenes so any prefix (e.g. 50 or 100 episodes) covers all 11 houses evenly
    queues = {s: unique_by_scene[s] + overflow_by_scene[s] for s in VAL_UNSEEN_SCENES}
    selected: List[Dict[str, Any]] = []
    i = 0
    while len(selected) < args.max_episodes:
        added = False
        for s in VAL_UNSEEN_SCENES:
            if i < len(queues[s]):
                selected.append(queues[s][i])
                added = True
                if len(selected) >= args.max_episodes:
                    break
        if not added:
            break
        i += 1

    per_scene = defaultdict(int)
    for e in selected:
        per_scene[e["scene_name"]] += 1

    payload = {
        "benchmark": "Official R2R-CE v1.3 Val-Unseen (All 11 Matterport3D Unseen Houses, Zero-Shot Pure Language)",
        "n_scenes": len(VAL_UNSEEN_SCENES),
        "n_episodes": len(selected),
        "per_scene_counts": dict(sorted(per_scene.items())),
        "navigable_area_by_scene": navigable_area_by_scene,
        "floor_samples_by_scene": floor_samples_by_scene,
        "episodes": selected,
    }
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Saved {len(selected)} episodes across {len(per_scene)} scenes -> {args.output}", flush=True)
    print(f"Per-scene counts: {dict(sorted(per_scene.items()))}", flush=True)


if __name__ == "__main__":
    main()
