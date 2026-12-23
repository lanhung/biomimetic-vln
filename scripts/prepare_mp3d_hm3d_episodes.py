"""Prepare deterministic NavMesh floor caches and verified multi-room episodes for MP3D (R2R-CE) & HM3D.

Uses habitat_sim.PathFinder in an isolated process (keeping Open3D Filament EGL cleanly decoupled)
to export:
  1. results/mp3d_17DRP5sb8fy_r2rce_episodes.json — 50 official R2R-CE v1.3 natural-language episodes
     (6 val_seen + 44 train on publicly distributable MP3D scan 17DRP5sb8fy) + dense NavMesh floor samples.
  2. results/hm3d_unseen_episodes.json — 30 verified multi-room navigable episodes (10 per unseen HM3D v0.2
     photorealistic house: 00337-CFVBbU9Rsyb, 00770-NBg5UqG3di3, 00861-GLAQ4DNUx5U) + floor samples.
"""

from __future__ import annotations

import gzip
import json
import math
import os
from typing import Any, Dict, List

import habitat_sim
import numpy as np


MP3D_BASE = "/home/antigravity/datasets/habitat/data/versioned_data/mp3d_example_scene_1.1/17DRP5sb8fy"
HM3D_BASE = "/home/antigravity/datasets/habitat/data/versioned_data/hm3d-0.2/hm3d/example"
VLNCE_BASE = "/home/antigravity/datasets/vlnce/R2R_VLNCE_v1-3"


def quat_to_2d_yaw(q: List[float]) -> float:
    """Convert Habitat Y-up quaternion [qx, qy, qz, qw] to Habitat3DRobotAdapter 2D yaw (x, y=-z)."""
    qx, qy, qz, qw = [float(v) for v in q]
    # Rotate Habitat forward vector (0, 0, -1) by q:
    fx = -2.0 * (qx * qz + qw * qy)
    fz = -(1.0 - 2.0 * (qx * qx + qy * qy))
    return float(math.atan2(-fz, fx))


def sample_navmesh_floor(nav_path: str, n_samples: int = 3500, seed: int = 42) -> Tuple[habitat_sim.PathFinder, List[List[float]]]:
    pf = habitat_sim.PathFinder()
    ok = pf.load_nav_mesh(nav_path)
    if not ok:
        raise RuntimeError(f"Failed to load navmesh: {nav_path}")
    pf.seed(seed)
    pts: List[List[float]] = []
    for _ in range(n_samples):
        p = pf.get_random_navigable_point()
        if np.all(np.isfinite(p)):
            # Format expected by Habitat3DRobotAdapter: [x_2d, y_2d (= -z_3d), floor_y_3d]
            pts.append([round(float(p[0]), 3), round(float(-p[2]), 3), round(float(p[1]), 3)])
    return pf, pts


def prepare_mp3d_r2rce(out_path: str, max_episodes: int = 50) -> None:
    glb_path = os.path.join(MP3D_BASE, "17DRP5sb8fy.glb")
    nav_path = os.path.join(MP3D_BASE, "17DRP5sb8fy.navmesh")
    pf, floor_samples = sample_navmesh_floor(nav_path, n_samples=3500, seed=101)

    raw_eps: List[Dict[str, Any]] = []
    for split in ("val_seen", "train"):
        gz_path = os.path.join(VLNCE_BASE, split, f"{split}.json.gz")
        with gzip.open(gz_path, "rt") as f:
            data = json.load(f)
        for ep in data["episodes"]:
            if "17DRP5sb8fy" in ep["scene_id"]:
                e_copy = dict(ep)
                e_copy["_source_split"] = split
                raw_eps.append(e_copy)

    # Deduplicate by trajectory_id first for maximum spatial diversity, then fill to max_episodes
    selected: List[Dict[str, Any]] = []
    seen_traj = set()
    for ep in raw_eps:
        tid = ep["trajectory_id"]
        if tid not in seen_traj:
            seen_traj.add(tid)
            selected.append(ep)
            if len(selected) >= max_episodes:
                break
    if len(selected) < max_episodes:
        seen_ids = {(e["_source_split"], e["episode_id"]) for e in selected}
        for ep in raw_eps:
            key = (ep["_source_split"], ep["episode_id"])
            if key not in seen_ids:
                selected.append(ep)
                seen_ids.add(key)
                if len(selected) >= max_episodes:
                    break

    episodes_out: List[Dict[str, Any]] = []
    for idx, ep in enumerate(selected):
        sp = ep["start_position"]
        gp = ep["goals"][0]["position"]
        yaw = quat_to_2d_yaw(ep["start_rotation"])
        ref_2d = [[round(float(p[0]), 3), round(float(-p[2]), 3)] for p in ep.get("reference_path", [])]
        episodes_out.append(
            {
                "episode_id": f"r2rce_17DRP5sb8fy_{ep['_source_split']}_{ep['episode_id']}",
                "r2r_episode_id": int(ep["episode_id"]),
                "trajectory_id": int(ep["trajectory_id"]),
                "source_split": ep["_source_split"],
                "scene_name": "mp3d_17DRP5sb8fy",
                "glb_path": glb_path,
                "floor_y": round(float(sp[1]), 4),
                "start_pose": {
                    "x": round(float(sp[0]), 4),
                    "y": round(float(-sp[2]), 4),
                    "yaw": round(float(yaw), 4),
                },
                "goal_xy": [round(float(gp[0]), 4), round(float(-gp[2]), 4)],
                "goal_radius_m": float(ep["goals"][0].get("radius", 3.0)),
                "geodesic_optimal_m": round(float(ep["info"]["geodesic_distance"]), 4),
                "instruction": ep["instruction"]["instruction_text"].strip(),
                "reference_path_2d": ref_2d,
            }
        )

    payload = {
        "benchmark": "Official R2R-CE v1.3 (Public Matterport3D Scan 17DRP5sb8fy, Zero-Shot Pure Natural Language)",
        "navigable_area_m2": round(float(pf.navigable_area), 2),
        "n_episodes": len(episodes_out),
        "floor_samples_2d": floor_samples,
        "episodes": episodes_out,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved {len(episodes_out)} official R2R-CE episodes ({len(seen_traj)} distinct trajectories) -> {out_path}")


def prepare_hm3d_unseen(out_path: str, per_house: int = 10) -> None:
    houses = [
        ("hm3d_00337_CFVBbU9Rsyb", "00337-CFVBbU9Rsyb/CFVBbU9Rsyb.glb", "00337-CFVBbU9Rsyb/CFVBbU9Rsyb.basis.navmesh"),
        ("hm3d_00770_NBg5UqG3di3", "00770-NBg5UqG3di3/NBg5UqG3di3.glb", "00770-NBg5UqG3di3/NBg5UqG3di3.basis.navmesh"),
        ("hm3d_00861_GLAQ4DNUx5U", "00861-GLAQ4DNUx5U/GLAQ4DNUx5U.glb", "00861-GLAQ4DNUx5U/GLAQ4DNUx5U.basis.navmesh"),
    ]
    all_episodes: List[Dict[str, Any]] = []
    floor_caches: Dict[str, List[List[float]]] = {}
    areas: Dict[str, float] = {}

    for h_idx, (name, glb_rel, nav_rel) in enumerate(houses):
        glb_path = os.path.join(HM3D_BASE, glb_rel)
        nav_path = os.path.join(HM3D_BASE, nav_rel)
        pf, floor_samples = sample_navmesh_floor(nav_path, n_samples=4000, seed=200 + h_idx)
        floor_caches[name] = floor_samples
        areas[name] = round(float(pf.navigable_area), 2)

        # Sample well-separated single-floor multi-room episodes (4.5m..10.5m geodesic, same floor level)
        rng = np.random.default_rng(1000 + h_idx)
        pf.seed(1000 + h_idx)
        found: List[Dict[str, Any]] = []
        attempts = 0
        while len(found) < per_house and attempts < 8000:
            attempts += 1
            s = pf.get_random_navigable_point()
            g = pf.get_random_navigable_point()
            if not (np.all(np.isfinite(s)) and np.all(np.isfinite(g))):
                continue
            # Same floor (no stairs)
            if abs(float(s[1]) - float(g[1])) > 0.28:
                continue
            # Ensure start has reasonable obstacle clearance (>= 0.45m)
            if pf.distance_to_closest_obstacle(s, 2.0) < 0.45:
                continue
            if pf.distance_to_closest_obstacle(g, 2.0) < 0.40:
                continue
            sp_obj = habitat_sim.ShortestPath()
            sp_obj.requested_start = s
            sp_obj.requested_end = g
            if not pf.find_path(sp_obj):
                continue
            geod = float(sp_obj.geodesic_distance)
            eucl = float(math.hypot(float(g[0] - s[0]), float(g[2] - s[2])))
            if not (4.5 <= geod <= 10.5 and eucl >= 3.2):
                continue
            # Keep paths well-spaced from previously chosen start points
            if any(math.hypot(float(s[0]) - e["start_pose"]["x"], float(-s[2]) - e["start_pose"]["y"]) < 1.2 for e in found):
                continue
            pts = sp_obj.points
            if len(pts) < 2:
                continue
            # Face approximately along initial corridor direction + small random yaw offset (-35..+35 deg)
            dx = float(pts[1][0] - pts[0][0])
            dy = float(-(pts[1][2] - pts[0][2]))
            init_yaw = math.atan2(dy, dx) + float(rng.uniform(-0.55, 0.55))
            waypoints_2d = [[round(float(p[0]), 3), round(float(-p[2]), 3)] for p in pts]
            ep_num = len(found) + 1
            found.append(
                {
                    "episode_id": f"{name}_ep{ep_num:02d}",
                    "scene_name": name,
                    "glb_path": glb_path,
                    "floor_y": round(float(s[1]), 4),
                    "start_pose": {
                        "x": round(float(s[0]), 4),
                        "y": round(float(-s[2]), 4),
                        "yaw": round(float(init_yaw), 4),
                    },
                    "goal_xy": [round(float(g[0]), 4), round(float(-g[2]), 4)],
                    "geodesic_optimal_m": round(geod, 4),
                    "euclidean_m": round(eucl, 4),
                    "detour_ratio": round(geod / max(eucl, 1e-6), 3),
                    "waypoints_2d": waypoints_2d,
                    "instruction": (
                        f"Navigate through this unseen multi-room home ({name}) avoiding furniture and walls "
                        f"to reach the target room approximately {geod:.1f} meters away."
                    ),
                }
            )
        print(f"House {name} ({areas[name]} m^2): sampled {len(found)} multi-room episodes in {attempts} attempts")
        all_episodes.extend(found)

    payload = {
        "benchmark": "HM3D v0.2 Unseen Multi-House Generalization (3 Real Photorealistic Homes, Pure-Visual PointNav)",
        "house_areas_m2": areas,
        "n_episodes": len(all_episodes),
        "floor_samples_by_scene": floor_caches,
        "episodes": all_episodes,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved {len(all_episodes)} unseen HM3D episodes -> {out_path}")


if __name__ == "__main__":
    from typing import Tuple  # noqa: F401
    prepare_mp3d_r2rce("results/mp3d_17DRP5sb8fy_r2rce_episodes.json", max_episodes=50)
    prepare_hm3d_unseen("results/hm3d_unseen_episodes.json", per_house=10)
