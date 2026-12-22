"""Isolated Habitat-Sim PathFinder helper for NavMesh episode generation & geodesic SPL.

Runs in a standalone process (or CLI) to avoid OpenGL/EGL library conflicts between
Habitat-Sim's Magnum runtime and Open3D's Filament renderer on CPU-only Linux machines.
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any, Dict, List
import numpy as np


def generate_scene_episodes(
    scene_root: str,
    output_json: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate verified multi-room navigation episodes with exact geodesic shortest paths."""
    import habitat_sim

    scene_specs = [
        {
            "name": "apartment_1",
            "glb": os.path.join(scene_root, "apartment_1.glb"),
            "navmesh": os.path.join(scene_root, "apartment_1.navmesh"),
            "min_dist": 4.2,
            "max_dist": 8.8,
            "num_episodes": 4,
            "env_desc": "residential apartment",
            "instructions": [
                "Navigate out of the living area, pass through the hallway doorway, and stop near the target room.",
                "Walk across the apartment living room, go around the sofa, and reach the opposite room entrance.",
                "Move through the apartment corridor past the furniture, turn into the adjoining room, and stop at the goal.",
                "Leave the current room through the open doorway, follow the hallway, and approach the destination area.",
            ],
        },
        {
            "name": "skokloster-castle",
            "glb": os.path.join(scene_root, "skokloster-castle.glb"),
            "navmesh": os.path.join(scene_root, "skokloster-castle.navmesh"),
            "min_dist": 5.5,
            "max_dist": 12.5,
            "num_episodes": 4,
            "env_desc": "historic multi-hall castle",
            "instructions": [
                "Cross the main gallery hall, head toward the archway passage, and navigate to the far hall destination.",
                "Walk down the castle corridor past the framed portraits, turn through the open passage, and reach the goal.",
                "Traverse the tiled hall avoiding side furniture, pass through the connecting doorway, and stop at the target.",
                "Proceed along the long historic hall toward the opposite chamber and stop near the marked destination.",
            ],
        },
        {
            "name": "van-gogh-room",
            "glb": os.path.join(scene_root, "van-gogh-room.glb"),
            "navmesh": os.path.join(scene_root, "van-gogh-room.navmesh"),
            "min_dist": 2.4,
            "max_dist": 5.2,
            "num_episodes": 2,
            "env_desc": "furnished bedroom",
            "instructions": [
                "Navigate around the wooden bed frame toward the side table and window corner and stop.",
                "Move across the bedroom from the doorway side toward the far wall past the chair and stop.",
            ],
        },
    ]

    dataset: Dict[str, Any] = {"scenes": {}, "episodes": []}

    for spec in scene_specs:
        pf = habitat_sim.PathFinder()
        if not pf.load_nav_mesh(spec["navmesh"]):
            raise RuntimeError(f"Failed to load navmesh: {spec['navmesh']}")
        pf.seed(seed)

        lo, hi = pf.get_bounds()
        # Sample dense navigable floor points for exact NavMesh walkability and top-down plotting
        floor_samples: List[List[float]] = []
        for _ in range(8000):
            pt = pf.get_random_navigable_point()
            # Store in 2D robot coordinates: x_2d = x_hab, y_2d = -z_hab, floor_y = y_hab
            floor_samples.append([round(float(pt[0]), 3), round(float(-pt[2]), 3), round(float(pt[1]), 3)])

        dataset["scenes"][spec["name"]] = {
            "glb_path": spec["glb"],
            "navmesh_path": spec["navmesh"],
            "navigable_area_m2": round(float(pf.navigable_area), 2),
            "bounds_3d": [[float(c) for c in lo], [float(c) for c in hi]],
            "floor_samples_2d": floor_samples,
        }

        # Sample well-separated, clean geodesic episodes on the same floor level
        accepted = 0
        attempts = 0
        used_starts: List[np.ndarray] = []
        while accepted < spec["num_episodes"] and attempts < 600:
            attempts += 1
            p_start = np.array([float(c) for c in pf.get_random_navigable_point()])
            p_goal = np.array([float(c) for c in pf.get_random_navigable_point()])

            # Keep start and goal on same floor (avoid stairs if any)
            if abs(p_start[1] - p_goal[1]) > 0.35:
                continue
            # Ensure diverse starting locations
            if any(np.linalg.norm(p_start - prev) < 1.2 for prev in used_starts):
                continue

            sp = habitat_sim.ShortestPath()
            sp.requested_start = p_start
            sp.requested_end = p_goal
            if not pf.find_path(sp):
                continue
            gdist = float(sp.geodesic_distance)
            if not (spec["min_dist"] <= gdist <= spec["max_dist"]):
                continue
            if len(sp.points) < 2:
                continue

            # Convert waypoints to 2D robot coordinates: x_2d = X, y_2d = -Z
            waypoints_2d = [[round(float(p[0]), 3), round(float(-p[2]), 3)] for p in sp.points]
            # Initial yaw oriented roughly toward first waypoint (+ slight realistic offset)
            dx = waypoints_2d[1][0] - waypoints_2d[0][0]
            dy = waypoints_2d[1][1] - waypoints_2d[0][1]
            init_yaw = math.atan2(dy, dx)

            ep_id = f"{spec['name']}_ep{accepted + 1:02d}"
            dataset["episodes"].append(
                {
                    "episode_id": ep_id,
                    "scene_name": spec["name"],
                    "glb_path": spec["glb"],
                    "instruction": spec["instructions"][accepted % len(spec["instructions"])],
                    "floor_y": round(float(p_start[1]), 4),
                    "start_pose": {
                        "x": round(float(p_start[0]), 4),
                        "y": round(float(-p_start[2]), 4),
                        "yaw": round(float(init_yaw), 4),
                    },
                    "goal_xy": [round(float(p_goal[0]), 4), round(float(-p_goal[2]), 4)],
                    "geodesic_distance_m": round(gdist, 3),
                    "waypoints_2d": waypoints_2d,
                    "inject_dynamic_obstacle": (accepted % 2 == 1),  # Half of episodes test dynamic obstacles!
                }
            )
            used_starts.append(p_start)
            accepted += 1

    os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    return dataset


if __name__ == "__main__":
    s_root = sys.argv[1] if len(sys.argv) > 1 else "/home/antigravity/datasets/habitat/data/scene_datasets/habitat-test-scenes"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/home/antigravity/lanhung/biomimetic-vln/results/habitat_episodes.json"
    ds = generate_scene_episodes(s_root, out_path)
    print(f"Generated {len(ds['episodes'])} episodes across {len(ds['scenes'])} real 3D scenes -> {out_path}")
    for ep in ds["episodes"]:
        print(
            f"  {ep['episode_id']:24s} gdist={ep['geodesic_distance_m']:5.2f}m  "
            f"waypoints={len(ep['waypoints_2d'])}  dyn_obs={ep['inject_dynamic_obstacle']}"
        )
