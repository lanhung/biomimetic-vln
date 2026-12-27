"""Build the held-out route set for the matched benchmark (no habitat-sim needed).

Castle: official Habitat PointNav *test* episodes. Apartment: that split has none, so start/goal pairs are
sampled from the released NavMesh floor samples and measured on a graph over them.
Start headings are not aimed along the path (the original 10 routes start facing the first waypoint).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math

import numpy as np
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

MIN_STRAIGHT_M = 3.0
INSTRUCTION = "Go to the goal point indicated by the compass and stop there."


def floor_graph(samples, floor_y, radius=0.30):
    pts = np.asarray(samples, float)
    pts = pts[np.abs(pts[:, 2] - floor_y) < 0.35][:, :2]
    return pts, cKDTree(pts).sparse_distance_matrix(cKDTree(pts), radius).tocsr()


def geodesic(pts, graph, a, b):
    tree = cKDTree(pts)
    i, j = tree.query(a)[1], tree.query(b)[1]
    return float(dijkstra(graph, indices=i)[j])


def episode(eid, scene, start, yaw, goal, floor_y, geo, k, source):
    return dict(
        episode_id=eid, scene_name=scene, glb_path=f"{scene}.glb", instruction=INSTRUCTION, floor_y=round(floor_y, 4),
        start_pose=dict(x=round(start[0], 4), y=round(start[1], 4), yaw=round(yaw, 4)),
        goal_xy=[round(goal[0], 4), round(goal[1], 4)], geodesic_distance_m=round(geo, 3), waypoints_2d=[],
        inject_dynamic_obstacle=bool(k % 2), source=source,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pointnav-test", required=True, help="habitat-test-scenes/v1/test/test.json.gz")
    ap.add_argument("--base", default="results/habitat_episodes.json")
    ap.add_argument("--castle", type=int, default=60)
    ap.add_argument("--apartment", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--output", default="results/fair/routes_heldout.json")
    a = ap.parse_args()
    base = json.load(open(a.base))
    rng = np.random.default_rng(a.seed)
    out = []

    castle = []
    for e in json.loads(gzip.open(a.pointnav_test).read())["episodes"]:
        s, g, q = e["start_position"], e["goals"][0]["position"], e["start_rotation"]
        if "skokloster" not in e["scene_id"] or abs(s[1] - g[1]) > 0.35:
            continue
        if math.hypot(s[0] - g[0], s[2] - g[2]) >= MIN_STRAIGHT_M:
            # Habitat agents face -Z; robot frame is (x, -z), so heading = rotation about Y + 90 deg
            yaw = math.remainder(2 * math.atan2(q[1], q[3]) + math.pi / 2, 2 * math.pi)
            castle.append((e["episode_id"], (s[0], -s[2]), yaw, (g[0], -g[2]), s[1], e["info"]["geodesic_distance"]))
    for k, i in enumerate(rng.permutation(len(castle))[: a.castle]):
        c = castle[i]
        out.append(episode(f"castle_test{c[0]}", "skokloster-castle", *c[1:4], c[4], c[5], k, "pointnav-test"))

    fy = next(e["floor_y"] for e in base["episodes"] if e["scene_name"] == "apartment_1")
    pts, graph = floor_graph(base["scenes"]["apartment_1"]["floor_samples_2d"], fy)
    comp = connected_components(graph, directed=False)[1]
    main_c = np.flatnonzero(comp == np.bincount(comp).argmax())
    k = 0
    while k < a.apartment:
        i, j = rng.choice(main_c, 2, replace=False)
        if np.hypot(*(pts[i] - pts[j])) < MIN_STRAIGHT_M:
            continue
        geo = float(dijkstra(graph, indices=i)[j])
        out.append(episode(f"apt_s{k:02d}", "apartment_1", pts[i], float(rng.uniform(-math.pi, math.pi)), pts[j], fy, geo, k, "sampled"))
        k += 1

    # Check the graph geodesic against the official ones
    errs = []
    for e in base["episodes"]:
        p, g = floor_graph(base["scenes"][e["scene_name"]]["floor_samples_2d"], e["floor_y"])
        got = geodesic(p, g, [e["start_pose"]["x"], e["start_pose"]["y"]], e["goal_xy"])
        errs.append(got / e["geodesic_distance_m"] - 1)
    print("graph vs habitat-sim geodesic, relative error per original route:", np.round(errs, 3).tolist())
    json.dump({"episodes": out}, open(a.output, "w"), indent=1)
    print(len(out), "routes ->", a.output)


if __name__ == "__main__":
    main()
