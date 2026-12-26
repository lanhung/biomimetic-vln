"""Real 3D Photogrammetry Indoor Scene Robot Adapter (Habitat GLB + Open3D Filament + Embree).

Implements the exact BaseRobot interface over real 3D scanned indoor environments
(apartment_1.glb, skokloster-castle.glb, van-gogh-room.glb) with:
1. Photorealistic RGB-D camera rendering (Open3D Filament OffscreenRenderer, Rx(-90) Habitat-aligned).
2. Sub-millisecond 20 Hz 3D Embree raycast obstacle sector sensing and collision sliding.
3. True 3D dynamic obstacle spawning (inserts a real textured 3D barrier crate into BOTH the
   rendered RGB-D view and the 3D collision/raycasting scene mid-trajectory).
4. Shared single OffscreenRenderer lifecycle for clean multi-scene benchmarking.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import open3d as o3d

from biomimetic_vln.adapters.base_robot import BaseRobot


# R_x(-90 deg): aligns Z-up GLB scans with Habitat Y-up NavMesh coordinates: (x, y, z) -> (x, z, -y)
RX_NEG90 = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


class Shared3DRendererPool:
    """Maintains a single Open3D Filament OffscreenRenderer to cleanly swap 3D scenes without EGL leaks."""

    _instance: Optional["Shared3DRendererPool"] = None

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self.width = width
        self.height = height
        self.renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
        self.renderer.scene.set_background([0.06, 0.06, 0.06, 1.0])
        self.loaded_glb: Optional[str] = None
        self._model_cache: Dict[str, object] = {}
        self._ray_mesh_cache: Dict[str, o3d.t.geometry.TriangleMesh] = {}
        self._dynamic_names: List[str] = []

    @classmethod
    def get(cls, width: int = 640, height: int = 480) -> "Shared3DRendererPool":
        if cls._instance is None:
            cls._instance = cls(width=width, height=height)
        return cls._instance

    def load_scene(self, glb_path: str) -> o3d.t.geometry.TriangleMesh:
        if glb_path not in self._model_cache:
            # Keep only the active scene in RAM to avoid OOM across multi-house benchmarks
            if self._model_cache:
                import gc
                self.renderer.scene.clear_geometry()
                self._dynamic_names.clear()
                self._model_cache.clear()
                self._ray_mesh_cache.clear()
                self.loaded_glb = None
                gc.collect()
            model = o3d.io.read_triangle_model(glb_path)
            legacy_combined = o3d.geometry.TriangleMesh()
            for m in model.meshes:
                m.mesh.transform(RX_NEG90)
                legacy_combined += m.mesh
            for mat in model.materials:
                mat.shader = "defaultUnlit"
            self._model_cache[glb_path] = model
            self._ray_mesh_cache[glb_path] = o3d.t.geometry.TriangleMesh.from_legacy(legacy_combined)

        if self.loaded_glb != glb_path:
            self.renderer.scene.clear_geometry()
            self._dynamic_names.clear()
            self.renderer.scene.add_model("scene", self._model_cache[glb_path])
            self.loaded_glb = glb_path
        else:
            self.clear_dynamic_meshes()
        return self._ray_mesh_cache[glb_path]

    def add_dynamic_box(self, name: str, center_3d: Tuple[float, float, float], size_xyz: Tuple[float, float, float]) -> o3d.geometry.TriangleMesh:
        sx, sy, sz = size_xyz
        box = o3d.geometry.TriangleMesh.create_box(width=sx, height=sy, depth=sz)
        box.translate(
            [center_3d[0] - sx / 2.0, center_3d[1] - sy / 2.0, center_3d[2] - sz / 2.0]
        )
        box.compute_vertex_normals()
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        # High-visibility safety orange crate
        mat.base_color = [0.92, 0.42, 0.12, 1.0]
        if name in self._dynamic_names:
            self.renderer.scene.remove_geometry(name)
        else:
            self._dynamic_names.append(name)
        self.renderer.scene.add_geometry(name, box, mat)
        return box

    def clear_dynamic_meshes(self) -> None:
        for name in list(self._dynamic_names):
            try:
                self.renderer.scene.remove_geometry(name)
            except Exception:  # noqa: BLE001
                pass
        self._dynamic_names.clear()


class Habitat3DRobotAdapter(BaseRobot):
    """Cross-embodiment BaseRobot adapter running on real scanned Habitat 3D indoor meshes."""

    def __init__(
        self,
        glb_path: str,
        floor_y: float = 0.0,
        start_pose: Optional[Dict[str, float]] = None,
        goal_xy: Optional[Tuple[float, float]] = None,
        waypoints_2d: Optional[List[List[float]]] = None,
        floor_samples_2d: Optional[List[List[float]]] = None,
        width: int = 640,
        height: int = 480,
        camera_height_m: float = 1.25,
        vfov_deg: float = 68.0,
        robot_radius_m: float = 0.22,
        auto_exposure: bool = True,
    ) -> None:
        self.glb_path = glb_path
        self.floor_y = float(floor_y)
        self.width = width
        self.height = height
        self.camera_height_m = camera_height_m
        self.vfov_deg = vfov_deg
        self.robot_radius_m = robot_radius_m
        self.auto_exposure = auto_exposure

        self._pool = Shared3DRendererPool.get(width=width, height=height)
        self._base_ray_mesh = self._pool.load_scene(glb_path)
        self._dynamic_boxes: List[Tuple[str, Tuple[float, float, float], Tuple[float, float, float], o3d.geometry.TriangleMesh]] = []
        self._ray_scene = self._build_ray_scene()

        # Build fast KDTree over official Habitat NavMesh floor samples for exact doorway walkability
        self._nav_kdtree = None
        if floor_samples_2d:
            from scipy.spatial import cKDTree
            pts = np.asarray(floor_samples_2d, dtype=np.float32)
            mask = np.abs(pts[:, 2] - self.floor_y) < 0.65
            valid_pts = pts[mask, :2] if np.any(mask) else pts[:, :2]
            if len(valid_pts) > 10:
                self._nav_kdtree = cKDTree(valid_pts)

        sp = start_pose or {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self._x: float = float(sp["x"])
        self._y: float = float(sp["y"])
        self._yaw: float = float(sp["yaw"])
        self._v: float = 0.0
        self._w: float = 0.0
        self._sim_time: float = 0.0
        self._collisions: int = 0
        self._path_length: float = 0.0
        self.goal_xy: Tuple[float, float] = tuple(goal_xy) if goal_xy is not None else (0.0, 0.0)
        self.waypoints_2d: List[List[float]] = waypoints_2d or []
        self._wp_idx: int = 1

        self.emergency_stop_timestamps: List[float] = []
        self.pose_history: List[Dict[str, float]] = [self.get_pose()]
        self._last_render_key: Optional[Tuple[float, float, float, int]] = None
        self._cached_rgbd: Optional[Tuple[np.ndarray, np.ndarray]] = None

        # Precompute horizontal ray angles for fast 20 Hz 3-sector depth sensing (27 rays across 84 deg FOV)
        self._sensor_angles = np.deg2rad(np.linspace(-42.0, 42.0, 27))

    def _build_ray_scene(self) -> o3d.t.geometry.RaycastingScene:
        rs = o3d.t.geometry.RaycastingScene()
        rs.add_triangles(self._base_ray_mesh)
        for _, _, _, box in self._dynamic_boxes:
            tbox = o3d.t.geometry.TriangleMesh.from_legacy(box)
            rs.add_triangles(tbox)
        return rs

    def reset_episode(
        self,
        start_pose: Dict[str, float],
        goal_xy: Tuple[float, float],
        floor_y: Optional[float] = None,
        waypoints_2d: Optional[List[List[float]]] = None,
    ) -> None:
        if floor_y is not None:
            self.floor_y = float(floor_y)
        self._x = float(start_pose["x"])
        self._y = float(start_pose["y"])
        self._yaw = float(start_pose["yaw"])
        self.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
        self.waypoints_2d = waypoints_2d or []
        self._wp_idx = 1
        self._v = 0.0
        self._w = 0.0
        self._sim_time = 0.0
        self._collisions = 0
        self._path_length = 0.0
        self.emergency_stop_timestamps.clear()
        self.pose_history = [self.get_pose()]
        self.clear_dynamic_obstacles()
        self._last_render_key = None
        self._cached_rgbd = None

    # --- Real 3D Dynamic Obstacle Fault Injection ---

    def inject_sudden_obstacle(self, distance_m: float = 0.42, size_xyz: Tuple[float, float, float] = (0.50, 1.05, 0.50)) -> None:
        """Spawn a physical 3D obstacle crate directly ahead of the robot in both RGB-D and Embree collision."""
        dist_center = distance_m + size_xyz[0] * 0.5
        cx_2d = self._x + dist_center * math.cos(self._yaw)
        cy_2d = self._y + dist_center * math.sin(self._yaw)
        center_3d = (cx_2d, self.floor_y + size_xyz[1] * 0.5, -cy_2d)
        name = f"dyn_obs_{len(self._dynamic_boxes)}"
        box = self._pool.add_dynamic_box(name, center_3d, size_xyz)
        self._dynamic_boxes.append((name, center_3d, size_xyz, box))
        self._ray_scene = self._build_ray_scene()
        self._last_render_key = None

    def clear_dynamic_obstacles(self) -> None:
        if self._dynamic_boxes:
            self._pool.clear_dynamic_meshes()
            self._dynamic_boxes.clear()
            self._ray_scene = self._build_ray_scene()
            self._last_render_key = None

    # --- BaseRobot Interface ---

    def get_pose(self) -> Dict[str, float]:
        return {"x": float(self._x), "y": float(self._y), "yaw": float(self._yaw)}

    def send_vel(self, v: float, w: float) -> None:
        self._v = float(np.clip(v, -0.45, 0.85))
        self._w = float(np.clip(w, -1.6, 1.6))

    def emergency_stop(self) -> None:
        self._v = 0.0
        self._w = 0.0
        self.emergency_stop_timestamps.append(time.monotonic())

    def get_timestamp(self) -> float:
        return self._sim_time

    def get_distance_to_goal(self) -> float:
        return float(math.hypot(self._x - self.goal_xy[0], self._y - self.goal_xy[1]))

    def get_collision_count(self) -> int:
        return self._collisions

    def get_path_length(self) -> float:
        return self._path_length

    def step(self, dt: float) -> None:
        if dt <= 0:
            return
        self._sim_time += dt
        new_yaw = self._wrap_angle(self._yaw + self._w * dt)

        if abs(self._v) > 1e-4:
            cand_x = self._x + self._v * math.cos(self._yaw) * dt
            cand_y = self._y + self._v * math.sin(self._yaw) * dt
            if self._is_move_valid(self._x, self._y, cand_x, cand_y):
                self._path_length += math.hypot(cand_x - self._x, cand_y - self._y)
                self._x = cand_x
                self._y = cand_y
            else:
                # Try tangential wall slide along x or y before counting collision
                slid = False
                for (sx, sy) in ((cand_x, self._y), (self._x, cand_y)):
                    if self._is_move_valid(self._x, self._y, sx, sy):
                        self._path_length += math.hypot(sx - self._x, sy - self._y)
                        self._x, self._y = sx, sy
                        slid = True
                        break
                if not slid:
                    self._collisions += 1
                    self._v = 0.0

        self._yaw = new_yaw
        self.pose_history.append(self.get_pose())

    def _is_move_valid(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """Check official Habitat NavMesh walkability + real 3D dynamic obstacle box collision."""
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return True

        # 1. Check dynamically spawned 3D obstacle crates (strict physical collision)
        for _, c3, sz, _ in self._dynamic_boxes:
            bx, bz = c3[0], -c3[2]
            hx, hz = sz[0] * 0.5 + self.robot_radius_m, sz[2] * 0.5 + self.robot_radius_m
            if abs(x1 - bx) < hx and abs(y1 - bz) < hz:
                return False

        # 2. If official Habitat NavMesh KDTree is available, enforce NavMesh walkability
        if self._nav_kdtree is not None:
            d_nav, _ = self._nav_kdtree.query([x1, y1])
            return float(d_nav) <= 0.45

        # 3. Fallback: Embree 3D raycast collision
        move_ang = math.atan2(dy, dx)
        rays = [[x0, self.floor_y + 0.75, -y0, math.cos(move_ang), 0.0, -math.sin(move_ang)]]
        ray_t = o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32)
        ans = self._ray_scene.cast_rays(ray_t)["t_hit"].numpy()
        min_hit = float(np.min(np.where(np.isfinite(ans), ans, 10.0)))
        return min_hit > (dist + min(self.robot_radius_m, 0.18))

    def get_obstacle_sectors(self, depth: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Sub-millisecond 3D Embree raycast clearance in left / front / right sectors."""
        rays = []
        for h_off in (0.55, 1.05):
            oy = self.floor_y + h_off
            for a_off in self._sensor_angles:
                # Note: +a_off is LEFT, -a_off is RIGHT
                a = self._yaw + a_off
                rays.append([self._x, oy, -self._y, math.cos(a), 0.0, -math.sin(a)])
        ray_t = o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32)
        hits = self._ray_scene.cast_rays(ray_t)["t_hit"].numpy()
        hits = np.where(np.isfinite(hits) & (hits > 0.05), hits, 10.0).reshape(2, len(self._sensor_angles))
        min_per_angle = np.min(hits, axis=0)

        # Indices: 0..8 -> right (-42..-15 deg), 9..17 -> front (-12..+12 deg), 18..26 -> left (+15..+42 deg)
        right_vals = min_per_angle[:9]
        front_vals = min_per_angle[9:18]
        left_vals = min_per_angle[18:]
        return {
            "front_m": round(float(np.clip(np.percentile(front_vals, 15), 0.05, 10.0)), 3),
            "left_m": round(float(np.clip(np.percentile(left_vals, 20), 0.05, 10.0)), 3),
            "right_m": round(float(np.clip(np.percentile(right_vals, 20), 0.05, 10.0)), 3),
        }

    def get_rgbd(self) -> Tuple[np.ndarray, np.ndarray]:
        """Render photorealistic RGB + metric view-space Depth from the real 3D photogrammetry mesh."""
        cache_key = (round(self._x, 3), round(self._y, 3), round(self._yaw, 3), len(self._dynamic_boxes))
        if self._last_render_key == cache_key and self._cached_rgbd is not None:
            return self._cached_rgbd

        eye = np.array([self._x, self.floor_y + self.camera_height_m, -self._y], dtype=np.float32)
        fwd = np.array([math.cos(self._yaw), 0.0, -math.sin(self._yaw)], dtype=np.float32)
        target = eye + fwd
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        r = self._pool.renderer
        r.setup_camera(self.vfov_deg, target, eye, up)
        rgb = np.asarray(r.render_to_image(), dtype=np.uint8)
        depth = np.asarray(r.render_to_depth_image(z_in_view_space=True), dtype=np.float32)
        depth = np.where(np.isfinite(depth) & (depth > 0.05) & (depth < 25.0), depth, 10.0).astype(np.float32)

        # Gentle auto-exposure for dimly scanned rooms (e.g., apartment_1)
        if self.auto_exposure and float(rgb.mean()) < 58.0:
            norm = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
            boosted = np.clip((norm ** 0.58) * 1.25, 0.0, 1.0)
            rgb = (boosted * 255.0).astype(np.uint8)

        self._last_render_key = cache_key
        self._cached_rgbd = (rgb, depth)
        return rgb, depth

    def get_waypoint_hint(self, pose: Dict[str, float]) -> str:
        """Compute egocentric compass/subgoal hint toward next geodesic waypoint (shared identically across all methods)."""
        target_xy = self.goal_xy
        if len(self.waypoints_2d) >= 2:
            # Monotonically advance waypoint index when within 1.5m OR closer to subsequent waypoint
            while self._wp_idx < len(self.waypoints_2d) - 1:
                cur_wp = self.waypoints_2d[self._wp_idx]
                nxt_wp = self.waypoints_2d[self._wp_idx + 1]
                d_cur = math.hypot(cur_wp[0] - pose["x"], cur_wp[1] - pose["y"])
                d_nxt = math.hypot(nxt_wp[0] - pose["x"], nxt_wp[1] - pose["y"])
                d_seg = math.hypot(nxt_wp[0] - cur_wp[0], nxt_wp[1] - cur_wp[1])
                if d_cur < 1.55 or d_nxt < max(d_seg, d_cur):
                    self._wp_idx += 1
                else:
                    break
            idx = min(self._wp_idx, len(self.waypoints_2d) - 1)
            target_xy = (self.waypoints_2d[idx][0], self.waypoints_2d[idx][1])

        dx = target_xy[0] - pose["x"]
        dy = target_xy[1] - pose["y"]
        sub_dist = math.hypot(dx, dy)
        goal_dist = math.hypot(self.goal_xy[0] - pose["x"], self.goal_xy[1] - pose["y"])
        desired_yaw = math.atan2(dy, dx)
        rel_deg = math.degrees(self._wrap_angle(desired_yaw - pose["yaw"]))

        if goal_dist <= 1.50:
            return f"ARRIVED AT GOAL (distance {goal_dist:.1f}m). Output STOP with is_task_complete=true."

        if abs(rel_deg) < 22.0:
            dir_str = f"STRAIGHT AHEAD (bearing {rel_deg:+.0f} deg)"
        elif rel_deg > 0:
            dir_str = f"LEFT by {rel_deg:+.0f} deg"
        else:
            dir_str = f"RIGHT by {rel_deg:+.0f} deg"

        return (
            f"NOT YET AT GOAL (remaining {goal_dist:.1f}m, is_task_complete MUST be false). "
            f"Next open waypoint is {dir_str}, distance {sub_dist:.1f}m."
        )

    def get_coarse_goal_hint(self, pose: Dict[str, float]) -> str:
        """Standard Habitat PointNav-style coarse goal compass (NO intermediate geodesic waypoints).

        Requires the VLM to visually perceive doorways, walls, furniture, and corridors from RGB views
        to route around obstacles toward the rough final goal direction.
        """
        dx = self.goal_xy[0] - pose["x"]
        dy = self.goal_xy[1] - pose["y"]
        goal_dist = math.hypot(dx, dy)
        if goal_dist <= 1.50:
            return f"ARRIVED AT GOAL (distance {goal_dist:.1f}m). Output STOP with is_task_complete=true."

        desired_yaw = math.atan2(dy, dx)
        rel_deg = math.degrees(self._wrap_angle(desired_yaw - pose["yaw"]))
        if abs(rel_deg) < 25.0:
            quad = "roughly ahead"
        elif rel_deg > 135.0 or rel_deg < -135.0:
            quad = "behind you"
        elif rel_deg > 0:
            quad = f"to your LEFT (~{rel_deg:+.0f} deg through walls)"
        else:
            quad = f"to your RIGHT (~{rel_deg:+.0f} deg through walls)"

        return (
            f"FINAL GOAL COMPASS (straight-line, ignores walls/furniture): "
            f"{quad}, straight-line distance {goal_dist:.1f}m. "
            f"Inspect the camera images carefully to find open doorways/corridors and avoid furniture."
        )

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi
