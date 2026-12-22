"""Deterministic 2.5D Corridor Simulator (MockSimRobot) for unit tests and 10s-latency stress testing.

Models an L-shaped / straight corridor with:
- Side walls, end wall, doorway opening on the right or left, and a high-contrast target landmark.
- Raycast RGB-D synthesis (supports 720p / 1080p / 320x240) with accurate metric depth.
- Runtime fault injection:
  * inject_sudden_obstacle(distance_m): spawns a blocking obstacle directly ahead of the robot.
  * clear_dynamic_obstacle(): removes the temporary obstacle (e.g., after avoidance/backtrack).
  * inject_pose_drift(dx, dy, dyaw): perturbs odometry estimate.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from biomimetic_vln.adapters.base_robot import BaseRobot


@dataclass
class WallSegment:
    """Axis-aligned 2D obstacle rectangle [xmin, xmax, ymin, ymax]."""

    xmin: float
    xmax: float
    ymin: float
    ymax: float
    color: Tuple[int, int, int] = (175, 178, 185)
    label: str = "wall"


class MockSimRobot(BaseRobot):
    """Lightweight 2.5D corridor + doorway + goal simulator with fault injection."""

    def __init__(
        self,
        width: int = 640,
        height: int = 360,
        corridor_length: float = 12.0,
        corridor_half_width: float = 1.2,
        doorway_x: float = 7.5,
        doorway_width: float = 1.8,
        goal_xy: Optional[Tuple[float, float]] = None,
        hfov_deg: float = 90.0,
        robot_radius: float = 0.25,
    ) -> None:
        self.width = width
        self.height = height
        self.hfov_deg = hfov_deg
        self.robot_radius = robot_radius
        self.corridor_length = corridor_length
        self.corridor_half_width = corridor_half_width
        self.doorway_x = doorway_x
        self.doorway_width = doorway_width

        # Robot true pose and odometry drift
        self._x: float = 0.8
        self._y: float = 0.0
        self._yaw: float = 0.0
        self._drift_x: float = 0.0
        self._drift_y: float = 0.0
        self._drift_yaw: float = 0.0

        # Velocity state
        self._v: float = 0.0
        self._w: float = 0.0
        self._sim_time: float = 0.0
        self._emergency_stopped: bool = False
        self.emergency_stop_timestamps: List[float] = []
        self.velocity_history: List[Tuple[float, float, float]] = []
        self.pose_history: List[Dict[str, float]] = []
        self._collisions: int = 0
        self._path_length: float = 0.0

        # Goal placed inside the side room through the doorway by default
        if goal_xy is None:
            self.goal_xy = (doorway_x + 0.2, -(corridor_half_width + 2.0))
        else:
            self.goal_xy = goal_xy

        # Build static corridor + right-side room geometry
        self._static_obstacles: List[WallSegment] = self._build_corridor_world()
        self._dynamic_obstacles: List[WallSegment] = []

        # Precompute horizontal ray angles for fast 2.5D rendering
        cols = np.linspace(-0.5, 0.5, self.width)
        self._ray_offsets = np.arctan(cols * 2.0 * math.tan(math.radians(self.hfov_deg / 2.0)))

    def _build_corridor_world(self) -> List[WallSegment]:
        L = self.corridor_length
        hw = self.corridor_half_width
        dx = self.doorway_x
        dw = self.doorway_width
        t = 0.25  # wall thickness

        walls = [
            # Left continuous wall (y = +hw)
            WallSegment(-0.5, L + 0.5, hw, hw + t, (185, 190, 198), "left_wall"),
            # Right wall before doorway (y = -hw)
            WallSegment(-0.5, dx - dw / 2.0, -hw - t, -hw, (185, 190, 198), "right_wall_pre"),
            # Right wall after doorway
            WallSegment(dx + dw / 2.0, L + 0.5, -hw - t, -hw, (185, 190, 198), "right_wall_post"),
            # Back wall (x = -0.5)
            WallSegment(-0.5 - t, -0.5, -hw - t, hw + t, (150, 155, 165), "back_wall"),
            # Far end wall (x = L)
            WallSegment(L, L + t, -hw - t, hw + t, (165, 155, 150), "end_wall"),
            # Side room enclosing walls (through doorway on right, y < -hw)
            WallSegment(dx - 2.0, dx - 2.0 + t, -hw - 3.6, -hw, (170, 180, 175), "room_left"),
            WallSegment(dx + 2.2, dx + 2.2 + t, -hw - 3.6, -hw, (170, 180, 175), "room_right"),
            WallSegment(dx - 2.0, dx + 2.2 + t, -hw - 3.8, -hw - 3.55, (170, 180, 175), "room_back"),
            # High-contrast red/orange target beacon near goal inside side room
            WallSegment(
                self.goal_xy[0] - 0.28,
                self.goal_xy[0] + 0.28,
                self.goal_xy[1] - 0.85,
                self.goal_xy[1] - 0.35,
                (225, 55, 45),
                "target_box",
            ),
        ]
        return walls

    def reset(self, x: float = 0.8, y: float = 0.0, yaw: float = 0.0) -> None:
        self._x, self._y, self._yaw = x, y, yaw
        self._drift_x = self._drift_y = self._drift_yaw = 0.0
        self._v = self._w = 0.0
        self._sim_time = 0.0
        self._emergency_stopped = False
        self._dynamic_obstacles.clear()
        self.emergency_stop_timestamps.clear()
        self.velocity_history.clear()
        self.pose_history = [self.get_pose()]
        self._collisions = 0
        self._path_length = 0.0

    # --- Fault Injection API ---

    def inject_sudden_obstacle(self, distance_m: float = 0.4, half_size: float = 0.35) -> WallSegment:
        """Spawn a sudden blocking obstacle directly ahead of the robot at `distance_m`."""
        cx = self._x + (distance_m + half_size) * math.cos(self._yaw)
        cy = self._y + (distance_m + half_size) * math.sin(self._yaw)
        obs = WallSegment(
            cx - half_size,
            cx + half_size,
            cy - half_size,
            cy + half_size,
            color=(215, 145, 35),
            label="dynamic_obstacle",
        )
        self._dynamic_obstacles.append(obs)
        return obs

    def clear_dynamic_obstacles(self) -> None:
        self._dynamic_obstacles.clear()

    def inject_pose_drift(self, dx: float = 0.25, dy: float = -0.15, dyaw: float = 0.12) -> None:
        """Inject odometry drift into reported pose."""
        self._drift_x += dx
        self._drift_y += dy
        self._drift_yaw += dyaw

    # --- BaseRobot Interface ---

    def get_pose(self) -> Dict[str, float]:
        return {
            "x": float(self._x + self._drift_x),
            "y": float(self._y + self._drift_y),
            "yaw": float(self._wrap_angle(self._yaw + self._drift_yaw)),
        }

    def get_true_pose(self) -> Dict[str, float]:
        return {"x": float(self._x), "y": float(self._y), "yaw": float(self._yaw)}

    def send_vel(self, v: float, w: float) -> None:
        self._emergency_stopped = False
        self._v = float(np.clip(v, -0.5, 1.0))
        self._w = float(np.clip(w, -1.8, 1.8))
        self.velocity_history.append((self._sim_time, self._v, self._w))

    def emergency_stop(self) -> None:
        self._v = 0.0
        self._w = 0.0
        self._emergency_stopped = True
        self.emergency_stop_timestamps.append(time.monotonic())

    def get_timestamp(self) -> float:
        return self._sim_time

    def step(self, dt: float) -> None:
        if dt <= 0:
            return
        self._sim_time += dt
        new_yaw = self._wrap_angle(self._yaw + self._w * dt)
        cand_x = self._x + self._v * math.cos(self._yaw) * dt
        cand_y = self._y + self._v * math.sin(self._yaw) * dt

        if self._is_colliding(cand_x, cand_y):
            self._collisions += 1
            # Slide/halt on collision
            self._v = 0.0
        else:
            step_dist = math.hypot(cand_x - self._x, cand_y - self._y)
            self._path_length += step_dist
            self._x = cand_x
            self._y = cand_y
        self._yaw = new_yaw
        self.pose_history.append(self.get_true_pose())

    def get_distance_to_goal(self) -> float:
        return float(math.hypot(self._x - self.goal_xy[0], self._y - self.goal_xy[1]))

    def get_collision_count(self) -> int:
        return self._collisions

    def get_path_length(self) -> float:
        return self._path_length

    # --- Fast 2.5D Raycast RGB-D Renderer ---

    def _all_obstacles(self) -> List[WallSegment]:
        return self._static_obstacles + self._dynamic_obstacles

    def _is_colliding(self, x: float, y: float) -> bool:
        r = self.robot_radius
        for w in self._all_obstacles():
            cx = min(max(x, w.xmin), w.xmax)
            cy = min(max(y, w.ymin), w.ymax)
            if (x - cx) ** 2 + (y - cy) ** 2 < r * r:
                return True
        return False

    def _cast_rays(self) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized slab ray-AABB intersection across all image columns."""
        # Note: image left corresponds to positive yaw offset (+hfov/2), right to -hfov/2
        angles = self._yaw - self._ray_offsets
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        inv_dx = np.where(np.abs(cos_a) > 1e-8, 1.0 / np.where(np.abs(cos_a) > 1e-8, cos_a, 1.0), 1e9)
        inv_dy = np.where(np.abs(sin_a) > 1e-8, 1.0 / np.where(np.abs(sin_a) > 1e-8, sin_a, 1.0), 1e9)

        min_t = np.full(self.width, 10.0, dtype=np.float32)
        hit_colors = np.full((self.width, 3), 120, dtype=np.uint8)

        for obs in self._all_obstacles():
            tx1 = (obs.xmin - self._x) * inv_dx
            tx2 = (obs.xmax - self._x) * inv_dx
            tmin_x = np.minimum(tx1, tx2)
            tmax_x = np.maximum(tx1, tx2)

            ty1 = (obs.ymin - self._y) * inv_dy
            ty2 = (obs.ymax - self._y) * inv_dy
            tmin_y = np.minimum(ty1, ty2)
            tmax_y = np.maximum(ty1, ty2)

            t_enter = np.maximum(tmin_x, tmin_y)
            t_exit = np.minimum(tmax_x, tmax_y)

            valid = (t_exit >= np.maximum(t_enter, 0.02)) & (t_enter < min_t) & (t_enter > 0.02)
            if np.any(valid):
                min_t[valid] = t_enter[valid]
                hit_colors[valid] = np.array(obs.color, dtype=np.uint8)

        # Convert ray distance to perpendicular z-depth (camera plane depth)
        z_depth = np.clip(min_t * np.cos(self._ray_offsets), 0.05, 10.0).astype(np.float32)
        return z_depth, hit_colors

    def get_rgbd(self) -> Tuple[np.ndarray, np.ndarray]:
        z_cols, col_colors = self._cast_rays()
        h, w = self.height, self.width

        rgb = np.empty((h, w, 3), dtype=np.uint8)
        depth = np.full((h, w), 10.0, dtype=np.float32)

        # Ceiling (top half) and floor (bottom half)
        mid = h // 2
        rgb[:mid, :, :] = (225, 228, 232)
        rgb[mid:, :, :] = (112, 106, 98)

        # Wall vertical projection
        wall_h = np.clip((h * 0.85) / np.maximum(z_cols, 0.12), 4, h).astype(np.int32)
        y_top = np.clip(mid - wall_h // 2, 0, h - 1)
        y_bot = np.clip(mid + wall_h // 2, 1, h)

        # Distance shading for photorealistic contrast
        shade = np.clip(1.05 - 0.065 * z_cols, 0.35, 1.0)[:, None]
        shaded = np.clip(col_colors.astype(np.float32) * shade, 0, 255).astype(np.uint8)

        rows = np.arange(h)[:, None]
        mask = (rows >= y_top[None, :]) & (rows < y_bot[None, :])

        # Broadcast wall color & depth into masked pixels
        for c in range(3):
            channel = rgb[:, :, c]
            channel[mask] = np.broadcast_to(shaded[None, :, c], (h, w))[mask]
        depth[mask] = np.broadcast_to(z_cols[None, :], (h, w))[mask]

        # Approximate floor depth gradient below walls
        floor_rows = rows >= y_bot[None, :]
        if np.any(floor_rows):
            row_frac = np.maximum((rows - mid) / float(max(mid, 1)), 0.05)
            floor_z = np.clip(0.8 / row_frac, 0.2, 10.0).astype(np.float32)
            depth[floor_rows] = np.broadcast_to(floor_z, (h, w))[floor_rows]

        return rgb, depth

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi
