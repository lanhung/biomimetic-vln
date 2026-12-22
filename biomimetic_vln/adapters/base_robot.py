"""Cross-embodiment abstract robot interface (UGV / UAV / Simulator / ROS2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np


@dataclass
class RGBDFrame:
    """Synchronized RGB-D sensor frame."""

    rgb: np.ndarray          # (H, W, 3) uint8 RGB image
    depth: np.ndarray        # (H, W) float32 depth in meters
    timestamp: float         # Monotonic/sim timestamp in seconds
    hfov_deg: float = 90.0   # Horizontal field of view in degrees


class BaseRobot(ABC):
    """Unified hardware/simulator abstraction for the S2-S1-S0 framework."""

    @abstractmethod
    def get_rgbd(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return synchronized (rgb, depth) where rgb is uint8 (H,W,3) and depth is float32 (H,W) in meters."""

    @abstractmethod
    def get_pose(self) -> Dict[str, float]:
        """Return robot pose dictionary: {'x': float, 'y': float, 'yaw': float (radians)}."""

    @abstractmethod
    def send_vel(self, v: float, w: float) -> None:
        """Send linear velocity v (m/s) and angular velocity w (rad/s) command."""

    @abstractmethod
    def emergency_stop(self) -> None:
        """Immediately halt robot motion (S0 safety reflex)."""

    def step(self, dt: float) -> None:
        """Advance simulation physics by dt seconds (no-op on real hardware)."""
        return None

    def get_timestamp(self) -> float:
        """Return current robot/simulation clock in seconds."""
        import time

        return time.monotonic()

    def get_obstacle_sectors(self, depth: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Compute minimal 3-sector geometric clearance summary (front_m, left_m, right_m) from depth image."""
        if depth is None:
            _, depth = self.get_rgbd()
        h, w = depth.shape[:2]
        # Focus on the navigable vertical band (middle 50% of image, avoiding floor and ceiling)
        r0, r1 = int(h * 0.25), int(h * 0.72)
        band = depth[r0:r1, :]

        # Split horizontally into left (0..33%), front (33..67%), right (67..100%)
        c1, c2 = int(w * 0.33), int(w * 0.67)
        sectors = {
            "left_m": band[:, :c1],
            "front_m": band[:, c1:c2],
            "right_m": band[:, c2:],
        }
        result: Dict[str, float] = {}
        for name, patch in sectors.items():
            valid = patch[(patch > 0.08) & np.isfinite(patch)]
            if valid.size == 0:
                result[name] = 10.0
            else:
                # 10th percentile robustly reflects nearest obstacle without single-pixel noise
                result[name] = float(np.clip(np.percentile(valid, 10), 0.05, 10.0))
        return result

    def get_distance_to_goal(self) -> Optional[float]:
        """Return Euclidean/geodesic distance to current goal if known (simulator telemetry)."""
        return None

    def get_collision_count(self) -> int:
        """Return cumulative collision count in current episode."""
        return 0
