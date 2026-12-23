"""Unit tests for ROS2RobotAdapter (image/depth decoding, odometry, S0 safety interlock, watchdog, deadman)."""

from __future__ import annotations

import asyncio
import math
import time
from typing import List, Tuple

import numpy as np

from biomimetic_vln.adapters.ros2_robot_adapter import (
    ROS2RobotAdapter,
    ROS2RobotConfig,
    decode_ros_depth_image,
    decode_ros_rgb_image,
    quat_to_planar_yaw,
)
from biomimetic_vln.core.async_orchestrator import AsyncBiomimeticOrchestrator
from biomimetic_vln.models.s2_cloud_client import S2CloudClient


def test_ros2_image_and_depth_decoders() -> None:
    bgr = np.zeros((4, 6, 3), dtype=np.uint8)
    bgr[:, :, 0] = 10   # B
    bgr[:, :, 1] = 20   # G
    bgr[:, :, 2] = 30   # R
    rgb = decode_ros_rgb_image(bgr.tobytes(), 4, 6, "bgr8")
    assert rgb.shape == (4, 6, 3)
    assert int(rgb[0, 0, 0]) == 30 and int(rgb[0, 0, 2]) == 10

    raw_mm = np.full((4, 6), 1500, dtype=np.uint16)
    depth_m = decode_ros_depth_image(raw_mm.tobytes(), 4, 6, "16UC1", depth_scale_16uc1=0.001)
    assert depth_m.dtype == np.float32
    assert math.isclose(float(depth_m[0, 0]), 1.5, rel_tol=1e-4)

    # +90 deg CCW quaternion around +Z -> yaw = pi/2
    yaw = quat_to_planar_yaw(0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0))
    assert math.isclose(yaw, math.pi / 2.0, abs_tol=1e-5)


def test_ros2_hardware_safety_interlock_deadman_and_watchdog() -> None:
    sent: List[Tuple[float, float]] = []
    cfg = ROS2RobotConfig(
        require_deadman=True,
        max_linear_v_mps=0.40,
        max_angular_w_rps=0.90,
        hardware_stop_dist_m=0.38,
        watchdog_timeout_sec=0.15,
    )
    adapter = ROS2RobotAdapter(config=cfg, publish_fn=lambda v, w: sent.append((v, w)), start_ros_node=False)
    try:
        # 1. Deadman false -> all velocity blocked
        adapter.ingest_depth(np.full((48, 64), 3.0, dtype=np.float32))
        adapter.send_vel(0.35, 0.2)
        assert adapter.last_sent_vel == (0.0, 0.0)

        # 2. Deadman true + safe depth -> velocity clamped to max_linear_v_mps
        adapter.set_deadman(True)
        adapter.send_vel(0.80, 1.50)
        assert adapter.last_sent_vel == (0.40, 0.90)

        # 3. Hardware S0 obstacle < 0.38m -> positive linear velocity hard-clamped to 0.0
        adapter.ingest_depth(np.full((48, 64), 0.28, dtype=np.float32))
        adapter.send_vel(0.30, 0.25)
        assert adapter.last_sent_vel == (0.0, 0.25)
        assert adapter.hardware_estop_count >= 1

        # 4. Watchdog triggers zero Twist if command stream pauses > 0.15s
        adapter.ingest_depth(np.full((48, 64), 3.0, dtype=np.float32))
        adapter.send_vel(0.30, 0.0)
        assert adapter.last_sent_vel == (0.30, 0.0)
        time.sleep(0.28)
        assert adapter.last_sent_vel == (0.0, 0.0)
        assert adapter.watchdog_triggers >= 1
    finally:
        adapter.close()


def test_ros2_adapter_orchestrator_end_to_end_mock() -> None:
    sent: List[Tuple[float, float]] = []
    cfg = ROS2RobotConfig(require_deadman=False, max_linear_v_mps=0.50, hardware_stop_dist_m=0.35)
    adapter = ROS2RobotAdapter(config=cfg, publish_fn=lambda v, w: sent.append((v, w)), start_ros_node=False)
    try:
        adapter.ingest_rgb(np.full((120, 160, 3), 120, dtype=np.uint8))
        adapter.ingest_depth(np.full((120, 160), 3.5, dtype=np.float32))
        adapter.ingest_odom(0.0, 0.0, 0.0)

        client = S2CloudClient(backend="mock", goal_xy_for_mock=(3.0, 0.0))
        orch = AsyncBiomimeticOrchestrator(robot=adapter, s2_client=client, control_hz=20.0)
        metrics = asyncio.run(
            orch.run_episode(
                instruction="Move forward down the lab corridor.",
                scene_name="ros2_mock",
                episode_id="ros2_test_01",
                max_sim_time_sec=2.0,
                max_s2_calls=3,
            )
        )
        assert metrics.s2_api_calls >= 1
        assert len(sent) > 5
        assert adapter.last_sent_vel == (0.0, 0.0)  # Cleanly stopped at end
    finally:
        adapter.close()
