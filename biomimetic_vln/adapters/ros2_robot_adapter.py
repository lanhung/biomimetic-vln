"""ROS2 Hardware Adapter Skeleton for Real UGV / UAV Deployment.

Maps the cross-embodiment BaseRobot interface onto standard ROS2 topics:
- /odom          (nav_msgs/msg/Odometry)
- /camera/rgb    (sensor_msgs/msg/Image)
- /camera/depth  (sensor_msgs/msg/Image)
- /cmd_vel       (geometry_msgs/msg/Twist)

Safely importable even without rclpy installed (graceful dependency guard).
"""

from __future__ import annotations

import math
import threading
import time
from typing import Dict, Optional, Tuple
import numpy as np

from biomimetic_vln.adapters.base_robot import BaseRobot

try:
    import rclpy  # type: ignore
    from rclpy.node import Node  # type: ignore
    from geometry_msgs.msg import Twist  # type: ignore
    from nav_msgs.msg import Odometry  # type: ignore
    from sensor_msgs.msg import Image  # type: ignore

    HAS_ROS2 = True
except ImportError:
    HAS_ROS2 = False


class ROS2RobotAdapter(BaseRobot):
    """Cross-embodiment ROS2 bridge implementing BaseRobot for real mobile robots and UAVs."""

    def __init__(
        self,
        node_name: str = "biomimetic_vln_bridge",
        odom_topic: str = "/odom",
        rgb_topic: str = "/camera/rgb",
        depth_topic: str = "/camera/depth",
        cmd_vel_topic: str = "/cmd_vel",
        default_shape: Tuple[int, int] = (480, 640),
    ) -> None:
        self.node_name = node_name
        self.odom_topic = odom_topic
        self.rgb_topic = rgb_topic
        self.depth_topic = depth_topic
        self.cmd_vel_topic = cmd_vel_topic

        self._lock = threading.Lock()
        self._pose: Dict[str, float] = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self._rgb: np.ndarray = np.zeros((default_shape[0], default_shape[1], 3), dtype=np.uint8)
        self._depth: np.ndarray = np.full(default_shape, 5.0, dtype=np.float32)
        self._last_stamp: float = time.monotonic()

        self._node = None
        self._cmd_pub = None
        self._spin_thread: Optional[threading.Thread] = None

        if HAS_ROS2:
            self._init_ros2()

    def _init_ros2(self) -> None:
        if not rclpy.ok():
            rclpy.init()
        self._node = Node(self.node_name)
        self._cmd_pub = self._node.create_publisher(Twist, self.cmd_vel_topic, 10)
        self._node.create_subscription(Odometry, self.odom_topic, self._odom_cb, 10)
        self._node.create_subscription(Image, self.rgb_topic, self._rgb_cb, 5)
        self._node.create_subscription(Image, self.depth_topic, self._depth_cb, 5)

        self._spin_thread = threading.Thread(target=rclpy.spin, args=(self._node,), daemon=True)
        self._spin_thread.start()

    def _odom_cb(self, msg) -> None:
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        with self._lock:
            self._pose = {
                "x": float(msg.pose.pose.position.x),
                "y": float(msg.pose.pose.position.y),
                "yaw": float(yaw),
            }
            self._last_stamp = time.monotonic()

    def _rgb_cb(self, msg) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, -1))
        if arr.shape[2] >= 3:
            rgb = arr[:, :, :3].copy()
            if getattr(msg, "encoding", "rgb8").lower().startswith("bgr"):
                rgb = rgb[:, :, ::-1].copy()
            with self._lock:
                self._rgb = rgb
                self._last_stamp = time.monotonic()

    def _depth_cb(self, msg) -> None:
        enc = getattr(msg, "encoding", "32FC1").upper()
        if "16U" in enc:
            raw = np.frombuffer(msg.data, dtype=np.uint16).reshape((msg.height, msg.width))
            depth = raw.astype(np.float32) * 0.001
        else:
            depth = np.frombuffer(msg.data, dtype=np.float32).reshape((msg.height, msg.width)).copy()
        with self._lock:
            self._depth = depth
            self._last_stamp = time.monotonic()

    def get_rgbd(self) -> Tuple[np.ndarray, np.ndarray]:
        with self._lock:
            return self._rgb.copy(), self._depth.copy()

    def get_pose(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._pose)

    def send_vel(self, v: float, w: float) -> None:
        if not HAS_ROS2 or self._cmd_pub is None:
            return
        twist = Twist()
        twist.linear.x = float(v)
        twist.angular.z = float(w)
        self._cmd_pub.publish(twist)

    def emergency_stop(self) -> None:
        for _ in range(3):
            self.send_vel(0.0, 0.0)

    def get_timestamp(self) -> float:
        with self._lock:
            return self._last_stamp

    def close(self) -> None:
        self.emergency_stop()
        if HAS_ROS2 and self._node is not None:
            self._node.destroy_node()
            self._node = None
