"""Production ROS 2 Real-Robot Adapter (TurtleBot 4 / Unitree Go2 / LoCoBot).

Implements the cross-embodiment `BaseRobot` interface over standard ROS 2 Humble/Jazzy topics:
  - Subscribers:
      * RGB image   : `/camera/color/image_raw` (`sensor_msgs/Image`, rgb8 / bgr8)
      * Depth image : `/camera/aligned_depth_to_color/image_raw` (`sensor_msgs/Image`, 16UC1 mm / 32FC1 m)
      * Odometry    : `/odom` (`nav_msgs/Odometry`)
      * Deadman opt : `/biomimetic_vln/deadman` (`std_msgs/Bool`)
  - Publisher:
      * Velocity    : `/cmd_vel` (`geometry_msgs/Twist`)

Hardware Safety Guarantees (Defense-in-Depth):
  1. Velocity clamping (`max_linear_v_mps`, `max_angular_w_rps`).
  2. Hardware-level S0 Depth Reflex: blocks positive forward velocity if front clearance < `hardware_stop_dist_m`.
  3. Watchdog timer: automatically publishes zero Twist if no command arrives within `watchdog_timeout_sec`.
  4. Optional deadman switch: blocks all motion unless deadman is actively held True.

Gracefully degrades without `rclpy` installed so unit tests and offline dry-runs can validate the
entire image decoding, odometry, watchdog, and S0 safety pipeline via an injectable mock transport.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from biomimetic_vln.adapters.base_robot import BaseRobot

try:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image as RosImage
    from std_msgs.msg import Bool as RosBool

    HAS_RCLPY = True
except ImportError:
    HAS_RCLPY = False


@dataclass
class ROS2RobotConfig:
    """Configuration for physical ROS 2 robot deployment."""

    node_name: str = "biomimetic_vln_robot_adapter"
    rgb_topic: str = "/camera/color/image_raw"
    depth_topic: str = "/camera/aligned_depth_to_color/image_raw"
    odom_topic: str = "/odom"
    cmd_vel_topic: str = "/cmd_vel"
    deadman_topic: Optional[str] = None
    require_deadman: bool = False
    max_linear_v_mps: float = 0.50
    max_reverse_v_mps: float = 0.25
    max_angular_w_rps: float = 1.00
    hardware_stop_dist_m: float = 0.35
    watchdog_timeout_sec: float = 0.45
    sensor_stale_timeout_sec: float = 1.50
    depth_scale_16uc1: float = 0.001  # millimeters -> meters (RealSense default)
    camera_hfov_deg: float = 87.0
    default_resolution: Tuple[int, int] = (480, 640)  # (H, W)


def decode_ros_rgb_image(data: bytes, height: int, width: int, encoding: str) -> np.ndarray:
    """Decode ROS 2 sensor_msgs/Image bytes into (H, W, 3) uint8 RGB array without requiring cv_bridge."""
    enc = encoding.lower().strip()
    arr = np.frombuffer(data, dtype=np.uint8)
    if enc in ("rgb8", "bgr8"):
        img = arr.reshape((height, width, 3))
        return img[:, :, ::-1].copy() if enc == "bgr8" else img.copy()
    if enc in ("rgba8", "bgra8"):
        img = arr.reshape((height, width, 4))[:, :, :3]
        return img[:, :, ::-1].copy() if enc == "bgra8" else img.copy()
    raise ValueError(f"Unsupported RGB image encoding: {encoding}")


def decode_ros_depth_image(
    data: bytes,
    height: int,
    width: int,
    encoding: str,
    depth_scale_16uc1: float = 0.001,
) -> np.ndarray:
    """Decode ROS 2 depth image bytes (16UC1 mm or 32FC1 m) into (H, W) float32 meters."""
    enc = encoding.lower().strip()
    if enc in ("16uc1", "mono16"):
        raw = np.frombuffer(data, dtype=np.uint16).reshape((height, width))
        depth = raw.astype(np.float32) * float(depth_scale_16uc1)
    elif enc == "32fc1":
        depth = np.frombuffer(data, dtype=np.float32).reshape((height, width)).copy()
    else:
        raise ValueError(f"Unsupported depth image encoding: {encoding}")
    depth[~np.isfinite(depth)] = 0.0
    depth[depth < 0.0] = 0.0
    return depth


def quat_to_planar_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract standard ROS REP-103 planar yaw (rad, CCW around +Z) from quaternion."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return float(math.atan2(siny_cosp, cosy_cosp))


class ROS2RobotAdapter(BaseRobot):
    """Thread-safe ROS 2 hardware adapter implementing `BaseRobot` with hardware safety interlocks."""

    def __init__(
        self,
        config: Optional[ROS2RobotConfig] = None,
        publish_fn: Optional[Callable[[float, float], None]] = None,
        start_ros_node: bool = True,
    ) -> None:
        self.config = config or ROS2RobotConfig()
        self._lock = threading.Lock()
        h, w = self.config.default_resolution
        self._rgb: np.ndarray = np.zeros((h, w, 3), dtype=np.uint8)
        self._depth: np.ndarray = np.full((h, w), 5.0, dtype=np.float32)
        self._rgb_ts: float = 0.0
        self._depth_ts: float = 0.0
        self._pose: Dict[str, float] = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self._odom_ts: float = 0.0
        self._deadman_active: bool = not self.config.require_deadman
        self._last_cmd_ts: float = time.monotonic()
        self._last_sent_vel: Tuple[float, float] = (0.0, 0.0)
        self._hardware_estop_count: int = 0
        self._watchdog_triggers: int = 0
        self._path_length: float = 0.0
        self._last_pose_xy: Optional[Tuple[float, float]] = None
        self.pose_history = []

        self._publish_fn = publish_fn
        self._node: Any = None
        self._executor: Any = None
        self._spin_thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None

        if start_ros_node and publish_fn is None:
            if not HAS_RCLPY:
                raise RuntimeError(
                    "rclpy is not installed in this Python environment. "
                    "Source your ROS 2 installation (e.g., `source /opt/ros/humble/setup.bash`) "
                    "or pass a custom `publish_fn` for offline mock testing."
                )
            self._init_ros_node()

        self._watchdog_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
        self._watchdog_thread.start()

    # --- ROS 2 Node Lifecycle ---

    def _init_ros_node(self) -> None:
        if not rclpy.ok():
            rclpy.init()
        node = Node(self.config.node_name)
        sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self._cmd_pub = node.create_publisher(Twist, self.config.cmd_vel_topic, 10)
        node.create_subscription(RosImage, self.config.rgb_topic, self._on_ros_rgb, sensor_qos)
        node.create_subscription(RosImage, self.config.depth_topic, self._on_ros_depth, sensor_qos)
        node.create_subscription(Odometry, self.config.odom_topic, self._on_ros_odom, sensor_qos)
        if self.config.deadman_topic:
            node.create_subscription(RosBool, self.config.deadman_topic, self._on_ros_deadman, 10)

        self._node = node
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(node)
        self._spin_thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._spin_thread.start()

    def close(self) -> None:
        """Stop robot safely and shut down background watchdog & ROS 2 executor."""
        self.emergency_stop()
        self._stop_evt.set()
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=1.0)
        if self._executor is not None:
            self._executor.shutdown()
        if self._node is not None:
            self._node.destroy_node()

    # --- Sensor Ingestion (ROS callbacks & direct mock injection) ---

    def _on_ros_rgb(self, msg: Any) -> None:
        rgb = decode_ros_rgb_image(bytes(msg.data), int(msg.height), int(msg.width), str(msg.encoding))
        self.ingest_rgb(rgb, timestamp=time.monotonic())

    def _on_ros_depth(self, msg: Any) -> None:
        depth = decode_ros_depth_image(
            bytes(msg.data),
            int(msg.height),
            int(msg.width),
            str(msg.encoding),
            depth_scale_16uc1=self.config.depth_scale_16uc1,
        )
        self.ingest_depth(depth, timestamp=time.monotonic())

    def _on_ros_odom(self, msg: Any) -> None:
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        yaw = quat_to_planar_yaw(float(ori.x), float(ori.y), float(ori.z), float(ori.w))
        self.ingest_odom(float(pos.x), float(pos.y), yaw, timestamp=time.monotonic())

    def _on_ros_deadman(self, msg: Any) -> None:
        self.set_deadman(bool(msg.data))

    def ingest_rgb(self, rgb: np.ndarray, timestamp: Optional[float] = None) -> None:
        with self._lock:
            self._rgb = rgb.copy()
            self._rgb_ts = timestamp if timestamp is not None else time.monotonic()

    def ingest_depth(self, depth: np.ndarray, timestamp: Optional[float] = None) -> None:
        with self._lock:
            self._depth = depth.copy()
            self._depth_ts = timestamp if timestamp is not None else time.monotonic()

    def ingest_odom(self, x: float, y: float, yaw: float, timestamp: Optional[float] = None) -> None:
        with self._lock:
            if self._last_pose_xy is not None:
                self._path_length += math.hypot(x - self._last_pose_xy[0], y - self._last_pose_xy[1])
            self._last_pose_xy = (x, y)
            self._pose = {"x": float(x), "y": float(y), "yaw": float(yaw)}
            self._odom_ts = timestamp if timestamp is not None else time.monotonic()
            self.pose_history.append(dict(self._pose))

    def set_deadman(self, active: bool) -> None:
        with self._lock:
            self._deadman_active = bool(active)
        if not active:
            self.emergency_stop()

    def wait_for_sensors(self, timeout_sec: float = 10.0) -> bool:
        """Block until RGB, depth, and odometry messages have all been received at least once."""
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            with self._lock:
                if self._rgb_ts > 0.0 and self._depth_ts > 0.0 and self._odom_ts > 0.0:
                    return True
            time.sleep(0.05)
        return False

    # --- Low-Level Publishing & Safety Watchdog ---

    def _emit_twist(self, v: float, w: float) -> None:
        self._last_sent_vel = (float(v), float(w))
        if self._publish_fn is not None:
            self._publish_fn(float(v), float(w))
            return
        if self._node is not None and HAS_RCLPY:
            msg = Twist()
            msg.linear.x = float(v)
            msg.angular.z = float(w)
            self._cmd_pub.publish(msg)

    def _watchdog_loop(self) -> None:
        while not self._stop_evt.is_set():
            time.sleep(0.05)
            with self._lock:
                elapsed = time.monotonic() - self._last_cmd_ts
                moving = abs(self._last_sent_vel[0]) > 1e-4 or abs(self._last_sent_vel[1]) > 1e-4
                deadman_ok = (not self.config.require_deadman) or self._deadman_active
            if (moving and elapsed > self.config.watchdog_timeout_sec) or (moving and not deadman_ok):
                self._watchdog_triggers += 1
                self._emit_twist(0.0, 0.0)

    # --- BaseRobot Interface ---

    def get_rgbd(self) -> Tuple[np.ndarray, np.ndarray]:
        with self._lock:
            return self._rgb.copy(), self._depth.copy()

    def get_pose(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._pose)

    def send_vel(self, v: float, w: float) -> None:
        with self._lock:
            deadman_ok = (not self.config.require_deadman) or self._deadman_active
            depth_copy = self._depth.copy()
            depth_age = time.monotonic() - self._depth_ts if self._depth_ts > 0.0 else 0.0
            self._last_cmd_ts = time.monotonic()

        if not deadman_ok:
            self._emit_twist(0.0, 0.0)
            return

        v_safe = float(np.clip(v, -self.config.max_reverse_v_mps, self.config.max_linear_v_mps))
        w_safe = float(np.clip(w, -self.config.max_angular_w_rps, self.config.max_angular_w_rps))

        # Hardware-level S0 safety interlock: never drive forward into an obstacle < hardware_stop_dist_m
        if v_safe > 0.0:
            sectors = self.get_obstacle_sectors(depth_copy)
            if sectors["front_m"] < self.config.hardware_stop_dist_m:
                v_safe = 0.0
                self._hardware_estop_count += 1
            elif self._depth_ts > 0.0 and depth_age > self.config.sensor_stale_timeout_sec:
                # Stale depth feed -> zero forward speed for hardware safety
                v_safe = 0.0

        self._emit_twist(v_safe, w_safe)

    def emergency_stop(self) -> None:
        with self._lock:
            self._last_cmd_ts = time.monotonic()
        self._emit_twist(0.0, 0.0)

    def get_path_length(self) -> float:
        with self._lock:
            return float(self._path_length)

    @property
    def last_sent_vel(self) -> Tuple[float, float]:
        return self._last_sent_vel

    @property
    def hardware_estop_count(self) -> int:
        return self._hardware_estop_count

    @property
    def watchdog_triggers(self) -> int:
        return self._watchdog_triggers
