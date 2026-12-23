"""Turnkey Real-Robot ROS 2 Deployment Entrypoint (TurtleBot 4 / Unitree Go2).

Runs `AsyncBiomimeticOrchestrator` with Risk-Aware Adaptive Lookahead (alpha*) and S0 hardware
safety interlocks on a live ROS 2 Humble/Jazzy robot, while saving a synchronized telemetry log
(JSON) + optional camera frames for ICML Supplementary Material HUD video rendering.

Example usage on TurtleBot 4 / Jetson Orin / Unitree Go2:
  source /opt/ros/humble/setup.bash
  export OPENROUTER_API_KEY="sk-or-..."
  python ros2/run_real_robot.py \
      --config ros2/params_turtlebot4.yaml \
      --instruction "Exit the lab doorway, turn left down the hallway, and stop near the green chair." \
      --record-dir runs/real_robot_demo_01
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import time
from typing import Any, Dict, List

import yaml
from PIL import Image

from biomimetic_vln.adapters.ros2_robot_adapter import ROS2RobotAdapter, ROS2RobotConfig
from biomimetic_vln.core.adaptive_scheduler import AdaptiveLookaheadScheduler
from biomimetic_vln.core.async_orchestrator import AsyncBiomimeticOrchestrator
from biomimetic_vln.core.memory_manager import BiomimeticMemoryManager
from biomimetic_vln.core.predictive_verifier import PredictiveVerifier
from biomimetic_vln.models.s1_edge_controller import S1EdgeController
from biomimetic_vln.models.s2_cloud_client import S2CloudClient


async def run_real_robot_episode(args: argparse.Namespace) -> None:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    api_key = os.environ.get("OPENROUTER_API_KEY", os.environ.get("OPENAI_API_KEY", "")).strip()
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY (or OPENAI_API_KEY) before launching real-robot navigation.")

    r_cfg = cfg["ros2"]
    s_cfg = cfg["safety"]
    o_cfg = cfg["orchestrator"]
    c_cfg = cfg["s2_cloud"]

    robot_cfg = ROS2RobotConfig(
        node_name=r_cfg["node_name"],
        rgb_topic=r_cfg["rgb_topic"],
        depth_topic=r_cfg["depth_topic"],
        odom_topic=r_cfg["odom_topic"],
        cmd_vel_topic=r_cfg["cmd_vel_topic"],
        deadman_topic=r_cfg.get("deadman_topic"),
        require_deadman=bool(r_cfg.get("require_deadman", False)),
        max_linear_v_mps=float(s_cfg["max_linear_v_mps"]),
        max_reverse_v_mps=float(s_cfg["max_reverse_v_mps"]),
        max_angular_w_rps=float(s_cfg["max_angular_w_rps"]),
        hardware_stop_dist_m=float(s_cfg["hardware_stop_dist_m"]),
        watchdog_timeout_sec=float(s_cfg["watchdog_timeout_sec"]),
        sensor_stale_timeout_sec=float(s_cfg["sensor_stale_timeout_sec"]),
        depth_scale_16uc1=float(r_cfg.get("depth_scale_16uc1", 0.001)),
        camera_hfov_deg=float(r_cfg.get("camera_hfov_deg", 87.0)),
    )

    robot = ROS2RobotAdapter(config=robot_cfg, start_ros_node=True)

    def _sig_handler(*_a: Any) -> None:
        print("\n[SAFETY] Interrupt received -> issuing immediate emergency_stop().", flush=True)
        robot.emergency_stop()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    try:
        print(f"[ROS2] Waiting for RGB ({robot_cfg.rgb_topic}), Depth ({robot_cfg.depth_topic}), and Odom ({robot_cfg.odom_topic})...", flush=True)
        if not robot.wait_for_sensors(timeout_sec=15.0):
            raise TimeoutError("Timed out waiting for live ROS 2 camera/odom topics. Check `ros2 topic list`.")
        print("[ROS2] Live sensors locked. Starting Biomimetic S2-S1-S0 closed-loop navigation...", flush=True)

        client = S2CloudClient(
            backend="openai_compatible",
            api_base_url=args.api_base or c_cfg["api_base_url"],
            model_name=args.model or c_cfg["model_name"],
            api_key=api_key,
            reasoning_effort=c_cfg.get("reasoning_effort", "none"),
            max_tokens=int(c_cfg.get("max_tokens", 240)),
            vlnce_language_only=True,
            max_budget_usd=float(c_cfg.get("max_budget_usd", 1.0)),
        )

        orch = AsyncBiomimeticOrchestrator(
            robot=robot,
            s2_client=client,
            memory=BiomimeticMemoryManager(),
            verifier=PredictiveVerifier(emergency_stop_distance_m=float(o_cfg["emergency_stop_distance_m"])),
            controller=S1EdgeController(
                default_linear_speed=float(o_cfg["default_linear_speed"]),
                emergency_stop_distance_m=float(o_cfg["emergency_stop_distance_m"]),
            ),
            control_hz=float(o_cfg["control_hz"]),
            auto_stop_on_goal=False,
            lookahead_mode=args.lookahead_mode or o_cfg.get("lookahead_mode", "adaptive"),
            scheduler=AdaptiveLookaheadScheduler(),
        )

        telemetry: List[Dict[str, Any]] = []
        frames_dir = os.path.join(args.record_dir, "frames") if args.record_dir else None
        if frames_dir:
            os.makedirs(frames_dir, exist_ok=True)
        tick_counter = [0]

        def on_tick(state: Dict[str, Any]) -> None:
            tick_counter[0] += 1
            if tick_counter[0] % 2 == 0:  # Record telemetry & frames at 10 Hz
                row = {k: v for k, v in state.items() if k != "obs"}
                row["wall_ts"] = time.time()
                if frames_dir:
                    rgb, _ = robot.get_rgbd()
                    fname = f"frame_{len(telemetry):05d}.jpg"
                    Image.fromarray(rgb).save(os.path.join(frames_dir, fname), quality=85)
                    row["frame_file"] = fname
                telemetry.append(row)

        metrics = await orch.run_episode(
            instruction=args.instruction,
            scene_name=cfg.get("robot_profile", "real_robot"),
            episode_id=f"real_{int(time.time())}",
            max_sim_time_sec=float(args.max_time or o_cfg["max_sim_time_sec"]),
            max_s2_calls=int(o_cfg["max_s2_calls"]),
            real_time_sleep=True,
            state_callback=on_tick,
        )

        print(
            f"[DONE] S2 calls={metrics.s2_api_calls} | Wall={metrics.total_wall_time_sec:.1f}s | "
            f"Duty={100.0*metrics.moving_time_sec/max(metrics.total_sim_time_sec,1e-6):.1f}% | "
            f"S0 e-stops={metrics.emergency_stops} | HW interlocks={robot.hardware_estop_count} | "
            f"Cost=${metrics.total_cost_usd:.4f}",
            flush=True,
        )
        if args.record_dir:
            os.makedirs(args.record_dir, exist_ok=True)
            with open(os.path.join(args.record_dir, "episode_metrics.json"), "w", encoding="utf-8") as f:
                json.dump(metrics.model_dump(), f, indent=2)
            with open(os.path.join(args.record_dir, "telemetry_10hz.json"), "w", encoding="utf-8") as f:
                json.dump(telemetry, f)
            print(f"[SAVED] Real-robot logs & frames saved to {args.record_dir}", flush=True)
    finally:
        robot.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Biomimetic-VLN on a live ROS 2 robot")
    parser.add_argument("--config", default="ros2/params_turtlebot4.yaml")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--lookahead-mode", choices=["adaptive", "fixed", "none"], default=None)
    parser.add_argument("--max-time", type=float, default=None)
    parser.add_argument("--record-dir", default="runs/real_robot_demo")
    args = parser.parse_args()
    asyncio.run(run_real_robot_episode(args))


if __name__ == "__main__":
    main()
