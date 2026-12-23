"""ICML Supplementary Material Broadcast-Quality HUD Video Renderer.

Supports two modes:
  1. Default (`--mode sim_demo`): Runs live closed-loop 3D Habitat photogrammetry episodes
     (Matterport3D R2R-CE natural-language + Habitat apartment dynamic-obstacle reflex)
     comparing `Ours (Adaptive α*)` vs. `Sync Baseline` side-by-side, and renders an H.264 MP4
     with live Foveated ROI inset, top-down trajectory map, active S1 skill pill, S2 async status,
     real-time α* & μ̂ hazard telemetry, S0 reflex banner, and locomotion duty cycle %.
  2. Real-robot HUD mode (`--from-real-run <dir>`): Composites the exact same ICML HUD onto
     recorded physical TurtleBot 4 / Unitree Go2 footage from `ros2/run_real_robot.py`.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import imageio
import numpy as np
from PIL import Image

from biomimetic_vln.adapters.habitat_robot_adapter import Habitat3DRobotAdapter
from biomimetic_vln.core.adaptive_scheduler import AdaptiveLookaheadScheduler
from biomimetic_vln.core.async_orchestrator import (
    AsyncBiomimeticOrchestrator,
    SyncBaselineOrchestrator,
)
from biomimetic_vln.core.memory_manager import BiomimeticMemoryManager
from biomimetic_vln.core.predictive_verifier import PredictiveVerifier
from biomimetic_vln.models.s1_edge_controller import S1EdgeController
from biomimetic_vln.models.s2_cloud_client import S2CloudClient
from scripts.run_habitat_benchmark import make_dynamic_obstacle_hook
from scripts.run_openrouter_benchmark import MODEL_REGISTRY


# Colors in RGB (we compose in RGB for imageio-ffmpeg)
C_BG = (14, 17, 23)
C_PANEL = (24, 29, 39)
C_BORDER = (52, 62, 82)
C_TEXT = (240, 244, 250)
C_MUTED = (155, 166, 184)
C_TEAL = (20, 184, 166)
C_BLUE = (59, 130, 246)
C_RED = (239, 68, 68)
C_AMBER = (245, 158, 11)
C_GREEN = (34, 197, 94)


def _put_text(
    canvas: np.ndarray,
    text: str,
    org: Tuple[int, int],
    scale: float = 0.50,
    color: Tuple[int, int, int] = C_TEXT,
    thickness: int = 1,
) -> None:
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _decode_b64_rgb(b64_str: str, size: Tuple[int, int]) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _draw_topdown_map(
    size: Tuple[int, int],
    floor_pts: Optional[List[List[float]]],
    traj_xy: List[Tuple[float, float]],
    pose: Dict[str, float],
    goal_xy: Tuple[float, float],
    accent_color: Tuple[int, int, int],
    goal_radius_m: float = 1.5,
) -> np.ndarray:
    w, h = size
    panel = np.full((h, w, 3), C_PANEL, dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (w - 1, h - 1), C_BORDER, 1)

    xs = [p[0] for p in traj_xy] + [goal_xy[0], pose["x"]]
    ys = [p[1] for p in traj_xy] + [goal_xy[1], pose["y"]]
    if floor_pts:
        f_arr = np.asarray(floor_pts, dtype=np.float32)
        xs_all = f_arr[:, 0]
        ys_all = f_arr[:, 1]
        min_x, max_x = float(min(xs_all.min(), min(xs))) - 0.6, float(max(xs_all.max(), max(xs))) + 0.6
        min_y, max_y = float(min(ys_all.min(), min(ys))) - 0.6, float(max(ys_all.max(), max(ys))) + 0.6
    else:
        min_x, max_x = min(xs) - 2.0, max(xs) + 2.0
        min_y, max_y = min(ys) - 2.0, max(ys) + 2.0

    span = max(max_x - min_x, max_y - min_y, 3.0)
    cx_w = 0.5 * (min_x + max_x)
    cy_w = 0.5 * (min_y + max_y)
    pad = 16
    scale_px = min(w - 2 * pad, h - 2 * pad) / span

    def to_px(wx: float, wy: float) -> Tuple[int, int]:
        px = int(round(w * 0.5 + (wx - cx_w) * scale_px))
        py = int(round(h * 0.5 - (wy - cy_w) * scale_px))
        return (max(2, min(w - 3, px)), max(2, min(h - 3, py)))

    if floor_pts:
        for p in floor_pts[::3]:
            px, py = to_px(p[0], p[1])
            panel[py - 1 : py + 2, px - 1 : px + 2] = (54, 62, 76)

    # Goal circle
    gx, gy = to_px(goal_xy[0], goal_xy[1])
    r_px = max(6, int(round(goal_radius_m * scale_px)))
    cv2.circle(panel, (gx, gy), r_px, (35, 95, 72), 1, cv2.LINE_AA)
    cv2.circle(panel, (gx, gy), 5, C_GREEN, -1, cv2.LINE_AA)

    # Start marker
    if traj_xy:
        sx, sy = to_px(traj_xy[0][0], traj_xy[0][1])
        cv2.circle(panel, (sx, sy), 4, C_AMBER, -1, cv2.LINE_AA)

    # Trajectory polyline
    if len(traj_xy) >= 2:
        pts_px = np.array([to_px(x, y) for x, y in traj_xy], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(panel, [pts_px], isClosed=False, color=accent_color, thickness=2, lineType=cv2.LINE_AA)

    # Current robot arrow
    rx, ry = to_px(pose["x"], pose["y"])
    hx = int(round(rx + 12 * math.cos(pose["yaw"])))
    hy = int(round(ry - 12 * math.sin(pose["yaw"])))
    cv2.circle(panel, (rx, ry), 5, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.arrowedLine(panel, (rx, ry), (hx, hy), accent_color, 2, cv2.LINE_AA, tipLength=0.45)

    _put_text(panel, "Top-Down Map", (8, 16), 0.42, C_MUTED, 1)
    return panel


def compose_side_by_side_frame(
    left_frame: Dict[str, Any],
    right_frame: Dict[str, Any],
    title: str,
    instruction: str,
    floor_pts: Optional[List[List[float]]],
    goal_xy: Tuple[float, float],
    goal_radius_m: float,
    left_traj: List[Tuple[float, float]],
    right_traj: List[Tuple[float, float]],
) -> np.ndarray:
    """Compose a 1280x720 broadcast-grade HUD frame comparing Ours (left) vs Sync Baseline (right)."""
    W, H = 1280, 720
    canvas = np.full((H, W, 3), C_BG, dtype=np.uint8)

    # Header bar
    cv2.rectangle(canvas, (0, 0), (W, 74), C_PANEL, -1)
    cv2.line(canvas, (0, 74), (W, 74), C_BORDER, 1)
    _put_text(canvas, title, (20, 30), 0.68, C_TEXT, 2)
    instr_short = instruction if len(instruction) <= 110 else instruction[:107] + "..."
    _put_text(canvas, f"Instruction: \"{instr_short}\"", (20, 58), 0.48, C_MUTED, 1)

    panels = [
        ("OURS: Biomimetic S2-S1-S0 + Adaptive alpha*", left_frame, left_traj, C_TEAL, 16, True),
        ("SYNC BASELINE: Stop-and-Think Full-Img", right_frame, right_traj, C_RED, 648, False),
    ]

    for label, st, traj, accent, x0, is_ours in panels:
        pw = 616
        # Panel title strip
        cv2.rectangle(canvas, (x0, 86), (x0 + pw, 120), C_PANEL, -1)
        cv2.rectangle(canvas, (x0, 86), (x0 + 6, 120), accent, -1)
        _put_text(canvas, label, (x0 + 16, 109), 0.56, C_TEXT, 2)

        # RGB camera feed (420x315)
        rgb = cv2.resize(st["rgb"], (420, 315), interpolation=cv2.INTER_AREA)
        y_cam = 128
        canvas[y_cam : y_cam + 315, x0 : x0 + 420] = rgb
        cv2.rectangle(canvas, (x0, y_cam), (x0 + 420, y_cam + 315), accent, 2)

        # Live status pill over camera
        if st.get("s0_halted"):
            cv2.rectangle(canvas, (x0 + 10, y_cam + 10), (x0 + 365, y_cam + 44), C_RED, -1)
            _put_text(canvas, "S0 EMERGENCY REFLEX (<50ms) — PREEMPTING S2", (x0 + 18, y_cam + 32), 0.45, C_TEXT, 1)
        elif st.get("s2_busy") and not is_ours:
            cv2.rectangle(canvas, (x0 + 10, y_cam + 10), (x0 + 335, y_cam + 44), C_RED, -1)
            _put_text(canvas, "FROZEN: STOPPED WAITING FOR CLOUD VLM", (x0 + 18, y_cam + 32), 0.46, C_TEXT, 1)
        elif st.get("s2_busy") and is_ours:
            cv2.rectangle(canvas, (x0 + 10, y_cam + 10), (x0 + 335, y_cam + 44), C_BLUE, -1)
            _put_text(canvas, "S2 ASYNC LOOKAHEAD RUNNING (S1 MOVING!)", (x0 + 18, y_cam + 32), 0.45, C_TEXT, 1)
        elif st.get("done_status"):
            col_done = C_GREEN if "SUCCESS" in st["done_status"] else C_AMBER
            cv2.rectangle(canvas, (x0 + 10, y_cam + 10), (x0 + 270, y_cam + 44), col_done, -1)
            _put_text(canvas, st["done_status"], (x0 + 18, y_cam + 32), 0.50, (12, 16, 22), 2)

        # Right side of camera: Top-Down Map (188x188) + Foveated Inset / Info (188x120)
        mx0 = x0 + 428
        td = _draw_topdown_map((188, 188), floor_pts, traj, st["pose"], goal_xy, accent, goal_radius_m)
        canvas[y_cam : y_cam + 188, mx0 : mx0 + 188] = td

        # Foveated inset box below map
        fy0 = y_cam + 195
        cv2.rectangle(canvas, (mx0, fy0), (mx0 + 188, fy0 + 120), C_PANEL, -1)
        cv2.rectangle(canvas, (mx0, fy0), (mx0 + 188, fy0 + 120), C_BORDER, 1)
        if is_ours and st.get("obs") is not None:
            _put_text(canvas, "Foveated Input (Periph+ROI)", (mx0 + 6, fy0 + 15), 0.36, C_TEAL, 1)
            try:
                obs = st["obs"]
                per = _decode_b64_rgb(obs.peripheral_b64, (56, 56))
                canvas[fy0 + 24 : fy0 + 80, mx0 + 6 : mx0 + 62] = per
                for ci, crop in enumerate(obs.fovea_crops[:2]):
                    cr = _decode_b64_rgb(crop.image_b64, (56, 56))
                    cx_i = mx0 + 66 + ci * 60
                    canvas[fy0 + 24 : fy0 + 80, cx_i : cx_i + 56] = cr
                _put_text(canvas, "112p    ROI-1    ROI-2", (mx0 + 8, fy0 + 98), 0.36, C_MUTED, 1)
            except Exception:  # noqa: BLE001
                pass
        else:
            _put_text(canvas, "Full-Res History Buffer", (mx0 + 10, fy0 + 18), 0.38, C_RED, 1)
            _put_text(canvas, "4x Full Frames / Call", (mx0 + 10, fy0 + 46), 0.40, C_MUTED, 1)
            _put_text(canvas, "No Predictive Async", (mx0 + 10, fy0 + 72), 0.40, C_MUTED, 1)
            _put_text(canvas, "No S0 Reflex Guard", (mx0 + 10, fy0 + 98), 0.40, C_MUTED, 1)

        # Bottom Telemetry Deck (616x248)
        ty0 = 452
        cv2.rectangle(canvas, (x0, ty0), (x0 + pw, 704), C_PANEL, -1)
        cv2.rectangle(canvas, (x0, ty0), (x0 + pw, 704), C_BORDER, 1)

        sim_t = float(st["sim_time"])
        mov_t = float(st["moving_time"])
        duty = 100.0 * mov_t / max(sim_t, 1e-5)
        dist_g = st.get("dist_goal")
        dist_str = f"{dist_g:.2f} m" if dist_g is not None else "N/A"
        sec = st.get("sectors", {})

        _put_text(canvas, f"Active Skill: {st.get('skill_type', 'INIT')}", (x0 + 14, ty0 + 28), 0.54, accent, 2)
        _put_text(canvas, f"Sim Clock: {sim_t:5.1f} s   |   Dist to Goal: {dist_str}", (x0 + 14, ty0 + 58), 0.48, C_TEXT, 1)
        _put_text(
            canvas,
            f"S2 Calls: {int(st['s2_calls']):2d}   |   Cum. Tokens: {int(st['total_tokens']):6,d}   |   Vel: v={st['v']:.2f} m/s",
            (x0 + 14, ty0 + 88),
            0.46,
            C_TEXT,
            1,
        )
        _put_text(
            canvas,
            f"Clearances (m): Front={sec.get('front_m', 0.0):.2f}  Left={sec.get('left_m', 0.0):.2f}  Right={sec.get('right_m', 0.0):.2f}",
            (x0 + 14, ty0 + 116),
            0.45,
            C_MUTED,
            1,
        )

        # Duty cycle progress bar
        _put_text(canvas, f"Active Locomotion Duty Cycle: {duty:5.1f}%", (x0 + 14, ty0 + 148), 0.48, C_TEXT, 1)
        bx0, by0, bw, bh = x0 + 14, ty0 + 158, 588, 18
        cv2.rectangle(canvas, (bx0, by0), (bx0 + bw, by0 + bh), (42, 48, 60), -1)
        fill_w = int(round(bw * min(1.0, max(0.0, duty / 100.0))))
        cv2.rectangle(canvas, (bx0, by0), (bx0 + fill_w, by0 + bh), accent, -1)

        if is_ours:
            _put_text(
                canvas,
                f"Risk-Aware Scheduler (Thm 1-2): alpha*={st.get('alpha', 0.45):.2f} | Hazard mu={st.get('mu_hat', 0.08):.3f}/s",
                (x0 + 14, ty0 + 206),
                0.42,
                C_TEAL,
                1,
            )
        else:
            _put_text(
                canvas,
                "Sync Stop-and-Think: alpha=1.00 (No Lookahead; Freezes Each Call)",
                (x0 + 14, ty0 + 206),
                0.42,
                C_AMBER,
                1,
            )
        ps = str(st.get("progress_summary", ""))[:68]
        _put_text(canvas, f"S2 Memory: {ps}", (x0 + 14, ty0 + 234), 0.39, C_MUTED, 1)

    return canvas


def make_title_card(title: str, subtitle: str, bullets: List[str], n_frames: int = 36) -> List[np.ndarray]:
    frame = np.full((720, 1280, 3), C_BG, dtype=np.uint8)
    cv2.rectangle(frame, (80, 140), (1200, 580), C_PANEL, -1)
    cv2.rectangle(frame, (80, 140), (88, 580), C_TEAL, -1)
    _put_text(frame, title, (120, 220), 1.05, C_TEXT, 2)
    _put_text(frame, subtitle, (120, 270), 0.62, C_TEAL, 1)
    for i, b in enumerate(bullets):
        _put_text(frame, f"- {b}", (130, 340 + i * 48), 0.56, C_MUTED, 1)
    return [frame] * n_frames


async def record_sim_episode(
    ep: Dict[str, Any],
    floor_samples: Optional[List[List[float]]],
    mode: str,
    model_id: str,
    api_key: str,
    is_r2rce: bool,
    inject_obstacle: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    spec = MODEL_REGISTRY[model_id]
    goal_radius = float(ep.get("goal_radius_m", 3.0)) if is_r2rce else 1.5
    robot = Habitat3DRobotAdapter(
        glb_path=ep["glb_path"],
        floor_y=float(ep["floor_y"]),
        start_pose=ep["start_pose"],
        goal_xy=tuple(ep["goal_xy"]),
        waypoints_2d=ep.get("waypoints_2d", []),
        floor_samples_2d=floor_samples,
        width=640,
        height=480,
    )
    client = S2CloudClient(
        backend="openai_compatible",
        api_base_url="https://openrouter.ai/api/v1",
        model_name=spec.openrouter_id,
        api_key=api_key,
        timeout_sec=45.0,
        temperature=0.1,
        max_tokens=spec.max_tokens,
        reasoning_effort=spec.reasoning_effort,
        vision_only_mode=(not is_r2rce),
        vlnce_language_only=is_r2rce,
        use_json_response_format=spec.use_json_format,
        input_price_per_m=spec.input_price_per_m,
        output_price_per_m=spec.output_price_per_m,
        max_budget_usd=1.0,
    )

    frames: List[Dict[str, Any]] = []
    tick_i = [0]

    def on_state(st: Dict[str, Any]) -> None:
        tick_i[0] += 1
        # Sample at ~4 Hz (every 5th tick at 20 Hz, or every wait sample)
        if st.get("skill_type") == "STOPPED (VLM WAIT)" or tick_i[0] % 5 == 1:
            rgb, _ = robot.get_rgbd()
            row = dict(st)
            row["rgb"] = rgb.copy()
            frames.append(row)

    ep_hook = dict(ep)
    ep_hook["inject_dynamic_obstacle"] = True
    hook = make_dynamic_obstacle_hook(ep_hook, inject_after_dist_m=1.6)[0] if inject_obstacle else None
    goal_hint_fn = None if is_r2rce else (lambda p: robot.get_coarse_goal_hint(p))
    geod = float(ep.get("geodesic_optimal_m", ep.get("geodesic_distance_m", 6.0)))

    if mode == "baseline":
        orch = SyncBaselineOrchestrator(
            robot=robot,
            s2_client=client,
            controller=S1EdgeController(default_linear_speed=0.55),
            control_hz=20.0,
            history_frames=4,
            image_resize=(480, 360),
            goal_success_radius_m=goal_radius,
            auto_stop_on_goal=(not is_r2rce),
        )
        m = await orch.run_episode(
            instruction=ep["instruction"],
            scene_name=ep["scene_name"],
            episode_id=ep["episode_id"],
            max_steps=16,
            geodesic_optimal_m=geod,
            goal_hint_fn=goal_hint_fn,
            tick_hook=hook,
            state_callback=on_state,
        )
    else:
        orch = AsyncBiomimeticOrchestrator(
            robot=robot,
            s2_client=client,
            memory=BiomimeticMemoryManager(),
            verifier=PredictiveVerifier(emergency_stop_distance_m=0.45),
            controller=S1EdgeController(default_linear_speed=0.55, emergency_stop_distance_m=0.45),
            control_hz=20.0,
            goal_success_radius_m=goal_radius,
            auto_stop_on_goal=(not is_r2rce),
            lookahead_mode="adaptive",
            scheduler=AdaptiveLookaheadScheduler(),
        )
        m = await orch.run_episode(
            instruction=ep["instruction"],
            scene_name=ep["scene_name"],
            episode_id=ep["episode_id"],
            max_sim_time_sec=50.0,
            max_s2_calls=14,
            geodesic_optimal_m=geod,
            goal_hint_fn=goal_hint_fn,
            tick_hook=hook,
            real_time_sleep=True,
            state_callback=on_state,
        )

    done_label = f"SUCCESS (SPL={m.spl:.2f})" if m.success else f"ENDED (NE={m.distance_to_goal_m:.2f}m)"
    if frames:
        frames[-1]["done_status"] = done_label
    return frames, m.model_dump()


def render_real_robot_hud(run_dir: str, output_mp4: str, third_person_video: Optional[str] = None) -> None:
    """Composite ICML HUD onto real-robot footage recorded by `ros2/run_real_robot.py`."""
    with open(os.path.join(run_dir, "telemetry_10hz.json"), "r", encoding="utf-8") as f:
        telemetry = json.load(f)
    with open(os.path.join(run_dir, "episode_metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)

    tp_cap = cv2.VideoCapture(third_person_video) if (third_person_video and os.path.exists(third_person_video)) else None
    os.makedirs(os.path.dirname(output_mp4) or ".", exist_ok=True)
    writer = imageio.get_writer(output_mp4, fps=10, codec="libx264", quality=8)
    traj: List[Tuple[float, float]] = []

    for row in telemetry:
        fpath = os.path.join(run_dir, "frames", row["frame_file"])
        if not os.path.exists(fpath):
            continue
        rgb = np.asarray(Image.open(fpath).convert("RGB"))
        pose = row["pose"]
        traj.append((pose["x"], pose["y"]))

        canvas = np.full((720, 1280, 3), C_BG, dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (1280, 68), C_PANEL, -1)
        _put_text(canvas, "Real-Robot ROS 2 Deployment — Biomimetic S2-S1-S0 + Adaptive alpha*", (20, 32), 0.68, C_TEXT, 2)
        _put_text(canvas, f"Instruction: {metrics.get('instruction', '')[:105]}", (20, 56), 0.46, C_MUTED, 1)

        if tp_cap is not None:
            ok, tp_bgr = tp_cap.read()
            if ok:
                tp_rgb = cv2.cvtColor(cv2.resize(tp_bgr, (610, 458)), cv2.COLOR_BGR2RGB)
                canvas[82:540, 16:626] = tp_rgb
                _put_text(canvas, "Third-Person Real-World View", (26, 108), 0.55, C_TEAL, 2)
        else:
            td = _draw_topdown_map((610, 458), None, traj, pose, (pose["x"], pose["y"]), C_TEAL, 0.5)
            canvas[82:540, 16:626] = td

        cam_r = cv2.resize(rgb, (610, 458))
        canvas[82:540, 654:1264] = cam_r
        _put_text(canvas, "Onboard Robot RGB-D View", (664, 108), 0.55, C_TEAL, 2)

        # Bottom HUD strip
        cv2.rectangle(canvas, (16, 554), (1264, 704), C_PANEL, -1)
        duty = 100.0 * row["moving_time"] / max(row["sim_time"], 1e-5)
        _put_text(
            canvas,
            f"Skill: {row['skill_type']}  |  alpha*={row.get('alpha', 0.45):.2f}  |  mu_hat={row.get('mu_hat', 0.08):.3f}/s  |  Duty={duty:.1f}%",
            (32, 600),
            0.58,
            C_TEAL,
            2,
        )
        _put_text(
            canvas,
            f"Time: {row['sim_time']:.1f}s  |  S2 Calls: {row['s2_calls']}  |  v={row['v']:.2f} m/s  |  S2 Async Busy: {row['s2_busy']}",
            (32, 648),
            0.52,
            C_TEXT,
            1,
        )
        writer.append_data(canvas)

    writer.close()
    if tp_cap is not None:
        tp_cap.release()
    print(f"Saved real-robot HUD video -> {output_mp4}", flush=True)


async def run_sim_demo(output_mp4: str, model_id: str) -> None:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")

    # Segment 1: Habitat Apartment_1 with live 3D dynamic obstacle injection (demonstrates <50ms S0 reflex!)
    with open("results/habitat_episodes.json", "r", encoding="utf-8") as f:
        hab_data = json.load(f)
    ep_hab = hab_data["episodes"][0]  # apartment_1_ep01
    floor_hab = hab_data.get("scenes", {}).get(ep_hab["scene_name"], {}).get("floor_samples_2d")

    # Segment 2: Official Matterport3D R2R-CE Pure Natural-Language Navigation (17DRP5sb8fy)
    with open("results/mp3d_17DRP5sb8fy_r2rce_episodes.json", "r", encoding="utf-8") as f:
        r2r_data = json.load(f)
    # Pick a clean representative R2R-CE episode
    ep_r2r = r2r_data["episodes"][0]
    floor_r2r = r2r_data.get("floor_samples_2d")

    segments = [
        (
            "Segment 1: Dynamic 3D Obstacle Reflex & Continuous Async Lookahead (Habitat Apartment_1)",
            ep_hab,
            floor_hab,
            False,
            True,
        ),
        (
            "Segment 2: Zero-Shot Pure Natural-Language R2R-CE (Matterport3D 17DRP5sb8fy, No Compass/GPS)",
            ep_r2r,
            floor_r2r,
            True,
            False,
        ),
    ]

    os.makedirs(os.path.dirname(output_mp4) or ".", exist_ok=True)
    fps = 12
    writer = imageio.get_writer(output_mp4, fps=fps, codec="libx264", quality=7)

    # Opening Title Card
    for fr in make_title_card(
        "Foveate, Predict, and Schedule (ICML Supplementary Video)",
        f"Live Closed-Loop 3D Photogrammetry Demo | Live Cloud VLM: {MODEL_REGISTRY[model_id].openrouter_id}",
        [
            "Left: Ours — Biomimetic S2-S1-S0 with Risk-Aware Adaptive Lookahead (alpha*, Theorems 1-2)",
            "Right: Sync Stop-and-Think Baseline (freezes robot during every cloud VLM call)",
            "Segment 1: Real 3D Dynamic Obstacle Injection (<50ms S0 Reflex + S2 Preemption)",
            "Segment 2: Official Matterport3D R2R-CE Pure Natural-Language Navigation (Zero Compass/GPS)",
        ],
        n_frames=fps * 4,
    ):
        writer.append_data(fr)

    for seg_title, ep, floor_pts, is_r2r, inject_obs in segments:
        print(f"[VIDEO] Recording {seg_title} ({ep['episode_id']})...", flush=True)
        ours_frames, ours_m = await record_sim_episode(ep, floor_pts, "ours", model_id, api_key, is_r2r, inject_obs)
        base_frames, base_m = await record_sim_episode(ep, floor_pts, "baseline", model_id, api_key, is_r2r, inject_obs)
        print(
            f"  Recorded Ours ({len(ours_frames)} frames, SR={ours_m['success']}, calls={ours_m['s2_api_calls']}) "
            f"vs Baseline ({len(base_frames)} frames, SR={base_m['success']}, calls={base_m['s2_api_calls']})",
            flush=True,
        )

        # Hold on last frame for 2s at segment end
        n_steps = max(len(ours_frames), len(base_frames))
        l_traj: List[Tuple[float, float]] = []
        r_traj: List[Tuple[float, float]] = []
        goal_xy = tuple(ep["goal_xy"])
        g_rad = float(ep.get("goal_radius_m", 3.0)) if is_r2r else 1.5

        for idx in range(n_steps):
            lf = ours_frames[min(idx, len(ours_frames) - 1)]
            rf = base_frames[min(idx, len(base_frames) - 1)]
            if idx < len(ours_frames):
                l_traj.append((lf["pose"]["x"], lf["pose"]["y"]))
            if idx < len(base_frames):
                r_traj.append((rf["pose"]["x"], rf["pose"]["y"]))
            comp = compose_side_by_side_frame(
                lf, rf, seg_title, ep["instruction"], floor_pts, goal_xy, g_rad, l_traj, r_traj
            )
            # Write each 4Hz sample 3 times at 12fps -> smooth ~1x real-time playback
            for _ in range(3):
                writer.append_data(comp)

        # Freeze final comparison card for 2.5s
        for _ in range(int(fps * 2.5)):
            writer.append_data(comp)

    writer.close()
    sz_mb = os.path.getsize(output_mp4) / (1024 * 1024)
    print(f"=== ICML Supplementary Video saved -> {output_mp4} ({sz_mb:.2f} MB) ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="ICML Supplementary Material Video Renderer")
    parser.add_argument("--from-real-run", default=None, help="Directory recorded by ros2/run_real_robot.py")
    parser.add_argument("--third-person-video", default=None, help="Optional third-person MP4 clip")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--output", default="media/biomimetic_vln_supp_demo.mp4")
    args = parser.parse_args()

    if args.from_real_run:
        render_real_robot_hud(args.from_real_run, args.output, args.third_person_video)
    else:
        asyncio.run(run_sim_demo(args.output, args.model))


if __name__ == "__main__":
    main()
