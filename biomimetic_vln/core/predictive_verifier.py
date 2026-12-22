"""S1 High-Frequency Predictive Verifier & Prediction Error Engine (10-20 Hz).

Compares real-time edge sensor readings against the active PredictiveSkillCommand's
ExpectedOutcome and generates WakeupEvents when:
1. High-risk PREDICTION_ERROR: sudden obstacle / clearance drops below 50% of expectation or < S0 safety threshold.
2. TOPOLOGY_CHANGE: lateral depth suddenly expands by > 1.5m (doorway / intersection detected).
3. STUCK_TIMEOUT: displacement < 0.05m over a 2.0s window while executing motion, or skill timeout reached.
4. SKILL_COMPLETED: expected target displacement, target heading, or trigger condition satisfied.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

from biomimetic_vln.core.schemas import PredictiveSkillCommand, WakeupEvent


@dataclass
class VerificationResult:
    """Output of a single 20 Hz verifier tick."""

    event: Optional[WakeupEvent] = None
    is_high_risk: bool = False
    should_emergency_stop: bool = False
    actual_displacement_m: float = 0.0
    elapsed_sec: float = 0.0


class PredictiveVerifier:
    """Real-time edge comparator implementing predictive coding error detection."""

    def __init__(
        self,
        clearance_error_ratio: float = 0.50,
        emergency_stop_distance_m: float = 0.48,
        stuck_window_sec: float = 2.0,
        stuck_min_displacement_m: float = 0.05,
        topology_depth_jump_m: float = 1.5,
        distance_reached_tolerance_m: float = 0.15,
        yaw_reached_tolerance_deg: float = 8.0,
    ) -> None:
        self.clearance_error_ratio = clearance_error_ratio
        self.emergency_stop_distance_m = emergency_stop_distance_m
        self.stuck_window_sec = stuck_window_sec
        self.stuck_min_displacement_m = stuck_min_displacement_m
        self.topology_depth_jump_m = topology_depth_jump_m
        self.distance_reached_tolerance_m = distance_reached_tolerance_m
        self.yaw_reached_tolerance_deg = yaw_reached_tolerance_deg

        self._active_command: Optional[PredictiveSkillCommand] = None
        self._start_pose: Optional[Dict[str, float]] = None
        self._start_time: float = 0.0
        self._cumulative_disp: float = 0.0
        self._prev_pose: Optional[Dict[str, float]] = None

        # Sliding windows for stuck and topology jump detection
        self._pose_window: Deque[Tuple[float, float, float]] = deque()
        self._left_clearance_window: Deque[float] = deque(maxlen=15)
        self._right_clearance_window: Deque[float] = deque(maxlen=15)
        self._topology_cooldown_until: float = 0.0

    def start_skill(
        self,
        command: PredictiveSkillCommand,
        pose: Dict[str, float],
        timestamp: float,
        initial_sectors: Optional[Dict[str, float]] = None,
    ) -> None:
        """Bind a new PredictiveSkillCommand and reset per-skill trackers."""
        self._active_command = command
        self._start_pose = dict(pose)
        self._prev_pose = dict(pose)
        self._start_time = float(timestamp)
        self._cumulative_disp = 0.0
        self._pose_window.clear()
        self._pose_window.append((float(timestamp), float(pose["x"]), float(pose["y"])))
        self._left_clearance_window.clear()
        self._right_clearance_window.clear()
        if initial_sectors:
            self._left_clearance_window.append(float(initial_sectors.get("left_m", 2.0)))
            self._right_clearance_window.append(float(initial_sectors.get("right_m", 2.0)))

    def update(
        self,
        pose: Dict[str, float],
        obstacle_sectors: Dict[str, float],
        timestamp: float,
        roi_labels: Optional[list] = None,
    ) -> VerificationResult:
        """Evaluate sensor readings against expected outcome at 10-20 Hz."""
        front_m = float(obstacle_sectors.get("front_m", 5.0))
        left_m = float(obstacle_sectors.get("left_m", 2.0))
        right_m = float(obstacle_sectors.get("right_m", 2.0))

        if self._prev_pose is not None:
            step_d = math.hypot(pose["x"] - self._prev_pose["x"], pose["y"] - self._prev_pose["y"])
            self._cumulative_disp += step_d
        self._prev_pose = dict(pose)

        # Even if no skill is bound yet, S0 reflex checks imminent front collision
        if self._active_command is None or self._start_pose is None:
            if front_m < self.emergency_stop_distance_m:
                evt = WakeupEvent(
                    reason="PREDICTION_ERROR",
                    surprise_score=0.95,
                    error_details=f"Imminent obstacle at {front_m:.2f}m without active safe skill",
                    actual_displacement_m=0.0,
                    timestamp=timestamp,
                    pose=dict(pose),
                )
                return VerificationResult(event=evt, is_high_risk=True, should_emergency_stop=True)
            return VerificationResult()

        cmd = self._active_command
        exp = cmd.expected_outcome
        elapsed = max(0.0, float(timestamp) - self._start_time)
        net_disp = math.hypot(pose["x"] - self._start_pose["x"], pose["y"] - self._start_pose["y"])
        actual_disp = max(net_disp, self._cumulative_disp)

        # Maintain sliding pose window for stuck detection
        self._pose_window.append((float(timestamp), float(pose["x"]), float(pose["y"])))
        while self._pose_window and (float(timestamp) - self._pose_window[0][0]) > self.stuck_window_sec:
            self._pose_window.popleft()

        # ------------------------------------------------------------------
        # 1. PRIORITY 1: S0 Safety Reflex & Clearance Prediction Error
        # ------------------------------------------------------------------
        is_forward_motion = cmd.skill_type in ("FOLLOW_CORRIDOR", "APPROACH_ROI")
        expected_clear = max(exp.expected_front_clearance_m, 0.25)

        if is_forward_motion and front_m < self.emergency_stop_distance_m:
            surprise = float(np.clip(0.85 + 0.15 * (1.0 - front_m / self.emergency_stop_distance_m), 0.85, 1.0))
            evt = WakeupEvent(
                reason="PREDICTION_ERROR",
                surprise_score=round(surprise, 3),
                error_details=(
                    f"Collision risk at {front_m:.2f}m (< S0 threshold {self.emergency_stop_distance_m:.2f}m), "
                    f"expected clearance {expected_clear:.2f}m"
                ),
                actual_displacement_m=round(actual_disp, 3),
                timestamp=timestamp,
                pose=dict(pose),
            )
            return VerificationResult(
                event=evt,
                is_high_risk=True,
                should_emergency_stop=True,
                actual_displacement_m=actual_disp,
                elapsed_sec=elapsed,
            )

        if is_forward_motion and front_m < (expected_clear * self.clearance_error_ratio) and front_m < 1.1:
            ratio = front_m / max(expected_clear, 1e-3)
            surprise = float(min(0.95, max(0.65, 1.0 - ratio)))
            evt = WakeupEvent(
                reason="PREDICTION_ERROR",
                surprise_score=round(surprise, 3),
                error_details=(
                    f"Front clearance dropped to {front_m:.2f}m (< 50% of expected {expected_clear:.2f}m)"
                ),
                actual_displacement_m=round(actual_disp, 3),
                timestamp=timestamp,
                pose=dict(pose),
            )
            return VerificationResult(
                event=evt,
                is_high_risk=True,
                should_emergency_stop=(front_m < self.emergency_stop_distance_m),
                actual_displacement_m=actual_disp,
                elapsed_sec=elapsed,
            )

        # ------------------------------------------------------------------
        # 2. PRIORITY 2: Skill Completion Checks
        # ------------------------------------------------------------------
        if cmd.skill_type == "STOP":
            evt = WakeupEvent(
                reason="SKILL_COMPLETED",
                surprise_score=0.20,
                error_details="STOP skill completed",
                actual_displacement_m=round(actual_disp, 3),
                timestamp=timestamp,
                pose=dict(pose),
            )
            return VerificationResult(event=evt, actual_displacement_m=actual_disp, elapsed_sec=elapsed)

        if cmd.skill_type == "TURN_TO_ANGLE":
            target_deg = float(cmd.params.get("target_yaw_deg", 0.0))
            if cmd.params.get("is_relative", 1.0) >= 0.5:
                target_yaw = self._wrap_angle(self._start_pose["yaw"] + math.radians(target_deg))
            else:
                target_yaw = self._wrap_angle(math.radians(target_deg))
            yaw_err_deg = abs(math.degrees(self._wrap_angle(target_yaw - pose["yaw"])))
            if yaw_err_deg <= self.yaw_reached_tolerance_deg:
                evt = WakeupEvent(
                    reason="SKILL_COMPLETED",
                    surprise_score=0.25,
                    error_details=f"Turn completed within {yaw_err_deg:.1f} deg of target",
                    actual_displacement_m=round(actual_disp, 3),
                    timestamp=timestamp,
                    pose=dict(pose),
                )
                return VerificationResult(event=evt, actual_displacement_m=actual_disp, elapsed_sec=elapsed)

        if cmd.skill_type == "BACKTRACK":
            target_d = max(0.25, exp.target_displacement_m)
            if actual_disp >= target_d - 0.05:
                evt = WakeupEvent(
                    reason="SKILL_COMPLETED",
                    surprise_score=0.35,
                    error_details=f"Backtrack displacement {actual_disp:.2f}m reached",
                    actual_displacement_m=round(actual_disp, 3),
                    timestamp=timestamp,
                    pose=dict(pose),
                )
                return VerificationResult(event=evt, actual_displacement_m=actual_disp, elapsed_sec=elapsed)

        # ------------------------------------------------------------------
        # 3. PRIORITY 3: Lateral Depth Surge -> TOPOLOGY_CHANGE (Doorway/Junction)
        # ------------------------------------------------------------------
        if is_forward_motion and len(self._left_clearance_window) >= 4 and timestamp >= self._topology_cooldown_until:
            base_left = float(sorted(self._left_clearance_window)[len(self._left_clearance_window) // 2])
            base_right = float(sorted(self._right_clearance_window)[len(self._right_clearance_window) // 2])
            left_jump = left_m - base_left
            right_jump = right_m - base_right
            max_jump = max(left_jump, right_jump)

            if max_jump > self.topology_depth_jump_m:
                side = "left" if left_jump >= right_jump else "right"
                self._topology_cooldown_until = timestamp + 2.5
                surprise = float(min(0.92, 0.70 + 0.08 * max_jump))
                evt = WakeupEvent(
                    reason="TOPOLOGY_CHANGE",
                    surprise_score=round(surprise, 3),
                    error_details=(
                        f"Opening/doorway detected on {side} (depth jumped +{max_jump:.2f}m "
                        f"from {base_left if side == 'left' else base_right:.2f}m to {left_m if side == 'left' else right_m:.2f}m)"
                    ),
                    actual_displacement_m=round(actual_disp, 3),
                    timestamp=timestamp,
                    pose=dict(pose),
                )
                return VerificationResult(event=evt, actual_displacement_m=actual_disp, elapsed_sec=elapsed)

        self._left_clearance_window.append(left_m)
        self._right_clearance_window.append(right_m)

        # Target distance or trigger condition reached for forward skills
        if is_forward_motion:
            if exp.trigger_condition == "TARGET_IN_VIEW" and roi_labels and any(
                "target" in lbl.lower() or "landmark" in lbl.lower() for lbl in roi_labels
            ) and actual_disp >= 0.4:
                evt = WakeupEvent(
                    reason="SKILL_COMPLETED",
                    surprise_score=0.50,
                    error_details=f"Target ROI in view after {actual_disp:.2f}m",
                    actual_displacement_m=round(actual_disp, 3),
                    timestamp=timestamp,
                    pose=dict(pose),
                )
                return VerificationResult(event=evt, actual_displacement_m=actual_disp, elapsed_sec=elapsed)

            if exp.target_displacement_m > 0.0 and actual_disp >= max(
                0.1, exp.target_displacement_m - self.distance_reached_tolerance_m
            ):
                evt = WakeupEvent(
                    reason="SKILL_COMPLETED",
                    surprise_score=0.25,
                    error_details=(
                        f"Target displacement reached ({actual_disp:.2f}m / {exp.target_displacement_m:.2f}m)"
                    ),
                    actual_displacement_m=round(actual_disp, 3),
                    timestamp=timestamp,
                    pose=dict(pose),
                )
                return VerificationResult(event=evt, actual_displacement_m=actual_disp, elapsed_sec=elapsed)

        # ------------------------------------------------------------------
        # 4. PRIORITY 4: Stuck Detection & Timeout
        # ------------------------------------------------------------------
        if is_forward_motion and len(self._pose_window) >= 4:
            t0, x0, y0 = self._pose_window[0]
            if (timestamp - t0) >= (self.stuck_window_sec - 0.12):
                window_disp = math.hypot(pose["x"] - x0, pose["y"] - y0)
                if window_disp < self.stuck_min_displacement_m:
                    evt = WakeupEvent(
                        reason="STUCK_TIMEOUT",
                        surprise_score=0.78,
                        error_details=(
                            f"Robot stalled: displacement {window_disp:.3f}m < {self.stuck_min_displacement_m}m "
                            f"over {timestamp - t0:.1f}s"
                        ),
                        actual_displacement_m=round(actual_disp, 3),
                        timestamp=timestamp,
                        pose=dict(pose),
                    )
                    return VerificationResult(
                        event=evt,
                        is_high_risk=True,
                        should_emergency_stop=True,
                        actual_displacement_m=actual_disp,
                        elapsed_sec=elapsed,
                    )

        if elapsed >= exp.timeout_sec:
            evt = WakeupEvent(
                reason="STUCK_TIMEOUT",
                surprise_score=0.68,
                error_details=f"Skill '{cmd.skill_type}' timed out after {elapsed:.1f}s (limit {exp.timeout_sec:.1f}s)",
                actual_displacement_m=round(actual_disp, 3),
                timestamp=timestamp,
                pose=dict(pose),
            )
            return VerificationResult(event=evt, actual_displacement_m=actual_disp, elapsed_sec=elapsed)

        return VerificationResult(actual_displacement_m=actual_disp, elapsed_sec=elapsed)

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi


import numpy as np  # noqa: E402
