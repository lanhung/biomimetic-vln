"""S1 Edge Skill Controller & S0 Reflexive Safety Layer (20 Hz).

Executes high-level conditional skill primitives from S2 in local closed loop:
- FOLLOW_CORRIDOR: proportional wall centering + smooth obstacle deceleration
- TURN_TO_ANGLE: closed-loop heading regulation
- APPROACH_ROI: visual-depth steering toward target bearing
- BACKTRACK: controlled reverse retreat
- STOP: zero velocity hold

When S2 is busy inferring in the background, S1 maintains smooth safe cruise
(never halting unnecessarily in open corridors) unless S0 triggers an immediate
reflex stop + optional micro-backtrack on imminent collision risk.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

from biomimetic_vln.core.schemas import PredictiveSkillCommand


class S1EdgeController:
    """High-frequency local reactive skill executor with S0 safety reflex."""

    def __init__(
        self,
        default_linear_speed: float = 0.45,
        caution_linear_speed: float = 0.22,
        max_angular_speed: float = 1.2,
        corridor_kp: float = 0.55,
        turn_kp: float = 1.8,
        emergency_stop_distance_m: float = 0.48,
        caution_distance_m: float = 0.90,
    ) -> None:
        self.default_linear_speed = default_linear_speed
        self.caution_linear_speed = caution_linear_speed
        self.max_angular_speed = max_angular_speed
        self.corridor_kp = corridor_kp
        self.turn_kp = turn_kp
        self.emergency_stop_distance_m = emergency_stop_distance_m
        self.caution_distance_m = caution_distance_m

        self._skill_start_yaw: float = 0.0

    def bind_skill_start(self, pose: Dict[str, float]) -> None:
        self._skill_start_yaw = float(pose.get("yaw", 0.0))

    def compute_control(
        self,
        command: Optional[PredictiveSkillCommand],
        pose: Dict[str, float],
        obstacle_sectors: Dict[str, float],
        s2_thinking: bool = False,
        s0_halted: bool = False,
    ) -> Tuple[float, float]:
        """Return (v, w) control command for a single 20 Hz tick."""
        front_m = float(obstacle_sectors.get("front_m", 5.0))
        left_m = float(obstacle_sectors.get("left_m", 2.0))
        right_m = float(obstacle_sectors.get("right_m", 2.0))

        # S0 hard safety lock
        if s0_halted:
            return 0.0, 0.0

        if command is None:
            # Initial boot before first S2 command: stay stationary safely
            return 0.0, 0.0

        skill = command.skill_type
        params = command.params

        if skill == "STOP":
            return 0.0, 0.0

        if skill == "BACKTRACK":
            speed = abs(float(params.get("speed", 0.22)))
            turn_bias = float(params.get("angular_vel", 0.0))
            return -min(speed, 0.35), float(max(-0.8, min(0.8, turn_bias)))

        if skill == "TURN_TO_ANGLE":
            target_deg = float(params.get("target_yaw_deg", 0.0))
            if params.get("is_relative", 1.0) >= 0.5:
                target_yaw = self._wrap_angle(self._skill_start_yaw + math.radians(target_deg))
            else:
                target_yaw = self._wrap_angle(math.radians(target_deg))
            err = self._wrap_angle(target_yaw - float(pose.get("yaw", 0.0)))
            w = max(-self.max_angular_speed, min(self.max_angular_speed, self.turn_kp * err))
            # Small minimum angular speed to avoid stalling near target
            if abs(err) > math.radians(4.0) and abs(w) < 0.25:
                w = math.copysign(0.25, err)
            return 0.0, float(w)

        # Forward skills: FOLLOW_CORRIDOR or APPROACH_ROI
        # S0 Reflex override: never drive forward into an imminent obstacle
        if front_m < self.emergency_stop_distance_m:
            return 0.0, 0.0

        base_speed = float(params.get("speed", self.default_linear_speed))
        base_speed = max(0.10, min(0.75, base_speed))

        # Smooth deceleration near obstacles or while awaiting S2 after subgoal
        if front_m < self.caution_distance_m:
            scale = max(0.25, (front_m - self.emergency_stop_distance_m) / max(self.caution_distance_m - self.emergency_stop_distance_m, 0.1))
            v = base_speed * scale
        elif s2_thinking:
            # Keep moving smoothly without stalling, slightly cautious if clearance is moderate
            v = min(base_speed, self.default_linear_speed if front_m > 1.8 else self.caution_linear_speed)
        else:
            v = base_speed

        if skill == "FOLLOW_CORRIDOR":
            # Closed-loop heading tracking toward S2's commanded bearing + gentle wall repulsion
            bias_deg = float(params.get("heading_bias_deg", params.get("target_yaw_deg", 0.0)))
            target_yaw = self._wrap_angle(self._skill_start_yaw + math.radians(bias_deg))
            heading_err = self._wrap_angle(target_yaw - float(pose.get("yaw", 0.0)))
            heading_w = 1.2 * heading_err

            # Subtle corridor centering only when no explicit bearing bias is given
            l_eff = min(left_m, 2.2)
            r_eff = min(right_m, 2.2)
            centering_w = (self.corridor_kp * 0.35 * (l_eff - r_eff)) if abs(bias_deg) < 5.0 else 0.0

            # Repulsive push away from very close lateral walls (< 0.55m)
            repulse_w = 0.0
            if left_m < 0.55:
                repulse_w -= 0.9 * (0.55 - left_m)
            if right_m < 0.55:
                repulse_w += 0.9 * (0.55 - right_m)
            w = max(-self.max_angular_speed, min(self.max_angular_speed, heading_w + centering_w + repulse_w))
            return float(v), float(w)

        if skill == "APPROACH_ROI":
            bearing_deg = float(params.get("roi_bearing_deg", params.get("target_yaw_deg", 0.0)))
            target_yaw = self._wrap_angle(self._skill_start_yaw + math.radians(bearing_deg))
            heading_err = self._wrap_angle(target_yaw - float(pose.get("yaw", 0.0)))
            w = 1.4 * heading_err
            if left_m < 0.50:
                w -= 0.7 * (0.50 - left_m)
            if right_m < 0.50:
                w += 0.7 * (0.50 - right_m)
            w = max(-self.max_angular_speed, min(self.max_angular_speed, w))
            return float(v), float(w)

        return 0.0, 0.0

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi
