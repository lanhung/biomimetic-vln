"""Strongly-typed Pydantic data contracts for the S2-S1-S0 Biomimetic VLN architecture.

Strictly follows the engineering handoff specification:
- FoveatedObservation (Vision -> S2)
- PredictiveSkillCommand (S2 -> S1)
- WakeupEvent (S1/S0 -> S2)
plus telemetry records for rigorous experimental benchmarking.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# 2.1 Visual Input Packaging Protocol (Edge Vision -> S2)
# ---------------------------------------------------------------------------


class ROICrop(BaseModel):
    """High-resolution foveal region-of-interest crop extracted at the edge."""

    label: str = Field(..., description='Semantic or geometric label, e.g., "doorway", "sign", "target_box"')
    bbox_norm: List[float] = Field(..., description="[x1, y1, x2, y2] normalized to [0, 1]")
    image_b64: str = Field(..., description="Base64-encoded high-res local crop (e.g., 224x224)")
    depth_m: float = Field(..., ge=0.0, description="Mean depth at the ROI center in meters")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Detector / saliency confidence")

    @field_validator("bbox_norm")
    @classmethod
    def validate_bbox(cls, v: List[float]) -> List[float]:
        if len(v) != 4:
            raise ValueError("bbox_norm must contain exactly 4 floats [x1, y1, x2, y2]")
        x1, y1, x2, y2 = v
        if not (0.0 <= x1 <= x2 <= 1.0 and 0.0 <= y1 <= y2 <= 1.0):
            raise ValueError(f"bbox_norm values must satisfy 0 <= x1 <= x2 <= 1 and 0 <= y1 <= y2 <= 1, got {v}")
        return v


class FoveatedObservation(BaseModel):
    """Compressed multi-resolution visual + geometric packet transmitted from Edge to S2."""

    timestamp: float = Field(..., description="Monotonic or simulation timestamp in seconds")
    pose: Dict[str, float] = Field(..., description='Robot pose {"x": float, "y": float, "yaw": float}')
    peripheral_b64: str = Field(..., description="Low-resolution global peripheral view (e.g., 112x112)")
    fovea_crops: List[ROICrop] = Field(default_factory=list, description="Top-K (<=2) high-res local ROI crops")
    local_obstacle_map: Dict[str, float] = Field(
        ...,
        description='Minimal geometric clearance summary, e.g. {"front_m": 2.4, "left_m": 0.8, "right_m": 1.9}',
    )
    raw_resolution: Optional[List[int]] = Field(
        default=None, description="Original [width, height] before foveated compression"
    )
    peripheral_resolution: Optional[List[int]] = Field(
        default=None, description="Peripheral [width, height]"
    )
    fovea_resolution: Optional[List[int]] = Field(
        default=None, description="Per-ROI foveal [width, height]"
    )

    @field_validator("pose")
    @classmethod
    def validate_pose(cls, v: Dict[str, float]) -> Dict[str, float]:
        for key in ("x", "y", "yaw"):
            if key not in v:
                raise ValueError(f"pose missing required key '{key}'")
        return v

    @field_validator("fovea_crops")
    @classmethod
    def validate_fovea_limit(cls, v: List[ROICrop]) -> List[ROICrop]:
        if len(v) > 2:
            raise ValueError(f"fovea_crops must contain at most 2 ROIs, got {len(v)}")
        return v


# ---------------------------------------------------------------------------
# 2.2 S2 -> S1 Predictive Skill Command Contract
# ---------------------------------------------------------------------------

TriggerCondition = Literal[
    "DISTANCE_REACHED",
    "DOOR_DETECTED",
    "TARGET_IN_VIEW",
    "ANGLE_REACHED",
    "CLEARANCE_RESTORED",
]

SkillType = Literal[
    "FOLLOW_CORRIDOR",
    "TURN_TO_ANGLE",
    "APPROACH_ROI",
    "BACKTRACK",
    "STOP",
]


class ExpectedOutcome(BaseModel):
    """Geometric & perceptual prediction against which S1 computes real-time prediction error."""

    target_displacement_m: float = Field(..., ge=0.0, description="Expected travel distance in meters")
    expected_front_clearance_m: float = Field(..., ge=0.0, description="Expected front clearance at skill end (m)")
    trigger_condition: str = Field(
        ...,
        description='Termination/wakeup condition: "DISTANCE_REACHED" | "DOOR_DETECTED" | "TARGET_IN_VIEW"',
    )
    timeout_sec: float = Field(..., gt=0.0, description="Maximum allowed execution time in seconds")


class PredictiveSkillCommand(BaseModel):
    """Structured JSON output produced by frozen S2 VLM for closed-loop S1 execution."""

    skill_id: str = Field(..., description="Unique command identifier")
    skill_type: str = Field(
        ...,
        description='"FOLLOW_CORRIDOR" | "TURN_TO_ANGLE" | "APPROACH_ROI" | "BACKTRACK" | "STOP"',
    )
    params: Dict[str, float] = Field(
        default_factory=dict,
        description='Skill parameters, e.g. {"speed": 0.4, "target_yaw_deg": -90.0}',
    )
    expected_outcome: ExpectedOutcome
    progress_summary: str = Field(
        ..., description="One-sentence progress summary written into episodic memory on high surprise"
    )
    is_task_complete: bool = Field(default=False, description="True if navigation instruction is satisfied")

    @field_validator("skill_type")
    @classmethod
    def validate_skill_type(cls, v: str) -> str:
        allowed = {"FOLLOW_CORRIDOR", "TURN_TO_ANGLE", "APPROACH_ROI", "BACKTRACK", "STOP"}
        v_up = v.strip().upper()
        if v_up not in allowed:
            raise ValueError(f"Unsupported skill_type '{v}'. Allowed: {sorted(allowed)}")
        return v_up


# ---------------------------------------------------------------------------
# 2.3 S1 -> S2 Prediction Error & Wakeup Event Contract
# ---------------------------------------------------------------------------

WakeupReason = Literal[
    "PREDICTION_ERROR",
    "TOPOLOGY_CHANGE",
    "SKILL_COMPLETED",
    "STUCK_TIMEOUT",
    "INITIAL_BOOT",
]


class WakeupEvent(BaseModel):
    """Event emitted by edge verifier when prediction error exceeds threshold or subgoal completes."""

    reason: str = Field(
        ...,
        description='"PREDICTION_ERROR" | "TOPOLOGY_CHANGE" | "SKILL_COMPLETED" | "STUCK_TIMEOUT"',
    )
    surprise_score: float = Field(..., ge=0.0, le=1.0, description="Normalized surprise score in [0.0, 1.0]")
    error_details: str = Field(
        ..., description='Human-readable geometric discrepancy, e.g., "Wall collision risk at 0.35m, expected 1.5m"'
    )
    actual_displacement_m: float = Field(..., ge=0.0, description="Actual displacement achieved since skill start")
    timestamp: float = Field(default=0.0, description="Timestamp when event occurred")
    pose: Optional[Dict[str, float]] = Field(default=None, description="Robot pose at wakeup")


# ---------------------------------------------------------------------------
# Telemetry & Evaluation Records
# ---------------------------------------------------------------------------


class S2CallMetrics(BaseModel):
    """Per-call telemetry for S2 VLM inference."""

    call_index: int
    wakeup_reason: str
    latency_sec: float
    prompt_tokens: int
    completion_tokens: int
    vision_tokens_est: int
    prompt_chars: int
    num_images: int
    total_image_pixels: int
    skill_type: str
    json_parse_fallback: bool = False
    cost_usd: float = 0.0
    reasoning_tokens: int = 0


class EpisodeMetrics(BaseModel):
    """End-to-end episode evaluation metrics."""

    method_name: str
    scene_name: str
    episode_id: str
    instruction: str
    success: bool
    spl: float
    distance_to_goal_m: float
    geodesic_optimal_m: float
    path_length_m: float
    total_wall_time_sec: float
    total_sim_time_sec: float
    moving_time_sec: float
    idle_wait_time_sec: float
    s2_api_calls: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_vision_tokens_est: int
    total_tokens: int
    peak_prompt_tokens: int
    collisions: int
    emergency_stops: int
    emergency_reaction_ms: List[float] = Field(default_factory=list)
    recovery_attempts: int = 0
    recovery_successes: int = 0
    total_cost_usd: float = 0.0
    call_logs: List[S2CallMetrics] = Field(default_factory=list)
