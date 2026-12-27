"""Frozen Cloud/Local Open-Source Multimodal VLM Client (S2).

Supports:
1. Real OpenAI-compatible Vision-Language Models (local llama-server hosting Qwen2.5-VL-3B-Instruct,
   Qwen3-VL-2B-Instruct, vLLM, or cloud OpenAI/Gemini/Claude gateways).
2. Strict JSON output enforcement with robust markdown/partial-JSON fallback parsing.
3. Timeout, exponential-backoff retries, and configurable latency injection (for 10s stress tests).
4. Both Biomimetic Foveated + Predictive Skill queries AND Baseline Full-Image + Multi-Frame History
   step-by-step queries for controlled ablation studies.
5. Deterministic Mock/Oracle policy mode (`backend="mock"`) for offline unit tests and synthetic latency sweeps.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import httpx

from biomimetic_vln.core.foveated_vision import build_foveated_mosaic, estimate_vit_tokens
from biomimetic_vln.core.schemas import (
    ExpectedOutcome,
    FoveatedObservation,
    PredictiveSkillCommand,
    WakeupEvent,
)


BIOMIMETIC_SYSTEM_PROMPT = """You are System-2 (S2) VLN planner. Output ONE single-line JSON object (no markdown) matching this schema:
{"skill_id":"<str>","skill_type":"<FOLLOW_CORRIDOR|TURN_TO_ANGLE|APPROACH_ROI|BACKTRACK|STOP>","params":{"speed":<float>,"target_yaw_deg":<float>,"heading_bias_deg":<float>,"is_relative":1},"expected_outcome":{"target_displacement_m":<float>,"expected_front_clearance_m":<float>,"trigger_condition":"<DISTANCE_REACHED|ANGLE_REACHED|DOOR_DETECTED|CLEARANCE_RESTORED>","timeout_sec":<float>},"progress_summary":"<brief description of scene & action>","is_task_complete":<bool>}
Decision rules (follow strictly):
1. If guidance says ARRIVED AT GOAL -> skill_type="STOP", is_task_complete=true. Otherwise is_task_complete MUST be false and NEVER output STOP.
2. If front_m < 0.52 -> skill_type="BACKTRACK", params={"speed":0.3}, target_displacement_m=0.55.
3. Else if abs(bearing) > 25 deg -> skill_type="TURN_TO_ANGLE", params={"target_yaw_deg": <exact signed bearing from guidance>, "is_relative": 1}, target_displacement_m=0.0, trigger_condition="ANGLE_REACHED".
4. Else if front_m < 0.80 -> skill_type="TURN_TO_ANGLE", params={"target_yaw_deg": 55 if left_m>right_m else -55, "is_relative": 1}, target_displacement_m=0.0, trigger_condition="ANGLE_REACHED".
5. Else -> skill_type="FOLLOW_CORRIDOR", params={"speed":0.6,"heading_bias_deg":<signed bearing>}, target_displacement_m=min(3.5, subgoal_dist, max(1.0, front_m-0.4)), expected_front_clearance_m=0.8, trigger_condition="DISTANCE_REACHED"."""


BIOMIMETIC_VISUAL_SYSTEM_PROMPT = """You are System-2 (S2), an embodied visual-navigation planner for a real 3D indoor robot.
You receive: (a) a foveated retinal view (low-res peripheral layout + up to 2 high-res foveal ROI saccades), (b) 3-sector depth clearances (front_m, left_m, right_m), (c) bounded episodic memory, and (d) a natural-language instruction plus a coarse straight-line goal compass (which ignores walls/furniture).
Inspect the RGB images carefully to identify open doorways, hallways, furniture, and free navigable space, and choose ONE high-level predictive skill primitive.
Output ONLY ONE valid single-line JSON object (no markdown, no explanation):
{"skill_id":"<str>","skill_type":"<FOLLOW_CORRIDOR|TURN_TO_ANGLE|APPROACH_ROI|BACKTRACK|STOP>","params":{"speed":<float>,"target_yaw_deg":<float>,"heading_bias_deg":<float>,"is_relative":1},"expected_outcome":{"target_displacement_m":<float>,"expected_front_clearance_m":<float>,"trigger_condition":"<DISTANCE_REACHED|ANGLE_REACHED|DOOR_DETECTED|CLEARANCE_RESTORED>","timeout_sec":<float>},"progress_summary":"<brief visual observation of doorways/furniture & chosen skill>","is_task_complete":<bool>}
Safety & navigation guidelines:
- Output STOP with is_task_complete=true ONLY when guidance says ARRIVED AT GOAL.
- If front_m < 0.55m, use BACKTRACK (target_displacement_m=0.55, speed=0.3).
- If a wall/furniture blocks your path or an open doorway/hallway is visible to the left/right, use TURN_TO_ANGLE with signed relative target_yaw_deg (+left, -right, typically 30 to 95 deg) and is_relative=1.
- When you see open floor/corridor ahead leading toward the goal or an open doorway, use FOLLOW_CORRIDOR or APPROACH_ROI with speed=0.55, optional small heading_bias_deg (-20..+20), and target_displacement_m between 1.2 and min(3.5, front_m - 0.5)."""


BASELINE_SYSTEM_PROMPT = """You are a step-by-step VLN agent. Output ONE single-line JSON object (no markdown):
{"action":"<MOVE_FORWARD|TURN_LEFT|TURN_RIGHT|BACKTRACK|STOP>","progress_summary":"<brief scene & step>","is_task_complete":<bool>}
Decision rules:
1. If guidance says ARRIVED AT GOAL -> action="STOP", is_task_complete=true. Otherwise NEVER output STOP.
2. If front_m < 0.52 -> action="BACKTRACK".
3. Else if bearing > +25 deg -> action="TURN_LEFT" (+45 deg). Else if bearing < -25 deg -> action="TURN_RIGHT" (-45 deg).
4. Else if front_m < 0.75 -> TURN_LEFT if left_m>right_m else TURN_RIGHT.
5. Else -> action="MOVE_FORWARD" (0.65m)."""


BASELINE_VISUAL_SYSTEM_PROMPT = """You are a step-by-step visual navigation agent for a real 3D indoor robot.
Inspect the attached camera images, depth clearances (front_m, left_m, right_m), navigation instruction, and coarse straight-line goal compass (which ignores walls).
Output ONLY ONE valid single-line JSON object (no markdown, no explanation):
{"action":"<MOVE_FORWARD|TURN_LEFT|TURN_RIGHT|BACKTRACK|STOP>","progress_summary":"<brief visual scene & action>","is_task_complete":<bool>}
Guidelines:
- Output STOP with is_task_complete=true ONLY when guidance says ARRIVED AT GOAL.
- If front_m < 0.55m -> BACKTRACK.
- If a wall/furniture blocks ahead or the open doorway/goal direction requires turning -> TURN_LEFT (+45 deg) or TURN_RIGHT (-45 deg).
- Otherwise -> MOVE_FORWARD (0.55m)."""


BIOMIMETIC_VLNCE_SYSTEM_PROMPT = """You are System-2 (S2), a zero-shot Vision-and-Language Navigation (VLN-CE) planner for a continuous 3D indoor robot.
You receive ONLY: (a) a foveated retinal view (low-res peripheral view + up to 2 high-res foveal ROI crops), (b) 3-sector depth clearances (front_m, left_m, right_m), (c) bounded episodic memory of your prior visual landmarks and motions, and (d) a human-written natural-language navigation instruction (NO GPS, NO compass, NO goal coordinates).
Follow the instruction step by step using visual room/doorway/furniture cues and issue ONE high-level predictive skill primitive.
Output ONLY ONE valid single-line JSON object (no markdown, no explanation):
{"skill_id":"<str>","skill_type":"<FOLLOW_CORRIDOR|TURN_TO_ANGLE|APPROACH_ROI|BACKTRACK|STOP>","params":{"speed":<float>,"target_yaw_deg":<float>,"heading_bias_deg":<float>,"is_relative":1},"expected_outcome":{"target_displacement_m":<float>,"expected_front_clearance_m":<float>,"trigger_condition":"<DISTANCE_REACHED|ANGLE_REACHED|DOOR_DETECTED|CLEARANCE_RESTORED>","timeout_sec":<float>},"progress_summary":"<concise room/landmark progress against instruction>","is_task_complete":<bool>}
Navigation & stopping rules:
- Track which clause of the instruction you have completed in progress_summary.
- Output STOP with is_task_complete=true as soon as you visually reach the final target landmark/room specified by the instruction (within ~2m). Do NOT stop before executing the instruction.
- If front_m < 0.55m, use BACKTRACK (target_displacement_m=0.55, speed=0.3).
- To align with a doorway, hallway, or turn described in the instruction, use TURN_TO_ANGLE with signed relative target_yaw_deg (+left, -right, 30..120 deg) and is_relative=1.
- When facing the desired open floor/doorway/corridor, use FOLLOW_CORRIDOR or APPROACH_ROI with speed=0.55, optional small heading_bias_deg (-15..+15), and target_displacement_m between 1.2 and min(3.2, front_m - 0.45)."""


BIOMIMETIC_VLNCE_EPISODIC_STOP_PROMPT = """You are System-2 (S2), a biomimetic zero-shot VLN-CE planner with foveated vision and episodic memory.
You receive ONLY: (a) a single foveated retinal image (left: peripheral view with cyan/amber saccade boxes; right: high-res foveal crops), (b) 3-sector depth clearances (front_m, left_m, right_m), (c) PATH_TRAVELED (meters walked so far) plus bounded working & episodic landmark memory, and (d) a human-written route instruction (NO GPS, NO compass).
Typical indoor routes are 5m to 12m long. You MUST actively check your episodic landmark checklist and STOP as soon as you arrive within ~2.5m of the final destination (overshooting causes failure!).
Output ONLY ONE valid single-line JSON object (no markdown):
{"skill_id":"<str>","skill_type":"<FOLLOW_CORRIDOR|TURN_TO_ANGLE|APPROACH_ROI|BACKTRACK|STOP>","params":{"speed":<float>,"target_yaw_deg":<float>,"heading_bias_deg":<float>,"is_relative":1},"expected_outcome":{"target_displacement_m":<float>,"expected_front_clearance_m":<float>,"trigger_condition":"<DISTANCE_REACHED|ANGLE_REACHED|DOOR_DETECTED|CLEARANCE_RESTORED>","timeout_sec":<float>},"clauses_done":"<completed clauses>","remaining_goal":"<remaining clause or NONE>","arrival_confidence":<float 0..1>,"progress_summary":"<short landmark & clause state>","is_task_complete":<bool>}
Rules:
1. Check EPISODIC MEMORY + PATH_TRAVELED + current view against the FINAL clause of TASK INSTRUCTION. If you have walked >=3.0m and reached/see the final destination room or landmark (within ~2.5m), set remaining_goal="NONE", arrival_confidence>=0.85, skill_type="STOP", is_task_complete=true.
2. If STEP >= 8 and PATH_TRAVELED >= 6.0m and you are in the target room/area described at the end of the instruction, STOP now rather than wandering past it.
3. If front_m < 0.55m -> BACKTRACK (0.55m, speed=0.3).
4. To align with a doorway/hallway/turn -> TURN_TO_ANGLE (signed relative target_yaw_deg +left/-right, 30..110 deg, is_relative=1).
5. Otherwise -> FOLLOW_CORRIDOR or APPROACH_ROI (speed=0.55, target_displacement_m 1.0..min(2.6, front_m-0.45))."""


BASELINE_VLNCE_SYSTEM_PROMPT = """You are a step-by-step Vision-and-Language Navigation (VLN-CE) agent in a continuous 3D indoor home.
You receive ONLY camera history frames, 3-sector depth clearances (front_m, left_m, right_m), and a human-written natural-language navigation instruction (NO GPS, NO compass, NO goal coordinates).
Output ONLY ONE valid single-line JSON object (no markdown, no explanation):
{"action":"<MOVE_FORWARD|TURN_LEFT|TURN_RIGHT|BACKTRACK|STOP>","progress_summary":"<concise room/landmark progress>","is_task_complete":<bool>}
Rules:
- Output STOP with is_task_complete=true once you visually reach the final landmark/room described in the instruction.
- If front_m < 0.55m -> BACKTRACK.
- To turn toward a doorway/room/direction in the instruction or avoid a wall -> TURN_LEFT (+45 deg) or TURN_RIGHT (-45 deg).
- Otherwise -> MOVE_FORWARD (0.55m)."""


_OBSERVATION_PHRASES = (
    "a foveated retinal view (low-res peripheral layout + up to 2 high-res foveal ROI saccades)",
    "a foveated retinal view (low-res peripheral view + up to 2 high-res foveal ROI crops)",
)
_MEMORY_PHRASES = (
    "bounded episodic memory of your prior visual landmarks and motions",
    "bounded episodic memory",
)


@dataclass
class S2InferenceOutput:
    """Complete result + real telemetry from an S2 VLM call."""

    command: PredictiveSkillCommand
    latency_sec: float
    prompt_tokens: int
    completion_tokens: int
    vision_tokens_est: int
    prompt_chars: int
    num_images: int
    total_image_pixels: int
    raw_text: str = ""
    used_fallback: bool = False
    cost_usd: float = 0.0
    reasoning_tokens: int = 0


_BASELINE_ACTIONS = ("MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "BACKTRACK", "STOP")


class BudgetExceededError(RuntimeError):
    """Raised when cumulative cloud API spend reaches the configured safety ceiling."""


class S2CloudClient:
    """Async client interfacing with real OpenAI-compatible VLMs (local or OpenRouter) or a mock oracle."""

    def __init__(
        self,
        backend: str = "openai_compatible",
        api_base_url: str = "http://127.0.0.1:8080/v1",
        model_name: str = "qwen2.5-vl-3b-instruct",
        api_key: str = "local-vlm",
        timeout_sec: float = 45.0,
        max_retries: int = 2,
        temperature: float = 0.1,
        max_tokens: int = 220,
        injected_latency_sec: float = 0.0,
        goal_xy_for_mock: Optional[Tuple[float, float]] = None,
        reasoning_effort: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        vision_only_mode: bool = False,
        vlnce_language_only: bool = False,
        use_foveated_mosaic: bool = False,
        enable_episodic_stop_gate: bool = False,
        use_json_response_format: bool = True,
        input_price_per_m: float = 0.0,
        output_price_per_m: float = 0.0,
        max_budget_usd: Optional[float] = None,
        matched_errors: bool = False,
        observation_desc: Optional[str] = None,
        memory_desc: Optional[str] = None,
        control_policy: str = "compass_rule",
        control_latency_sec: float = 1.1,
    ) -> None:
        # matched_errors: every method treats an API error, truncated JSON or missing action the same
        # way (flag it, use the same geometric fallback). Off = submitted paper's behaviour, where the
        # baseline read the word STOP anywhere in broken text as a stop command.
        self.matched_errors = matched_errors
        self.observation_desc = observation_desc
        self.memory_desc = memory_desc
        self.control_policy = control_policy
        self.control_latency_sec = float(control_latency_sec)
        self.backend = backend
        self.api_base_url = api_base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.injected_latency_sec = injected_latency_sec
        self.goal_xy_for_mock = goal_xy_for_mock
        self.reasoning_effort = reasoning_effort
        self.extra_headers = extra_headers or {}
        self.vision_only_mode = vision_only_mode
        self.vlnce_language_only = vlnce_language_only
        self.use_foveated_mosaic = use_foveated_mosaic
        self.enable_episodic_stop_gate = enable_episodic_stop_gate
        self.use_json_response_format = use_json_response_format
        self.input_price_per_m = input_price_per_m
        self.output_price_per_m = output_price_per_m
        self.max_budget_usd = max_budget_usd
        self.cumulative_cost_usd = 0.0
        self._call_counter = 0

    async def plan_predictive_skill(
        self,
        obs: FoveatedObservation,
        prompt_context: str,
        wakeup_event: WakeupEvent,
        extra_images_b64: Optional[List[Tuple[str, int, int]]] = None,
        use_foveated_images: bool = True,
        goal_hint: Optional[str] = None,
    ) -> S2InferenceOutput:
        """Query S2 for a PredictiveSkillCommand given observation, bounded memory context, and wakeup event."""
        self._call_counter += 1
        t0 = time.monotonic()

        if self.vlnce_language_only:
            sys_prompt = (
                BIOMIMETIC_VLNCE_EPISODIC_STOP_PROMPT
                if self.enable_episodic_stop_gate
                else BIOMIMETIC_VLNCE_SYSTEM_PROMPT
            )
        elif self.vision_only_mode:
            sys_prompt = BIOMIMETIC_VISUAL_SYSTEM_PROMPT
        else:
            sys_prompt = BIOMIMETIC_SYSTEM_PROMPT
        # Describe the input each variant really receives, keeping every rule identical
        if self.observation_desc:
            for default in _OBSERVATION_PHRASES:
                sys_prompt = sys_prompt.replace(default, self.observation_desc)
        if self.memory_desc:
            for default in _MEMORY_PHRASES:
                sys_prompt = sys_prompt.replace(default, self.memory_desc)
        full_text_prompt = prompt_context
        if goal_hint:
            full_text_prompt += f"\nSPATIAL GUIDANCE: {goal_hint}"

        # Assemble image list: [(b64, w, h, label)]
        images: List[Tuple[str, int, int, str]] = []
        if use_foveated_images:
            if self.use_foveated_mosaic:
                mb64, mw, mh = build_foveated_mosaic(obs)
                images.append((mb64, mw, mh, "foveated_retinal_mosaic"))
            else:
                pw, ph = obs.peripheral_resolution or [112, 112]
                images.append((obs.peripheral_b64, pw, ph, "peripheral_view"))
                fw, fh = obs.fovea_resolution or [224, 224]
                for idx, crop in enumerate(obs.fovea_crops):
                    images.append((crop.image_b64, fw, fh, f"fovea_roi_{idx+1}_{crop.label}"))
        if extra_images_b64:
            for idx, (b64, w, h) in enumerate(extra_images_b64):
                images.append((b64, w, h, f"frame_{idx+1}"))

        total_pixels = sum(w * h for _, w, h, _ in images)
        vision_tokens_est = sum(estimate_vit_tokens(w, h) for _, w, h, _ in images)

        if self.backend == "control":
            cmd = self._control_skill(obs.local_obstacle_map, goal_hint)
            return S2InferenceOutput(
                command=cmd,
                latency_sec=self.control_latency_sec,
                prompt_tokens=0,
                completion_tokens=0,
                vision_tokens_est=0,
                prompt_chars=0,
                num_images=0,
                total_image_pixels=0,
            )

        if self.injected_latency_sec > 0.0:
            await asyncio.sleep(self.injected_latency_sec)

        if self.backend == "mock":
            cmd = self._mock_predictive_policy(obs, wakeup_event)
            elapsed = time.monotonic() - t0
            est_text_tokens = max(1, (len(sys_prompt) + len(full_text_prompt)) // 4)
            prompt_tokens = est_text_tokens + vision_tokens_est
            completion_tokens = max(45, len(cmd.model_dump_json()) // 4)
            return S2InferenceOutput(
                command=cmd,
                latency_sec=elapsed,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                vision_tokens_est=vision_tokens_est,
                prompt_chars=len(full_text_prompt),
                num_images=len(images),
                total_image_pixels=total_pixels,
                raw_text=cmd.model_dump_json(),
                used_fallback=False,
                cost_usd=0.0,
                reasoning_tokens=0,
            )

        if self.max_budget_usd is not None and self.cumulative_cost_usd >= self.max_budget_usd:
            raise BudgetExceededError(
                f"Cumulative API spend ${self.cumulative_cost_usd:.4f} reached safety limit ${self.max_budget_usd:.2f}"
            )

        # Real OpenAI-compatible VLM inference (llama-server / vLLM / OpenRouter / OpenAI)
        raw_text, prompt_tokens, completion_tokens, cost_usd, reasoning_tokens = await self._call_openai_vlm(
            system_prompt=sys_prompt,
            user_text=full_text_prompt,
            images=images,
        )
        cmd, used_fallback = self._parse_or_fallback_skill(raw_text, obs, wakeup_event)
        elapsed = time.monotonic() - t0

        if prompt_tokens <= 0:
            prompt_tokens = (len(sys_prompt) + len(full_text_prompt)) // 4 + vision_tokens_est
        if completion_tokens <= 0:
            completion_tokens = max(32, len(raw_text) // 4)
        if cost_usd <= 0.0 and (self.input_price_per_m > 0.0 or self.output_price_per_m > 0.0):
            cost_usd = (prompt_tokens * self.input_price_per_m + completion_tokens * self.output_price_per_m) / 1e6
        self.cumulative_cost_usd += cost_usd

        return S2InferenceOutput(
            command=cmd,
            latency_sec=elapsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            vision_tokens_est=vision_tokens_est,
            prompt_chars=len(full_text_prompt),
            num_images=len(images),
            total_image_pixels=total_pixels,
            raw_text=raw_text,
            used_fallback=used_fallback,
            cost_usd=round(cost_usd, 6),
            reasoning_tokens=reasoning_tokens,
        )

    async def plan_baseline_microstep(
        self,
        images_b64: List[Tuple[str, int, int]],
        prompt_text: str,
        pose: Dict[str, float],
        obstacle_map: Dict[str, float],
        goal_hint: Optional[str] = None,
    ) -> S2InferenceOutput:
        """Query S2 in synchronous step-by-step Baseline mode (full-res multi-frame history)."""
        self._call_counter += 1
        t0 = time.monotonic()

        if self.vlnce_language_only:
            sys_prompt = BASELINE_VLNCE_SYSTEM_PROMPT
        elif self.vision_only_mode:
            sys_prompt = BASELINE_VISUAL_SYSTEM_PROMPT
        else:
            sys_prompt = BASELINE_SYSTEM_PROMPT
        full_text = prompt_text
        if goal_hint:
            full_text += f"\nSPATIAL GUIDANCE: {goal_hint}"

        images = [(b64, w, h, f"hist_frame_{i+1}") for i, (b64, w, h) in enumerate(images_b64)]
        total_pixels = sum(w * h for _, w, h, _ in images)
        vision_tokens_est = sum(estimate_vit_tokens(w, h) for _, w, h, _ in images)

        if self.backend == "control":
            cmd = self._control_microstep(obstacle_map, goal_hint)
            return S2InferenceOutput(
                command=cmd,
                latency_sec=self.control_latency_sec,
                prompt_tokens=0,
                completion_tokens=0,
                vision_tokens_est=0,
                prompt_chars=0,
                num_images=0,
                total_image_pixels=0,
            )

        if self.injected_latency_sec > 0.0:
            await asyncio.sleep(self.injected_latency_sec)

        if self.backend == "mock":
            cmd = self._mock_baseline_microstep_policy(pose, obstacle_map)
            elapsed = time.monotonic() - t0
            est_text_tokens = max(1, (len(sys_prompt) + len(full_text)) // 4)
            prompt_tokens = est_text_tokens + vision_tokens_est
            completion_tokens = 38
            return S2InferenceOutput(
                command=cmd,
                latency_sec=elapsed,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                vision_tokens_est=vision_tokens_est,
                prompt_chars=len(full_text),
                num_images=len(images),
                total_image_pixels=total_pixels,
                raw_text=cmd.model_dump_json(),
                used_fallback=False,
                cost_usd=0.0,
                reasoning_tokens=0,
            )

        if self.max_budget_usd is not None and self.cumulative_cost_usd >= self.max_budget_usd:
            raise BudgetExceededError(
                f"Cumulative API spend ${self.cumulative_cost_usd:.4f} reached safety limit ${self.max_budget_usd:.2f}"
            )

        raw_text, prompt_tokens, completion_tokens, cost_usd, reasoning_tokens = await self._call_openai_vlm(
            system_prompt=sys_prompt,
            user_text=full_text,
            images=images,
        )
        cmd, used_fallback = self._parse_baseline_action(raw_text, obstacle_map)
        elapsed = time.monotonic() - t0
        if prompt_tokens <= 0:
            prompt_tokens = (len(sys_prompt) + len(full_text)) // 4 + vision_tokens_est
        if completion_tokens <= 0:
            completion_tokens = max(24, len(raw_text) // 4)
        if cost_usd <= 0.0 and (self.input_price_per_m > 0.0 or self.output_price_per_m > 0.0):
            cost_usd = (prompt_tokens * self.input_price_per_m + completion_tokens * self.output_price_per_m) / 1e6
        self.cumulative_cost_usd += cost_usd

        return S2InferenceOutput(
            command=cmd,
            latency_sec=elapsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            vision_tokens_est=vision_tokens_est,
            prompt_chars=len(full_text),
            num_images=len(images),
            total_image_pixels=total_pixels,
            raw_text=raw_text,
            used_fallback=used_fallback,
            cost_usd=round(cost_usd, 6),
            reasoning_tokens=reasoning_tokens,
        )

    async def _call_openai_vlm(
        self,
        system_prompt: str,
        user_text: str,
        images: List[Tuple[str, int, int, str]],
    ) -> Tuple[str, int, int, float, int]:
        """Execute HTTP POST to OpenAI-compatible /chat/completions with retries and OpenRouter telemetry."""
        content: List[Dict[str, Any]] = []
        for b64, w, h, label in images:
            content.append({"type": "text", "text": f"[{label} ({w}x{h})]"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
        content.append({"type": "text", "text": user_text})

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.use_json_response_format:
            payload["response_format"] = {"type": "json_object"}
        if self.reasoning_effort is not None:
            if self.reasoning_effort == "none":
                payload["reasoning"] = {"enabled": False}
            else:
                payload["reasoning"] = {"effort": self.reasoning_effort}
        if "openrouter.ai" in self.api_base_url:
            payload["usage"] = {"include": True}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if "openrouter.ai" in self.api_base_url:
            headers.setdefault("HTTP-Referer", "https://github.com/lanhung/biomimetic-vln")
            headers.setdefault("X-Title", "Biomimetic-VLN-Benchmark")
        headers.update(self.extra_headers)
        url = f"{self.api_base_url}/chat/completions"

        last_err: Optional[Exception] = None
        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await client.post(url, json=payload, headers=headers)
                    if resp.status_code == 400:
                        err_body = resp.text.lower()
                        # Auto-fallback if a specific model/provider rejects response_format or reasoning param
                        if "response_format" in err_body and "response_format" in payload:
                            payload.pop("response_format", None)
                            self.use_json_response_format = False
                            continue
                        if "reasoning" in err_body and "reasoning" in payload:
                            payload.pop("reasoning", None)
                            self.reasoning_effort = None
                            continue
                    resp.raise_for_status()
                    data = resp.json()
                    message = data["choices"][0]["message"]
                    msg = message.get("content") or ""
                    if isinstance(msg, list):
                        msg = "".join(
                            part.get("text", "") for part in msg if isinstance(part, dict)
                        )
                    # Some reasoning models place JSON inside content or fallback to reasoning text
                    if not str(msg).strip() and message.get("reasoning"):
                        msg = str(message.get("reasoning"))
                    usage = data.get("usage", {}) or {}
                    pt = int(usage.get("prompt_tokens", 0) or 0)
                    ct = int(usage.get("completion_tokens", 0) or 0)
                    cost_val = float(usage.get("cost", 0.0) or 0.0)
                    ct_details = usage.get("completion_tokens_details") or {}
                    rt = int(ct_details.get("reasoning_tokens", 0) or 0)
                    return str(msg), pt, ct, cost_val, rt
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.8 * (attempt + 1))

        return f'{{"error": "{str(last_err)[:160]}"}}', 0, 0, 0.0, 0

    def _parse_or_fallback_skill(
        self, raw_text: str, obs: FoveatedObservation, event: WakeupEvent
    ) -> Tuple[PredictiveSkillCommand, bool]:
        """Parse VLM JSON into PredictiveSkillCommand with safe geometric fallback."""
        data = self._extract_json_dict(raw_text)
        if self.matched_errors and data is not None and "skill_type" not in data:
            data = None
        if data is not None:
            try:
                # Normalize slightly flexible field formats from small VLMs
                skill_type = str(data.get("skill_type", "FOLLOW_CORRIDOR")).upper().strip()
                if skill_type not in {"FOLLOW_CORRIDOR", "TURN_TO_ANGLE", "APPROACH_ROI", "BACKTRACK", "STOP"}:
                    skill_type = "FOLLOW_CORRIDOR"
                exp_raw = data.get("expected_outcome") or {}
                if not isinstance(exp_raw, dict):
                    exp_raw = {}
                front_m = float(obs.local_obstacle_map.get("front_m", 2.0))
                target_disp = float(exp_raw.get("target_displacement_m", min(2.2, max(0.6, front_m - 0.6))))
                target_disp = max(0.0, min(5.0, target_disp))
                exp_clear = max(0.3, min(8.0, float(exp_raw.get("expected_front_clearance_m", max(0.8, front_m - target_disp)))))
                trig = str(exp_raw.get("trigger_condition", "DISTANCE_REACHED")).upper()
                if trig not in {"DISTANCE_REACHED", "DOOR_DETECTED", "TARGET_IN_VIEW", "ANGLE_REACHED", "CLEARANCE_RESTORED"}:
                    trig = "DISTANCE_REACHED"
                timeout_s = max(1.5, min(18.0, float(exp_raw.get("timeout_sec", 7.0))))

                params_raw = data.get("params") or {}
                params: Dict[str, float] = {}
                if isinstance(params_raw, dict):
                    for k, v in params_raw.items():
                        try:
                            params[str(k)] = float(v)
                        except (TypeError, ValueError):
                            continue

                # Safety guard: override dangerous forward command if front clearance < 0.60m
                if skill_type in ("FOLLOW_CORRIDOR", "APPROACH_ROI") and front_m < 0.60:
                    left_m = float(obs.local_obstacle_map.get("left_m", 1.0))
                    right_m = float(obs.local_obstacle_map.get("right_m", 1.0))
                    skill_type = "TURN_TO_ANGLE"
                    params = {"target_yaw_deg": 65.0 if left_m >= right_m else -65.0, "is_relative": 1.0}
                    target_disp = 0.0
                    trig = "ANGLE_REACHED"

                is_done = bool(data.get("is_task_complete", False))
                if self.enable_episodic_stop_gate:
                    rem_goal = str(data.get("remaining_goal", "")).strip().upper()
                    try:
                        arr_conf = float(data.get("arrival_confidence", 0.0))
                    except (TypeError, ValueError):
                        arr_conf = 0.0
                    # Trigger STOP when S2's episodic checklist confirms goal arrival (after >=2 calls)
                    if self._call_counter >= 3 and (
                        rem_goal in {"NONE", "DONE", "COMPLETE", "COMPLETED", "ARRIVED"}
                        or arr_conf >= 0.78
                    ):
                        skill_type = "STOP"
                        is_done = True
                    clauses_done = str(data.get("clauses_done", "")).strip()
                    raw_summary = str(data.get("progress_summary") or f"{skill_type}").strip()
                    if clauses_done:
                        raw_summary = f"[done:{clauses_done[:45]}|rem:{rem_goal[:30]}] {raw_summary}"
                else:
                    raw_summary = str(data.get("progress_summary") or f"Executing {skill_type} after {event.reason}")

                cmd = PredictiveSkillCommand(
                    skill_id=str(data.get("skill_id") or f"sk_{uuid.uuid4().hex[:6]}"),
                    skill_type=skill_type,
                    params=params,
                    expected_outcome=ExpectedOutcome(
                        target_displacement_m=round(target_disp, 2),
                        expected_front_clearance_m=round(exp_clear, 2),
                        trigger_condition=trig,
                        timeout_sec=round(timeout_s, 1),
                    ),
                    progress_summary=raw_summary[:140],
                    is_task_complete=is_done or (skill_type == "STOP"),
                )
                return cmd, False
            except Exception:  # noqa: BLE001
                pass

        # Deterministic safe fallback if VLM produced unparseable text
        return self._geometric_fallback_skill(obs, event), True

    def _parse_baseline_action(
        self, raw_text: str, obstacle_map: Dict[str, float]
    ) -> Tuple[PredictiveSkillCommand, bool]:
        """Convert baseline discrete micro-action JSON into a single-step PredictiveSkillCommand."""
        data = self._extract_json_dict(raw_text)
        front_m = float(obstacle_map.get("front_m", 2.0))
        left_m = float(obstacle_map.get("left_m", 1.5))
        right_m = float(obstacle_map.get("right_m", 1.5))

        if self.matched_errors and (
            data is None or str(data.get("action", "")).upper().strip() not in _BASELINE_ACTIONS
        ):
            return self._geometric_fallback_from_sectors(front_m, left_m, right_m, "invalid output"), True

        used_fallback = False
        action = "MOVE_FORWARD"
        summary = "Baseline micro-step"
        done = False

        if data is not None:
            action = str(data.get("action", data.get("skill_type", "MOVE_FORWARD"))).upper().strip()
            summary = str(data.get("progress_summary", "Baseline micro-step"))[:120]
            done = bool(data.get("is_task_complete", False))
        else:
            used_fallback = True
            up = raw_text.upper()
            if "STOP" in up:
                action = "STOP"
                done = True
            elif "LEFT" in up:
                action = "TURN_LEFT"
            elif "RIGHT" in up:
                action = "TURN_RIGHT"
            elif "BACK" in up:
                action = "BACKTRACK"
            else:
                action = "MOVE_FORWARD"

        if action == "MOVE_FORWARD" and front_m < 0.60:
            action = "TURN_LEFT" if left_m >= right_m else "TURN_RIGHT"

        sid = f"bs_{uuid.uuid4().hex[:6]}"
        if action == "STOP" or done:
            return (
                PredictiveSkillCommand(
                    skill_id=sid,
                    skill_type="STOP",
                    params={},
                    expected_outcome=ExpectedOutcome(
                        target_displacement_m=0.0,
                        expected_front_clearance_m=front_m,
                        trigger_condition="DISTANCE_REACHED",
                        timeout_sec=2.0,
                    ),
                    progress_summary=summary,
                    is_task_complete=True,
                ),
                used_fallback,
            )
        if action == "TURN_LEFT":
            return (
                PredictiveSkillCommand(
                    skill_id=sid,
                    skill_type="TURN_TO_ANGLE",
                    params={"target_yaw_deg": 45.0, "is_relative": 1.0},
                    expected_outcome=ExpectedOutcome(
                        target_displacement_m=0.0,
                        expected_front_clearance_m=left_m,
                        trigger_condition="ANGLE_REACHED",
                        timeout_sec=3.0,
                    ),
                    progress_summary=summary,
                    is_task_complete=False,
                ),
                used_fallback,
            )
        if action == "TURN_RIGHT":
            return (
                PredictiveSkillCommand(
                    skill_id=sid,
                    skill_type="TURN_TO_ANGLE",
                    params={"target_yaw_deg": -45.0, "is_relative": 1.0},
                    expected_outcome=ExpectedOutcome(
                        target_displacement_m=0.0,
                        expected_front_clearance_m=right_m,
                        trigger_condition="ANGLE_REACHED",
                        timeout_sec=3.0,
                    ),
                    progress_summary=summary,
                    is_task_complete=False,
                ),
                used_fallback,
            )
        if action == "BACKTRACK":
            return (
                PredictiveSkillCommand(
                    skill_id=sid,
                    skill_type="BACKTRACK",
                    params={"speed": 0.25},
                    expected_outcome=ExpectedOutcome(
                        target_displacement_m=0.45,
                        expected_front_clearance_m=front_m + 0.45,
                        trigger_condition="CLEARANCE_RESTORED",
                        timeout_sec=3.0,
                    ),
                    progress_summary=summary,
                    is_task_complete=False,
                ),
                used_fallback,
            )

        # Default MOVE_FORWARD micro-step (0.55m)
        return (
            PredictiveSkillCommand(
                skill_id=sid,
                skill_type="FOLLOW_CORRIDOR",
                params={"speed": 0.45},
                expected_outcome=ExpectedOutcome(
                    target_displacement_m=0.55,
                    expected_front_clearance_m=max(0.5, front_m - 0.55),
                    trigger_condition="DISTANCE_REACHED",
                    timeout_sec=3.0,
                ),
                progress_summary=summary,
                is_task_complete=False,
            ),
            used_fallback,
        )

    def _geometric_fallback_skill(
        self, obs: FoveatedObservation, event: WakeupEvent
    ) -> PredictiveSkillCommand:
        front_m = float(obs.local_obstacle_map.get("front_m", 2.0))
        left_m = float(obs.local_obstacle_map.get("left_m", 1.2))
        right_m = float(obs.local_obstacle_map.get("right_m", 1.2))
        return self._geometric_fallback_from_sectors(front_m, left_m, right_m, event.reason)

    @staticmethod
    def _geometric_fallback_from_sectors(
        front_m: float, left_m: float, right_m: float, reason: str
    ) -> PredictiveSkillCommand:
        sid = f"fb_{uuid.uuid4().hex[:6]}"

        if front_m < 0.52:
            return PredictiveSkillCommand(
                skill_id=sid,
                skill_type="BACKTRACK",
                params={"speed": 0.25, "angular_vel": 0.2 if left_m >= right_m else -0.2},
                expected_outcome=ExpectedOutcome(
                    target_displacement_m=0.5,
                    expected_front_clearance_m=front_m + 0.5,
                    trigger_condition="CLEARANCE_RESTORED",
                    timeout_sec=4.0,
                ),
                progress_summary="Fallback backtrack from close front obstacle.",
                is_task_complete=False,
            )
        if front_m < 0.95:
            turn_deg = 70.0 if left_m >= right_m else -70.0
            return PredictiveSkillCommand(
                skill_id=sid,
                skill_type="TURN_TO_ANGLE",
                params={"target_yaw_deg": turn_deg, "is_relative": 1.0},
                expected_outcome=ExpectedOutcome(
                    target_displacement_m=0.0,
                    expected_front_clearance_m=max(left_m, right_m),
                    trigger_condition="ANGLE_REACHED",
                    timeout_sec=4.0,
                ),
                progress_summary=f"Fallback turn {turn_deg:+.0f} deg toward open space.",
                is_task_complete=False,
            )

        dist = min(2.8, max(0.8, front_m - 0.7))
        return PredictiveSkillCommand(
            skill_id=sid,
            skill_type="FOLLOW_CORRIDOR",
            params={"speed": 0.45},
            expected_outcome=ExpectedOutcome(
                target_displacement_m=round(dist, 2),
                expected_front_clearance_m=round(max(0.7, front_m - dist), 2),
                trigger_condition="DISTANCE_REACHED",
                timeout_sec=max(4.0, dist / 0.35 + 2.0),
            ),
            progress_summary=f"Fallback corridor advance {dist:.1f}m after {reason}.",
            is_task_complete=False,
        )

    # ------------------------------------------------------------------
    # No-VLM controls: identical robot, budget and goal compass, but no image is ever looked at
    # ------------------------------------------------------------------

    @staticmethod
    def _bearing_from_hint(goal_hint: Optional[str]) -> float:
        """Signed bearing (deg) from the same compass text the VLM receives; 0 when 'roughly ahead'."""
        if not goal_hint or "roughly ahead" in goal_hint:
            return 0.0
        if "behind you" in goal_hint:
            return 180.0
        m = re.search(r"~([+-]?\d+) deg", goal_hint)
        return float(m.group(1)) if m else 0.0

    def _control_decision(self, sectors: Dict[str, float], goal_hint: Optional[str]) -> Tuple[str, float]:
        """Fixed rules taken from the repository's own (text-only) BIOMIMETIC_SYSTEM_PROMPT."""
        front = float(sectors["front_m"])
        if goal_hint and "ARRIVED AT GOAL" in goal_hint:
            return "STOP", 0.0
        if self.control_policy == "stand_still":
            return "HOLD", 0.0
        if self.control_policy != "compass_rule":
            raise ValueError(f"Unknown control_policy '{self.control_policy}'")
        bearing = self._bearing_from_hint(goal_hint)
        if front < 0.55:
            return "BACKTRACK", 0.0
        if abs(bearing) > 25.0:
            return "TURN", bearing
        if front < 0.80:
            return "TURN", 55.0 if sectors["left_m"] >= sectors["right_m"] else -55.0
        return "FORWARD", bearing

    @staticmethod
    def _command(kind: str, amount: float, front_m: float, summary: str) -> PredictiveSkillCommand:
        spec = {
            "STOP": ("STOP", {}, 0.0, "DISTANCE_REACHED", 2.0),
            "HOLD": ("TURN_TO_ANGLE", {"target_yaw_deg": 0.0, "is_relative": 1.0}, 0.0, "ANGLE_REACHED", 2.0),
            "BACKTRACK": ("BACKTRACK", {"speed": 0.3}, 0.55, "CLEARANCE_RESTORED", 4.0),
            "TURN": ("TURN_TO_ANGLE", {"target_yaw_deg": amount, "is_relative": 1.0}, 0.0, "ANGLE_REACHED", 5.0),
            "FORWARD": ("FOLLOW_CORRIDOR", {"speed": 0.55}, amount, "DISTANCE_REACHED", max(2.5, amount / 0.35 + 1.0)),
        }[kind]
        return PredictiveSkillCommand(
            skill_id=f"ct_{uuid.uuid4().hex[:6]}",
            skill_type=spec[0],
            params=spec[1],
            expected_outcome=ExpectedOutcome(
                target_displacement_m=round(spec[2], 2),
                expected_front_clearance_m=round(max(0.5, front_m - spec[2]), 2),
                trigger_condition=spec[3],
                timeout_sec=spec[4],
            ),
            progress_summary=summary,
            is_task_complete=(kind == "STOP"),
        )

    def _control_skill(self, sectors: Dict[str, float], goal_hint: Optional[str]) -> PredictiveSkillCommand:
        kind, amount = self._control_decision(sectors, goal_hint)
        front = float(sectors["front_m"])
        if kind == "FORWARD":
            amount = min(3.5, max(1.0, front - 0.5))
        return self._command(kind, amount, front, f"control {self.control_policy}: {kind}")

    def _control_microstep(self, sectors: Dict[str, float], goal_hint: Optional[str]) -> PredictiveSkillCommand:
        kind, amount = self._control_decision(sectors, goal_hint)
        action = {"TURN": "TURN_LEFT" if amount > 0 else "TURN_RIGHT", "FORWARD": "MOVE_FORWARD"}.get(kind, kind)
        if action == "HOLD":
            return self._command("HOLD", 0.0, float(sectors["front_m"]), "control stand_still")
        cmd, _ = self._parse_baseline_action(
            json.dumps({"action": action, "progress_summary": "control", "is_task_complete": action == "STOP"}),
            sectors,
        )
        return cmd

    def _mock_predictive_policy(
        self, obs: FoveatedObservation, event: WakeupEvent
    ) -> PredictiveSkillCommand:
        """Deterministic high-level planner for MockSimRobot tests & latency stress sweeps."""
        pose = obs.pose
        front_m = float(obs.local_obstacle_map.get("front_m", 5.0))
        left_m = float(obs.local_obstacle_map.get("left_m", 1.2))
        right_m = float(obs.local_obstacle_map.get("right_m", 1.2))
        sid = f"mk_{self._call_counter:03d}"

        gx, gy = self.goal_xy_for_mock or (7.7, -3.2)
        dx, dy = gx - pose["x"], gy - pose["y"]
        dist_to_goal = math.hypot(dx, dy)

        if dist_to_goal < 1.05:
            return PredictiveSkillCommand(
                skill_id=sid,
                skill_type="STOP",
                params={},
                expected_outcome=ExpectedOutcome(
                    target_displacement_m=0.0,
                    expected_front_clearance_m=front_m,
                    trigger_condition="TARGET_IN_VIEW",
                    timeout_sec=2.0,
                ),
                progress_summary="Reached goal inside target room; stopping.",
                is_task_complete=True,
            )

        # If just hit a sudden obstacle (PREDICTION_ERROR with close front), backtrack safely
        if event.reason == "PREDICTION_ERROR" and front_m < 0.65:
            return PredictiveSkillCommand(
                skill_id=sid,
                skill_type="BACKTRACK",
                params={"speed": 0.25, "angular_vel": 0.15 if left_m >= right_m else -0.15},
                expected_outcome=ExpectedOutcome(
                    target_displacement_m=0.60,
                    expected_front_clearance_m=1.2,
                    trigger_condition="CLEARANCE_RESTORED",
                    timeout_sec=4.0,
                ),
                progress_summary="Retreating from unexpected corridor obstacle before replanning.",
                is_task_complete=False,
            )

        # Compute desired heading (if still in corridor and before doorway x, head along corridor; once at doorway, turn toward goal)
        if pose["y"] > -1.0 and abs(pose["x"] - gx) > 0.9:
            desired_yaw = 0.0 if gx > pose["x"] else math.pi
        else:
            desired_yaw = math.atan2(dy, dx)

        yaw_err_deg = math.degrees(self._wrap_angle(desired_yaw - pose["yaw"]))

        if abs(yaw_err_deg) > 28.0:
            return PredictiveSkillCommand(
                skill_id=sid,
                skill_type="TURN_TO_ANGLE",
                params={"target_yaw_deg": round(yaw_err_deg, 1), "is_relative": 1.0},
                expected_outcome=ExpectedOutcome(
                    target_displacement_m=0.0,
                    expected_front_clearance_m=max(1.0, right_m if yaw_err_deg < 0 else left_m),
                    trigger_condition="ANGLE_REACHED",
                    timeout_sec=4.5,
                ),
                progress_summary=f"Turning {yaw_err_deg:+.0f} deg toward doorway/goal direction.",
                is_task_complete=False,
            )

        # Otherwise issue a long-horizon predictive corridor/approach skill
        if pose["y"] > -1.0 and gx > pose["x"] + 0.9:
            plan_dist = min(abs(gx - pose["x"]), max(1.0, front_m - 0.7))
            return PredictiveSkillCommand(
                skill_id=sid,
                skill_type="FOLLOW_CORRIDOR",
                params={"speed": 0.55},
                expected_outcome=ExpectedOutcome(
                    target_displacement_m=round(plan_dist, 2),
                    expected_front_clearance_m=round(max(1.2, front_m - plan_dist), 2),
                    trigger_condition="DOOR_DETECTED",
                    timeout_sec=max(6.0, plan_dist / 0.35 + 4.0),
                ),
                progress_summary=f"Following main corridor {plan_dist:.1f}m toward right doorway.",
                is_task_complete=False,
            )

        approach_dist = min(dist_to_goal - 0.5, max(0.8, front_m - 0.55))
        return PredictiveSkillCommand(
            skill_id=sid,
            skill_type="APPROACH_ROI",
            params={"speed": 0.50, "roi_bearing_deg": round(yaw_err_deg, 1)},
            expected_outcome=ExpectedOutcome(
                target_displacement_m=round(max(0.5, approach_dist), 2),
                expected_front_clearance_m=0.9,
                trigger_condition="DISTANCE_REACHED",
                timeout_sec=max(5.0, approach_dist / 0.35 + 3.0),
            ),
            progress_summary=f"Approaching target inside side room ({dist_to_goal:.1f}m remaining).",
            is_task_complete=False,
        )

    def _mock_baseline_microstep_policy(
        self, pose: Dict[str, float], obstacle_map: Dict[str, float]
    ) -> PredictiveSkillCommand:
        """Step-by-step micro-action mock oracle for Baseline comparison."""
        gx, gy = self.goal_xy_for_mock or (7.7, -3.2)
        dx, dy = gx - pose["x"], gy - pose["y"]
        dist = math.hypot(dx, dy)
        front_m = float(obstacle_map.get("front_m", 3.0))
        sid = f"mb_{self._call_counter:03d}"

        if dist < 1.05:
            return PredictiveSkillCommand(
                skill_id=sid,
                skill_type="STOP",
                params={},
                expected_outcome=ExpectedOutcome(
                    target_displacement_m=0.0,
                    expected_front_clearance_m=front_m,
                    trigger_condition="DISTANCE_REACHED",
                    timeout_sec=2.0,
                ),
                progress_summary="Goal reached.",
                is_task_complete=True,
            )

        if front_m < 0.55:
            return PredictiveSkillCommand(
                skill_id=sid,
                skill_type="BACKTRACK",
                params={"speed": 0.25},
                expected_outcome=ExpectedOutcome(
                    target_displacement_m=0.5,
                    expected_front_clearance_m=1.0,
                    trigger_condition="CLEARANCE_RESTORED",
                    timeout_sec=3.0,
                ),
                progress_summary="Backing up from obstacle.",
                is_task_complete=False,
            )

        if pose["y"] > -1.0 and abs(pose["x"] - gx) > 0.9:
            desired_yaw = 0.0
        else:
            desired_yaw = math.atan2(dy, dx)
        yaw_err_deg = math.degrees(self._wrap_angle(desired_yaw - pose["yaw"]))

        if abs(yaw_err_deg) > 28.0:
            step_turn = 45.0 if yaw_err_deg > 0 else -45.0
            return PredictiveSkillCommand(
                skill_id=sid,
                skill_type="TURN_TO_ANGLE",
                params={"target_yaw_deg": step_turn, "is_relative": 1.0},
                expected_outcome=ExpectedOutcome(
                    target_displacement_m=0.0,
                    expected_front_clearance_m=1.5,
                    trigger_condition="ANGLE_REACHED",
                    timeout_sec=3.0,
                ),
                progress_summary=f"Micro-turn {step_turn:+.0f} deg.",
                is_task_complete=False,
            )

        return PredictiveSkillCommand(
            skill_id=sid,
            skill_type="FOLLOW_CORRIDOR",
            params={"speed": 0.50},
            expected_outcome=ExpectedOutcome(
                target_displacement_m=0.65,
                expected_front_clearance_m=max(0.6, front_m - 0.65),
                trigger_condition="DISTANCE_REACHED",
                timeout_sec=3.0,
            ),
            progress_summary="Micro-step forward 0.65m.",
            is_task_complete=False,
        )

    @staticmethod
    def _extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
        if not text:
            return None
        # Strip markdown fences if present
        cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        # Fallback: find first balanced {...}
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(cleaned[start : end + 1])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
        return None

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi
