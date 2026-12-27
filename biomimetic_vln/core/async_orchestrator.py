"""Asynchronous Dual-System (S2-S1-S0) Orchestrator & Controlled Ablation Runners.

Implements:
1. AsyncBiomimeticOrchestrator:
   - S1/S0 Control Loop runs non-blockingly at 20 Hz via asyncio.
   - S2 VLM Inference runs asynchronously in a background coroutine task.
   - During safe execution, S1 continues smooth closed-loop motion while S2 infers.
   - On high-risk PREDICTION_ERROR (e.g., sudden obstacle at 0.4m), S0 executes
     robot.emergency_stop() within a single tick (<50ms, strictly <150ms), preempts
     any stale S2 request, and wakes S2 with a high-surprise event.
   - Supports ablation toggles: `use_foveated_vision`, `use_bounded_memory`, `use_predictive_async`.
2. SyncBaselineOrchestrator:
   - Stop-and-think synchronous baseline: sends full-resolution images + up to 8-frame
     sliding visual history on every micro-step, halting the robot during every VLM call.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Tuple

from biomimetic_vln.adapters.base_robot import BaseRobot
from biomimetic_vln.core.adaptive_scheduler import AdaptiveLookaheadScheduler
from biomimetic_vln.core.foveated_vision import FoveatedVisionProcessor, encode_image_b64
from biomimetic_vln.core.memory_manager import BiomimeticMemoryManager
from biomimetic_vln.core.predictive_verifier import PredictiveVerifier
from biomimetic_vln.core.schemas import (
    EpisodeMetrics,
    PredictiveSkillCommand,
    S2CallMetrics,
    WakeupEvent,
)
from biomimetic_vln.models.s1_edge_controller import S1EdgeController
from biomimetic_vln.models.s2_cloud_client import S2CloudClient, S2InferenceOutput


class SimClockCall:
    """An S2 call whose measured latency is replayed on the simulation clock.

    The request is awaited in full while the simulator is paused, then its result is withheld until
    `ready_at` simulated seconds. The robot therefore experiences exactly the measured API latency,
    but host-side rendering speed and parallel runs cannot change the outcome.
    """

    def __init__(self, out: S2InferenceOutput, ready_at: float, clock: Callable[[], float]) -> None:
        self._out = out
        self._ready_at = float(ready_at)
        self._clock = clock
        self._cancelled = False

    def done(self) -> bool:
        return self._cancelled or self._clock() >= self._ready_at - 1e-9

    def cancel(self) -> None:
        self._cancelled = True

    def result(self) -> S2InferenceOutput:
        if self._cancelled:
            raise asyncio.CancelledError
        return self._out

    def __await__(self):
        async def _get() -> S2InferenceOutput:
            return self.result()

        return _get().__await__()


class AsyncBiomimeticOrchestrator:
    """Non-blocking S2-S1-S0 event-driven navigation orchestrator."""

    def __init__(
        self,
        robot: BaseRobot,
        s2_client: S2CloudClient,
        vision: Optional[FoveatedVisionProcessor] = None,
        memory: Optional[BiomimeticMemoryManager] = None,
        verifier: Optional[PredictiveVerifier] = None,
        controller: Optional[S1EdgeController] = None,
        control_hz: float = 20.0,
        use_foveated_vision: bool = True,
        use_bounded_memory: bool = True,
        use_async_execution: bool = True,
        full_image_resize: Optional[Tuple[int, int]] = None,
        unbounded_history_frames: int = 8,
        goal_success_radius_m: float = 1.2,
        auto_stop_on_goal: bool = True,
        method_name: str = "Ours (Biomimetic S2-S1-S0)",
        lookahead_mode: str = "adaptive",
        fixed_lookahead_alpha: float = 0.45,
        scheduler: Optional[AdaptiveLookaheadScheduler] = None,
        latency_clock: str = "wall",
        count_cancelled_calls: bool = False,
        history_includes_skills: bool = False,
    ) -> None:
        # True adds each executed skill to the full-text history; bounded memory already records it
        self.history_includes_skills = history_includes_skills
        # True charges cancelled speculative calls to max_s2_calls, as the API provider does
        self.count_cancelled_calls = count_cancelled_calls
        if latency_clock not in ("wall", "sim"):
            raise ValueError("latency_clock must be 'wall' or 'sim'")
        self.latency_clock = latency_clock
        # Every launched call, including cancelled speculative ones (complete only with the sim clock)
        self.last_episode_launched: List[S2InferenceOutput] = []
        self.last_episode_termination: str = ""
        self.robot = robot
        self.s2_client = s2_client
        self.vision = vision or FoveatedVisionProcessor()
        self.memory = memory or BiomimeticMemoryManager()
        self.verifier = verifier or PredictiveVerifier()
        self.controller = controller or S1EdgeController()
        self.control_hz = control_hz
        self.dt = 1.0 / control_hz

        # Ablation flags
        self.use_foveated_vision = use_foveated_vision
        self.use_bounded_memory = use_bounded_memory
        self.use_async_execution = use_async_execution
        self.full_image_resize = full_image_resize
        self.unbounded_history_frames = unbounded_history_frames
        self.goal_success_radius_m = goal_success_radius_m
        self.auto_stop_on_goal = auto_stop_on_goal
        self.method_name = method_name
        self.lookahead_mode = lookahead_mode
        self.fixed_lookahead_alpha = fixed_lookahead_alpha
        self.scheduler = scheduler or AdaptiveLookaheadScheduler()
        self.last_episode_preempted_calls = 0
        self.last_episode_alphas: List[float] = []
        self.last_episode_min_dist_m: float = float("inf")
        self.last_episode_stopped_by_s2: bool = False

    async def run_episode(
        self,
        instruction: str,
        scene_name: str = "mock_corridor",
        episode_id: str = "ep_001",
        max_sim_time_sec: float = 90.0,
        max_s2_calls: int = 40,
        geodesic_optimal_m: float = 10.0,
        goal_hint_fn: Optional[Callable[[Dict[str, float]], str]] = None,
        tick_hook: Optional[Callable[[float, Dict[str, float], BaseRobot], None]] = None,
        real_time_sleep: bool = False,
        state_callback: Optional[Callable[[Dict[str, object]], None]] = None,
    ) -> EpisodeMetrics:
        """Run a full navigation episode and return comprehensive quantitative metrics."""
        self.memory.reset()
        self.last_episode_launched = []
        self.last_episode_termination = ""
        self.last_episode_preempted_calls = 0
        self.last_episode_alphas = []
        init_d = self.robot.get_distance_to_goal()
        self.last_episode_min_dist_m = float(init_d) if init_d is not None else float("inf")
        self.last_episode_stopped_by_s2 = False
        wall_t0 = time.monotonic()
        sim_elapsed = 0.0
        moving_time = 0.0
        idle_wait_time = 0.0
        skill_start_sim_t = 0.0
        last_obs_ref: List[object] = [None]
        last_alpha_val: List[float] = [0.45]

        active_command: Optional[PredictiveSkillCommand] = None
        s2_task: Optional[asyncio.Task] = None
        pending_event: Optional[WakeupEvent] = None
        s0_halted = False
        emergency_stops = 0
        recovery_attempts = 0
        recovery_successes = 0
        awaiting_recovery_clear = False
        reaction_ms_list: List[float] = []
        call_logs: List[S2CallMetrics] = []

        # For unbounded-memory ablation
        unbounded_text_log: List[str] = []
        unbounded_image_history: Deque[Tuple[str, int, int]] = deque(maxlen=self.unbounded_history_frames)

        # Trigger initial boot wakeup to S2
        init_event = WakeupEvent(
            reason="INITIAL_BOOT",
            surprise_score=0.80,
            error_details="Episode started; requesting initial navigation skill.",
            actual_displacement_m=0.0,
            timestamp=self.robot.get_timestamp(),
            pose=self.robot.get_pose(),
        )

        async def launch_s2(evt: WakeupEvent):
            rgb, depth = self.robot.get_rgbd()
            pose = self.robot.get_pose()
            sectors = self.robot.get_obstacle_sectors(depth)
            obs = self.vision.process(
                rgb=rgb,
                depth=depth,
                pose=pose,
                timestamp=self.robot.get_timestamp(),
                local_obstacle_map=sectors,
            )
            self.memory.update_sensory(obs)
            last_obs_ref[0] = obs

            if self.use_bounded_memory:
                traveled = getattr(self.robot, "get_path_length", lambda: 0.0)()
                ctx = self.memory.build_prompt_context(
                    instruction, current_event=evt, current_obs=obs, path_length_m=float(traveled)
                )
            else:
                unbounded_text_log.append(
                    f"[Step {len(unbounded_text_log)+1}] pose=({pose['x']:.2f},{pose['y']:.2f},{pose['yaw']:.2f}) "
                    f"clear={sectors} event={evt.reason}:{evt.error_details}"
                )
                if self.history_includes_skills and active_command is not None:
                    unbounded_text_log[-1] += (
                        f" after {active_command.skill_type}"
                        f"(d={active_command.expected_outcome.target_displacement_m:.1f}m): "
                        f"{active_command.progress_summary}"
                    )
                ctx = f"TASK INSTRUCTION: {instruction}\nFULL HISTORY:\n" + "\n".join(unbounded_text_log)

            extra_imgs: Optional[List[Tuple[str, int, int]]] = None
            use_fov = self.use_foveated_vision
            if not self.use_foveated_vision:
                h, w = rgb.shape[:2]
                target_sz = self.full_image_resize or (w, h)
                b64 = encode_image_b64(rgb, size=target_sz, quality=80)
                if not self.use_bounded_memory:
                    unbounded_image_history.append((b64, target_sz[0], target_sz[1]))
                    extra_imgs = list(unbounded_image_history)
                else:
                    extra_imgs = [(b64, target_sz[0], target_sz[1])]
                use_fov = False
            elif not self.use_bounded_memory:
                # Even with foveated current frame, unbounded ablation appends raw history
                h, w = rgb.shape[:2]
                target_sz = self.full_image_resize or (min(w, 320), min(h, 240))
                b64 = encode_image_b64(rgb, size=target_sz, quality=75)
                unbounded_image_history.append((b64, target_sz[0], target_sz[1]))
                extra_imgs = list(unbounded_image_history)[:-1]

            hint = goal_hint_fn(pose) if goal_hint_fn is not None else None
            task = asyncio.create_task(
                self.s2_client.plan_predictive_skill(
                    obs=obs,
                    prompt_context=ctx,
                    wakeup_event=evt,
                    extra_images_b64=extra_imgs,
                    use_foveated_images=use_fov,
                    goal_hint=hint,
                )
            )
            if self.latency_clock == "wall":
                return task
            out = await task
            self.last_episode_launched.append(out)
            return SimClockCall(out, sim_elapsed + out.latency_sec, lambda: sim_elapsed)

        pending_event = init_event
        s2_task = await launch_s2(init_event)

        # Wait synchronously for the very first command only (robot hasn't started moving yet)
        if not self.use_async_execution:
            out: S2InferenceOutput = await s2_task
            s2_task = None
            active_command = out.command
            pose = self.robot.get_pose()
            sectors = self.robot.get_obstacle_sectors()
            self.verifier.start_skill(active_command, pose, self.robot.get_timestamp(), sectors)
            self.controller.bind_skill_start(pose)
            self.memory.record_transition(init_event, active_command, pose)
            self._log_call(call_logs, init_event.reason, out)
            idle_wait_time += out.latency_sec
            sim_elapsed += out.latency_sec

        done_by_goal = False
        done_by_s2 = False
        skill_finished_awaiting_s2 = False
        lookahead_fired_for_skill = False

        def calls_used() -> int:
            return len(call_logs) + (self.last_episode_preempted_calls if self.count_cancelled_calls else 0)

        while sim_elapsed < max_sim_time_sec and calls_used() < max_s2_calls:
            tick_wall_start = time.monotonic()
            pose = self.robot.get_pose()

            # Optional external hook (e.g., inject sudden obstacle at specific x/time)
            if tick_hook is not None:
                tick_hook(sim_elapsed, pose, self.robot)

            # Check simulator goal arrival (optional; disabled in strict VLN-CE explicit-STOP mode)
            dist_goal = self.robot.get_distance_to_goal()
            if dist_goal is not None:
                if float(dist_goal) < self.last_episode_min_dist_m:
                    self.last_episode_min_dist_m = float(dist_goal)
                if self.auto_stop_on_goal and dist_goal <= self.goal_success_radius_m:
                    self.robot.emergency_stop()
                    done_by_goal = True
                    break

            # 1. Check if background S2 coroutine finished
            if s2_task is not None and s2_task.done():
                try:
                    out = s2_task.result()
                    s2_task = None
                    self.scheduler.observe_latency(out.latency_sec)
                    if active_command is not None:
                        self.scheduler.observe_skill_outcome(sim_elapsed - skill_start_sim_t, was_preempted=False)
                    active_command = out.command
                    skill_start_sim_t = sim_elapsed
                    s0_halted = False
                    skill_finished_awaiting_s2 = False
                    lookahead_fired_for_skill = False
                    if awaiting_recovery_clear and active_command.skill_type in ("BACKTRACK", "TURN_TO_ANGLE"):
                        recovery_successes += 1
                        awaiting_recovery_clear = False

                    sectors_now = self.robot.get_obstacle_sectors()
                    self.verifier.start_skill(active_command, pose, self.robot.get_timestamp(), sectors_now)
                    self.controller.bind_skill_start(pose)
                    if pending_event is not None:
                        self.memory.record_transition(pending_event, active_command, pose)
                        self._log_call(call_logs, pending_event.reason, out)
                    pending_event = None

                    if active_command.is_task_complete or active_command.skill_type == "STOP":
                        self.robot.emergency_stop()
                        done_by_s2 = True
                        break
                except asyncio.CancelledError:
                    s2_task = None

            # 2. Sense & Run 20 Hz Predictive Verifier (uses fast depth/lidar sector readout)
            sectors = self.robot.get_obstacle_sectors()
            ver = self.verifier.update(pose=pose, obstacle_sectors=sectors, timestamp=self.robot.get_timestamp())

            # 2b. Risk-Aware Adaptive (or Fixed) Anticipatory Lookahead Pipelining:
            #     Dynamically computes alpha* from online latency CDF F_hat_L and preemption hazard mu_hat.
            if (
                self.use_async_execution
                and self.lookahead_mode != "none"
                and active_command is not None
                and active_command.skill_type in ("FOLLOW_CORRIDOR", "APPROACH_ROI")
                and s2_task is None
                and not s0_halted
                and not lookahead_fired_for_skill
                and ver.event is None
                and calls_used() < max_s2_calls
                and active_command.expected_outcome.target_displacement_m >= 1.2
            ):
                if self.lookahead_mode == "adaptive":
                    speed_est = max(0.25, float(active_command.params.get("speed", self.controller.default_linear_speed)))
                    t_skill = active_command.expected_outcome.target_displacement_m / speed_est
                    clutter_boost = 0.20 if min(sectors["left_m"], sectors["right_m"]) < 0.72 else 0.0
                    dec = self.scheduler.compute_optimal_alpha(t_skill, local_hazard_boost=clutter_boost)
                    alpha_trig = dec.alpha
                else:
                    alpha_trig = self.fixed_lookahead_alpha

                if alpha_trig < 0.99 and ver.actual_displacement_m >= alpha_trig * active_command.expected_outcome.target_displacement_m:
                    lookahead_fired_for_skill = True
                    last_alpha_val[0] = float(alpha_trig)
                    self.last_episode_alphas.append(alpha_trig)
                    pending_event = WakeupEvent(
                        reason="SKILL_COMPLETED",
                        surprise_score=0.20,
                        error_details=(
                            f"Anticipatory lookahead (alpha={alpha_trig:.2f}) at {ver.actual_displacement_m:.2f}m / "
                            f"{active_command.expected_outcome.target_displacement_m:.2f}m"
                        ),
                        actual_displacement_m=round(ver.actual_displacement_m, 3),
                        timestamp=self.robot.get_timestamp(),
                        pose=dict(pose),
                    )
                    s2_task = await launch_s2(pending_event)

            # 3. Handle S0 Emergency Reflex & High-Risk Preemption
            if ver.should_emergency_stop and not s0_halted:
                self.robot.emergency_stop()
                reaction_ms = (time.monotonic() - tick_wall_start) * 1000.0
                reaction_ms_list.append(reaction_ms)
                s0_halted = True
                skill_finished_awaiting_s2 = False
                emergency_stops += 1
                recovery_attempts += 1
                awaiting_recovery_clear = True
                self.scheduler.observe_skill_outcome(sim_elapsed - skill_start_sim_t, was_preempted=True)

                # Preempt stale S2 call immediately so new obstacle observation is sent right away
                if s2_task is not None and not s2_task.done():
                    self.last_episode_preempted_calls += 1
                    s2_task.cancel()
                    try:
                        await s2_task
                    except asyncio.CancelledError:
                        pass
                    s2_task = None

                if ver.event is not None and calls_used() < max_s2_calls:
                    pending_event = ver.event
                    s2_task = await launch_s2(ver.event)
                    if not self.use_async_execution:
                        out = await s2_task
                        s2_task = None
                        idle_wait_time += out.latency_sec
                        sim_elapsed += out.latency_sec
                        active_command = out.command
                        s0_halted = False
                        if awaiting_recovery_clear and active_command.skill_type in ("BACKTRACK", "TURN_TO_ANGLE"):
                            recovery_successes += 1
                            awaiting_recovery_clear = False
                        self.verifier.start_skill(active_command, pose, self.robot.get_timestamp(), sectors)
                        self.controller.bind_skill_start(pose)
                        self.memory.record_transition(pending_event, active_command, pose)
                        self._log_call(call_logs, pending_event.reason, out)
                        pending_event = None
                        if active_command.is_task_complete or active_command.skill_type == "STOP":
                            self.robot.emergency_stop()
                            done_by_s2 = True
                            break

            elif ver.event is not None:
                if ver.event.reason in ("SKILL_COMPLETED", "TOPOLOGY_CHANGE", "STUCK_TIMEOUT"):
                    # Avoid overshooting a completed turn or junction while waiting for S2
                    if active_command is not None and active_command.skill_type in ("TURN_TO_ANGLE", "BACKTRACK", "STOP"):
                        skill_finished_awaiting_s2 = True
                    elif ver.event.reason in ("TOPOLOGY_CHANGE", "STUCK_TIMEOUT"):
                        skill_finished_awaiting_s2 = True
                    elif ver.actual_displacement_m >= active_command.expected_outcome.target_displacement_m + 0.35:
                        skill_finished_awaiting_s2 = True

                if s2_task is None and calls_used() < max_s2_calls:
                    pending_event = ver.event
                    s2_task = await launch_s2(ver.event)
                    if not self.use_async_execution:
                        # Synchronous ablation: halt while waiting for S2
                        self.robot.send_vel(0.0, 0.0)
                        out = await s2_task
                        s2_task = None
                        idle_wait_time += out.latency_sec
                        sim_elapsed += out.latency_sec
                        active_command = out.command
                        skill_finished_awaiting_s2 = False
                        self.verifier.start_skill(active_command, pose, self.robot.get_timestamp(), sectors)
                        self.controller.bind_skill_start(pose)
                        self.memory.record_transition(pending_event, active_command, pose)
                        self._log_call(call_logs, pending_event.reason, out)
                        pending_event = None
                        if active_command.is_task_complete or active_command.skill_type == "STOP":
                            self.robot.emergency_stop()
                            done_by_s2 = True
                            break

            # 4. Execute S1 Edge Controller at 20 Hz
            s2_busy = s2_task is not None and not s2_task.done()
            v, w = self.controller.compute_control(
                command=active_command,
                pose=pose,
                obstacle_sectors=sectors,
                s2_thinking=s2_busy,
                s0_halted=(s0_halted or skill_finished_awaiting_s2),
            )
            self.robot.send_vel(v, w)
            self.robot.step(self.dt)
            sim_elapsed += self.dt

            if abs(v) > 0.02 or abs(w) > 0.05:
                moving_time += self.dt
            else:
                idle_wait_time += self.dt

            if state_callback is not None:
                state_callback(
                    {
                        "sim_time": sim_elapsed,
                        "pose": self.robot.get_pose(),
                        "v": v,
                        "w": w,
                        "s2_busy": s2_busy,
                        "s0_halted": s0_halted,
                        "skill_type": active_command.skill_type if active_command is not None else "INIT",
                        "progress_summary": active_command.progress_summary if active_command is not None else "",
                        "s2_calls": len(call_logs),
                        "total_tokens": sum(c.prompt_tokens + c.completion_tokens for c in call_logs),
                        "moving_time": moving_time,
                        "idle_wait_time": idle_wait_time,
                        "alpha": last_alpha_val[0],
                        "mu_hat": float(self.scheduler.estimated_hazard_rate),
                        "sectors": sectors,
                        "obs": last_obs_ref[0],
                        "dist_goal": dist_goal,
                    }
                )

            if real_time_sleep:
                rem = self.dt - (time.monotonic() - tick_wall_start)
                if rem > 0:
                    await asyncio.sleep(rem)
            elif self.latency_clock == "wall":
                # Yield to asyncio event loop so background S2 task runs concurrently
                await asyncio.sleep(0.002)

        self.last_episode_termination = (
            "goal_radius" if done_by_goal else "s2_stop" if done_by_s2
            else "time_budget" if sim_elapsed >= max_sim_time_sec else "call_budget"
        )

        # Clean up any inflight S2 task
        if s2_task is not None and not s2_task.done():
            s2_task.cancel()
            try:
                await s2_task
            except asyncio.CancelledError:
                pass

        self.robot.emergency_stop()
        total_wall = time.monotonic() - wall_t0
        final_dist = self.robot.get_distance_to_goal()
        final_dist_m = float(final_dist) if final_dist is not None else 0.0
        if final_dist_m < self.last_episode_min_dist_m:
            self.last_episode_min_dist_m = final_dist_m
        self.last_episode_stopped_by_s2 = done_by_s2
        if self.auto_stop_on_goal:
            success = done_by_goal or (done_by_s2 and final_dist_m <= self.goal_success_radius_m + 0.3)
        else:
            success = done_by_s2 and (final_dist_m <= self.goal_success_radius_m)
        path_len = getattr(self.robot, "get_path_length", lambda: moving_time * 0.4)()
        spl = (
            (geodesic_optimal_m / max(geodesic_optimal_m, path_len, 1e-6))
            if success
            else 0.0
        )

        return EpisodeMetrics(
            method_name=self.method_name,
            scene_name=scene_name,
            episode_id=episode_id,
            instruction=instruction,
            success=success,
            spl=round(float(spl), 4),
            distance_to_goal_m=round(final_dist_m, 3),
            geodesic_optimal_m=round(float(geodesic_optimal_m), 3),
            path_length_m=round(float(path_len), 3),
            total_wall_time_sec=round(total_wall, 3),
            total_sim_time_sec=round(sim_elapsed, 3),
            moving_time_sec=round(moving_time, 3),
            idle_wait_time_sec=round(idle_wait_time, 3),
            s2_api_calls=len(call_logs),
            total_prompt_tokens=sum(c.prompt_tokens for c in call_logs),
            total_completion_tokens=sum(c.completion_tokens for c in call_logs),
            total_vision_tokens_est=sum(c.vision_tokens_est for c in call_logs),
            total_tokens=sum(c.prompt_tokens + c.completion_tokens for c in call_logs),
            peak_prompt_tokens=max((c.prompt_tokens for c in call_logs), default=0),
            collisions=self.robot.get_collision_count(),
            emergency_stops=emergency_stops,
            emergency_reaction_ms=[round(x, 2) for x in reaction_ms_list],
            recovery_attempts=recovery_attempts,
            recovery_successes=recovery_successes,
            total_cost_usd=round(sum(c.cost_usd for c in call_logs), 6),
            call_logs=call_logs,
        )

    @staticmethod
    def _log_call(logs: List[S2CallMetrics], reason: str, out: S2InferenceOutput) -> None:
        logs.append(
            S2CallMetrics(
                call_index=len(logs) + 1,
                wakeup_reason=reason,
                latency_sec=round(out.latency_sec, 4),
                prompt_tokens=out.prompt_tokens,
                completion_tokens=out.completion_tokens,
                vision_tokens_est=out.vision_tokens_est,
                prompt_chars=out.prompt_chars,
                num_images=out.num_images,
                total_image_pixels=out.total_image_pixels,
                skill_type=out.command.skill_type,
                json_parse_fallback=out.used_fallback,
                cost_usd=round(out.cost_usd, 6),
                reasoning_tokens=out.reasoning_tokens,
            )
        )


class SyncBaselineOrchestrator:
    """Stop-and-think Baseline: Full-res image + 8-frame history + step-by-step VLM control."""

    def __init__(
        self,
        robot: BaseRobot,
        s2_client: S2CloudClient,
        controller: Optional[S1EdgeController] = None,
        control_hz: float = 20.0,
        history_frames: int = 8,
        image_resize: Optional[Tuple[int, int]] = None,
        goal_success_radius_m: float = 1.2,
        auto_stop_on_goal: bool = True,
        method_name: str = "Baseline (Full-Img + 8-Frame + Sync)",
        matched_safety: bool = False,
        emergency_stop_distance_m: float = 0.48,
    ) -> None:
        # matched_safety=False reproduces the submitted paper's baseline: S0 off, steps that end
        # 0.15 m early, and no time budget. True applies the same S0 reflex as the proposed method,
        # and makes a commanded step cover its stated distance.
        self.matched_safety = matched_safety
        self.emergency_stop_distance_m = emergency_stop_distance_m
        self.last_episode_launched: List[S2InferenceOutput] = []
        self.last_episode_termination: str = ""
        self.robot = robot
        self.s2_client = s2_client
        self.controller = controller or S1EdgeController()
        self.control_hz = control_hz
        self.dt = 1.0 / control_hz
        self.history_frames = history_frames
        self.image_resize = image_resize
        self.goal_success_radius_m = goal_success_radius_m
        self.auto_stop_on_goal = auto_stop_on_goal
        self.method_name = method_name
        self.last_episode_min_dist_m: float = float("inf")
        self.last_episode_stopped_by_s2: bool = False

    async def run_episode(
        self,
        instruction: str,
        scene_name: str = "mock_corridor",
        episode_id: str = "ep_001",
        max_steps: int = 40,
        max_sim_time_sec: float = float("inf"),
        geodesic_optimal_m: float = 10.0,
        goal_hint_fn: Optional[Callable[[Dict[str, float]], str]] = None,
        tick_hook: Optional[Callable[[float, Dict[str, float], BaseRobot], None]] = None,
        state_callback: Optional[Callable[[Dict[str, object]], None]] = None,
    ) -> EpisodeMetrics:
        wall_t0 = time.monotonic()
        sim_elapsed = 0.0
        moving_time = 0.0
        idle_wait_time = 0.0
        init_d = self.robot.get_distance_to_goal()
        self.last_episode_min_dist_m = float(init_d) if init_d is not None else float("inf")
        self.last_episode_stopped_by_s2 = False

        frame_history: Deque[Tuple[str, int, int]] = deque(maxlen=self.history_frames)
        text_history: List[str] = []
        call_logs: List[S2CallMetrics] = []
        recovery_attempts = 0
        recovery_successes = 0
        done_by_goal = False
        done_by_s2 = False

        emergency_stops = 0
        self.last_episode_launched = []
        self.last_episode_termination = ""

        for step_idx in range(1, max_steps + 1):
            if sim_elapsed >= max_sim_time_sec:
                break
            pose = self.robot.get_pose()
            if tick_hook is not None:
                tick_hook(sim_elapsed, pose, self.robot)

            dist_goal = self.robot.get_distance_to_goal()
            if dist_goal is not None:
                if float(dist_goal) < self.last_episode_min_dist_m:
                    self.last_episode_min_dist_m = float(dist_goal)
                if self.auto_stop_on_goal and dist_goal <= self.goal_success_radius_m:
                    done_by_goal = True
                    break

            # Robot stops completely while querying S2 (stop-and-think paradigm)
            self.robot.send_vel(0.0, 0.0)
            rgb, depth = self.robot.get_rgbd()
            sectors = self.robot.get_obstacle_sectors(depth)
            h, w = rgb.shape[:2]
            sz = self.image_resize or (w, h)
            b64 = encode_image_b64(rgb, size=sz, quality=80)
            frame_history.append((b64, sz[0], sz[1]))

            was_blocked = sectors.get("front_m", 5.0) < 0.60
            if was_blocked:
                recovery_attempts += 1

            text_history.append(
                f"Step {step_idx}: pose=({pose['x']:.2f},{pose['y']:.2f},{pose['yaw']:.2f}), "
                f"clear={{front:{sectors['front_m']:.2f}m,left:{sectors['left_m']:.2f}m,right:{sectors['right_m']:.2f}m}}"
            )
            prompt = (
                f"TASK INSTRUCTION: {instruction}\n"
                f"HISTORY ({len(frame_history)} frames attached):\n" + "\n".join(text_history)
            )
            hint = goal_hint_fn(pose) if goal_hint_fn is not None else None

            out = await self.s2_client.plan_baseline_microstep(
                images_b64=list(frame_history),
                prompt_text=prompt,
                pose=pose,
                obstacle_map=sectors,
                goal_hint=hint,
            )
            self.last_episode_launched.append(out)
            if self.matched_safety:  # every matched method is told what it chose before
                text_history[-1] += f" -> {out.command.skill_type}: {out.command.progress_summary}"
            idle_wait_time += out.latency_sec
            sim_elapsed += out.latency_sec

            if state_callback is not None:
                # Sample wait frames during sync cloud stall so side-by-side videos reflect real idle freeze
                wait_samples = max(1, int(round(out.latency_sec * 4.0)))
                for wi in range(wait_samples):
                    state_callback(
                        {
                            "sim_time": sim_elapsed - out.latency_sec + (wi + 1) * (out.latency_sec / wait_samples),
                            "pose": pose,
                            "v": 0.0,
                            "w": 0.0,
                            "s2_busy": True,
                            "s0_halted": False,
                            "skill_type": "STOPPED (VLM WAIT)",
                            "progress_summary": out.command.progress_summary,
                            "s2_calls": step_idx,
                            "total_tokens": sum(c.prompt_tokens + c.completion_tokens for c in call_logs)
                            + out.prompt_tokens
                            + out.completion_tokens,
                            "moving_time": moving_time,
                            "idle_wait_time": idle_wait_time,
                            "alpha": 1.0,
                            "mu_hat": 0.0,
                            "sectors": sectors,
                            "obs": None,
                            "dist_goal": dist_goal,
                        }
                    )

            call_logs.append(
                S2CallMetrics(
                    call_index=step_idx,
                    wakeup_reason="SYNC_STEP",
                    latency_sec=round(out.latency_sec, 4),
                    prompt_tokens=out.prompt_tokens,
                    completion_tokens=out.completion_tokens,
                    vision_tokens_est=out.vision_tokens_est,
                    prompt_chars=out.prompt_chars,
                    num_images=out.num_images,
                    total_image_pixels=out.total_image_pixels,
                    skill_type=out.command.skill_type,
                    json_parse_fallback=out.used_fallback,
                    cost_usd=round(out.cost_usd, 6),
                    reasoning_tokens=out.reasoning_tokens,
                )
            )

            cmd = out.command
            if was_blocked and cmd.skill_type in ("BACKTRACK", "TURN_TO_ANGLE"):
                recovery_successes += 1

            if cmd.is_task_complete or cmd.skill_type == "STOP":
                done_by_s2 = True
                break

            if self.matched_safety and cmd.skill_type == "FOLLOW_CORRIDOR":
                cmd.params["speed"] = self.controller.default_linear_speed  # same cruise speed as ours

            # Execute one micro-step (S0 reflex active only when matched_safety=True)
            self.controller.bind_skill_start(pose)
            if self.matched_safety:
                verifier = PredictiveVerifier(
                    emergency_stop_distance_m=self.emergency_stop_distance_m,
                    distance_reached_tolerance_m=0.0,
                )
            else:
                verifier = PredictiveVerifier(emergency_stop_distance_m=0.05)  # no predictive S0 guard
            verifier.start_skill(cmd, pose, self.robot.get_timestamp(), sectors)

            step_ticks = int(min(cmd.expected_outcome.timeout_sec, 2.5) * self.control_hz)
            for _ in range(step_ticks):
                if sim_elapsed >= max_sim_time_sec:
                    break
                p_now = self.robot.get_pose()
                if tick_hook is not None:
                    tick_hook(sim_elapsed, p_now, self.robot)
                sec_now = self.robot.get_obstacle_sectors()
                ver = verifier.update(p_now, sec_now, self.robot.get_timestamp())
                if ver.event is not None and ver.event.reason == "SKILL_COMPLETED":
                    break
                if self.matched_safety and ver.should_emergency_stop:
                    self.robot.emergency_stop()
                    emergency_stops += 1
                    break
                v, w_cmd = self.controller.compute_control(cmd, p_now, sec_now)
                self.robot.send_vel(v, w_cmd)
                self.robot.step(self.dt)
                sim_elapsed += self.dt
                if not self.matched_safety or abs(v) > 0.02 or abs(w_cmd) > 0.05:
                    moving_time += self.dt
                else:
                    idle_wait_time += self.dt
                dg = self.robot.get_distance_to_goal()
                if dg is not None:
                    if float(dg) < self.last_episode_min_dist_m:
                        self.last_episode_min_dist_m = float(dg)
                    if self.auto_stop_on_goal and dg <= self.goal_success_radius_m:
                        done_by_goal = True
                        break
                if state_callback is not None:
                    state_callback(
                        {
                            "sim_time": sim_elapsed,
                            "pose": self.robot.get_pose(),
                            "v": v,
                            "w": w_cmd,
                            "s2_busy": False,
                            "s0_halted": False,
                            "skill_type": cmd.skill_type,
                            "progress_summary": cmd.progress_summary,
                            "s2_calls": len(call_logs),
                            "total_tokens": sum(c.prompt_tokens + c.completion_tokens for c in call_logs),
                            "moving_time": moving_time,
                            "idle_wait_time": idle_wait_time,
                            "alpha": 1.0,
                            "mu_hat": 0.0,
                            "sectors": sec_now,
                            "obs": None,
                            "dist_goal": dg,
                        }
                    )

            self.robot.send_vel(0.0, 0.0)
            if done_by_goal:
                break

        self.last_episode_termination = (
            "goal_radius" if done_by_goal else "s2_stop" if done_by_s2
            else "time_budget" if sim_elapsed >= max_sim_time_sec else "call_budget"
        )

        total_wall = time.monotonic() - wall_t0
        final_dist = self.robot.get_distance_to_goal()
        final_dist_m = float(final_dist) if final_dist is not None else 0.0
        if final_dist_m < self.last_episode_min_dist_m:
            self.last_episode_min_dist_m = final_dist_m
        self.last_episode_stopped_by_s2 = done_by_s2
        if self.auto_stop_on_goal:
            success = done_by_goal or (done_by_s2 and final_dist_m <= self.goal_success_radius_m + 0.3)
        else:
            success = done_by_s2 and (final_dist_m <= self.goal_success_radius_m)
        path_len = getattr(self.robot, "get_path_length", lambda: moving_time * 0.4)()
        spl = (geodesic_optimal_m / max(geodesic_optimal_m, path_len, 1e-6)) if success else 0.0

        return EpisodeMetrics(
            method_name=self.method_name,
            scene_name=scene_name,
            episode_id=episode_id,
            instruction=instruction,
            success=success,
            spl=round(float(spl), 4),
            distance_to_goal_m=round(final_dist_m, 3),
            geodesic_optimal_m=round(float(geodesic_optimal_m), 3),
            path_length_m=round(float(path_len), 3),
            total_wall_time_sec=round(total_wall, 3),
            total_sim_time_sec=round(sim_elapsed, 3),
            moving_time_sec=round(moving_time, 3),
            idle_wait_time_sec=round(idle_wait_time, 3),
            s2_api_calls=len(call_logs),
            total_prompt_tokens=sum(c.prompt_tokens for c in call_logs),
            total_completion_tokens=sum(c.completion_tokens for c in call_logs),
            total_vision_tokens_est=sum(c.vision_tokens_est for c in call_logs),
            total_tokens=sum(c.prompt_tokens + c.completion_tokens for c in call_logs),
            peak_prompt_tokens=max((c.prompt_tokens for c in call_logs), default=0),
            collisions=self.robot.get_collision_count(),
            emergency_stops=emergency_stops,
            emergency_reaction_ms=[],
            recovery_attempts=recovery_attempts,
            recovery_successes=recovery_successes,
            total_cost_usd=round(sum(c.cost_usd for c in call_logs), 6),
            call_logs=call_logs,
        )
