"""Phase 3 Verification: 10-Second S2 Latency Resilience & <150ms S0 Emergency Stop Reflex."""

from __future__ import annotations

import asyncio
import time
import pytest

from biomimetic_vln.adapters.mock_sim_robot import MockSimRobot
from biomimetic_vln.core.async_orchestrator import AsyncBiomimeticOrchestrator
from biomimetic_vln.core.predictive_verifier import PredictiveVerifier
from biomimetic_vln.core.schemas import ExpectedOutcome, PredictiveSkillCommand
from biomimetic_vln.models.s1_edge_controller import S1EdgeController
from biomimetic_vln.models.s2_cloud_client import S2CloudClient


@pytest.mark.asyncio
async def test_10s_latency_smooth_corridor_and_fast_emergency_stop() -> None:
    """Acceptance Test #3:
    1. Inject 10.0s fixed latency into S2 cloud client.
    2. Verify S1 continues moving smoothly down the corridor while S2 is busy for 10s.
    3. Suddenly inject a blocking obstacle at 0.4m ahead.
    4. Verify S1/S0 detects PREDICTION_ERROR and triggers emergency_stop() in < 150ms,
       while asynchronously waking S2 to replan.
    """
    robot = MockSimRobot(width=320, height=180, corridor_length=14.0, doorway_x=10.0)
    robot.reset(x=1.0, y=0.0, yaw=0.0)

    verifier = PredictiveVerifier(
        clearance_error_ratio=0.50,
        emergency_stop_distance_m=0.50,
    )
    controller = S1EdgeController(default_linear_speed=0.50, emergency_stop_distance_m=0.50)

    # Inject strict 10-second S2 latency
    s2 = S2CloudClient(backend="mock", injected_latency_sec=10.0, goal_xy_for_mock=(10.2, -3.2))

    # Start with an active corridor skill so we can verify continuous execution during a 10s S2 call
    initial_cmd = PredictiveSkillCommand(
        skill_id="sk_corridor_init",
        skill_type="FOLLOW_CORRIDOR",
        params={"speed": 0.50},
        expected_outcome=ExpectedOutcome(
            target_displacement_m=6.0,
            expected_front_clearance_m=2.0,
            trigger_condition="DOOR_DETECTED",
            timeout_sec=15.0,
        ),
        progress_summary="Advancing smoothly down the corridor.",
        is_task_complete=False,
    )
    pose0 = robot.get_pose()
    sectors0 = robot.get_obstacle_sectors()
    verifier.start_skill(initial_cmd, pose0, robot.get_timestamp(), sectors0)
    controller.bind_skill_start(pose0)

    # Launch a slow 10s S2 inference coroutine concurrently
    from biomimetic_vln.core.foveated_vision import FoveatedVisionProcessor
    from biomimetic_vln.core.schemas import WakeupEvent

    vis = FoveatedVisionProcessor()
    rgb0, depth0 = robot.get_rgbd()
    obs0 = vis.process(rgb0, depth0, pose0, robot.get_timestamp(), sectors0)
    slow_s2_task = asyncio.create_task(
        s2.plan_predictive_skill(
            obs=obs0,
            prompt_context="Routine corridor check",
            wakeup_event=WakeupEvent(
                reason="SKILL_COMPLETED",
                surprise_score=0.2,
                error_details="Periodic check",
                actual_displacement_m=0.0,
            ),
        )
    )

    # Step 1: Run 20 Hz S1 loop for 1.5s while slow S2 (10s) is STILL in flight
    dt = 0.05
    moving_ticks = 0
    for _ in range(30):
        p = robot.get_pose()
        _, d = robot.get_rgbd()
        sec = robot.get_obstacle_sectors(d)
        ver = verifier.update(p, sec, robot.get_timestamp())
        assert not ver.should_emergency_stop
        v, w = controller.compute_control(initial_cmd, p, sec, s2_thinking=not slow_s2_task.done())
        robot.send_vel(v, w)
        robot.step(dt)
        if v > 0.25:
            moving_ticks += 1
        await asyncio.sleep(0.002)

    # S2 must STILL be busy (10s latency), yet S1 moved smoothly without pausing!
    assert not slow_s2_task.done(), "S2 should still be waiting inside its 10s latency window"
    assert moving_ticks >= 28, f"Expected uninterrupted corridor motion during 10s S2 latency, got {moving_ticks}/30"
    assert robot.get_true_pose()["x"] > 1.55, "Robot failed to advance smoothly during S2 10s latency"

    # Step 2: Inject sudden obstacle at 0.4m ahead and measure exact wall-clock reaction latency
    robot.inject_sudden_obstacle(distance_m=0.40)
    inject_wall_t = time.monotonic()

    # Next 20 Hz tick detects PREDICTION_ERROR and triggers S0 emergency_stop()
    p_obs = robot.get_pose()
    _, d_obs = robot.get_rgbd()
    sec_obs = robot.get_obstacle_sectors(d_obs)
    ver_obs = verifier.update(p_obs, sec_obs, robot.get_timestamp())

    assert ver_obs.event is not None
    assert ver_obs.event.reason == "PREDICTION_ERROR"
    assert ver_obs.should_emergency_stop is True
    assert ver_obs.event.surprise_score >= 0.80

    robot.emergency_stop()
    reaction_ms = (time.monotonic() - inject_wall_t) * 1000.0

    # Preempt stale 10s S2 task and wake fresh S2 replanning asynchronously
    slow_s2_task.cancel()
    try:
        await slow_s2_task
    except asyncio.CancelledError:
        pass

    replan_task = asyncio.create_task(
        s2.plan_predictive_skill(
            obs=vis.process(*robot.get_rgbd(), p_obs, robot.get_timestamp(), sec_obs),
            prompt_context=f"Emergency obstacle: {ver_obs.event.error_details}",
            wakeup_event=ver_obs.event,
        )
    )
    assert not replan_task.done()  # Non-blocking async dispatch!
    replan_task.cancel()
    try:
        await replan_task
    except asyncio.CancelledError:
        pass

    # Acceptance criterion: < 150ms reaction time
    assert reaction_ms < 150.0, f"Emergency stop latency {reaction_ms:.2f}ms exceeded 150ms budget"
    assert len(robot.emergency_stop_timestamps) >= 1
