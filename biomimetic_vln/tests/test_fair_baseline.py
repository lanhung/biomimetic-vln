"""The matched comparison must really be matched, and the legacy behaviour must stay reproducible."""

import asyncio
import math

import pytest

from biomimetic_vln.adapters.mock_sim_robot import MockSimRobot
from biomimetic_vln.core.async_orchestrator import AsyncBiomimeticOrchestrator, SyncBaselineOrchestrator
from biomimetic_vln.models.s1_edge_controller import S1EdgeController
from biomimetic_vln.models.s2_cloud_client import S2CloudClient
from scripts.analyze_fair_benchmark import compare, holm, pool_models, sign_flip_p

SECTORS = {"front_m": 3.0, "left_m": 1.0, "right_m": 2.0}
TRUNCATED = "The robot should not STOP yet, the corridor is"


def control(**kw):
    return S2CloudClient(backend="control", matched_errors=True, **kw)


def robot():
    r = MockSimRobot(width=64, height=48, goal_xy=(9.0, 0.0))
    r.reset()
    return r


def ahead(_pose):
    return "FINAL GOAL COMPASS: roughly ahead"


def run(orch, **kw):
    return asyncio.run(orch.run_episode(instruction="go", goal_hint_fn=ahead, **kw))


def micro(r, client, matched=True, speed=0.55):
    return SyncBaselineOrchestrator(
        r, client, controller=S1EdgeController(default_linear_speed=speed), goal_success_radius_m=1.5, matched_safety=matched
    )


def test_truncated_text_is_not_a_stop_command_when_matched():
    legacy, _ = S2CloudClient(backend="mock")._parse_baseline_action(TRUNCATED, SECTORS)
    assert legacy.skill_type == "STOP"  # submitted behaviour
    cmd, flagged = S2CloudClient(backend="mock", matched_errors=True)._parse_baseline_action(TRUNCATED, SECTORS)
    assert cmd.skill_type != "STOP" and flagged


def test_real_stop_still_works_when_matched():
    raw = '{"action": "STOP", "progress_summary": "x", "is_task_complete": true}'
    cmd, flagged = S2CloudClient(backend="mock", matched_errors=True)._parse_baseline_action(raw, SECTORS)
    assert cmd.skill_type == "STOP" and not flagged


@pytest.mark.parametrize("matched,low,high", [(True, 0.55, 0.60), (False, 0.38, 0.45)])
def test_microstep_covers_commanded_distance_only_when_matched(matched, low, high):
    r = robot()
    run(micro(r, control(), matched), max_steps=1)
    assert low - 1e-6 <= r.get_path_length() <= high


def test_microstep_obeys_time_budget():
    m = run(micro(robot(), control(control_policy="stand_still")), max_steps=1000, max_sim_time_sec=20.0)
    assert m.total_sim_time_sec <= 20.0 + 1.1 + 0.05  # at most one call past the limit


def test_microstep_s0_stops_before_obstacle_when_matched():
    r = robot()
    orch = micro(r, control())

    def hook(_t, pose, rob):
        if pose["x"] > 2.0 and not rob._dynamic_obstacles:
            rob.inject_sudden_obstacle(0.6)

    m = run(orch, max_steps=12, tick_hook=hook)
    assert m.emergency_stops >= 1 and m.collisions == 0


def test_sim_clock_ignores_host_speed_and_replays_latency():
    def once(latency):
        r = robot()
        orch = AsyncBiomimeticOrchestrator(
            r, control(control_latency_sec=latency), goal_success_radius_m=1.5, latency_clock="sim",
            controller=S1EdgeController(default_linear_speed=0.55),
        )
        m = run(orch, max_sim_time_sec=60.0)
        return m.success, round(m.total_sim_time_sec, 6), len(orch.last_episode_launched)

    assert once(2.0) == once(2.0)
    assert once(10.0)[1] > once(2.0)[1]


def test_cancelled_calls_are_charged_when_matched():
    r = robot()
    orch = AsyncBiomimeticOrchestrator(
        r, control(control_latency_sec=3.0), goal_success_radius_m=0.1, latency_clock="sim", count_cancelled_calls=True,
        controller=S1EdgeController(default_linear_speed=0.55),
    )
    run(orch, max_s2_calls=5, max_sim_time_sec=300.0)
    assert len(orch.last_episode_launched) <= 5
    assert orch.last_episode_termination


@pytest.mark.parametrize("interface", ["micro", "skill"])
def test_full_history_baselines_are_told_their_previous_choices(interface):
    client = control()
    seen = []
    name = "plan_baseline_microstep" if interface == "micro" else "plan_predictive_skill"
    original = getattr(client, name)

    async def spy(*args, **kw):
        seen.append(str(args) + str(kw))
        return await original(*args, **kw)

    setattr(client, name, spy)
    if interface == "micro":
        run(micro(robot(), client), max_steps=3)
    else:
        orch = AsyncBiomimeticOrchestrator(
            robot(), client, use_bounded_memory=False, use_foveated_vision=False, use_async_execution=False,
            latency_clock="sim", history_includes_skills=True, goal_success_radius_m=0.1,
        )
        run(orch, max_s2_calls=3, max_sim_time_sec=60.0)
    assert "FOLLOW_CORRIDOR" not in seen[0] and "FOLLOW_CORRIDOR" in seen[1]


def test_statistics():
    assert sign_flip_p([1, 1, 1, 1, 1]) == pytest.approx(2 / 32)
    assert sign_flip_p([0, 0]) == 1.0
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    runs = [dict(variant=v, episode_id=str(e), success=v == "a") for v in "ab" for e in range(3) for _ in range(10)]
    c = compare(runs, "a", "b")
    assert c["routes"] == 3 and c["p"] == pytest.approx(0.25)  # 10 repeats do not create 30 routes
    with pytest.raises(ValueError):
        compare(runs[:-10], "a", "b")
    assert math.isclose(c["diff"], 1.0)


def test_pooling_keeps_controls_separate_and_rejects_unbalanced_routes():
    def r(policy, e, ok):
        return dict(policy=policy, variant="ours", episode_id=e, success=ok)

    runs = [r(p, e, p != "compass_rule") for p in ("m1", "m2", "compass_rule") for e in "xyz"]
    c = compare(pool_models(runs), "ours", "ours@compass_rule")
    assert c["routes"] == 3 and c["diff"] == 1.0
    with pytest.raises(ValueError):
        pool_models(runs[:-1])
