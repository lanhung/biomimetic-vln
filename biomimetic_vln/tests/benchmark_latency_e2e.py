"""Phase 4 Verification: End-to-End Ablation Benchmark (Baseline vs Biomimetic S2-S1-S0).

Compares:
- Baseline: Full-resolution 720p image + 8-frame history + synchronous stop-and-think micro-steps
- Ours: Foveated Vision (112x112 + Top-2 224x224) + O(1) Bounded Memory + Predictive Coding Async S2-S1-S0

Prints a clean markdown comparison table of Total Time, S2 API Calls, Total Tokens, and Recovery Rate.
"""

from __future__ import annotations

import asyncio
import pytest

from biomimetic_vln.adapters.mock_sim_robot import MockSimRobot
from biomimetic_vln.core.async_orchestrator import (
    AsyncBiomimeticOrchestrator,
    SyncBaselineOrchestrator,
)
from biomimetic_vln.core.schemas import EpisodeMetrics
from biomimetic_vln.models.s2_cloud_client import S2CloudClient


async def run_mock_corridor_comparison(s2_latency_sec: float = 0.25) -> tuple[EpisodeMetrics, EpisodeMetrics]:
    """Run Baseline and Ours on the identical corridor + sudden obstacle scenario."""
    instruction = "Walk down the corridor, handle any obstacle safely, turn right through the doorway, and reach the red target box."
    goal_xy = (7.7, -3.2)
    optimal_path_m = (7.7 - 0.8) + 3.2  # ~10.1m L-shaped shortest path

    # --- 1. Baseline (Full 720p + 8-frame history + Sync stop-and-think) ---
    base_robot = MockSimRobot(width=1280, height=720, corridor_length=12.0, doorway_x=7.5, goal_xy=goal_xy)
    base_robot.reset(x=0.8, y=0.0, yaw=0.0)
    base_injected = {"done": False, "cleared": False}

    def base_hook(t: float, pose: dict, rob: MockSimRobot) -> None:
        if not base_injected["done"] and pose["x"] >= 3.5:
            rob.inject_sudden_obstacle(distance_m=0.42)
            base_injected["done"] = True
        elif base_injected["done"] and not base_injected["cleared"] and pose["x"] < 3.25:
            rob.clear_dynamic_obstacles()
            base_injected["cleared"] = True

    base_s2 = S2CloudClient(backend="mock", injected_latency_sec=s2_latency_sec, goal_xy_for_mock=goal_xy)
    base_orch = SyncBaselineOrchestrator(
        robot=base_robot,
        s2_client=base_s2,
        history_frames=8,
        image_resize=(1280, 720),
        method_name="Baseline (Full-720p + 8-Frame + Sync)",
    )
    base_metrics = await base_orch.run_episode(
        instruction=instruction,
        scene_name="mock_corridor_720p",
        episode_id="corridor_obs_01",
        max_steps=32,
        geodesic_optimal_m=optimal_path_m,
        tick_hook=base_hook,
    )

    # --- 2. Ours (Foveated + O(1) Bounded Memory + Predictive Coding Async S2-S1-S0) ---
    ours_robot = MockSimRobot(width=1280, height=720, corridor_length=12.0, doorway_x=7.5, goal_xy=goal_xy)
    ours_robot.reset(x=0.8, y=0.0, yaw=0.0)
    ours_injected = {"done": False, "cleared": False}

    def ours_hook(t: float, pose: dict, rob: MockSimRobot) -> None:
        if not ours_injected["done"] and pose["x"] >= 3.5:
            rob.inject_sudden_obstacle(distance_m=0.42)
            ours_injected["done"] = True
        elif ours_injected["done"] and not ours_injected["cleared"] and pose["x"] < 3.25:
            rob.clear_dynamic_obstacles()
            ours_injected["cleared"] = True

    ours_s2 = S2CloudClient(backend="mock", injected_latency_sec=s2_latency_sec, goal_xy_for_mock=goal_xy)
    ours_orch = AsyncBiomimeticOrchestrator(
        robot=ours_robot,
        s2_client=ours_s2,
        method_name="Ours (Foveated + Bounded + Predictive Async)",
    )
    ours_metrics = await ours_orch.run_episode(
        instruction=instruction,
        scene_name="mock_corridor_720p",
        episode_id="corridor_obs_01",
        max_sim_time_sec=75.0,
        max_s2_calls=25,
        geodesic_optimal_m=optimal_path_m,
        tick_hook=ours_hook,
    )

    return base_metrics, ours_metrics


def format_comparison_table(base: EpisodeMetrics, ours: EpisodeMetrics) -> str:
    def rec_rate(m: EpisodeMetrics) -> str:
        if m.recovery_attempts == 0:
            return "N/A"
        return f"{100.0 * m.recovery_successes / m.recovery_attempts:.0f}% ({m.recovery_successes}/{m.recovery_attempts})"

    token_red = 100.0 * (1.0 - ours.total_tokens / max(base.total_tokens, 1))
    call_red = 100.0 * (1.0 - ours.s2_api_calls / max(base.s2_api_calls, 1))
    lines = [
        "| Method | Success | SPL | Sim Time (s) | S2 API Calls | Total Tokens | Collisions | Recovery Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| {base.method_name} | {base.success} | {base.spl:.3f} | {base.total_sim_time_sec:.2f} | {base.s2_api_calls} | {base.total_tokens:,} | {base.collisions} | {rec_rate(base)} |",
        f"| {ours.method_name} | {ours.success} | {ours.spl:.3f} | {ours.total_sim_time_sec:.2f} | {ours.s2_api_calls} (-{call_red:.1f}%) | {ours.total_tokens:,} (-{token_red:.1f}%) | {ours.collisions} | {rec_rate(ours)} |",
    ]
    return "\n".join(lines)


@pytest.mark.asyncio
async def test_e2e_ablation_benchmark() -> None:
    base, ours = await run_mock_corridor_comparison(s2_latency_sec=0.15)
    print("\n" + format_comparison_table(base, ours))

    assert ours.success is True, f"Ours should succeed; final dist={ours.distance_to_goal_m}"
    assert ours.s2_api_calls < base.s2_api_calls, "Ours must require significantly fewer S2 API calls"
    assert ours.total_tokens < base.total_tokens * 0.25, "Ours must reduce cumulative tokens by >75%"
    assert ours.collisions <= base.collisions
    assert ours.recovery_attempts >= 1 and ours.recovery_successes >= 1


if __name__ == "__main__":
    b, o = asyncio.run(run_mock_corridor_comparison(s2_latency_sec=0.2))
    print(format_comparison_table(b, o))
