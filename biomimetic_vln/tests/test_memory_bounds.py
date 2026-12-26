"""Phase 2 Verification: O(1) Bounded Context Growth & <=1 Retained Image Frame over 50 Steps."""

from __future__ import annotations

import numpy as np

from biomimetic_vln.core.memory_manager import BiomimeticMemoryManager
from biomimetic_vln.core.schemas import (
    ExpectedOutcome,
    FoveatedObservation,
    PredictiveSkillCommand,
    WakeupEvent,
)


def _dummy_obs(step: int) -> FoveatedObservation:
    return FoveatedObservation(
        timestamp=float(step),
        pose={"x": float(step) * 0.5, "y": 0.0, "yaw": 0.0},
        peripheral_b64="AAAA",
        fovea_crops=[],
        local_obstacle_map={"front_m": 2.5, "left_m": 1.1, "right_m": 1.1},
    )


def test_memory_bounds_over_50_steps() -> None:
    mem = BiomimeticMemoryManager(
        working_memory_capacity=3,
        episodic_max_nodes=8,
        episodic_surprise_threshold=0.6,
        max_prompt_chars=2600,
    )

    instruction = "Walk down the corridor, turn right at the second doorway, and stop near the red box."
    prompt_lengths = []

    for step in range(1, 51):
        obs = _dummy_obs(step)
        mem.update_sensory(obs)

        # Mix routine low-surprise completions with periodic high-surprise events & topology shifts
        if step % 5 == 0:
            reason = "TOPOLOGY_CHANGE"
            surprise = 0.82
        elif step % 7 == 0:
            reason = "PREDICTION_ERROR"
            surprise = 0.91
        else:
            reason = "SKILL_COMPLETED"
            surprise = 0.25

        evt = WakeupEvent(
            reason=reason,
            surprise_score=surprise,
            error_details=f"Step {step} geometric status details along hallway segment {step}.",
            actual_displacement_m=1.5,
            timestamp=float(step),
            pose=obs.pose,
        )
        cmd = PredictiveSkillCommand(
            skill_id=f"sk_{step:03d}",
            skill_type="FOLLOW_CORRIDOR",
            params={"speed": 0.45},
            expected_outcome=ExpectedOutcome(
                target_displacement_m=2.0,
                expected_front_clearance_m=1.5,
                trigger_condition="DISTANCE_REACHED",
                timeout_sec=6.0,
            ),
            progress_summary=f"Navigated past hallway segment {step} toward target doorway.",
            is_task_complete=False,
        )
        mem.record_transition(evt, cmd, obs.pose)
        prompt = mem.build_prompt_context(instruction, current_event=evt, current_obs=obs)
        prompt_lengths.append(len(prompt))

        # Strictly <= 1 active sensory image frame retained at all times
        assert mem.historical_image_frame_count <= 1
        assert len(mem.working_memory) <= 3
        assert len(mem.episodic_nodes) <= 8
        assert len(prompt) <= mem.max_prompt_chars

    # Verify O(1) plateau after initial warm-up (steps 20..50 vs steps 10..20)
    early_plateau = np.mean(prompt_lengths[15:25])
    late_plateau = np.mean(prompt_lengths[40:50])
    growth_ratio = (late_plateau - early_plateau) / max(early_plateau, 1.0)

    assert abs(growth_ratio) < 0.25, (
        f"Expected O(1) prompt stabilization after step 15, got growth ratio {growth_ratio:.3f} "
        f"(early={early_plateau:.1f}, late={late_plateau:.1f})"
    )
    # Confirm low-surprise routine events were actually forgotten
    assert mem.stats["forgotten_events"] >= 25


def test_surprise_forgetting_vs_fifo_landmark_recall() -> None:
    """Surprise-driven active forgetting must retain early landmarks & origin unlike FIFO."""
    mem_surp = BiomimeticMemoryManager(
        working_memory_capacity=3,
        episodic_max_nodes=8,
        episodic_surprise_threshold=0.6,
        forgetting_policy="surprise",
    )
    mem_fifo = BiomimeticMemoryManager(
        working_memory_capacity=3,
        episodic_max_nodes=8,
        episodic_surprise_threshold=0.6,
        forgetting_policy="fifo",
    )
    key_steps = {1, 5, 12, 20, 31}
    for step in range(1, 41):
        obs = _dummy_obs(step)
        is_key = step in key_steps
        evt = WakeupEvent(
            reason="TOPOLOGY_CHANGE" if is_key else "SKILL_COMPLETED",
            surprise_score=0.90 if is_key else 0.20,
            error_details=f"Step {step}",
            actual_displacement_m=1.0,
            timestamp=float(step),
            pose=obs.pose,
        )
        cmd = PredictiveSkillCommand(
            skill_id=f"sk_{step}",
            skill_type="FOLLOW_CORRIDOR",
            params={"speed": 0.5},
            expected_outcome=ExpectedOutcome(
                target_displacement_m=1.0,
                expected_front_clearance_m=1.5,
                trigger_condition="DISTANCE_REACHED",
                timeout_sec=5.0,
            ),
            progress_summary=f"Landmark {step}" if is_key else f"Corridor {step}",
            is_task_complete=False,
        )
        mem_surp.record_transition(evt, cmd, obs.pose)
        mem_fifo.record_transition(evt, cmd, obs.pose)

    surp_steps = {n.step for n in mem_surp.episodic_nodes}
    fifo_steps = {n.step for n in mem_fifo.episodic_nodes}

    assert key_steps.issubset(surp_steps), f"Surprise policy missed key landmarks: {key_steps - surp_steps}"
    assert 1 in surp_steps and 1 not in fifo_steps
    assert len(key_steps & surp_steps) > len(key_steps & fifo_steps)
    assert mem_surp.stats["forgotten_events"] == 40 - len(key_steps)

