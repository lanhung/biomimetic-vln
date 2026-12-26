"""Three-Tier Surprise-Driven Bounded Memory Manager (O(1) Context Complexity).

Implements biomimetic memory hierarchy:
1. Sensory Memory (ephemeral): holds only the current frame observation; strictly <=1 image frame in S2 prompts.
2. Working Memory (ring buffer, capacity N=3): stores the last N WakeupEvents and executed PredictiveSkillCommands.
3. Episodic Memory (surprise-gated topological text graph): commits a compact text node (pose anchor + progress_summary)
   ONLY when surprise_score > threshold (default 0.6) OR reason == "TOPOLOGY_CHANGE".
   Never stores historical images. Enforces a hard O(1) upper bound on episodic nodes and prompt character budget.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

from biomimetic_vln.core.schemas import (
    FoveatedObservation,
    PredictiveSkillCommand,
    WakeupEvent,
)


@dataclass
class WorkingMemoryEntry:
    """Recent short-term interaction record."""

    step: int
    event_reason: str
    surprise_score: float
    error_details: str
    skill_type: str
    displacement_m: float
    summary: str


@dataclass
class EpisodicNode:
    """Text-only topological landmark node committed on high surprise or topology shift."""

    node_id: int
    step: int
    x: float
    y: float
    yaw: float
    reason: str
    surprise_score: float
    summary: str


class BiomimeticMemoryManager:
    """Maintains strict O(1) prompt context size over arbitrary-horizon navigation episodes."""

    def __init__(
        self,
        working_memory_capacity: int = 3,
        episodic_max_nodes: int = 12,
        episodic_surprise_threshold: float = 0.6,
        max_prompt_chars: int = 2800,
        max_summary_chars: int = 120,
        forgetting_policy: str = "surprise",
        uniform_stride: int = 4,
    ) -> None:
        self.working_memory_capacity = working_memory_capacity
        self.episodic_max_nodes = episodic_max_nodes
        self.episodic_surprise_threshold = episodic_surprise_threshold
        self.max_prompt_chars = max_prompt_chars
        self.max_summary_chars = max_summary_chars
        self.forgetting_policy = forgetting_policy  # "surprise" | "fifo" | "uniform" | "unbounded"
        self.uniform_stride = max(1, uniform_stride)

        # Tier 1: Ephemeral sensory slot (strictly <= 1 active observation frame)
        self._current_observation: Optional[FoveatedObservation] = None
        # Tier 2: Fixed-capacity ring buffer
        self._working_memory: Deque[WorkingMemoryEntry] = deque(maxlen=working_memory_capacity)
        # Tier 3: Bounded text-only topological graph
        self._episodic_nodes: List[EpisodicNode] = []

        self._step_counter: int = 0
        self._node_counter: int = 0
        self._total_events_seen: int = 0
        self._forgotten_events: int = 0

    def reset(self) -> None:
        self._current_observation = None
        self._working_memory.clear()
        self._episodic_nodes.clear()
        self._step_counter = 0
        self._node_counter = 0
        self._total_events_seen = 0
        self._forgotten_events = 0

    def update_sensory(self, observation: FoveatedObservation) -> None:
        """Replace ephemeral sensory memory (burn-after-read; never accumulates historical images)."""
        self._current_observation = observation

    def record_transition(
        self,
        event: WakeupEvent,
        command: Optional[PredictiveSkillCommand],
        pose: Dict[str, float],
    ) -> bool:
        """Record an S1->S2 wakeup and S2 response into Working Memory and selectively into Episodic Memory.

        Returns True if the event crossed the active forgetting gate and was committed to Episodic Memory.
        """
        self._step_counter += 1
        self._total_events_seen += 1

        summary = (
            command.progress_summary.strip()
            if command is not None and command.progress_summary
            else event.error_details.strip()
        )
        summary = self._truncate(summary, self.max_summary_chars)
        skill_type = command.skill_type if command is not None else "NONE"

        # Tier 2: Always push into fixed-size working memory ring buffer
        self._working_memory.append(
            WorkingMemoryEntry(
                step=self._step_counter,
                event_reason=event.reason,
                surprise_score=round(float(event.surprise_score), 3),
                error_details=self._truncate(event.error_details, 90),
                skill_type=skill_type,
                displacement_m=round(float(event.actual_displacement_m), 2),
                summary=summary,
            )
        )

        # Tier 3: Active forgetting / selective consolidation gate
        if self.forgetting_policy == "fifo":
            should_commit = True
        elif self.forgetting_policy == "uniform":
            should_commit = (self._step_counter == 1) or (self._step_counter % self.uniform_stride == 0)
        elif self.forgetting_policy == "unbounded":
            should_commit = True
        else:  # "surprise" (biomimetic default)
            should_commit = (
                event.surprise_score > self.episodic_surprise_threshold
                or event.reason == "TOPOLOGY_CHANGE"
            )

        if not should_commit:
            self._forgotten_events += 1
            return False

        self._node_counter += 1
        node = EpisodicNode(
            node_id=self._node_counter,
            step=self._step_counter,
            x=round(float(pose.get("x", 0.0)), 2),
            y=round(float(pose.get("y", 0.0)), 2),
            yaw=round(float(pose.get("yaw", 0.0)), 2),
            reason=event.reason,
            surprise_score=round(float(event.surprise_score), 2),
            summary=summary,
        )
        self._episodic_nodes.append(node)

        # Bounded forgetting on capacity overflow
        if self.forgetting_policy != "unbounded" and len(self._episodic_nodes) > self.episodic_max_nodes:
            if self.forgetting_policy in ("fifo", "uniform"):
                self._episodic_nodes.pop(0)
            else:
                # Biomimetic: preserve origin anchor (0) and newest node; evict min-surprise intermediate
                evict_idx = 1
                min_s = float("inf")
                for i in range(1, len(self._episodic_nodes) - 1):
                    if self._episodic_nodes[i].surprise_score < min_s:
                        min_s = self._episodic_nodes[i].surprise_score
                        evict_idx = i
                self._episodic_nodes.pop(evict_idx)
            self._forgotten_events += 1

        return True

    def build_prompt_context(
        self,
        instruction: str,
        current_event: Optional[WakeupEvent] = None,
        current_obs: Optional[FoveatedObservation] = None,
        path_length_m: Optional[float] = None,
    ) -> str:
        """Build strictly O(1)-bounded text prompt context for S2 VLM."""
        obs = current_obs or self._current_observation

        step_line = f"STEP: {self._step_counter} | EPISODIC_NODES: {len(self._episodic_nodes)}/{self.episodic_max_nodes}"
        if path_length_m is not None:
            step_line += f" | PATH_TRAVELED: {path_length_m:.1f}m"
        lines: List[str] = [
            f"TASK INSTRUCTION: {self._truncate(instruction, 240)}",
            step_line,
        ]

        if obs is not None:
            p = obs.pose
            m = obs.local_obstacle_map
            roi_desc = (
                ", ".join(f"{r.label}(d={r.depth_m:.1f}m,bbox={r.bbox_norm})" for r in obs.fovea_crops)
                if obs.fovea_crops
                else "none"
            )
            lines.append(
                f"CURRENT STATE: pose=({p['x']:.2f}, {p['y']:.2f}, yaw={p['yaw']:.2f}rad) | "
                f"clearance={{front:{m.get('front_m', 0):.2f}m, left:{m.get('left_m', 0):.2f}m, right:{m.get('right_m', 0):.2f}m}} | "
                f"fovea_ROIs=[{roi_desc}]"
            )

        if current_event is not None:
            lines.append(
                f"WAKEUP EVENT: reason={current_event.reason}, surprise={current_event.surprise_score:.2f}, "
                f"disp={current_event.actual_displacement_m:.2f}m, detail={self._truncate(current_event.error_details, 100)}"
            )

        lines.append("WORKING MEMORY (last 3 steps):")
        if not self._working_memory:
            lines.append("  (empty - initial step)")
        else:
            for item in self._working_memory:
                lines.append(
                    f"  [t={item.step}] {item.event_reason}(s={item.surprise_score:.2f}) -> "
                    f"{item.skill_type}(d={item.displacement_m:.1f}m): {item.summary}"
                )

        lines.append("EPISODIC TOPOLOGICAL MEMORY (high-surprise landmarks only):")
        if not self._episodic_nodes:
            lines.append("  (none yet)")
        else:
            for n in self._episodic_nodes:
                lines.append(
                    f"  N{n.node_id}@({n.x:.1f},{n.y:.1f})[{n.reason},s={n.surprise_score:.2f}]: {n.summary}"
                )

        context = "\n".join(lines)
        if len(context) > self.max_prompt_chars:
            # Trim oldest episodic lines cleanly if somehow over budget
            context = context[: self.max_prompt_chars - 3] + "..."
        return context

    @property
    def historical_image_frame_count(self) -> int:
        """Number of image frames retained in memory (strictly 1 if active sensory obs exists, else 0)."""
        return 1 if self._current_observation is not None else 0

    @property
    def working_memory(self) -> List[WorkingMemoryEntry]:
        return list(self._working_memory)

    @property
    def episodic_nodes(self) -> List[EpisodicNode]:
        return list(self._episodic_nodes)

    @property
    def stats(self) -> Dict[str, int]:
        return {
            "total_events_seen": self._total_events_seen,
            "working_memory_len": len(self._working_memory),
            "episodic_nodes_len": len(self._episodic_nodes),
            "forgotten_events": self._forgotten_events,
            "retained_image_frames": self.historical_image_frame_count,
        }

    @staticmethod
    def _truncate(text: str, max_len: int) -> str:
        clean = " ".join(text.split())
        if len(clean) <= max_len:
            return clean
        return clean[: max(0, max_len - 3)] + "..."
