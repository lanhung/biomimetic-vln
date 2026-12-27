"""Matched-condition benchmark: every method gets the same robot, routes, budget and error handling.

See docs/FAIR_BASELINE_PROTOCOL.md for the protocol, the validation plan and the pre-set decision rule.

    # No-VLM controls (free, deterministic, about a minute)
    PYTHONPATH=. python scripts/run_fair_benchmark.py --policy compass_rule --scenes-dir <glb dir> --output results/fair/x.json
    # Live VLM (needs OPENROUTER_API_KEY)
    PYTHONPATH=. python scripts/run_fair_benchmark.py --policy deepseek-v4.1-flash --repeats 3 --max-budget-usd 1 ...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from biomimetic_vln.adapters.habitat_robot_adapter import Habitat3DRobotAdapter
from biomimetic_vln.core.async_orchestrator import AsyncBiomimeticOrchestrator, SyncBaselineOrchestrator
from biomimetic_vln.core.memory_manager import BiomimeticMemoryManager
from biomimetic_vln.core.predictive_verifier import PredictiveVerifier
from biomimetic_vln.models.s1_edge_controller import S1EdgeController
from biomimetic_vln.models.s2_cloud_client import BudgetExceededError, S2CloudClient
from scripts.run_habitat_benchmark import make_dynamic_obstacle_hook
from scripts.run_openrouter_benchmark import MODEL_REGISTRY

GOAL_RADIUS_M = 1.5
CRUISE_MPS = 0.55
S0_STOP_M = 0.48
CONTROLS = ("stand_still", "compass_rule")


@dataclass(frozen=True)
class Variant:
    interface: str  # "skill" (long skills) or "microstep" (fixed 0.55 m / 45 deg steps)
    async_exec: bool = False
    image: str = "history4"  # history4 | vga1 | mosaic
    memory: str = "full_text"  # full_text | surprise | fifo
    matched: bool = True  # False only for reproducing the submitted paper's conditions
    max_calls: Optional[int] = None  # None = shared budget from the command line


VARIANTS: Dict[str, Variant] = {
    # Submitted paper's conditions, kept only to show their effect
    "legacy_baseline": Variant("microstep", matched=False, max_calls=18),
    "legacy_ours": Variant("skill", True, "mosaic", "surprise", matched=False, max_calls=14),
    # Matched baselines
    "microstep": Variant("microstep"),
    "sync_skill": Variant("skill"),  # PRIMARY baseline: same skills and prompt, no pillar enabled
    # Proposed method and one-factor changes
    "ours": Variant("skill", True, "mosaic", "surprise"),
    "sync_plus_async": Variant("skill", True),
    "ours_minus_async": Variant("skill", False, "mosaic", "surprise"),
    "ours_minus_mosaic": Variant("skill", True, "vga1", "surprise"),
    "ours_fifo12": Variant("skill", True, "mosaic", "fifo"),
}


class NoRenderRobot(Habitat3DRobotAdapter):
    """Same physics and depth sectors, blank camera. For controls, which never look at an image."""

    def get_rgbd(self):
        return np.zeros((self.height, self.width, 3), np.uint8), np.full((self.height, self.width), 10.0, np.float32)


def straight_line_need_m(ep: Dict[str, Any]) -> float:
    """Least distance any method must travel to enter the goal radius."""
    s, g = ep["start_pose"], ep["goal_xy"]
    return max(0.0, math.hypot(s["x"] - g[0], s["y"] - g[1]) - GOAL_RADIUS_M)


def max_reach_m(v: Variant, max_calls: int, max_time: float) -> float:
    """Upper bound on travel under a budget. A route needing more is impossible, whatever the policy."""
    if v.interface == "microstep":
        # 20 Hz ticks: a step ends on the first tick at or past its stop threshold
        per_step = 0.55 + CRUISE_MPS / 20 if v.matched else 0.40 + 0.45 / 20
    else:
        per_step = 5.0 + 0.35  # parser clamps skills at 5 m; async coasting adds at most 0.35 m
    return min(max_calls * per_step, max_time * 0.75)


def make_client(policy: str, v: Variant, api_key: str, budget: float, control_latency: float) -> S2CloudClient:
    obs_desc = {
        "history4": "up to 4 full camera frames, oldest first (the last one is the current view)",
        "vga1": "the current full camera frame",
        "mosaic": "one image (left: low-res peripheral view with cyan/amber boxes; right: the boxed regions in high resolution)",
    }[v.image]
    common = dict(
        vision_only_mode=True,
        use_foveated_mosaic=(v.image == "mosaic"),
        matched_errors=v.matched,
        observation_desc=obs_desc if v.matched else None,
        memory_desc="the full text history of your previous steps" if v.matched and v.memory == "full_text" else None,
    )
    if policy in CONTROLS:
        return S2CloudClient(backend="control", control_policy=policy, control_latency_sec=control_latency, **common)
    spec = MODEL_REGISTRY[policy]
    return S2CloudClient(
        backend="openai_compatible",
        api_base_url="https://openrouter.ai/api/v1",
        model_name=spec.openrouter_id,
        api_key=api_key,
        timeout_sec=90.0,
        temperature=0.05,
        max_tokens=max(spec.max_tokens, 400),  # identical cap for every variant
        reasoning_effort=spec.reasoning_effort,
        use_json_response_format=spec.use_json_format,
        input_price_per_m=spec.input_price_per_m,
        output_price_per_m=spec.output_price_per_m,
        max_budget_usd=budget,
        **common,
    )


async def run_one(
    policy: str, name: str, ep: Dict[str, Any], floor: List[List[float]], glb: str, api_key: str,
    max_calls: int, max_time: float, strict_stop: bool, budget: float, control_latency: float,
) -> Dict[str, Any]:
    v = VARIANTS[name]
    calls = v.max_calls or max_calls
    robot_cls = NoRenderRobot if policy in CONTROLS else Habitat3DRobotAdapter
    robot = robot_cls(glb, ep["floor_y"], ep["start_pose"], tuple(ep["goal_xy"]), ep.get("waypoints_2d"), floor)
    client = make_client(policy, v, api_key, budget, control_latency)
    hook, obstacle = make_dynamic_obstacle_hook(ep)
    common = dict(
        instruction=ep["instruction"], scene_name=ep["scene_name"], episode_id=ep["episode_id"],
        geodesic_optimal_m=ep["geodesic_distance_m"], goal_hint_fn=robot.get_coarse_goal_hint, tick_hook=hook,
    )
    if v.interface == "microstep":
        orch: Any = SyncBaselineOrchestrator(
            robot, client,
            # Submitted baseline used the controller default; its steps command 0.45 m/s
            controller=S1EdgeController(default_linear_speed=CRUISE_MPS, emergency_stop_distance_m=S0_STOP_M),
            history_frames=4, image_resize=(640, 480) if v.matched else (448, 336),
            goal_success_radius_m=GOAL_RADIUS_M, auto_stop_on_goal=not strict_stop, method_name=name,
            matched_safety=v.matched, emergency_stop_distance_m=S0_STOP_M,
        )
        m = await orch.run_episode(max_steps=calls, max_sim_time_sec=max_time if v.matched else math.inf, **common)
    else:
        orch = AsyncBiomimeticOrchestrator(
            robot, client,
            memory=BiomimeticMemoryManager(
                working_memory_capacity=3, episodic_max_nodes=12,
                forgetting_policy="fifo" if v.memory == "fifo" else "surprise",
            ),
            verifier=PredictiveVerifier(emergency_stop_distance_m=S0_STOP_M),
            controller=S1EdgeController(default_linear_speed=CRUISE_MPS, emergency_stop_distance_m=S0_STOP_M),
            use_foveated_vision=(v.image == "mosaic"), use_bounded_memory=(v.memory != "full_text"),
            use_async_execution=v.async_exec, full_image_resize=(640, 480), unbounded_history_frames=4,
            goal_success_radius_m=GOAL_RADIUS_M, auto_stop_on_goal=not strict_stop, method_name=name,
            lookahead_mode="adaptive" if v.async_exec else "none", latency_clock="sim",
            count_cancelled_calls=v.matched, history_includes_skills=v.matched,
        )
        m = await orch.run_episode(max_s2_calls=calls, max_sim_time_sec=max_time if v.matched else 200.0, **common)

    launched = orch.last_episode_launched
    rec = m.model_dump()
    rec.update(
        variant=name, policy=policy, strict_stop=strict_stop, config=asdict(v), max_calls=calls,
        termination=orch.last_episode_termination, min_dist_m=round(orch.last_episode_min_dist_m, 3),
        obstacle_injected=bool(obstacle["injected"]),
        need_m=round(straight_line_need_m(ep), 3),
        feasible=straight_line_need_m(ep) <= max_reach_m(v, calls, max_time if v.matched else 200.0),
        # Counts cancelled speculative calls too: the provider bills them
        launched_calls=len(launched),
        billed_tokens=sum(o.prompt_tokens + o.completion_tokens for o in launched),
        billed_cost_usd=round(sum(o.cost_usd for o in launched), 6),
        invalid_outputs=sum(o.used_fallback for o in launched),
        api_errors=0 if policy in CONTROLS else sum(o.prompt_tokens == 0 for o in launched),
        trajectory_2d=[[round(p["x"], 2), round(p["y"], 2)] for p in robot.pose_history[::10]],
    )
    return rec


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help=f"{CONTROLS} or a MODEL_REGISTRY id")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--episodes", nargs="+", default=["results/habitat_episodes.json"])
    ap.add_argument("--floors", default="results/habitat_episodes.json", help="JSON holding scenes[*].floor_samples_2d")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--scenes-dir", default=None, help="Folder with the .glb files (else paths in the episode file)")
    ap.add_argument("--max-calls", type=int, default=60)
    ap.add_argument("--max-time", type=float, default=120.0, help="Simulated seconds, including VLM latency")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--strict-stop", action="store_true", help="Success needs an explicit STOP inside the radius")
    ap.add_argument("--control-latency", type=float, default=1.1)
    ap.add_argument("--max-budget-usd", type=float, default=1.0)
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th route starting at i, for parallel processes")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    key = os.environ.get("OPENROUTER_API_KEY", "")
    if a.policy not in CONTROLS and not key:
        raise SystemExit("OPENROUTER_API_KEY is required for a live VLM policy")
    floors = json.load(open(a.floors))["scenes"]
    eps = [e for f in a.episodes for e in json.load(open(f))["episodes"] if not a.scenes or e["scene_name"] in a.scenes]
    shard_i, shard_n = map(int, a.shard.split("/"))
    eps = eps[shard_i::shard_n]
    runs = json.load(open(a.output))["runs"] if os.path.exists(a.output) else []
    done = {(r["variant"], r["episode_id"], r["repeat"], r["strict_stop"]) for r in runs}
    spent = sum(r["billed_cost_usd"] for r in runs)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)

    # Interleave variants within route and repeat, so provider drift hits all of them alike
    for rep in range(a.repeats):
        for ep in eps:
            for name in a.variants:
                if (name, ep["episode_id"], rep, a.strict_stop) in done:
                    continue
                glb = os.path.join(a.scenes_dir, os.path.basename(ep["glb_path"])) if a.scenes_dir else ep["glb_path"]
                try:
                    rec = await run_one(
                        a.policy, name, ep, floors[ep["scene_name"]]["floor_samples_2d"], glb, key, a.max_calls,
                        a.max_time, a.strict_stop, a.max_budget_usd - spent, a.control_latency,
                    )
                except BudgetExceededError as exc:
                    print(f"STOPPED, budget reached; results are incomplete: {exc}")
                    return
                if rec["api_errors"] == rec["launched_calls"] and a.policy not in CONTROLS:
                    # Otherwise the geometric fallback would be scored as if it were the model
                    raise SystemExit(f"every API call failed on {ep['episode_id']}/{name}; nothing recorded for it")
                rec["repeat"] = rep
                spent += rec["billed_cost_usd"]
                runs.append(rec)
                with open(a.output, "w") as f:
                    json.dump({"max_calls": a.max_calls, "max_time": a.max_time, "runs": runs}, f)
                print(
                    f"{name:18s} {ep['episode_id']:26s} r{rep} ok={int(rec['success'])} end={rec['termination']:11s} "
                    f"d={rec['distance_to_goal_m']:5.2f} t={rec['total_sim_time_sec']:5.1f} calls={rec['launched_calls']:2d} "
                    f"bad={rec['invalid_outputs']} feasible={rec['feasible']} ${spent:.4f}", flush=True,
                )


if __name__ == "__main__":
    asyncio.run(main())
