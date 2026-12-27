"""Route-clustered analysis of run_fair_benchmark.py output.

The unit of analysis is the route: repeats (and models) on one route are averaged first, so 10 models on
10 routes count as 10 observations, not 100. Every run in the files is used; nothing is dropped silently.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import product
from typing import Any, Dict, List, Sequence

import numpy as np


def sign_flip_p(diffs: Sequence[float], seed: int = 0) -> float:
    """Two-sided paired sign-flip test over routes; exact up to 16 non-zero differences."""
    d = np.asarray([x for x in diffs if abs(x) > 1e-12])
    if d.size == 0:
        return 1.0
    if d.size <= 16:
        signs = np.array(list(product((-1, 1), repeat=d.size)))
        return float(np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-9))
    signs = np.random.default_rng(seed).choice((-1, 1), size=(100_000, d.size))
    return float((np.sum(np.abs(signs @ d) >= abs(d.sum()) - 1e-9) + 1) / 100_001)


def bootstrap_ci(diffs: Sequence[float], seed: int = 0) -> List[float]:
    d = np.asarray(diffs, float)
    idx = np.random.default_rng(seed).integers(0, d.size, (10_000, d.size))
    return [float(x) for x in np.percentile(d[idx].mean(axis=1), [2.5, 97.5])]


def holm(ps: Sequence[float]) -> List[float]:
    order, out, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - rank)))
        out[i] = run
    return out


def route_means(runs: List[Dict[str, Any]], variant: str, key: str = "success") -> Dict[str, float]:
    by = defaultdict(list)
    for r in runs:
        if r["variant"] == variant:
            by[r["episode_id"]].append(float(r[key]))
    return {k: float(np.mean(v)) for k, v in by.items()}


def compare(runs: List[Dict[str, Any]], a: str, b: str) -> Dict[str, Any]:
    ma, mb = route_means(runs, a), route_means(runs, b)
    if set(ma) != set(mb):
        raise ValueError(f"{a} and {b} did not run on the same routes: {sorted(set(ma) ^ set(mb))[:5]}")
    d = [ma[k] - mb[k] for k in sorted(ma)]
    return dict(
        a=a, b=b, routes=len(d), sr_a=float(np.mean(list(ma.values()))), sr_b=float(np.mean(list(mb.values()))),
        diff=float(np.mean(d)), ci95=bootstrap_ci(d), p=sign_flip_p(d),
        routes_a_better=sum(x > 0 for x in d), routes_b_better=sum(x < 0 for x in d),
    )


def time_on_shared_successes(runs: List[Dict[str, Any]], a: str, b: str) -> Dict[str, Any]:
    """Paired simulated completion time, only where both variants reached the goal (same policy and repeat)."""
    t = {
        v: {(r["policy"], r["episode_id"], r["repeat"]): r["total_sim_time_sec"] for r in runs if r["variant"] == v and r["success"]}
        for v in (a, b)
    }
    by_route = defaultdict(list)
    for k in set(t[a]) & set(t[b]):
        by_route[k[1]].append(t[a][k] - t[b][k])
    d = [float(np.mean(by_route[k])) for k in sorted(by_route)]
    if not d:
        return dict(routes=0)
    return dict(routes=len(d), diff_s=float(np.mean(d)), ci95=bootstrap_ci(d), p=sign_flip_p(d))


def pool_models(runs: List[Dict[str, Any]], controls: Sequence[str] = ("compass_rule", "stand_still")) -> List[Dict[str, Any]]:
    """Merge all VLMs into one policy (averaged within route) and expose controls as '<variant>@<control>'."""
    cover = defaultdict(set)
    for r in runs:
        cover[r["policy"], r["variant"]].add(r["episode_id"])
    if len({frozenset(v) for v in cover.values()}) > 1:
        raise ValueError("policies/variants do not all cover the same routes; pooling would be unbalanced")
    out = []
    for r in runs:
        if r["policy"] in controls:
            out.append({**r, "variant": f"{r['variant']}@{r['policy']}"})
        else:
            out.append(dict(r))
    return out


def report(runs: List[Dict[str, Any]], pairs: List[List[str]]) -> str:
    names = list(dict.fromkeys(r["variant"] for r in runs))
    L = [
        "| variant | runs | success | infeasible runs | median time, all runs (s) | launched calls | invalid outputs | "
        "blocked steps | ended by |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n in names:
        rs = [r for r in runs if r["variant"] == n]
        ends = ", ".join(f"{k} {v}" for k, v in Counter(r["termination"] for r in rs).most_common())
        calls = sum(r["launched_calls"] for r in rs)
        L.append(
            f"| {n} | {len(rs)} | {sum(r['success'] for r in rs)}/{len(rs)} | {sum(not r['feasible'] for r in rs)} | "
            f"{np.median([r['total_sim_time_sec'] for r in rs]):.1f} | {calls / len(rs):.1f} | "
            f"{100 * sum(r['invalid_outputs'] for r in rs) / max(calls, 1):.0f}% | "
            f"{np.mean([r['collisions'] for r in rs]):.1f} | {ends} |"
        )
    cs = [compare(runs, a, b) for a, b in pairs if a in names and b in names]
    L += ["", "| comparison | routes | success | difference [95% CI] | routes better / worse | p | Holm p |", "|---|---|---|---|---|---|---|"]
    for c, h in zip(cs, holm([c["p"] for c in cs]) if cs else []):
        L.append(
            f"| {c['a']} vs {c['b']} | {c['routes']} | {c['sr_a']:.0%} vs {c['sr_b']:.0%} | {100 * c['diff']:+.0f} pts "
            f"[{100 * c['ci95'][0]:+.0f}, {100 * c['ci95'][1]:+.0f}] | {c['routes_a_better']} / {c['routes_b_better']} | "
            f"{c['p']:.4f} | {h:.4f} |"
        )
    for a, b in pairs:
        if a in names and b in names:
            t = time_on_shared_successes(runs, a, b)
            if t["routes"]:
                L.append(
                    f"\nTime on routes both solve, {a} minus {b}: {t['diff_s']:+.1f} s "
                    f"[{t['ci95'][0]:+.1f}, {t['ci95'][1]:+.1f}], {t['routes']} routes, p={t['p']:.4f}"
                )
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--by-scene", action="store_true")
    ap.add_argument(
        "--pairs", nargs="+",
        default=["ours:sync_skill", "ours:microstep", "sync_skill:microstep", "legacy_ours:legacy_baseline"],
    )
    ap.add_argument("--pool", action="store_true", help="Pool VLMs and compare them with the no-VLM controls")
    a = ap.parse_args()
    runs = [r for f in a.files for r in json.load(open(f))["runs"]]
    keys = Counter((r["policy"], r["variant"], r["episode_id"], r["repeat"], r["strict_stop"]) for r in runs)
    dup = [k for k, v in keys.items() if v > 1]
    if dup:
        raise SystemExit(f"{len(dup)} runs appear more than once (e.g. {dup[0]}); resolve this explicitly")
    pairs = [p.split(":") for p in a.pairs]
    if a.pool:
        print(report(pool_models(runs), pairs + [["ours", "ours@compass_rule"], ["sync_skill", "sync_skill@compass_rule"]]))
        return
    for pol in dict.fromkeys(r["policy"] for r in runs):
        rs = [r for r in runs if r["policy"] == pol]
        print(f"\n### {pol}: all routes\n\n{report(rs, pairs)}")
        for sc in dict.fromkeys(r["scene_name"] for r in rs) if a.by_scene else []:
            print(f"\n### {pol}: {sc}\n\n{report([r for r in rs if r['scene_name'] == sc], pairs)}")


if __name__ == "__main__":
    main()
