"""Statistical analysis & ICML publication figure for Official R2R-CE (MP3D) and Unseen 3-House HM3D."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def paired_perm_p(a: List[float], b: List[float], n_flips: int = 10000, seed: int = 42) -> float:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    obs = abs(float(np.mean(diff)))
    if obs < 1e-12:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_flips, len(diff)))
    perm_means = np.abs(np.mean(signs * diff[None, :], axis=1))
    return float((np.sum(perm_means >= obs) + 1) / (n_flips + 1))


def boot_ci(vals: List[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def load_by_ep(paths: List[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for p in paths:
        d = json.load(open(p, "r", encoding="utf-8"))
        for r in d["records"]:
            out[r["episode_id"]] = r
    return out


def summarize_group(rs: List[Dict[str, Any]], sr_radius: float = 3.0, use_end_sr: bool = False) -> Dict[str, Any]:
    n = len(rs)
    sr_vals = [float(r["navigation_error_m"] <= sr_radius) if use_end_sr else float(r["success"]) for r in rs]
    sr_stop_vals = [float(r["success"]) for r in rs]
    osr_vals = [float(r["oracle_success"]) for r in rs]
    spl_vals = [float(r["spl"]) for r in rs]
    ne_vals = [float(r["navigation_error_m"]) for r in rs]
    mind_vals = [float(r["min_dist_to_goal_m"]) for r in rs]
    duty_vals = [float(r["duty_cycle_pct"]) for r in rs]
    calls_vals = [float(r["s2_api_calls"]) for r in rs]
    tok_vals = [float(r["total_tokens"]) for r in rs]
    coll_vals = [float(r["collisions"]) for r in rs]
    cost_vals = [float(r["total_cost_usd"]) for r in rs]
    lat_vals = [float(r["mean_s2_latency_sec"]) for r in rs]
    preempt_vals = [float(r.get("preempted_calls", 0)) for r in rs]
    return {
        "n": n,
        "sr_pct": round(100.0 * float(np.mean(sr_vals)), 2),
        "sr_stop_pct": round(100.0 * float(np.mean(sr_stop_vals)), 2),
        "osr_pct": round(100.0 * float(np.mean(osr_vals)), 2),
        "spl": round(float(np.mean(spl_vals)), 4),
        "ne_m": round(float(np.mean(ne_vals)), 3),
        "min_dist_m": round(float(np.mean(mind_vals)), 3),
        "duty_pct": round(float(np.mean(duty_vals)), 2),
        "calls": round(float(np.mean(calls_vals)), 2),
        "tokens": round(float(np.mean(tok_vals)), 1),
        "collisions": round(float(np.mean(coll_vals)), 2),
        "cost_usd": round(float(np.mean(cost_vals)), 5),
        "total_cost_usd": round(float(np.sum(cost_vals)), 4),
        "mean_lat_sec": round(float(np.mean(lat_vals)), 3),
        "preempted": round(float(np.mean(preempt_vals)), 2),
    }


def main() -> None:
    # 1. Official R2R-CE v1.3 (MP3D 17DRP5sb8fy, 24 exact paired episodes x 2 models = 96 runs)
    ep_order_r2r = [e["episode_id"] for e in json.load(open("results/mp3d_17DRP5sb8fy_r2rce_episodes.json"))["episodes"][:24]]
    r2r_models = [
        (
            "DeepSeek-V4.1-Flash",
            ["results/r2rce_deepseek_ours.json", "results/r2rce_deepseek_ours_p2.json", "results/r2rce_deepseek_ours_p3.json"],
            ["results/r2rce_deepseek_base.json"],
        ),
        (
            "GLM-5.3-Flash",
            ["results/r2rce_glm_ours.json", "results/r2rce_glm_ours_p2.json", "results/r2rce_glm_ours_p3.json"],
            ["results/r2rce_glm_base.json"],
        ),
    ]

    r2r_summary: Dict[str, Any] = {"by_model": {}, "pooled": {}}
    pooled_o_r2r: List[Dict[str, Any]] = []
    pooled_b_r2r: List[Dict[str, Any]] = []

    for mname, opaths, bpaths in r2r_models:
        om = load_by_ep(opaths)
        bm = load_by_ep(bpaths)
        common = [e for e in ep_order_r2r if e in om and e in bm]
        o_rs = [om[e] for e in common]
        b_rs = [bm[e] for e in common]
        pooled_o_r2r.extend(o_rs)
        pooled_b_r2r.extend(b_rs)
        r2r_summary["by_model"][mname] = {
            "ours": summarize_group(o_rs, sr_radius=3.0, use_end_sr=True),
            "baseline": summarize_group(b_rs, sr_radius=3.0, use_end_sr=True),
        }

    r2r_summary["pooled"] = {
        "ours": summarize_group(pooled_o_r2r, sr_radius=3.0, use_end_sr=True),
        "baseline": summarize_group(pooled_b_r2r, sr_radius=3.0, use_end_sr=True),
        "p_osr": round(paired_perm_p([float(r["oracle_success"]) for r in pooled_o_r2r], [float(r["oracle_success"]) for r in pooled_b_r2r]), 4),
        "p_sr3m": round(paired_perm_p([float(r["navigation_error_m"] <= 3.0) for r in pooled_o_r2r], [float(r["navigation_error_m"] <= 3.0) for r in pooled_b_r2r]), 4),
        "p_min_dist": round(paired_perm_p([float(r["min_dist_to_goal_m"]) for r in pooled_o_r2r], [float(r["min_dist_to_goal_m"]) for r in pooled_b_r2r]), 4),
        "p_ne": round(paired_perm_p([float(r["navigation_error_m"]) for r in pooled_o_r2r], [float(r["navigation_error_m"]) for r in pooled_b_r2r]), 4),
        "p_duty": round(paired_perm_p([float(r["duty_cycle_pct"]) for r in pooled_o_r2r], [float(r["duty_cycle_pct"]) for r in pooled_b_r2r]), 4),
    }

    # 2. Unseen 3-House HM3D v0.2 (30 exact paired episodes = 60 runs on DeepSeek-V4.1-Flash)
    hm3d_o: List[Dict[str, Any]] = []
    hm3d_b: List[Dict[str, Any]] = []
    hm3d_by_house: Dict[str, Any] = {}
    for h_label, h_file in [
        ("00337-CFVBbU9Rsyb (186 m²)", "results/hm3d_deepseek_h1.json"),
        ("00770-NBg5UqG3di3 (299 m²)", "results/hm3d_deepseek_h2.json"),
        ("00861-GLAQ4DNUx5U (126 m²)", "results/hm3d_deepseek_h3.json"),
    ]:
        recs = json.load(open(h_file))["records"]
        om = {r["episode_id"]: r for r in recs if r["mode"] == "ours"}
        bm = {r["episode_id"]: r for r in recs if r["mode"] == "baseline"}
        common = sorted(set(om) & set(bm))
        o_rs = [om[e] for e in common]
        b_rs = [bm[e] for e in common]
        hm3d_o.extend(o_rs)
        hm3d_b.extend(b_rs)
        hm3d_by_house[h_label] = {
            "ours": summarize_group(o_rs, sr_radius=1.4, use_end_sr=False),
            "baseline": summarize_group(b_rs, sr_radius=1.4, use_end_sr=False),
        }

    hm3d_summary = {
        "by_house": hm3d_by_house,
        "pooled": {
            "ours": summarize_group(hm3d_o, sr_radius=1.4, use_end_sr=False),
            "baseline": summarize_group(hm3d_b, sr_radius=1.4, use_end_sr=False),
            "p_sr": round(paired_perm_p([float(r["success"]) for r in hm3d_o], [float(r["success"]) for r in hm3d_b]), 4),
            "p_spl": round(paired_perm_p([float(r["spl"]) for r in hm3d_o], [float(r["spl"]) for r in hm3d_b]), 4),
            "p_ne": round(paired_perm_p([float(r["navigation_error_m"]) for r in hm3d_o], [float(r["navigation_error_m"]) for r in hm3d_b]), 4),
            "p_duty": round(paired_perm_p([float(r["duty_cycle_pct"]) for r in hm3d_o], [float(r["duty_cycle_pct"]) for r in hm3d_b]), 4),
            "p_calls": round(paired_perm_p([float(r["s2_api_calls"]) for r in hm3d_o], [float(r["s2_api_calls"]) for r in hm3d_b]), 4),
        },
    }

    # 3. Official 11-Scene R2R-CE v1.3 Val-Unseen (55 exact paired unique-trajectory eps = 110 runs, DeepSeek-V4.1-Flash)
    import glob as _glob
    from collections import defaultdict as _dd
    vu_meta = json.load(open("results/r2rce_val_unseen_episodes.json"))["episodes"][:55]
    vu_order = [e["episode_id"] for e in vu_meta]
    vu_scene = {e["episode_id"]: e["scene_name"] for e in vu_meta}
    vu_o_map: Dict[str, Dict[str, Any]] = {}
    vu_b_map: Dict[str, Dict[str, Any]] = {}
    for p in sorted(_glob.glob("results/r2rce_vu_*.json")):
        for r in json.load(open(p))["records"]:
            if r["model_short_id"] != "deepseek-v4.1-flash" or r["episode_id"] not in vu_scene:
                continue
            (vu_o_map if r["mode"] == "ours" else vu_b_map)[r["episode_id"]] = r
    vu_common = [e for e in vu_order if e in vu_o_map and e in vu_b_map]
    vu_o = [vu_o_map[e] for e in vu_common]
    vu_b = [vu_b_map[e] for e in vu_common]
    vu_by_house_ids: Dict[str, List[str]] = _dd(list)
    for e in vu_common:
        vu_by_house_ids[vu_scene[e]].append(e)
    vu_by_house = {
        s: {
            "ours": summarize_group([vu_o_map[e] for e in ids], sr_radius=3.0, use_end_sr=True),
            "baseline": summarize_group([vu_b_map[e] for e in ids], sr_radius=3.0, use_end_sr=True),
        }
        for s, ids in sorted(vu_by_house_ids.items())
    }
    vu_summary = {
        "n_scenes": len(vu_by_house),
        "by_house": vu_by_house,
        "pooled": {
            "ours": summarize_group(vu_o, sr_radius=3.0, use_end_sr=True),
            "baseline": summarize_group(vu_b, sr_radius=3.0, use_end_sr=True),
            "p_osr": round(paired_perm_p([float(r["oracle_success"]) for r in vu_o], [float(r["oracle_success"]) for r in vu_b]), 4),
            "p_sr3m": round(paired_perm_p([float(r["navigation_error_m"] <= 3.0) for r in vu_o], [float(r["navigation_error_m"] <= 3.0) for r in vu_b]), 4),
            "p_min_dist": round(paired_perm_p([float(r["min_dist_to_goal_m"]) for r in vu_o], [float(r["min_dist_to_goal_m"]) for r in vu_b]), 4),
            "p_ne": round(paired_perm_p([float(r["navigation_error_m"]) for r in vu_o], [float(r["navigation_error_m"]) for r in vu_b]), 4),
            "p_duty": round(paired_perm_p([float(r["duty_cycle_pct"]) for r in vu_o], [float(r["duty_cycle_pct"]) for r in vu_b]), 4),
            "p_coll": round(paired_perm_p([float(r["collisions"]) for r in vu_o], [float(r["collisions"]) for r in vu_b]), 4),
        },
    }

    summary = {"r2rce_mp3d": r2r_summary, "r2rce_val_unseen_11scenes": vu_summary, "hm3d_unseen": hm3d_summary}
    with open("results/vlnce_hm3d_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== OFFICIAL R2R-CE (MP3D 17DRP5sb8fy, Zero Compass/GPS, n=48 paired = 96 runs) ===")
    for m, d in r2r_summary["by_model"].items():
        print(f"  {m:20s}: Base OSR={d['baseline']['osr_pct']:5.1f}% SR@3m={d['baseline']['sr_pct']:5.1f}% NE={d['baseline']['ne_m']:.2f}m Duty={d['baseline']['duty_pct']:5.1f}% | "
              f"Ours OSR={d['ours']['osr_pct']:5.1f}% SR@3m={d['ours']['sr_pct']:5.1f}% NE={d['ours']['ne_m']:.2f}m Duty={d['ours']['duty_pct']:5.1f}%")
    rp = r2r_summary["pooled"]
    print(f"  POOLED (n=48)       : OSR {rp['baseline']['osr_pct']:.1f}% -> {rp['ours']['osr_pct']:.1f}% (p={rp['p_osr']}) | "
          f"SR@3m {rp['baseline']['sr_pct']:.1f}% -> {rp['ours']['sr_pct']:.1f}% (p={rp['p_sr3m']}) | "
          f"MinD {rp['baseline']['min_dist_m']:.2f}m -> {rp['ours']['min_dist_m']:.2f}m (p={rp['p_min_dist']}) | "
          f"Duty {rp['baseline']['duty_pct']:.1f}% -> {rp['ours']['duty_pct']:.1f}% (p={rp['p_duty']})")

    vp = vu_summary["pooled"]
    print(f"\n=== OFFICIAL 11-SCENE R2R-CE VAL-UNSEEN (n={len(vu_common)} paired = {2*len(vu_common)} runs, DeepSeek-V4.1-Flash) ===")
    print(f"  POOLED (n=55, 11 houses): OSR {vp['baseline']['osr_pct']:.1f}% -> {vp['ours']['osr_pct']:.1f}% (p={vp['p_osr']}) | "
          f"SR@3m {vp['baseline']['sr_pct']:.1f}% -> {vp['ours']['sr_pct']:.1f}% (p={vp['p_sr3m']}) | "
          f"Duty {vp['baseline']['duty_pct']:.1f}% -> {vp['ours']['duty_pct']:.1f}% (p={vp['p_duty']}) | "
          f"Coll {vp['baseline']['collisions']:.1f} -> {vp['ours']['collisions']:.1f} (p={vp['p_coll']}) | "
          f"Spend=${vp['baseline']['total_cost_usd']+vp['ours']['total_cost_usd']:.4f}")

    print("\n=== UNSEEN 3-HOUSE HM3D v0.2 (DeepSeek-V4.1-Flash, n=30 paired = 60 runs) ===")
    for h, d in hm3d_by_house.items():
        print(f"  {h:28s}: Base SR={d['baseline']['sr_pct']:5.1f}% SPL={d['baseline']['spl']:.3f} NE={d['baseline']['ne_m']:.2f}m Duty={d['baseline']['duty_pct']:5.1f}% | "
              f"Ours SR={d['ours']['sr_pct']:5.1f}% SPL={d['ours']['spl']:.3f} NE={d['ours']['ne_m']:.2f}m Duty={d['ours']['duty_pct']:5.1f}%")
    hp = hm3d_summary["pooled"]
    print(f"  POOLED (n=30)       : SR {hp['baseline']['sr_pct']:.1f}% -> {hp['ours']['sr_pct']:.1f}% (p={hp['p_sr']}) | "
          f"SPL {hp['baseline']['spl']:.3f} -> {hp['ours']['spl']:.3f} (p={hp['p_spl']}) | "
          f"NE {hp['baseline']['ne_m']:.2f}m -> {hp['ours']['ne_m']:.2f}m (p={hp['p_ne']}) | "
          f"Duty {hp['baseline']['duty_pct']:.1f}% -> {hp['ours']['duty_pct']:.1f}% (p={hp['p_duty']})")

    # --- Plot Publication Figure 5: R2R-CE (17DRP5sb8fy + 11-Scene Val-Unseen) + Unseen 3-House HM3D ---
    plt.rcParams.update({"font.size": 9.3, "axes.edgecolor": "#475569", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7), dpi=300)
    c_base = "#D95F59"
    c_ours = "#0F766E"
    c_ours2 = "#2563EB"

    # Panel A: Official R2R-CE Pure Natural Language (17DRP5sb8fy n=96 + 11-Scene Val-Unseen n=110)
    ax = axes[0]
    cats = ["17DRP5\nOSR (%)", "17DRP5\nSR@3m", "11-House VU\nOSR (%)", "11-House VU\nSR@3m"]
    base_v = [rp["baseline"]["osr_pct"], rp["baseline"]["sr_pct"], vp["baseline"]["osr_pct"], vp["baseline"]["sr_pct"]]
    ours_v = [rp["ours"]["osr_pct"], rp["ours"]["sr_pct"], vp["ours"]["osr_pct"], vp["ours"]["sr_pct"]]
    x = np.arange(len(cats))
    w = 0.35
    b1 = ax.bar(x - w / 2, base_v, w, label="Sync Baseline", color=c_base, edgecolor="white", linewidth=0.6)
    b2 = ax.bar(x + w / 2, ours_v, w, label="Ours (Adaptive $\\alpha^*$)", color=c_ours, edgecolor="white", linewidth=0.6)
    for bars in (b1, b2):
        for bar in bars:
            h_v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h_v + 1.1, f"{h_v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, 66)
    ax.set_ylabel("Navigation Rate (%)")
    ax.set_title("(a) Official R2R-CE Pure Language\n(17DRP5 $n$=96 & 11-House Val-Unseen $n$=110)", fontsize=9.0, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")

    # Panel B: Unseen 3-House HM3D Generalization
    ax = axes[1]
    h_keys = list(hm3d_by_house.keys())
    h_short = ["00337\n(186 m²)", "00770\n(299 m²)", "00861\n(126 m²)", "Pooled\n(n=30)"]
    b_sr = [hm3d_by_house[k]["baseline"]["sr_pct"] for k in h_keys] + [hp["baseline"]["sr_pct"]]
    o_sr = [hm3d_by_house[k]["ours"]["sr_pct"] for k in h_keys] + [hp["ours"]["sr_pct"]]
    x = np.arange(len(h_short))
    b1 = ax.bar(x - w / 2, b_sr, w, label="Sync Baseline", color=c_base, edgecolor="white", linewidth=0.6)
    b2 = ax.bar(x + w / 2, o_sr, w, label="Ours (Adaptive $\\alpha^*$)", color=c_ours2, edgecolor="white", linewidth=0.6)
    for bars in (b1, b2):
        for bar in bars:
            h_v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h_v + 1.0, f"{h_v:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(h_short, fontsize=8.0)
    ax.set_ylim(0, 52)
    ax.set_ylabel("Pure-Visual PointNav SR (%)")
    ax.set_title("(b) Unseen Multi-House HM3D v0.2\n(3 Homes 126–299 m², DeepSeek, $n$=60)", fontsize=9.0, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")

    # Panel C: Active Locomotion Duty Cycle Across All 4 Real-3D Benchmarks (18 Distinct Buildings, 466 Paired Runs)
    ax = axes[2]
    benches = ["10-Model\nPointNav\n(n=200)", "R2R-CE\n17DRP5\n(n=96)", "R2R-CE\n11-House VU\n(n=110)", "Unseen\nHM3D v0.2\n(n=60)"]
    b_duty = [36.6, rp["baseline"]["duty_pct"], vp["baseline"]["duty_pct"], hp["baseline"]["duty_pct"]]
    o_duty = [48.4, rp["ours"]["duty_pct"], vp["ours"]["duty_pct"], hp["ours"]["duty_pct"]]
    x = np.arange(len(benches))
    b1 = ax.bar(x - w / 2, b_duty, w, label="Sync Baseline", color=c_base, edgecolor="white", linewidth=0.6)
    b2 = ax.bar(x + w / 2, o_duty, w, label="Ours (Adaptive $\\alpha^*$)", color=c_ours, edgecolor="white", linewidth=0.6)
    for i, (bv, ov) in enumerate(zip(b_duty, o_duty)):
        ax.text(x[i] - w / 2, bv + 1.2, f"{bv:.1f}", ha="center", va="bottom", fontsize=7.2)
        ax.text(x[i] + w / 2, ov + 1.2, f"{ov:.1f}\n(+{ov-bv:.1f})", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=c_ours)
    ax.set_xticks(x)
    ax.set_xticklabels(benches, fontsize=7.6)
    ax.set_ylim(0, 84)
    ax.set_ylabel("Active Locomotion Duty Cycle (%)")
    ax.set_title("(c) Duty-Cycle Gains Across All 4 Suites\n(18 Real 3D Buildings, $n$=466 Paired)", fontsize=9.0, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")

    plt.tight_layout(w_pad=1.5)
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/fig5_r2rce_hm3d_generalization.pdf", bbox_inches="tight")
    fig.savefig("figures/fig5_r2rce_hm3d_generalization.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("\nSaved figures/fig5_r2rce_hm3d_generalization.{pdf,png}")


if __name__ == "__main__":
    main()
