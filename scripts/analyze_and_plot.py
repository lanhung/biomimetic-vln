"""Publication-Grade Analysis & Figure Generator for Biomimetic Dual-System VLN (S2-S1-S0).

Reads raw experimental JSON results from:
- results/scaling_and_stress_results.json
- results/real_vlm_habitat_results.json
- results/real_vlm_qwen3_results.json (optional cross-model)
- results/habitat_episodes.json

Produces vector PDF + 300-DPI PNG figures in figures/ and prints exact summary tables.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Dict, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

# Clean academic typography & colorblind-safe Okabe-Ito palette
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    }
)

COLORS = {
    "ours": "#0072B2",       # Deep Blue
    "wo_async": "#009E73",   # Teal Green
    "wo_memory": "#E69F00",  # Amber
    "wo_fovea": "#CC79A7",   # Muted Purple
    "baseline": "#D55E00",   # Vermilion
    "gray": "#555555",
}


def plot_fig1_qualitative_fovea(qual_dir: str, out_dir: str) -> None:
    """Figure 1: Real 3D Photogrammetry Foveated Vision & Dynamic Obstacle Reflex Strip."""
    # Find available captured episodes in qual_dir
    ep_prefixes = []
    if os.path.isdir(qual_dir):
        for fn in sorted(os.listdir(qual_dir)):
            if fn.endswith("_full_rois.png"):
                ep_prefixes.append(fn.replace("_full_rois.png", ""))

    if not ep_prefixes:
        print("Skipping Fig 1 (no qualitative frames found yet)")
        return

    # Pick up to 2 distinct scenes (e.g., apartment_1 and skokloster-castle)
    chosen = []
    seen_scenes = set()
    for p in ep_prefixes:
        scene = p.split("_ep")[0]
        if scene not in seen_scenes:
            chosen.append(p)
            seen_scenes.add(scene)
        if len(chosen) == 2:
            break
    if len(chosen) < 2 and len(ep_prefixes) >= 2:
        chosen = ep_prefixes[:2]

    n_rows = len(chosen)
    fig = plt.figure(figsize=(10.5, 3.1 * n_rows))
    gs = gridspec.GridSpec(n_rows, 4, width_ratios=[2.1, 1.0, 1.0, 1.0], wspace=0.18, hspace=0.30)

    for row, pref in enumerate(chosen):
        scene_label = pref.split("_ep")[0].replace("_", " ").replace("-", " ").title()
        full_path = os.path.join(qual_dir, f"{pref}_full_rois.png")
        periph_path = os.path.join(qual_dir, f"{pref}_peripheral_112.png")
        roi1_path = os.path.join(qual_dir, f"{pref}_fovea_crop_1.png")
        roi2_path = os.path.join(qual_dir, f"{pref}_fovea_crop_2.png")

        ax0 = fig.add_subplot(gs[row, 0])
        ax0.imshow(Image.open(full_path))
        ax0.set_title(f"{scene_label}: Raw RGB-D + Edge ROI Proposals", fontsize=9.5)
        ax0.axis("off")

        ax1 = fig.add_subplot(gs[row, 1])
        ax1.imshow(Image.open(periph_path))
        ax1.set_title("Peripheral (112×112)\n16 ViT Tokens", fontsize=8.8)
        ax1.axis("off")

        ax2 = fig.add_subplot(gs[row, 2])
        if os.path.exists(roi1_path):
            ax2.imshow(Image.open(roi1_path))
            ax2.set_title("Fovea ROI-1 (224×224)\n64 ViT Tokens", fontsize=8.8)
        else:
            ax2.text(0.5, 0.5, "No ROI-1", ha="center", va="center")
        ax2.axis("off")

        ax3 = fig.add_subplot(gs[row, 3])
        if os.path.exists(roi2_path):
            ax3.imshow(Image.open(roi2_path))
            ax3.set_title("Fovea ROI-2 (224×224)\n64 ViT Tokens", fontsize=8.8)
        else:
            ax3.text(0.5, 0.5, "No ROI-2", ha="center", va="center")
        ax3.axis("off")

    fig.suptitle(
        "Biomimetic Foveated Visual Encoding on Real 3D Photogrammetry Scans (87.8% Pixel & 88.0% ViT Token Reduction vs. 720p)",
        fontsize=10.5,
        fontweight="bold",
        y=0.99,
    )
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, "fig1_foveated_examples.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig1_foveated_examples.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig1_foveated_examples.pdf")


def plot_fig2_scaling_and_memory(scaling_data: Dict[str, Any], out_dir: str) -> None:
    """Figure 2: 3-Panel Real-VLM Token/Latency Scaling + 50-Step O(1) Memory Bound."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))

    # --- Panel (a): Resolution Scaling on Real VLMs ---
    ax = axes[0]
    res_rows = scaling_data["vlm_scaling"]["resolution_scaling_real_vlm"]
    models = sorted(list({r["model"] for r in res_rows}))
    modes = ["Foveated (112² + Top-2 224²)", "Full VGA (640×480)", "Full HD (1280×720)"]
    short_modes = ["Foveated\n(Ours)", "Full VGA\n(640×480)", "Full HD\n(1280×720)"]
    x = np.arange(len(modes))
    width = 0.34
    m_colors = ["#0072B2", "#009E73"]
    m_labels = {
        "qwen2.5-vl-3b-instruct": "Qwen2.5-VL-3B",
        "qwen3-vl-2b-instruct": "Qwen3-VL-2B",
    }

    for i, m in enumerate(models):
        vals = []
        lats = []
        for mode in modes:
            match = [r for r in res_rows if r["model"] == m and r["mode"] == mode]
            vals.append(match[0]["prompt_tokens"] if match else 0)
            lats.append(match[0]["latency_sec"] if match else 0)
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=m_labels.get(m, m), color=m_colors[i % 2], alpha=0.9)
        for b, lat in zip(bars, lats):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 25,
                f"{int(b.get_height())}\n({lat:.0f}s)",
                ha="center",
                va="bottom",
                fontsize=7.0,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(short_modes)
    ax.set_ylabel("Real VLM Prompt Tokens")
    ax.set_title("(a) Single-Call Resolution Scaling")
    ax.set_ylim(0, max(r["prompt_tokens"] for r in res_rows) * 1.28)
    ax.legend(frameon=False, loc="upper left")

    # --- Panel (b): Multi-Frame History Scaling on Real VLMs ---
    ax = axes[1]
    hist_rows = scaling_data["vlm_scaling"]["history_scaling_real_vlm"]
    ax_lat = ax.twinx()
    ax_lat.spines["top"].set_visible(False)

    for i, m in enumerate(models):
        sub = sorted([r for r in hist_rows if r["model"] == m], key=lambda r: r["history_frames"])
        hs = [r["history_frames"] for r in sub]
        toks = [r["prompt_tokens"] for r in sub]
        lats = [r["latency_sec"] for r in sub]
        ax.plot(hs, toks, "o-", color=m_colors[i % 2], linewidth=2.0, label=f"{m_labels.get(m, m)} Tokens")
        ax_lat.plot(hs, lats, "s--", color=m_colors[i % 2], alpha=0.55, linewidth=1.3, label=f"{m_labels.get(m, m)} Latency")

    # Plot Ours flat O(1) reference line from real Foveated call
    ours_ref = np.mean([r["prompt_tokens"] for r in res_rows if "Foveated" in r["mode"]])
    ax.axhline(ours_ref, color=COLORS["baseline"], linestyle=":", linewidth=2.0, label=f"Ours O(1) Foveated ({int(ours_ref)} tok)")
    ax.set_xlabel("Historical Frames Attached (H)")
    ax.set_ylabel("Real Prompt Tokens")
    ax_lat.set_ylabel("Real Inference Latency (s)", color="#555555")
    ax.set_title("(b) Multi-Frame Context Bloat")
    ax.set_xticks([1, 2, 4, 6, 8])
    ax.legend(frameon=False, loc="upper left", fontsize=7.2)

    # --- Panel (c): 50-Step Long-Horizon Context Trajectory ---
    ax = axes[2]
    mc = scaling_data["memory_50_step_curve"]
    steps = mc["steps"]
    ax.plot(steps, np.array(mc["unbounded_total_prompt_tokens"]) / 1000.0, "-", color=COLORS["baseline"], linewidth=2.0, label="Unbounded Full-History")
    ax.plot(steps, np.array(mc["sliding8_total_prompt_tokens"]) / 1000.0, "--", color=COLORS["wo_memory"], linewidth=2.0, label="8-Frame Sliding Window")
    ax.plot(steps, np.array(mc["ours_total_prompt_tokens"]) / 1000.0, "-", color=COLORS["ours"], linewidth=2.4, label="Ours (Surprise-Gated O(1))")
    ax.set_yscale("log")
    ax.set_xlabel("Navigation Decision Step (t)")
    ax.set_ylabel("Prompt Tokens per Call (×10³, log)")
    ax.set_title("(c) 50-Step Horizon Complexity")
    ax.legend(frameon=True, facecolor="white", framealpha=0.85, edgecolor="none", loc="center right", bbox_to_anchor=(1.0, 0.43), fontsize=7.6)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_vlm_scaling_memory.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig2_vlm_scaling_memory.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig2_vlm_scaling_memory.pdf")


def plot_fig3_latency_stress(scaling_data: Dict[str, Any], out_dir: str) -> None:
    """Figure 3: Cloud Latency Resilience (0s to 15s) - Completion Time & Motion Duty Cycle."""
    rows = scaling_data["latency_stress_sweep"]
    lats = [r["cloud_latency_sec"] for r in rows]
    base_t = [r["baseline_total_time_sec"] for r in rows]
    ours_t = [r["ours_total_time_sec"] for r in rows]
    base_d = [r["baseline_duty_cycle"] * 100.0 for r in rows]
    ours_d = [r["ours_duty_cycle"] * 100.0 for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.3))

    ax1.plot(lats, base_t, "s--", color=COLORS["baseline"], linewidth=2.2, markersize=6, label="Baseline (Sync Stop-and-Think)")
    ax1.plot(lats, ours_t, "o-", color=COLORS["ours"], linewidth=2.4, markersize=6, label="Ours (Async S2-S1-S0 + Pipelining)")
    ax1.axvline(10.0, color="#666666", linestyle=":", linewidth=1.2)
    ax1.annotate("Target 10s\nCloud Regime", xy=(10.0, ours_t[3] + 5), xytext=(6.0, 185),
                 arrowprops=dict(arrowstyle="->", color="#444444", lw=1.1), fontsize=8.0, ha="center")
    offsets = {5.0: (0.0, -24), 10.0: (0.2, -24), 15.0: (-1.3, 14)}
    for l, bt, ot in zip(lats, base_t, ours_t):
        if l in offsets:
            sp = bt / max(ot, 1e-6)
            dx, dy = offsets[l]
            ax1.text(l + dx, ot + dy, f"{sp:.1f}× faster", ha="center", fontsize=8.0, color=COLORS["ours"], fontweight="bold")
    ax1.set_xlabel("Cloud VLM Inference Latency L (s)")
    ax1.set_ylabel("Total Navigation Time (s)")
    ax1.set_ylim(0, max(base_t) * 1.12)
    ax1.set_title("(a) End-to-End Episode Duration vs. Latency")
    ax1.legend(frameon=False, loc="upper left")

    ax2.plot(lats, base_d, "s--", color=COLORS["baseline"], linewidth=2.2, markersize=6, label="Baseline Duty Cycle")
    ax2.plot(lats, ours_d, "o-", color=COLORS["ours"], linewidth=2.4, markersize=6, label="Ours Duty Cycle")
    ax2.axvline(10.0, color="#666666", linestyle=":", linewidth=1.2)
    ax2.set_xlabel("Cloud VLM Inference Latency L (s)")
    ax2.set_ylabel("Motion Duty Cycle (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("(b) Continuous Locomotion Duty Cycle")
    ax2.legend(frameon=False, loc="upper right")

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_latency_stress.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig3_latency_stress.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig3_latency_stress.pdf")


def plot_fig4_habitat_ablations(runs: List[Dict[str, Any]], out_dir: str) -> None:
    """Figure 4: Main Real-VLM Habitat 3D Benchmark & 5-Way Ablation Comparison."""
    order = ["baseline", "wo_fovea", "wo_memory", "wo_async", "ours"]
    labels = {
        "baseline": "Baseline\n(Sync)",
        "wo_fovea": "w/o\nFovea",
        "wo_memory": "w/o\nMemory",
        "wo_async": "w/o\nAsync",
        "ours": "Ours\n(Full)",
    }

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in runs:
        grouped[r["method_key"]].append(r)

    present = [k for k in order if k in grouped]
    if not present:
        return

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35))
    x = np.arange(len(present))
    cols = [COLORS[k] for k in present]
    scene_markers = {"van-gogh-room": "o", "skokloster-castle": "^", "apartment_1": "s"}

    # (a) Total Tokens (in thousands) + Peak Prompt Tokens
    tok_means = [np.mean([r["total_tokens"] for r in grouped[k]]) / 1000.0 for k in present]
    b1 = axes[0].bar(x, tok_means, width=0.58, color=cols, alpha=0.88, edgecolor="black", linewidth=0.6, zorder=2)
    for idx, k in enumerate(present):
        for r in grouped[k]:
            mk = scene_markers.get(r["scene_name"], "o")
            axes[0].scatter([idx], [r["total_tokens"] / 1000.0], marker=mk, s=22, color="black", alpha=0.55, zorder=4)
    for bar, val in zip(b1, tok_means):
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, val + 0.55, f"{val:.1f}k", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([labels[k] for k in present], fontsize=8.2)
    axes[0].set_ylabel("Mean Cumulative Tokens / Ep. (×10³)")
    axes[0].set_title("(a) Multimodal Token Cost")
    axes[0].set_ylim(0, max(r["total_tokens"] for r in runs) / 1000.0 * 1.15)

    # (b) End-to-End Navigation Time (sim sec)
    time_means = [np.mean([r["total_sim_time_sec"] for r in grouped[k]]) for k in present]
    b2 = axes[1].bar(x, time_means, width=0.58, color=cols, alpha=0.88, edgecolor="black", linewidth=0.6, zorder=2)
    for idx, k in enumerate(present):
        for r in grouped[k]:
            mk = scene_markers.get(r["scene_name"], "o")
            axes[1].scatter([idx], [r["total_sim_time_sec"]], marker=mk, s=22, color="black", alpha=0.55, zorder=4)
    for bar, val in zip(b2, time_means):
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, val + 10.0, f"{val:.0f}s", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([labels[k] for k in present], fontsize=8.2)
    axes[1].set_ylabel("Mean Navigation Time (s)")
    axes[1].set_title("(b) Real-Time Episode Duration")
    axes[1].set_ylim(0, 345)

    # (c) Success Rate (%) & SPL (x100)
    sr_vals = [100.0 * np.mean([1.0 if r["success"] else 0.0 for r in grouped[k]]) for k in present]
    spl_vals = [100.0 * np.mean([r["spl"] for r in grouped[k]]) for k in present]
    w = 0.36
    b3a = axes[2].bar(x - w / 2, sr_vals, w, color=cols, alpha=0.92, edgecolor="black", linewidth=0.6, label="SR (%)")
    b3b = axes[2].bar(x + w / 2, spl_vals, w, color=cols, alpha=0.42, hatch="//", edgecolor="black", linewidth=0.6, label="SPL (×100)")
    for bar, val in zip(b3a, sr_vals):
        axes[2].text(bar.get_x() + bar.get_width() / 2.0, val + 2.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    for bar, val in zip(b3b, spl_vals):
        axes[2].text(bar.get_x() + bar.get_width() / 2.0, val + 2.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.4)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([labels[k] for k in present], fontsize=8.2)
    axes[2].set_ylabel("Navigation Performance (%)")
    axes[2].set_ylim(0, 100)
    axes[2].set_title("(c) Success Rate & SPL")
    axes[2].legend(frameon=False, loc="upper left")

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_habitat_ablations.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig4_habitat_ablations.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig4_habitat_ablations.pdf")


def plot_fig5_topdown_trajectories(episodes_data: Dict[str, Any], runs: List[Dict[str, Any]], out_dir: str) -> None:
    """Figure 5: Top-Down Real Habitat NavMesh Floorplans with Baseline vs Ours Trajectories & Episodic Nodes."""
    ep_map = {e["episode_id"]: e for e in episodes_data["episodes"]}
    scenes_meta = episodes_data["scenes"]

    # Pick best contrasting episodes (one apartment_1, one skokloster-castle) where Ours succeeded
    selected_eps = []
    for target_scene in ("apartment_1", "skokloster-castle"):
        cands = [r for r in runs if r["method_key"] == "ours" and r["scene_name"] == target_scene and r["success"]]
        if not cands:
            cands = [r for r in runs if r["method_key"] == "ours" and r["scene_name"] == target_scene]
        if cands:
            # Prefer dynamic obstacle episode if available
            cands.sort(key=lambda r: (r.get("dynamic_obstacle_injected", False), r["spl"]), reverse=True)
            selected_eps.append(cands[0]["episode_id"])

    if not selected_eps:
        return

    fig, axes = plt.subplots(1, len(selected_eps), figsize=(5.4 * len(selected_eps), 4.2))
    if len(selected_eps) == 1:
        axes = [axes]

    for ax, ep_id in zip(axes, selected_eps):
        ep = ep_map[ep_id]
        s_meta = scenes_meta[ep["scene_name"]]
        pts = np.array(s_meta["floor_samples_2d"])
        # Filter to same floor level
        floor_mask = np.abs(pts[:, 2] - ep["floor_y"]) < 0.6
        pts = pts[floor_mask] if np.any(floor_mask) else pts

        ax.scatter(pts[:, 0], pts[:, 1], s=4, c="#E2E6EC", alpha=0.85, zorder=1, label="Navigable Floor")

        # Geodesic shortest path
        wps = np.array(ep["waypoints_2d"])
        ax.plot(wps[:, 0], wps[:, 1], ":", color="#444444", linewidth=1.8, zorder=2, label="Geodesic Optimal")

        # Baseline trajectory
        base_runs = [r for r in runs if r["episode_id"] == ep_id and r["method_key"] == "baseline"]
        if base_runs and base_runs[0].get("trajectory_2d"):
            bt = np.array(base_runs[0]["trajectory_2d"])
            ax.plot(bt[:, 0], bt[:, 1], "--", color=COLORS["baseline"], linewidth=2.0, zorder=3,
                    label=f"Baseline ({base_runs[0]['total_tokens']//1000}k tok)")

        # Ours trajectory + episodic nodes
        ours_runs = [r for r in runs if r["episode_id"] == ep_id and r["method_key"] == "ours"]
        if ours_runs and ours_runs[0].get("trajectory_2d"):
            ot = np.array(ours_runs[0]["trajectory_2d"])
            ax.plot(ot[:, 0], ot[:, 1], "-", color=COLORS["ours"], linewidth=2.5, zorder=4,
                    label=f"Ours ({ours_runs[0]['total_tokens']//1000}k tok, SPL={ours_runs[0]['spl']:.2f})")
            enodes = ours_runs[0].get("episodic_nodes", [])
            if enodes:
                ex = [n["x"] for n in enodes]
                ey = [n["y"] for n in enodes]
                ax.scatter(ex, ey, s=55, c="#FFD700", edgecolors="black", linewidths=0.9, marker="D", zorder=6,
                           label="Surprise Episodic Nodes")

        # Start & Goal markers
        ax.scatter([ep["start_pose"]["x"]], [ep["start_pose"]["y"]], s=90, c="#009E73", edgecolors="black", marker="o", zorder=7, label="Start")
        ax.scatter([ep["goal_xy"][0]], [ep["goal_xy"][1]], s=140, c="#D55E00", edgecolors="black", marker="*", zorder=7, label="Goal")

        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("World X (m)")
        ax.set_ylabel("World Y (m)")
        title_scene = ep["scene_name"].replace("_", " ").replace("-", " ").title()
        ax.set_title(f"{title_scene} ({ep_id}, d*={ep['geodesic_distance_m']:.1f}m)")
        ax.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=7.4, loc="best")

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig5_trajectories_topdown.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig5_trajectories_topdown.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig5_trajectories_topdown.pdf")


def summarize_results(runs: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in runs:
        grouped[r["method_key"]].append(r)

    print(f"\n=== SUMMARY TABLE: {label} ===")
    print(f"{'Method':28s} | {'N':>2s} | {'SR%':>5s} | {'SPL':>5s} | {'Time(s)':>7s} | {'Duty%':>5s} | {'Calls':>5s} | {'Tokens':>8s} | {'PeakTok':>7s} | {'Coll':>4s} | {'S0(ms)':>6s}")
    print("-" * 115)
    summary: Dict[str, Any] = {}
    for k in ["baseline", "wo_fovea", "wo_memory", "wo_async", "ours"]:
        if k not in grouped:
            continue
        rs = grouped[k]
        sr = 100.0 * np.mean([1.0 if r["success"] else 0.0 for r in rs])
        spl = float(np.mean([r["spl"] for r in rs]))
        t_sim = float(np.mean([r["total_sim_time_sec"] for r in rs]))
        duty = 100.0 * float(np.mean([r["moving_time_sec"] / max(r["total_sim_time_sec"], 1e-6) for r in rs]))
        calls = float(np.mean([r["s2_api_calls"] for r in rs]))
        toks = float(np.mean([r["total_tokens"] for r in rs]))
        ptoks = float(np.mean([r["peak_prompt_tokens"] for r in rs]))
        coll = float(np.mean([r["collisions"] for r in rs]))
        rx_all = [x for r in rs for x in r.get("emergency_reaction_ms", [])]
        rx = float(np.mean(rx_all)) if rx_all else 0.0
        name = rs[0]["method_name"]
        print(
            f"{name[:28]:28s} | {len(rs):2d} | {sr:5.1f} | {spl:5.3f} | {t_sim:7.1f} | {duty:5.1f} | {calls:5.1f} | {toks:8.0f} | {ptoks:7.0f} | {coll:4.2f} | {rx:6.2f}"
        )
        summary[k] = {
            "method_name": name,
            "n_episodes": len(rs),
            "sr_pct": round(sr, 1),
            "spl": round(spl, 3),
            "avg_sim_time_sec": round(t_sim, 2),
            "avg_wall_time_sec": round(float(np.mean([r["total_wall_time_sec"] for r in rs])), 2),
            "duty_cycle_pct": round(duty, 1),
            "avg_s2_calls": round(calls, 2),
            "avg_total_tokens": round(toks, 1),
            "avg_peak_prompt_tokens": round(ptoks, 1),
            "avg_collisions": round(coll, 2),
            "avg_s0_reaction_ms": round(rx, 2),
            "total_emergency_stops": int(sum(r.get("emergency_stops", 0) for r in rs)),
            "recovery_attempts": int(sum(r.get("recovery_attempts", 0) for r in rs)),
            "recovery_successes": int(sum(r.get("recovery_successes", 0) for r in rs)),
        }
    return summary


def main() -> None:
    os.makedirs("figures", exist_ok=True)
    scaling_path = "results/scaling_and_stress_results.json"
    qwen25_path = "results/real_vlm_habitat_results.json"
    qwen3_path = "results/real_vlm_qwen3_results.json"
    ep_path = "results/habitat_episodes.json"

    summary_out: Dict[str, Any] = {}

    plot_fig1_qualitative_fovea("figures/qualitative", "figures")

    if os.path.exists(scaling_path):
        scaling = json.load(open(scaling_path, "r", encoding="utf-8"))
        plot_fig2_scaling_and_memory(scaling, "figures")
        plot_fig3_latency_stress(scaling, "figures")
        summary_out["scaling"] = scaling

    episodes = json.load(open(ep_path, "r", encoding="utf-8")) if os.path.exists(ep_path) else None

    if os.path.exists(qwen25_path):
        q25 = json.load(open(qwen25_path, "r", encoding="utf-8"))["runs"]
        summary_out["qwen25_vl_3b"] = summarize_results(q25, "Qwen2.5-VL-3B-Instruct (Real 3D Habitat Scans)")
        plot_fig4_habitat_ablations(q25, "figures")
        if episodes:
            plot_fig5_topdown_trajectories(episodes, q25, "figures")

    if os.path.exists(qwen3_path):
        q3 = json.load(open(qwen3_path, "r", encoding="utf-8"))["runs"]
        summary_out["qwen3_vl_2b"] = summarize_results(q3, "Qwen3-VL-2B-Instruct (Cross-Model Real 3D Habitat Scans)")

    with open("results/paper_summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    print("\nSaved results/paper_summary_metrics.json")


if __name__ == "__main__":
    main()
