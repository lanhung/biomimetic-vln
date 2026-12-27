"""Generate publication-grade Biomimetic Core Figure (figures/fig_biomimetic_core.{pdf,png}).

Three panels matching the paper's core biomimetic narrative:
  (a) Biomimetic Eye: Actual 336x224 Unified Foveated Retinal Mosaic + 4-provider live vision token billing.
  (b) Biomimetic Active Forgetting (Study A, 200 x 50-step runs): Landmark Recall & Token Compression
      in Standard (8 landmarks) and Overflow (16 > 12 capacity) regimes.
  (c) Live 3D Habitat 8-Way Ablation (Study B + Core Ablations, 80 runs on DeepSeek-V4.1-Flash):
      SPL vs. Total Tokens & Cost showing Single-Canvas Retinal Mosaic + Surprise Forgetting dominates.
"""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from PIL import Image


def main() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    study_a = json.load(open("results/study_a_forgetting_benchmark.json"))
    vision_tok = json.load(open("results/study_b_cross_provider_vision_tokens.json"))
    study_b = json.load(open("results/study_b_mosaic_forgetting_habitat.json"))

    fig = plt.figure(figsize=(14.2, 4.45), dpi=300)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.18, 1.02, 1.05], wspace=0.28, left=0.045, right=0.985, top=0.88, bottom=0.15)

    # -------------------------------------------------------------------------
    # PANEL (a): Biomimetic Eye — Retinal Mosaic + 4-Provider Vision Token Billing
    # -------------------------------------------------------------------------
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[0.95, 1.25], hspace=0.32)

    ax_img = fig.add_subplot(gs_a[0])
    mosaic_path = "figures/qualitative/mosaic_336x224.png"
    raw_path = "figures/qualitative/mosaic_raw_vga.png"
    mosaic_img = np.asarray(Image.open(mosaic_path))
    raw_img = np.asarray(Image.open(raw_path).resize((298, 224), Image.Resampling.BILINEAR))

    # Create clean side-by-side strip: Raw Frame -> Arrow -> Unified 336x224 Retinal Mosaic
    pad = 44
    h_strip = 224
    strip = np.full((h_strip, raw_img.shape[1] + pad + mosaic_img.shape[1], 3), 255, dtype=np.uint8)
    strip[:, : raw_img.shape[1]] = raw_img
    strip[:, raw_img.shape[1] + pad :] = mosaic_img
    ax_img.imshow(strip)
    ax_img.axis("off")
    ax_img.set_title("(a) Biomimetic Eye: Retinal Mosaic & Live API Tokens", pad=8)
    # Place crisp sub-labels BELOW images so they never touch the panel title
    ax_img.text(
        raw_img.shape[1] / 2,
        h_strip + 14,
        "Raw RGB-D (720p / VGA)",
        ha="center",
        va="top",
        fontsize=7.2,
        fontweight="bold",
        color="#334155",
    )
    ax_img.text(
        raw_img.shape[1] + pad + mosaic_img.shape[1] / 2,
        h_strip + 14,
        "Single-Canvas Mosaic (336x224, 1 img)",
        ha="center",
        va="top",
        fontsize=7.2,
        fontweight="bold",
        color="#0F766E",
    )
    ax_img.annotate(
        "",
        xy=(raw_img.shape[1] + pad - 4, h_strip / 2),
        xytext=(raw_img.shape[1] + 4, h_strip / 2),
        arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=2.0),
    )
    ax_img.text(
        raw_img.shape[1] + pad / 2,
        h_strip / 2 - 24,
        "Edge\n<2ms",
        ha="center",
        va="center",
        fontsize=6.4,
        color="#0F766E",
        fontweight="bold",
    )

    ax_tok = fig.add_subplot(gs_a[1])
    providers = ["DeepSeek-V4.1-Flash", "GLM-5.3-Flash", "Qwen3-VL-8B", "Claude-Sonnet-5.6"]
    short_p = ["DeepSeek\nV4.1", "GLM-5.3\nFlash", "Qwen3-VL\n8B", "Claude\nSonnet 5.6"]
    x = np.arange(len(providers))
    w = 0.19

    v_hd = [vision_tok[p]["hd_720p"]["vision_tokens"] for p in providers]
    v_vga = [vision_tok[p]["vga_640x480"]["vision_tokens"] for p in providers]
    v_3img = [vision_tok[p]["fovea_3img"]["vision_tokens"] for p in providers]
    v_mos = [vision_tok[p]["mosaic_336x224"]["vision_tokens"] for p in providers]

    ax_tok.bar(x - 1.5 * w, v_hd, w, label="720p HD", color="#94A3B8")
    ax_tok.bar(x - 0.5 * w, v_vga, w, label="640x480 VGA", color="#CBD5E1", edgecolor="#64748B", linewidth=0.5)
    ax_tok.bar(x + 0.5 * w, v_3img, w, label="3-Img Fovea", color="#F59E0B")
    b4 = ax_tok.bar(x + 1.5 * w, v_mos, w, label="Mosaic (Ours)", color="#0D9488")

    for rect, hd_val in zip(b4, v_hd):
        h_val = rect.get_height()
        pct = 100.0 * (1.0 - h_val / hd_val)
        ax_tok.text(
            rect.get_x() + rect.get_width() / 2.0,
            h_val + 28,
            f"{int(h_val)}\n(-{pct:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=6.3,
            fontweight="bold",
            color="#0F766E",
        )
    ax_tok.set_xticks(x)
    ax_tok.set_xticklabels(short_p)
    ax_tok.set_ylabel("Live Billed Vision Tokens")
    ax_tok.set_ylim(0, 1620)
    ax_tok.grid(axis="y", linestyle="--", alpha=0.3)
    ax_tok.legend(loc="upper center", ncol=4, frameon=True, framealpha=0.92, borderpad=0.25, handletextpad=0.35, columnspacing=0.6, fontsize=6.5)

    # -------------------------------------------------------------------------
    # PANEL (b): Biomimetic Active Forgetting (Study A, 200 x 50-step trajectories)
    # -------------------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1])
    pols = [
        ("Unbounded (No Forgetting)", "Unbounded\n(No Forget)", "#64748B"),
        ("Naive FIFO Forgetting", "Naive FIFO\n(M=12)", "#EF4444"),
        ("Uniform Subsampling (k=4)", "Uniform\n(k=4, M=12)", "#F59E0B"),
        ("Surprise-Driven Forgetting (Ours)", "Surprise\n(Ours, M=12)", "#0D9488"),
    ]
    std_p = study_a["policies"]
    ovf_p = study_a["overflow_16_landmarks"]["policies"]

    xf = np.arange(len(pols))
    wf = 0.28
    rec_std = [std_p[k]["landmark_recall_pct"] for k, _, _ in pols]
    rec_ovf = [ovf_p[k]["top_surprise_recall_pct"] for k, _, _ in pols]
    tok50 = [std_p[k]["tokens_step50"] for k, _, _ in pols]

    ax_f.bar(xf - wf / 2, rec_std, wf, label="8-Landmark Recall (%)", color=[c for _, _, c in pols], alpha=0.92)
    ax_f.bar(
        xf + wf / 2,
        rec_ovf,
        wf,
        label="Overflow Top-12 Recall (%)",
        color=[c for _, _, c in pols],
        alpha=0.45,
        hatch="//",
        edgecolor="#1E293B",
        linewidth=0.6,
    )

    for i, (r1, r2, tk) in enumerate(zip(rec_std, rec_ovf, tok50)):
        ax_f.text(xf[i] - wf / 2, r1 + 2.2, f"{r1:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax_f.text(xf[i] + wf / 2, r2 + 2.2, f"{r2:.0f}%", ha="center", va="bottom", fontsize=6.7, color="#334155")
        lbl_tok = f"{tk/1000:.1f}k tok" if tk >= 1000 else f"{int(round(tk))} tok"
        bg = "#FEE2E2" if tk > 5000 else ("#CCFBF1" if i == 3 else "#F1F5F9")
        tc = "#991B1B" if tk > 5000 else ("#0F766E" if i == 3 else "#334155")
        ax_f.text(
            xf[i],
            114.5,
            lbl_tok,
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color=tc,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=bg, edgecolor=tc, linewidth=0.6),
        )

    ax_f.set_xticks(xf)
    ax_f.set_xticklabels([lbl for _, lbl, _ in pols])
    ax_f.set_ylabel("Key Landmark Recall at Step 50 (%)")
    ax_f.set_ylim(0, 127)
    ax_f.set_yticks([0, 25, 50, 75, 100])
    ax_f.grid(axis="y", linestyle="--", alpha=0.3)
    ax_f.set_title("(b) Active Forgetting (200 x 50-Step Trials)", pad=8)
    ax_f.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), frameon=True, framealpha=0.92, borderpad=0.35)
    ax_f.annotate(
        "48.2x fewer tokens than Unbounded\n100% Origin Retained (0% FIFO)",
        xy=(2.88, 101),
        xytext=(0.68, 74),
        fontsize=6.7,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDFA", edgecolor="#0D9488", lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color="#0D9488", lw=1.2, connectionstyle="arc3,rad=-0.16"),
    )

    # -------------------------------------------------------------------------
    # PANEL (c): Live 3D Habitat 8-Way Ablation (DeepSeek-V4.1-Flash, 80 runs)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[2])
    sb = study_b["summary"]
    mos_tok = sb["ours_foveated_mosaic"]["tokens"] / 1000.0
    fifo_tok = sb["ablation_fifo_forgetting"]["tokens"] / 1000.0
    fifo_spl = sb["ablation_fifo_forgetting"]["spl"]

    # Explicit non-overlapping label positions (data coords + optional thin leader line)
    ablation_pts = [
        ("Sync Baseline\n(4-Fr VGA)", 22.526, 0.400, "#64748B", "s", (19.6, 0.445), True),
        ("w/o Bounded\nMemory", 18.080, 0.700, "#8B5CF6", "D", (18.2, 0.732), False),
        ("Fixed a=0.45", 15.332, 0.668, "#F59E0B", "^", (16.4, 0.630), True),
        ("w/o Async", 13.656, 0.700, "#3B82F6", "v", (14.4, 0.735), True),
        ("Ours (3-Img Fovea)", 13.421, 0.700, "#0284C7", "o", (14.2, 0.575), True),
        ("w/o Fovea (1xVGA)", 12.230, 0.600, "#EC4899", "X", (13.3, 0.525), True),
        ("FIFO Forgetting\n(Mosaic)", fifo_tok, fifo_spl, "#EF4444", "P", (10.25, 0.560), True),
        ("Ours (Mosaic +\nSurprise, $0.0015)", mos_tok, 0.700, "#0D9488", "*", (10.2, 0.742), False),
    ]

    for name, tok_k, spl, col, mk, (lx, ly), use_arrow in ablation_pts:
        sz = 200 if mk == "*" else 68
        ec = "#0F172A" if mk == "*" else "white"
        lw = 1.0 if mk == "*" else 0.7
        ax_c.scatter(tok_k, spl, s=sz, c=col, marker=mk, edgecolors=ec, linewidths=lw, zorder=5 if mk == "*" else 4)
        fw = "bold" if ("Ours (Mosaic" in name or "FIFO" in name) else "normal"
        tc = "#0F766E" if mk == "*" else ("#B91C1C" if "FIFO" in name else "#1E293B")
        ap = dict(arrowstyle="-", color="#94A3B8", lw=0.75, shrinkA=2, shrinkB=4) if use_arrow else None
        ax_c.annotate(
            name,
            xy=(tok_k, spl),
            xytext=(lx, ly),
            fontsize=6.6,
            fontweight=fw,
            color=tc,
            arrowprops=ap,
        )

    # Dashed arrow showing 3-Img Fovea -> Single-Canvas Mosaic compression
    ax_c.annotate(
        "",
        xy=(mos_tok + 0.32, 0.700),
        xytext=(13.421 - 0.30, 0.700),
        arrowprops=dict(arrowstyle="-|>", color="#0D9488", lw=1.6, ls="--"),
    )
    ax_c.text(12.35, 0.677, "-16.9% tok", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#0F766E")

    ax_c.axvspan(9.8, 11.75, ymin=0.73, ymax=1.0, color="#CCFBF1", alpha=0.32, zorder=1)
    ax_c.set_xlim(9.8, 24.0)
    ax_c.set_ylim(0.35, 0.795)
    ax_c.set_xlabel("Cumulative Tokens / Episode (k, lower is better)")
    ax_c.set_ylabel("Real-3D Navigation SPL (higher is better)")
    ax_c.grid(True, linestyle="--", alpha=0.3)
    ax_c.set_title("(c) Live 3D 8-Way Ablation (DeepSeek-V4.1)", pad=8)

    os.makedirs("figures", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    for out_dir in ["figures", "paper/figures"]:
        fig.savefig(os.path.join(out_dir, "fig_biomimetic_core.pdf"))
        fig.savefig(os.path.join(out_dir, "fig_biomimetic_core.png"), dpi=220)
    print("Saved figures/fig_biomimetic_core.{pdf,png}")


if __name__ == "__main__":
    main()
