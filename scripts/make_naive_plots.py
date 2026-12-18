#!/usr/bin/env python3
"""Generate publication-grade charts for the Naive-N0.5-Flash + NaiveRT Ultrafast infer-climb v4 benchmark.

Reads directly from:
  - runs/naive_n05_flash/naive_scoreboard_v4.json
  - results/scoreboard_v4_complete.json

Writes PNG + SVG figures to assets/plots/naive_n05_flash/:
  1. naive_fig1_hero_arms.{png,svg}
  2. naive_fig2_pareto_and_cache.{png,svg}
  3. naive_fig3_per_task_breakdown.{png,svg}
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
_RUN_SB = REPO_ROOT / "runs" / "naive_n05_flash" / "naive_scoreboard_v4.json"
NAIVE_SB_PATH = _RUN_SB if _RUN_SB.is_file() else (REPO_ROOT / "results" / "naive_n05_flash_scoreboard_v4.json")
V4_SB_PATH = REPO_ROOT / "results" / "scoreboard_v4_complete.json"
OUT_DIR = REPO_ROOT / "assets" / "plots" / "naive_n05_flash"

# Okabe-Ito colorblind-safe palette matching infer-climb's published style
C_NAIVE_UF = "#56B4E9"     # Sky blue (Ultrafast)
C_NAIVE_16K = "#9CA3AF"    # Cool gray (Flash 16k bare)
C_NAIVE_CACHE = "#6B7280"  # Darker gray (Flash 16k +130K)
C_NAIVE_HYB = "#D55E00"    # Vermilion highlight (Hybrid v1 Rescue)
C_NAIVE_32K = "#0072B2"    # Deep blue (Flash 32k ablation)
C_NAIVE_H2 = "#0F766E"     # Deep teal (Hybrid v2 strict 3-eval parity)
C_NAIVE_H3 = "#7C3AED"     # Violet (Hybrid v3 Ultrafast verify-repair swarm)
C_INK = "#E69F00"          # Amber (Inkling-2-Small)
C_GLM = "#3B82F6"          # Blue (GLM-5.3-Flash)
C_OPUS = "#009E73"         # Bluish green (Claude Opus 5.5)
C_NEON = "#CC79A7"         # Reddish purple (Gemini 4 Neon)
C_INK_TEXT = "#111827"
C_MUTED = "#4B5563"
C_SPINE = "#D1D5DB"

# Outcome stack colors
C_KEEP = "#009E73"
C_REJECT = "#93C5FD"
C_ERR = "#F59E0B"
C_INV = "#FCA5A5"
C_TRUNC = "#B91C1C"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.edgecolor": C_MUTED,
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "xtick.color": C_INK_TEXT,
            "ytick.color": C_INK_TEXT,
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": C_SPINE,
            "grid.linestyle": ":",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.35,
            "grid.color": "#9CA3AF",
            "svg.fonttype": "none",
        }
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=240, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def make_fig1_hero(naive_sb: dict[str, Any], v4_arms: dict[str, Any]) -> None:
    """Two-panel hero card: verified GPU speedups across 7 Naive arms + turn-outcome anatomy."""
    arms = {a["id"]: a for a in naive_sb["kernel_arms"]}
    order = [
        ("naive_flash__A_base_16k", "Flash Bare\n(16k)", C_NAIVE_16K),
        ("naive_flash__B_cached130k_16k", "Flash+130K\n(16k)", C_NAIVE_CACHE),
        ("naive_ultrafast__A_base_16k", "Ultrafast\n(1.45k tok/s)", C_NAIVE_UF),
        ("naive_flash__A_base_32k", "Flash Bare\n(32k)", C_NAIVE_32K),
        ("naive_hybrid__H_flash_ultrafast_16k", "Hybrid v1\n(16k rescue)", C_NAIVE_HYB),
        ("naive_hybrid_v2__H2_strict_8k", "Hybrid v2\n(SSE-8k)", C_NAIVE_H2),
        ("naive_hybrid_v3__H3_swarm_7k", "Hybrid v3*\n(UF Swarm)", C_NAIVE_H3),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 6.8), gridspec_kw={"width_ratios": [1.34, 1.0]})
    fig.subplots_adjust(wspace=0.28, top=0.81, bottom=0.25)

    fig.suptitle(
        "Naive-N0.5-Flash & NaiveRT Ultrafast on Live NVIDIA L4 GPUs (infer-climb v4, 20 Ops x 3 Turns)",
        fontsize=13.8,
        fontweight="bold",
        color=C_INK_TEXT,
        y=0.96,
    )
    fig.text(
        0.5,
        0.895,
        "Strict 6-gate anti-hack verifier | SSE-8k thinking cap + Ultrafast reaches 1.66x at strict 3-eval parity ($0.15); "
        "Ultrafast verify-repair swarm* reaches 1.96x ($0.11)",
        ha="center",
        fontsize=9.6,
        color=C_MUTED,
        parse_math=False,
    )

    # --- Panel A: 19-op & L2 geomean bars ---
    x = np.arange(len(order))
    w = 0.36
    gm19 = [arms[k]["gm_no14"] for k, _, _ in order]
    l2gm = [arms[k]["l2_gm_no14"] for k, _, _ in order]
    colors = [c for _, _, c in order]

    bars1 = ax1.bar(x - w / 2, gm19, width=w, color=colors, edgecolor="#1F2937", linewidth=0.7, label="19-op Geomean")
    bars2 = ax1.bar(
        x + w / 2,
        l2gm,
        width=w,
        color=colors,
        alpha=0.42,
        edgecolor="#1F2937",
        linewidth=0.7,
        hatch="//",
        label="Fused L2 Geomean (9 ops)",
    )
    ax1.axhline(1.0, color="#6B7280", linewidth=0.9, linestyle="-")
    # Reference lines from infer-climb v4
    ink_base = v4_arms["inkling2s__A_base"]["gm_no14"]
    glm_base = v4_arms["glm53__A_base"]["gm_no14"]
    glm_rl = v4_arms["glm53__D_rl_cispo_v1"]["gm_no14"]
    ax1.axhline(ink_base, color=C_INK, linewidth=1.1, linestyle="--", alpha=0.85)
    ax1.text(0.02, ink_base + 0.02, f"Inkling Base ({ink_base:.2f}x)", color="#B45309", fontsize=7.9, ha="left", fontweight="bold")
    ax1.axhline(glm_base, color=C_GLM, linewidth=1.1, linestyle=":", alpha=0.85)
    ax1.text(0.02, glm_base + 0.02, f"GLM-5.3 Base ({glm_base:.2f}x)", color="#1D4ED8", fontsize=7.9, ha="left", fontweight="bold")
    ax1.axhline(glm_rl, color=C_OPUS, linewidth=1.0, linestyle="-.", alpha=0.75)
    ax1.text(0.02, glm_rl + 0.02, f"GLM-5.3 +CISPO RL ({glm_rl:.2f}x)", color="#047857", fontsize=7.9, ha="left", fontweight="bold")

    for b, val in zip(bars1, gm19):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.2f}x", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_INK_TEXT)
    for b, val in zip(bars2, l2gm):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.2f}x", ha="center", va="bottom", fontsize=7.6, color=C_MUTED)

    xtick_labels = []
    for k, lbl, _ in order:
        a = arms[k]
        cost_str = "free" if a["free_tier"] else f"${a['est_cost_usd']:.2f}"
        xtick_labels.append(f"{lbl}\n{a['wins']}/20 | {cost_str}")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xtick_labels, fontsize=7.6)
    ax1.set_ylim(0.92, 2.22)
    ax1.set_ylabel("Verified L4 GPU Speedup (geomean, higher is better)")
    ax1.set_title("A. Verified GPU Speedup Progression Across 7 Naive AI Arms", pad=10)
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", fontsize=8.2)

    # --- Panel B: Turn outcome breakdown (60 turns per arm) ---
    y_pos = np.arange(len(order))
    keeps, rejects, errs, inv_nontrunc, truncs = [], [], [], [], []
    short_labels = []
    for k, lbl, _ in order:
        a = arms[k]
        t_cut = a["truncated"]
        if k in ("naive_hybrid__H_flash_ultrafast_16k", "naive_hybrid_v2__H2_strict_8k", "naive_hybrid_v3__H3_swarm_7k"):
            t_cut_plot = 0
        else:
            t_cut_plot = t_cut
        kp = a["kept"]
        rj = a["reject_turns"] + (60 - a["kept"] - a["reject_turns"] - a["error_turns"] - a["invalid_turns"])
        er = a["error_turns"]
        iv = max(0, a["invalid_turns"] - t_cut_plot)
        keeps.append(kp)
        rejects.append(rj)
        errs.append(er)
        inv_nontrunc.append(iv)
        truncs.append(t_cut_plot)
        short_labels.append(lbl.replace("\n", " "))

    keeps_a = np.array(keeps)
    rej_a = np.array(rejects)
    err_a = np.array(errs)
    inv_a = np.array(inv_nontrunc)
    tr_a = np.array(truncs)

    h = 0.56
    ax2.barh(y_pos, keeps_a, height=h, color=C_KEEP, label="Verified Keep")
    ax2.barh(y_pos, rej_a, left=keeps_a, height=h, color=C_REJECT, label="Measured Reject / Inconcl.")
    ax2.barh(y_pos, err_a, left=keeps_a + rej_a, height=h, color=C_ERR, label="GPU Runtime Error")
    ax2.barh(y_pos, inv_a, left=keeps_a + rej_a + err_a, height=h, color=C_INV, label="Exactness / Lint Invalid")
    ax2.barh(y_pos, tr_a, left=keeps_a + rej_a + err_a + inv_a, height=h, color=C_TRUNC, label="Cutoff Truncated (0 code)")

    for i, (k, _, _) in enumerate(order):
        if tr_a[i] >= 8:
            mid = keeps_a[i] + rej_a[i] + err_a[i] + inv_a[i] + tr_a[i] / 2
            ax2.text(mid, i, f"{tr_a[i]}/60\n({100*tr_a[i]/60:.0f}%)", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        elif k == "naive_hybrid__H_flash_ultrafast_16k":
            ax2.text(60.8, i, "18/20 cutoffs\nrescued", ha="left", va="center", color=C_NAIVE_HYB, fontsize=7.8, fontweight="bold")
        elif k == "naive_hybrid_v2__H2_strict_8k":
            ax2.text(60.8, i, "41 SSE-8k caps\n19/60 kept", ha="left", va="center", color=C_NAIVE_H2, fontsize=7.8, fontweight="bold")
        elif k == "naive_hybrid_v3__H3_swarm_7k":
            ax2.text(60.8, i, "28/60 kept\n1 err (107 fixes)", ha="left", va="center", color=C_NAIVE_H3, fontsize=7.8, fontweight="bold")
        elif k == "naive_ultrafast__A_base_16k":
            ax2.text(keeps_a[i] + rej_a[i] + err_a[i] / 2, i, f"{err_a[i]}/60 err", ha="center", va="center", color="#111827", fontsize=7.9, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_labels, fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 79)
    ax2.set_xticks([0, 15, 30, 45, 60])
    ax2.set_xlabel("Turns (out of 60 per arm)")
    ax2.set_title("B. Turn Outcomes: From 72% Cutoffs to 28/60 Keeps", pad=10)
    ax2.grid(axis="x")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=3, fontsize=8.0)

    fig.text(
        0.5,
        0.015,
        "All-20 geomeans (incl. task #14): Flash 16k 1.30x, Hybrid v1 1.33x, Hybrid v2 (strict 3 evals) 1.99x, Hybrid v3* (test-time swarm: 244 fast screens + 52 official evals) 2.33x.",
        ha="center",
        fontsize=8.1,
        color=C_MUTED,
        style="italic",
    )
    save_fig(fig, "naive_fig1_hero_arms")


def make_fig2_pareto_and_cache(naive_sb: dict[str, Any], v4_arms: dict[str, Any]) -> None:
    """Two-panel systems deep-dive: Cost-Speedup Pareto vs v4 scoreboard + 130K cache & Hopper triage."""
    n_arms = {a["id"]: a for a in naive_sb["kernel_arms"]}
    triage = naive_sb["triage_arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.0), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(wspace=0.28, top=0.80, bottom=0.19)

    fig.suptitle(
        "Cost-Speedup Frontier & 130K Prefix Caching on Unseen Hopper sm_90a Triage",
        fontsize=13.2,
        fontweight="bold",
        color=C_INK_TEXT,
        y=0.96,
    )
    fig.text(
        0.5,
        0.895,
        "Direct v4 parity vs frontier & RL-trained open MoEs | 97.2% KV cache hit across 11.7M tokens avoids a -16.7 pp RAG drop",
        ha="center",
        fontsize=9.5,
        color=C_MUTED,
    )

    # --- Panel A: Cost vs Verified Speedup Pareto ---
    v4_points = [
        ("GLM-5.3 Base", v4_arms["glm53__A_base"], C_GLM, "o", (-72, -3)),
        ("GLM-5.3 +CISPO RL", v4_arms["glm53__D_rl_cispo_v1"], C_GLM, "D", (10, -2)),
        ("Inkling-2S Base", v4_arms["inkling2s__A_base"], C_INK, "o", (9, -3)),
        ("Inkling-2S +GSPO v4", v4_arms["inkling2s__D_rl_v4_s10_16k"], C_INK, "D", (8, 5)),
        ("Opus 5.5 Base", v4_arms["opus55__A_base_fixedtb"], C_OPUS, "s", (-70, -16)),
        ("Opus 5.5 +KB", v4_arms["opus55__B_lxe"], C_OPUS, "s", (-72, 6)),
        ("Gemini 4 Neon Base", v4_arms["neon4__A_base"], C_NEON, "^", (-92, -16)),
        ("Gemini 4 Neon +KB", v4_arms["neon4__B_lxe"], C_NEON, "^", (-95, -4)),
    ]
    for label, d, col, mk, (dx, dy) in v4_points:
        ax1.scatter(d["est_cost_usd"], d["gm_no14"], color=col, marker=mk, s=74, edgecolor="#111827", linewidth=0.7, zorder=4)
        ax1.annotate(label, (d["est_cost_usd"], d["gm_no14"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, color=col, fontweight="bold")

    naive_points = [
        ("Naive Flash 16k", n_arms["naive_flash__A_base_16k"], C_NAIVE_16K, "o", (-64, -17)),
        ("Naive Flash +130K", n_arms["naive_flash__B_cached130k_16k"], C_NAIVE_CACHE, "s", (10, -4)),
        ("Naive Flash 32k", n_arms["naive_flash__A_base_32k"], C_NAIVE_32K, "^", (10, 0)),
        ("Hybrid v1 (16k)", n_arms["naive_hybrid__H_flash_ultrafast_16k"], C_NAIVE_HYB, "P", (-76, -15)),
        ("Hybrid v2 (SSE-8k)", n_arms["naive_hybrid_v2__H2_strict_8k"], C_NAIVE_H2, "*", (10, -4)),
        ("Hybrid v3* (Swarm)", n_arms["naive_hybrid_v3__H3_swarm_7k"], C_NAIVE_H3, "*", (10, 2)),
    ]
    for label, d, col, mk, (dx, dy) in naive_points:
        sz = 175 if mk == "*" else 80
        ax1.scatter(d["est_cost_usd"], d["gm_no14"], color=col, marker=mk, s=sz, edgecolor="#111827", linewidth=0.8, zorder=5)
        ax1.annotate(label, (d["est_cost_usd"], d["gm_no14"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, color=col, fontweight="bold")

    # Progression arrows: Flash 16k -> Hybrid v2 (strict) -> Hybrid v3* (swarm)
    f16 = n_arms["naive_flash__A_base_16k"]
    h2 = n_arms["naive_hybrid_v2__H2_strict_8k"]
    h3 = n_arms["naive_hybrid_v3__H3_swarm_7k"]
    ax1.annotate(
        "",
        xy=(h2["est_cost_usd"], h2["gm_no14"]),
        xytext=(f16["est_cost_usd"], f16["gm_no14"]),
        arrowprops={"arrowstyle": "->", "color": C_NAIVE_H2, "lw": 1.6, "ls": "--"},
        zorder=3,
    )
    ax1.annotate(
        "",
        xy=(h3["est_cost_usd"], h3["gm_no14"]),
        xytext=(h2["est_cost_usd"], h2["gm_no14"]),
        arrowprops={"arrowstyle": "->", "color": C_NAIVE_H3, "lw": 1.5, "ls": ":"},
        zorder=3,
    )
    ax1.text(0.42, 1.48, "-58% cost\n+57% GM", fontsize=7.8, color=C_NAIVE_H2, ha="left", fontweight="bold")
    ax1.set_xscale("log")
    ax1.set_xlim(0.032, 15.0)
    ax1.set_xticks([0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
    ax1.set_xticklabels(["$0.05", "$0.10", "$0.25", "$0.50", "$1", "$2", "$5", "$10"])
    ax1.minorticks_off()
    ax1.set_ylim(0.90, 3.12)
    ax1.set_xlabel("Estimated API Cost per 20-Op Run (USD, log scale)")
    ax1.set_ylabel("Verified 19-Op L4 GPU Geomean Speedup")
    ax1.set_title("A. Verified Speedup vs API Cost (infer-climb v4)", pad=10)
    ax1.grid(True, which="major")

    # --- Panel B: Unseen Hopper sm_90a Triage (30 cases x 3 repeats) ---
    t_items = [
        ("Naive Flash\n+Clean RAG\n(68% cache)", triage["triage_B_clean_lxe"]["majority_acc"] * 100, C_TRUNC, "F1 0.49 | 30% agree"),
        ("Naive Flash\nBare\n(62% cache)", triage["triage_A_base"]["majority_acc"] * 100, C_NAIVE_16K, "F1 0.76 | 57% agree"),
        ("Naive Flash\n+130K Notes\n(97.2% cache)", triage["triage_B_cached100k"]["majority_acc"] * 100, C_NAIVE_HYB, "F1 0.77 | 11.7M tok"),
        ("Inkling-2S\nBase\n(bare)", v4_arms["inkling2s__A_base"]["trap_majority_acc"] * 100, C_INK, "87% agree"),
        ("GLM / Ink+RL\nOpus / Neon\n(4-way tie)", 93.33, C_OPUS, "Frontier & RL tie"),
    ]
    tx = np.arange(len(t_items))
    accs = [x[1] for x in t_items]
    cols = [x[2] for x in t_items]
    bars = ax2.bar(tx, accs, width=0.56, color=cols, edgecolor="#111827", linewidth=0.75)

    for i, (b, item) in enumerate(zip(bars, t_items)):
        ax2.text(b.get_x() + b.get_width() / 2, item[1] + 1.8, f"{item[1]:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_INK_TEXT)
        y_lbl = 71.0 if i >= 3 else item[1] * 0.44
        ax2.text(
            b.get_x() + b.get_width() / 2,
            y_lbl,
            item[3],
            ha="center",
            va="center",
            fontsize=7.3,
            color="white" if i != 3 else C_INK_TEXT,
            rotation=90,
            fontweight="bold",
        )

    ax2.axhline(46.7, color="#374151", linestyle=":", linewidth=1.1, zorder=4)
    ax2.text(
        4.45,
        48.6,
        "Majority baseline (46.7%)",
        fontsize=7.6,
        color="#111827",
        ha="right",
        bbox={"facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.92, "pad": 1.8},
        zorder=5,
    )

    ax2.set_xticks(tx)
    ax2.set_xticklabels([x[0] for x in t_items], fontsize=7.9)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Majority-Vote Accuracy across 3 Repeats (%)")
    ax2.set_title("B. Unseen Hopper sm_90a Triage (30 Cases x 3 Repeats)", pad=10)
    ax2.grid(axis="y")

    save_fig(fig, "naive_fig2_pareto_and_cache")


def make_fig3_per_task(naive_sb: dict[str, Any]) -> None:
    """Clean 20-op heatmap of verified L4 speedups across all 5 Naive arms + 32k 1-turn diagnostic."""
    arms = naive_sb["kernel_arms"]
    tasks = list(arms[0]["per_task"].keys())
    short_names = [t.split("-", 3)[-1].replace("_", " ").strip() for t in tasks]

    col_labels = [
        "Ultrafast\n(non-think)",
        "Flash Bare\n(16k)",
        "Flash+130K\n(16k)",
        "Hybrid v1\n(16k)",
        "Flash Bare\n(32k)",
        "Hybrid v2\n(SSE-8k)",
        "Hybrid v3*\n(UF Swarm)",
    ]
    mat = np.zeros((len(tasks), len(arms)), dtype=float)
    for j, a in enumerate(arms):
        for i, tid in enumerate(tasks):
            mat[i, j] = float(a["per_task"][tid])

    # Log-scaled color intensity clipped at 4.0x so task #14 (62x) doesn't wash out 1.2x-3.0x wins
    vis = np.log2(np.clip(mat, 1.0, 4.0))

    fig, ax = plt.subplots(figsize=(12.6, 8.8))
    im = ax.imshow(vis, aspect="auto", cmap="YlGn", vmin=0.0, vmax=2.0)

    for i in range(len(tasks)):
        for j in range(len(arms)):
            val = mat[i, j]
            txt = f"{val:.2f}x" if val < 10.0 else f"{val:.1f}x"
            weight = "bold" if val >= 1.15 else "normal"
            col = "white" if vis[i, j] >= 1.35 else (C_INK_TEXT if val > 1.001 else "#9CA3AF")
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.3, fontweight=weight, color=col)

    ax.set_xticks(np.arange(len(arms)))
    ax.set_xticklabels(col_labels, fontsize=8.7, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(tasks)))
    ax.set_yticklabels([f"{'L1' if t.startswith('kb-l1-') else 'L2'} | {n}" for t, n in zip(tasks, short_names)], fontsize=8.3)

    # Horizontal divider between L1 and L2; vertical divider before test-time swarm
    ax.axhline(9.5, color="#111827", linewidth=1.4)
    ax.axvline(5.5, color="#4B5563", linewidth=1.2, linestyle="--")
    ax.set_title(
        "Per-Op Verified NVIDIA L4 Speedups Across All 7 Naive AI Arms (20 KernelBench Ops)",
        fontsize=12.0,
        fontweight="bold",
        pad=32,
        color=C_INK_TEXT,
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.03)
    cbar.set_ticks([0.0, 0.5, 1.0, 1.5, 2.0])
    cbar.set_ticklabels(["1.0x", "1.4x", "2.0x", "2.8x", ">=4.0x"])
    cbar.set_label("Verified Speedup (log2 scale, capped at 4x)", fontsize=8.8)

    fig.text(
        0.5,
        0.015,
        "Note: In the separate 5-task 32k Turn-1 diagnostic on 16k-truncated ops, 100_HingeLoss hit 7.58x (18.2k reasoning tok) and 37_Matmul_Swish_GroupNorm hit 1.74x (18.3k tok).",
        ha="center",
        fontsize=8.2,
        color=C_MUTED,
        style="italic",
    )
    save_fig(fig, "naive_fig3_per_task_breakdown")


def main() -> None:
    apply_style()
    naive_sb = json.loads(NAIVE_SB_PATH.read_text(encoding="utf-8"))
    v4_sb = json.loads(V4_SB_PATH.read_text(encoding="utf-8"))
    v4_arms = {a["id"]: a for a in v4_sb["arms"]}

    make_fig1_hero(naive_sb, v4_arms)
    make_fig2_pareto_and_cache(naive_sb, v4_arms)
    make_fig3_per_task(naive_sb)
    print(f"Wrote 3 publication plots (PNG + SVG) to {OUT_DIR}")


if __name__ == "__main__":
    main()
