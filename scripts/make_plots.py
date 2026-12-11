#!/usr/bin/env python3
"""Generate publication-grade figures for infer-climb from raw run logs.

Reads directly from:
  - runs/pilot_l4_v1/scoreboard_2x4_v1.json
  - runs/pilot_l4_v1/*.jsonl (8 evaluation trajectory files)
  - runs/day3_signal/*.json (8 OOD OKC trap suite summaries)
  - runs/rl_v1_inkling2s/rl_log.jsonl (16-step CISPO RL log)

Outputs 300-DPI PNG and vector SVG files to assets/plots/.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = REPO_ROOT / "runs" / "pilot_l4_v1"
TRAP_DIR = REPO_ROOT / "runs" / "day3_signal"
RL_INKLING_LOG = REPO_ROOT / "runs" / "rl_v1_inkling2s" / "rl_log.jsonl"
OUT_DIR = REPO_ROOT / "assets" / "plots"

# Okabe-Ito colorblind-safe palette
C_GLM = "#0072B2"       # Blue
C_INK = "#D55E00"       # Vermilion
C_GREEN = "#009E73"     # Bluish green
C_SLATE = "#555555"     # Neutral dark gray
C_GRAY_A = "#D6D6D6"    # Arm A bar
C_GRAY_B = "#9099A2"    # Arm B bar
C_GLM_C = "#6BAED6"     # Arm C GLM tint
C_INK_C = "#F4A582"     # Arm C Inkling tint

ARM_MARKERS = {"A": "o", "B": "s", "C": "^", "D": "D"}
ARM_SIZES = {"A": 68, "B": 66, "C": 78, "D": 84}


def apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "legend.fontsize": 9.3,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CCCCCC",
            "legend.framealpha": 0.92,
            "grid.linestyle": ":",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.35,
            "grid.color": "#888888",
            "svg.fonttype": "none",
        }
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        path = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


# --------------------------------------------------------------------------- Fig 1


def make_fig1_pareto() -> None:
    sb = json.loads((PILOT_DIR / "scoreboard_2x4_v1.json").read_text(encoding="utf-8"))

    series = {
        "GLM-5.3-Flash": {
            "color": C_GLM,
            "arms": [
                ("A", sb["GLM-5.3-Flash   A_base"]["summary"]),
                ("B", sb["GLM-5.3-Flash   B_lxe (CLEAN)"]["summary"]),
                ("C", sb["GLM-5.3-Flash   C_baked SFT1"]["summary"]),
                ("D", sb["GLM-5.3-Flash   D_rl CISPO1"]["summary"]),
            ],
        },
        "Inkling-2-Small": {
            "color": C_INK,
            "arms": [
                ("A", sb["Inkling-2-Small A_base"]["summary"]),
                ("B", sb["Inkling-2-Small B_lxe_method"]["summary"]),
                ("C", sb["Inkling-2-Small C_baked SFT1"]["summary"]),
                ("D", sb["Inkling-2-Small D_rl CISPO1"]["summary"]),
            ],
        },
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), sharex=True)

    panels = [
        (
            axes[0],
            "gm_no14",
            "(a) Held-Out Overall Speedup (19 ops, excl. #14)",
            "Geomean Speedup (×)",
            (0.92, 2.14),
            # Per-(model, arm) label offsets in points (dx, dy, ha, va, show_val)
            {
                ("GLM-5.3-Flash", "A"): (-10, 0, "right", "center", True),
                ("GLM-5.3-Flash", "B"): (0, 10, "center", "bottom", False),
                ("GLM-5.3-Flash", "C"): (-10, -2, "right", "center", False),
                ("GLM-5.3-Flash", "D"): (10, 2, "left", "center", True),
                ("Inkling-2-Small", "A"): (0, -12, "center", "top", True),
                ("Inkling-2-Small", "B"): (0, -11, "center", "top", False),
                ("Inkling-2-Small", "C"): (-10, -1, "right", "center", False),
                ("Inkling-2-Small", "D"): (10, 3, "left", "center", True),
            },
        ),
        (
            axes[1],
            "gm_l2_no14",
            "(b) Hard L2 Fused Kernel Speedup (9 ops, excl. #14)",
            "L2 Geomean Speedup (×)",
            (0.85, 3.05),
            {
                ("GLM-5.3-Flash", "A"): (8, 9, "left", "bottom", True),
                ("GLM-5.3-Flash", "B"): (0, 10, "center", "bottom", False),
                ("GLM-5.3-Flash", "C"): (-10, -4, "right", "top", False),
                ("GLM-5.3-Flash", "D"): (10, 2, "left", "center", True),
                ("Inkling-2-Small", "A"): (-10, 0, "right", "center", True),
                ("Inkling-2-Small", "B"): (0, -11, "center", "top", False),
                ("Inkling-2-Small", "C"): (8, 8, "left", "bottom", False),
                ("Inkling-2-Small", "D"): (-10, -2, "right", "center", True),
            },
        ),
    ]

    for ax, metric, title, ylabel, ylim, offsets in panels:
        ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1.0, zorder=1)
        ax.grid(True, zorder=0)

        for model_name, cfg in series.items():
            color = cfg["color"]
            xs = [s["tot_toks"] / 1000.0 for _, s in cfg["arms"]]
            ys = [s[metric] for _, s in cfg["arms"]]

            # Draw connected trajectory segments with subtle directional arrows
            for i in range(len(xs) - 1):
                ax.annotate(
                    "",
                    xy=(xs[i + 1], ys[i + 1]),
                    xytext=(xs[i], ys[i]),
                    arrowprops=dict(
                        arrowstyle="-|>,head_length=0.45,head_width=0.22",
                        color=color,
                        lw=1.6,
                        alpha=0.72,
                        shrinkA=6,
                        shrinkB=7,
                    ),
                    zorder=2,
                )

            # Plot arm markers
            for (arm_code, s), x, y in zip(cfg["arms"], xs, ys):
                ax.scatter(
                    x,
                    y,
                    marker=ARM_MARKERS[arm_code],
                    s=ARM_SIZES[arm_code],
                    color=color,
                    edgecolors="white",
                    linewidths=0.9,
                    zorder=4,
                )
                dx, dy, ha, va, show_val = offsets[(model_name, arm_code)]
                lbl = f"{arm_code} ({y:.2f}×)" if show_val else arm_code
                weight = "bold" if arm_code == "D" else "normal"
                ax.annotate(
                    lbl,
                    xy=(x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=8.8 if show_val else 9.0,
                    fontweight=weight,
                    color=color,
                    zorder=5,
                )

        # Corner callout for Pareto direction
        ax.text(
            0.97,
            0.96,
            "↖ Pareto better\n(faster, fewer tokens)",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color="#444444",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F7F7F7", edgecolor="#DDDDDD", lw=0.7),
        )

        ax.set_title(title, pad=10)
        ax.set_xlabel("Total Inference Tokens (k)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(150, 495)
        ax.set_ylim(*ylim)

    # Unified figure-level legend below panels
    model_handles = [
        Line2D([0], [0], color=C_GLM, lw=2.2, label="GLM-5.3-Flash (320B / 18B active)"),
        Line2D([0], [0], color=C_INK, lw=2.2, label="Inkling-2-Small (594B / 17B active)"),
    ]
    arm_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#444444", markeredgecolor="white", markersize=7.5, label="A: Base"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#444444", markeredgecolor="white", markersize=7.2, label="B: Prompt + lxe RAG"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#444444", markeredgecolor="white", markersize=8.0, label="C: Baked SFT"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#444444", markeredgecolor="white", markersize=7.2, label="D: CISPO RL"),
    ]
    fig.legend(
        handles=model_handles + arm_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=3,
        columnspacing=1.6,
        handletextpad=0.6,
    )

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_fig(fig, "fig1_pareto_frontier")


# --------------------------------------------------------------------------- Fig 2


def compute_best_speedups_from_jsonl(path: Path) -> dict[str, float]:
    """Recompute exact cumulative per-task best speedup directly from trajectory JSONL."""
    by_task: dict[str, float] = defaultdict(lambda: 1.0)
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            tid = row["task_id"]
            if tid not in by_task:
                by_task[tid] = 1.0
            if row.get("kept") and row.get("median_gain") is not None:
                by_task[tid] *= 1.0 + max(0.0, float(row["median_gain"]))
    return dict(by_task)


L2_SHORT_LABELS = {
    "kb-l2-012-12_Gemm_Multiply_LeakyReLU": "#12\nGemm+Mul\n+LeakyReLU",
    "kb-l2-022-22_Matmul_Scale_ResidualAdd_Clamp_LogSumExp_Mish": "#22\nMatmul+Add\n+LSE+Mish",
    "kb-l2-028-28_BMM_InstanceNorm_Sum_ResidualAdd_Multiply": "#28\nBMM+InstNorm\n+Add+Mul",
    "kb-l2-037-37_Matmul_Swish_Sum_GroupNorm": "#37\nMatmul+Swish\n+Sum+GN",
    "kb-l2-040-40_Matmul_Scaling_ResidualAdd": "#40\nMatmul+Scale\n+ResAdd",
    "kb-l2-045-45_Gemm_Sigmoid_LogSumExp": "#45\nGemm+Sig\n+LogSumExp",
    "kb-l2-053-53_Gemm_Scaling_Hardtanh_GELU": "#53\nGemm+Hardtanh\n+GELU",
    "kb-l2-059-59_Matmul_Swish_Scaling": "#59\nMatmul+Swish\n+Scale",
    "kb-l2-063-63_Gemm_ReLU_Divide": "#63\nGemm+ReLU\n+Divide",
}


def make_fig2_per_task_l2() -> None:
    glm_files = {
        "A": PILOT_DIR / "glm53_A_base.jsonl",
        "B": PILOT_DIR / "glm53_B_lxe_method_v2.jsonl",
        "C": PILOT_DIR / "glm53_C_baked_sft_v1.jsonl",
        "D": PILOT_DIR / "glm53_D_rl_v1.jsonl",
    }
    ink_files = {
        "A": PILOT_DIR / "inkling2s_A_base.jsonl",
        "B": PILOT_DIR / "inkling2s_B_lxe_method.jsonl",
        "C": PILOT_DIR / "inkling2s_C_baked_sft_v1.jsonl",
        "D": PILOT_DIR / "inkling2s_D_rl_v1.jsonl",
    }

    glm_data = {arm: compute_best_speedups_from_jsonl(p) for arm, p in glm_files.items()}
    ink_data = {arm: compute_best_speedups_from_jsonl(p) for arm, p in ink_files.items()}

    tasks = sorted(L2_SHORT_LABELS.keys())
    x = np.arange(len(tasks))
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    arm_order = ["A", "B", "C", "D"]

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(11.5, 6.4), sharex=True)

    panel_specs = [
        (
            ax_top,
            "GLM-5.3-Flash — Held-Out L2 Fused Kernel Speedups (NVIDIA L4)",
            glm_data,
            [C_GRAY_A, C_GRAY_B, C_GLM_C, C_GLM],
            5.6,
        ),
        (
            ax_bot,
            "Inkling-2-Small — Held-Out L2 Fused Kernel Speedups (NVIDIA L4)",
            ink_data,
            [C_GRAY_A, C_GRAY_B, C_INK_C, C_INK],
            6.4,
        ),
    ]

    arm_labels = [
        "A: Base",
        "B: Prompt + lxe RAG",
        "C: Baked SFT",
        "D: CISPO RL",
    ]

    for ax, title, data_map, colors, ymax in panel_specs:
        ax.grid(axis="y", zorder=0)
        ax.axhline(1.0, color="#444444", linestyle="--", linewidth=1.0, zorder=2)

        for idx, (arm, col, lbl) in enumerate(zip(arm_order, colors, arm_labels)):
            vals = [data_map[arm][t] for t in tasks]
            bars = ax.bar(
                x + offsets[idx],
                vals,
                width=width,
                color=col,
                edgecolor="white",
                linewidth=0.5,
                label=lbl,
                zorder=3,
            )
            if arm == "D":
                c_vals = [data_map["C"][t] for t in tasks]
                for rect, v, cv in zip(bars, vals, c_vals):
                    x_pos = rect.get_x() + rect.get_width() / 2.0
                    # Nudge right slightly if adjacent Arm C bar is taller so label clears C's edge
                    if cv > v + 0.15:
                        x_pos += 0.04
                    ax.text(
                        x_pos,
                        v + 0.10,
                        f"{v:.2f}×",
                        ha="center",
                        va="bottom",
                        fontsize=8.2,
                        fontweight="bold",
                        color=col,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.82),
                        zorder=5,
                    )

        ax.set_title(title, loc="left", pad=8)
        ax.set_ylabel("Best Speedup (×)")
        ax.set_ylim(0.0, ymax)
        ax.legend(loc="upper left", ncol=4, fontsize=8.8, columnspacing=1.2, handlelength=1.4)

    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels([L2_SHORT_LABELS[t] for t in tasks], fontsize=8.8)
    ax_bot.tick_params(axis="x", pad=5)

    fig.text(
        0.01,
        -0.01,
        "Note: 9 non-outlier KernelBench L2 tasks shown (3 turns/task). Excludes #14 (14_Gemm_Divide_Sum_Scaling; algebraic GEMM-to-GEMV collapse, 12.5×–90.8×).",
        fontsize=8.6,
        color="#555555",
    )

    fig.tight_layout(h_pad=1.6, rect=(0, 0.02, 1, 1))
    save_fig(fig, "fig2_per_task_l2_speedups")


# --------------------------------------------------------------------------- Fig 3


def make_fig3_rl_and_traps() -> None:
    trap_files = {
        "GLM-5.3-Flash": [
            TRAP_DIR / "glm53_A_base.summary.json",
            TRAP_DIR / "glm53_B_method_plus_clean_lxe.summary.json",
            TRAP_DIR / "glm53_C_baked_sft_v1_traps.json",
            TRAP_DIR / "glm53_D_rl_v1_traps.json",
        ],
        "Inkling-2-Small": [
            TRAP_DIR / "inkling2s_A_base.summary.json",
            TRAP_DIR / "inkling2s_B_method_plus_clean_lxe.summary.json",
            TRAP_DIR / "inkling2s_C_baked_sft_v1_traps.json",
            TRAP_DIR / "inkling2s_D_rl_v1_traps.json",
        ],
    }

    trap_stats: dict[str, list[dict[str, Any]]] = {}
    for model_name, paths in trap_files.items():
        trap_stats[model_name] = [json.loads(p.read_text(encoding="utf-8")) for p in paths]

    rl_rows = [json.loads(ln) for ln in RL_INKLING_LOG.read_text(encoding="utf-8").splitlines() if ln.strip()]
    steps = np.array([int(r["step"]) for r in rl_rows])
    keep_pct = np.array([float(r["keep_rate"]) * 100.0 for r in rl_rows])
    crash_pct = np.array([float(r["crash_rate"]) * 100.0 for r in rl_rows])

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.8, 4.4))

    # --- Panel (a): OOD Serving Trap Suite ---
    arm_x = np.arange(4)
    arm_names = ["A\nBase", "B\nPrompt+RAG", "C\nBaked SFT", "D\nCISPO RL"]

    ax_l.grid(True, zorder=0)

    glm_acc = [r["accuracy"] * 100.0 for r in trap_stats["GLM-5.3-Flash"]]
    glm_tr = [int(r["truncated"]) for r in trap_stats["GLM-5.3-Flash"]]
    ink_acc = [r["accuracy"] * 100.0 for r in trap_stats["Inkling-2-Small"]]
    ink_tr = [int(r["truncated"]) for r in trap_stats["Inkling-2-Small"]]

    # Slight visual offset on overlapping points C & D so both markers remain visible
    ax_l.plot(arm_x - 0.025, glm_acc, color=C_GLM, lw=2.0, marker="o", markersize=7.5, markeredgecolor="white", markeredgewidth=0.9, label="GLM-5.3-Flash", zorder=3)
    ax_l.plot(arm_x + 0.025, ink_acc, color=C_INK, lw=2.0, marker="D", markersize=6.8, markeredgecolor="white", markeredgewidth=0.9, label="Inkling-2-Small", zorder=4)

    # Careful non-overlapping annotations with truncation counts
    # Arm A
    ax_l.annotate(
        f"{glm_acc[0]:.1f}%\n({glm_tr[0]} trunc)",
        xy=(0 - 0.025, glm_acc[0]),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color=C_GLM,
        fontweight="bold",
    )
    ax_l.annotate(
        f"{ink_acc[0]:.1f}%\n({ink_tr[0]} trunc)",
        xy=(0 + 0.025, ink_acc[0]),
        xytext=(-10, -14),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.3,
        color=C_INK,
        fontweight="bold",
    )
    # Arm B (prompt bloat -> truncation spike)
    ax_l.annotate(
        f"{glm_acc[1]:.1f}%\n({glm_tr[1]} trunc)",
        xy=(1 - 0.025, glm_acc[1]),
        xytext=(10, 17),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color=C_GLM,
        fontweight="bold",
    )
    ax_l.annotate(
        f"{ink_acc[1]:.1f}%\n({ink_tr[1]} trunc)",
        xy=(1 + 0.025, ink_acc[1]),
        xytext=(0, -11),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.3,
        color=C_INK,
        fontweight="bold",
    )
    # Arm C (both 86.7%, 0 trunc)
    ax_l.annotate(
        f"Both: {glm_acc[2]:.1f}%\n(0 trunc)",
        xy=(2, glm_acc[2]),
        xytext=(10, -12),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.3,
        color="#333333",
        fontweight="bold",
    )
    # Arm D (both 90.0%, 0 trunc)
    ax_l.annotate(
        f"Both: {glm_acc[3]:.1f}%\n(0 trunc)",
        xy=(3, glm_acc[3]),
        xytext=(-6, 10),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#111111",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F8F4", edgecolor=C_GREEN, lw=0.8),
    )

    ax_l.set_title("(a) OOD OKC Serving Trap Suite (30 traps × 3)", pad=10)
    ax_l.set_ylabel("Accuracy (%)")
    ax_l.set_xticks(arm_x)
    ax_l.set_xticklabels(arm_names)
    ax_l.set_xlim(-0.52, 3.48)
    ax_l.set_ylim(72.0, 101.5)
    ax_l.legend(loc="lower right")
    ax_l.text(
        0.03,
        0.04,
        "Majority baseline: 46.7%",
        transform=ax_l.transAxes,
        fontsize=8.2,
        color="#666666",
    )

    # --- Panel (b): In-Training CISPO RL Dynamics (Inkling-2-Small) ---
    ax_r.grid(True, zorder=0)

    # Raw step curves (clean, no noisy OLS distortion)
    ax_r.plot(
        steps,
        keep_pct,
        color=C_GREEN,
        lw=2.0,
        marker="o",
        markersize=5.6,
        markeredgecolor="white",
        markeredgewidth=0.7,
        label="Verified Keep Rate (%)",
        zorder=3,
    )
    ax_r.plot(
        steps,
        crash_pct,
        color=C_INK,
        lw=2.0,
        marker="s",
        markersize=5.2,
        markeredgecolor="white",
        markeredgewidth=0.7,
        label="Harness Crash Rate (%)",
        zorder=3,
    )

    # Endpoint annotations (exact values from rl_log.jsonl)
    ax_r.annotate(
        f"{keep_pct[0]:.1f}%",
        xy=(steps[0], keep_pct[0]),
        xytext=(0, 14),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.4,
        fontweight="bold",
        color=C_GREEN,
    )
    ax_r.annotate(
        f"{keep_pct[-1]:.1f}%",
        xy=(steps[-1], keep_pct[-1]),
        xytext=(-9, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=C_GREEN,
    )
    ax_r.annotate(
        f"{crash_pct[0]:.1f}%",
        xy=(steps[0], crash_pct[0]),
        xytext=(3, -11),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.4,
        fontweight="bold",
        color=C_INK,
    )
    ax_r.annotate(
        f"{crash_pct[-1]:.1f}%",
        xy=(steps[-1], crash_pct[-1]),
        xytext=(-8, -4),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=C_INK,
    )

    # Summary callout box in upper left
    ax_r.text(
        0.04,
        0.95,
        f"Step 1 → 16\nKeep:  {keep_pct[0]:.1f}% → {keep_pct[-1]:.1f}%\nCrash: {crash_pct[0]:.1f}% → {crash_pct[-1]:.1f}%",
        transform=ax_r.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F7F7F7", edgecolor="#DDDDDD", lw=0.7),
    )

    ax_r.set_title("(b) CISPO RL Training Dynamics (Inkling-2-Small)", pad=10)
    ax_r.set_xlabel("CISPO RL Step (4 tasks × 4 rollouts × 2 turns)")
    ax_r.set_ylabel("Turn Outcome Rate (%)")
    ax_r.set_xticks([1, 4, 8, 12, 16])
    ax_r.set_xlim(0.2, 16.8)
    ax_r.set_ylim(-5.0, 82.0)
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.62, 0.99), fontsize=8.4)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig3_rl_dynamics_and_traps")


def main() -> None:
    apply_pub_style()
    make_fig1_pareto()
    make_fig2_per_task_l2()
    make_fig3_rl_and_traps()
    for p in sorted(OUT_DIR.glob("*")):
        print(f"wrote {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
