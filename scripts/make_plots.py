#!/usr/bin/env python3
"""Generate publication-grade figures and 12-arm scoreboard for infer-climb.

Reads directly from raw run logs:
  - runs/pilot_l4_v1/*.jsonl (12 evaluation trajectory files across 4 models)
  - runs/day3_signal/*.json (12 OOD OKC trap suite summaries across 4 models)
  - runs/rl_v1_inkling2s/rl_log.jsonl (16-step CISPO RL log)

Writes:
  - results/scoreboard_4models_12arms_v1.json
  - assets/plots/fig1_pareto_frontier.{png,svg}
  - assets/plots/fig2_per_task_l2_speedups.{png,svg}
  - assets/plots/fig3_rl_dynamics_and_traps.{png,svg}
  - assets/plots/fig4_frontier_cost_pareto.{png,svg}
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = REPO_ROOT / "runs" / "pilot_l4_v1"
TRAP_DIR = REPO_ROOT / "runs" / "day3_signal"
RL_INKLING_LOG = REPO_ROOT / "runs" / "rl_v1_inkling2s" / "rl_log.jsonl"
RESULTS_DIR = REPO_ROOT / "results"
SCOREBOARD_12_PATH = RESULTS_DIR / "scoreboard_4models_12arms_v1.json"
OUT_DIR = REPO_ROOT / "assets" / "plots"

OUTLIER_TASK_ID = "kb-l2-014-14_Gemm_Divide_Sum_Scaling"

# Okabe-Ito colorblind-safe palette
C_GLM = "#0072B2"       # Blue
C_INK = "#D55E00"       # Vermilion
C_OPUS = "#009E73"      # Bluish green
C_NEON = "#CC79A7"      # Reddish purple
C_GREEN = "#009E73"     # Bluish green (RL keep curve)
C_SLATE = "#555555"     # Neutral dark gray
C_GRAY_A = "#D6D6D6"    # Arm A bar
C_GRAY_B = "#9099A2"    # Arm B bar
C_GLM_C = "#6BAED6"     # Arm C GLM tint
C_INK_C = "#F4A582"     # Arm C Inkling tint

MODEL_COLORS = {
    "GLM-5.3-Flash": C_GLM,
    "Inkling-2-Small": C_INK,
    "Claude Opus 5.5": C_OPUS,
    "Gemini 4 Neon": C_NEON,
}

# Published API pricing ($ per 1M input / output tokens), preserving exact
# open-model rates used in results/scoreboard_2x4_v1.json.
PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "GLM-5.3-Flash": {"input": 0.15, "output": 0.50},
    "Inkling-2-Small": {"input": 0.30, "output": 1.00},
    "Claude Opus 5.5": {"input": 4.00, "output": 20.00},
    "Gemini 4 Neon": {"input": 3.00, "output": 15.00},
}

ARM_SPECS: list[dict[str, str]] = [
    # Open MoEs (8 arms)
    {
        "id": "glm53__A_base",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "A_base",
        "arm_short": "A",
        "pilot_file": "runs/pilot_l4_v1/glm53_A_base.jsonl",
        "trap_file": "runs/day3_signal/glm53_A_base.summary.json",
    },
    {
        "id": "glm53__B_lxe",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "B_lxe",
        "arm_short": "B",
        "pilot_file": "runs/pilot_l4_v1/glm53_B_lxe_method_v2.jsonl",
        "trap_file": "runs/day3_signal/glm53_B_method_plus_clean_lxe.summary.json",
    },
    {
        "id": "glm53__C_baked",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "C_baked",
        "arm_short": "C",
        "pilot_file": "runs/pilot_l4_v1/glm53_C_baked_sft_v1.jsonl",
        "trap_file": "runs/day3_signal/glm53_C_baked_sft_v1_traps.json",
    },
    {
        "id": "glm53__D_rl",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D",
        "pilot_file": "runs/pilot_l4_v1/glm53_D_rl_v1.jsonl",
        "trap_file": "runs/day3_signal/glm53_D_rl_v1_traps.json",
    },
    {
        "id": "inkling2s__A_base",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "A_base",
        "arm_short": "A",
        "pilot_file": "runs/pilot_l4_v1/inkling2s_A_base.jsonl",
        "trap_file": "runs/day3_signal/inkling2s_A_base.summary.json",
    },
    {
        "id": "inkling2s__B_lxe",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "B_lxe",
        "arm_short": "B",
        "pilot_file": "runs/pilot_l4_v1/inkling2s_B_lxe_method.jsonl",
        "trap_file": "runs/day3_signal/inkling2s_B_method_plus_clean_lxe.summary.json",
    },
    {
        "id": "inkling2s__C_baked",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "C_baked",
        "arm_short": "C",
        "pilot_file": "runs/pilot_l4_v1/inkling2s_C_baked_sft_v1.jsonl",
        "trap_file": "runs/day3_signal/inkling2s_C_baked_sft_v1_traps.json",
    },
    {
        "id": "inkling2s__D_rl",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D",
        "pilot_file": "runs/pilot_l4_v1/inkling2s_D_rl_v1.jsonl",
        "trap_file": "runs/day3_signal/inkling2s_D_rl_v1_traps.json",
    },
    # Frontier models (4 arms)
    {
        "id": "opus55__A_base",
        "model": "Claude Opus 5.5",
        "category": "frontier",
        "arm": "A_base",
        "arm_short": "A",
        "pilot_file": "runs/pilot_l4_v1/opus55_A_base.jsonl",
        "trap_file": "runs/day3_signal/opus55_A_base_traps.json",
    },
    {
        "id": "opus55__B_lxe",
        "model": "Claude Opus 5.5",
        "category": "frontier",
        "arm": "B_lxe",
        "arm_short": "B",
        "pilot_file": "runs/pilot_l4_v1/opus55_B_lxe_method.jsonl",
        "trap_file": "runs/day3_signal/opus55_B_lxe_traps.json",
    },
    {
        "id": "neon4__A_base",
        "model": "Gemini 4 Neon",
        "category": "frontier",
        "arm": "A_base",
        "arm_short": "A",
        "pilot_file": "runs/pilot_l4_v1/neon4_A_base.jsonl",
        "trap_file": "runs/day3_signal/neon4_A_base_traps.json",
    },
    {
        "id": "neon4__B_lxe",
        "model": "Gemini 4 Neon",
        "category": "frontier",
        "arm": "B_lxe",
        "arm_short": "B",
        "pilot_file": "runs/pilot_l4_v1/neon4_B_lxe_method.jsonl",
        "trap_file": "runs/day3_signal/neon4_B_lxe_traps.json",
    },
]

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


def geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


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


def build_12arm_scoreboard(write_path: Path = SCOREBOARD_12_PATH) -> dict[str, Any]:
    """Compute all 12-arm metrics directly from raw pilot JSONLs and trap JSONs."""
    arms_out: list[dict[str, Any]] = []

    for spec in ARM_SPECS:
        model = spec["model"]
        pricing = PRICING_USD_PER_1M[model]
        pin, pout = pricing["input"], pricing["output"]

        pilot_path = REPO_ROOT / spec["pilot_file"]
        trap_path = REPO_ROOT / spec["trap_file"]

        rows = [
            json.loads(line)
            for line in pilot_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        per_task = compute_best_speedups_from_jsonl(pilot_path)
        per_task_sorted = {k: per_task[k] for k in sorted(per_task)}

        all_vals = list(per_task_sorted.values())
        no14_vals = [v for k, v in per_task_sorted.items() if k != OUTLIER_TASK_ID]
        l1_vals = [v for k, v in per_task_sorted.items() if k.startswith("kb-l1-")]
        l2_no14_vals = [
            v
            for k, v in per_task_sorted.items()
            if k.startswith("kb-l2-") and k != OUTLIER_TASK_ID
        ]

        if len(all_vals) != 20 or len(no14_vals) != 19 or len(l1_vals) != 10 or len(l2_no14_vals) != 9:
            raise ValueError(
                f"Unexpected task counts for {spec['id']}: "
                f"all={len(all_vals)} no14={len(no14_vals)} l1={len(l1_vals)} l2_no14={len(l2_no14_vals)}"
            )

        prompt_tokens = sum(int(r.get("prompt_tokens") or 0) for r in rows)
        completion_tokens = sum(int(r.get("completion_tokens") or 0) for r in rows)
        reasoning_tokens = sum(int(r.get("reasoning_tokens") or 0) for r in rows)
        total_tokens = prompt_tokens + completion_tokens
        est_cost_usd = (prompt_tokens * pin + completion_tokens * pout) / 1e6

        kept = sum(1 for r in rows if r.get("kept"))
        truncated = sum(1 for r in rows if r.get("finish_reason") == "length")
        kb_errors = sum(1 for r in rows if r.get("kb_error"))

        trap_data = json.loads(trap_path.read_text(encoding="utf-8"))
        trap_pt = int(trap_data.get("prompt_tokens") or 0)
        trap_ct = int(trap_data.get("completion_tokens") or 0)
        trap_cost_usd = (trap_pt * pin + trap_ct * pout) / 1e6

        arms_out.append(
            {
                "id": spec["id"],
                "model": model,
                "category": spec["category"],
                "arm": spec["arm"],
                "arm_short": spec["arm_short"],
                "pilot_file": spec["pilot_file"],
                "trap_file": spec["trap_file"],
                "pricing_usd_per_1m": pricing,
                "gm_no14": round(geomean(no14_vals), 4),
                "gm_all": round(geomean(all_vals), 4),
                "l1_gm": round(geomean(l1_vals), 4),
                "l2_gm_no14": round(geomean(l2_no14_vals), 4),
                "ge_1p5": sum(1 for v in all_vals if v >= 1.5),
                "ge_2p0": sum(1 for v in all_vals if v >= 2.0),
                "ge_3p0": sum(1 for v in all_vals if v >= 3.0),
                "wins": sum(1 for v in all_vals if v > 1.0),
                "kept": kept,
                "total_turns": len(rows),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "total_tokens": total_tokens,
                "est_cost_usd": round(est_cost_usd, 4),
                "truncated": truncated,
                "kb_errors": kb_errors,
                "trap_majority_acc": round(float(trap_data.get("majority_vote_accuracy", trap_data["accuracy"])), 4),
                "trap_mean_acc": round(float(trap_data.get("accuracy_mean", trap_data["accuracy"])), 4),
                "trap_std_acc": round(float(trap_data.get("accuracy_std", 0.0)), 4),
                "trap_agreement": round(float(trap_data.get("inter_run_agreement", 1.0)), 4),
                "trap_truncated": int(trap_data.get("truncated", 0)),
                "trap_cost_usd": round(trap_cost_usd, 4),
                "per_task": per_task_sorted,
            }
        )

    payload: dict[str, Any] = {
        "schema_version": "scoreboard_4models_12arms_v1",
        "benchmark": {
            "pilot": "benchmarks/kernelbench_pilot_20.jsonl",
            "pilot_tasks": 20,
            "turns_per_task": 3,
            "gpu": "NVIDIA L4 (Modal)",
            "aa_band": 0.005,
            "outlier_task_id": OUTLIER_TASK_ID,
            "traps": "traps/okc_trap_suite_v1.jsonl",
            "trap_cases": 30,
            "trap_repeats": 3,
        },
        "pricing_usd_per_1m": PRICING_USD_PER_1M,
        "arms": arms_out,
    }

    write_path.parent.mkdir(parents=True, exist_ok=True)
    write_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def index_scoreboard(sb: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(a["model"], a["arm_short"]): a for a in sb["arms"]}


# --------------------------------------------------------------------------- Fig 1


def make_fig1_pareto(sb_idx: dict[tuple[str, str], dict[str, Any]]) -> None:
    series = {
        "GLM-5.3-Flash": {
            "color": C_GLM,
            "arms": [(code, sb_idx[("GLM-5.3-Flash", code)]) for code in ("A", "B", "C", "D")],
        },
        "Inkling-2-Small": {
            "color": C_INK,
            "arms": [(code, sb_idx[("Inkling-2-Small", code)]) for code in ("A", "B", "C", "D")],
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
            "l2_gm_no14",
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
            xs = [s["total_tokens"] / 1000.0 for _, s in cfg["arms"]]
            ys = [s[metric] for _, s in cfg["arms"]]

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

            for (arm_code, _), x, y in zip(cfg["arms"], xs, ys):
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


def make_fig2_per_task_l2(sb_idx: dict[tuple[str, str], dict[str, Any]]) -> None:
    glm_data = {arm: sb_idx[("GLM-5.3-Flash", arm)]["per_task"] for arm in ("A", "B", "C", "D")}
    ink_data = {arm: sb_idx[("Inkling-2-Small", arm)]["per_task"] for arm in ("A", "B", "C", "D")}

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


def make_fig3_rl_and_traps(sb_idx: dict[tuple[str, str], dict[str, Any]]) -> None:
    glm_arms = [sb_idx[("GLM-5.3-Flash", code)] for code in ("A", "B", "C", "D")]
    ink_arms = [sb_idx[("Inkling-2-Small", code)] for code in ("A", "B", "C", "D")]
    frontier_ref_pct = sb_idx[("Claude Opus 5.5", "A")]["trap_majority_acc"] * 100.0

    rl_rows = [json.loads(ln) for ln in RL_INKLING_LOG.read_text(encoding="utf-8").splitlines() if ln.strip()]
    steps = np.array([int(r["step"]) for r in rl_rows])
    keep_pct = np.array([float(r["keep_rate"]) * 100.0 for r in rl_rows])
    crash_pct = np.array([float(r["crash_rate"]) * 100.0 for r in rl_rows])

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.8, 4.5))

    # --- Panel (a): OOD Serving Trap Suite ---
    arm_x = np.arange(4)
    arm_names = ["A\nBase", "B\nPrompt+RAG", "C\nBaked SFT", "D\nCISPO RL"]

    ax_l.grid(True, zorder=0)

    # Subtle frontier reference line (Opus 5.5 & Gemini 4 Neon: both 93.3%, 0 trunc)
    ax_l.axhline(
        frontier_ref_pct,
        color="#555555",
        linestyle="--",
        linewidth=1.1,
        alpha=0.72,
        zorder=2,
    )
    ax_l.text(
        3.40,
        frontier_ref_pct + 0.85,
        f"Frontier ref: Opus 5.5 & Gemini 4 Neon ({frontier_ref_pct:.1f}%, 0 trunc)",
        ha="right",
        va="bottom",
        fontsize=7.9,
        color="#444444",
        style="italic",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85),
        zorder=5,
    )

    glm_acc = [a["trap_majority_acc"] * 100.0 for a in glm_arms]
    glm_tr = [int(a["trap_truncated"]) for a in glm_arms]
    ink_acc = [a["trap_majority_acc"] * 100.0 for a in ink_arms]
    ink_tr = [int(a["trap_truncated"]) for a in ink_arms]

    ax_l.plot(
        arm_x - 0.025,
        glm_acc,
        color=C_GLM,
        lw=2.0,
        marker="o",
        markersize=7.5,
        markeredgecolor="white",
        markeredgewidth=0.9,
        label="GLM-5.3-Flash",
        zorder=3,
    )
    ax_l.plot(
        arm_x + 0.025,
        ink_acc,
        color=C_INK,
        lw=2.0,
        marker="D",
        markersize=6.8,
        markeredgecolor="white",
        markeredgewidth=0.9,
        label="Inkling-2-Small",
        zorder=4,
    )

    # Non-overlapping annotations with truncation counts
    ax_l.annotate(
        f"{glm_acc[0]:.1f}%\n({glm_tr[0]} trunc)",
        xy=(0 - 0.025, glm_acc[0]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.2,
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
        fontsize=8.2,
        color=C_INK,
        fontweight="bold",
    )
    ax_l.annotate(
        f"{glm_acc[1]:.1f}%\n({glm_tr[1]} trunc)",
        xy=(1 - 0.025, glm_acc[1]),
        xytext=(10, 15),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.2,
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
        fontsize=8.2,
        color=C_INK,
        fontweight="bold",
    )
    ax_l.annotate(
        f"Both: {glm_acc[2]:.1f}%\n(0 trunc)",
        xy=(2, glm_acc[2]),
        xytext=(6, -15),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.2,
        color="#333333",
        fontweight="bold",
    )
    # Place D pill cleanly below D (y=90.0 -> ~84.5-88.0), well clear of the 93.3% frontier line and legend
    ax_l.annotate(
        f"Both: {glm_acc[3]:.1f}%\n(0 trunc)",
        xy=(3, glm_acc[3]),
        xytext=(-4, -14),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.3,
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


# --------------------------------------------------------------------------- Fig 4


def compute_pareto_envelope(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return non-dominated (min cost, max speedup) points sorted by ascending cost."""
    ordered = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier: list[tuple[float, float]] = []
    best_y = -math.inf
    for x, y in ordered:
        if y > best_y:
            frontier.append((x, y))
            best_y = y
    return frontier


def make_fig4_frontier_cost_pareto(sb: dict[str, Any], sb_idx: dict[tuple[str, str], dict[str, Any]]) -> None:
    arms = sb["arms"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.6, 4.9), sharex=True)

    xticks = [0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 5.0, 10.0]
    xticklabels = ["$0.05", "$0.10", "$0.25", "$0.50", "$1", "$2", "$5", "$10"]

    panels = [
        (
            ax_a,
            "gm_no14",
            "(a) Overall Held-Out Speedup (19 ops, excl. #14)",
            "Geomean Speedup (×)",
            (0.90, 3.24),
        ),
        (
            ax_b,
            "l2_gm_no14",
            "(b) Hard L2 Fused Kernel Speedup (9 ops, excl. #14)",
            "L2 Geomean Speedup (×)",
            (0.75, 5.08),
        ),
    ]

    for ax, metric, title, ylabel, ylim in panels:
        ax.set_xscale("log")
        ax.axhline(1.0, color="#666666", linestyle="--", linewidth=0.95, zorder=1)
        ax.grid(True, which="major", zorder=0)

        # Empirical Pareto frontier envelope (computed directly from the 12 points)
        pts = [(float(a["est_cost_usd"]), float(a[metric])) for a in arms]
        envelope = compute_pareto_envelope(pts)
        env_x = [p[0] for p in envelope]
        env_y = [p[1] for p in envelope]
        ax.plot(
            env_x,
            env_y,
            color="#666666",
            linestyle="--",
            linewidth=1.35,
            alpha=0.72,
            zorder=2,
        )

        # Directional arrows: A -> D on open MoEs, A -> B on frontier models,
        # plus subtle A -> B connectors on open MoEs to contrast prompt-stuffing vs baking
        for open_model in ("GLM-5.3-Flash", "Inkling-2-Small"):
            col = MODEL_COLORS[open_model]
            a_pt = sb_idx[(open_model, "A")]
            b_pt = sb_idx[(open_model, "B")]
            d_pt = sb_idx[(open_model, "D")]
            ax.annotate(
                "",
                xy=(b_pt["est_cost_usd"], b_pt[metric]),
                xytext=(a_pt["est_cost_usd"], a_pt[metric]),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.35,head_width=0.18",
                    color=col,
                    lw=1.1,
                    ls=":",
                    alpha=0.55,
                    shrinkA=6,
                    shrinkB=6,
                ),
                zorder=2,
            )
            ax.annotate(
                "",
                xy=(d_pt["est_cost_usd"], d_pt[metric]),
                xytext=(a_pt["est_cost_usd"], a_pt[metric]),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.45,head_width=0.22",
                    color=col,
                    lw=1.7,
                    alpha=0.78,
                    shrinkA=6,
                    shrinkB=7,
                ),
                zorder=3,
            )

        for frontier_model in ("Claude Opus 5.5", "Gemini 4 Neon"):
            col = MODEL_COLORS[frontier_model]
            a_pt = sb_idx[(frontier_model, "A")]
            b_pt = sb_idx[(frontier_model, "B")]
            ax.annotate(
                "",
                xy=(b_pt["est_cost_usd"], b_pt[metric]),
                xytext=(a_pt["est_cost_usd"], a_pt[metric]),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.48,head_width=0.24",
                    color=col,
                    lw=1.9,
                    alpha=0.88,
                    shrinkA=6,
                    shrinkB=7,
                ),
                zorder=3,
            )

        # Scatter all 12 arms
        for a in arms:
            col = MODEL_COLORS[a["model"]]
            code = a["arm_short"]
            is_frontier = a["category"] == "frontier"
            sz = ARM_SIZES[code] + (10 if is_frontier else 0)
            ax.scatter(
                a["est_cost_usd"],
                a[metric],
                marker=ARM_MARKERS[code],
                s=sz,
                color=col,
                edgecolors="white",
                linewidths=0.95,
                zorder=4,
            )

        ax.set_title(title, pad=10)
        ax.set_xlabel("API Cost per 20-Task Run (USD, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.046, 15.0)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(FixedLocator(xticks))
        ax.xaxis.set_major_formatter(FixedFormatter(xticklabels))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", length=0)

    # --- Panel (a) clean non-overlapping labels ---
    glm_d = sb_idx[("GLM-5.3-Flash", "D")]
    glm_a = sb_idx[("GLM-5.3-Flash", "A")]
    glm_b = sb_idx[("GLM-5.3-Flash", "B")]
    glm_c = sb_idx[("GLM-5.3-Flash", "C")]
    ink_d = sb_idx[("Inkling-2-Small", "D")]
    ink_a = sb_idx[("Inkling-2-Small", "A")]
    ink_b = sb_idx[("Inkling-2-Small", "B")]
    ink_c = sb_idx[("Inkling-2-Small", "C")]
    opus_a = sb_idx[("Claude Opus 5.5", "A")]
    opus_b = sb_idx[("Claude Opus 5.5", "B")]
    neon_a = sb_idx[("Gemini 4 Neon", "A")]
    neon_b = sb_idx[("Gemini 4 Neon", "B")]

    # Open MoE key points in Panel (a)
    ax_a.annotate(
        f"GLM D\n(${glm_d['est_cost_usd']:.2f}, {glm_d['gm_no14']:.2f}×)",
        xy=(glm_d["est_cost_usd"], glm_d["gm_no14"]),
        xytext=(-6, 13),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=C_GLM,
    )
    ax_a.annotate(
        f"Inkling D\n(${ink_d['est_cost_usd']:.2f}, {ink_d['gm_no14']:.2f}×)",
        xy=(ink_d["est_cost_usd"], ink_d["gm_no14"]),
        xytext=(0, 20),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=C_INK,
    )
    ax_a.annotate("A", xy=(glm_a["est_cost_usd"], glm_a["gm_no14"]), xytext=(-8, -2), textcoords="offset points", ha="right", va="center", fontsize=8.0, color=C_GLM)
    ax_a.annotate("B", xy=(glm_b["est_cost_usd"], glm_b["gm_no14"]), xytext=(7, 3), textcoords="offset points", ha="left", va="bottom", fontsize=8.0, color=C_GLM)
    ax_a.annotate("C", xy=(glm_c["est_cost_usd"], glm_c["gm_no14"]), xytext=(-8, -3), textcoords="offset points", ha="right", va="center", fontsize=8.0, color=C_GLM)
    ax_a.annotate("A", xy=(ink_a["est_cost_usd"], ink_a["gm_no14"]), xytext=(0, -10), textcoords="offset points", ha="center", va="top", fontsize=8.0, color=C_INK)
    ax_a.annotate("B", xy=(ink_b["est_cost_usd"], ink_b["gm_no14"]), xytext=(7, -2), textcoords="offset points", ha="left", va="center", fontsize=8.0, color=C_INK)
    ax_a.annotate("C", xy=(ink_c["est_cost_usd"], ink_c["gm_no14"]), xytext=(7, -1), textcoords="offset points", ha="left", va="center", fontsize=8.0, color=C_INK)

    # Frontier key points in Panel (a)
    opus_a_lift_all = (opus_b["gm_no14"] / opus_a["gm_no14"] - 1.0) * 100.0
    neon_a_lift_all = (neon_b["gm_no14"] / neon_a["gm_no14"] - 1.0) * 100.0

    ax_a.annotate(
        f"Opus A\n(${opus_a['est_cost_usd']:.2f}, {opus_a['gm_no14']:.2f}×)",
        xy=(opus_a["est_cost_usd"], opus_a["gm_no14"]),
        xytext=(0, -13),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.2,
        color=C_OPUS,
        fontweight="bold",
    )
    ax_a.annotate(
        f"Opus B (+{opus_a_lift_all:.1f}%)\n(${opus_b['est_cost_usd']:.2f}, {opus_b['gm_no14']:.2f}×)",
        xy=(opus_b["est_cost_usd"], opus_b["gm_no14"]),
        xytext=(-8, 9),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.2,
        color=C_OPUS,
        fontweight="bold",
    )
    ax_a.annotate(
        f"Neon A\n(${neon_a['est_cost_usd']:.2f}, {neon_a['gm_no14']:.2f}×)",
        xy=(neon_a["est_cost_usd"], neon_a["gm_no14"]),
        xytext=(-4, -12),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.2,
        color=C_NEON,
        fontweight="bold",
    )
    ax_a.annotate(
        f"Neon B (+{neon_a_lift_all:.1f}%)\n(${neon_b['est_cost_usd']:.2f}, {neon_b['gm_no14']:.2f}×)",
        xy=(neon_b["est_cost_usd"], neon_b["gm_no14"]),
        xytext=(-10, 4),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.2,
        color=C_NEON,
        fontweight="bold",
    )

    ax_a.text(
        0.03,
        0.96,
        "↖ Pareto better\n(faster, cheaper)",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        color="#444444",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F7F7F7", edgecolor="#DDDDDD", lw=0.7),
    )

    # --- Panel (b) clean non-overlapping labels + 82x cost parity callout ---
    opus_l2_lift = (opus_b["l2_gm_no14"] / opus_a["l2_gm_no14"] - 1.0) * 100.0
    neon_l2_lift = (neon_b["l2_gm_no14"] / neon_a["l2_gm_no14"] - 1.0) * 100.0
    cost_ratio_neon = neon_a["est_cost_usd"] / glm_d["est_cost_usd"]
    cost_ratio_opus = opus_a["est_cost_usd"] / glm_d["est_cost_usd"]

    # Subtle horizontal comparison line from GLM D to Neon A showing L2 parity at 82x lower cost
    ax_b.plot(
        [glm_d["est_cost_usd"], neon_a["est_cost_usd"]],
        [glm_d["l2_gm_no14"], neon_a["l2_gm_no14"]],
        color="#444444",
        linestyle=":",
        linewidth=1.15,
        alpha=0.60,
        zorder=2,
    )
    ax_b.annotate(
        f"{cost_ratio_neon:.0f}× lower cost than cold Neon A\n({cost_ratio_opus:.0f}× lower than cold Opus A)",
        xy=(1.40, 2.71),
        xytext=(1.40, 1.72),
        ha="center",
        va="center",
        fontsize=7.9,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8F9FA", edgecolor="#CCCCCC", lw=0.75),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color="#666666", lw=0.9, shrinkA=2, shrinkB=2),
        zorder=5,
    )

    ax_b.annotate(
        f"GLM D\n(${glm_d['est_cost_usd']:.2f}, {glm_d['l2_gm_no14']:.2f}×)",
        xy=(glm_d["est_cost_usd"], glm_d["l2_gm_no14"]),
        xytext=(2, 12),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=C_GLM,
    )
    ax_b.annotate(
        f"Inkling D\n(${ink_d['est_cost_usd']:.2f}, {ink_d['l2_gm_no14']:.2f}×)",
        xy=(ink_d["est_cost_usd"], ink_d["l2_gm_no14"]),
        xytext=(8, -10),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.1,
        fontweight="bold",
        color=C_INK,
    )
    ax_b.annotate("A", xy=(glm_a["est_cost_usd"], glm_a["l2_gm_no14"]), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=8.0, color=C_GLM)
    ax_b.annotate("B", xy=(glm_b["est_cost_usd"], glm_b["l2_gm_no14"]), xytext=(7, 2), textcoords="offset points", ha="left", va="bottom", fontsize=8.0, color=C_GLM)
    ax_b.annotate("C", xy=(glm_c["est_cost_usd"], glm_c["l2_gm_no14"]), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=8.0, color=C_GLM)
    ax_b.annotate("A", xy=(ink_a["est_cost_usd"], ink_a["l2_gm_no14"]), xytext=(-6, -9), textcoords="offset points", ha="center", va="top", fontsize=8.0, color=C_INK)
    ax_b.annotate("B", xy=(ink_b["est_cost_usd"], ink_b["l2_gm_no14"]), xytext=(7, -2), textcoords="offset points", ha="left", va="center", fontsize=8.0, color=C_INK)
    ax_b.annotate("C", xy=(ink_c["est_cost_usd"], ink_c["l2_gm_no14"]), xytext=(7, -2), textcoords="offset points", ha="left", va="center", fontsize=8.0, color=C_INK)

    ax_b.annotate(
        f"Opus A\n(${opus_a['est_cost_usd']:.2f}, {opus_a['l2_gm_no14']:.2f}×)",
        xy=(opus_a["est_cost_usd"], opus_a["l2_gm_no14"]),
        xytext=(-9, 10),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.2,
        color=C_OPUS,
        fontweight="bold",
    )
    ax_b.annotate(
        f"Opus B (+{opus_l2_lift:.1f}%)\n(${opus_b['est_cost_usd']:.2f}, {opus_b['l2_gm_no14']:.2f}×)",
        xy=(opus_b["est_cost_usd"], opus_b["l2_gm_no14"]),
        xytext=(-10, 4),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8.2,
        color=C_OPUS,
        fontweight="bold",
    )
    ax_b.annotate(
        f"Neon A\n(${neon_a['est_cost_usd']:.2f}, {neon_a['l2_gm_no14']:.2f}×)",
        xy=(neon_a["est_cost_usd"], neon_a["l2_gm_no14"]),
        xytext=(-4, -12),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.2,
        color=C_NEON,
        fontweight="bold",
    )
    ax_b.annotate(
        f"Neon B (+{neon_l2_lift:.1f}%)\n(${neon_b['est_cost_usd']:.2f}, {neon_b['l2_gm_no14']:.2f}×)",
        xy=(neon_b["est_cost_usd"], neon_b["l2_gm_no14"]),
        xytext=(-11, 2),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8.2,
        color=C_NEON,
        fontweight="bold",
    )

    ax_b.text(
        0.03,
        0.96,
        "↖ Pareto better\n(faster, cheaper)",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        color="#444444",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F7F7F7", edgecolor="#DDDDDD", lw=0.7),
    )

    # Unified figure-level legend below both panels (escape $ to avoid matplotlib mathtext)
    model_handles = [
        Line2D([0], [0], color=C_GLM, lw=2.4, label=r"GLM-5.3-Flash (\$0.15/\$0.50)"),
        Line2D([0], [0], color=C_INK, lw=2.4, label=r"Inkling-2-Small (\$0.30/\$1.00)"),
        Line2D([0], [0], color=C_OPUS, lw=2.4, label=r"Claude Opus 5.5 (\$4/\$20)"),
        Line2D([0], [0], color=C_NEON, lw=2.4, label=r"Gemini 4 Neon (\$3/\$15)"),
    ]
    arm_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#444444", markeredgecolor="white", markersize=7.5, label="A: Base"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#444444", markeredgecolor="white", markersize=7.2, label="B: Prompt + lxe RAG"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#444444", markeredgecolor="white", markersize=8.0, label="C: Baked SFT"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#444444", markeredgecolor="white", markersize=7.2, label="D: CISPO RL"),
        Line2D([0], [0], color="#666666", lw=1.35, ls="--", label="Empirical Pareto frontier"),
    ]
    fig.legend(
        handles=model_handles + arm_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.095),
        ncol=5,
        columnspacing=1.2,
        handletextpad=0.5,
        fontsize=8.5,
    )

    fig.tight_layout(w_pad=2.0, rect=(0, 0.06, 1, 1))
    save_fig(fig, "fig4_frontier_cost_pareto")


def main() -> None:
    apply_pub_style()
    sb = build_12arm_scoreboard()
    sb_idx = index_scoreboard(sb)
    print(f"wrote {SCOREBOARD_12_PATH.relative_to(REPO_ROOT)} ({SCOREBOARD_12_PATH.stat().st_size:,} bytes)")

    make_fig1_pareto(sb_idx)
    make_fig2_per_task_l2(sb_idx)
    make_fig3_rl_and_traps(sb_idx)
    make_fig4_frontier_cost_pareto(sb, sb_idx)
    for p in sorted(OUT_DIR.glob("*")):
        print(f"wrote {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
