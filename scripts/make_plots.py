#!/usr/bin/env python3
"""Generate clean figures, hero card, and complete v4 scoreboard for infer-climb.

Reads directly from:
  - results/scoreboard_v4_complete.json (all 34 verified evaluation arms)
  - runs/rl_v1_inkling2s/rl_log.jsonl (16-step live-GPU RL log)

Pass --rebuild-scoreboard to recompute results/scoreboard_v4_complete.json
from raw run logs under runs/pilot_l4_v1/, runs/day3_signal/, runs/eval_v3/,
runs/eval_v3_fair/, and runs/eval_v4/.

Writes:
  - results/scoreboard_v4_complete.json (on --rebuild-scoreboard or if missing)
  - assets/plots/hero_x_card.{png,svg}
  - assets/plots/fig1_pareto_frontier.{png,svg}
  - assets/plots/fig2_per_task_l2_speedups.{png,svg}
  - assets/plots/fig3_rl_dynamics_and_traps.{png,svg}
  - assets/plots/fig4_frontier_cost_pareto.{png,svg}
  - assets/plots/fig5_rl_ablation.{png,svg}
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = REPO_ROOT / "runs" / "pilot_l4_v1"
TRAP_DIR = REPO_ROOT / "runs" / "day3_signal"
RL_INKLING_LOG = REPO_ROOT / "runs" / "rl_v1_inkling2s" / "rl_log.jsonl"
RESULTS_DIR = REPO_ROOT / "results"
SCOREBOARD_V4_PATH = RESULTS_DIR / "scoreboard_v4_complete.json"
OUT_DIR = REPO_ROOT / "assets" / "plots"

OUTLIER_TASK_ID = "kb-l2-014-14_Gemm_Divide_Sum_Scaling"
OUTLIER_FOOTNOTE = (
    "Note: 19 GPU ops exclude 1 algebraic GEMM-to-GEMV outlier (task #14, 12.5×–90.8×); "
    "20-op totals are reported in the README and scoreboard JSON."
)

# Okabe-Ito colorblind-safe palette
C_GLM = "#0072B2"       # Blue
C_INK = "#D55E00"       # Vermilion
C_OPUS = "#009E73"      # Bluish green
C_NEON = "#CC79A7"      # Reddish purple
C_GREEN = "#009E73"     # Bluish green
C_SLATE = "#4B5563"     # Muted dark gray
C_INK_TEXT = "#111827"  # Near-black headline text
C_SPINE = "#D1D5DB"     # Light gray editorial spine
C_GRAY_A = "#D6D6D6"    # Base bar
C_GRAY_B = "#9099A2"    # +Prompt & KB bar
C_GLM_C = "#6BAED6"     # +SFT GLM tint
C_INK_C = "#F4A582"     # +SFT Inkling tint
C_INK_LIGHT = "#F8C9B0" # Soft vermilion tint
C_OPUS_LIGHT = "#A8DEC9"
C_NEON_LIGHT = "#E6BCD5"
C_SLATE_LIGHT = "#CBD5E1"

MODEL_COLORS = {
    "GLM-5.3-Flash": C_GLM,
    "Inkling-2-Small": C_INK,
    "Claude Opus 5.5": C_OPUS,
    "Gemini 4 Neon": C_NEON,
}

# Published API pricing ($ per 1M input / output tokens)
PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "GLM-5.3-Flash": {"input": 0.15, "output": 0.50},
    "Inkling-2-Small": {"input": 0.30, "output": 1.00},
    "Claude Opus 5.5": {"input": 4.00, "output": 20.00},
    "Gemini 4 Neon": {"input": 3.00, "output": 15.00},
}

# All 34 verified single-run (60-row) arms across 4 models (23 v3 arms + 11 v4/fairness arms)
ARM_SPECS_V4: list[dict[str, Any]] = [
    # --- GLM-5.3-Flash (7 v2 arms) ---
    {
        "id": "glm53__A_base",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "A_base",
        "arm_short": "A",
        "method_label": "Base",
        "primary_slot": "A",
        "pilot_file": "runs/pilot_l4_v1/glm53_A_base.jsonl",
        "trap_file": "runs/day3_signal/glm53_A_base.summary.json",
    },
    {
        "id": "glm53__B_lxe",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "B_lxe",
        "arm_short": "B",
        "method_label": "+Prompt & KB",
        "primary_slot": "B",
        "pilot_file": "runs/pilot_l4_v1/glm53_B_lxe_method_v2.jsonl",
        "trap_file": "runs/day3_signal/glm53_B_method_plus_clean_lxe.summary.json",
    },
    {
        "id": "glm53__C_baked",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "C_baked",
        "arm_short": "C",
        "method_label": "+SFT",
        "primary_slot": "C",
        "pilot_file": "runs/pilot_l4_v1/glm53_C_baked_sft_v1.jsonl",
        "trap_file": "runs/day3_signal/glm53_C_baked_sft_v1_traps.json",
    },
    {
        "id": "glm53__D_rl_cispo_v1",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D_cispo_v1",
        "method_label": "+RL (CISPO v1, bare)",
        "primary_slot": "D",
        "pilot_file": "runs/pilot_l4_v1/glm53_D_rl_v1.jsonl",
        "trap_file": "runs/day3_signal/glm53_D_rl_v1_traps.json",
    },
    {
        "id": "glm53__D_rl_cispo_v1_kb",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "D_rl_kb",
        "arm_short": "D_cispo_v1_kb",
        "method_label": "+RL (CISPO v1, +Prompt & KB)",
        "primary_slot": None,
        "pilot_file": "runs/pilot_l4_v1/glm53_D_rl_v1_plus_kb.jsonl",
        "trap_file": None,
    },
    {
        "id": "glm53__D_rl_gspo6",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D_gspo6",
        "method_label": "+RL (GSPO-6, bare)",
        "primary_slot": None,
        "pilot_file": "runs/pilot_l4_v1/glm53_D_rl_v2_gspo6.jsonl",
        "trap_file": "runs/day3_signal/glm53_D_rl_v2_gspo6_traps.json",
    },
    {
        "id": "glm53__D_rl_gspo6_kb",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "D_rl_kb",
        "arm_short": "D_gspo6_kb",
        "method_label": "+RL (GSPO-6, +Prompt & KB)",
        "primary_slot": None,
        "pilot_file": "runs/pilot_l4_v1/glm53_D_rl_v2_gspo6_plus_kb.jsonl",
        "trap_file": None,
    },
    # --- Inkling-2-Small (8 arms) ---
    {
        "id": "inkling2s__A_base",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "A_base",
        "arm_short": "A",
        "method_label": "Base",
        "primary_slot": "A",
        "pilot_file": "runs/pilot_l4_v1/inkling2s_A_base.jsonl",
        "trap_file": "runs/day3_signal/inkling2s_A_base.summary.json",
    },
    {
        "id": "inkling2s__B_lxe",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "B_lxe",
        "arm_short": "B",
        "method_label": "+Prompt & KB",
        "primary_slot": "B",
        "pilot_file": "runs/pilot_l4_v1/inkling2s_B_lxe_method.jsonl",
        "trap_file": "runs/day3_signal/inkling2s_B_method_plus_clean_lxe.summary.json",
    },
    {
        "id": "inkling2s__C_baked",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "C_baked",
        "arm_short": "C",
        "method_label": "+SFT",
        "primary_slot": "C",
        "pilot_file": "runs/pilot_l4_v1/inkling2s_C_baked_sft_v1.jsonl",
        "trap_file": "runs/day3_signal/inkling2s_C_baked_sft_v1_traps.json",
    },
    {
        "id": "inkling2s__D_rl_cispo_v1",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D_cispo_v1",
        "method_label": "+RL (CISPO v1)",
        "primary_slot": None,
        "pilot_file": "runs/pilot_l4_v1/inkling2s_D_rl_v1.jsonl",
        "trap_file": "runs/day3_signal/inkling2s_D_rl_v1_traps.json",
    },
    {
        "id": "inkling2s__D_rl_dapo12",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D_dapo12",
        "method_label": "+RL (DAPO v2-12)",
        "primary_slot": None,
        "pilot_file": "runs/pilot_l4_v1/inkling2s_D_rl_v2_dapo12_clean.jsonl",
        "trap_file": "runs/day3_signal/inkling2s_D_rl_v2_dapo12_traps.json",
    },
    {
        "id": "inkling2s__D_rl_gspo12",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D_gspo12",
        "method_label": "+RL (GSPO v2-12, bare)",
        "primary_slot": None,
        "pilot_file": "runs/pilot_l4_v1/inkling2s_D_rl_v2_gspo12.jsonl",
        "trap_file": "runs/day3_signal/inkling2s_D_rl_v2_gspo12_traps.json",
    },
    {
        "id": "inkling2s__D_rl_gspo12_kb",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "D_rl_kb",
        "arm_short": "D_gspo12_kb",
        "method_label": "+RL (GSPO v2-12, +Prompt & KB)",
        "primary_slot": None,
        "pilot_file": "runs/pilot_l4_v1/inkling2s_D_rl_v2_gspo12_plus_kb.jsonl",
        "trap_file": None,
    },
    {
        "id": "inkling2s__D_rl_gspo24",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D_gspo24",
        "method_label": "+RL (GSPO v2-24, no-KL)",
        "primary_slot": None,
        "pilot_file": "runs/pilot_l4_v1/inkling2s_D_rl_v2_gspo24.jsonl",
        "trap_file": None,
    },
    # --- Claude Opus 5.5 (2 arms) ---
    {
        "id": "opus55__A_base",
        "model": "Claude Opus 5.5",
        "category": "frontier",
        "arm": "A_base",
        "arm_short": "A",
        "method_label": "Base",
        "primary_slot": "A",
        "pilot_file": "runs/pilot_l4_v1/opus55_A_base.jsonl",
        "trap_file": "runs/day3_signal/opus55_A_base_traps.json",
    },
    {
        "id": "opus55__B_lxe",
        "model": "Claude Opus 5.5",
        "category": "frontier",
        "arm": "B_lxe",
        "arm_short": "B",
        "method_label": "+Prompt & KB",
        "primary_slot": "B",
        "pilot_file": "runs/pilot_l4_v1/opus55_B_lxe_method.jsonl",
        "trap_file": "runs/day3_signal/opus55_B_lxe_traps.json",
    },
    # --- Gemini 4 Neon (2 arms) ---
    {
        "id": "neon4__A_base",
        "model": "Gemini 4 Neon",
        "category": "frontier",
        "arm": "A_base",
        "arm_short": "A",
        "method_label": "Base",
        "primary_slot": "A",
        "pilot_file": "runs/pilot_l4_v1/neon4_A_base.jsonl",
        "trap_file": "runs/day3_signal/neon4_A_base_traps.json",
    },
    {
        "id": "neon4__B_lxe",
        "model": "Gemini 4 Neon",
        "category": "frontier",
        "arm": "B_lxe",
        "arm_short": "B",
        "method_label": "+Prompt & KB",
        "primary_slot": "B",
        "pilot_file": "runs/pilot_l4_v1/neon4_B_lxe_method.jsonl",
        "trap_file": "runs/day3_signal/neon4_B_lxe_traps.json",
    },
    # --- GLM-5.3-Flash Sprint v3 (4 newly verified arms) ---
    {
        "id": "glm53__D_restem_v3",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "D_restem_v3",
        "arm_short": "D_restem_v3",
        "method_label": "+ReST-EM v3 (mixed SFT, bare)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v3/glm53_restem_v3_bare.jsonl",
        "trap_file": "runs/eval_v3/glm53_restem_v3_traps.json",
    },
    {
        "id": "glm53__D_restem_v3_kb",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "D_restem_v3_kb",
        "arm_short": "D_restem_v3_kb",
        "method_label": "+ReST-EM v3 (mixed SFT, +Prompt & KB)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v3/glm53_restem_v3_kb.jsonl",
        "trap_file": None,
    },
    {
        "id": "glm53__D_rl_gspo_v3",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D_gspo_v3",
        "method_label": "+RL (GSPO v3 + SFT Replay, bare)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v3/glm53_gspo_v3_bare.jsonl",
        "trap_file": "runs/eval_v3/glm53_gspo_v3_traps.json",
    },
    {
        "id": "glm53__D_rl_gspo_v3_kb",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "D_rl_kb",
        "arm_short": "D_gspo_v3_kb",
        "method_label": "+RL (GSPO v3 + SFT Replay, +Prompt & KB)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v3/glm53_gspo_v3_kb.jsonl",
        "trap_file": None,
    },
    # --- Point-2 Fairness Re-Evals (runs/eval_v3_fair/) ---
    {
        "id": "inkling2s__D_rl_gspo12_fixedtb",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D_gspo12_fixedtb",
        "method_label": "+RL (GSPO v2-12, bare, fixed-tb)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v3_fair/inkling2s_gspo12_bare_fixedtb.jsonl",
        "trap_file": None,
    },
    {
        "id": "inkling2s__D_rl_gspo12_kb_fixedtb",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "D_rl_kb",
        "arm_short": "D_gspo12_kb_fixedtb",
        "method_label": "+RL (GSPO v2-12, +Prompt & KB, fixed-tb)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v3_fair/inkling2s_gspo12_kb_fixedtb.jsonl",
        "trap_file": None,
    },
    {
        "id": "opus55__A_base_fixedtb",
        "model": "Claude Opus 5.5",
        "category": "frontier",
        "arm": "A_base",
        "arm_short": "A_fixedtb",
        "method_label": "Base (fixed-tb)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v3_fair/opus55_base_fixedtb.jsonl",
        "trap_file": None,
    },
    # --- Final Ceiling Sprint v4 (strict v4 verifier, runs/eval_v4/) ---
    {
        "id": "inkling2s__D_rl_v4_s10_16k",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D_v4_s10_16k",
        "method_label": "+RL (GSPO v4, 16k, bare)",
        "primary_slot": "D",
        "pilot_file": "runs/eval_v4/inkling2s_v4_s10_bare_16k.jsonl",
        "trap_file": "runs/eval_v4/inkling2s_v4_s10_traps.json",
    },
    {
        "id": "inkling2s__D_rl_v4_s10_kb_16k",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "D_rl_kb",
        "arm_short": "D_v4_s10_kb_16k",
        "method_label": "+RL (GSPO v4, 16k, +Prompt & KB)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v4/inkling2s_v4_s10_kb_16k.jsonl",
        "trap_file": None,
    },
    {
        "id": "inkling2s__D_rl_v4_s10_8k",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D_v4_s10_8k",
        "method_label": "+RL (GSPO v4, 8k, bare)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v4/inkling2s_v4_s10_bare.jsonl",
        "trap_file": None,
    },
    {
        "id": "inkling2s__D_rl_v4_s10_kb_8k",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "D_rl_kb",
        "arm_short": "D_v4_s10_kb_8k",
        "method_label": "+RL (GSPO v4, 8k, +Prompt & KB)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v4/inkling2s_v4_s10_kb.jsonl",
        "trap_file": None,
    },
    {
        "id": "inkling2s__D_rl_v4_s08_8k",
        "model": "Inkling-2-Small",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D_v4_s08_8k",
        "method_label": "+RL (GSPO v4 step 8, 8k, bare)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v4/inkling2s_v4_s08_bare.jsonl",
        "trap_file": None,
    },
    {
        "id": "glm53__D_rl_cispo_v1_v4v",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D_cispo_v1_v4v",
        "method_label": "+RL (CISPO v1, bare, v4 verifier)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v4/glm53_cispo_v1_bare_v4verifier.jsonl",
        "trap_file": None,
    },
    {
        "id": "glm53__D_rl_v4_s10",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "D_rl",
        "arm_short": "D_v4_s10",
        "method_label": "+RL (GSPO v4, bare)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v4/glm53_v4_s10_bare.jsonl",
        "trap_file": "runs/eval_v4/glm53_v4_s10_traps.json",
    },
    {
        "id": "glm53__D_rl_v4_s10_kb",
        "model": "GLM-5.3-Flash",
        "category": "open_moe",
        "arm": "D_rl_kb",
        "arm_short": "D_v4_s10_kb",
        "method_label": "+RL (GSPO v4, +Prompt & KB)",
        "primary_slot": None,
        "pilot_file": "runs/eval_v4/glm53_v4_s10_kb.jsonl",
        "trap_file": None,
    },
]

ARM_PLAIN = {
    "A": "Base",
    "B": "+Prompt & KB",
    "C": "+SFT",
    "D": "+RL",
}
ARM_SHORT_PLAIN = {
    "A": "Base",
    "B": "+Prompt",
    "C": "+SFT",
    "D": "+RL",
}
ARM_MARKERS = {"A": "o", "B": "s", "C": "^", "D": "D"}
ARM_SIZES = {"A": 68, "B": 66, "C": 78, "D": 90}


def apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#4B5563",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "xtick.color": "#1F2937",
            "ytick.color": "#1F2937",
            "legend.fontsize": 9.3,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D1D5DB",
            "legend.framealpha": 0.95,
            "grid.linestyle": ":",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.30,
            "grid.color": "#9CA3AF",
            "svg.fonttype": "none",
        }
    )


def save_fig(fig: plt.Figure, stem: str, *, dpi: int = 300, tight: bool = True) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        path = OUT_DIR / f"{stem}.{ext}"
        if tight:
            fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
        else:
            fig.savefig(path, dpi=dpi)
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


def build_v4_scoreboard(write_path: Path = SCOREBOARD_V4_PATH) -> dict[str, Any]:
    """Compute all 34 verified v4 arms directly from raw pilot JSONLs and triage JSONs."""
    arms_out: list[dict[str, Any]] = []

    for spec in ARM_SPECS_V4:
        model = spec["model"]
        pricing = PRICING_USD_PER_1M[model]
        pin, pout = pricing["input"], pricing["output"]

        pilot_path = REPO_ROOT / spec["pilot_file"]
        rows = [
            json.loads(line)
            for line in pilot_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(rows) != 60:
            raise ValueError(
                f"Expected exactly 60 single-run turns in {spec['pilot_file']}, got {len(rows)}"
            )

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
        invalid_turns = sum(1 for r in rows if r.get("outcome") == "invalid")
        error_turns = sum(1 for r in rows if r.get("outcome") == "error")
        truncated = sum(1 for r in rows if r.get("finish_reason") == "length")
        kb_errors = sum(1 for r in rows if r.get("kb_error"))

        trap_fields: dict[str, Any] = {
            "trap_majority_acc": None,
            "trap_mean_acc": None,
            "trap_std_acc": None,
            "trap_agreement": None,
            "trap_truncated": None,
            "trap_cost_usd": None,
        }
        if spec["trap_file"] is not None:
            trap_path = REPO_ROOT / spec["trap_file"]
            trap_data = json.loads(trap_path.read_text(encoding="utf-8"))
            trap_pt = int(trap_data.get("prompt_tokens") or 0)
            trap_ct = int(trap_data.get("completion_tokens") or 0)
            trap_cost_usd = (trap_pt * pin + trap_ct * pout) / 1e6
            trap_fields = {
                "trap_majority_acc": round(float(trap_data.get("majority_vote_accuracy", trap_data["accuracy"])), 4),
                "trap_mean_acc": round(float(trap_data.get("accuracy_mean", trap_data["accuracy"])), 4),
                "trap_std_acc": round(float(trap_data.get("accuracy_std", 0.0)), 4),
                "trap_agreement": round(float(trap_data.get("inter_run_agreement", 1.0)), 4),
                "trap_truncated": int(trap_data.get("truncated", 0)),
                "trap_cost_usd": round(trap_cost_usd, 4),
            }

        arms_out.append(
            {
                "id": spec["id"],
                "model": model,
                "category": spec["category"],
                "arm": spec["arm"],
                "arm_short": spec["arm_short"],
                "method_label": spec["method_label"],
                "primary_slot": spec["primary_slot"],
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
                "invalid_turns": invalid_turns,
                "error_turns": error_turns,
                "total_turns": len(rows),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "total_tokens": total_tokens,
                "est_cost_usd": round(est_cost_usd, 4),
                "truncated": truncated,
                "kb_errors": kb_errors,
                **trap_fields,
                "per_task": per_task_sorted,
            }
        )

    payload: dict[str, Any] = {
        "schema_version": "scoreboard_v4_complete",
        "benchmark": {
            "pilot": "benchmarks/kernelbench_pilot_20.jsonl",
            "pilot_tasks": 20,
            "turns_per_task": 3,
            "gpu": "NVIDIA L4 (Modal)",
            "aa_band": 0.005,
            "outlier_task_id": OUTLIER_TASK_ID,
            "triage_suite": "traps/okc_trap_suite_v1.jsonl",
            "triage_cases": 30,
            "triage_repeats": 3,
        },
        "champions": {
            "overall_open_weight": {
                "arm_id": "inkling2s__D_rl_v4_s10_16k",
                "adapter": "infer-climb-inkling2s-v4-ceiling",
                "tinker_path": "tinker://d3141bb0-e597-5e59-9514-029a3b2c4894:train:0/sampler_weights/rl-final",
                "summary": (
                    "Flagship overall open-weight champion: 2.22x 19-op / 2.62x all-20 / 3.38x fused L2 / "
                    "93.3% Hopper triage (100% agreement, 0 cutoffs) at $0.13 under strict v4 anti-hack verifier "
                    "and exact 16k token parity (2.14x 19-op / 2.87x L2 with +Prompt & KB)"
                ),
            },
            "Inkling-2-Small": "inkling2s__D_rl_v4_s10_16k",
            "Inkling-2-Small_fireworks_v2": {
                "arm_id": "inkling2s__D_rl_gspo12",
                "adapter": "infer-climb-inkling2s-gspo-v2",
                "summary": "$0 Fireworks-tier champion: 2.06x 19-op / 2.26x all-20 / 2.97x fused L2 at $0.13",
            },
            "GLM-5.3-Flash": "glm53__D_rl_cispo_v1",
            "GLM-5.3-Flash_bare_fused": {
                "arm_id": "glm53__D_rl_cispo_v1",
                "adapter": "infer-climb-glm53-rl-v1",
                "summary": "Best bare fused L2 (2.71x) and bare overall (1.81x) on GLM-5.3-Flash",
            },
            "GLM-5.3-Flash_overall_kb": {
                "arm_id": "glm53__D_rl_gspo6_kb",
                "adapter": "infer-climb-glm53-gspo6-v2",
                "summary": "Best GLM-5.3-Flash overall (1.82x 19-op / 1.97x all-20 under +Prompt & KB) and best bare single-op L1 (2.00x)",
            },
            "GLM-5.3-Flash_single_op": "glm53__D_rl_gspo6",
            "GLM-5.3-Flash_zero_shift_cheapest": {
                "arm_id": "glm53__D_restem_v3",
                "adapter": "infer-climb-glm53-restem-v3",
                "summary": "Zero prompt shift (1.75x bare = 1.75x +KB, 2.23x L2 under +KB) at $0.069/run",
            },
            "GLM-5.3-Flash_triage": {
                "arm_id": "glm53__D_rl_gspo_v3",
                "adapter": "infer-climb-glm53-gspo-v3",
                "summary": "Recovers unseen Hopper triage to 93.3% (0 cutoffs), tying Claude Opus 5.5 and Gemini 4 Neon",
            },
        },
        "notes": {
            "dapo12_dedup": (
                "inkling2s_D_rl_v2_dapo12_clean.jsonl is the clean 60-row single run (Run 2) "
                "extracted from inkling2s_D_rl_v2_dapo12.jsonl (114 rows from concurrent pre-restart + resumed writes)."
            ),
            "v3_sprint": (
                "Includes 4 verified GLM-5.3-Flash v3 runs (ReST-EM v3 bare/+KB and Serverless SMI GSPO RL v3 + SFT Replay bare/+KB) "
                "computed directly from runs/eval_v3/."
            ),
            "v4_ceiling_sprint": (
                "Appends 3 Point-2 fixed-traceback fairness runs (runs/eval_v3_fair/) and 8 strict v4 anti-hack verifier runs "
                "(runs/eval_v4/), including flagship champion Inkling-2-Small GSPO v4 at exact 16k token parity "
                "(2.2232x 19-op / 2.6215x all-20 / 3.3796x fused L2 / 93.3% Hopper triage at $0.128)."
            ),
        },
        "pricing_usd_per_1m": PRICING_USD_PER_1M,
        "arms": arms_out,
    }

    write_path.parent.mkdir(parents=True, exist_ok=True)
    write_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_scoreboard(rebuild: bool = False) -> dict[str, Any]:
    if rebuild or not SCOREBOARD_V4_PATH.exists():
        return build_v4_scoreboard(SCOREBOARD_V4_PATH)
    return json.loads(SCOREBOARD_V4_PATH.read_text(encoding="utf-8"))


def index_by_id(sb: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {a["id"]: a for a in sb["arms"]}


def index_primary(sb: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Index the 12 primary champion arms by (model, primary_slot in {'A','B','C','D'})."""
    return {
        (a["model"], a["primary_slot"]): a
        for a in sb["arms"]
        if a.get("primary_slot") is not None
    }


def centered_moving_average(values: np.ndarray, window: int = 3) -> np.ndarray:
    """Edge-aware centered moving average so endpoints use valid neighboring points."""
    half = window // 2
    out = np.empty_like(values, dtype=float)
    n = len(values)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = float(np.mean(values[lo:hi]))
    return out


def _round_half_up_1dp(val: float) -> int:
    """Round a 1-decimal-place percentage to nearest integer (half-up) for headline callouts."""
    return int(math.floor(round(val, 1) + 0.5))


# --------------------------------------------------------------------------- Hero Card


def make_hero_x_card(primary: dict[tuple[str, str], dict[str, Any]]) -> None:
    """Ultra-minimal 16:9 (2400x1350) editorial card for GitHub & X with ZERO jargon."""
    glm_a = primary[("GLM-5.3-Flash", "A")]
    glm_b = primary[("GLM-5.3-Flash", "B")]
    glm_d = primary[("GLM-5.3-Flash", "D")]
    ink_a = primary[("Inkling-2-Small", "A")]
    ink_b = primary[("Inkling-2-Small", "B")]
    ink_d = primary[("Inkling-2-Small", "D")]  # GSPO v4 ceiling champion
    opus_a = primary[("Claude Opus 5.5", "A")]
    opus_b = primary[("Claude Opus 5.5", "B")]
    neon_a = primary[("Gemini 4 Neon", "A")]
    neon_b = primary[("Gemini 4 Neon", "B")]

    glm_prompt_lift = _round_half_up_1dp((glm_b["l2_gm_no14"] / glm_a["l2_gm_no14"] - 1.0) * 100.0)
    glm_rl_lift = _round_half_up_1dp((glm_d["l2_gm_no14"] / glm_a["l2_gm_no14"] - 1.0) * 100.0)
    ink_prompt_lift = _round_half_up_1dp((ink_b["l2_gm_no14"] / ink_a["l2_gm_no14"] - 1.0) * 100.0)
    ink_rl_lift = _round_half_up_1dp((ink_d["l2_gm_no14"] / ink_a["l2_gm_no14"] - 1.0) * 100.0)
    opus_lift = _round_half_up_1dp((opus_b["l2_gm_no14"] / opus_a["l2_gm_no14"] - 1.0) * 100.0)
    neon_lift = _round_half_up_1dp((neon_b["l2_gm_no14"] / neon_a["l2_gm_no14"] - 1.0) * 100.0)

    ink_vs_opus = opus_a["est_cost_usd"] / ink_d["est_cost_usd"]
    ink_vs_neon = neon_a["est_cost_usd"] / ink_d["est_cost_usd"]
    glm_vs_neon = neon_a["est_cost_usd"] / glm_d["est_cost_usd"]
    ink_margin_opus = ink_d["l2_gm_no14"] - opus_a["l2_gm_no14"]
    ink_margin_neon = ink_d["l2_gm_no14"] - neon_a["l2_gm_no14"]

    fig = plt.figure(figsize=(12.0, 6.75), facecolor="#FFFFFF")
    ax = fig.add_axes([0.085, 0.210, 0.875, 0.600])
    ax.set_facecolor("#FFFFFF")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    ax.set_xscale("log")
    ax.set_xlim(0.035, 13.5)
    ax.set_ylim(0.78, 5.18)
    ax.grid(True, which="major", linestyle=":", linewidth=0.8, alpha=0.22, color="#6B7280", zorder=0)

    xticks = [0.05, 0.10, 0.25, 0.50, 1.0, 2.5, 5.0, 10.0]
    xticklabels = ["$0.05", "$0.10", "$0.25", "$0.50", "$1", "$2.50", "$5", "$10"]
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.xaxis.set_major_formatter(FixedFormatter(xticklabels))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)
    ax.tick_params(axis="both", which="major", labelsize=10.0, colors="#374151", length=4, width=0.8)

    yticks = [1, 2, 3, 4, 5]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y}×" for y in yticks])

    ax.set_xlabel("API Cost per 20-Task Run (USD, log scale)", fontsize=10.8, color="#374151", labelpad=8)
    ax.set_ylabel("Fused CUDA Kernel Speedup (×)", fontsize=10.8, color="#374151", labelpad=8)

    # 1.0x PyTorch eager baseline
    ax.axhline(1.0, color="#9CA3AF", linestyle="--", linewidth=0.95, alpha=0.65, zorder=1)
    ax.text(
        11.8,
        1.06,
        "1.0× PyTorch eager baseline",
        ha="right",
        va="bottom",
        fontsize=8.6,
        color="#6B7280",
    )

    # Subtle zone headers at top
    ax.text(
        0.135,
        4.96,
        "OPEN 17–18B MoEs",
        ha="center",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color="#6B7280",
    )
    ax.text(
        5.3,
        4.96,
        "FRONTIER MODELS",
        ha="center",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color="#6B7280",
    )

    # Horizontal cold-frontier parity band (cold Neon 2.70x .. cold Opus 2.84x)
    band_lo = neon_a["l2_gm_no14"]
    band_hi = opus_a["l2_gm_no14"]
    ax.fill_between(
        [glm_d["est_cost_usd"], neon_a["est_cost_usd"]],
        [band_lo, band_lo],
        [band_hi, band_hi],
        color="#E5E7EB",
        alpha=0.52,
        zorder=1,
    )
    ax.plot(
        [glm_d["est_cost_usd"], neon_a["est_cost_usd"]],
        [band_lo, band_lo],
        color="#6B7280",
        linestyle=":",
        linewidth=1.15,
        alpha=0.72,
        zorder=2,
    )
    ax.plot(
        [ink_d["est_cost_usd"], opus_a["est_cost_usd"]],
        [band_hi, band_hi],
        color="#6B7280",
        linestyle=":",
        linewidth=1.15,
        alpha=0.72,
        zorder=2,
    )

    # Horizontal reference line from Inkling +GSPO v4 (3.38x) across frontier zone
    ax.plot(
        [ink_d["est_cost_usd"], neon_a["est_cost_usd"]],
        [ink_d["l2_gm_no14"], ink_d["l2_gm_no14"]],
        color=C_INK,
        linestyle=":",
        linewidth=1.35,
        alpha=0.58,
        zorder=2,
    )

    # Clean minimal callout badge pointing to Inkling +GSPO v4 clearing cold frontier
    ax.annotate(
        (
            f"Inkling +GSPO v4 beats cold Opus (+{ink_margin_opus:.2f}×, {ink_vs_opus:.0f}× cheaper)\n"
            f"& cold Neon (+{ink_margin_neon:.2f}×, {ink_vs_neon:.0f}× cheaper)  ·  GLM +RL {glm_vs_neon:.0f}× cheaper"
        ),
        xy=(0.66, ink_d["l2_gm_no14"]),
        xytext=(0.56, 4.38),
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=C_INK_TEXT,
        bbox=dict(
            boxstyle="round,pad=0.44",
            facecolor="#F9FAFB",
            edgecolor="#D1D5DB",
            linewidth=1.0,
        ),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.22",
            color=C_INK,
            lw=1.15,
            shrinkA=4,
            shrinkB=4,
        ),
        zorder=6,
    )

    # --- Left zone: Open MoEs ---
    for model_name, a_pt, b_pt, d_pt in [
        ("GLM-5.3-Flash", glm_a, glm_b, glm_d),
        ("Inkling-2-Small", ink_a, ink_b, ink_d),
    ]:
        col = MODEL_COLORS[model_name]
        # Faint dotted arrow: Base -> +Prompt
        ax.annotate(
            "",
            xy=(b_pt["est_cost_usd"], b_pt["l2_gm_no14"]),
            xytext=(a_pt["est_cost_usd"], a_pt["l2_gm_no14"]),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.36,head_width=0.18",
                color=col,
                lw=1.25,
                ls=":",
                alpha=0.42,
                shrinkA=6,
                shrinkB=6,
            ),
            zorder=2,
        )
        # Bold vertical arrow: Base -> +RL
        ax.annotate(
            "",
            xy=(d_pt["est_cost_usd"], d_pt["l2_gm_no14"]),
            xytext=(a_pt["est_cost_usd"], a_pt["l2_gm_no14"]),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.58,head_width=0.28",
                color=col,
                lw=2.6,
                alpha=0.92,
                shrinkA=6,
                shrinkB=9,
            ),
            zorder=3,
        )
        ax.scatter(
            a_pt["est_cost_usd"],
            a_pt["l2_gm_no14"],
            marker="o",
            s=62,
            color=col,
            edgecolors="white",
            linewidths=1.0,
            zorder=4,
        )
        ax.scatter(
            b_pt["est_cost_usd"],
            b_pt["l2_gm_no14"],
            marker="s",
            s=56,
            color=col,
            alpha=0.45,
            edgecolors="white",
            linewidths=0.9,
            zorder=4,
        )
        ax.scatter(
            d_pt["est_cost_usd"],
            d_pt["l2_gm_no14"],
            marker="D",
            s=136 if model_name == "Inkling-2-Small" else 124,
            color=col,
            edgecolors="white",
            linewidths=1.25,
            zorder=5,
        )

    # Open MoE annotations (spaced cleanly, zero overlap)
    ax.annotate(
        f"Inkling +GSPO v4 (+{ink_rl_lift}%)\n{ink_d['l2_gm_no14']:.2f}×  ·  ${ink_d['est_cost_usd']:.2f}  ·  93.3% triage",
        xy=(ink_d["est_cost_usd"], ink_d["l2_gm_no14"]),
        xytext=(12, 12),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=9.9,
        fontweight="bold",
        color=C_INK,
        zorder=6,
    )
    ax.annotate(
        f"GLM +RL (+{glm_rl_lift}%)\n{glm_d['l2_gm_no14']:.2f}×  ·  ${glm_d['est_cost_usd']:.2f}",
        xy=(glm_d["est_cost_usd"], glm_d["l2_gm_no14"]),
        xytext=(-14, -4),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color=C_GLM,
        zorder=6,
    )
    ax.annotate(
        f"GLM Base ({glm_a['l2_gm_no14']:.2f}×)",
        xy=(glm_a["est_cost_usd"], glm_a["l2_gm_no14"]),
        xytext=(-8, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8.2,
        color=C_GLM,
    )
    ax.annotate(
        f"+Prompt (+{glm_prompt_lift}%)",
        xy=(glm_b["est_cost_usd"], glm_b["l2_gm_no14"]),
        xytext=(8, 4),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.3,
        color=C_GLM,
        alpha=0.80,
    )
    ax.annotate(
        f"Inkling Base ({ink_a['l2_gm_no14']:.2f}×)",
        xy=(ink_a["est_cost_usd"], ink_a["l2_gm_no14"]),
        xytext=(-4, -13),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.3,
        color=C_INK,
    )
    ax.annotate(
        f"+Prompt (+{ink_prompt_lift}%)",
        xy=(ink_b["est_cost_usd"], ink_b["l2_gm_no14"]),
        xytext=(8, -1),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=8.3,
        color=C_INK,
        alpha=0.80,
    )

    # --- Right zone: Frontier models ---
    for model_name, a_pt, b_pt in [
        ("Claude Opus 5.5", opus_a, opus_b),
        ("Gemini 4 Neon", neon_a, neon_b),
    ]:
        col = MODEL_COLORS[model_name]
        ax.annotate(
            "",
            xy=(b_pt["est_cost_usd"], b_pt["l2_gm_no14"]),
            xytext=(a_pt["est_cost_usd"], a_pt["l2_gm_no14"]),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.58,head_width=0.28",
                color=col,
                lw=2.5,
                alpha=0.92,
                shrinkA=7,
                shrinkB=9,
            ),
            zorder=3,
        )
        ax.scatter(
            a_pt["est_cost_usd"],
            a_pt["l2_gm_no14"],
            marker="o",
            s=82,
            color=col,
            edgecolors="white",
            linewidths=1.0,
            zorder=4,
        )
        ax.scatter(
            b_pt["est_cost_usd"],
            b_pt["l2_gm_no14"],
            marker="s",
            s=115,
            color=col,
            edgecolors="white",
            linewidths=1.2,
            zorder=5,
        )

    ax.annotate(
        f"Opus 5.5 Base\n{opus_a['l2_gm_no14']:.2f}×  ·  ${opus_a['est_cost_usd']:.2f}",
        xy=(opus_a["est_cost_usd"], opus_a["l2_gm_no14"]),
        xytext=(-10, -14),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=9.2,
        color=C_OPUS,
        zorder=6,
    )
    ax.annotate(
        f"Opus +Prompt (+{opus_lift}%)\n{opus_b['l2_gm_no14']:.2f}×  ·  ${opus_b['est_cost_usd']:.2f}",
        xy=(opus_b["est_cost_usd"], opus_b["l2_gm_no14"]),
        xytext=(12, 10),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9.6,
        fontweight="bold",
        color=C_OPUS,
        zorder=6,
    )
    ax.annotate(
        f"Gemini 4 Neon Base\n{neon_a['l2_gm_no14']:.2f}×  ·  ${neon_a['est_cost_usd']:.2f}",
        xy=(neon_a["est_cost_usd"], neon_a["l2_gm_no14"]),
        xytext=(0, -14),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=9.2,
        color=C_NEON,
        zorder=6,
    )
    ax.annotate(
        f"Neon +Prompt (+{neon_lift}%)\n{neon_b['l2_gm_no14']:.2f}×  ·  ${neon_b['est_cost_usd']:.2f}",
        xy=(neon_b["est_cost_usd"], neon_b["l2_gm_no14"]),
        xytext=(-13, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=C_NEON,
        zorder=6,
    )

    # --- Clean left-aligned Header Block ---
    fig.text(
        0.045,
        0.930,
        "RL-Trained Open Models Crush Cold Frontier on Fused GPU Kernels at 22–82× Lower Cost",
        ha="left",
        va="top",
        fontsize=15.3,
        fontweight="bold",
        color=C_INK_TEXT,
    )
    fig.text(
        0.045,
        0.872,
        f"Prompting lifts frontier models (+{opus_lift}% to +{neon_lift}%). Open 17–18B MoEs need verifier-grounded GSPO RL (+{ink_rl_lift}% on Inkling).",
        ha="left",
        va="top",
        fontsize=10.7,
        color=C_SLATE,
    )

    # --- Minimal Legend ---
    legend_handles = [
        Line2D([0], [0], color="none", label="Open MoEs:"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#4B5563", markeredgecolor="white", markersize=7.0, label="Base"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#4B5563", alpha=0.45, markeredgecolor="white", markersize=6.8, label="+Prompt"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#4B5563", markeredgecolor="white", markersize=7.5, label="+RL"),
        Line2D([0], [0], color="none", label="   |   Frontier:"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#4B5563", markeredgecolor="white", markersize=7.0, label="Base"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#4B5563", markeredgecolor="white", markersize=7.4, label="+Prompt & KB"),
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.066),
        ncol=7,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.35,
        handlelength=1.0,
        fontsize=9.4,
    )
    for txt in leg.get_texts():
        if txt.get_text().strip().endswith(":"):
            txt.set_fontweight("bold")
            txt.set_color("#374151")
        else:
            txt.set_color("#4B5563")

    # --- 1-Line Subtle Footer (ZERO jargon) ---
    fig.text(
        0.50,
        0.024,
        "infer-climb  ·  9 held-out multi-op CUDA kernels on NVIDIA L4 (3 turns/task)  ·  Anti-hacked paired GPU verifier",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#6B7280",
    )

    save_fig(fig, "hero_x_card", dpi=200, tight=False)


# --------------------------------------------------------------------------- Fig 1


def make_fig1_pareto(primary: dict[tuple[str, str], dict[str, Any]]) -> None:
    series = {
        "GLM-5.3-Flash": {
            "color": C_GLM,
            "rl_label": "+RL",
            "arms": [(code, primary[("GLM-5.3-Flash", code)]) for code in ("A", "B", "C", "D")],
        },
        "Inkling-2-Small": {
            "color": C_INK,
            "rl_label": "+GSPO v4",
            "arms": [(code, primary[("Inkling-2-Small", code)]) for code in ("A", "B", "C", "D")],
        },
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9), sharex=True)

    panels = [
        (
            axes[0],
            "gm_no14",
            "(a) Overall Speedup (19 Held-Out Kernels)",
            "Geomean Speedup (×)",
            (0.92, 2.48),
            {
                ("GLM-5.3-Flash", "A"): (-10, 0, "right", "center", True),
                ("GLM-5.3-Flash", "B"): (-6, 10, "center", "bottom", False),
                ("GLM-5.3-Flash", "C"): (-10, -2, "right", "center", False),
                ("GLM-5.3-Flash", "D"): (10, 4, "left", "center", True),
                ("Inkling-2-Small", "A"): (0, -13, "center", "top", True),
                ("Inkling-2-Small", "B"): (0, -12, "center", "top", False),
                ("Inkling-2-Small", "C"): (10, -2, "left", "center", False),
                ("Inkling-2-Small", "D"): (10, 4, "left", "center", True),
            },
        ),
        (
            axes[1],
            "l2_gm_no14",
            "(b) Fused Kernel Speedup (9 Multi-Op Kernels)",
            "Fused Geomean Speedup (×)",
            (0.85, 3.80),
            {
                ("GLM-5.3-Flash", "A"): (-10, 6, "right", "bottom", True),
                ("GLM-5.3-Flash", "B"): (-6, 10, "center", "bottom", False),
                ("GLM-5.3-Flash", "C"): (-10, -4, "right", "top", False),
                ("GLM-5.3-Flash", "D"): (10, 0, "left", "center", True),
                ("Inkling-2-Small", "A"): (0, -13, "center", "top", True),
                ("Inkling-2-Small", "B"): (0, -12, "center", "top", False),
                ("Inkling-2-Small", "C"): (10, 5, "left", "bottom", False),
                ("Inkling-2-Small", "D"): (10, 4, "left", "center", True),
            },
        ),
    ]

    for ax, metric, title, ylabel, ylim, offsets in panels:
        ax.axhline(1.0, color="#6B7280", linestyle="--", linewidth=1.0, zorder=1)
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
                short_name = cfg["rl_label"] if arm_code == "D" else ARM_SHORT_PLAIN[arm_code]
                lbl = f"{short_name} ({y:.2f}×)" if show_val else short_name
                weight = "bold" if arm_code == "D" else "normal"
                ax.annotate(
                    lbl,
                    xy=(x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=8.6,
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
            color="#4B5563",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F9FAFB", edgecolor="#D1D5DB", lw=0.7),
        )

        ax.set_title(title, pad=10)
        ax.set_xlabel("Total Inference Tokens (k)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(120, 505)
        ax.set_ylim(*ylim)

    model_handles = [
        Line2D([0], [0], color=C_GLM, lw=2.2, label="GLM-5.3-Flash (320B / 18B active)"),
        Line2D([0], [0], color=C_INK, lw=2.2, label="Inkling-2-Small (594B / 17B active)"),
    ]
    arm_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#4B5563", markeredgecolor="white", markersize=7.5, label=ARM_PLAIN["A"]),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#4B5563", markeredgecolor="white", markersize=7.2, label=ARM_PLAIN["B"]),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#4B5563", markeredgecolor="white", markersize=8.0, label=ARM_PLAIN["C"]),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#4B5563", markeredgecolor="white", markersize=7.2, label="+RL (best)"),
    ]
    fig.legend(
        handles=model_handles + arm_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=6,
        columnspacing=1.2,
        handletextpad=0.5,
        fontsize=8.8,
    )
    fig.text(
        0.5,
        -0.035,
        OUTLIER_FOOTNOTE,
        ha="center",
        va="top",
        fontsize=8.4,
        color="#6B7280",
    )

    fig.tight_layout(rect=(0, 0.08, 1, 1))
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


def make_fig2_per_task_l2(primary: dict[tuple[str, str], dict[str, Any]]) -> None:
    glm_data = {arm: primary[("GLM-5.3-Flash", arm)]["per_task"] for arm in ("A", "B", "C", "D")}
    ink_data = {arm: primary[("Inkling-2-Small", arm)]["per_task"] for arm in ("A", "B", "C", "D")}

    tasks = sorted(L2_SHORT_LABELS.keys())
    x = np.arange(len(tasks))
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    arm_order = ["A", "B", "C", "D"]

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(11.5, 6.5), sharex=True)

    panel_specs = [
        (
            ax_top,
            "GLM-5.3-Flash — Fused Kernel Speedups (9 Multi-Op Kernels, NVIDIA L4)",
            glm_data,
            [C_GRAY_A, C_GRAY_B, C_GLM_C, C_GLM],
            ["Base", "+Prompt & KB", "+SFT", "+RL (CISPO v1)"],
            5.4,
        ),
        (
            ax_bot,
            "Inkling-2-Small — Fused Kernel Speedups (9 Multi-Op Kernels, NVIDIA L4)",
            ink_data,
            [C_GRAY_A, C_GRAY_B, C_INK_C, C_INK],
            ["Base", "+Prompt & KB", "+SFT", "+RL (GSPO v4)"],
            6.8,
        ),
    ]

    for ax, title, data_map, colors, arm_labels, ymax in panel_specs:
        ax.grid(axis="y", zorder=0)
        ax.axhline(1.0, color="#6B7280", linestyle="--", linewidth=1.0, zorder=2)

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
        ax.legend(loc="upper left", ncol=4, fontsize=8.9, columnspacing=1.4, handlelength=1.4)

    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels([L2_SHORT_LABELS[t] for t in tasks], fontsize=8.8)
    ax_bot.tick_params(axis="x", pad=5)

    fig.text(
        0.5,
        -0.01,
        OUTLIER_FOOTNOTE,
        ha="center",
        va="top",
        fontsize=8.5,
        color="#6B7280",
    )

    fig.tight_layout(h_pad=1.6, rect=(0, 0.02, 1, 1))
    save_fig(fig, "fig2_per_task_l2_speedups")


# --------------------------------------------------------------------------- Fig 3


def _fmt_cutoffs(n: int) -> str:
    return "1 cutoff" if n == 1 else f"{n} cutoffs"


def make_fig3_rl_and_traps(by_id: dict[str, dict[str, Any]]) -> None:
    glm_arms = [
        by_id["glm53__A_base"],
        by_id["glm53__B_lxe"],
        by_id["glm53__C_baked"],
        by_id["glm53__D_rl_cispo_v1"],
        by_id["glm53__D_rl_gspo_v3"],
    ]
    ink_arms = [
        by_id["inkling2s__A_base"],
        by_id["inkling2s__B_lxe"],
        by_id["inkling2s__C_baked"],
        by_id["inkling2s__D_rl_cispo_v1"],
        by_id["inkling2s__D_rl_v4_s10_16k"],
    ]
    frontier_ref_pct = by_id["opus55__A_base"]["trap_majority_acc"] * 100.0

    rl_rows = [json.loads(ln) for ln in RL_INKLING_LOG.read_text(encoding="utf-8").splitlines() if ln.strip()]
    steps = np.array([int(r["step"]) for r in rl_rows])
    keep_pct = np.array([float(r["keep_rate"]) * 100.0 for r in rl_rows])
    crash_pct = np.array([float(r["crash_rate"]) * 100.0 for r in rl_rows])

    keep_ma = centered_moving_average(keep_pct, window=3)
    crash_ma = centered_moving_average(crash_pct, window=3)

    fig, (ax_l, ax_r) = plt.subplots(
        1,
        2,
        figsize=(12.2, 4.9),
        gridspec_kw={"width_ratios": [1.0, 1.18]},
    )

    # --- Panel (a): Live-GPU RL Progress (Inkling-2-Small) ---
    ax_l.grid(True, zorder=0)

    ax_l.plot(
        steps,
        keep_pct,
        color=C_GREEN,
        lw=1.1,
        alpha=0.25,
        marker="o",
        markersize=4.2,
        zorder=2,
    )
    ax_l.plot(
        steps,
        crash_pct,
        color=C_INK,
        lw=1.1,
        alpha=0.25,
        marker="s",
        markersize=4.0,
        zorder=2,
    )
    ax_l.plot(
        steps,
        keep_ma,
        color=C_GREEN,
        lw=2.6,
        label="Verified Speedups (Beat Baseline)",
        zorder=4,
    )
    ax_l.plot(
        steps,
        crash_ma,
        color=C_INK,
        lw=2.6,
        label="Crashing / Broken Kernels",
        zorder=4,
    )
    ax_l.scatter(
        [steps[0], steps[-1]],
        [keep_pct[0], keep_pct[-1]],
        color=C_GREEN,
        s=44,
        edgecolors="white",
        linewidths=0.9,
        zorder=5,
    )
    ax_l.scatter(
        [steps[0], steps[-1]],
        [crash_pct[0], crash_pct[-1]],
        color=C_INK,
        s=42,
        marker="s",
        edgecolors="white",
        linewidths=0.9,
        zorder=5,
    )

    ax_l.annotate(
        f"{keep_pct[0]:.0f}%",
        xy=(steps[0], keep_pct[0]),
        xytext=(-1, 14),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color=C_GREEN,
    )
    ax_l.annotate(
        f"{keep_pct[-1]:.0f}%",
        xy=(steps[-1], keep_pct[-1]),
        xytext=(-9, 1),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=C_GREEN,
    )
    ax_l.annotate(
        f"{crash_pct[0]:.0f}%",
        xy=(steps[0], crash_pct[0]),
        xytext=(4, -10),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=9.0,
        fontweight="bold",
        color=C_INK,
    )
    ax_l.annotate(
        f"{crash_pct[-1]:.0f}%",
        xy=(steps[-1], crash_pct[-1]),
        xytext=(-9, -1),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=C_INK,
    )

    crash_drop = crash_pct[0] / crash_pct[-1]
    ax_l.text(
        0.04,
        0.95,
        (
            f"16 steps on live L4 GPUs\n"
            f"Valid speedups: {keep_pct[0]:.0f}% → {keep_pct[-1]:.0f}%\n"
            f"Crash rate: {crash_pct[0]:.0f}% → {crash_pct[-1]:.0f}% ({crash_drop:.0f}× drop)"
        ),
        transform=ax_l.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        color=C_INK_TEXT,
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#F9FAFB", edgecolor="#D1D5DB", lw=0.75),
        zorder=6,
    )

    ax_l.text(
        0.97,
        0.04,
        "Bold: 3-step avg · Faint: per-step",
        transform=ax_l.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        color="#6B7280",
    )

    ax_l.set_title("(a) Live-GPU RL Progress (Inkling-2-Small)", pad=10)
    ax_l.set_xlabel("RL Training Step (32 live GPU trials/step)")
    ax_l.set_ylabel("Share of Generated Kernels (%)")
    ax_l.set_xticks([1, 4, 8, 12, 16])
    ax_l.set_xlim(0.2, 16.9)
    ax_l.set_ylim(-5.0, 82.0)
    ax_l.legend(loc="upper right", fontsize=8.2, bbox_to_anchor=(0.99, 0.98))

    # --- Panel (b): Unseen Hopper Triage (30×3) ---
    arm_x = np.arange(5)
    arm_names = ["Base", "+Prompt\n& KB", "+SFT", "+RL v1\n(CISPO)", "+GSPO\n+Replay"]

    ax_r.grid(True, zorder=0)

    ax_r.axhline(
        frontier_ref_pct,
        color="#6B7280",
        linestyle="--",
        linewidth=1.15,
        alpha=0.78,
        zorder=2,
    )
    ax_r.text(
        2.0,
        frontier_ref_pct + 1.1,
        f"Frontier ceiling: Opus 5.5 & Gemini 4 Neon ({frontier_ref_pct:.1f}%, 0 cutoffs)",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#4B5563",
        style="italic",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.88),
        zorder=5,
    )

    glm_acc = [a["trap_majority_acc"] * 100.0 for a in glm_arms]
    glm_tr = [int(a["trap_truncated"]) for a in glm_arms]
    ink_acc = [a["trap_majority_acc"] * 100.0 for a in ink_arms]
    ink_tr = [int(a["trap_truncated"]) for a in ink_arms]

    ax_r.plot(
        arm_x - 0.03,
        glm_acc,
        color=C_GLM,
        lw=2.2,
        marker="o",
        markersize=7.6,
        markeredgecolor="white",
        markeredgewidth=0.9,
        label="GLM-5.3-Flash",
        zorder=3,
    )
    ax_r.plot(
        arm_x + 0.03,
        ink_acc,
        color=C_INK,
        lw=2.2,
        marker="D",
        markersize=7.0,
        markeredgecolor="white",
        markeredgewidth=0.9,
        label="Inkling-2-Small",
        zorder=4,
    )
    # Emphasize BOTH Inkling GSPO v4 and GLM GSPO v3 + SFT Replay tying frontier at 93.3%
    ax_r.scatter(
        [4 - 0.04],
        [glm_acc[4]],
        marker="*",
        s=210,
        color=C_GLM,
        edgecolors="#111827",
        linewidths=0.9,
        zorder=6,
    )
    ax_r.scatter(
        [4 + 0.04],
        [ink_acc[4]],
        marker="*",
        s=230,
        color=C_INK,
        edgecolors="#111827",
        linewidths=0.9,
        zorder=7,
    )

    ax_r.annotate(
        f"{glm_acc[0]:.1f}%\n({_fmt_cutoffs(glm_tr[0])})",
        xy=(0 - 0.025, glm_acc[0]),
        xytext=(2, 9),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=C_GLM,
        fontweight="bold",
    )
    ax_r.annotate(
        f"{ink_acc[0]:.1f}%\n({_fmt_cutoffs(ink_tr[0])})",
        xy=(0 + 0.025, ink_acc[0]),
        xytext=(2, -13),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.0,
        color=C_INK,
        fontweight="bold",
    )
    ax_r.annotate(
        f"{glm_acc[1]:.1f}%\n({_fmt_cutoffs(glm_tr[1])})",
        xy=(1 - 0.025, glm_acc[1]),
        xytext=(0, 14),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=C_GLM,
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85),
    )
    ax_r.annotate(
        f"{ink_acc[1]:.1f}%\n({_fmt_cutoffs(ink_tr[1])})",
        xy=(1 + 0.025, ink_acc[1]),
        xytext=(0, -12),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.0,
        color=C_INK,
        fontweight="bold",
    )
    ax_r.annotate(
        f"Both: {glm_acc[2]:.1f}%\n(0 cutoffs)",
        xy=(2, glm_acc[2]),
        xytext=(4, -22),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.0,
        color="#374151",
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88),
    )
    ax_r.annotate(
        f"Both: {glm_acc[3]:.1f}%\n(0 cutoffs)",
        xy=(3, glm_acc[3]),
        xytext=(-14, 7),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.0,
        color="#374151",
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88),
    )
    ax_r.annotate(
        f"Both hit {ink_acc[4]:.1f}% (0 cutoffs)\nInkling v4 & GLM v3\nTie Opus 5.5 & Neon",
        xy=(4.0, ink_acc[4]),
        xytext=(18, -58),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=8.0,
        color=C_INK_TEXT,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#FFF7ED", edgecolor=C_INK, lw=0.95),
        arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.20", color=C_INK, lw=1.05, shrinkA=4, shrinkB=8),
        zorder=8,
    )

    ax_r.set_title("(b) Unseen Hopper Triage (30×3 Cases)", pad=10)
    ax_r.set_ylabel("Triage Accuracy: Keep / Fix Bug / Reject (%)")
    ax_r.set_xticks(arm_x)
    ax_r.set_xticklabels(arm_names, fontsize=8.8)
    ax_r.set_xlim(-0.55, 4.55)
    ax_r.set_ylim(72.0, 102.5)
    ax_r.legend(loc="lower right", fontsize=8.4)
    ax_r.text(
        0.03,
        0.04,
        "Majority baseline: 46.7% · ReST-EM v3: 90.0% (0 cutoffs)",
        transform=ax_r.transAxes,
        fontsize=7.9,
        color="#6B7280",
    )

    fig.tight_layout(w_pad=2.4)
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


def make_fig4_frontier_cost_pareto(primary: dict[tuple[str, str], dict[str, Any]]) -> None:
    primary_arms = list(primary.values())
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 5.3), sharex=True)

    xticks = [0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 5.0, 10.0]
    xticklabels = ["$0.05", "$0.10", "$0.25", "$0.50", "$1", "$2", "$5", "$10"]

    panels = [
        (
            ax_a,
            "gm_no14",
            "(a) Overall Speedup (19 Held-Out Kernels)",
            "Geomean Speedup (×)",
            (0.90, 3.28),
        ),
        (
            ax_b,
            "l2_gm_no14",
            "(b) Fused Kernel Speedup (9 Multi-Op Kernels)",
            "Fused Geomean Speedup (×)",
            (0.75, 5.15),
        ),
    ]

    for ax, metric, title, ylabel, ylim in panels:
        ax.set_xscale("log")
        ax.axhline(1.0, color="#6B7280", linestyle="--", linewidth=0.95, zorder=1)
        ax.grid(True, which="major", zorder=0)

        # Empirical Pareto frontier envelope over the 12 primary champion arms
        pts = [(float(a["est_cost_usd"]), float(a[metric])) for a in primary_arms]
        envelope = compute_pareto_envelope(pts)
        ax.plot(
            [p[0] for p in envelope],
            [p[1] for p in envelope],
            color="#6B7280",
            linestyle="--",
            linewidth=1.45,
            alpha=0.75,
            zorder=2,
        )

        # Open MoE arrows: Base -> +Prompt (faint dotted) & Base -> +RL (bold)
        for open_model in ("GLM-5.3-Flash", "Inkling-2-Small"):
            col = MODEL_COLORS[open_model]
            a_pt = primary[(open_model, "A")]
            b_pt = primary[(open_model, "B")]
            d_pt = primary[(open_model, "D")]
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
                    lw=1.8,
                    alpha=0.85,
                    shrinkA=6,
                    shrinkB=7,
                ),
                zorder=3,
            )

        # Frontier arrows: Base -> +Prompt & KB
        for frontier_model in ("Claude Opus 5.5", "Gemini 4 Neon"):
            col = MODEL_COLORS[frontier_model]
            a_pt = primary[(frontier_model, "A")]
            b_pt = primary[(frontier_model, "B")]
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

        for a in primary_arms:
            col = MODEL_COLORS[a["model"]]
            slot = a["primary_slot"]
            is_frontier = a["category"] == "frontier"
            sz = ARM_SIZES[slot] + (10 if is_frontier else 0)
            ax.scatter(
                a["est_cost_usd"],
                a[metric],
                marker=ARM_MARKERS[slot],
                s=sz,
                color=col,
                edgecolors="white",
                linewidths=0.95,
                zorder=4,
            )

        ax.set_title(title, pad=10)
        ax.set_xlabel("API Cost per 20-Task Run (USD, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.022, 16.5)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(FixedLocator(xticks))
        ax.xaxis.set_major_formatter(FixedFormatter(xticklabels))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", length=0)

    glm_d = primary[("GLM-5.3-Flash", "D")]
    glm_a = primary[("GLM-5.3-Flash", "A")]
    glm_b = primary[("GLM-5.3-Flash", "B")]
    glm_c = primary[("GLM-5.3-Flash", "C")]
    ink_d = primary[("Inkling-2-Small", "D")]  # GSPO v2-12
    ink_a = primary[("Inkling-2-Small", "A")]
    ink_b = primary[("Inkling-2-Small", "B")]
    ink_c = primary[("Inkling-2-Small", "C")]
    opus_a = primary[("Claude Opus 5.5", "A")]
    opus_b = primary[("Claude Opus 5.5", "B")]
    neon_a = primary[("Gemini 4 Neon", "A")]
    neon_b = primary[("Gemini 4 Neon", "B")]

    # --- Panel (a) labels ---
    ax_a.annotate(
        f"GLM +RL\n(${glm_d['est_cost_usd']:.2f}, {glm_d['gm_no14']:.2f}×)",
        xy=(glm_d["est_cost_usd"], glm_d["gm_no14"]),
        xytext=(-12, 42),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
        color=C_GLM,
        arrowprops=dict(arrowstyle="-", color=C_GLM, lw=0.75, alpha=0.55, shrinkA=2, shrinkB=6),
    )
    ax_a.annotate(
        f"Inkling +GSPO v4\n(${ink_d['est_cost_usd']:.2f}, {ink_d['gm_no14']:.2f}×)",
        xy=(ink_d["est_cost_usd"], ink_d["gm_no14"]),
        xytext=(14, 12),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color=C_INK,
    )
    ax_a.annotate("Base", xy=(glm_a["est_cost_usd"], glm_a["gm_no14"]), xytext=(-8, -2), textcoords="offset points", ha="right", va="center", fontsize=7.6, color=C_GLM)
    ax_a.annotate("+Prompt", xy=(glm_b["est_cost_usd"], glm_b["gm_no14"]), xytext=(7, 3), textcoords="offset points", ha="left", va="bottom", fontsize=7.5, color=C_GLM)
    ax_a.annotate("+SFT", xy=(glm_c["est_cost_usd"], glm_c["gm_no14"]), xytext=(-8, -2), textcoords="offset points", ha="right", va="center", fontsize=7.5, color=C_GLM)
    ax_a.annotate("Base", xy=(ink_a["est_cost_usd"], ink_a["gm_no14"]), xytext=(0, -10), textcoords="offset points", ha="center", va="top", fontsize=7.6, color=C_INK)
    ax_a.annotate("+Prompt", xy=(ink_b["est_cost_usd"], ink_b["gm_no14"]), xytext=(7, -2), textcoords="offset points", ha="left", va="center", fontsize=7.5, color=C_INK)
    ax_a.annotate("+SFT", xy=(ink_c["est_cost_usd"], ink_c["gm_no14"]), xytext=(7, -1), textcoords="offset points", ha="left", va="center", fontsize=7.5, color=C_INK)

    opus_a_lift_all = (opus_b["gm_no14"] / opus_a["gm_no14"] - 1.0) * 100.0
    neon_a_lift_all = (neon_b["gm_no14"] / neon_a["gm_no14"] - 1.0) * 100.0

    ax_a.annotate(
        f"Opus Base\n(${opus_a['est_cost_usd']:.2f}, {opus_a['gm_no14']:.2f}×)",
        xy=(opus_a["est_cost_usd"], opus_a["gm_no14"]),
        xytext=(-12, -12),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.2,
        color=C_OPUS,
        fontweight="bold",
    )
    ax_a.annotate(
        f"Opus +Prompt (+{opus_a_lift_all:.1f}%)\n(${opus_b['est_cost_usd']:.2f}, {opus_b['gm_no14']:.2f}×)",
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
        f"Neon Base\n(${neon_a['est_cost_usd']:.2f}, {neon_a['gm_no14']:.2f}×)",
        xy=(neon_a["est_cost_usd"], neon_a["gm_no14"]),
        xytext=(6, -12),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.2,
        color=C_NEON,
        fontweight="bold",
    )
    ax_a.annotate(
        f"Neon +Prompt (+{neon_a_lift_all:.1f}%)\n(${neon_b['est_cost_usd']:.2f}, {neon_b['gm_no14']:.2f}×)",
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
        color="#4B5563",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F9FAFB", edgecolor="#D1D5DB", lw=0.7),
    )

    # --- Panel (b) labels + strict Pareto dominance callout ---
    opus_l2_lift = (opus_b["l2_gm_no14"] / opus_a["l2_gm_no14"] - 1.0) * 100.0
    neon_l2_lift = (neon_b["l2_gm_no14"] / neon_a["l2_gm_no14"] - 1.0) * 100.0
    ink_vs_opus = opus_a["est_cost_usd"] / ink_d["est_cost_usd"]
    ink_vs_neon = neon_a["est_cost_usd"] / ink_d["est_cost_usd"]
    glm_vs_neon = neon_a["est_cost_usd"] / glm_d["est_cost_usd"]

    # Highlight horizontal reference line from Inkling +GSPO v4 across cold frontier
    ink_margin_opus = ink_d["l2_gm_no14"] - opus_a["l2_gm_no14"]
    ax_b.plot(
        [ink_d["est_cost_usd"], neon_a["est_cost_usd"]],
        [ink_d["l2_gm_no14"], ink_d["l2_gm_no14"]],
        color=C_INK,
        linestyle=":",
        linewidth=1.25,
        alpha=0.62,
        zorder=2,
    )
    ax_b.annotate(
        (
            f"Inkling +GSPO v4 beats cold Opus (+{ink_margin_opus:.2f}×, {ink_vs_opus:.0f}× cheaper)\n"
            f"& cold Neon ({ink_vs_neon:.0f}× cheaper); GLM +RL {glm_vs_neon:.0f}× cheaper"
        ),
        xy=(1.20, ink_d["l2_gm_no14"]),
        xytext=(3.20, 1.46),
        ha="center",
        va="center",
        fontsize=7.2,
        color=C_INK_TEXT,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F9FAFB", edgecolor="#D1D5DB", lw=0.75),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color="#6B7280", lw=0.9, shrinkA=2, shrinkB=2),
        zorder=5,
    )

    ax_b.annotate(
        f"Inkling +GSPO v4\n(${ink_d['est_cost_usd']:.2f}, {ink_d['l2_gm_no14']:.2f}×)",
        xy=(ink_d["est_cost_usd"], ink_d["l2_gm_no14"]),
        xytext=(12, 12),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color=C_INK,
    )
    ax_b.annotate(
        f"GLM +RL\n(${glm_d['est_cost_usd']:.2f}, {glm_d['l2_gm_no14']:.2f}×)",
        xy=(glm_d["est_cost_usd"], glm_d["l2_gm_no14"]),
        xytext=(-10, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=C_GLM,
    )
    ax_b.annotate("Base", xy=(glm_a["est_cost_usd"], glm_a["l2_gm_no14"]), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=7.6, color=C_GLM)
    ax_b.annotate("+Prompt", xy=(glm_b["est_cost_usd"], glm_b["l2_gm_no14"]), xytext=(6, 4), textcoords="offset points", ha="left", va="bottom", fontsize=7.4, color=C_GLM)
    ax_b.annotate("+SFT", xy=(glm_c["est_cost_usd"], glm_c["l2_gm_no14"]), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=7.5, color=C_GLM)
    ax_b.annotate("Base", xy=(ink_a["est_cost_usd"], ink_a["l2_gm_no14"]), xytext=(-4, -10), textcoords="offset points", ha="center", va="top", fontsize=7.6, color=C_INK)
    ax_b.annotate("+Prompt", xy=(ink_b["est_cost_usd"], ink_b["l2_gm_no14"]), xytext=(7, -2), textcoords="offset points", ha="left", va="center", fontsize=7.5, color=C_INK)
    ax_b.annotate("+SFT", xy=(ink_c["est_cost_usd"], ink_c["l2_gm_no14"]), xytext=(7, -2), textcoords="offset points", ha="left", va="center", fontsize=7.5, color=C_INK)

    ax_b.annotate(
        f"Opus Base\n(${opus_a['est_cost_usd']:.2f}, {opus_a['l2_gm_no14']:.2f}×)",
        xy=(opus_a["est_cost_usd"], opus_a["l2_gm_no14"]),
        xytext=(-18, -12),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.1,
        color=C_OPUS,
        fontweight="bold",
    )
    ax_b.annotate(
        f"Opus +Prompt (+{opus_l2_lift:.1f}%)\n(${opus_b['est_cost_usd']:.2f}, {opus_b['l2_gm_no14']:.2f}×)",
        xy=(opus_b["est_cost_usd"], opus_b["l2_gm_no14"]),
        xytext=(-10, 12),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.1,
        color=C_OPUS,
        fontweight="bold",
    )
    ax_b.annotate(
        f"Neon Base\n(${neon_a['est_cost_usd']:.2f}, {neon_a['l2_gm_no14']:.2f}×)",
        xy=(neon_a["est_cost_usd"], neon_a["l2_gm_no14"]),
        xytext=(12, -12),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.1,
        color=C_NEON,
        fontweight="bold",
    )
    ax_b.annotate(
        f"Neon +Prompt (+{neon_l2_lift:.1f}%)\n(${neon_b['est_cost_usd']:.2f}, {neon_b['l2_gm_no14']:.2f}×)",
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
        color="#4B5563",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F9FAFB", edgecolor="#D1D5DB", lw=0.7),
    )

    # Unified figure-level legend
    model_handles = [
        Line2D([0], [0], color=C_GLM, lw=2.4, label=r"GLM-5.3-Flash (\$0.15/\$0.50)"),
        Line2D([0], [0], color=C_INK, lw=2.4, label=r"Inkling-2-Small (\$0.30/\$1.00)"),
        Line2D([0], [0], color=C_OPUS, lw=2.4, label=r"Claude Opus 5.5 (\$4/\$20)"),
        Line2D([0], [0], color=C_NEON, lw=2.4, label=r"Gemini 4 Neon (\$3/\$15)"),
    ]
    arm_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#4B5563", markeredgecolor="white", markersize=7.5, label=ARM_PLAIN["A"]),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#4B5563", markeredgecolor="white", markersize=7.2, label=ARM_PLAIN["B"]),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#4B5563", markeredgecolor="white", markersize=8.0, label=ARM_PLAIN["C"]),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#4B5563", markeredgecolor="white", markersize=7.2, label="+RL (best)"),
        Line2D([0], [0], color="#6B7280", lw=1.45, ls="--", label="Empirical Pareto frontier"),
    ]
    fig.legend(
        handles=model_handles + arm_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.025),
        ncol=5,
        columnspacing=1.2,
        handletextpad=0.5,
        fontsize=8.6,
    )
    fig.text(
        0.5,
        -0.075,
        OUTLIER_FOOTNOTE,
        ha="center",
        va="top",
        fontsize=8.4,
        color="#6B7280",
    )

    fig.tight_layout(w_pad=2.0, rect=(0, 0.08, 1, 1))
    save_fig(fig, "fig4_frontier_cost_pareto")


# --------------------------------------------------------------------------- Fig 5 (NEW)


def make_fig5_rl_ablation(by_id: dict[str, dict[str, Any]]) -> None:
    """2-panel post-training recipe progression (Inkling) and bare-vs-KB prompt-shift ablation (Inkling + GLM)."""
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(13.6, 5.25),
        gridspec_kw={"width_ratios": [1.18, 1.05]},
    )

    # --- Panel (a): Inkling-2-Small Post-Training Recipe Progression ---
    ablation_specs = [
        ("inkling2s__A_base", "Base"),
        ("inkling2s__C_baked", "+SFT"),
        ("inkling2s__D_rl_dapo12", "+DAPO\n(12st)"),
        ("inkling2s__D_rl_cispo_v1", "+CISPO\n(16st)"),
        ("inkling2s__D_rl_gspo12", "+GSPO-12\n(v2)"),
        ("inkling2s__D_rl_gspo24", "+GSPO-24\nno-KL"),
        ("inkling2s__D_rl_v4_s10_16k", "+GSPO v4\n(champ)"),
    ]

    x_a = np.arange(len(ablation_specs))
    w_a = 0.37
    overall_vals = [by_id[aid]["gm_no14"] for aid, _ in ablation_specs]
    fused_vals = [by_id[aid]["l2_gm_no14"] for aid, _ in ablation_specs]
    labels_a = [lbl for _, lbl in ablation_specs]

    opus_l2 = by_id["opus55__A_base"]["l2_gm_no14"]
    neon_l2 = by_id["neon4__A_base"]["l2_gm_no14"]

    ax_a.grid(axis="y", zorder=0)
    ax_a.axhline(1.0, color="#9CA3AF", linestyle="--", linewidth=0.9, zorder=1)
    ax_a.axhline(opus_l2, color=C_OPUS, linestyle="--", linewidth=1.25, alpha=0.82, zorder=2)
    ax_a.axhline(neon_l2, color=C_NEON, linestyle=":", linewidth=1.35, alpha=0.85, zorder=2)

    ax_a.text(
        -0.48,
        opus_l2 + 0.06,
        f"Cold Opus 5.5 fused ({opus_l2:.2f}×)",
        ha="left",
        va="bottom",
        fontsize=7.9,
        fontweight="bold",
        color=C_OPUS,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88),
        zorder=5,
    )
    ax_a.text(
        -0.48,
        neon_l2 - 0.06,
        f"Cold Neon fused ({neon_l2:.2f}×)",
        ha="left",
        va="top",
        fontsize=7.9,
        fontweight="bold",
        color=C_NEON,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88),
        zorder=5,
    )

    overfit_idx = 5
    champ_idx = 6
    overall_colors = []
    fused_colors = []
    for idx in range(len(ablation_specs)):
        if idx == champ_idx:
            overall_colors.append(C_GLM)
            fused_colors.append(C_INK)
        elif idx == overfit_idx:
            overall_colors.append("#B8C0CC")
            fused_colors.append("#E09F87")
        else:
            overall_colors.append("#8AB8D7")
            fused_colors.append("#F09D6C")

    bars_ov = ax_a.bar(
        x_a - w_a / 2,
        overall_vals,
        width=w_a,
        color=overall_colors,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )
    bars_fu = ax_a.bar(
        x_a + w_a / 2,
        fused_vals,
        width=w_a,
        color=fused_colors,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )
    bars_ov[champ_idx].set_edgecolor("#111827")
    bars_ov[champ_idx].set_linewidth(1.1)
    bars_fu[champ_idx].set_edgecolor("#111827")
    bars_fu[champ_idx].set_linewidth(1.1)

    for idx, (r_ov, r_fu, ov, fu) in enumerate(zip(bars_ov, bars_fu, overall_vals, fused_vals)):
        is_champ = idx == champ_idx
        ax_a.text(
            r_ov.get_x() + r_ov.get_width() / 2.0 - (0.04 if is_champ else 0.0),
            ov + 0.06,
            f"{ov:.2f}×",
            ha="center",
            va="bottom",
            fontsize=7.5 if not is_champ else 8.1,
            fontweight="bold" if is_champ else "normal",
            color="#005282" if is_champ else "#4B5563",
            zorder=5,
        )
        ax_a.text(
            r_fu.get_x() + r_fu.get_width() / 2.0 + (0.02 if is_champ else 0.0),
            fu + 0.06,
            f"{fu:.2f}×",
            ha="center",
            va="bottom",
            fontsize=7.7 if not is_champ else 8.5,
            fontweight="bold",
            color=C_INK if is_champ else "#9A3412",
            zorder=5,
        )

    ax_a.annotate(
        "No-KL overfit\n(think 45k→28k)",
        xy=(overfit_idx + w_a / 2, fused_vals[overfit_idx] + 0.24),
        xytext=(overfit_idx - 0.14, 2.52),
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#6B7280",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F9FAFB", edgecolor="#D1D5DB", lw=0.75),
        arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", color="#9CA3AF", lw=0.9),
        zorder=6,
    )

    ax_a.set_title("(a) Inkling-2-Small Recipe Progression (19 GPU ops)", pad=10)
    ax_a.set_ylabel("Geomean Speedup (×)")
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(labels_a, fontsize=8.0)
    ax_a.set_ylim(0.0, 4.18)
    ax_a.set_xlim(-0.6, len(ablation_specs) - 0.35)

    leg_a = [
        Patch(facecolor="#8AB8D7", edgecolor="white", label="Overall (19 GPU ops)"),
        Patch(facecolor="#F09D6C", edgecolor="white", label="Fused (9 multi-op)"),
        Patch(facecolor=C_INK, edgecolor="#111827", label="Champion (+GSPO v4)"),
    ]
    ax_a.legend(handles=leg_a, loc="upper center", ncol=3, fontsize=7.8, columnspacing=0.9, handlelength=1.1, frameon=True)

    # --- Panel (b): Bare vs +Prompt & KB Shift (Inkling + GLM) ---
    shift_specs = [
        (
            "Inkling\nGSPO v2",
            "inkling2s__D_rl_gspo12_fixedtb",
            "inkling2s__D_rl_gspo12_kb_fixedtb",
            "-0.30× shift\n(bare-only RL)",
            "#B91C1C",
            "#FEF2F2",
        ),
        (
            "Inkling\nGSPO v4",
            "inkling2s__D_rl_v4_s10_16k",
            "inkling2s__D_rl_v4_s10_kb_16k",
            "+0.45× KB gain!\n3.38× / 2.87× L2",
            "#C2410C",
            "#FFF7ED",
        ),
        (
            "GLM\nCISPO v1",
            "glm53__D_rl_cispo_v1",
            "glm53__D_rl_cispo_v1_kb",
            "-0.10× shift\n(2.71× bare L2)",
            "#B91C1C",
            "#FEF2F2",
        ),
        (
            "GLM\nGSPO-6",
            "glm53__D_rl_gspo6",
            "glm53__D_rl_gspo6_kb",
            "+0.24× lift\n(2.00× L1)",
            "#005282",
            "#EFF6FF",
        ),
        (
            "GLM\nReST-EM v3",
            "glm53__D_restem_v3",
            "glm53__D_restem_v3_kb",
            "0.00× shift\n$0.069/run",
            "#047857",
            "#ECFDF5",
        ),
    ]

    x_b = np.arange(len(shift_specs))
    w_b = 0.36
    bare_vals = [by_id[b_id]["gm_no14"] for _, b_id, _, _, _, _ in shift_specs]
    kb_vals = [by_id[k_id]["gm_no14"] for _, _, k_id, _, _, _ in shift_specs]
    labels_b = [lbl for lbl, _, _, _, _, _ in shift_specs]

    ax_b.grid(axis="y", zorder=0)
    ax_b.axhline(1.0, color="#9CA3AF", linestyle="--", linewidth=0.9, zorder=1)
    ax_b.axvline(1.5, color="#CBD5E1", linestyle="--", linewidth=1.1, zorder=1)

    bars_bare = ax_b.bar(
        x_b - w_b / 2,
        bare_vals,
        width=w_b,
        color=C_GLM,
        edgecolor="white",
        linewidth=0.6,
        label="Bare prompt",
        zorder=3,
    )
    bars_kb = ax_b.bar(
        x_b + w_b / 2,
        kb_vals,
        width=w_b,
        color=C_OPUS,
        edgecolor="white",
        linewidth=0.6,
        label="+Prompt & KB",
        zorder=3,
    )
    # Emphasize Inkling GSPO v4 pair
    bars_bare[1].set_edgecolor("#111827")
    bars_bare[1].set_linewidth(1.05)
    bars_kb[1].set_edgecolor("#111827")
    bars_kb[1].set_linewidth(1.05)

    badge_ys = [2.25, 2.52, 2.08, 2.40, 2.08]
    for idx, (r_b, r_k, bv, kv) in enumerate(zip(bars_bare, bars_kb, bare_vals, kb_vals)):
        _, _, _, badge_txt, badge_col, badge_bg = shift_specs[idx]
        ax_b.text(
            r_b.get_x() + r_b.get_width() / 2.0,
            bv + 0.04,
            f"{bv:.2f}×",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=C_GLM,
            zorder=5,
        )
        ax_b.text(
            r_k.get_x() + r_k.get_width() / 2.0,
            kv + 0.04,
            f"{kv:.2f}×",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=C_OPUS,
            zorder=5,
        )
        ax_b.annotate(
            badge_txt,
            xy=(idx, max(bv, kv) + 0.17),
            xytext=(idx, badge_ys[idx]),
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=badge_col,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_bg, edgecolor=badge_col, lw=0.75, alpha=0.96),
            arrowprops=dict(arrowstyle="-", color=badge_col, lw=0.75, alpha=0.65, shrinkA=2, shrinkB=2),
            zorder=6,
        )

    ax_b.set_title("(b) Bare vs +Prompt & KB Shift (Inkling & GLM, 19 GPU ops)", pad=10)
    ax_b.set_ylabel("Overall Geomean Speedup (×)")
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(labels_b, fontsize=8.0)
    ax_b.set_ylim(0.0, 3.22)
    ax_b.set_xlim(-0.55, len(shift_specs) - 0.42)
    ax_b.legend(loc="upper right", ncol=2, fontsize=7.9, frameon=True)

    fig.text(
        0.5,
        -0.02,
        OUTLIER_FOOTNOTE,
        ha="center",
        va="top",
        fontsize=8.3,
        color="#6B7280",
    )

    fig.tight_layout(w_pad=1.8, rect=(0, 0.02, 1, 1))
    save_fig(fig, "fig5_rl_ablation")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate infer-climb v4 scoreboard and plots.")
    parser.add_argument(
        "--rebuild-scoreboard",
        action="store_true",
        help="Recompute results/scoreboard_v4_complete.json from raw run logs first.",
    )
    args = parser.parse_args()

    apply_pub_style()
    sb = load_scoreboard(rebuild=args.rebuild_scoreboard)
    by_id = index_by_id(sb)
    primary = index_primary(sb)

    make_hero_x_card(primary)
    make_fig1_pareto(primary)
    make_fig2_per_task_l2(primary)
    make_fig3_rl_and_traps(by_id)
    make_fig4_frontier_cost_pareto(primary)
    make_fig5_rl_ablation(by_id)

    for p in sorted(OUT_DIR.glob("*")):
        print(f"wrote {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
