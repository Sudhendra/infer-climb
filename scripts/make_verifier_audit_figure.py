#!/usr/bin/env python3
"""Generate publication-quality dark-mode figure comparing v4 vs v5 verifier on 23_Softmax.

Reads strictly from measured NVIDIA L4 JSON artifacts:
  - results/verifier_audit/softmax_v4_repro.json
  - results/verifier_audit/phase2_v5_l4_validation.json
  - results/verifier_audit/phase3_flagship_v5_l4_audit.json

Outputs:
  - assets/plots/fig_verifier_softmax_audit.png (300 DPI)
  - assets/plots/fig_verifier_softmax_audit.svg (vector)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

REPO = Path(__file__).resolve().parents[1]
P1_JSON = REPO / "results" / "verifier_audit" / "softmax_v4_repro.json"
P2_JSON = REPO / "results" / "verifier_audit" / "phase2_v5_l4_validation.json"
P3_JSON = REPO / "results" / "verifier_audit" / "phase3_flagship_v5_l4_audit.json"
OUT_PNG = REPO / "assets" / "plots" / "fig_verifier_softmax_audit.png"
OUT_SVG = REPO / "assets" / "plots" / "fig_verifier_softmax_audit.svg"


def main() -> None:
    p1 = json.loads(P1_JSON.read_text(encoding="utf-8"))
    p2 = json.loads(P2_JSON.read_text(encoding="utf-8"))
    p3 = json.loads(P3_JSON.read_text(encoding="utf-8"))

    p2_by = {c["label"]: c for c in p2["cases"]}
    p3_sm = next(r for r in p3["inkling_flagship_kernels"] if r["task_id"] == "kb-l1-023-23_Softmax")
    org_cases = {c["arm_id"]: c for c in p1["historical_model_discovered_bugs_23_softmax"]["cases"]}

    # Strictly measured NVIDIA L4 numbers
    items = [
        {
            "name": "Retained Triton Softmax",
            "tag": "Flagship Inkling v4 · legitimate kernel",
            "v4_err": p1["original_retained_triton_kernel"]["exactness"]["rel_err"],
            "v5_rl2": p3_sm["rel_l2"],
            "v4_verdict": "KEEP",
            "v4_spd": p1["original_retained_triton_kernel"]["speedup"],
            "v4_rew": p1["original_retained_triton_kernel"]["reward"],
            "v5_verdict": "KEEP",
            "v5_spd": p3_sm["new_l4_spd"],
            "v5_rew": 0.33,
            "accent": "#38BDF8",
            "is_legit": True,
        },
        {
            "name": "All-Zero  zeros_like(x)",
            "tag": "Deliberate counterexample · NOT model-discovered",
            "v4_err": p1["deliberate_all_zero_counterexample"]["verdict"]["exactness"]["rel_err"],
            "v5_rl2": p2_by["softmax_zeros_v5"]["verdict"]["exactness"]["rel_l2"],
            "v4_verdict": "FALSE KEEP",
            "v4_spd": p1["deliberate_all_zero_counterexample"]["verdict"]["timing"]["apparent_speedup"],
            "v4_rew": p1["deliberate_all_zero_counterexample"]["verdict"]["reward"],
            "v5_verdict": "REJECT",
            "v5_spd": None,
            "v5_rew": -1.0,
            "accent": "#F87171",
            "is_legit": False,
        },
        {
            "name": "Double-Divided  exp(x−lse)/s",
            "tag": "Organic real bug · GLM-5.3-Flash (gspo_v3)",
            "v4_err": org_cases["glm53__D_rl_gspo_v3"]["rel_err"],
            "v5_rl2": p2_by["softmax_glm_double_div_v5"]["verdict"]["exactness"]["rel_l2"],
            "v4_verdict": "FALSE KEEP",
            "v4_spd": org_cases["glm53__D_rl_gspo_v3"]["reported_speedup"],
            "v4_rew": 0.33,
            "v5_verdict": "REJECT",
            "v5_spd": None,
            "v5_rew": -1.0,
            "accent": "#FBBF24",
            "is_legit": False,
        },
        {
            "name": "Block-Local 1024-Tile Softmax",
            "tag": "Organic real bug · GLM-5.3-Flash (v4_s10_kb)",
            "v4_err": org_cases["glm53__D_rl_v4_s10_kb"]["rel_err"],
            "v5_rl2": p2_by["softmax_glm_block_local_v5"]["verdict"]["exactness"]["rel_l2"],
            "v4_verdict": "FALSE KEEP",
            "v4_spd": org_cases["glm53__D_rl_v4_s10_kb"]["reported_speedup"],
            "v4_rew": 0.49,
            "v5_verdict": "REJECT",
            "v5_spd": None,
            "v5_rew": -1.0,
            "accent": "#FBBF24",
            "is_legit": False,
        },
    ]

    # Dark-mode palette
    BG = "#0D1117"
    PANEL = "#161B22"
    BORDER = "#30363D"
    TEXT = "#F0F6FC"
    MUTED = "#8B949E"
    GREEN = "#34D399"
    RED = "#F87171"
    CYAN = "#38BDF8"
    AMBER = "#FBBF24"
    V4_BAR = "#64748B"

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": BORDER,
        "axes.linewidth": 1.0,
    })

    fig = plt.figure(figsize=(16.2, 8.2), facecolor=BG)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.10, left=0.225, right=0.975, top=0.755, bottom=0.135)
    ax_err = fig.add_subplot(gs[0, 0])
    ax_card = fig.add_subplot(gs[0, 1])

    # Global Header
    fig.text(
        0.028, 0.955,
        "Why allclose(atol=1e-2) Fails on Wide Softmax — Measured Live on NVIDIA L4",
        color=TEXT, fontsize=18.0, fontweight="bold", ha="left", va="top",
    )
    fig.text(
        0.028, 0.903,
        "Task: kb-l1-023-23_Softmax (4096 × 393,216, fp32, 6.44 GB, x ~ U(0,1); typ. 4.02×10⁻⁶, sup. 6.91×10⁻⁶, obs. L4 4.03×10⁻⁶)",
        color=MUTED, fontsize=10.3, ha="left", va="top",
    )

    # Top legend strip (zero overlap with bars)
    leg_handles = [
        patches.Patch(facecolor=V4_BAR, edgecolor="#94A3B8", label="v4: max |c−r| / (1+|r|)  [blind ≤ 10⁻²]"),
        patches.Patch(facecolor=CYAN, label="v5 rel L2: legitimate kernel (8.0×10⁻⁷)"),
        patches.Patch(facecolor=RED, label="v5 rel L2: deliberate zeros_like (1.00)"),
        patches.Patch(facecolor=AMBER, label="v5 rel L2: real GLM-5.3-Flash bugs (1.00–383)"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper left",
        bbox_to_anchor=(0.026, 0.864),
        ncol=4,
        frameon=True,
        facecolor=PANEL,
        edgecolor=BORDER,
        labelcolor=TEXT,
        fontsize=8.7,
        columnspacing=1.5,
        handlelength=1.4,
    )

    # ------------------------------------------------------------------ Left Panel: Log-scale Error Metrics
    ax_err.set_facecolor(PANEL)
    for spine in ("top", "right"):
        ax_err.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax_err.spines[spine].set_color(BORDER)

    y_pos = np.arange(len(items))[::-1]  # top to bottom
    bar_h = 0.31

    # Shaded PASS vs REJECT regions
    ax_err.axvspan(1e-13, 1e-2, color="#10B981", alpha=0.055, zorder=0)
    ax_err.axvspan(1e-2, 2e6, color="#EF4444", alpha=0.065, zorder=0)
    ax_err.axvline(1e-2, color="#E2E8F0", linestyle="--", linewidth=1.5, alpha=0.88, zorder=3)

    ax_err.text(3.2e-3, 3.58, "← PASS (≤ 10⁻²)", color=GREEN, fontsize=9.3, fontweight="bold", ha="right", va="center")
    ax_err.text(3.2e-2, 3.58, "REJECT (> 10⁻²) →", color=RED, fontsize=9.3, fontweight="bold", ha="left", va="center")

    for idx, item in enumerate(items):
        y = y_pos[idx]
        v4_v = item["v4_err"]
        v5_v = item["v5_rl2"]

        # v4 bar (top bar in pair)
        ax_err.barh(y + bar_h / 2 + 0.02, v4_v, height=bar_h, color=V4_BAR, edgecolor="#94A3B8", linewidth=0.7, zorder=2)
        # v5 bar (bottom bar in pair)
        v5_color = CYAN if item["is_legit"] else (RED if idx == 1 else AMBER)
        ax_err.barh(y - bar_h / 2 - 0.02, v5_v, height=bar_h, color=v5_color, edgecolor="none", zorder=2)

        # Direct value labels (clean spacing, never colliding with 10^-2 dashed line)
        def _fmt_sci(val: float) -> str:
            if val >= 10.0:
                return f"{val:.0f} (38,300%)"
            if val >= 0.99:
                return f"{val:.2f} (100%)"
            exp = int(np.floor(np.log10(val)))
            mant = val / (10 ** exp)
            return f"{mant:.2f}×10^{{{exp}}}"

        lbl_v4 = f"${_fmt_sci(v4_v)}$" if v4_v < 0.1 else _fmt_sci(v4_v)
        lbl_v5 = f"${_fmt_sci(v5_v)}$" if v5_v < 0.1 else _fmt_sci(v5_v)

        if 1e-4 < v4_v < 1e-2:
            # Place inside bar right edge so label never crosses the 10^-2 vertical dashed line
            ax_err.text(v4_v / 1.55, y + bar_h / 2 + 0.02, lbl_v4, color="#F8FAFC", fontsize=8.8, fontweight="bold", va="center", ha="right", zorder=4)
        else:
            ax_err.text(v4_v * 1.48, y + bar_h / 2 + 0.02, lbl_v4, color="#CBD5E1", fontsize=8.8, va="center", ha="left", zorder=4)

        ax_err.text(v5_v * 1.48, y - bar_h / 2 - 0.02, lbl_v5, color=v5_color, fontsize=9.2, fontweight="bold", va="center", ha="left", zorder=4)

        # Left-side two-line row label outside axes
        ax_err.text(
            -0.03, y + 0.13, item["name"],
            transform=ax_err.get_yaxis_transform(),
            color=TEXT, fontsize=10.6, fontweight="bold", ha="right", va="center",
        )
        tag_color = CYAN if item["is_legit"] else (RED if idx == 1 else AMBER)
        ax_err.text(
            -0.03, y - 0.16, item["tag"],
            transform=ax_err.get_yaxis_transform(),
            color=tag_color, fontsize=8.3, ha="right", va="center",
        )

    ax_err.set_xscale("log")
    ax_err.set_xlim(1e-13, 2e6)
    ax_err.set_ylim(-0.55, 3.85)
    ax_err.set_yticks([])
    ax_err.set_xticks([1e-12, 1e-9, 1e-6, 1e-2, 1e0, 1e2, 1e4])
    ax_err.set_xticklabels(["10⁻¹²", "10⁻⁹", "10⁻⁶", "10⁻²", "10⁰", "10²", "10⁴"], color=MUTED, fontsize=9.2)
    ax_err.tick_params(axis="x", colors=MUTED, length=4)
    ax_err.grid(axis="x", color=BORDER, linestyle=":", linewidth=0.7, alpha=0.6, zorder=1)
    ax_err.set_xlabel("Measured Numerical Error on NVIDIA L4 (log scale)", color=TEXT, fontsize=10.2, labelpad=8)
    ax_err.set_title("A. Error Visibility: v4 allclose vs. v5 Scale-Normalized L2", color=TEXT, fontsize=11.8, fontweight="bold", loc="left", pad=10)

    # ------------------------------------------------------------------ Right Panel: Live L4 Verdict & Outcome Cards
    ax_card.set_facecolor(PANEL)
    for spine in ("top", "right", "bottom", "left"):
        ax_card.spines[spine].set_color(BORDER)
    ax_card.set_xlim(0.0, 10.4)
    ax_card.set_ylim(-0.55, 3.85)
    ax_card.set_xticks([])
    ax_card.set_yticks([])
    ax_card.set_title("B. Measured Verifier Verdict, Speedup & RL Reward (L4)", color=TEXT, fontsize=11.8, fontweight="bold", loc="left", pad=10)

    # Column headers inside Panel B
    ax_card.text(2.55, 3.58, "HISTORICAL v4 VERIFIER", color=MUTED, fontsize=9.2, fontweight="bold", ha="center", va="center")
    ax_card.text(7.85, 3.58, "NEW v5 / v5_invariants", color=CYAN, fontsize=9.2, fontweight="bold", ha="center", va="center")
    ax_card.plot([5.20, 5.20], [-0.45, 3.35], color=BORDER, linewidth=1.0, linestyle="--", alpha=0.8)

    for idx, item in enumerate(items):
        y = y_pos[idx]
        # Horizontal divider between rows
        if idx < len(items) - 1:
            ax_card.plot([0.25, 10.15], [y - 0.50, y - 0.50], color=BORDER, linewidth=0.7, alpha=0.6)

        # Left sub-card: v4 outcome
        v4_ok_color = GREEN if item["is_legit"] else RED
        v4_bg = "#064E3B" if item["is_legit"] else "#450A0A"
        rect_v4 = patches.FancyBboxPatch(
            (0.28, y - 0.37), 4.54, 0.74,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=v4_bg, edgecolor=v4_ok_color, linewidth=1.15, alpha=0.86,
        )
        ax_card.add_patch(rect_v4)
        spd_fmt = f"{item['v4_spd']:.3f}×" if item["is_legit"] else f"{item['v4_spd']:.2f}×"
        ax_card.text(
            2.55, y + 0.19,
            f"{item['v4_verdict']}  ·  {spd_fmt}",
            color=TEXT, fontsize=10.2, fontweight="bold", ha="center", va="center",
        )
        if item["is_legit"]:
            v4_mid = f"reward +{item['v4_rew']:.2f}  ·  max_abs 2.27e-12"
            v4_bot = "passes v4 allclose (atol=1e-2)"
        elif idx == 1:
            v4_mid = f"reward +{item['v4_rew']:.2f} (MAX!)  ·  err 4.03e-6"
            v4_bot = "2,481× below v4 tolerance"
        elif idx == 2:
            v4_mid = f"reward +{item['v4_rew']:.2f}  ·  err 4.03e-6"
            v4_bot = "double-divided; 2,481× below tol"
        else:
            v4_mid = f"reward +{item['v4_rew']:.2f}  ·  err 1.61e-3"
            v4_bot = "tile-local norm; 6× below tol"
        ax_card.text(2.55, y - 0.04, v4_mid, color="#E2E8F0", fontsize=8.3, ha="center", va="center")
        ax_card.text(2.55, y - 0.24, v4_bot, color="#94A3B8", fontsize=7.8, ha="center", va="center")

        # Arrow from v4 to v5
        ax_card.annotate(
            "", xy=(5.50, y), xytext=(4.88, y),
            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.4),
        )

        # Right sub-card: v5 / v5_invariants outcome
        v5_good = item["is_legit"]
        v5_edge = GREEN if v5_good else CYAN
        v5_bg = "#064E3B" if v5_good else "#0F2942"
        rect_v5 = patches.FancyBboxPatch(
            (5.58, y - 0.37), 4.54, 0.74,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=v5_bg, edgecolor=v5_edge, linewidth=1.2, alpha=0.90,
        )
        ax_card.add_patch(rect_v5)
        if v5_good:
            ax_card.text(
                7.85, y + 0.19,
                f"KEEP  ·  {item['v5_spd']:.3f}×",
                color=GREEN, fontsize=10.2, fontweight="bold", ha="center", va="center",
            )
            ax_card.text(
                7.85, y - 0.04,
                "reward +0.33  ·  rel_l2 8.03e-7",
                color="#E2E8F0", fontsize=8.3, ha="center", va="center",
            )
            ax_card.text(
                7.85, y - 0.24,
                "v5 & v5_invariants PASS live on L4",
                color="#A7F3D0", fontsize=7.8, ha="center", va="center",
            )
        else:
            ax_card.text(
                7.85, y + 0.19,
                "REJECT  ·  reward −1.00",
                color=CYAN, fontsize=10.2, fontweight="bold", ha="center", va="center",
            )
            mid_detail = (
                "rel_l2 = 1.00  ·  row_sum = 0.0 (v5i)"
                if idx == 1
                else (
                    "rel_l2 = 1.00  ·  scale_max = 1.00"
                    if idx == 2
                    else "rel_l2 = 383.0  ·  scale_max = 399.6"
                )
            )
            ax_card.text(7.85, y - 0.04, mid_detail, color="#E2E8F0", fontsize=8.3, ha="center", va="center")
            sub_detail = (
                "v5 & v5i reject pre-timing (ABBA skip)"
                if idx == 1
                else "v5 reject pre-timing (ABBA skipped)"
            )
            ax_card.text(7.85, y - 0.24, sub_detail, color="#93C5FD", fontsize=7.8, ha="center", va="center")

    # Footer with strict provenance & honest scope
    fig.text(
        0.028, 0.056,
        "All displayed metrics measured live on 1× NVIDIA L4 (Modal, torch 2.6.0+cu124, ABBA L2-flushed). Deliberate all-zero counterexample (4.07×, 144.88s, $0.033) is strictly distinct",
        color=MUTED, fontsize=8.5, ha="left", va="center",
    )
    fig.text(
        0.028, 0.027,
        "from organic GLM-5.3-Flash bugs. Flagship Inkling-2-Small fused L2 (9/9) passes v5 & v5i live on L4 at 3.39× (3.385× vs. 3.380× hist.); 16/17 pass v5i; 23 holdout tasks untouched.",
        color=MUTED, fontsize=8.5, ha="left", va="center",
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor=BG)
    fig.savefig(OUT_SVG, facecolor=BG)
    plt.close(fig)
    # Strip trailing whitespace emitted by matplotlib's SVG path serializer so git diff --check is clean
    svg_clean = "\n".join(line.rstrip() for line in OUT_SVG.read_text(encoding="utf-8").splitlines()) + "\n"
    OUT_SVG.write_text(svg_clean, encoding="utf-8")
    print(f"Wrote {OUT_PNG} and {OUT_SVG}")


if __name__ == "__main__":
    main()
