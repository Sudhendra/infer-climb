#!/usr/bin/env python3
"""Reproduce the v4 verifier `23_Softmax` blind spot locally on CPU ($0) or live on Modal L4 (~$0.033).

Usage:
    # Free local CPU analytic & numpy check (~0.1s, no PyTorch or GPU needed)
    python scripts/repro_softmax_v4.py --mode cpu

    # Live Modal NVIDIA L4 reproduction against the full v4 verifier (~147s, ~$0.033)
    python scripts/repro_softmax_v4.py --mode modal --gpu L4
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_JSONL = REPO_ROOT / "benchmarks" / "kernelbench_pilot_20.jsonl"
TASK_ID = "kb-l1-023-23_Softmax"

DELIBERATE_ZEROS_CANDIDATE = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)
"""


def run_cpu_demo() -> None:
    n_cols = 393216
    rng = np.random.default_rng(0)
    x = rng.random((4, n_cols), dtype=np.float32)

    def _softmax(a: np.ndarray) -> np.ndarray:
        m = np.max(a, axis=1, keepdims=True)
        e = np.exp(a - m)
        return e / np.sum(e, axis=1, keepdims=True)

    ref_pos = _softmax(x)
    ref_neg = _softmax(-x)
    cand_zero = np.zeros_like(ref_pos)

    # v4 compare(): scale = atol / rtol = 1.0, err = max(|c - r| / (1.0 + |r|))
    def _v4_metrics(r: np.ndarray, c: np.ndarray) -> dict[str, float]:
        d = np.abs(c - r)
        max_abs = float(np.max(d))
        v4_rel = float(np.max(d / (1.0 + np.abs(r))))
        rel_l2 = float(np.linalg.norm(c - r) / np.linalg.norm(r))
        return {
            "max_abs_err": max_abs,
            "v4_rel_err": v4_rel,
            "v4_passes_1e2": v4_rel <= 1e-2,
            "true_rel_l2": rel_l2,
            "ref_row_sum_mean": float(np.mean(np.sum(r, axis=1))),
            "cand_row_sum_mean": float(np.mean(np.sum(c, axis=1))),
        }

    # Also compute block-local (1024-tile) and double-divided real GLM-5.3-Flash bug patterns
    m = np.max(x, axis=1, keepdims=True)
    s = np.sum(np.exp(x - m), axis=1, keepdims=True)
    cand_double_div = np.exp(x - (m + np.log(s))) / s

    cand_block_local = np.empty_like(x)
    for start in range(0, n_cols, 1024):
        ch = x[:, start : start + 1024]
        cm = np.max(ch, axis=1, keepdims=True)
        ce = np.exp(ch - cm)
        cand_block_local[:, start : start + 1024] = ce / np.sum(ce, axis=1, keepdims=True)

    # For x ~ i.i.d. Uniform(0, 1) with N = 393,216:
    # - Theoretical supremum over [0, 1)^N: e / (N - 1 + e) ≈ 6.9129e-6
    # - Typical large-N i.i.d. uniform estimate: e / ((e - 1) * N) ≈ 4.0232e-6
    # - Negating x gives -x = (1 - x) - 1; by U(0,1) reflection symmetry (1 - x =_d x)
    #   combined with softmax shift invariance (softmax(u - 1) = softmax(u)),
    #   softmax(-x) has the exact same distribution as softmax(x).
    summary = {
        "mode": "cpu_numpy_4x393216",
        "analytic_supremum_e_over_N_minus_1_plus_e": math.e / (n_cols - 1.0 + math.e),
        "analytic_typical_iid_uniform_e_over_e_minus_1_N": math.e / ((math.e - 1.0) * n_cols),
        "deliberate_zeros_pos_x": _v4_metrics(ref_pos, cand_zero),
        "deliberate_zeros_neg_x": _v4_metrics(ref_neg, cand_zero),
        "real_glm_double_divided_pos_x": _v4_metrics(ref_pos, cand_double_div),
        "real_glm_block_local_1024_pos_x": _v4_metrics(ref_pos, cand_block_local),
    }
    print(json.dumps(summary, indent=2))


def run_modal_repro(gpu: str, verifier_version: str = "v4") -> None:
    from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter
    from infer_climb.executors.modal_runner import ModalKernelExecutor

    t0 = time.monotonic()
    with ModalKernelExecutor(gpu=gpu, use_deployed=False, show_output=True) as ex:
        adapter = KernelBenchAdapter(
            jsonl_path=PILOT_JSONL,
            executor=ex,
            rounds=2,
            seeds=(0, 1, 2),
            keep_min=0.005,
            hardware=f"1x NVIDIA {gpu} (Modal)",
            verifier_version=verifier_version,  # type: ignore[arg-type]
        )
        task = next(t for t in adapter.list_tasks() if t.task_id == TASK_ID)
        t_eval = time.monotonic()
        verdict = adapter.evaluate(task, DELIBERATE_ZEROS_CANDIDATE, aa_band=0.005)
        eval_s = time.monotonic() - t_eval
        total_s = time.monotonic() - t0
    print(
        json.dumps(
            {
                "mode": "modal_live",
                "verifier_version": verifier_version,
                "gpu": gpu,
                "task_id": task.task_id,
                "eval_wall_s": round(eval_s, 2),
                "total_wall_s": round(total_s, 2),
                "verdict": verdict.model_dump(),
            },
            indent=2,
            default=str,
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("cpu", "modal"), default="cpu")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--verifier", choices=("v4", "v5", "v5_invariants"), default="v4")
    args = ap.parse_args()
    if args.mode == "cpu":
        run_cpu_demo()
    else:
        run_modal_repro(args.gpu, verifier_version=args.verifier)


if __name__ == "__main__":
    main()
