"""Build the strictly disjoint KernelBench L1+L2+L3 training/RL task pool.

Downloads ``ScalingIntelligence/KernelBench`` (level_1, level_2, level_3), filters out
all 20 held-out tasks in ``benchmarks/kernelbench_pilot_20.jsonl`` via
``ContaminationFirewall``, classifies each task by op family, and writes:
  - ``benchmarks/kernelbench_train_disjoint.jsonl`` (all 230 disjoint ops)
  - ``benchmarks/kernelbench_train_fast_100.jsonl`` (100 curated LLM/DL-relevant ops
    spanning L1, L2, L3 prioritized for fast Modal L4 STaR rollouts & GRPO RL)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from infer_climb.data.contamination import ContaminationFirewall, REPO_ROOT


def classify_op(name: str, level: int) -> str:
    n = name.lower()
    if level == 3:
        if any(k in n for k in ("attention", "transformer", "gpt", "llama", "deepseek", "mla", "gqa", "mha")):
            return "l3_transformer"
        if any(k in n for k in ("mlp", "swiglu", "glu", "moe", "feedforward", "ffn")):
            return "l3_mlp"
        return "l3_arch"
    if any(k in n for k in ("matmul", "gemm", "bmm", "linear", "matrix_mult")):
        return "matmul_gemm"
    if any(k in n for k in ("norm", "softmax", "logsumexp")):
        return "norm_softmax"
    if "conv" in n:
        return "conv"
    if any(
        k in n
        for k in (
            "relu", "gelu", "swish", "mish", "sigmoid", "tanh", "elu",
            "hard", "silu", "leaky", "loss", "clamp", "div", "mul", "add", "sub", "scale",
        )
    ):
        return "activation_elem"
    if any(k in n for k in ("attention", "pool", "sum", "mean", "max", "min", "cumsum", "scan", "prod", "arg")):
        return "reduction_pool"
    return "other"


def _estimate_heavy(code: str) -> bool:
    """Flag ops likely to exceed 12 GiB VRAM or >60s on a 24 GiB L4 (huge 3D convs / 4096^3)."""
    if "Conv3d" in code or "ConvTranspose3d" in code:
        return True
    # Check huge literal dims like 65536 * 65536
    nums = [int(m) for m in re.findall(r"\b(\d{5,})\b", code)]
    if sum(1 for n in nums if n >= 32768) >= 2:
        return True
    return False


def fetch_disjoint_kernelbench(
    out_all: Path = REPO_ROOT / "benchmarks" / "kernelbench_train_disjoint.jsonl",
    out_fast: Path = REPO_ROOT / "benchmarks" / "kernelbench_train_fast_100.jsonl",
    fast_limit: int = 100,
) -> dict[str, Any]:
    fw = ContaminationFirewall.load_default()
    disjoint: list[dict[str, Any]] = []

    for split in ("level_1", "level_2", "level_3"):
        r = httpx.get(
            "https://datasets-server.huggingface.co/rows",
            params={"dataset": "ScalingIntelligence/KernelBench", "config": "default", "split": split, "offset": 0, "length": 100},
            timeout=30,
        )
        r.raise_for_status()
        for item in r.json()["rows"]:
            row = item["row"]
            lvl, pid = int(row["level"]), int(row["problem_id"])
            name, code = str(row["name"]), str(row["code"])
            if fw.check_kernelbench_task(lvl, pid, name, code) is not None:
                continue
            disjoint.append(
                {
                    "level": lvl,
                    "problem_id": pid,
                    "name": name,
                    "category": classify_op(name, lvl),
                    "heavy_flag": _estimate_heavy(code),
                    "code": code,
                }
            )

    out_all.parent.mkdir(parents=True, exist_ok=True)
    out_all.write_text("".join(json.dumps(r) + "\n" for r in disjoint))

    # Build a balanced, LLM/DL-weighted fast 100 subset for Modal L4 STaR + GRPO RL:
    # Prioritize non-heavy L2 fused ops (50), L1 core ops (30), and L3 blocks (20).
    non_heavy = [r for r in disjoint if not r["heavy_flag"]]
    # Priority ordering: LLM-relevant categories first (matmul/gemm, norm/softmax, activation, reduction, transformer/mlp, conv, other)
    cat_prio = {
        "matmul_gemm": 0,
        "norm_softmax": 1,
        "activation_elem": 2,
        "reduction_pool": 3,
        "l3_transformer": 0,
        "l3_mlp": 1,
        "conv": 4,
        "l3_arch": 2,
        "other": 5,
    }
    selected: list[dict[str, Any]] = []
    quotas = [(2, 50), (1, 30), (3, 20)]
    for lvl, q in quotas:
        pool = [r for r in non_heavy if r["level"] == lvl]
        pool.sort(key=lambda r: (cat_prio.get(r["category"], 9), r["problem_id"]))
        selected.extend(pool[:q])

    # Top up if needed
    seen = {(r["level"], r["problem_id"]) for r in selected}
    for r in non_heavy:
        if len(selected) >= fast_limit:
            break
        if (r["level"], r["problem_id"]) not in seen:
            selected.append(r)
            seen.add((r["level"], r["problem_id"]))

    selected = selected[:fast_limit]
    out_fast.write_text("".join(json.dumps(r) + "\n" for r in selected))

    return {
        "total_disjoint": len(disjoint),
        "fast_subset": len(selected),
        "by_level_all": dict(Counter(r["level"] for r in disjoint)),
        "by_level_fast": dict(Counter(r["level"] for r in selected)),
        "by_category_fast": dict(Counter(r["category"] for r in selected)),
        "out_all": str(out_all),
        "out_fast": str(out_fast),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build strictly disjoint KernelBench training split")
    parser.add_argument("--fast-limit", type=int, default=100)
    args = parser.parse_args()
    summary = fetch_disjoint_kernelbench(fast_limit=args.fast_limit)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
