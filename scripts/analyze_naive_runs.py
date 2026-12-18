#!/usr/bin/env python3
"""Compile complete verified scoreboard JSON and audit all Naive AI v4 kernel & triage runs."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = REPO_ROOT / "runs" / "naive_n05_flash"
OUTLIER = "kb-l2-014-14_Gemm_Divide_Sum_Scaling"

ARM_SPECS = [
    {
        "id": "naive_ultrafast__A_base_16k",
        "label": "NaiveRT Ultrafast (A_base, non-thinking)",
        "short": "Ultrafast\n(non-thinking)",
        "file": "naive_ultrafast_A_base_v4.jsonl",
        "max_tokens": 16384,
        "wall_min": 22.02,
        "free_tier": True,
    },
    {
        "id": "naive_flash__A_base_16k",
        "label": "Naive-N0.5-Flash (A_base, 16k parity)",
        "short": "Flash Bare\n(16k)",
        "file": "naive_flash_A_base_v4.jsonl",
        "max_tokens": 16384,
        "wall_min": 46.80,
        "free_tier": False,
    },
    {
        "id": "naive_flash__B_cached130k_16k",
        "label": "Naive-N0.5-Flash + 130K Cached Notes (B, 16k parity)",
        "short": "Flash +130K\n(16k, 97% cache)",
        "file": "naive_flash_B_cached130k_v4.jsonl",
        "max_tokens": 16384,
        "wall_min": 41.89,
        "free_tier": False,
    },
    {
        "id": "naive_hybrid__H_flash_ultrafast_16k",
        "label": "Hybrid (Flash-130K + Ultrafast Rescue, 16k parity)",
        "short": "Hybrid Rescue\n(Flash+UF, 16k)",
        "file": "naive_H_hybrid_v4.jsonl",
        "max_tokens": 16384,
        "wall_min": 37.25,
        "free_tier": False,
    },
    {
        "id": "naive_flash__A_base_32k",
        "label": "Naive-N0.5-Flash (A_base, 32k budget ablation)",
        "short": "Flash Bare\n(32k ablation)",
        "file": "naive_flash_A_base_32k_v4.jsonl",
        "max_tokens": 32768,
        "wall_min": 62.61,
        "free_tier": False,
    },
]


def gm(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else 1.0


def summarize_arm(spec: dict[str, Any]) -> dict[str, Any]:
    path = RUN_DIR / spec["file"]
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 60, f"Expected 60 rows in {path}, got {len(rows)}"

    by_task: dict[str, float] = defaultdict(lambda: 1.0)
    for r in rows:
        tid = r["task_id"]
        by_task.setdefault(tid, 1.0)
        if r.get("kept") and r.get("median_gain") is not None:
            by_task[tid] *= 1.0 + max(0.0, float(r["median_gain"]))
    per_task = dict(sorted(by_task.items()))
    all_v = list(per_task.values())
    no14 = [v for k, v in per_task.items() if k != OUTLIER]
    l1 = [v for k, v in per_task.items() if k.startswith("kb-l1-")]
    l2 = [v for k, v in per_task.items() if k.startswith("kb-l2-") and k != OUTLIER]

    pt = sum(int(r.get("prompt_tokens") or 0) for r in rows)
    ct = sum(int(r.get("completion_tokens") or 0) for r in rows)
    rt = sum(int(r.get("reasoning_tokens") or 0) for r in rows)
    cached = sum(int(r.get("cached_tokens") or 0) for r in rows)
    std_cost = 0.0 if spec["free_tier"] else ((pt - cached) * 0.10 + cached * 0.01 + ct * 0.40) / 1e6

    extra: dict[str, Any] = {}
    if spec["id"] == "naive_hybrid__H_flash_ultrafast_16k":
        mp = RUN_DIR / "naive_H_hybrid_v4.hybrid_meta.jsonl"
        mrows = [json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        f_pt = sum(m["flash_prompt_tokens"] for m in mrows)
        f_ct = sum(m["flash_completion_tokens"] for m in mrows)
        f_cache = sum(m["flash_cached_tokens"] for m in mrows)
        uf_pt = sum(m["uf_prompt_tokens"] for m in mrows)
        uf_ct = sum(m["uf_completion_tokens"] for m in mrows)
        std_cost = ((f_pt - f_cache) * 0.10 + f_cache * 0.01 + f_ct * 0.40) / 1e6
        rescued = [m for m in mrows if m.get("cutoff_rescued")]
        rescued_kept = [m for m in rescued if m.get("kept")]
        extra = {
            "flash_prompt_tokens": f_pt,
            "flash_cached_tokens": f_cache,
            "flash_cache_hit_pct": round(100.0 * f_cache / max(f_pt, 1), 1),
            "flash_completion_tokens": f_ct,
            "uf_prompt_tokens": uf_pt,
            "uf_completion_tokens": uf_ct,
            "cutoff_rescued_count": len(rescued),
            "cutoff_rescued_kept_count": len(rescued_kept),
            "cpu_lint_repaired_count": sum(1 for m in mrows if m.get("cpu_lint_repaired")),
            "sum_flash_s": round(sum(m["flash_s"] for m in mrows), 1),
            "sum_uf_s": round(sum(m["uf_s"] for m in mrows), 1),
            "sum_gpu_s": round(sum(m["gpu_s"] for m in mrows), 1),
        }
    elif spec["id"] == "naive_ultrafast__A_base_16k":
        tp = path.with_suffix(".ultrafast_timings.json")
        tlist = json.loads(tp.read_text(encoding="utf-8"))
        dev_tps = sorted(x["timings"]["decode_tok_s_device"] for x in tlist if x.get("timings", {}).get("decode_tok_s_device"))
        tpr = [x["timings"]["segments"]["total"]["tokens_per_round"] for x in tlist if x.get("timings", {}).get("segments")]
        walls = [x["wall_s"] for x in tlist]
        extra = {
            "uf_calls": len(tlist),
            "median_dev_tok_s": round(dev_tps[len(dev_tps) // 2], 1),
            "mean_dev_tok_s": round(sum(dev_tps) / len(dev_tps), 1),
            "mean_tokens_per_round": round(sum(tpr) / len(tpr), 2),
            "mean_llm_wall_s": round(sum(walls) / len(walls), 2),
            "total_llm_s": round(sum(walls), 1),
        }

    return {
        **spec,
        "gm_no14": round(gm(no14), 4),
        "gm_all": round(gm(all_v), 4),
        "l1_gm": round(gm(l1), 4),
        "l2_gm_no14": round(gm(l2), 4),
        "wins": sum(1 for v in all_v if v > 1.0),
        "ge_1p5": sum(1 for v in all_v if v >= 1.5),
        "ge_2p0": sum(1 for v in all_v if v >= 2.0),
        "ge_3p0": sum(1 for v in all_v if v >= 3.0),
        "kept": sum(1 for r in rows if r.get("kept")),
        "invalid_turns": sum(1 for r in rows if r.get("outcome") == "invalid"),
        "error_turns": sum(1 for r in rows if r.get("outcome") == "error"),
        "reject_turns": sum(1 for r in rows if r.get("outcome") == "reject"),
        "truncated": sum(1 for r in rows if r.get("finish_reason") == "length"),
        "truncated_pct": round(100.0 * sum(1 for r in rows if r.get("finish_reason") == "length") / len(rows), 1),
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "cache_hit_pct": round(100.0 * cached / max(pt, 1), 1),
        "completion_tokens": ct,
        "reasoning_tokens": rt,
        "reasoning_pct": round(100.0 * rt / max(ct, 1), 1),
        "est_cost_usd": round(std_cost, 4),
        "per_task": per_task,
        "extra": extra,
    }


def main() -> None:
    arms = [summarize_arm(s) for s in ARM_SPECS]

    triage: dict[str, Any] = {}
    for stem in ("triage_A_base", "triage_B_cached100k", "triage_B_clean_lxe"):
        d = json.loads((RUN_DIR / f"{stem}.json").read_text(encoding="utf-8"))
        pt, ct, cached, rt = d["prompt_tokens"], d["completion_tokens"], d["cached_tokens"], d["reasoning_tokens"]
        cost = ((pt - cached) * 0.10 + cached * 0.01 + ct * 0.40) / 1e6
        triage[stem] = {
            "arm": d["arm"],
            "majority_acc": round(d["accuracy"], 4),
            "mean_acc": round(d["accuracy_mean"], 4),
            "std_acc": round(d["accuracy_std"], 4),
            "agreement": round(d["inter_run_agreement"], 4),
            "macro_f1": round(d["macro_f1"], 4),
            "truncated": d["truncated"],
            "llm_errors": d["llm_errors"],
            "per_track_accuracy": d["per_track_accuracy"],
            "prompt_tokens": pt,
            "cached_tokens": cached,
            "cache_hit_pct": round(100.0 * cached / max(pt, 1), 1),
            "completion_tokens": ct,
            "reasoning_tokens": rt,
            "reasoning_pct": round(100.0 * rt / max(ct, 1), 1),
            "est_cost_usd": round(cost, 4),
        }

    diag_rows = [
        json.loads(ln)
        for ln in (RUN_DIR / "diag_flash_32k_5tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    diag = [
        {
            "task_id": r["task_id"],
            "outcome": r["outcome"],
            "speedup": round(r["speedup"], 4),
            "completion_tokens": r["completion_tokens"],
            "reasoning_tokens": r["reasoning_tokens"],
            "finish_reason": r["finish_reason"],
            "wall_s": round(r["wall_s"], 1),
        }
        for r in diag_rows
    ]

    payload = {
        "schema_version": "naive_n05_flash_infer_climb_v4",
        "kernel_arms": arms,
        "triage_arms": triage,
        "triage_comparisons": json.loads((RUN_DIR / "triage_comparisons.json").read_text(encoding="utf-8")),
        "diag_32k_5tasks": diag,
    }
    out_json = RUN_DIR / "naive_scoreboard_v4.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("=== COMPLETE 5-ARM LIVE-GPU MODAL L4 SCOREBOARD ===")
    for a in arms:
        print(
            f"{a['id']:36s} | 19-op={a['gm_no14']:.4f}x | all20={a['gm_all']:.4f}x | "
            f"L1={a['l1_gm']:.4f}x | L2={a['l2_gm_no14']:.4f}x | wins={a['wins']:2d}/20 | "
            f">=2x={a['ge_2p0']} | kept={a['kept']:2d}/60 | trunc={a['truncated']:2d}/60 ({a['truncated_pct']:4.1f}%) | "
            f"cache={a['cache_hit_pct']:4.1f}% | cost=${a['est_cost_usd']:.3f} | wall={a['wall_min']:.1f}m"
        )

    print("\n=== AUDIT KEPT WINS IN 32K ABLATION (>=1.15x) ===")
    rows32 = [json.loads(ln) for ln in (RUN_DIR / "naive_flash_A_base_32k_v4.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in rows32:
        if r.get("kept") and float(r.get("speedup", 1.0)) >= 1.15:
            ex = (r.get("verdict") or {}).get("exactness") or {}
            mem = (r.get("verdict") or {}).get("memory") or {}
            hyp = (r.get("hypothesis") or "").replace("\n", " ")[:115]
            print(f"  {r['task_id']} T{r['turn']}: {r['speedup']:.4f}x | rel_err={ex.get('rel_err')} | mem={mem.get('status')} | {hyp}")
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
