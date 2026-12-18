#!/usr/bin/env python3
"""Run 3x-repeat unseen Hopper sm_90a triage suite on Naive-N0.5-Flash (3 arms).

Arms (exact infer-climb v4 parity: 30 cases x 3 repeats = 90 calls/arm, temp=0.0, 16k max_tokens):
  1. triage_A_base       : bare naive-n0.5-flash (no method, no KB)
  2. triage_B_cached100k : naive-n0.5-flash + B_method + leak-free ~105k cached GPU notes
  3. triage_B_clean_lxe  : naive-n0.5-flash + B_method + top-3 clean local lxe RAG search
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from infer_climb.benchmarks.trap_eval import compare_arms, load_trap_suite, run_trap_eval
from infer_climb.loop.runner import OpenAICompatClient
from infer_climb.tools.lxe_kb import LxeKnowledgeBase

ENV_PATH = Path(os.environ.get("NAIVE_ENV_FILE", str(REPO_ROOT / ".env")))
LXE_REPO = os.environ.get("LXE_REPO")
TRAP_SUITE = REPO_ROOT / "traps" / "okc_trap_suite_v1.jsonl"
CACHED_CTX_PATH = REPO_ROOT / "runs" / "naive_n05_flash" / "cached_gpu_notes_105k.md"
OUT_DIR = REPO_ROOT / "runs" / "naive_n05_flash"


def load_naive_env() -> None:
    if not ENV_PATH.is_file():
        return
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> None:
    load_naive_env()
    api_key = os.environ.get("NAIVE_API_KEY")
    if not api_key:
        raise SystemExit("NAIVE_API_KEY not found in environment or .env")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = load_trap_suite(TRAP_SUITE)
    cached_ctx = CACHED_CTX_PATH.read_text(encoding="utf-8").strip()
    kb = LxeKnowledgeBase(local_repo=LXE_REPO)

    llm = OpenAICompatClient(
        base_url="https://api.naive.ai/v1",
        api_key=api_key,
        model="naive-n0.5-flash",
        timeout=600.0,
    )
    try:
        # 1. Quick 2-call cache sanity check on the 105k handbook (max_tokens=32, tiny cost)
        print("=== Cache sanity check (2 calls on 105k pack) ===", flush=True)
        c1 = llm.chat(
            [{"role": "system", "content": cached_ctx}, {"role": "user", "content": "Reply OK."}],
            temperature=0.0,
            max_tokens=32,
        )
        c2 = llm.chat(
            [{"role": "system", "content": cached_ctx}, {"role": "user", "content": "Reply YES."}],
            temperature=0.0,
            max_tokens=32,
        )
        hit_pct = (100.0 * c2.cached_tokens / max(c2.prompt_tokens, 1))
        print(
            f"  Call 1: prompt={c1.prompt_tokens:,} cached={c1.cached_tokens:,} wall={c1.wall_s:.2f}s | "
            f"Call 2: prompt={c2.prompt_tokens:,} cached={c2.cached_tokens:,} ({hit_pct:.1f}%) wall={c2.wall_s:.2f}s",
            flush=True,
        )

        reports = {}
        arm_specs = [
            ("triage_A_base", "A_base", None, None),
            ("triage_B_cached100k", "B_method_only", None, cached_ctx),
            ("triage_B_clean_lxe", "B_method_plus_clean_lxe", kb, None),
        ]
        for stem, arm_name, arm_kb, arm_ctx in arm_specs:
            out_json = OUT_DIR / f"{stem}.json"
            out_cases = OUT_DIR / f"{stem}.cases.jsonl"
            if out_cases.exists():
                out_cases.unlink()
            print(f"\n=== Running {stem} (arm={arm_name}, repeats=3, workers=6) ===", flush=True)
            t0 = time.monotonic()
            rep = run_trap_eval(
                cases,
                llm,
                arm_name,
                kb=arm_kb,
                max_tokens=16384,
                temperature=0.0,
                seed=42,
                repeats=3,
                max_workers=6,
                cases_out=out_cases,
                cached_context=arm_ctx,
            )
            elapsed = time.monotonic() - t0
            out_json.write_text(rep.model_dump_json(indent=2) + "\n", encoding="utf-8")
            reports[stem] = rep
            cache_rate = 100.0 * rep.cached_tokens / max(rep.prompt_tokens, 1)
            reason_rate = 100.0 * rep.reasoning_tokens / max(rep.completion_tokens, 1)
            est_cost = (
                (rep.prompt_tokens - rep.cached_tokens) * 0.10
                + rep.cached_tokens * 0.01
                + rep.completion_tokens * 0.40
            ) / 1e6
            print(
                f"  DONE {stem} in {elapsed/60:.1f}m | majority_acc={rep.accuracy:.4f} "
                f"mean={rep.accuracy_mean:.4f}+-{rep.accuracy_std:.4f} agree={rep.inter_run_agreement:.4f} "
                f"macro_f1={rep.macro_f1:.4f} truncated={rep.truncated} errors={rep.llm_errors} "
                f"prompt={rep.prompt_tokens:,} cached={rep.cached_tokens:,} ({cache_rate:.1f}%) "
                f"comp={rep.completion_tokens:,} reason={reason_rate:.1f}% est_cost=${est_cost:.4f}",
                flush=True,
            )
            print(f"  per_track={rep.per_track_accuracy}", flush=True)

        cmp_cached = compare_arms(reports["triage_A_base"], reports["triage_B_cached100k"])
        cmp_rag = compare_arms(reports["triage_A_base"], reports["triage_B_clean_lxe"])
        (OUT_DIR / "triage_comparisons.json").write_text(
            json.dumps(
                {
                    "A_base_vs_B_cached100k": cmp_cached.model_dump(),
                    "A_base_vs_B_clean_lxe": cmp_rag.model_dump(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("\n=== Paired McNemar Comparisons ===", flush=True)
        print(
            f"  A_base -> B_cached100k: {cmp_cached.accuracy_a:.3f} -> {cmp_cached.accuracy_b:.3f} "
            f"(delta={cmp_cached.delta:+.3f}, +flips={cmp_cached.ids_01}, -flips={cmp_cached.ids_10}, p={cmp_cached.mcnemar_p:.4f})",
            flush=True,
        )
        print(
            f"  A_base -> B_clean_lxe : {cmp_rag.accuracy_a:.3f} -> {cmp_rag.accuracy_b:.3f} "
            f"(delta={cmp_rag.delta:+.3f}, +flips={cmp_rag.ids_01}, -flips={cmp_rag.ids_10}, p={cmp_rag.mcnemar_p:.4f})",
            flush=True,
        )
    finally:
        llm.close()


if __name__ == "__main__":
    main()
