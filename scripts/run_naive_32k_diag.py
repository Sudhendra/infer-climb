#!/usr/bin/env python3
"""Diagnostic probe: run 1 turn at max_tokens=32768 on 5 tasks that hit 3/3 16k cutoffs in Arm 1."""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter
from infer_climb.executors.modal_runner import DEFAULT_TIMEOUT_S, ModalKernelExecutor
from infer_climb.loop.runner import HillClimbConfig, OpenAICompatClient, run_hill_climb
from infer_climb.loop.trajectory import TrajectoryLogger

ENV_PATH = Path(os.environ.get("NAIVE_ENV_FILE", str(REPO_ROOT / ".env")))
TARGET_IDS = [
    "kb-l1-040-40_LayerNorm",
    "kb-l1-023-23_Softmax",
    "kb-l1-100-100_HingeLoss",
    "kb-l2-028-28_BMM_InstanceNorm_Sum_ResidualAdd_Multiply",
    "kb-l2-037-37_Matmul_Swish_Sum_GroupNorm",
]


def load_env() -> None:
    if not ENV_PATH.is_file():
        return
    for ln in ENV_PATH.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> None:
    load_env()
    out = REPO_ROOT / "runs" / "naive_n05_flash" / "diag_flash_32k_5tasks.jsonl"
    if out.exists():
        out.unlink()
    llm = OpenAICompatClient(
        base_url="https://api.naive.ai/v1",
        api_key=os.environ.get("NAIVE_API_KEY"),
        model="naive-n0.5-flash",
        timeout=900.0,
    )
    ex = ModalKernelExecutor(gpu="L4", timeout_s=DEFAULT_TIMEOUT_S, use_deployed=True)
    adapter = KernelBenchAdapter(
        jsonl_path=REPO_ROOT / "benchmarks" / "kernelbench_pilot_20.jsonl",
        executor=ex,
        hardware="1x L4 (Modal)",
    )
    tasks = [t for t in adapter.list_tasks() if t.task_id in TARGET_IDS]
    cfg = HillClimbConfig(arm="A_base", max_turns=1, aa_band=0.005, max_tokens=32768, temperature=0.6)
    logger = TrajectoryLogger(out)

    t0 = time.monotonic()
    with ex:
        try:
            with ThreadPoolExecutor(max_workers=5) as pool:
                futs = {pool.submit(run_hill_climb, t, adapter, llm, cfg, logger=logger): t for t in tasks}
                for fut in as_completed(futs):
                    t = futs[fut]
                    res = fut.result()
                    r = res["records"][0]
                    print(
                        f"{t.task_id}: outcome={r.outcome} speedup={r.speedup:.4f}x "
                        f"comp={r.completion_tokens} reason={r.reasoning_tokens} "
                        f"finish={r.finish_reason} wall={r.wall_s:.1f}s reason_msg={r.reason[:100]}",
                        flush=True,
                    )
        finally:
            llm.close()
    print(f"DONE 32k diag in {(time.monotonic()-t0)/60:.2f}m -> {out}", flush=True)


if __name__ == "__main__":
    main()
