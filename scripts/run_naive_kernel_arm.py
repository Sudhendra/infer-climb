#!/usr/bin/env python3
"""Run a single Naive AI kernel arm on the 20-op Modal L4 KernelBench pilot (strict v4 parity)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from infer_climb.benchmarks.base import TaskSpec
from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter
from infer_climb.executors.modal_runner import DEFAULT_TIMEOUT_S, ModalKernelExecutor
from infer_climb.loop.naive_ultrafast import NaiveUltrafastClient
from infer_climb.loop.runner import HillClimbConfig, OpenAICompatClient, run_hill_climb
from infer_climb.loop.trajectory import TrajectoryLogger
from infer_climb.tools.lxe_kb import LxeKnowledgeBase

ENV_PATH = Path(os.environ.get("NAIVE_ENV_FILE", str(REPO_ROOT / ".env")))
DEFAULT_DATA = REPO_ROOT / "benchmarks" / "kernelbench_pilot_20.jsonl"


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, required=True, help="naive-n0.5-flash | naive-n0.5-lite | naive-ultrafast")
    parser.add_argument("--arm", type=str, default="A_base", help="A_base | B_lxe_method")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--cached-context", type=Path, default=None)
    parser.add_argument("--use-lxe-kb", action="store_true")
    parser.add_argument("--lxe-repo", type=str, default=os.environ.get("LXE_REPO"))
    parser.add_argument("--gpu", type=str, default="L4")
    parser.add_argument("--deployed", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--aa-band", type=float, default=0.005)
    parser.add_argument("--task-id", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    load_naive_env()
    if args.model in ("naive-ultrafast", "naive-rt") or args.model.startswith("naive-ultrafast"):
        llm: Any = NaiveUltrafastClient(
            model="naive-n0.5",
            api_key=os.environ.get("NAIVE_ULTRAFAST_API_KEY"),
            max_concurrency=2,
        )
    else:
        llm = OpenAICompatClient(
            base_url="https://api.naive.ai/v1",
            api_key=os.environ.get("NAIVE_API_KEY"),
            model=args.model,
            timeout=900.0,
        )

    kb = LxeKnowledgeBase(local_repo=args.lxe_repo) if args.use_lxe_kb else None
    ex = ModalKernelExecutor(gpu=args.gpu, timeout_s=DEFAULT_TIMEOUT_S, use_deployed=args.deployed)
    adapter = KernelBenchAdapter(jsonl_path=args.data, executor=ex, hardware=f"1x {args.gpu.upper()} (Modal)")
    tasks = [t for t in adapter.list_tasks() if args.task_id is None or t.task_id == args.task_id]
    if args.limit is not None:
        tasks = tasks[: args.limit]

    if args.resume and args.out.exists():
        done_counts: Counter[str] = Counter()
        for ln in args.out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_counts[json.loads(ln)["task_id"]] += 1
                except Exception:
                    pass
        completed = {tid for tid, cnt in done_counts.items() if cnt >= args.max_turns}
        if any(0 < cnt < args.max_turns for cnt in done_counts.values()):
            kept_lines = [
                ln for ln in args.out.read_text(encoding="utf-8").splitlines()
                if ln.strip() and json.loads(ln).get("task_id") in completed
            ]
            args.out.write_text("".join(ln + "\n" for ln in kept_lines), encoding="utf-8")
        tasks = [t for t in tasks if t.task_id not in completed]
        print(f"resume: skipping {len(completed)} completed tasks, running {len(tasks)} remaining", flush=True)

    cfg = HillClimbConfig(
        arm=args.arm,  # type: ignore[arg-type]
        max_turns=args.max_turns,
        aa_band=args.aa_band,
        use_lxe_kb=args.use_lxe_kb,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        cached_context_path=str(args.cached_context) if args.cached_context else None,
    )
    logger = TrajectoryLogger(args.out)

    def _run_one(idx: int, task: TaskSpec) -> dict[str, Any]:
        if idx > 0 and args.cached_context is not None:
            # Let worker 0 warm the 105K prefix cache before workers 1..N send requests.
            time.sleep(15.0)
        res = run_hill_climb(task, adapter, llm, cfg, kb=kb, logger=logger)
        s = res["summary"]
        print(
            f"{task.task_id} arm={args.arm} speedup={res['best_speedup']:.4f}x kept={res['kept_turns']}/{args.max_turns} "
            f"tokens={res['total_tokens']} cached={s['cached_tokens']} reason={s['reasoning_tokens']} "
            f"invalid={s['outcomes'].get('invalid', 0)} errors={s['outcomes'].get('error', 0)} "
            f"truncated={s['truncated_turns']} wall={s['wall_s']:.1f}s",
            flush=True,
        )
        return res

    t_start = time.monotonic()
    with ex:
        try:
            if args.workers <= 1 or len(tasks) <= 1:
                for i, t in enumerate(tasks):
                    _run_one(i, t)
            else:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futs = [pool.submit(_run_one, i, t) for i, t in enumerate(tasks)]
                    for fut in as_completed(futs):
                        fut.result()
        finally:
            if isinstance(llm, NaiveUltrafastClient) and llm.timings_history:
                timings_path = args.out.with_suffix(".ultrafast_timings.json")
                timings_path.write_text(json.dumps(llm.timings_history, indent=2) + "\n", encoding="utf-8")
            llm.close()
    print(f"DONE {args.out} in {(time.monotonic() - t_start)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
