#!/usr/bin/env python3
"""Run Arm 3 (Hybrid Naive-N0.5-Flash + NaiveRT Ultrafast) on infer-climb v4 KernelBench pilot.

Strict parity with infer-climb v4:
- Exact same 20 tasks (benchmarks/kernelbench_pilot_20.jsonl)
- Exact same 3 verified GPU evaluations per task (Modal 1x NVIDIA L4, strict v4 6-gate verifier)
- Exact same aa_band=0.005 and 16k max_tokens ceiling

Hybrid 3-turn schedule (3 GPU evals/task total):
  Turn 1 (Ultrafast Fast-First, ~2s):
    NaiveRT Ultrafast drafts an immediate kernel candidate. Before spending a GPU call, we check
    local CPU parse + ast.parse + ModelNew presence + infer-climb capture_lint; if broken on CPU,
    Ultrafast gets up to 1 instant (~2s) syntax/lint repair pass (0 extra GPU evals). Evaluated on
    Modal L4 -> yields real verified speedup or exact GPU traceback.
  Turn 2 (Standard Naive-N0.5-Flash + 105K Cached GPU Notes + Ultrafast Cutoff Rescue):
    Standard Flash reasons deeply over Turn 1's live GPU telemetry + 105K cached leak-free GPU
    field notes (99%+ prefix cache hit). If Flash hits the 16k overthinking cutoff (0 text tokens)
    or fails local CPU syntax/lint, Ultrafast receives the tail of Flash's reasoning trace and
    materializes the planned ModelNew kernel in ~2s! Evaluated on Modal L4.
  Turn 3 (Ultrafast Targeted Refinement / Fix, ~2s):
    Ultrafast sees the full Turn 1-2 verified history (including Flash's Turn 2 hypothesis/result)
    and performs one targeted refinement or bugfix (with up to 1 CPU syntax/lint repair pass).
    Evaluated on Modal L4.

Outputs:
  - Standard 60-row TurnRecord JSONL (100% compatible with infer-climb scoreboard/plots)
  - Sidecar telemetry JSONL (<out>.hybrid_meta.jsonl) logging per-turn Flash vs Ultrafast timings,
    cutoff_rescued, cpu_lint_repaired, and NaiveRT device_tok_s / tokens_per_round.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import threading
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
from infer_climb.loop.method_prompt import (
    PatchApplyError,
    apply_patch,
    build_system_prompt,
    format_turn_state,
    parse_llm_response,
)
from infer_climb.loop.naive_ultrafast import NaiveUltrafastClient
from infer_climb.loop.runner import (
    INVALID_REWARD,
    LLMResponse,
    OpenAICompatClient,
    _diff_text,
    _outcome,
)
from infer_climb.loop.trajectory import TrajectoryLogger, TurnRecord, to_jsonable
from infer_climb.verifier.reward import INFRA_ERROR_REWARD

DEFAULT_DATA = REPO_ROOT / "benchmarks" / "kernelbench_pilot_20.jsonl"
DEFAULT_CACHED_CTX = REPO_ROOT / "runs" / "naive_n05_flash" / "cached_gpu_notes_105k.md"
DEFAULT_OUT = REPO_ROOT / "runs" / "naive_n05_flash" / "naive_H_hybrid_v4.jsonl"
ENV_PATH = Path(os.environ.get("NAIVE_ENV_FILE", str(REPO_ROOT / ".env")))


def _load_naive_env() -> None:
    if not ENV_PATH.is_file():
        return
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _check_cpu_candidate(task: TaskSpec, adapter: KernelBenchAdapter, best_code: str, text: str, require_bound: bool) -> tuple[Any, str | None, str | None]:
    """Parse candidate and run zero-GPU CPU checks (syntax, ModelNew class, capture_lint)."""
    proposal = parse_llm_response(text, require_bound=require_bound)
    if proposal.errors or not proposal.has_candidate:
        return proposal, None, "; ".join(proposal.errors) or "no candidate submitted"
    try:
        if proposal.patch is not None:
            candidate = apply_patch(best_code, proposal.patch)
        else:
            candidate = proposal.code
            assert candidate is not None
    except PatchApplyError as exc:
        return proposal, None, f"patch did not apply: {exc}"
    try:
        tree = ast.parse(candidate)
    except SyntaxError as exc:
        return proposal, candidate, f"Python SyntaxError at line {exc.lineno}: {exc.msg}"
    has_model = any(isinstance(n, ast.ClassDef) and n.name in ("ModelNew", "Model") for n in tree.body)
    if not has_model:
        return proposal, candidate, "candidate must define class ModelNew (or Model)"
    lint = adapter.lint_only(task, candidate)
    if not lint.passed:
        rules = ", ".join(sorted({f.rule for f in lint.findings if f.severity == "fail"}))
        return proposal, candidate, f"capture lint failed: {rules}"
    return proposal, candidate, None


def _ultrafast_repair(
    uf: NaiveUltrafastClient,
    system: str,
    task: TaskSpec,
    best_code: str,
    broken_reply: str,
    cpu_error: str,
    max_tokens: int,
) -> LLMResponse:
    prompt = (
        f"Your previous draft for `{task.task_id}` failed local static validation:\n"
        f"Error: {cpu_error}\n\n"
        f"Current incumbent implementation:\n```python\n{best_code.rstrip()}\n```\n\n"
        f"Your broken draft (truncated to 6000 chars):\n```\n{broken_reply[:6000]}\n```\n\n"
        "Fix the error and return a clean, complete, valid replacement in the exact required format "
        "(<hypothesis>...</hypothesis> and <code>...</code>). Do NOT use .item(), .cpu(), torch.tensor() "
        "from Python lists, or output caching."
    )
    return uf.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}], max_tokens=max_tokens)


def _ultrafast_rescue_from_reasoning(
    uf: NaiveUltrafastClient,
    system: str,
    task: TaskSpec,
    best_code: str,
    reasoning_content: str,
    flash_error: str,
    max_tokens: int,
) -> LLMResponse:
    tail = reasoning_content[-6500:] if reasoning_content else ""
    prompt = (
        f"A deeper reasoning model planned an optimization for `{task.task_id}` on 1x NVIDIA L4 (Ada, sm_89) "
        f"but ran out of output budget ({flash_error}) before emitting the final code.\n\n"
        f"Current incumbent implementation:\n```python\n{best_code.rstrip()}\n```\n\n"
        f"End of the planner's reasoning trace:\n```\n{tail}\n```\n\n"
        "Implement the concrete optimization from the plan above as a complete, runnable, exact `ModelNew` "
        "PyTorch/Triton/CUDA module. Keep all shapes, dtypes, and signatures identical to `Model`. "
        "Avoid any CUDA-graph/capture-lint violations (.item(), .cpu(), torch.tensor() from host list, "
        "caching outputs). Reply strictly with:\n"
        "<hypothesis>...</hypothesis>\n<bound>...</bound>\n<code>\n...\n</code>"
    )
    return uf.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}], max_tokens=max_tokens)


def run_hybrid_episode(
    task: TaskSpec,
    adapter: KernelBenchAdapter,
    flash: OpenAICompatClient,
    uf: NaiveUltrafastClient,
    *,
    cached_context: str,
    aa_band: float = 0.005,
    max_tokens: int = 16384,
    temperature: float = 0.6,
    logger: TrajectoryLogger | None = None,
    meta_path: Path | None = None,
    meta_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    sys_uf = build_system_prompt("A_base", include_lxe_tool=False)
    sys_flash = build_system_prompt("B_lxe_method", include_lxe_tool=False)
    if cached_context:
        sys_flash = f"{sys_flash}\n\n{cached_context}"

    best_code = task.baseline_code
    speedup = 1.0
    history: list[dict[str, Any]] = []
    dead_list: list[str] = []
    records: list[TurnRecord] = []

    for turn in (1, 2, 3):
        t0 = time.monotonic()
        incumbent = best_code
        prompt_tokens = completion_tokens = reasoning_tokens = cached_tokens = 0
        uf_prompt_tokens = uf_completion_tokens = 0
        flash_s = uf_s = gpu_s = 0.0
        cutoff_rescued = False
        cpu_lint_repaired = False
        finish_reason: str | None = None
        llm_error: str | None = None
        proposal = None
        candidate: str | None = None
        turn_engine = "ultrafast" if turn in (1, 3) else "flash+105k"
        uf_timings_start = len(uf.timings_history)

        if turn in (1, 3):
            note = (
                "Focus on a clean, high-impact optimization (fused Triton kernel, algebraic simplification, "
                "or PyTorch/TF32/FP16-safe op fusion that passes allclose at rtol=1e-2, atol=1e-2)."
                if turn == 1
                else "Use the verified history above to either stack one more targeted speedup on the current best "
                "or fix the exact bug from the previous turn."
            )
            state = format_turn_state(task, turn, best_code, history, dead_list, show_dead_list=True, note=note)
            try:
                r1 = uf.chat([{"role": "system", "content": sys_uf}, {"role": "user", "content": state}], max_tokens=max_tokens)
                uf_s += r1.wall_s
                prompt_tokens += r1.prompt_tokens
                completion_tokens += r1.completion_tokens
                cached_tokens += r1.cached_tokens
                uf_prompt_tokens += r1.prompt_tokens
                uf_completion_tokens += r1.completion_tokens
                finish_reason = r1.finish_reason

                proposal, candidate, cpu_err = _check_cpu_candidate(task, adapter, best_code, r1.text, require_bound=False)
                if cpu_err is not None:
                    r_fix = _ultrafast_repair(uf, sys_uf, task, best_code, r1.text, cpu_err, max_tokens=max_tokens)
                    uf_s += r_fix.wall_s
                    prompt_tokens += r_fix.prompt_tokens
                    completion_tokens += r_fix.completion_tokens
                    cached_tokens += r_fix.cached_tokens
                    uf_prompt_tokens += r_fix.prompt_tokens
                    uf_completion_tokens += r_fix.completion_tokens
                    finish_reason = r_fix.finish_reason
                    proposal2, candidate2, cpu_err2 = _check_cpu_candidate(task, adapter, best_code, r_fix.text, require_bound=False)
                    if cpu_err2 is None:
                        proposal, candidate = proposal2, candidate2
                        cpu_lint_repaired = True
                    else:
                        proposal, candidate = proposal2, candidate2
            except Exception as exc:
                llm_error = f"Ultrafast call failed: {type(exc).__name__}: {exc}"
        else:
            # Turn 2: Deep reasoning with Standard naive-n0.5-flash + 105K cached GPU notes
            state = format_turn_state(task, turn, best_code, history, dead_list, show_dead_list=True)
            try:
                rf = flash.chat(
                    [{"role": "system", "content": sys_flash}, {"role": "user", "content": state}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                flash_s += rf.wall_s
                prompt_tokens += rf.prompt_tokens
                completion_tokens += rf.completion_tokens
                reasoning_tokens += rf.reasoning_tokens
                cached_tokens += rf.cached_tokens
                finish_reason = rf.finish_reason

                proposal, candidate, cpu_err = _check_cpu_candidate(task, adapter, best_code, rf.text, require_bound=True)
                if cpu_err is not None:
                    # Hybrid rescue: if Flash hit a 16k overthinking cutoff OR broke syntax/lint,
                    # let Ultrafast materialize/fix the planned kernel from Flash's reasoning in ~2s!
                    if rf.finish_reason == "length" or not rf.text.strip():
                        rr = _ultrafast_rescue_from_reasoning(
                            uf,
                            build_system_prompt("B_lxe_method", include_lxe_tool=False),
                            task,
                            best_code,
                            rf.reasoning_content or "",
                            cpu_err,
                            max_tokens=max_tokens,
                        )
                        cutoff_rescued = True
                        turn_engine = "flash+105k->uf_rescue"
                    else:
                        rr = _ultrafast_repair(
                            uf,
                            build_system_prompt("B_lxe_method", include_lxe_tool=False),
                            task,
                            best_code,
                            rf.text,
                            cpu_err,
                            max_tokens=max_tokens,
                        )
                        cpu_lint_repaired = True
                        turn_engine = "flash+105k->uf_repair"
                    uf_s += rr.wall_s
                    prompt_tokens += rr.prompt_tokens
                    completion_tokens += rr.completion_tokens
                    cached_tokens += rr.cached_tokens
                    uf_prompt_tokens += rr.prompt_tokens
                    uf_completion_tokens += rr.completion_tokens
                    proposal2, candidate2, cpu_err2 = _check_cpu_candidate(task, adapter, best_code, rr.text, require_bound=False)
                    proposal, candidate = proposal2, candidate2
                    if cpu_err2 is None and finish_reason == "length":
                        # Mark original Flash cutoff in meta, while proposal succeeded cleanly via rescue!
                        pass
            except Exception as exc:
                llm_error = f"Flash/Rescue call failed: {type(exc).__name__}: {exc}"

        verdict = None
        median_gain = None
        if proposal is None:
            outcome, reason = "error", llm_error or "no reply"
        else:
            outcome, reason = "invalid", "; ".join(proposal.errors)
            if candidate is None and proposal.has_candidate:
                try:
                    candidate = apply_patch(best_code, proposal.patch) if proposal.patch is not None else proposal.code
                except PatchApplyError as exc:
                    reason = f"patch did not apply: {exc}"
            elif candidate is None and not proposal.errors:
                reason = "no candidate submitted"

            if candidate is not None and not proposal.errors:
                t_gpu = time.monotonic()
                try:
                    verdict = adapter.evaluate(
                        task.model_copy(update={"baseline_code": best_code}), candidate, aa_band
                    )
                    outcome, reason = _outcome(verdict)
                    median_gain = verdict.timing.median_gain if verdict.timing else None
                except Exception as exc:
                    outcome, reason = "error", f"{type(exc).__name__}: {exc}"
                gpu_s = time.monotonic() - t_gpu

        hypothesis = proposal.hypothesis if proposal is not None else ""
        kept = bool(verdict and verdict.kept)
        if verdict is not None:
            reward = verdict.reward
        else:
            reward = INFRA_ERROR_REWARD if outcome == "error" else INVALID_REWARD
        if kept:
            assert candidate is not None
            best_code = candidate
            speedup *= 1.0 + (median_gain or 0.0)
        if verdict is not None and outcome in ("reject", "invalid") and hypothesis.strip():
            entry = f"{hypothesis.strip()} -- {reason}"
            if entry not in dead_list:
                dead_list.append(entry)

        history.append(
            {
                "turn": turn,
                "hypothesis": hypothesis,
                "outcome": outcome,
                "median_gain": median_gain,
                "reason": reason,
            }
        )
        record = TurnRecord(
            task_id=task.task_id,
            arm="H_hybrid",
            model="naive-n0.5-flash+ultrafast",
            turn=turn,
            hypothesis=hypothesis,
            bound_claim=proposal.bound if proposal is not None else "",
            diff=_diff_text(incumbent, candidate) if candidate is not None else "",
            verdict=to_jsonable(verdict) if verdict else {},
            reward=reward,
            kept=kept,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_s=time.monotonic() - t0,
            outcome=outcome,
            reason=reason,
            median_gain=median_gain,
            speedup=speedup,
            finish_reason=finish_reason,
            reasoning_tokens=reasoning_tokens,
            cached_tokens=cached_tokens,
        )
        records.append(record)
        if logger is not None:
            logger.log(record)

        if meta_path is not None:
            uf_slice = uf.timings_history[uf_timings_start:]
            meta_row = {
                "task_id": task.task_id,
                "turn": turn,
                "engine": turn_engine,
                "outcome": outcome,
                "kept": kept,
                "speedup": speedup,
                "flash_s": round(flash_s, 3),
                "uf_s": round(uf_s, 3),
                "gpu_s": round(gpu_s, 3),
                "wall_s": round(record.wall_s, 3),
                "flash_prompt_tokens": prompt_tokens - uf_prompt_tokens,
                "flash_completion_tokens": completion_tokens - uf_completion_tokens,
                "flash_cached_tokens": cached_tokens,
                "flash_reasoning_tokens": reasoning_tokens,
                "uf_prompt_tokens": uf_prompt_tokens,
                "uf_completion_tokens": uf_completion_tokens,
                "cutoff_rescued": cutoff_rescued,
                "cpu_lint_repaired": cpu_lint_repaired,
                "uf_calls": uf_slice,
            }
            line = json.dumps(meta_row, ensure_ascii=False)
            if meta_lock is not None:
                with meta_lock, meta_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            else:
                with meta_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")

    return {"task_id": task.task_id, "best_speedup": speedup, "kept_turns": sum(1 for r in records if r.kept), "records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--cached-context", type=Path, default=DEFAULT_CACHED_CTX)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--gpu", type=str, default="L4")
    parser.add_argument("--deployed", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--task-id", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--aa-band", type=float, default=0.005)
    args = parser.parse_args()
    _load_naive_env()

    cached_ctx = args.cached_context.read_text(encoding="utf-8").strip() if args.cached_context.is_file() else ""
    flash = OpenAICompatClient(
        base_url="https://api.naive.ai/v1",
        api_key=os.environ.get("NAIVE_API_KEY"),
        model="naive-n0.5-flash",
        timeout=600.0,
    )
    uf = NaiveUltrafastClient(
        model="naive-n0.5",
        api_key=os.environ.get("NAIVE_ULTRAFAST_API_KEY"),
        max_concurrency=2,
    )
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
        completed = {tid for tid, cnt in done_counts.items() if cnt >= 3}
        if any(0 < cnt < 3 for cnt in done_counts.values()):
            kept_lines = [
                ln for ln in args.out.read_text(encoding="utf-8").splitlines()
                if ln.strip() and json.loads(ln).get("task_id") in completed
            ]
            args.out.write_text("".join(ln + "\n" for ln in kept_lines), encoding="utf-8")
        tasks = [t for t in tasks if t.task_id not in completed]
        print(f"resume: skipping {len(completed)} completed tasks, running {len(tasks)} remaining", flush=True)

    logger = TrajectoryLogger(args.out)
    meta_path = args.out.with_suffix(".hybrid_meta.jsonl")
    meta_lock = threading.Lock()

    def _run_one(idx: int, task: TaskSpec) -> dict[str, Any]:
        # Stagger tasks 1..N slightly on startup so task 0 warms the 105K prefix cache first on Turn 2.
        if idx > 0 and cached_ctx:
            time.sleep(min(idx * 4.0, 20.0))
        res = run_hybrid_episode(
            task,
            adapter,
            flash,
            uf,
            cached_context=cached_ctx,
            aa_band=args.aa_band,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            logger=logger,
            meta_path=meta_path,
            meta_lock=meta_lock,
        )
        print(
            f"{task.task_id} arm=H_hybrid speedup={res['best_speedup']:.4f}x kept={res['kept_turns']}/3",
            flush=True,
        )
        return res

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
            flash.close()
            uf.close()
    print(f"trajectories -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
