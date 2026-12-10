"""Parallel on-policy Modal L4 STaR trajectory collector (Context Distillation).

Runs base ``GLM-5.3-Flash`` (with ``B_lxe_method`` + clean ``lxe`` KB on-demand)
across the strictly disjoint KernelBench training pool
(``benchmarks/kernelbench_train_fast_100.jsonl``) using parallel threads against
the deployed Modal L4 app (``infer-climb-kernel-eval``).

For every turn, records BOTH:
  - the full verified outcome (``kept``, ``speedup``, ``gain``, ``outcome``, ``reason``)
  - the exact ``C_baked`` (KB-stripped!) prompt + ``reasoning_content`` + ``assistant_content``
    so verified wins and verified Turn-2/3 bug recoveries can be distilled directly into
    ``infer-climb-sft-v1`` with zero format shift.

Hard safety guarantees:
  - Uses ``ContaminationFirewall`` to verify ZERO pilot tasks ever run.
  - Excludes ALL OKC trap ``reference_technique_id``s and ``CLEAN_EXCLUDE_PROJECTS``
    from the ``lxe`` KB during STaR rollout collection so zero trap answers leak into
    training reasoning traces.
  - Resume-safe: skips ``(task_id, seed)`` pairs already completed in ``--out``.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from infer_climb.benchmarks.base import TaskSpec
from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter
from infer_climb.benchmarks.trap_eval import CLEAN_EXCLUDE_PROJECTS, load_trap_suite
from infer_climb.data.contamination import ContaminationFirewall, DEFAULT_TRAPS_PATH, REPO_ROOT
from infer_climb.executors.modal_runner import ModalKernelExecutor
from infer_climb.loop.method_prompt import (
    apply_patch,
    build_system_prompt,
    format_turn_state,
    parse_llm_response,
    PatchApplyError,
)
from infer_climb.loop.runner import LLMError, OpenAICompatClient
from infer_climb.tools.lxe_kb import LxeKnowledgeBase

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
DEFAULT_MODEL = "accounts/fireworks/models/glm-5p3-flash"
DEFAULT_TRAIN_DATA = REPO_ROOT / "benchmarks" / "kernelbench_train_fast_100.jsonl"
DEFAULT_LXE_REPO = Path("/Users/sudhendrakambhamettu/.gemini/antigravity/scratch/inference-optimization")


def _load_completed_keys(out_path: Path, max_turns: int) -> set[tuple[str, int]]:
    if not out_path.exists():
        return set()
    counts: dict[tuple[str, int], int] = {}
    with out_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                k = (str(r["task_id"]), int(r.get("seed", 0)))
                counts[k] = counts.get(k, 0) + 1
            except Exception:
                continue
    return {k for k, c in counts.items() if c >= max_turns}


def _collect_one_episode(
    task: TaskSpec,
    seed: int,
    *,
    adapter: KernelBenchAdapter,
    client: OpenAICompatClient,
    kb: LxeKnowledgeBase | None,
    exclude_kb_ids: set[str],
    max_turns: int,
    aa_band: float,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str,
    write_lock: threading.Lock,
    out_path: Path,
) -> dict[str, Any]:
    rollout_sys = build_system_prompt("B_lxe_method", include_lxe_tool=kb is not None)
    distill_sys = build_system_prompt("C_baked", include_lxe_tool=False)

    best_code = task.baseline_code
    best_speedup = 1.0
    history: list[dict[str, Any]] = []
    dead_list: list[str] = []
    kept_turns = 0
    prev_error_reason: str | None = None

    for turn in range(1, max_turns + 1):
        t0 = time.monotonic()
        kb_hits = None
        kb_queries: list[str] = []
        kb_hit_ids: list[str] = []
        # Capture the EXACT KB-stripped C_baked turn state BEFORE KB augmentation
        distill_user = format_turn_state(
            task, turn, best_code, history, dead_list, kb_hits=None, show_dead_list=True
        )

        # Up to 1 pure KB lookup round before candidate commitment
        proposal = None
        reply_text = ""
        reasoning_text = ""
        finish_reason = None
        prompt_toks = 0
        comp_toks = 0
        reas_toks = 0
        llm_err = None

        for kb_round in range(2):
            note = "Commit a candidate now in the required format." if kb_round == 1 else None
            rollout_user = format_turn_state(
                task, turn, best_code, history, dead_list, kb_hits=kb_hits, show_dead_list=True, note=note
            )
            messages = [
                {"role": "system", "content": rollout_sys},
                {"role": "user", "content": rollout_user},
            ]
            try:
                resp = client.chat(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    seed=seed * 100 + turn * 10 + kb_round,
                )
            except LLMError as exc:
                llm_err = f"LLM call failed: {exc}"
                break

            prompt_toks += resp.prompt_tokens
            comp_toks += resp.completion_tokens
            reas_toks += resp.reasoning_tokens
            reply_text = resp.text
            reasoning_text = resp.reasoning_content or ""
            finish_reason = resp.finish_reason

            parsed = parse_llm_response(reply_text, require_bound=True)
            if parsed.kb_query and not parsed.has_candidate and kb is not None and kb_round == 0:
                kb_queries.append(parsed.kb_query)
                try:
                    kb_hits = kb.search(
                        parsed.kb_query,
                        limit=3,
                        exclude_ids=exclude_kb_ids,
                        exclude_projects=CLEAN_EXCLUDE_PROJECTS | {"other:sudhendra-okc-2026"},
                    )
                    kb_hit_ids = [h.id for h in kb_hits]
                except Exception:
                    kb_hits = []
                continue
            proposal = parsed
            break

        outcome = "error"
        kept = False
        median_gain = 0.0
        turn_speedup = 1.0
        reason = ""
        candidate_code: str | None = None

        if llm_err is not None:
            outcome = "error"
            reason = llm_err
        elif proposal is None or not proposal.ok or not proposal.has_candidate:
            outcome = "invalid"
            errs = list(proposal.errors) if proposal else ["no response"]
            if finish_reason == "length":
                errs.append("truncated at max_tokens")
            reason = "; ".join(errs)
        else:
            if proposal.code is not None:
                candidate_code = proposal.code
            elif proposal.patch is not None:
                try:
                    candidate_code = apply_patch(best_code, proposal.patch)
                except PatchApplyError as exc:
                    outcome = "invalid"
                    reason = f"patch did not apply: {exc}"
            if candidate_code is not None:
                try:
                    # Pass current best as baseline_code so paired ABBA measures gain over incumbent
                    turn_task = task.model_copy(update={"baseline_code": best_code})
                    verdict = adapter.evaluate(turn_task, candidate_code, aa_band=aa_band)
                    if not verdict.lint.passed:
                        outcome = "invalid"
                        reason = f"capture lint failed: {'; '.join(verdict.lint.reasons)}"
                    elif not verdict.exactness.passed:
                        outcome = "invalid"
                        reason = f"exactness failed: {verdict.exactness.reason}"
                    elif verdict.memory is not None and not verdict.memory.passed:
                        outcome = "invalid"
                        reason = f"memory gate failed: {verdict.memory.reason}"
                    elif verdict.timing is not None:
                        median_gain = verdict.timing.median_gain
                        turn_speedup = 1.0 + median_gain
                        if verdict.kept:
                            outcome = "keep"
                            kept = True
                            kept_turns += 1
                            best_code = candidate_code
                            best_speedup *= max(1.0, turn_speedup)
                            reason = verdict.timing.reason
                        else:
                            outcome = "reject"
                            reason = verdict.timing.reason
                    else:
                        outcome = "invalid"
                        reason = "no timing result"
                except Exception as exc:
                    outcome = "error"
                    reason = f"eval failed: {type(exc).__name__}: {str(exc)[:300]}"

        recovered_from_error = bool(kept and prev_error_reason is not None)
        hyp = (proposal.hypothesis if proposal else "") or ""
        bnd = (proposal.bound if proposal else "") or ""

        row = {
            "task_id": task.task_id,
            "level": task.metadata.get("level"),
            "problem_id": task.metadata.get("problem_id"),
            "problem_name": task.metadata.get("name"),
            "seed": seed,
            "turn": turn,
            "outcome": outcome,
            "kept": kept,
            "recovered_from_error": recovered_from_error,
            "prev_error_reason": prev_error_reason,
            "turn_gain": round(median_gain, 5),
            "turn_speedup": round(turn_speedup, 5),
            "cumulative_speedup": round(best_speedup, 5),
            "reason": reason[:400],
            "hypothesis": hyp,
            "bound_claim": bnd,
            "kb_queries": kb_queries,
            "kb_hit_ids": kb_hit_ids,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "reasoning_tokens": reas_toks,
            "wall_s": round(time.monotonic() - t0, 2),
            "system_prompt_c_baked": distill_sys,
            "user_prompt_c_baked": distill_user,
            "reasoning_content": reasoning_text,
            "assistant_content": reply_text,
        }
        with write_lock:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("a") as f:
                f.write(json.dumps(row) + "\n")

        history.append(
            {
                "turn": turn,
                "hypothesis": hyp or "(no hypothesis)",
                "outcome": outcome,
                "median_gain": median_gain,
                "reason": reason[:240],
            }
        )
        if outcome == "reject" and hyp:
            dead_entry = f"{hyp} ({reason[:120]})"
            if dead_entry not in dead_list:
                dead_list.append(dead_entry)
        prev_error_reason = (
            reason[:240]
            if (outcome == "invalid" or (outcome == "error" and "timing harness failed" in reason))
            else None
        )

    return {
        "task_id": task.task_id,
        "seed": seed,
        "kept_turns": kept_turns,
        "best_speedup": round(best_speedup, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect on-policy Modal L4 STaR traces on disjoint KernelBench ops")
    parser.add_argument("--data", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--out", type=Path, default=Path("data/star_l4_rollouts.jsonl"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--lxe-repo", type=Path, default=DEFAULT_LXE_REPO)
    parser.add_argument("--seeds", type=int, default=1, help="Number of independent seeds per task")
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="Limit number of tasks (0 = all)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--aa-band", type=float, default=0.005)
    parser.add_argument("--gpu", default="L4")
    args = parser.parse_args()

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY must be set in environment")

    fw = ContaminationFirewall.load_default()
    exclude_kb_ids = {c.reference_technique_id for c in load_trap_suite(DEFAULT_TRAPS_PATH) if c.reference_technique_id}

    kb = LxeKnowledgeBase(local_repo=str(args.lxe_repo)) if args.lxe_repo.exists() else None
    write_lock = threading.Lock()
    client = OpenAICompatClient(
        FIREWORKS_BASE_URL,
        api_key=api_key,
        model=args.model,
        extra_body={"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None,
    )

    with ModalKernelExecutor(gpu=args.gpu, use_deployed=True) as executor:
        adapter = KernelBenchAdapter(jsonl_path=args.data, executor=executor, hardware=args.gpu)
        tasks = adapter.list_tasks()
        # Hard firewall check BEFORE any GPU/LLM spend
        for t in tasks:
            hit = fw.check_kernelbench_task(
                int(t.metadata.get("level", 0)),
                int(t.metadata.get("problem_id", 0)),
                str(t.metadata.get("name", "")),
                t.baseline_code,
            )
            if hit:
                raise RuntimeError(f"CONTAMINATION BLOCKED: {t.task_id} matched {hit}")
        if args.limit > 0:
            tasks = tasks[: args.limit]

        done_keys = _load_completed_keys(args.out, args.max_turns)
        jobs = [(t, s) for s in range(1, args.seeds + 1) for t in tasks if (t.task_id, s) not in done_keys]
        print(f"STaR collection: {len(jobs)} pending episodes ({len(done_keys)} already done) | workers={args.workers} | model={args.model} | gpu={args.gpu}")

        t_start = time.monotonic()
        wins = 0
        done = 0

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    _collect_one_episode,
                    task,
                    seed,
                    adapter=adapter,
                    client=client,
                    kb=kb,
                    exclude_kb_ids=exclude_kb_ids,
                    max_turns=args.max_turns,
                    aa_band=args.aa_band,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                    write_lock=write_lock,
                    out_path=args.out,
                ): (task.task_id, seed)
                for task, seed in jobs
            }
            for fut in as_completed(futs):
                tid, seed = futs[fut]
                done += 1
                try:
                    res = fut.result()
                    if res["kept_turns"] > 0:
                        wins += 1
                    print(
                        f"[{done}/{len(jobs)}] {tid} s{seed}: kept={res['kept_turns']} best={res['best_speedup']:.3f}x "
                        f"(elapsed={time.monotonic()-t_start:.0f}s)"
                    )
                except Exception as exc:
                    print(f"[{done}/{len(jobs)}] {tid} s{seed} CRASHED: {exc}")

        print(f"Done: {done} episodes, {wins} with >=1 verified keep, elapsed={time.monotonic()-t_start:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
