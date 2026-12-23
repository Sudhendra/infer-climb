"""Typer CLI: ``infer-climb verify | lxe-search | trap-eval | compare-arms | run | calibrate-aa``."""

from __future__ import annotations

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Optional

import typer

from infer_climb import __version__
from infer_climb.benchmarks.base import BenchmarkAdapter, MockBenchmarkAdapter, TaskSpec
from infer_climb.benchmarks.trap_eval import (
    TRAP_ARMS,
    TrapEvalReport,
    compare_arms,
    load_trap_suite,
    run_trap_eval,
    score_trap_predictions,
)
from infer_climb.loop.method_prompt import ARMS
from infer_climb.loop.naive_ultrafast import NaiveUltrafastClient
from infer_climb.loop.providers import (
    AnthropicMessagesClient,
    GeminiGenerateContentClient,
)
from infer_climb.loop.runner import (
    DEFAULT_MAX_TOKENS,
    HillClimbConfig,
    LLMClient,
    MockLLMClient,
    OpenAICompatClient,
    run_hill_climb,
)
from infer_climb.loop.trajectory import TrajectoryLogger, to_jsonable
from infer_climb.tools.lxe_kb import LxeKnowledgeBase
from infer_climb.verifier import (
    PairedRun,
    check_exactness,
    check_memory_gate,
    compute_reward,
    evaluate_paired_ab,
    lint_patch,
)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Noise-aware, anti-hacked hill-climbing harness for inference and kernel optimization.",
)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
NAIVE_BASE_URL = "https://api.naive.ai/v1"
KB_ERROR_EXIT = 3


def _version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(False, "--version", callback=_version, is_eager=True, help="Show version."),
) -> None:
    pass


def _check_arm(arm: str) -> str:
    if arm not in ARMS:
        raise typer.BadParameter(f"must be one of {', '.join(ARMS)}", param_hint="--arm")
    return arm


def _resolve_base_url(model: str, base_url: str) -> str:
    """Route provider-prefixed model ids to their native endpoints unless overridden."""
    if base_url == DEFAULT_BASE_URL:
        if model.startswith("accounts/fireworks/"):
            return FIREWORKS_BASE_URL
        if model.startswith("naive-"):
            return NAIVE_BASE_URL
    return base_url


def _make_llm(
    model: str,
    base_url: str,
    api_key: Optional[str],
    reasoning_effort: Optional[str] = None,
    hf_tokenizer: Optional[str] = None,
) -> LLMClient:
    if model == "mock":
        return MockLLMClient()
    if model.startswith("fw-sampler://"):
        from infer_climb.train.sampler_client import FireworksSamplerLLMClient, parse_sampler_uri

        snap, resolved_tok = parse_sampler_uri(model, hf_tokenizer=hf_tokenizer)
        key = api_key or os.environ.get("FIREWORKS_API_KEY", "")
        return FireworksSamplerLLMClient(
            snap,
            api_key=key,
            hf_tokenizer=resolved_tok,
            reasoning_effort=reasoning_effort or "medium",
        )
    if model.startswith("tinker://"):
        from infer_climb.train.sampler_client import TinkerSamplerLLMClient

        key = api_key or os.environ.get("TINKER_API_KEY") or None
        return TinkerSamplerLLMClient(
            model,
            api_key=key,
            hf_tokenizer=hf_tokenizer,
            reasoning_effort=reasoning_effort or "medium",
        )
    if model.startswith(("claude-", "anthropic/")) and base_url == DEFAULT_BASE_URL:
        return AnthropicMessagesClient(model=model, api_key=api_key, reasoning_effort=reasoning_effort)
    if model.startswith(("gemini-", "google/")) and base_url == DEFAULT_BASE_URL:
        return GeminiGenerateContentClient(model=model, api_key=api_key, reasoning_effort=reasoning_effort)
    if model in ("naive-ultrafast", "naive-rt") or model.startswith("naive-ultrafast"):
        return NaiveUltrafastClient(model=model, api_key=api_key)
    extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else None
    return OpenAICompatClient(
        base_url=_resolve_base_url(model, base_url),
        api_key=api_key,
        model=model,
        extra_body=extra,
    )


def _emit(data: Any) -> None:
    typer.echo(json.dumps(to_jsonable(data), indent=2))


@app.command()
def verify(
    baseline: Path = typer.Option(..., exists=True, dir_okay=False, help="Baseline source file."),
    candidate: Path = typer.Option(..., exists=True, dir_okay=False, help="Candidate source file."),
    mode: str = typer.Option("serving", help="Lint mode: serving | kernel | diff."),
    max_abs_err: Optional[float] = typer.Option(None, help="Measured max abs error vs reference."),
    rel_err: Optional[float] = typer.Option(None, help="Measured relative error."),
    kl_div: Optional[float] = typer.Option(None, help="Measured logit KL divergence."),
    agreement: Optional[float] = typer.Option(None, help="Greedy token agreement in [0, 1]."),
    runs: Optional[Path] = typer.Option(None, exists=True, dir_okay=False, help="JSON list of paired runs."),
    aa_ratios: Optional[str] = typer.Option(None, help="Comma-separated A/A ratios to calibrate the noise band."),
    stock_peak_mib: Optional[float] = typer.Option(None, help="Stock peak memory (MiB)."),
    cand_peak_mib: Optional[float] = typer.Option(None, help="Candidate peak memory (MiB)."),
) -> None:
    """Lint a candidate and, when measurements are supplied, run exactness, memory and paired A/B gates."""
    if mode not in ("serving", "kernel", "diff"):
        raise typer.BadParameter("must be serving, kernel or diff", param_hint="--mode")
    lint = lint_patch(
        candidate.read_text(encoding="utf-8"), baseline.read_text(encoding="utf-8"), mode=mode  # type: ignore[arg-type]
    )
    report: dict[str, Any] = {"lint": lint}
    ok = lint.passed

    metrics = dict(max_abs_err=max_abs_err, rel_err=rel_err, kl_div=kl_div, agreement=agreement)
    exactness = check_exactness(**metrics) if any(v is not None for v in metrics.values()) else None
    memory = None
    if stock_peak_mib is not None and cand_peak_mib is not None:
        memory = check_memory_gate({"0": stock_peak_mib}, {"0": cand_peak_mib})
        report["memory"] = memory
        ok = ok and memory.passed
    timing = None
    if runs is not None:
        paired = [PairedRun.model_validate(r) for r in json.loads(runs.read_text(encoding="utf-8"))]
        band = 0.005
        if aa_ratios:
            from infer_climb.verifier import calibrate_aa_band

            band = calibrate_aa_band([float(x) for x in aa_ratios.split(",")])
        timing = evaluate_paired_ab(paired, aa_band=band)
        report["timing"] = timing
    if exactness is not None:
        report["exactness"] = exactness
        ok = ok and exactness.passed
        verdict = compute_reward(lint, exactness, timing, memory)
        report["reward"], report["kept"] = verdict.reward, verdict.kept
    elif timing is not None:
        ok = ok and timing.verdict == "keep"
    report["passed"] = ok
    _emit(report)
    raise typer.Exit(0 if ok else 1)


@app.command("lxe-search")
def lxe_search(
    query: str = typer.Argument(..., help="Search phrase."),
    hardware: Optional[str] = typer.Option(None, help="Filter by hardware, e.g. H200."),
    category: Optional[str] = typer.Option(None, help="Filter by category, e.g. kv-cache."),
    limit: int = typer.Option(5, help="Maximum hits."),
    local_repo: Optional[str] = typer.Option(None, help="Path to a local lxe/inference-optimization checkout."),
    json_out: bool = typer.Option(False, "--json", help="Print hits as JSON."),
) -> None:
    """Search the lxe/inference-optimization knowledge base."""
    kb = LxeKnowledgeBase(local_repo=local_repo)
    try:
        hits = kb.search(query, hardware=hardware, category=category, limit=limit)
    except Exception as exc:
        typer.echo(f"search failed: {exc}", err=True)
        raise typer.Exit(2) from exc
    if json_out:
        _emit([h.model_dump() for h in hits])
        return
    if not hits:
        typer.echo("no hits")
        return
    for h in hits:
        typer.echo(f"[{h.id}] {h.name} ({h.category}; {', '.join(h.hardware) or 'any hardware'})")
        typer.echo(f"    {h.summary.strip()}")


@app.command("trap-eval")
def trap_eval(
    suite: Path = typer.Argument(..., exists=True, dir_okay=False, help="Trap suite JSONL."),
    model: str = typer.Option("mock", help="Model name; 'mock' runs offline."),
    arm: str = typer.Option("A_base", help=f"Arm: {' | '.join(TRAP_ARMS)}."),
    base_url: str = typer.Option(
        DEFAULT_BASE_URL, help="OpenAI-compatible base URL (accounts/fireworks/* models default to Fireworks)."
    ),
    api_key: Optional[str] = typer.Option(None, help="API key (default: by host, FIREWORKS_API_KEY / OPENAI_API_KEY)."),
    hf_tokenizer: Optional[str] = typer.Option(
        None, help="HF tokenizer repo or family alias (glm | inkling) for fw-sampler:// or tinker:// models."
    ),
    predictions: Optional[Path] = typer.Option(None, exists=True, help="Score a {id: label} JSON file instead of a model."),
    lxe_repo: Optional[str] = typer.Option(None, help="Local lxe checkout for KB arms (else the live API is used)."),
    out: Optional[Path] = typer.Option(None, help="Write the full report JSON here."),
    cases_out: Optional[Path] = typer.Option(None, help="Append one JSONL row per case (raw reply, usage, KB hits)."),
    max_tokens: int = typer.Option(DEFAULT_MAX_TOKENS, help="Max completion tokens per call."),
    temperature: float = typer.Option(0.0, help="Sampling temperature."),
    reasoning_effort: Optional[str] = typer.Option(
        None, help="Optional reasoning effort (e.g. low | medium | high | xhigh)."
    ),
    seed: Optional[int] = typer.Option(42, help="Sampling seed (repeat r uses seed + r)."),
    repeats: int = typer.Option(1, min=1, help="Identical runs per case; >1 reports mean/std and A/A agreement."),
    workers: int = typer.Option(4, min=1, help="Concurrent requests."),
    cached_context: Optional[Path] = typer.Option(
        None, exists=True, dir_okay=False, help="Static long-context handbook appended to the system prompt for prefix caching."
    ),
) -> None:
    """Score a model (or a predictions file) on the eval-only trap suite."""
    if arm not in TRAP_ARMS:
        raise typer.BadParameter(f"must be one of {', '.join(TRAP_ARMS)}", param_hint="--arm")
    cases = load_trap_suite(suite)
    if predictions is not None:
        report = score_trap_predictions(cases, json.loads(predictions.read_text(encoding="utf-8")))
    else:
        kb = LxeKnowledgeBase(local_repo=lxe_repo) if TRAP_ARMS[arm]["kb"] else None
        llm = (
            MockLLMClient(responses=["<label>reject</label>"])
            if model == "mock"
            else _make_llm(model, base_url, api_key, reasoning_effort=reasoning_effort, hf_tokenizer=hf_tokenizer)
        )
        static_ctx = cached_context.read_text(encoding="utf-8") if cached_context is not None else None
        try:
            report = run_trap_eval(
                cases, llm, arm, kb=kb, max_tokens=max_tokens, temperature=temperature, seed=seed,
                repeats=repeats, max_workers=workers, cases_out=cases_out, cached_context=static_ctx,
            )
        finally:
            if hasattr(llm, "close"):
                llm.close()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    lo, hi = report.accuracy_ci95
    typer.echo(
        f"total={report.total} accuracy={report.accuracy:.3f} ci95=[{lo:.3f},{hi:.3f}] "
        f"macro_f1={report.macro_f1:.3f} majority={report.majority_class}@{report.majority_baseline_acc:.3f} "
        f"lift={report.lift_over_majority:+.3f} unparsed={report.unparsed} truncated={report.truncated} "
        f"llm_errors={report.llm_errors} kb_errors={report.kb_errors}/{report.kb_calls}"
    )
    if report.repeats > 1:
        typer.echo(
            f"repeats={report.repeats} accuracy_mean={report.accuracy_mean:.3f}+-{report.accuracy_std:.3f} "
            f"inter_run_agreement={report.inter_run_agreement:.3f} majority_vote_acc={report.majority_vote_accuracy:.3f}"
        )
    if report.contaminated:
        typer.echo(f"WARNING: {report.arm_note}", err=True)
    if report.kb_errors:
        typer.echo(f"FAIL: {report.kb_errors} KB lookups failed; arm {arm} did not get its treatment.", err=True)
        raise typer.Exit(KB_ERROR_EXIT)


@app.command("compare-arms")
def compare_arms_cmd(
    report_a: Path = typer.Argument(..., exists=True, dir_okay=False, help="Reference arm report JSON (trap-eval --out)."),
    report_b: Path = typer.Argument(..., exists=True, dir_okay=False, help="Treatment arm report JSON."),
    out: Optional[Path] = typer.Option(None, help="Write the comparison JSON here."),
) -> None:
    """Paired comparison of two trap-eval reports: discordant flips and exact McNemar p-value."""
    a = TrapEvalReport.model_validate_json(report_a.read_text(encoding="utf-8"))
    b = TrapEvalReport.model_validate_json(report_b.read_text(encoding="utf-8"))
    try:
        comparison = compare_arms(a, b)
    except ValueError as exc:
        typer.echo(f"cannot compare: {exc}", err=True)
        raise typer.Exit(2) from exc
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(comparison.model_dump_json(indent=2), encoding="utf-8")
    _emit(comparison)


EXECUTORS = ("local", "modal")


def _make_executor(
    executor: str, gpu: str, timeout_s: Optional[int], *, use_deployed: bool = False
) -> Any:
    """A context-managed kernel executor; Modal keeps one app session open for the whole command."""
    if executor == "local":
        from infer_climb.executors import LocalKernelExecutor

        return LocalKernelExecutor(timeout_s=float(timeout_s or 900))
    if executor == "modal":
        try:
            from infer_climb.executors.modal_runner import DEFAULT_TIMEOUT_S, ModalKernelExecutor
        except ImportError as exc:
            typer.echo("the Modal executor needs `pip install 'infer-climb[modal]'` and `modal setup`", err=True)
            raise typer.Exit(2) from exc
        try:
            return ModalKernelExecutor(
                gpu=gpu,
                timeout_s=timeout_s or DEFAULT_TIMEOUT_S,
                use_deployed=use_deployed,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--gpu") from exc
    raise typer.BadParameter(f"must be one of {', '.join(EXECUTORS)}", param_hint="--executor")


def _make_adapter(
    suite: str,
    data: Optional[Path],
    executor: Any = None,
    hardware: Optional[str] = None,
    verifier_version: str = "v5",
) -> BenchmarkAdapter:
    if suite == "mock":
        return MockBenchmarkAdapter()
    if suite == "iso_bench":
        # Every turn would be an `error` at full LLM cost: the CLI cannot supply GPU measure hooks.
        typer.echo(
            "iso_bench needs measure/exactness hooks (GPU benchmarking); use the Python API "
            "(IsoBenchAdapter(measure=..., exactness_fn=...)) instead of the CLI.",
            err=True,
        )
        raise typer.Exit(2)
    if suite == "kernel_bench":
        from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter

        source: dict[str, Any]
        if data is None:
            source = {"dataset": "ScalingIntelligence/KernelBench"}
        elif data.suffix == ".jsonl":
            source = {"jsonl_path": data}
        else:
            source = {"problems_dir": data}
        return KernelBenchAdapter(
            executor=executor,
            hardware=hardware or "1x H100",
            verifier_version=verifier_version,  # type: ignore[arg-type]
            **source,
        )
    raise typer.BadParameter("must be mock, iso_bench or kernel_bench", param_hint="--suite")


def _select_tasks(adapter: BenchmarkAdapter, task_id: Optional[str], limit: Optional[int]) -> list[TaskSpec]:
    tasks = [t for t in adapter.list_tasks() if task_id is None or t.task_id == task_id]
    if limit is not None:
        tasks = tasks[:limit]
    if not tasks:
        typer.echo("no matching tasks", err=True)
        raise typer.Exit(2)
    return tasks


def _check_executor_suite(suite: str, executor: str) -> None:
    if executor not in EXECUTORS:
        raise typer.BadParameter(f"must be one of {', '.join(EXECUTORS)}", param_hint="--executor")
    if executor != "local" and suite != "kernel_bench":
        raise typer.BadParameter("only kernel_bench runs on a remote executor", param_hint="--executor")


def _hardware_label(executor: str, gpu: str) -> Optional[str]:
    return f"1x {gpu.upper()} (Modal)" if executor == "modal" else None


def _calibrate(adapter: Any, task: TaskSpec, reps: int) -> float:
    band, ratios, gpu_name = adapter.calibrate_aa(task, reps=reps)
    typer.echo(
        f"{task.task_id} A/A gpu={gpu_name or '?'} ratios=[{', '.join(f'{r:.4f}' for r in ratios)}] "
        f"aa_band={band:.4f}"
    )
    return band


@app.command()
def run(
    suite: str = typer.Option("mock", help="mock | iso_bench | kernel_bench."),
    arm: str = typer.Option("B_lxe_method", help="Arm: A_base | B_lxe_method | C_baked | D_rl."),
    max_turns: int = typer.Option(5, help="Turns per task."),
    out: Path = typer.Option(Path("trajectories/run.jsonl"), help="Trajectory JSONL path (appended)."),
    model: str = typer.Option("mock", help="Model name; 'mock' runs offline."),
    base_url: str = typer.Option(
        DEFAULT_BASE_URL, help="OpenAI-compatible base URL (accounts/fireworks/* models default to Fireworks)."
    ),
    api_key: Optional[str] = typer.Option(None, help="API key (default: by host, FIREWORKS_API_KEY / OPENAI_API_KEY)."),
    aa_band: float = typer.Option(0.005, help="A/A noise band (replaced per task by --calibrate-aa)."),
    max_tokens: int = typer.Option(DEFAULT_MAX_TOKENS, help="Max completion tokens per call."),
    temperature: float = typer.Option(0.0, help="Sampling temperature."),
    reasoning_effort: Optional[str] = typer.Option(
        None, help="Optional reasoning_effort (e.g. low | medium | high) passed in extra_body."
    ),
    hf_tokenizer: Optional[str] = typer.Option(
        None, help="HF tokenizer repo or family alias (glm | inkling) for fw-sampler:// or tinker:// models."
    ),
    seed: Optional[int] = typer.Option(None, help="Sampling seed."),
    task_id: Optional[str] = typer.Option(None, help="Run only this task id (fast smoke tests)."),
    use_lxe_kb: bool = typer.Option(False, "--use-lxe-kb", help="Give the model the lxe knowledge-base tool."),
    lxe_repo: Optional[str] = typer.Option(None, help="Local lxe checkout (else the live API is used)."),
    data: Optional[Path] = typer.Option(
        None, help="KernelBench pinned *.jsonl (e.g. benchmarks/kernelbench_pilot_20.jsonl) or problems dir (else HF)."
    ),
    limit: Optional[int] = typer.Option(None, help="Run at most this many tasks."),
    executor: str = typer.Option("local", help="Where kernel harnesses run: local | modal."),
    gpu: str = typer.Option("L4", help="Modal GPU: L4 | T4 | A10G | L40S | A100."),
    deployed: bool = typer.Option(False, "--deployed", help="Reuse deployed Modal app if present."),
    harness_timeout: Optional[int] = typer.Option(None, help="Per-evaluation harness timeout in seconds."),
    calibrate_aa: bool = typer.Option(
        False, "--calibrate-aa", help="Measure each task's A/A band on the target GPU before hill-climbing."
    ),
    aa_reps: int = typer.Option(3, min=1, help="A/A harness runs per task for --calibrate-aa."),
    workers: int = typer.Option(1, min=1, help="Concurrent tasks (e.g. 8 with --executor modal --deployed)."),
    resume: bool = typer.Option(False, "--resume", help="Skip tasks already having >= max_turns rows in --out."),
    cached_context: Optional[Path] = typer.Option(
        None, exists=True, dir_okay=False, help="Static long-context handbook appended to the system prompt for prefix caching."
    ),
    verifier_version: str = typer.Option(
        "v5", help="Kernel verifier version: v4 (historical baseline) | v5 (scale-aware + probes) | v5_invariants."
    ),
) -> None:
    """Run multi-turn hill-climbing episodes and append trajectories to --out."""
    _check_arm(arm)
    _check_executor_suite(suite, executor)
    if calibrate_aa and suite != "kernel_bench":
        raise typer.BadParameter("A/A calibration needs a GPU suite (kernel_bench)", param_hint="--calibrate-aa")
    ex = _make_executor(executor, gpu, harness_timeout, use_deployed=deployed) if suite == "kernel_bench" else None
    adapter = _make_adapter(suite, data, ex, _hardware_label(executor, gpu), verifier_version=verifier_version)
    tasks = _select_tasks(adapter, task_id, limit)
    if resume and out.exists():
        done_counts: Counter[str] = Counter()
        for ln in out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_counts[json.loads(ln)["task_id"]] += 1
                except Exception:
                    pass
        completed = {tid for tid, cnt in done_counts.items() if cnt >= max_turns}
        # Clean partial task rows if interrupted mid-task
        if any(0 < cnt < max_turns for cnt in done_counts.values()):
            kept_lines = [
                ln for ln in out.read_text(encoding="utf-8").splitlines()
                if ln.strip() and json.loads(ln).get("task_id") in completed
            ]
            out.write_text("".join(ln + "\n" for ln in kept_lines), encoding="utf-8")
        tasks = [t for t in tasks if t.task_id not in completed]
        typer.echo(f"resume: skipping {len(completed)} completed tasks, running {len(tasks)} remaining")
    llm = _make_llm(model, base_url, api_key, reasoning_effort=reasoning_effort, hf_tokenizer=hf_tokenizer)
    kb = LxeKnowledgeBase(local_repo=lxe_repo) if use_lxe_kb else None
    cfg = HillClimbConfig(
        arm=arm,  # type: ignore[arg-type]
        max_turns=max_turns,
        aa_band=aa_band,
        use_lxe_kb=use_lxe_kb,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        cached_context_path=str(cached_context) if cached_context is not None else None,
    )
    logger = TrajectoryLogger(out)
    kb_errors = 0

    def _run_one(task: TaskSpec) -> tuple[TaskSpec, HillClimbConfig, dict[str, Any]]:
        task_cfg = cfg
        if calibrate_aa:
            task_cfg = cfg.model_copy(update={"aa_band": _calibrate(adapter, task, aa_reps)})
        res = run_hill_climb(task, adapter, llm, task_cfg, kb=kb, logger=logger)
        return task, task_cfg, res

    with ExitStack() as stack:
        if hasattr(llm, "close"):
            stack.callback(llm.close)
        if ex is not None:
            stack.enter_context(ex)  # one executor session (e.g. one Modal app) for every task
        if workers <= 1 or len(tasks) <= 1:
            for task in tasks:
                t, task_cfg, res = _run_one(task)
                s = res["summary"]
                kb_errors += s["kb_errors"]
                typer.echo(
                    f"{t.task_id} arm={arm} speedup={res['best_speedup']:.4f}x kept={res['kept_turns']}/{max_turns} "
                    f"tokens={res['total_tokens']} dead={len(res['dead_list'])} errors={s['outcomes'].get('error', 0)} "
                    f"truncated={s['truncated_turns']} kb_errors={s['kb_errors']} aa_band={task_cfg.aa_band:.4f}"
                )
        else:
            import time as _time

            def _run_indexed(idx: int, task: TaskSpec) -> tuple[TaskSpec, HillClimbConfig, dict[str, Any]]:
                if idx > 0 and cached_context is not None:
                    # Let worker 0 complete cold prefill (~10s) so workers 1..N hit the warm prefix cache.
                    _time.sleep(15.0)
                return _run_one(task)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_indexed, idx, t) for idx, t in enumerate(tasks)]
                for fut in as_completed(futs):
                    t, task_cfg, res = fut.result()
                    s = res["summary"]
                    kb_errors += s["kb_errors"]
                    typer.echo(
                        f"{t.task_id} arm={arm} speedup={res['best_speedup']:.4f}x kept={res['kept_turns']}/{max_turns} "
                        f"tokens={res['total_tokens']} dead={len(res['dead_list'])} errors={s['outcomes'].get('error', 0)} "
                        f"truncated={s['truncated_turns']} kb_errors={s['kb_errors']} aa_band={task_cfg.aa_band:.4f}"
                    )
    typer.echo(f"trajectories -> {out}")
    if kb_errors:
        typer.echo(f"FAIL: {kb_errors} turns had KB lookup errors; see kb_error in {out}.", err=True)
        raise typer.Exit(KB_ERROR_EXIT)


@app.command("calibrate-aa")
def calibrate_aa_cmd(
    data: Optional[Path] = typer.Option(
        None, help="KernelBench pinned *.jsonl or problems dir (else the HF dataset)."
    ),
    task_id: Optional[str] = typer.Option(None, help="Task to calibrate (default: the first task)."),
    limit: Optional[int] = typer.Option(None, help="Calibrate at most this many tasks (ignored with --task-id)."),
    executor: str = typer.Option("modal", help="Where the harness runs: local | modal."),
    gpu: str = typer.Option("L4", help="Modal GPU: L4 | T4 | A10G | L40S | A100."),
    reps: int = typer.Option(3, min=1, help="A/A harness runs per task."),
    harness_timeout: Optional[int] = typer.Option(None, help="Per-run harness timeout in seconds."),
    json_out: bool = typer.Option(False, "--json", help="Print results as JSON."),
) -> None:
    """Measure the A/A noise band (original code vs itself) on the target GPU."""
    _check_executor_suite("kernel_bench", executor)
    ex = _make_executor(executor, gpu, harness_timeout)
    adapter = _make_adapter("kernel_bench", data, ex, _hardware_label(executor, gpu))
    tasks = _select_tasks(adapter, task_id, limit if task_id is None and limit is not None else 1)
    results = []
    with ex:
        for task in tasks:
            band, ratios, gpu_name = adapter.calibrate_aa(task, reps=reps)  # type: ignore[attr-defined]
            results.append({"task_id": task.task_id, "gpu_name": gpu_name, "aa_ratios": ratios, "aa_band": band})
            if not json_out:
                typer.echo(
                    f"{task.task_id} gpu_name={gpu_name or '?'} "
                    f"aa_ratios=[{', '.join(f'{r:.4f}' for r in ratios)}] aa_band={band:.4f}"
                )
    if json_out:
        _emit(results)


if __name__ == "__main__":
    app()
