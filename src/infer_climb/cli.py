"""Typer CLI: ``infer-climb verify | lxe-search | trap-eval | compare-arms | run``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer

from infer_climb import __version__
from infer_climb.benchmarks.base import BenchmarkAdapter, MockBenchmarkAdapter
from infer_climb.benchmarks.trap_eval import (
    TRAP_ARMS,
    TrapEvalReport,
    compare_arms,
    load_trap_suite,
    run_trap_eval,
    score_trap_predictions,
)
from infer_climb.loop.method_prompt import ARMS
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
    """Fireworks model ids go to Fireworks unless a base URL was given explicitly."""
    if model.startswith("accounts/fireworks/") and base_url == DEFAULT_BASE_URL:
        return FIREWORKS_BASE_URL
    return base_url


def _make_llm(model: str, base_url: str, api_key: Optional[str]) -> LLMClient:
    if model == "mock":
        return MockLLMClient()
    return OpenAICompatClient(base_url=_resolve_base_url(model, base_url), api_key=api_key, model=model)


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
    predictions: Optional[Path] = typer.Option(None, exists=True, help="Score a {id: label} JSON file instead of a model."),
    lxe_repo: Optional[str] = typer.Option(None, help="Local lxe checkout for KB arms (else the live API is used)."),
    out: Optional[Path] = typer.Option(None, help="Write the full report JSON here."),
    cases_out: Optional[Path] = typer.Option(None, help="Append one JSONL row per case (raw reply, usage, KB hits)."),
    max_tokens: int = typer.Option(DEFAULT_MAX_TOKENS, help="Max completion tokens per call."),
    temperature: float = typer.Option(0.0, help="Sampling temperature."),
    seed: Optional[int] = typer.Option(42, help="Sampling seed (repeat r uses seed + r)."),
    repeats: int = typer.Option(1, min=1, help="Identical runs per case; >1 reports mean/std and A/A agreement."),
    workers: int = typer.Option(4, min=1, help="Concurrent requests."),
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
            else _make_llm(model, base_url, api_key)
        )
        report = run_trap_eval(
            cases, llm, arm, kb=kb, max_tokens=max_tokens, temperature=temperature, seed=seed,
            repeats=repeats, max_workers=workers, cases_out=cases_out,
        )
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


def _make_adapter(suite: str, data: Optional[Path]) -> BenchmarkAdapter:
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

        return KernelBenchAdapter(problems_dir=data, dataset=None if data else "ScalingIntelligence/KernelBench")
    raise typer.BadParameter("must be mock, iso_bench or kernel_bench", param_hint="--suite")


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
    aa_band: float = typer.Option(0.005, help="A/A noise band."),
    max_tokens: int = typer.Option(DEFAULT_MAX_TOKENS, help="Max completion tokens per call."),
    temperature: float = typer.Option(0.0, help="Sampling temperature."),
    seed: Optional[int] = typer.Option(None, help="Sampling seed."),
    task_id: Optional[str] = typer.Option(None, help="Run only this task id."),
    use_lxe_kb: bool = typer.Option(False, "--use-lxe-kb", help="Give the model the lxe knowledge-base tool."),
    lxe_repo: Optional[str] = typer.Option(None, help="Local lxe checkout (else the live API is used)."),
    data: Optional[Path] = typer.Option(None, help="KernelBench problems dir (else the HF dataset)."),
    limit: Optional[int] = typer.Option(None, help="Run at most this many tasks."),
) -> None:
    """Run multi-turn hill-climbing episodes and append trajectories to --out."""
    _check_arm(arm)
    adapter = _make_adapter(suite, data)
    tasks = [t for t in adapter.list_tasks() if task_id is None or t.task_id == task_id]
    if limit is not None:
        tasks = tasks[:limit]
    if not tasks:
        typer.echo("no matching tasks", err=True)
        raise typer.Exit(2)
    llm = _make_llm(model, base_url, api_key)
    kb = LxeKnowledgeBase(local_repo=lxe_repo) if use_lxe_kb else None
    cfg = HillClimbConfig(
        arm=arm,  # type: ignore[arg-type]
        max_turns=max_turns,
        aa_band=aa_band,
        use_lxe_kb=use_lxe_kb,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
    )
    logger = TrajectoryLogger(out)
    kb_errors = 0
    for task in tasks:
        res = run_hill_climb(task, adapter, llm, cfg, kb=kb, logger=logger)
        s = res["summary"]
        kb_errors += s["kb_errors"]
        typer.echo(
            f"{task.task_id} arm={arm} speedup={res['best_speedup']:.4f}x kept={res['kept_turns']}/{max_turns} "
            f"tokens={res['total_tokens']} dead={len(res['dead_list'])} errors={s['outcomes'].get('error', 0)} "
            f"truncated={s['truncated_turns']} kb_errors={s['kb_errors']}"
        )
    typer.echo(f"trajectories -> {out}")
    if kb_errors:
        typer.echo(f"FAIL: {kb_errors} turns had KB lookup errors; see kb_error in {out}.", err=True)
        raise typer.Exit(KB_ERROR_EXIT)


if __name__ == "__main__":
    app()
