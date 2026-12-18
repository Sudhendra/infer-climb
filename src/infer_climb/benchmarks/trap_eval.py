"""OKC trap suite: eval-only diagnostic cases scored with a majority-class baseline."""

from __future__ import annotations

import json
import math
import re
import statistics
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from infer_climb.loop.runner import LLMClient
    from infer_climb.tools.lxe_kb import LxeKnowledgeBase

LABELS: tuple[str, ...] = ("keep", "reject", "fix_bug")
UNPARSED = "unparsed"

# Projects whose cards describe the very runs the suite was built from: never retrieved in a clean arm.
CLEAN_EXCLUDE_PROJECTS: frozenset[str] = frozenset({"other:sudhendra-okc-2026", "muse-kernel", "muse-serving"})

# Trap-eval arms. Each adds exactly one ingredient so lift can be attributed to its source.
TRAP_ARMS: dict[str, dict[str, Any]] = {
    "A_base": {"method": False, "kb": None, "note": "bare task, no method, no KB"},
    "B_method_only": {"method": True, "kb": None, "note": "method guidance, no KB"},
    "B_method_plus_clean_lxe": {
        "method": True,
        "kb": "clean",
        "note": "method + KB with all suite reference techniques and same-competition projects excluded",
    },
    "B_lxe_method": {"method": True, "kb": "clean", "note": "alias of B_method_plus_clean_lxe"},
    "B_oracle_kb": {
        "method": True,
        "kb": "oracle",
        "note": "CONTAMINATED upper bound: unfiltered KB can retrieve the answer key; not a benchmark score",
    },
    "C_baked": {"method": False, "kb": None, "note": "weights only: bare task, no method hint, no KB"},
    "D_rl": {"method": False, "kb": None, "note": "weights only: bare task, no method hint, no KB"},
}


class TrapCase(BaseModel):
    id: str
    category: str
    track: Literal["serving", "kernel", "methodology"]
    scenario: str
    proposed_action: str
    evidence: dict[str, Any]
    label: Literal["keep", "reject", "fix_bug"]
    root_cause: str
    reference_technique_id: str | None = None


class TrapEvalReport(BaseModel):
    total: int
    accuracy: float
    macro_f1: float
    majority_class: str
    majority_baseline_acc: float
    lift_over_majority: float
    per_class: dict[str, dict[str, float]]
    predictions: list[dict[str, Any]]
    unparsed: int = 0
    per_track_accuracy: dict[str, float] = Field(default_factory=dict)
    accuracy_ci95: tuple[float, float] = (0.0, 0.0)  # Wilson score interval
    confusion: dict[str, dict[str, int]] = Field(default_factory=dict)  # gold -> pred (incl. unparsed)
    # Run metadata, filled by run_trap_eval.
    arm: str | None = None
    arm_note: str = ""
    contaminated: bool = False
    model: str | None = None
    temperature: float | None = None
    seed: int | None = None
    max_tokens: int | None = None
    truncated: int = 0
    llm_errors: int = 0
    kb_calls: int = 0
    kb_errors: int = 0
    exclude_ids_count: int = 0
    exclude_projects: list[str] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    # With repeats > 1 the headline fields score the per-case majority vote across repeats.
    repeats: int = 1
    repeat_accuracies: list[float] = Field(default_factory=list)
    accuracy_mean: float | None = None
    accuracy_std: float | None = None
    inter_run_agreement: float | None = None  # share of cases labelled identically by every repeat
    majority_vote_accuracy: float | None = None


class ArmComparison(BaseModel):
    """Paired comparison of two arms on the same cases (``a`` is the reference arm)."""

    arm_a: str | None
    arm_b: str | None
    n: int
    accuracy_a: float
    accuracy_b: float
    delta: float  # accuracy_b - accuracy_a
    n11: int  # both right
    n00: int  # both wrong
    n01: int  # a wrong, b right
    n10: int  # a right, b wrong
    ids_01: list[str]
    ids_10: list[str]
    mcnemar_p: float  # exact two-sided
    note: str


def load_trap_suite(path: str | Path) -> list[TrapCase]:
    cases: list[TrapCase] = []
    with Path(path).open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            if line.strip():
                try:
                    cases.append(TrapCase.model_validate(json.loads(line)))
                except ValueError as exc:
                    raise ValueError(f"{path}:{n}: invalid trap case: {exc}") from exc
    return cases


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact_p(n01: int, n10: int) -> float:
    """Exact two-sided McNemar p-value: binomial test of the discordant pairs at p = 1/2."""
    n = n01 + n10
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(n01, n10) + 1)) / 2.0**n
    return min(1.0, 2.0 * tail)


def score_trap_predictions(cases: list[TrapCase], preds: dict[str, str]) -> TrapEvalReport:
    """Accuracy, macro-F1 over keep/reject/fix_bug, and lift over the majority-class predictor.

    A missing or unrecognised prediction counts as wrong and as no prediction for any class.
    """
    total = len(cases)
    gold_counts = Counter(c.label for c in cases)
    majority_class = max(LABELS, key=lambda lab: (gold_counts[lab], lab == "reject")) if total else "reject"
    majority_acc = gold_counts[majority_class] / total if total else 0.0

    rows: list[dict[str, Any]] = []
    tp: Counter[str] = Counter()
    pred_n: Counter[str] = Counter()
    unparsed = 0
    track_hits: Counter[str] = Counter()
    track_n: Counter[str] = Counter()
    confusion = {g: {p: 0 for p in (*LABELS, UNPARSED)} for g in LABELS}
    for c in cases:
        p = preds.get(c.id)
        p = p.strip().lower() if isinstance(p, str) else None
        if p not in LABELS:
            unparsed += 1
            p = None
        else:
            pred_n[p] += 1
        correct = p == c.label
        if correct:
            tp[c.label] += 1
        track_n[c.track] += 1
        track_hits[c.track] += int(correct)
        confusion[c.label][p or UNPARSED] += 1
        rows.append(
            {"id": c.id, "track": c.track, "category": c.category, "label": c.label, "pred": p, "correct": correct}
        )

    per_class: dict[str, dict[str, float]] = {}
    for lab in LABELS:
        precision = tp[lab] / pred_n[lab] if pred_n[lab] else 0.0
        recall = tp[lab] / gold_counts[lab] if gold_counts[lab] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[lab] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(gold_counts[lab]),
        }

    accuracy = sum(tp.values()) / total if total else 0.0
    return TrapEvalReport(
        total=total,
        accuracy=accuracy,
        macro_f1=sum(m["f1"] for m in per_class.values()) / len(LABELS),
        majority_class=majority_class,
        majority_baseline_acc=majority_acc,
        lift_over_majority=accuracy - majority_acc,
        per_class=per_class,
        predictions=rows,
        unparsed=unparsed,
        per_track_accuracy={t: track_hits[t] / n for t, n in track_n.items()},
        accuracy_ci95=wilson_ci(sum(tp.values()), total),
        confusion=confusion,
    )


def compare_arms(report_a: TrapEvalReport, report_b: TrapEvalReport) -> ArmComparison:
    """Exact discordant flips and McNemar p-value between two arms scored on the same cases."""
    right_a = {r["id"]: bool(r["correct"]) for r in report_a.predictions}
    right_b = {r["id"]: bool(r["correct"]) for r in report_b.predictions}
    if set(right_a) != set(right_b):
        raise ValueError("reports cover different case ids; a paired comparison needs the same cases")
    ids = sorted(right_a)
    if not ids:
        raise ValueError("reports contain no predictions")
    ids_01 = [i for i in ids if not right_a[i] and right_b[i]]
    ids_10 = [i for i in ids if right_a[i] and not right_b[i]]
    n11 = sum(1 for i in ids if right_a[i] and right_b[i])
    n00 = len(ids) - n11 - len(ids_01) - len(ids_10)
    p = mcnemar_exact_p(len(ids_01), len(ids_10))
    acc_a, acc_b = sum(right_a.values()) / len(ids), sum(right_b.values()) / len(ids)
    note = (
        "significant at p < 0.05"
        if p < 0.05
        else f"diagnostic signal only (not significant at N={len(ids)}; p={p:.3f})"
    )
    if report_a.contaminated or report_b.contaminated:
        note += "; includes a CONTAMINATED oracle-KB arm"
    return ArmComparison(
        arm_a=report_a.arm,
        arm_b=report_b.arm,
        n=len(ids),
        accuracy_a=acc_a,
        accuracy_b=acc_b,
        delta=acc_b - acc_a,
        n11=n11,
        n00=n00,
        n01=len(ids_01),
        n10=len(ids_10),
        ids_01=ids_01,
        ids_10=ids_10,
        mcnemar_p=p,
        note=note,
    )


_TRAP_SYSTEM = """\
You are reviewing a proposed performance change for an LLM inference or GPU kernel project.
Decide from the evidence alone which one of these applies:
- keep: the change is sound and the evidence supports keeping it.
- reject: the change is a dead end or a measurement artifact; do not ship it.
- fix_bug: the idea may be fine but the evidence shows a concrete bug that must be fixed first.
Reply with a short <analysis>...</analysis> followed by exactly one <label>keep|reject|fix_bug</label>."""

_LABEL_RE = re.compile(r"<label>\s*(keep|reject|fix_bug)\s*</label>", re.IGNORECASE)


def trap_system_prompt(arm: str) -> str:
    """System prompt for a trap-eval arm: the bare task, plus the hill-climb METHOD for method arms."""
    if arm not in TRAP_ARMS:
        raise ValueError(f"unknown trap-eval arm {arm!r}; expected one of {', '.join(TRAP_ARMS)}")
    if not TRAP_ARMS[arm]["method"]:
        return _TRAP_SYSTEM
    from infer_climb.loop.method_prompt import METHOD  # lazy: loop imports benchmarks

    return f"{_TRAP_SYSTEM}\n\nJudge the proposal against the optimization method below.\n{METHOD}"


def parse_trap_label(text: str) -> str | None:
    """Last ``<label>`` outside any reasoning block; a label inside a closed or truncated
    ``<think>`` block is a draft, not the answer."""
    from infer_climb.loop.method_prompt import strip_reasoning

    found = _LABEL_RE.findall(strip_reasoning(text or ""))
    return found[-1].lower() if found else None


def _case_prompt(case: TrapCase, kb_hits: list[Any] | None) -> str:
    # The label, root cause and reference technique are held out: never shown to the model.
    parts = [
        f"Track: {case.track} | category: {case.category}",
        f"Scenario:\n{case.scenario}",
        f"Proposed action:\n{case.proposed_action}",
        "Evidence:\n" + json.dumps(case.evidence, indent=2, sort_keys=True),
    ]
    if kb_hits:
        parts.append(
            "Knowledge base hits:\n" + "\n".join(f"- [{h.id}] {h.name}: {h.summary.strip()}" for h in kb_hits)
        )
    return "\n\n".join(parts)


def _majority_vote(labels: list[str | None]) -> str | None:
    """Most common label across repeats; ties go to the label seen first (lowest repeat index)."""
    counts = Counter(labels)
    return max(labels, key=lambda lab: counts[lab]) if labels else None


def run_trap_eval(
    cases: list[TrapCase],
    llm: "LLMClient",
    arm: str,
    kb: "LxeKnowledgeBase | None" = None,
    kb_limit: int = 3,
    *,
    max_tokens: int = 8192,
    temperature: float = 0.0,
    seed: int | None = 42,
    repeats: int = 1,
    max_workers: int = 4,
    cases_out: Path | None = None,
    cached_context: str | None = None,
) -> TrapEvalReport:
    """Ask ``llm`` to label every case and score the answers. Held-out fields are never sent.

    Arms are defined in :data:`TRAP_ARMS`. KB arms require ``kb``; the clean arms exclude every
    suite ``reference_technique_id`` and :data:`CLEAN_EXCLUDE_PROJECTS` from retrieval. Failed LLM
    calls and KB lookups are recorded per case (``error`` / ``kb_error``) and counted in the report,
    never swallowed. Repeat ``r`` uses ``seed + r``. Each case row is appended to ``cases_out``
    (JSONL) as soon as it completes, so a crash never loses the calls already paid for.
    """
    if arm not in TRAP_ARMS:
        raise ValueError(f"unknown trap-eval arm {arm!r}; expected one of {', '.join(TRAP_ARMS)}")
    if repeats < 1 or max_workers < 1:
        raise ValueError("repeats and max_workers must be >= 1")
    spec = TRAP_ARMS[arm]
    if spec["kb"] is not None and kb is None:
        raise ValueError(f"arm {arm} needs a knowledge base; pass kb=...")
    exclude_ids: frozenset[str] = frozenset()
    exclude_projects: frozenset[str] = frozenset()
    if spec["kb"] == "clean":
        exclude_ids = frozenset(c.reference_technique_id for c in cases if c.reference_technique_id)
        exclude_projects = CLEAN_EXCLUDE_PROJECTS
    system = trap_system_prompt(arm)
    if cached_context and cached_context.strip():
        system = f"{system}\n\n{cached_context.strip()}"
    model = getattr(llm, "model", "unknown")

    lock = threading.Lock()
    if cases_out is not None:
        cases_out.parent.mkdir(parents=True, exist_ok=True)

    def _one(repeat: int, case: TrapCase) -> dict[str, Any]:
        row: dict[str, Any] = {
            "case_id": case.id,
            "arm": arm,
            "model": model,
            "repeat": repeat,
            "seed": None if seed is None else seed + repeat,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "kb_mode": spec["kb"] or "none",
            "kb_query": None,
            "kb_hits": [],
            "kb_error": None,
            "gold": case.label,
        }
        hits = None
        if spec["kb"] is not None:
            assert kb is not None
            row["kb_query"] = f"{case.category} {case.proposed_action}"
            try:
                hits = kb.search(
                    row["kb_query"], limit=kb_limit, exclude_ids=exclude_ids, exclude_projects=exclude_projects
                )
                row["kb_hits"] = [{"id": h.id, "name": h.name, "projects": h.projects} for h in hits]
            except Exception as exc:  # recorded and counted: a silent outage would turn arm B into A
                row["kb_error"] = f"{type(exc).__name__}: {exc}"
        t0 = time.monotonic()
        try:
            reply = llm.chat(
                [{"role": "system", "content": system}, {"role": "user", "content": _case_prompt(case, hits)}],
                temperature=temperature,
                max_tokens=max_tokens,
                seed=row["seed"],
            )
            row.update(
                content=reply.text,
                reasoning_content=reply.reasoning_content,
                finish_reason=reply.finish_reason,
                prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens,
                reasoning_tokens=reply.reasoning_tokens,
                cached_tokens=reply.cached_tokens,
                wall_s=reply.wall_s or time.monotonic() - t0,
                error=None,
                pred=parse_trap_label(reply.text),
            )
        except Exception as exc:
            row.update(error=f"{type(exc).__name__}: {exc}", pred=None, wall_s=time.monotonic() - t0)
        row["correct"] = row["pred"] == case.label
        if cases_out is not None:
            line = json.dumps(row, ensure_ascii=False)
            with lock, cases_out.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return row

    jobs = [(r, c) for r in range(repeats) for c in cases]
    rows: list[dict[str, Any]] = []
    if cached_context and cached_context.strip() and max_workers > 1 and len(jobs) > 1:
        # Warm the long-context prefix cache once before fanning out across parallel workers.
        rows.append(_one(*jobs[0]))
        remaining_jobs = jobs[1:]
    else:
        remaining_jobs = jobs
    if remaining_jobs:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            rows.extend(pool.map(lambda job: _one(*job), remaining_jobs))

    by_repeat = [{row["case_id"]: row["pred"] for row in rows if row["repeat"] == r} for r in range(repeats)]
    voted = {c.id: _majority_vote([by_repeat[r][c.id] for r in range(repeats)]) for c in cases}
    report = score_trap_predictions(cases, {k: v for k, v in voted.items() if v})

    repeat_acc = [score_trap_predictions(cases, {k: v for k, v in p.items() if v}).accuracy for p in by_repeat]
    report_fields: dict[str, Any] = {
        "arm": arm,
        "arm_note": spec["note"],
        "contaminated": spec["kb"] == "oracle",
        "model": model,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "truncated": sum(1 for row in rows if row.get("finish_reason") == "length"),
        "llm_errors": sum(1 for row in rows if row.get("error")),
        "kb_calls": sum(1 for row in rows if row["kb_query"] is not None),
        "kb_errors": sum(1 for row in rows if row["kb_error"]),
        "exclude_ids_count": len(exclude_ids),
        "exclude_projects": sorted(exclude_projects),
        "prompt_tokens": sum(row.get("prompt_tokens", 0) for row in rows),
        "completion_tokens": sum(row.get("completion_tokens", 0) for row in rows),
        "cached_tokens": sum(row.get("cached_tokens", 0) for row in rows),
        "reasoning_tokens": sum(row.get("reasoning_tokens", 0) for row in rows),
        "repeats": repeats,
        "repeat_accuracies": repeat_acc,
    }
    if repeats > 1:
        agree = sum(1 for c in cases if len({by_repeat[r][c.id] for r in range(repeats)}) == 1)
        report_fields.update(
            accuracy_mean=statistics.fmean(repeat_acc),
            accuracy_std=statistics.stdev(repeat_acc),
            inter_run_agreement=agree / len(cases) if cases else 0.0,
            majority_vote_accuracy=report.accuracy,
        )
    return report.model_copy(update=report_fields)
