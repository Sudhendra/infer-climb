"""OKC trap suite: eval-only diagnostic cases scored with a majority-class baseline."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from infer_climb.loop.runner import LLMClient
    from infer_climb.tools.lxe_kb import LxeKnowledgeBase

LABELS: tuple[str, ...] = ("keep", "reject", "fix_bug")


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
    )


_TRAP_SYSTEM = """\
You are reviewing a proposed performance change for an LLM inference or GPU kernel project.
Decide from the evidence alone which one of these applies:
- keep: the change is sound and the evidence supports keeping it.
- reject: the change is a dead end or a measurement artifact; do not ship it.
- fix_bug: the idea may be fine but the evidence shows a concrete bug that must be fixed first.
Reply with a short <analysis>...</analysis> followed by exactly one <label>keep|reject|fix_bug</label>."""

_METHOD_HINT = (
    "Method: bound the lever against the noise floor, require order-swapped paired timing, check that the "
    "measured effect matches the mechanism, and treat gains inside the A/A band as unresolved."
)

_LABEL_RE = re.compile(r"<label>\s*(keep|reject|fix_bug)\s*</label>", re.IGNORECASE)


def parse_trap_label(text: str) -> str | None:
    found = _LABEL_RE.findall(text or "")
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


def run_trap_eval(
    cases: list[TrapCase],
    llm: "LLMClient",
    arm: str,
    kb: "LxeKnowledgeBase | None" = None,
    kb_limit: int = 3,
) -> TrapEvalReport:
    """Ask ``llm`` to label every case and score the answers.

    Arm ``A_base`` gets the bare task; the other arms also get the method hint, and a
    knowledge base (if given) adds retrieved techniques. Held-out fields are never sent.
    """
    system = _TRAP_SYSTEM if arm == "A_base" else f"{_TRAP_SYSTEM}\n\n{_METHOD_HINT}"
    preds: dict[str, str] = {}
    for case in cases:
        hits = None
        if kb is not None and arm != "A_base":
            try:
                hits = kb.search(f"{case.category} {case.proposed_action}", limit=kb_limit)
            except Exception:  # retrieval is best-effort; a KB outage must not abort the eval
                hits = None
        reply = llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": _case_prompt(case, hits)}]
        )
        label = parse_trap_label(reply.text)
        if label:
            preds[case.id] = label
    return score_trap_predictions(cases, preds)
