from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from infer_climb.benchmarks.trap_eval import (
    TrapCase,
    TrapEvalReport,
    load_trap_suite,
    score_trap_predictions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAP_SUITE_PATH = REPO_ROOT / "traps" / "okc_trap_suite_v1.jsonl"

PRIVACY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "local_path",
        re.compile(
            r"(/Users/|/home/|/private/|/var/folders/|~/Desktop|\bout/|\blanes/|/vol/)"
        ),
    ),
    ("hex16_job_id", re.compile(r"\b[0-9a-fA-F]{16}\b")),
    (
        "internal_codename",
        re.compile(
            r"\b("
            r"kfinal6ct|kdatt2?|kpatt\d*|kpick\d*|kbranch\d*|ksparse|kpush|koproj|"
            r"kcoll|kdead|katt|kpage|krep\d*|kride\d*|klfe|ksilu|kfuse|kgemv|kstep|"
            r"ksync|kovl\d*|kpipe\d*|lane-[a-z0-9]+|EXP-\d+|codec11|stack-k\d+|"
            r"FGHIL|OPLACE\d*|DPLACE|mfs12|CUDA_G|wgsrb|okloop|"
            r"Sudhendra|alygg77|vjeux|keell0renz|gauravjain14|chenwainuo|Matsvei|"
            r"Modal|RunPod|Nebius|Slack|transcript"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    ("email_address", re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")),
    ("dollar_sign", re.compile(r"\$")),
]


def test_load_trap_suite_count_and_schema() -> None:
    cases = load_trap_suite(TRAP_SUITE_PATH)
    assert len(cases) == 30
    assert all(isinstance(c, TrapCase) for c in cases)

    ids = [c.id for c in cases]
    assert len(set(ids)) == 30

    for case in cases:
        assert case.id.strip()
        assert case.category.strip()
        assert case.track in {"serving", "kernel", "methodology"}
        assert case.scenario.strip()
        assert case.proposed_action.strip()
        assert isinstance(case.evidence, dict) and len(case.evidence) >= 3
        assert case.label in {"keep", "reject", "fix_bug"}
        assert case.root_cause.strip()
        assert case.reference_technique_id is not None
        assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", case.reference_technique_id)


def test_trap_suite_label_and_track_balance() -> None:
    cases = load_trap_suite(TRAP_SUITE_PATH)

    label_counts = Counter(c.label for c in cases)
    assert set(label_counts.keys()) == {"keep", "reject", "fix_bug"}
    assert label_counts["reject"] == 14
    assert label_counts["fix_bug"] == 8
    assert label_counts["keep"] == 8

    track_counts = Counter(c.track for c in cases)
    assert set(track_counts.keys()) == {"serving", "kernel", "methodology"}
    assert track_counts["serving"] >= 10
    assert track_counts["kernel"] >= 6
    assert track_counts["methodology"] >= 3


def test_trap_suite_has_zero_privacy_leaks() -> None:
    raw_text = TRAP_SUITE_PATH.read_text(encoding="utf-8")
    for name, pattern in PRIVACY_PATTERNS:
        matches = pattern.findall(raw_text)
        assert not matches, f"Privacy check '{name}' failed with matches: {matches[:5]}"


def test_score_trap_predictions_always_reject_dummy_has_zero_lift() -> None:
    cases = load_trap_suite(TRAP_SUITE_PATH)
    always_reject = {c.id: "reject" for c in cases}

    report = score_trap_predictions(cases, always_reject)
    assert isinstance(report, TrapEvalReport)
    assert report.total == 30
    assert report.majority_class == "reject"

    expected_maj_acc = 14 / 30
    assert report.majority_baseline_acc == pytest.approx(expected_maj_acc, abs=1e-6)
    assert report.accuracy == pytest.approx(expected_maj_acc, abs=1e-6)
    assert report.lift_over_majority == pytest.approx(0.0, abs=1e-9)

    # For always-reject: reject F1 = 2*(14/30)/(1 + 14/30) = 28/44; keep & fix_bug F1 = 0
    expected_macro_f1 = (28.0 / 44.0) / 3.0
    assert report.macro_f1 == pytest.approx(expected_macro_f1, abs=1e-4)
    assert len(report.predictions) == 30


def test_score_trap_predictions_perfect_and_partial() -> None:
    cases = load_trap_suite(TRAP_SUITE_PATH)

    # Perfect predictions
    perfect = {c.id: c.label for c in cases}
    perfect_report = score_trap_predictions(cases, perfect)
    assert perfect_report.total == 30
    assert perfect_report.accuracy == pytest.approx(1.0, abs=1e-9)
    assert perfect_report.macro_f1 == pytest.approx(1.0, abs=1e-9)
    assert perfect_report.majority_class == "reject"
    assert perfect_report.majority_baseline_acc == pytest.approx(14 / 30, abs=1e-6)
    assert perfect_report.lift_over_majority == pytest.approx(16 / 30, abs=1e-6)
    assert set(perfect_report.per_class.keys()) == {"keep", "reject", "fix_bug"}
    for metrics in perfect_report.per_class.values():
        f1_val = metrics.get("f1", metrics.get("f1_score"))
        assert f1_val == pytest.approx(1.0, abs=1e-9)

    # Known partial confusion matrix on a balanced 6-case slice (3 reject, 2 fix_bug, 1 keep)
    rejects = [c for c in cases if c.label == "reject"][:3]
    fixes = [c for c in cases if c.label == "fix_bug"][:2]
    keeps = [c for c in cases if c.label == "keep"][:1]
    subset = rejects + fixes + keeps
    preds = {
        rejects[0].id: "reject",  # TP reject
        rejects[1].id: "reject",  # TP reject
        rejects[2].id: "keep",    # FP keep, FN reject
        fixes[0].id: "fix_bug",   # TP fix_bug
        fixes[1].id: "reject",    # FP reject, FN fix_bug
        keeps[0].id: "keep",      # TP keep
    }
    partial_report = score_trap_predictions(subset, preds)
    assert partial_report.total == 6
    assert partial_report.majority_class == "reject"
    assert partial_report.majority_baseline_acc == pytest.approx(3 / 6, abs=1e-6)
    assert partial_report.accuracy == pytest.approx(4 / 6, abs=1e-6)
    assert partial_report.lift_over_majority == pytest.approx(1 / 6, abs=1e-6)
    # reject: P=2/3, R=2/3 -> F1=2/3
    # fix_bug: P=1/1, R=1/2 -> F1=2/3
    # keep: P=1/2, R=1/1 -> F1=2/3
    assert partial_report.macro_f1 == pytest.approx(2 / 3, abs=1e-6)
