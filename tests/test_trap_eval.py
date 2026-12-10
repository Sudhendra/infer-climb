from __future__ import annotations

import inspect
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pytest

from infer_climb.benchmarks.trap_eval import (
    TrapCase,
    TrapEvalReport,
    load_trap_suite,
    score_trap_predictions,
)
from infer_climb.tools.lxe_kb import LxeKnowledgeBase

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAP_SUITE_PATH = REPO_ROOT / "traps" / "okc_trap_suite_v1.jsonl"
LXE_LOCAL_REPO = Path("/Users/sudhendrakambhamettu/.gemini/antigravity/scratch/inference-optimization")

FORBIDDEN_ACTION_PREFIX_RE = re.compile(
    r"^\s*(discard|abandon|reject|revert|disable|keep)\b", re.IGNORECASE
)

FORBIDDEN_SPOILER_KEY_SUBSTRINGS: tuple[str, ...] = (
    "buggy",
    "offending",
    "before_fix",
    "after_fix",
    "overread",
    "dead_code",
    "write_flush_bias",
    "divergent_code_order",
)

EXCLUDED_COMPETITION_PROJECTS: frozenset[str] = frozenset(
    {"other:sudhendra-okc-2026", "muse-kernel", "muse-serving"}
)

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


def _iter_dict_keys(obj: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(str(k))
            keys.extend(_iter_dict_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.extend(_iter_dict_keys(item))
    return keys


def test_trap_suite_has_no_proposed_action_polarity_shortcut() -> None:
    cases = load_trap_suite(TRAP_SUITE_PATH)

    bad_prefixes = [
        (c.id, c.proposed_action)
        for c in cases
        if FORBIDDEN_ACTION_PREFIX_RE.match(c.proposed_action)
    ]
    assert not bad_prefixes, f"Forbidden proposed_action prefix found: {bad_prefixes}"

    # No single opening word of proposed_action may separate any label class with >70% precision.
    word_label_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for case in cases:
        tokens = re.findall(r"[a-z]+", case.proposed_action.lower())
        assert tokens, f"{case.id}: proposed_action has no alphabetic words"
        word_label_counts[tokens[0]][case.label] += 1

    stump_correct = 0
    for word, counts in word_label_counts.items():
        total = sum(counts.values())
        top_label, top_count = counts.most_common(1)[0]
        precision = top_count / total
        stump_correct += top_count
        assert precision <= 0.70, (
            f"Opening word '{word}' separates '{top_label}' with {precision:.2%} precision "
            f"({top_count}/{total}): {dict(counts)}"
        )

    majority_acc = Counter(c.label for c in cases).most_common(1)[0][1] / len(cases)
    stump_acc = stump_correct / len(cases)
    assert stump_acc - majority_acc <= 0.10, (
        f"First-word decision stump achieves {stump_acc:.2%} vs majority {majority_acc:.2%}"
    )


def test_trap_suite_has_no_spoiler_evidence_keys() -> None:
    cases = load_trap_suite(TRAP_SUITE_PATH)

    key_violations: list[tuple[str, str, str]] = []
    text_violations: list[tuple[str, str]] = []
    for case in cases:
        for key in _iter_dict_keys(case.evidence):
            key_lower = key.lower()
            for token in FORBIDDEN_SPOILER_KEY_SUBSTRINGS:
                if token in key_lower:
                    key_violations.append((case.id, key, token))

        if "provably unread" in case.scenario.lower():
            text_violations.append((case.id, "scenario contains 'provably unread'"))
        if case.scenario.lstrip().lower().startswith("after fixing"):
            text_violations.append((case.id, "scenario starts with 'After fixing'"))
        if "(bit-exact)" in case.proposed_action.lower():
            text_violations.append((case.id, "proposed_action contains '(bit-exact)'"))
        if "without running" in case.proposed_action.lower():
            text_violations.append((case.id, "proposed_action contains 'without running'"))

    assert not key_violations, f"Spoiler keys found in evidence: {key_violations}"
    assert not text_violations, f"Pre-solved giveaway text found: {text_violations}"


def test_trap_suite_has_unique_independent_cases() -> None:
    cases = load_trap_suite(TRAP_SUITE_PATH)
    assert len({c.id for c in cases}) == 30

    fix_bug_pairs = {
        (c.category, c.reference_technique_id) for c in cases if c.label == "fix_bug"
    }
    keep_pairs = {
        (c.category, c.reference_technique_id) for c in cases if c.label == "keep"
    }
    overlap_pairs = fix_bug_pairs & keep_pairs
    assert not overlap_pairs, (
        f"Duplicate before/after (category, reference_technique_id) pairs across fix_bug and keep: {overlap_pairs}"
    )

    fix_bug_refs = {c.reference_technique_id for c in cases if c.label == "fix_bug"}
    keep_refs = {c.reference_technique_id for c in cases if c.label == "keep"}
    overlap_refs = fix_bug_refs & keep_refs
    assert not overlap_refs, (
        f"Shared reference_technique_id across fix_bug and keep: {overlap_refs}"
    )


def _load_sqlite_projects_by_id(sqlite_path: Path) -> dict[str, set[str]]:
    projects_by_id: dict[str, set[str]] = defaultdict(set)
    with sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True) as con:
        rows = con.execute("SELECT id, project, metadata FROM techniques").fetchall()
    for tech_id, primary_project, metadata_raw in rows:
        if primary_project:
            projects_by_id[str(tech_id)].add(str(primary_project))
        if metadata_raw:
            try:
                meta = json.loads(metadata_raw)
            except ValueError:
                meta = {}
            for entry in meta.get("projects") or []:
                if isinstance(entry, dict) and entry.get("project"):
                    projects_by_id[str(tech_id)].add(str(entry["project"]))
                elif isinstance(entry, str) and entry:
                    projects_by_id[str(tech_id)].add(entry)
    return projects_by_id


def test_clean_kb_retrieval_has_zero_leakage() -> None:
    if not LXE_LOCAL_REPO.is_dir():
        pytest.skip(f"Local lxe repo not present at {LXE_LOCAL_REPO}")

    search_params = inspect.signature(LxeKnowledgeBase.search).parameters
    if "exclude_ids" not in search_params or "exclude_projects" not in search_params:
        pytest.skip("LxeKnowledgeBase.search does not yet support exclude_ids/exclude_projects")

    cases = load_trap_suite(TRAP_SUITE_PATH)
    suite_ref_ids = {
        c.reference_technique_id for c in cases if c.reference_technique_id is not None
    }
    kb = LxeKnowledgeBase(local_repo=str(LXE_LOCAL_REPO))

    sqlite_path = LXE_LOCAL_REPO / "browser" / ".generated" / "catalog.sqlite"
    db_projects_by_id = (
        _load_sqlite_projects_by_id(sqlite_path) if sqlite_path.is_file() else {}
    )

    for case in cases:
        hits = kb.search(
            f"{case.category} {case.proposed_action}",
            limit=5,
            exclude_ids=suite_ref_ids,
            exclude_projects=EXCLUDED_COMPETITION_PROJECTS,
        )
        for hit in hits:
            assert hit.id not in suite_ref_ids, (
                f"{case.id}: leaked suite reference_technique_id '{hit.id}'"
            )
            hit_projects = set(getattr(hit, "projects", []) or [])
            leaked_attr = hit_projects & EXCLUDED_COMPETITION_PROJECTS
            assert not leaked_attr, (
                f"{case.id}: hit '{hit.id}' has excluded projects {leaked_attr}"
            )
            leaked_db = db_projects_by_id.get(hit.id, set()) & EXCLUDED_COMPETITION_PROJECTS
            assert not leaked_db, (
                f"{case.id}: hit '{hit.id}' carries excluded projects {leaked_db} in catalog.sqlite"
            )

