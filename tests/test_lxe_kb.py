"""Unit tests for LxeKnowledgeBase (SQLite FTS5, markdown fallback, HTTP API) and profiler_parse."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import httpx
import pytest

from infer_climb.tools import (
    LxeKnowledgeBase,
    TechniqueHit,
    summarize_profile,
)

REAL_LXE_REPO = Path("/Users/sudhendrakambhamettu/.gemini/antigravity/scratch/inference-optimization")
TRAP_SUITE = Path(__file__).resolve().parents[1] / "traps" / "okc_trap_suite_v1.jsonl"
OKC = "other:sudhendra-okc-2026"


def _write_sqlite_catalog(root: Path, rows: list[dict]) -> Path:
    """Minimal catalog.sqlite with the lxe schema subset the client queries."""
    db = root / "browser" / ".generated" / "catalog.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE techniques (id TEXT PRIMARY KEY, name TEXT, category TEXT, summary TEXT,
            project TEXT, metadata TEXT, body TEXT, search_text TEXT);
        CREATE TABLE technique_tags (technique_id TEXT, kind TEXT, tag TEXT COLLATE NOCASE);
        CREATE VIRTUAL TABLE technique_fts USING fts5(id UNINDEXED, name, summary, tags, sources, body);
        """
    )
    for r in rows:
        meta = {"hardware": r.get("hardware", []), "projects": [{"project": p} for p in r["projects"]]}
        con.execute(
            "INSERT INTO techniques VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (r["id"], r["name"], r["category"], r["summary"], r["projects"][0], json.dumps(meta), "body",
             json.dumps({"Name": r["name"], "Summary": r["summary"]})),
        )
        con.execute(
            "INSERT INTO technique_fts VALUES (?, ?, ?, '', '', 'body')", (r["id"], r["name"], r["summary"])
        )
    con.commit()
    con.close()
    return root


_CATALOG = [
    # Same words everywhere; only the projects differ. Names sort a < b < c < d.
    {"id": "a-answer-key", "name": "a kv cache paging", "category": "KV-Cache",
     "summary": "kv cache paging", "projects": [OKC]},
    {"id": "b-muse-secondary", "name": "b kv cache paging", "category": "kv-cache",
     "summary": "kv cache paging", "projects": ["dsx", "muse-serving"]},  # only in metadata.projects
    {"id": "c-suite-ref", "name": "c kv cache paging", "category": "kv-cache",
     "summary": "kv cache paging", "projects": ["q4x"]},
    {"id": "d-clean", "name": "d kv cache paging", "category": "kv-cache",
     "summary": "kv cache paging", "projects": ["volta"]},
]


def _write_sample_markdown_repo(root: Path) -> Path:
    t1 = root / "techniques" / "launch-fusion" / "cuda-graph-safety.md"
    t1.parent.mkdir(parents=True, exist_ok=True)
    t1.write_text(
        """---
id: cuda-graph-safety
name: CUDA graph capture and lifetime safety rules
category: launch-fusion
summary: "Never free or reallocate buffers captured in a CUDA graph,
  and never cache host-computed values across replay."
hardware:
  - H200 (sm_90a)
  - H100 (sm_90)
lineage:
  origin: battle-tested serving harness
  confidence: high
---

## What it does

Keep every captured buffer and graph pool alive for the lifetime of the run.
""",
        encoding="utf-8",
    )

    t3 = root / "techniques" / "moe" / "okc-answer-card.md"
    t3.parent.mkdir(parents=True, exist_ok=True)
    t3.write_text(
        """---
id: okc-answer-card
name: Straggler fix from the competition run
category: moe
summary: Exact verdict and numbers for the straggler trap.
hardware:
  - B200 (sm_100a)
projects:
  - project: dsx
    status: default
    date: 2026-10-01
  - project: "other:sudhendra-okc-2026"
    status: adopted
    result: "multi-line result that
      continues here: with a colon"
---

Body.
""",
        encoding="utf-8",
    )

    t2 = root / "techniques" / "moe" / "ep-straggler-balance.md"
    t2.parent.mkdir(parents=True, exist_ok=True)
    t2.write_text(
        """---
id: ep-straggler-balance
name: Expert parallel straggler load balancing
category: moe
summary: Balance hot experts across EP ranks so NCCL all-to-all does not stall on straggler waits.
hardware:
  - B200 (sm_100a)
---

## How it works

Replicate hot experts across ranks to shrink straggler tail latency.
""",
        encoding="utf-8",
    )
    return root


class TestLxeKnowledgeBaseMarkdownFallback:
    def test_search_and_get_from_markdown_fixture(self, tmp_path: Path) -> None:
        repo = _write_sample_markdown_repo(tmp_path)
        kb = LxeKnowledgeBase(local_repo=str(repo))

        hits = kb.search("CUDA graph lifetime", limit=5)
        assert len(hits) == 1
        assert hits[0].id == "cuda-graph-safety"
        assert hits[0].source == "local_markdown"
        assert "H200 (sm_90a)" in hits[0].hardware
        assert "Never free or reallocate" in hits[0].summary
        assert hits[0].body is None

        # Hardware filter
        assert len(kb.search("straggler", hardware="B200", exclude_projects={OKC})) == 1
        assert len(kb.search("straggler", hardware="H200")) == 0

        # Category filter (case-insensitive)
        assert len(kb.search("", category="MOE", exclude_ids={"okc-answer-card"})) == 1
        assert kb.search("", category="moe", exclude_ids={"okc-answer-card"})[0].id == "ep-straggler-balance"

        # OR fallback when not all query terms match one doc
        or_hits = kb.search("graph nonexistenttoken", limit=5)
        assert len(or_hits) == 1
        assert or_hits[0].id == "cuda-graph-safety"

        # Exact get includes body
        detail = kb.get("cuda-graph-safety")
        assert detail is not None
        assert detail.body is not None
        assert "captured buffer" in detail.body
        assert kb.get("does-not-exist") is None

    def test_projects_parsed_and_exclusions_applied_before_limit(self, tmp_path: Path) -> None:
        kb = LxeKnowledgeBase(local_repo=str(_write_sample_markdown_repo(tmp_path)))
        card = kb.get("okc-answer-card")
        assert card is not None and card.projects == ["dsx", OKC]

        both = {h.id for h in kb.search("straggler", limit=5)}
        assert both == {"okc-answer-card", "ep-straggler-balance"}
        # limit=1 must still return the clean hit, not an empty list.
        assert [h.id for h in kb.search("straggler", limit=1, exclude_projects={OKC})] == ["ep-straggler-balance"]
        assert [h.id for h in kb.search("straggler", limit=1, exclude_ids={"okc-answer-card"})] == [
            "ep-straggler-balance"
        ]
        # Instance defaults are unioned with per-call exclusions.
        strict = LxeKnowledgeBase(local_repo=str(tmp_path), exclude_projects={OKC})
        assert strict.search("straggler", exclude_ids={"ep-straggler-balance"}) == []

    def test_stopword_and_punctuation_queries(self, tmp_path: Path) -> None:
        kb = LxeKnowledgeBase(local_repo=str(_write_sample_markdown_repo(tmp_path)))
        assert kb.search("--- :: ()") == []
        assert kb.search("the of and to") == []
        # Stopwords must not drag in OR-fallback hits: "the" occurs in every body.
        assert [h.id for h in kb.search("the straggler of", exclude_projects={OKC})] == ["ep-straggler-balance"]


class TestLxeKnowledgeBaseSqlite:
    def test_exclusions_in_sql_before_limit(self, tmp_path: Path) -> None:
        kb = LxeKnowledgeBase(local_repo=str(_write_sqlite_catalog(tmp_path, _CATALOG)))
        hits = kb.search("kv cache paging", limit=4)
        assert [h.id for h in hits] == ["a-answer-key", "b-muse-secondary", "c-suite-ref", "d-clean"]
        assert all(h.source == "local_sqlite" for h in hits)
        assert hits[1].projects == ["dsx", "muse-serving"]

        clean = kb.search(
            "kv cache paging",
            limit=1,
            exclude_ids={"c-suite-ref"},
            exclude_projects={OKC, "muse-kernel", "muse-serving"},
        )
        # The excluded rows never consume LIMIT slots, and metadata.projects is honoured.
        assert [h.id for h in clean] == ["d-clean"]

    def test_category_case_stopwords_punctuation_and_or_fallback(self, tmp_path: Path) -> None:
        kb = LxeKnowledgeBase(local_repo=str(_write_sqlite_catalog(tmp_path, _CATALOG)))
        assert {h.id for h in kb.search("paging", category="kv-cache", limit=10)} == {
            "a-answer-key", "b-muse-secondary", "c-suite-ref", "d-clean",
        }
        assert kb.search("!!! ---") == []
        assert kb.search("the and of") == []
        # OR fallback over informative terms only.
        assert len(kb.search("paging nonexistenttoken with the", limit=10)) == 4
        assert kb.get("d-clean").projects == ["volta"]  # type: ignore[union-attr]


class TestLxeKnowledgeBaseHttpApi:
    def test_search_and_get_via_mock_http_api(self) -> None:
        captured_requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_requests.append(request)
            if request.url.path == "/api/techniques":
                return httpx.Response(
                    200,
                    json={
                        "total": 1,
                        "items": [
                            {
                                "id": "aa-calibrated-keep-rule",
                                "name": "A/A-calibrated keep rule",
                                "category": "methodology",
                                "summary": "Require median gain > 2x A/A noise floor.",
                                "hardware": ["H200 (sm_90a)"],
                            }
                        ],
                    },
                )
            if request.url.path == "/api/techniques/aa-calibrated-keep-rule":
                return httpx.Response(
                    200,
                    json={
                        "id": "aa-calibrated-keep-rule",
                        "name": "A/A-calibrated keep rule",
                        "category": "methodology",
                        "summary": "Require median gain > 2x A/A noise floor.",
                        "hardware": ["H200 (sm_90a)"],
                        "body": "## Mechanism\nOrder-swapped paired timing.",
                    },
                )
            return httpx.Response(404, json={"error": "Technique not found"})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        kb = LxeKnowledgeBase(
            local_repo=None,
            api_base="https://inference-optimization.lxe.co/api",
            http_client=client,
        )

        hits = kb.search("noise floor", hardware="H200", category="methodology", limit=3)
        assert len(hits) == 1
        assert isinstance(hits[0], TechniqueHit)
        assert hits[0].id == "aa-calibrated-keep-rule"
        assert hits[0].source == "api"
        assert captured_requests[0].url.params["q"] == "noise floor"
        assert captured_requests[0].url.params["hardware"] == "H200"
        assert captured_requests[0].url.params["category"] == "methodology"
        assert captured_requests[0].url.params["limit"] == "3"

        detail = kb.get("aa-calibrated-keep-rule")
        assert detail is not None
        assert detail.body == "## Mechanism\nOrder-swapped paired timing."

        assert kb.get("missing-technique") is None

    def test_api_exclusions_overfetch_and_refuse_unenforceable_filters(self) -> None:
        items = [
            {"id": "okc", "name": "okc", "projects": [{"project": OKC}]},
            {"id": "ref", "name": "ref", "project": "dsx"},
            {"id": "clean", "name": "clean", "project": "volta", "projects": [{"project": "volta"}]},
        ]
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"items": items})

        kb = LxeKnowledgeBase(http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        hits = kb.search("q", limit=1, exclude_ids={"ref"}, exclude_projects={OKC})
        assert [h.id for h in hits] == ["clean"]
        assert int(seen[-1].url.params["limit"]) > 1  # over-fetched to survive client-side filtering

        items.append({"id": "bare", "name": "no project metadata"})
        with pytest.raises(RuntimeError, match="exclude_projects"):
            kb.search("q", limit=1, exclude_projects={OKC})
        assert [h.id for h in kb.search("q", limit=5, exclude_ids={"okc"})][:1] == ["ref"]


@pytest.mark.skipif(
    not (REAL_LXE_REPO / "browser" / ".generated" / "catalog.sqlite").is_file(),
    reason="Local lxe/inference-optimization SQLite checkout not present",
)
class TestLxeKnowledgeBaseRealSqlite:
    def test_search_and_get_against_real_sqlite_catalog(self) -> None:
        kb = LxeKnowledgeBase(local_repo=str(REAL_LXE_REPO))

        hits = kb.search("CUDA graph capture", hardware="H200", category="launch-fusion", limit=5)
        assert len(hits) >= 1
        assert all(h.source == "local_sqlite" for h in hits)
        assert all(h.category == "launch-fusion" for h in hits)

        detail = kb.get("cuda-graph-lifetime-safety-rules")
        assert detail is not None
        assert detail.name == "CUDA graph capture and lifetime safety rules"
        assert detail.body is not None and len(detail.body) > 100
        assert kb.get("definitely-not-a-real-technique-id") is None

    def test_clean_exclusion_leaks_nothing_for_the_trap_suite(self) -> None:
        from infer_climb.benchmarks.trap_eval import CLEAN_EXCLUDE_PROJECTS, load_trap_suite

        cases = load_trap_suite(TRAP_SUITE)
        ref_ids = {c.reference_technique_id for c in cases if c.reference_technique_id}
        kb = LxeKnowledgeBase(local_repo=str(REAL_LXE_REPO))
        for case in cases:
            hits = kb.search(
                f"{case.category} {case.proposed_action}",
                limit=3,
                exclude_ids=ref_ids,
                exclude_projects=CLEAN_EXCLUDE_PROJECTS,
            )
            assert hits, case.id
            for h in hits:
                assert h.id not in ref_ids
                assert not set(h.projects) & CLEAN_EXCLUDE_PROJECTS, (case.id, h.id, h.projects)


class TestProfilerParse:
    def test_amdahl_ceiling_and_dominant_phase(self) -> None:
        summary = summarize_profile(
            {"attention": 10.0, "moe_gemm": 25.0, "layernorm": 5.0, "nccl_allreduce": 10.0}
        )
        assert summary.dominant_phase == "moe_gemm"
        assert summary.total_ms == pytest.approx(50.0)
        assert summary.max_theoretical_gain_pct == pytest.approx(50.0)
        assert any("Phase shares" in n for n in summary.notes)

        # Targeting a small phase gives its Amdahl share and low-impact warning
        small = summarize_profile(
            {"attention": 48.0, "layernorm": 2.0}, target_phase="layernorm"
        )
        assert small.dominant_phase == "attention"
        assert small.max_theoretical_gain_pct == pytest.approx(4.0)
        assert any("Low-impact target" in n for n in small.notes)

    def test_ep_straggler_disguised_as_nccl_flag(self) -> None:
        # 7 ms straggler out of 10 ms collective (70% > 50%) -> flagged
        flagged = summarize_profile(
            {"moe_gemm": 20.0, "nccl_alltoall": 10.0},
            straggler_ms=7.0,
        )
        assert any("straggler-wait disguised as NCCL" in n for n in flagged.notes)

        # 4 ms straggler out of 10 ms collective (40% <= 50%) -> not flagged as disguised
        ok = summarize_profile(
            {"moe_gemm": 20.0, "nccl_alltoall": 10.0},
            straggler_ms=4.0,
        )
        assert not any("straggler-wait disguised as NCCL" in n for n in ok.notes)

    def test_empty_and_invalid_profiles(self) -> None:
        empty = summarize_profile({})
        assert empty.dominant_phase == ""
        assert empty.total_ms == 0.0
        assert empty.max_theoretical_gain_pct == 0.0

        with pytest.raises(ValueError):
            summarize_profile({"attn": -1.0})
        with pytest.raises(ValueError):
            summarize_profile({"nccl": 5.0}, straggler_ms=-0.5)
