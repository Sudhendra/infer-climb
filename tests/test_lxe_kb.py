"""Unit tests for LxeKnowledgeBase (SQLite FTS5, markdown fallback, HTTP API) and profiler_parse."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from infer_climb.tools import (
    LxeKnowledgeBase,
    TechniqueHit,
    summarize_profile,
)

REAL_LXE_REPO = Path("/Users/sudhendrakambhamettu/.gemini/antigravity/scratch/inference-optimization")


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
        assert len(kb.search("straggler", hardware="B200")) == 1
        assert len(kb.search("straggler", hardware="H200")) == 0

        # Category filter
        assert len(kb.search("", category="moe")) == 1
        assert kb.search("", category="moe")[0].id == "ep-straggler-balance"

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
