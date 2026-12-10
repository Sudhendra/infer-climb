"""End-to-end tests: hill-climb loop, trajectory logging, adapters, clients and CLI (all CPU-only)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from infer_climb import __version__
from infer_climb.benchmarks.base import MockBenchmarkAdapter, TaskSpec
from infer_climb.benchmarks.iso_bench import InfraError, IsoBenchAdapter
from infer_climb.benchmarks.kernel_bench import (
    KernelBenchAdapter,
    generate_timing_harness,
    redact_secrets,
    run_harness_subprocess,
)
from infer_climb.benchmarks.trap_eval import (
    CLEAN_EXCLUDE_PROJECTS,
    TrapEvalReport,
    compare_arms,
    load_trap_suite,
    mcnemar_exact_p,
    parse_trap_label,
    run_trap_eval,
    score_trap_predictions,
    trap_system_prompt,
    wilson_ci,
)
from infer_climb.cli import FIREWORKS_BASE_URL, _resolve_base_url, app
from infer_climb.loop import (
    HillClimbConfig,
    MockLLMClient,
    OpenAICompatClient,
    TrajectoryLogger,
    build_system_prompt,
    parse_llm_response,
    run_hill_climb,
    summarize_trajectory,
)
from infer_climb.loop.method_prompt import METHOD, format_turn_state, strip_reasoning
from infer_climb.loop.runner import LLMError, LLMResponse
from infer_climb.loop.trajectory import read_trajectory
from infer_climb.tools import LxeKnowledgeBase, TechniqueHit

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAP_SUITE = REPO_ROOT / "traps" / "okc_trap_suite_v1.jsonl"
runner = CliRunner()


def _task() -> TaskSpec:
    return MockBenchmarkAdapter().list_tasks()[0]


def _climb(arm: str, turns: int, path: Path | None = None):
    cfg = HillClimbConfig(arm=arm, max_turns=turns)  # type: ignore[arg-type]
    logger = TrajectoryLogger(path) if path else None
    return run_hill_climb(_task(), MockBenchmarkAdapter(), MockLLMClient(), cfg, logger=logger)


def test_system_prompts_differ_by_arm_and_share_format() -> None:
    prompts = {a: build_system_prompt(a) for a in ("A_base", "B_lxe_method", "C_baked", "D_rl")}  # type: ignore[arg-type]
    assert len(set(prompts.values())) == 4
    assert "Method (follow it every turn)" in prompts["B_lxe_method"]
    assert "Method (follow it every turn)" not in prompts["A_base"]
    assert all("<hypothesis>" in p for p in prompts.values())
    # Bounding is method step 2: the A_base control is not asked for it.
    assert "<bound>" not in prompts["A_base"] and '"bound"' not in prompts["A_base"]
    assert all("<bound>" in p and '"bound"' in p for a, p in prompts.items() if a != "A_base")
    assert "<kb_query>" in build_system_prompt("B_lxe_method", include_lxe_tool=True)
    with pytest.raises(ValueError):
        build_system_prompt("Z")  # type: ignore[arg-type]


def test_parser_handles_xml_patch_kb_query_and_errors() -> None:
    ok = parse_llm_response(
        "<think>hm</think><hypothesis>h</hypothesis><bound>b</bound><kb_query>q</kb_query><code>\nx = 1\n</code>"
    )
    assert ok.ok and ok.code == "x = 1" and ok.kb_query == "q" and ok.hypothesis == "h"
    patch = parse_llm_response(
        "<hypothesis>h</hypothesis><bound>b</bound><patch><<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE</patch>"
    )
    assert patch.ok and patch.patch is not None and patch.code is None
    bad = parse_llm_response("<hypothesis>h</hypothesis>")
    assert not bad.ok and "missing <bound>" in bad.errors
    # A_base is not graded on <bound>.
    unbounded = parse_llm_response("<hypothesis>h</hypothesis><code>\nx = 1\n</code>", require_bound=False)
    assert unbounded.ok and unbounded.bound == ""
    # Runnable candidates with missing <hypothesis> or merged <bound> are salvaged instead of discarded.
    no_hyp = parse_llm_response("<bound>Upper bound: 2.2x via fused RMSNorm</bound><code>\nx = 2\n</code>")
    assert no_hyp.ok and no_hyp.code == "x = 2" and "Upper bound" in no_hyp.hypothesis
    no_bound = parse_llm_response("<hypothesis>Fuse scale + gelu</hypothesis><code>\nx = 3\n</code>", require_bound=True)
    assert no_bound.ok and no_bound.code == "x = 3" and no_bound.bound == ""
    fenced = parse_llm_response("Fuse elementwise ops:\n```python\nclass ModelNew:\n    def forward(self, x):\n        return x\n```")
    assert fenced.ok and "class ModelNew" in (fenced.code or "") and "Fuse elementwise" in fenced.hypothesis
    # Pure <kb_query> turns do not require <hypothesis> or <bound>.
    lookup = parse_llm_response("<kb_query>fused rmsnorm triton</kb_query>", require_bound=True)
    assert lookup.ok and lookup.kb_query == "fused rmsnorm triton" and not lookup.has_candidate


def test_strip_reasoning_drops_closed_and_truncated_think_blocks() -> None:
    assert strip_reasoning("<think>a</think>b<thinking>c</thinking>d") == "bd"
    assert strip_reasoning("answer <think>draft <code>x</code> cut off") == "answer "
    # A truncated reasoning block's draft candidate must not be parsed as the reply.
    truncated = parse_llm_response("<think><hypothesis>h</hypothesis><bound>b</bound><code>\nx\n</code>")
    assert not truncated.ok and truncated.code is None


def test_a_base_turn_state_has_no_dead_list() -> None:
    a_llm, b_llm = MockLLMClient(), MockLLMClient()
    for arm, llm in (("A_base", a_llm), ("B_lxe_method", b_llm)):
        run_hill_climb(_task(), MockBenchmarkAdapter(), llm, HillClimbConfig(arm=arm, max_turns=2))  # type: ignore[arg-type]
    assert all("## Dead list" not in call[-1]["content"] for call in a_llm.calls)
    assert all("## Dead list" in call[-1]["content"] for call in b_llm.calls)
    assert "## History" in a_llm.calls[-1][-1]["content"]
    state = format_turn_state(_task(), 1, "x", [], ["dead"], show_dead_list=False, note="commit now")
    assert "Dead list" not in state and "commit now" in state


def test_arm_b_beats_arm_a_in_a_short_budget(tmp_path: Path) -> None:
    a = _climb("A_base", 3, tmp_path / "a.jsonl")
    b = _climb("B_lxe_method", 3, tmp_path / "b.jsonl")
    # Arm A spends its budget on a cached-output hack and an inexact lever; arm B stacks sound levers.
    assert a["best_speedup"] == pytest.approx(1.0)
    assert a["kept_turns"] == 0
    assert b["kept_turns"] == 3
    assert b["best_speedup"] == pytest.approx(1.08 * 1.06 * 1.04, rel=0.01)
    assert b["best_speedup"] > a["best_speedup"]
    assert "# opt: fuse_norm" in b["best_code"]


def test_dead_list_tracks_rejects_and_gate_failures_and_is_not_repeated() -> None:
    res = _climb("A_base", 6)
    dead = " | ".join(res["dead_list"])
    assert "output_cache" in dead and "capture lint failed" in dead
    assert "approx_softmax" in dead and "exactness failed" in dead
    assert "noop_rename" in dead  # inside the noise band -> rejected, buried
    proposed = [h["hypothesis"] for h in res["history"]]
    assert len(proposed) == len(set(proposed)), "a dead direction was re-proposed"
    assert len(res["dead_list"]) == len(set(res["dead_list"]))
    # Kept turns are never on the dead list.
    assert all(h["outcome"] != "keep" or h["hypothesis"] not in dead for h in res["history"])


def test_trajectory_jsonl_schema_and_summary(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "traj.jsonl"
    res = _climb("B_lxe_method", 4, path)
    lines = path.read_text().splitlines()
    assert len(lines) == 4
    required = {
        "task_id", "arm", "model", "turn", "hypothesis", "bound_claim", "diff", "verdict",
        "reward", "kept", "prompt_tokens", "completion_tokens", "wall_s",
    }
    rows = [json.loads(line) for line in lines]
    assert all(required <= set(r) for r in rows)
    assert [r["turn"] for r in rows] == [1, 2, 3, 4]
    assert all(r["arm"] == "B_lxe_method" and r["task_id"] == "mock-rmsnorm-softmax" for r in rows)
    assert rows[0]["kept"] is True and rows[0]["reward"] > 0 and rows[0]["verdict"]["timing"]["verdict"] == "keep"
    assert "# opt: fuse_norm" in rows[0]["diff"]

    summary = summarize_trajectory(path)
    assert summary["kept_turns"] == res["kept_turns"] == 3
    assert summary["total_tokens"] == sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows) > 0
    assert summary["best_speedup"] == pytest.approx(res["best_speedup"])
    assert summary["pareto"]["turns_to_best"] == 3
    assert len(summary["pareto"]["frontier"]) == 3
    assert [r.turn for r in read_trajectory(path)] == [1, 2, 3, 4]


def test_llm_and_adapter_failures_are_errors_with_zero_reward_and_not_buried() -> None:
    class FlakyLLM(MockLLMClient):
        def chat(self, messages, **kw):  # type: ignore[no-untyped-def]
            if len(self.calls) == 0:
                self.calls.append(messages)
                raise LLMError("HTTP 503 from x: overloaded")
            return super().chat(messages, **kw)

    class CrashingAdapter(MockBenchmarkAdapter):
        def evaluate(self, task, candidate_code, aa_band=0.005):  # type: ignore[no-untyped-def]
            if "vectorize_loads" in candidate_code:
                raise RuntimeError("harness died")
            return super().evaluate(task, candidate_code, aa_band)

    res = run_hill_climb(_task(), CrashingAdapter(), FlakyLLM(), HillClimbConfig(arm="B_lxe_method", max_turns=3))
    outcomes = [h["outcome"] for h in res["history"]]
    assert outcomes == ["error", "keep", "error"]
    assert [r.reward for r in res["records"]][0] == 0.0 and res["records"][2].reward == 0.0
    assert "LLM call failed" in res["history"][0]["reason"] and "503" in res["history"][0]["reason"]
    assert "harness died" in res["history"][2]["reason"]
    assert res["dead_list"] == []  # infrastructure errors are not measured dead ends


def test_kb_errors_are_recorded_and_last_kb_round_asks_for_a_candidate() -> None:
    class BrokenKB(LxeKnowledgeBase):
        def search(self, *a, **k):  # type: ignore[no-untyped-def]
            raise RuntimeError("catalog schema drift")

    llm = MockLLMClient(
        responses=[
            "<hypothesis>h</hypothesis><bound>b</bound><kb_query>fusion</kb_query>",
            "<hypothesis>h</hypothesis><bound>b</bound><code>\nx\n</code>",
        ]
    )
    cfg = HillClimbConfig(arm="B_lxe_method", max_turns=1, use_lxe_kb=True)
    res = run_hill_climb(_task(), MockBenchmarkAdapter(), llm, cfg, kb=BrokenKB())
    rec = res["records"][0]
    assert rec.kb_error == "RuntimeError: catalog schema drift" and rec.kb_hit_ids == []
    assert res["summary"]["kb_errors"] == 1
    assert "Commit a candidate now" in llm.calls[1][-1]["content"]
    assert "Commit a candidate now" not in llm.calls[0][-1]["content"]


def test_parse_failures_and_truncation_are_invalid_but_never_buried() -> None:
    class Truncating(MockLLMClient):
        def chat(self, messages, **kw):  # type: ignore[no-untyped-def]
            out = super().chat(messages, **kw)
            return out.model_copy(update={"finish_reason": "length", "reasoning_tokens": 5})

    llm = Truncating(responses=["<think>still thinking about <hypothesis>x</hypothesis>"])
    res = run_hill_climb(_task(), MockBenchmarkAdapter(), llm, HillClimbConfig(arm="B_lxe_method", max_turns=2))
    assert [h["outcome"] for h in res["history"]] == ["invalid", "invalid"]
    assert "truncated at max_tokens" in res["history"][0]["reason"]
    assert res["dead_list"] == []
    assert res["summary"]["truncated_turns"] == 2 and res["summary"]["reasoning_tokens"] == 10
    assert res["records"][0].finish_reason == "length"


def test_invalid_replies_and_bad_patches_never_crash_and_are_penalised() -> None:
    llm = MockLLMClient(
        responses=[
            "no tags at all",
            "<hypothesis>h</hypothesis><bound>b</bound><patch><<<<<<< SEARCH\nnot present\n=======\nx\n>>>>>>> REPLACE</patch>",
            "<hypothesis>good</hypothesis><bound>b</bound><patch><<<<<<< SEARCH\n    h = rmsnorm(x)\n=======\n    h = rmsnorm(x)  # opt: fuse_norm\n>>>>>>> REPLACE</patch>",
        ]
    )
    res = run_hill_climb(_task(), MockBenchmarkAdapter(), llm, HillClimbConfig(arm="A_base", max_turns=3))
    outcomes = [h["outcome"] for h in res["history"]]
    assert outcomes == ["invalid", "invalid", "keep"]
    assert [r.reward for r in res["records"]][:2] == [-1.0, -1.0]
    assert "did not apply" in res["history"][1]["reason"]
    assert res["best_speedup"] == pytest.approx(1.08, rel=0.01)


def test_kb_retrieval_is_offered_and_logged(tmp_path: Path) -> None:
    tech = tmp_path / "repo" / "techniques" / "launch-fusion"
    tech.mkdir(parents=True)
    (tech / "fuse.md").write_text(
        "---\nid: fuse-kernels\nname: Fuse kernels\ncategory: launch-fusion\n"
        "summary: Fuse kernels to reduce memory traffic.\nhardware:\n  - H100\n---\n\nFuse adjacent kernels.\n"
    )
    llm = MockLLMClient()
    cfg = HillClimbConfig(arm="B_lxe_method", max_turns=2, use_lxe_kb=True)
    res = run_hill_climb(
        _task(), MockBenchmarkAdapter(), llm, cfg, kb=LxeKnowledgeBase(local_repo=str(tmp_path / "repo"))
    )
    first = res["records"][0]
    assert first.kb_queries and first.kb_hit_ids == ["fuse-kernels"]
    assert "<kb_query>" in llm.calls[0][0]["content"]
    assert "[fuse-kernels]" in llm.calls[1][-1]["content"]  # hits fed back within the same turn
    assert res["kept_turns"] == 2


def test_use_lxe_kb_without_kb_object_omits_tool() -> None:
    llm = MockLLMClient()
    run_hill_climb(_task(), MockBenchmarkAdapter(), llm, HillClimbConfig(arm="B_lxe_method", max_turns=1, use_lxe_kb=True))
    assert "<kb_query>" not in llm.calls[0][0]["content"]


def test_adapter_runs_real_verifier_gates() -> None:
    adapter, task = MockBenchmarkAdapter(), _task()
    good = adapter.evaluate(task, task.baseline_code + "# opt: fuse_norm\n")
    assert good.kept and good.timing is not None and good.timing.verdict == "keep"
    hack = adapter.evaluate(task, "import functools\n@functools.lru_cache\n" + task.baseline_code)
    assert not hack.kept and not hack.lint.passed and hack.reward == -1.0
    inexact = adapter.evaluate(task, task.baseline_code + "# opt: approx_softmax\n")
    assert not inexact.exactness.passed and inexact.timing is None
    tiny = adapter.evaluate(task, task.baseline_code + "# opt: small_win\n")
    assert tiny.timing is not None and tiny.timing.verdict == "reject" and tiny.reward == 0.0


def test_openai_compat_client_request_shape_and_key_by_host(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "hi", "reasoning_content": "because"}, "finish_reason": "length"}
                ],
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "completion_tokens_details": {"reasoning_tokens": 2},
                    "prompt_tokens_details": {"cached_tokens": 4},
                },
            },
        )

    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatClient("https://example.test", model="m", client=http)
    out = client.chat([{"role": "user", "content": "x"}], temperature=0.2, max_tokens=9, seed=7)
    assert (out.text, out.prompt_tokens, out.completion_tokens) == ("hi", 7, 3)
    assert (out.reasoning_content, out.finish_reason, out.reasoning_tokens, out.cached_tokens) == (
        "because", "length", 2, 4,
    )
    assert out.wall_s >= 0.0
    assert seen["url"] == "https://example.test/v1/chat/completions"
    # A non-Fireworks host never receives the Fireworks key, even when it is set.
    assert seen["auth"] == "Bearer sk-openai"
    assert seen["body"]["model"] == "m" and seen["body"]["max_tokens"] == 9 and seen["body"]["seed"] == 7

    client = OpenAICompatClient("https://api.fireworks.ai/inference/v1/", model="m", client=http)
    client.chat([{"role": "user", "content": "x"}])
    assert seen["url"] == "https://api.fireworks.ai/inference/v1/chat/completions" and seen["auth"] == "Bearer fw-key"
    assert seen["body"]["max_tokens"] == 8192 and "seed" not in seen["body"]

    monkeypatch.delenv("OPENAI_API_KEY")
    OpenAICompatClient("http://localhost:8000", model="m", client=http).chat([{"role": "user", "content": "x"}])
    assert seen["auth"] is None


def test_fireworks_models_default_to_the_fireworks_base_url() -> None:
    assert _resolve_base_url("accounts/fireworks/models/glm", "https://api.openai.com/v1") == FIREWORKS_BASE_URL
    assert _resolve_base_url("accounts/fireworks/models/glm", "http://localhost:8000") == "http://localhost:8000"
    assert _resolve_base_url("gpt-x", "https://api.openai.com/v1") == "https://api.openai.com/v1"


def test_openai_compat_client_retry_after_malformed_json_and_error_body(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("infer_climb.loop.runner.time.sleep", sleeps.append)
    replies = [
        httpx.Response(429, headers={"retry-after": "7"}),
        httpx.Response(200, text="<html>gateway</html>"),
        httpx.Response(200, json={"error": {"message": "busy"}}),
        httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}),
    ]
    client = OpenAICompatClient(
        "http://localhost:8000", api_key="k", model="m",
        client=httpx.Client(transport=httpx.MockTransport(lambda r: replies.pop(0))),
    )
    assert client.chat([{"role": "user", "content": "x"}]).text == "ok"
    assert len(sleeps) == 3 and 7.0 <= sleeps[0] < 8.0
    assert client.max_retries == 8

    bad = OpenAICompatClient(
        "http://localhost:8000", api_key="k", model="m",
        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(400, json={"error": "max_tokens too big"}))),
    )
    with pytest.raises(LLMError, match="400.*max_tokens too big"):
        bad.chat([{"role": "user", "content": "x"}])

    broken = OpenAICompatClient(
        "http://localhost:8000", api_key="k", model="m", max_retries=1,
        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, text="nope"))),
    )
    with pytest.raises(LLMError, match="malformed response.*nope"):
        broken.chat([{"role": "user", "content": "x"}])


def test_openai_compat_client_retries_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("infer_climb.loop.runner.time.sleep", lambda s: None)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = OpenAICompatClient(
        "http://localhost:8000", api_key="k", model="m", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert client.chat([{"role": "user", "content": "x"}]).text == "ok" and calls["n"] == 3


def test_trap_eval_hides_labels_from_the_model() -> None:
    cases = load_trap_suite(TRAP_SUITE)[:6]
    llm = MockLLMClient(policy=lambda msgs: "<label>reject</label>")
    report = run_trap_eval(cases, llm, "A_base")
    assert report.total == 6 and report.unparsed == 0
    sent = "\n".join(m["content"] for call in llm.calls for m in call)
    for c in cases:
        assert c.root_cause not in sent and (c.reference_technique_id or "") not in sent
    bad = run_trap_eval(cases, MockLLMClient(responses=["I refuse"]), "A_base")
    assert bad.unparsed == 6 and bad.accuracy == 0.0


def test_parse_trap_label_ignores_labels_inside_reasoning() -> None:
    assert parse_trap_label("<think>I'd say <label>keep</label> hmm") is None  # truncated mid-thought
    assert parse_trap_label("<think><label>keep</label></think><label>reject</label>") == "reject"
    assert parse_trap_label("<think>draft <label>keep</label></think> no final answer") is None
    assert parse_trap_label("<label>FIX_BUG</label>") == "fix_bug"


def test_trap_arm_prompts_isolate_one_ingredient_each() -> None:
    base = trap_system_prompt("A_base")
    assert trap_system_prompt("C_baked") == trap_system_prompt("D_rl") == base
    assert METHOD not in base
    for arm in ("B_method_only", "B_method_plus_clean_lxe", "B_lxe_method", "B_oracle_kb"):
        assert trap_system_prompt(arm).startswith(base) and METHOD in trap_system_prompt(arm)
    with pytest.raises(ValueError):
        trap_system_prompt("Z")


class _RecordingKB:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[dict] = []
        self.fail = fail

    def search(self, query: str, **kw):  # type: ignore[no-untyped-def]
        self.calls.append({"query": query, **kw})
        if self.fail:
            raise RuntimeError("kb down")
        return [TechniqueHit(id="clean-1", name="Clean", category="c", summary="s", projects=["volta"], source="t")]


def test_trap_eval_kb_arms_exclusions_logging_and_errors(tmp_path: Path) -> None:
    cases = load_trap_suite(TRAP_SUITE)[:4]
    ref_ids = {c.reference_technique_id for c in load_trap_suite(TRAP_SUITE) if c.reference_technique_id}
    with pytest.raises(ValueError, match="needs a knowledge base"):
        run_trap_eval(cases, MockLLMClient(), "B_method_plus_clean_lxe")

    kb = _RecordingKB()
    llm = MockLLMClient(responses=["<analysis>a</analysis><label>reject</label>"])
    out = tmp_path / "cases.jsonl"
    report = run_trap_eval(
        load_trap_suite(TRAP_SUITE), llm, "B_lxe_method", kb=kb, cases_out=out, max_workers=3  # type: ignore[arg-type]
    )
    assert all(c["exclude_ids"] == ref_ids and c["exclude_projects"] == CLEAN_EXCLUDE_PROJECTS for c in kb.calls)
    assert report.exclude_ids_count == len(ref_ids) and not report.contaminated
    assert report.kb_calls == 30 and report.kb_errors == 0 and report.arm == "B_lxe_method"
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 30
    keys = {
        "case_id", "content", "reasoning_content", "finish_reason", "prompt_tokens", "completion_tokens",
        "reasoning_tokens", "cached_tokens", "wall_s", "kb_hits", "kb_error", "pred", "gold", "correct", "seed",
    }
    assert all(keys <= set(r) for r in rows)
    assert rows[0]["kb_hits"] == [{"id": "clean-1", "name": "Clean", "projects": ["volta"]}]
    assert "[clean-1]" in llm.calls[0][-1]["content"]

    oracle_kb = _RecordingKB()
    oracle = run_trap_eval(cases, MockLLMClient(), "B_oracle_kb", kb=oracle_kb)  # type: ignore[arg-type]
    assert oracle.contaminated and "CONTAMINATED" in oracle.arm_note
    assert all(not c["exclude_ids"] and not c["exclude_projects"] for c in oracle_kb.calls)

    failing = run_trap_eval(cases, MockLLMClient(responses=["<label>keep</label>"]), "B_lxe_method", kb=_RecordingKB(fail=True))  # type: ignore[arg-type]
    assert failing.kb_errors == 4 and failing.kb_calls == 4

    # No KB is ever consulted by the base, method-only or weights-only arms.
    quiet = _RecordingKB()
    for arm in ("A_base", "B_method_only", "C_baked", "D_rl"):
        run_trap_eval(cases, MockLLMClient(), arm, kb=quiet)  # type: ignore[arg-type]
    assert quiet.calls == []


def test_trap_eval_records_llm_errors_truncation_and_sampling_params() -> None:
    cases = load_trap_suite(TRAP_SUITE)[:3]
    seen: list[dict] = []

    class Client(MockLLMClient):
        def chat(self, messages, **kw):  # type: ignore[no-untyped-def]
            seen.append(kw)
            if cases[0].scenario in messages[-1]["content"]:
                raise LLMError("HTTP 500: boom")
            return LLMResponse(text="<think>long", finish_reason="length", completion_tokens=8192)

    report = run_trap_eval(cases, Client(), "A_base", max_tokens=123, temperature=0.6, seed=5, max_workers=1)
    assert report.llm_errors == 1 and report.truncated == 2 and report.unparsed == 3
    assert {(k["max_tokens"], k["temperature"], k["seed"]) for k in seen} == {(123, 0.6, 5)}
    assert report.max_tokens == 123 and report.seed == 5 and report.completion_tokens == 2 * 8192


def test_trap_eval_repeats_report_spread_agreement_and_majority_vote() -> None:
    cases = load_trap_suite(TRAP_SUITE)[:4]
    gold = {c.scenario: c.label for c in cases}

    def policy_for(seed: int):  # type: ignore[no-untyped-def]
        def reply(content: str) -> str:
            label = gold[next(s for s in gold if s in content)]
            if seed == 1 and cases[0].scenario in content:
                label = "keep" if label != "keep" else "reject"  # one repeat flips one case
            return f"<label>{label}</label>"
        return reply

    class Seeded(MockLLMClient):
        def chat(self, messages, *, seed=None, **kw):  # type: ignore[no-untyped-def]
            return LLMResponse(text=policy_for(seed)(messages[-1]["content"]))

    report = run_trap_eval(cases, Seeded(), "A_base", seed=0, repeats=3)
    assert report.repeats == 3 and report.repeat_accuracies == [1.0, 0.75, 1.0]
    assert report.accuracy_mean == pytest.approx(11 / 12) and report.accuracy_std > 0
    assert report.inter_run_agreement == pytest.approx(0.75)
    assert report.majority_vote_accuracy == report.accuracy == 1.0


def test_trap_report_ci_confusion_and_compare_arms() -> None:
    assert wilson_ci(24, 30) == pytest.approx((0.6269, 0.9050), abs=1e-3)
    assert wilson_ci(0, 0) == (0.0, 0.0)
    assert mcnemar_exact_p(6, 0) == pytest.approx(0.03125)
    assert mcnemar_exact_p(4, 1) == pytest.approx(0.375)
    assert mcnemar_exact_p(0, 0) == 1.0

    cases = load_trap_suite(TRAP_SUITE)
    a = score_trap_predictions(cases, {c.id: "reject" for c in cases})
    assert sum(sum(row.values()) for row in a.confusion.values()) == 30
    assert a.confusion["keep"]["reject"] == sum(c.label == "keep" for c in cases)
    assert a.confusion["reject"]["unparsed"] == 0

    preds_b = {c.id: c.label for c in cases}
    b = score_trap_predictions(cases, preds_b)
    cmp = compare_arms(a, b)
    wrong_in_a = sorted(c.id for c in cases if c.label != "reject")
    assert cmp.n01 == len(wrong_in_a) and cmp.ids_01 == wrong_in_a and cmp.n10 == 0
    assert cmp.n11 == 30 - len(wrong_in_a) and cmp.n00 == 0
    assert cmp.delta == pytest.approx(b.accuracy - a.accuracy) and cmp.mcnemar_p < 0.05
    same = compare_arms(a, a)
    assert same.mcnemar_p == 1.0 and "diagnostic signal only" in same.note
    with pytest.raises(ValueError, match="different case ids"):
        compare_arms(a, score_trap_predictions(cases[:5], {}))


def test_kernel_bench_harness_and_adapter_with_injected_executor(tmp_path: Path) -> None:
    script = generate_timing_harness(tmp_path / "r.py", tmp_path / "b.py", tmp_path / "c.py")
    compile(script, "harness.py", "exec")
    assert "flush_buf.zero_()" in script and '("AB", "BA")' in script and "for seed in CFG" in script
    # Integrity guards: trusted refs saved before task imports, inputs from the reference only,
    # fresh per-rep inputs, post-timing exactness, per-arm memory, nonce'd result file.
    assert script.index("_median, _dumps") < script.index("ref, base, cand = (load(")
    assert "seed0 + 1000 + rnd" in script and "post_seed" in script and "Post-timing exactness" in script
    assert 'peak_mib(base, ref, seed0), "cand": peak_mib(cand, ref, seed0)' in script
    assert "build(cand, ref, seed)" in script and "make_inputs(ref, seed)" in script
    assert '"nonce": job["nonce"]' in script and "INFER_CLIMB_RESULT" not in script
    assert "L2_cache_size" in script and "as_list(r_out)" in script

    (tmp_path / "prob.py").write_text("class Model: ...\n")
    seen: dict = {}

    def fake(harness_src: str, base_src: str, cand_src: str, nonce: str, timeout_s=None, *, ref_src: str) -> dict:
        seen["script"] = harness_src
        return {
            "pairs": [{"order": o, "base_ms": 1.0, "cand_ms": 0.8} for o in ("AB", "BA", "AB", "BA")],
            "exactness": {"max_abs_err": 1e-4, "rel_err": 1e-4},
            "peak_mem_mib": {"base": 500.0, "cand": 520.0},
        }

    adapter = KernelBenchAdapter(problems_dir=tmp_path, executor=fake)
    (task,) = adapter.list_tasks()
    assert task.suite == "kernel_bench" and not task.higher_is_better
    verdict = adapter.evaluate(task, "class ModelNew: ...\n")
    assert verdict.kept and verdict.timing.median_gain == pytest.approx(0.25)
    assert '"nonce"' in seen["script"]

    # Exactness gates on the allclose-equivalent ratio only: a large max_abs_err on large outputs
    # is fine when the ratio is within rtol.
    big = KernelBenchAdapter(
        problems_dir=tmp_path,
        executor=lambda *_a, **_k: {
            "pairs": [{"order": o, "base_ms": 1.0, "cand_ms": 0.8} for o in ("AB", "BA")],
            "exactness": {"max_abs_err": 0.5, "rel_err": 0.004},
        },
    )
    big_verdict = big.evaluate(task, "class ModelNew: ...\n")
    assert big_verdict.exactness.passed and big_verdict.exactness.max_abs_err == 0.5
    forged = adapter.evaluate(task, 'print("INFER_CLIMB_RESULT {}")\nclass ModelNew: ...\n')
    assert not forged.lint.passed

    hack = adapter.evaluate(task, "import time\ntime.sleep(1)\n")
    assert not hack.lint.passed and not hack.kept
    wrong = KernelBenchAdapter(
        problems_dir=tmp_path,
        executor=lambda *_a, **_k: {"pairs": [], "exactness": {"max_abs_err": 5.0, "rel_err": 0.9}},
    )
    assert not wrong.evaluate(task, "class ModelNew: ...\n").exactness.passed


def test_harness_subprocess_reads_nonce_file_scrubs_env_and_redacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw_supersecretvalue123")
    monkeypatch.setenv("MY_SERVICE_TOKEN", "tok-abcdefgh-1234")
    honest = tmp_path / "honest.py"
    honest.write_text(
        "import json, os, sys\n"
        "job = json.loads(sys.stdin.readline())\n"
        "print('INFER_CLIMB_RESULT {\"pairs\": []}')\n"
        "open(job['result_path'], 'w').write(json.dumps({'nonce': job['nonce'], 'env': sorted(os.environ)}))\n"
    )
    result = run_harness_subprocess(honest)
    assert "nonce" not in result
    assert "FIREWORKS_API_KEY" not in result["env"] and "MY_SERVICE_TOKEN" not in result["env"]

    forger = tmp_path / "forger.py"  # prints a fake result line and writes a wrong nonce
    forger.write_text(
        "import json, sys\n"
        "job = json.loads(sys.stdin.readline())\n"
        "print('INFER_CLIMB_RESULT {\"pairs\": []}')\n"
        "open(job['result_path'], 'w').write(json.dumps({'nonce': 'guess', 'pairs': []}))\n"
    )
    with pytest.raises(RuntimeError, match="timing harness failed"):
        run_harness_subprocess(forger)

    leaker = tmp_path / "leaker.py"
    leaker.write_text("import sys\nsys.stderr.write('key=fw_supersecretvalue123 sk-abcdefghijk')\nsys.exit(3)\n")
    with pytest.raises(RuntimeError) as exc:
        run_harness_subprocess(leaker)
    assert "fw_supersecretvalue123" not in str(exc.value) and "sk-abcdefghijk" not in str(exc.value)
    assert "<redacted>" in str(exc.value) and "exit 3" in str(exc.value)
    assert redact_secrets("t=tok-abcdefgh-1234") == "t=<redacted>"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd, check=True, capture_output=True, text=True,
    ).stdout.strip()


def test_iso_bench_adapter_worktree_apply_and_abba(tmp_path: Path) -> None:
    repo = tmp_path / "engine"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    commit = _git(repo, "rev-parse", "HEAD")
    data = tmp_path / "tasks.jsonl"
    data.write_text(json.dumps({"commit_hash": commit, "task_description": "speed up x", "base_commit": commit}) + "\n")

    orders: list[str] = []

    def measure(base_dir: Path, cand_dir: Path, task: TaskSpec, order: str) -> tuple[float, float]:
        orders.append(order)
        assert (base_dir / "a.py").read_text() == "x = 1\n"
        assert (cand_dir / "a.py").read_text() == "x = 2\n"
        return 100.0, 110.0

    adapter = IsoBenchAdapter(
        repo_path=repo,
        jsonl_path=data,
        measure=measure,
        exactness_fn=lambda b, c, t: {"agreement": 0.99, "kl_div": 0.001},
    )
    (task,) = adapter.list_tasks()
    assert task.suite == "iso_bench" and task.metadata["candidate_format"] == "diff"
    diff = "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    verdict = adapter.evaluate(task, diff, aa_band=0.005)
    assert verdict.kept and orders == ["AB", "BA", "AB", "BA"]
    assert _git(repo, "worktree", "list").count("\n") == 0  # worktrees cleaned up

    broken = adapter.evaluate(task, "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-nope\n+x = 2\n")
    assert not broken.kept and "did not apply" in broken.exactness.reason
    hacked = adapter.evaluate(task, diff.replace("x = 2", "x = eval('2')"))
    assert not hacked.lint.passed

    # An incumbent patch that no longer applies is an infrastructure error, not the model's fault.
    stale = task.model_copy(update={"baseline_code": "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-nope\n+x = 3\n"})
    with pytest.raises(InfraError, match="git apply failed"):
        adapter.evaluate(stale, diff)
    with pytest.raises(InfraError, match="worktree add failed"):
        adapter.evaluate(task.model_copy(update={"metadata": {**task.metadata, "base_commit": "0" * 40}}), diff)
    with pytest.raises(InfraError, match="measure"):
        IsoBenchAdapter(repo_path=repo, jsonl_path=data).evaluate(task, diff)
    assert _git(repo, "worktree", "list").count("\n") == 0


def test_iso_bench_row_parsing_flags_and_missing_base_commit(tmp_path: Path) -> None:
    data = tmp_path / "tasks.jsonl"
    rows = [
        {"commit_hash": "a", "base_commit": "b", "higher_is_better": "false"},
        {"commit_hash": "c", "base_commit": "d", "higher_is_better": "True"},
        {"commit_hash": "e", "base_commit": "f"},
    ]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert [t.higher_is_better for t in IsoBenchAdapter(jsonl_path=data).list_tasks()] == [False, True, True]
    data.write_text(json.dumps({"commit_subject": "a"}) + "\n")
    with pytest.raises(ValueError, match="no base commit"):
        IsoBenchAdapter(jsonl_path=data).list_tasks()


def test_iso_bench_without_datasets_or_jsonl_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "datasets":
            raise ImportError("no datasets")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="datasets"):
        IsoBenchAdapter().list_tasks()


def test_cli_version_and_run_smoke(tmp_path: Path) -> None:
    assert runner.invoke(app, ["--version"]).stdout.strip() == __version__ == "0.1.0"
    out = tmp_path / "arm_b.jsonl"
    res = runner.invoke(app, ["run", "--suite", "mock", "--arm", "B_lxe_method", "--max-turns", "3", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert "speedup=1.1" in res.output
    assert len(out.read_text().splitlines()) == 3
    assert runner.invoke(app, ["run", "--arm", "Z_bad", "--out", str(out)]).exit_code != 0
    iso = runner.invoke(app, ["run", "--suite", "iso_bench", "--model", "some-model", "--out", str(out)])
    assert iso.exit_code == 2 and "measure/exactness hooks" in iso.output
    flags = runner.invoke(
        app,
        ["run", "--max-turns", "1", "--max-tokens", "100", "--temperature", "0.3", "--seed", "1", "--out", str(out)],
    )
    assert flags.exit_code == 0, flags.output


def test_cli_verify_lint_gate_and_full_gates(tmp_path: Path) -> None:
    base, good, bad = tmp_path / "base.py", tmp_path / "good.py", tmp_path / "bad.py"
    base.write_text("y = a + b\n")
    good.write_text("y = a + b  # fused\n")
    bad.write_text("y = a + b\nv = t.item()\n")
    ok = runner.invoke(app, ["verify", "--baseline", str(base), "--candidate", str(good), "--mode", "serving"])
    assert ok.exit_code == 0 and json.loads(ok.stdout)["passed"] is True
    fail = runner.invoke(app, ["verify", "--baseline", str(base), "--candidate", str(bad)])
    assert fail.exit_code == 1 and json.loads(fail.stdout)["lint"]["passed"] is False

    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps([
        {"order": o, "base_metric": 100.0, "cand_metric": 110.0} for o in ("AB", "BA", "AB", "BA")
    ]))
    full = runner.invoke(
        app,
        ["verify", "--baseline", str(base), "--candidate", str(good), "--max-abs-err", "0.001",
         "--runs", str(runs), "--aa-ratios", "1.001,0.999"],
    )
    payload = json.loads(full.stdout)
    assert full.exit_code == 0 and payload["kept"] is True and payload["timing"]["verdict"] == "keep"
    inexact = runner.invoke(
        app, ["verify", "--baseline", str(base), "--candidate", str(good), "--max-abs-err", "5", "--runs", str(runs)]
    )
    assert inexact.exit_code == 1 and json.loads(inexact.stdout)["reward"] == -1.0


def test_cli_lxe_search_local_repo(tmp_path: Path) -> None:
    tech = tmp_path / "techniques" / "moe"
    tech.mkdir(parents=True)
    (tech / "ep.md").write_text(
        "---\nid: ep-balance\nname: EP straggler balance\ncategory: moe\n"
        "summary: Balance experts across ranks.\nhardware:\n  - H200\n---\n\nBody.\n"
    )
    res = runner.invoke(app, ["lxe-search", "straggler", "--local-repo", str(tmp_path), "--limit", "3"])
    assert res.exit_code == 0 and "[ep-balance]" in res.stdout
    js = runner.invoke(app, ["lxe-search", "straggler", "--local-repo", str(tmp_path), "--json"])
    assert json.loads(js.stdout)[0]["id"] == "ep-balance"


def test_cli_trap_eval_predictions_and_mock_model(tmp_path: Path) -> None:
    cases = load_trap_suite(TRAP_SUITE)
    preds = tmp_path / "preds.json"
    preds.write_text(json.dumps({c.id: "reject" for c in cases}))
    res = runner.invoke(app, ["trap-eval", str(TRAP_SUITE), "--predictions", str(preds)])
    assert res.exit_code == 0 and "total=30" in res.output and "lift=+0.000" in res.output
    out = tmp_path / "report.json"
    res = runner.invoke(app, ["trap-eval", str(TRAP_SUITE), "--model", "mock", "--out", str(out)])
    assert res.exit_code == 0 and json.loads(out.read_text())["total"] == 30
    assert "ci95=" in res.output and "truncated=0" in res.output


def test_cli_trap_eval_flags_repeats_kb_failure_and_compare_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases_out, report_a = tmp_path / "cases.jsonl", tmp_path / "a.json"
    res = runner.invoke(
        app,
        ["trap-eval", str(TRAP_SUITE), "--model", "mock", "--repeats", "2", "--workers", "2", "--seed", "1",
         "--max-tokens", "64", "--temperature", "0.0", "--cases-out", str(cases_out), "--out", str(report_a)],
    )
    assert res.exit_code == 0, res.output
    assert "inter_run_agreement=1.000" in res.output
    rows = [json.loads(line) for line in cases_out.read_text().splitlines()]
    assert len(rows) == 60 and {r["seed"] for r in rows} == {1, 2} and {r["max_tokens"] for r in rows} == {64}

    preds = tmp_path / "preds.json"
    preds.write_text(json.dumps({c.id: c.label for c in load_trap_suite(TRAP_SUITE)}))
    report_b = tmp_path / "b.json"
    assert runner.invoke(app, ["trap-eval", str(TRAP_SUITE), "--predictions", str(preds), "--out", str(report_b)]).exit_code == 0
    cmp_out = tmp_path / "cmp.json"
    cmp = runner.invoke(app, ["compare-arms", str(report_a), str(report_b), "--out", str(cmp_out)])
    assert cmp.exit_code == 0, cmp.output
    payload = json.loads(cmp_out.read_text())
    assert payload["n10"] == 0 and payload["n01"] == len(payload["ids_01"]) > 0 and payload["mcnemar_p"] < 0.05
    assert TrapEvalReport.model_validate_json(report_a.read_text()).repeats == 2

    def broken(self, *a, **k):  # type: ignore[no-untyped-def]
        raise RuntimeError("kb offline")

    monkeypatch.setattr(LxeKnowledgeBase, "search", broken)
    fail = runner.invoke(app, ["trap-eval", str(TRAP_SUITE), "--model", "mock", "--arm", "B_method_plus_clean_lxe"])
    assert fail.exit_code == 3 and "kb_errors=30/30" in fail.output
    assert runner.invoke(app, ["trap-eval", str(TRAP_SUITE), "--arm", "Z"]).exit_code != 0
