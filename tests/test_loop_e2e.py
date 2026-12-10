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
from infer_climb.benchmarks.iso_bench import IsoBenchAdapter
from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter, generate_timing_harness
from infer_climb.benchmarks.trap_eval import load_trap_suite, run_trap_eval
from infer_climb.cli import app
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
from infer_climb.loop.trajectory import read_trajectory
from infer_climb.tools import LxeKnowledgeBase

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
    assert all("<hypothesis>" in p and "<bound>" in p for p in prompts.values())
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


def test_openai_compat_client_request_shape_and_key_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}},
        )

    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatClient("https://example.test", model="m", client=http)
    out = client.chat([{"role": "user", "content": "x"}], temperature=0.2, max_tokens=9)
    assert (out.text, out.prompt_tokens, out.completion_tokens) == ("hi", 7, 3)
    assert seen["url"] == "https://example.test/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-openai"
    assert seen["body"]["model"] == "m" and seen["body"]["max_tokens"] == 9

    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-key")  # takes priority
    client = OpenAICompatClient("https://example.test/v1/", model="m", client=http)
    client.chat([{"role": "user", "content": "x"}])
    assert seen["url"] == "https://example.test/v1/chat/completions" and seen["auth"] == "Bearer fw-key"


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


def test_kernel_bench_harness_and_adapter_with_injected_executor(tmp_path: Path) -> None:
    script = generate_timing_harness(tmp_path / "r.py", tmp_path / "b.py", tmp_path / "c.py")
    compile(script, "harness.py", "exec")
    assert "flush_buf.zero_()" in script and '("AB", "BA")' in script and "for seed in CFG" in script

    (tmp_path / "prob.py").write_text("class Model: ...\n")
    seen: dict = {}

    def fake(script_path: Path) -> dict:
        seen["script"] = script_path.read_text()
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
    assert "INFER_CLIMB_RESULT" in seen["script"]

    hack = adapter.evaluate(task, "import time\ntime.sleep(1)\n")
    assert not hack.lint.passed and not hack.kept
    wrong = KernelBenchAdapter(
        problems_dir=tmp_path,
        executor=lambda _p: {"pairs": [], "exactness": {"max_abs_err": 5.0, "rel_err": 0.9}},
    )
    assert not wrong.evaluate(task, "class ModelNew: ...\n").exactness.passed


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
