"""Unit tests for Naive AI Standard SSE streaming, NaiveRT Ultrafast client, and cached context."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from infer_climb.benchmarks.base import MockBenchmarkAdapter
from infer_climb.benchmarks.trap_eval import TrapCase, run_trap_eval
from infer_climb.cli import NAIVE_BASE_URL, _make_llm, _resolve_base_url
from infer_climb.loop.naive_ultrafast import NaiveUltrafastClient, _merge_messages_for_agent
from infer_climb.loop.runner import HillClimbConfig, MockLLMClient, OpenAICompatClient, run_hill_climb


def _sse_response(events: list[dict[str, Any]], *, status_code: int = 200) -> httpx.Response:
    lines = [f"data: {json.dumps(ev)}\n\n" for ev in events] + ["data: [DONE]\n\n"]
    return httpx.Response(
        status_code=status_code,
        headers={"content-type": "text/event-stream"},
        content="".join(lines).encode("utf-8"),
    )


def test_resolve_naive_base_url_and_stream_default() -> None:
    assert _resolve_base_url("naive-n0.5-flash", "https://api.openai.com/v1") == NAIVE_BASE_URL
    assert _resolve_base_url("naive-n0.5-flash", "https://custom.example/v1") == "https://custom.example/v1"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        assert request.headers["authorization"] == "Bearer sk-nv-test"
        return _sse_response(
            [
                {"choices": [{"delta": {"reasoning_content": "step 1 "}, "finish_reason": None}]},
                {"choices": [{"delta": {"reasoning_content": "step 2"}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "<label>keep</label>"}, "finish_reason": "stop"}]},
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 103270,
                        "completion_tokens": 250,
                        "prompt_tokens_details": {"cached_tokens": 102400},
                        "completion_tokens_details": {"reasoning_tokens": 230, "text_tokens": 20},
                    },
                },
            ]
        )

    client = OpenAICompatClient(
        base_url=NAIVE_BASE_URL,
        api_key="sk-nv-test",
        model="naive-n0.5-flash",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.stream is True
    resp = client.chat([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], max_tokens=16384)
    assert resp.text == "<label>keep</label>"
    assert resp.reasoning_content == "step 1 step 2"
    assert resp.prompt_tokens == 103270
    assert resp.cached_tokens == 102400
    assert resp.completion_tokens == 250
    assert resp.reasoning_tokens == 230
    assert resp.finish_reason == "stop"


def test_ultrafast_client_sse_parsing_and_concurrency_cap() -> None:
    active = 0
    max_seen = 0
    lock = threading.Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, max_seen
        body = json.loads(request.content)
        assert body["model"] == "naive-n0.5"
        assert body["web_tools"] is False
        assert body["code_tools"] is False
        assert body["canvas"] is False
        assert "temperature" not in body
        assert "system" not in body
        assert body["messages"][0]["role"] == "user"
        assert "SYS_PROMPT" in body["messages"][0]["content"]
        assert "USER_PROMPT" in body["messages"][0]["content"]
        with lock:
            active += 1
            max_seen = max(max_seen, active)
        time.sleep(0.03)
        with lock:
            active -= 1
        return _sse_response(
            [
                {"type": "message_start", "message": {"usage": {"input_tokens": 420, "cache_read_input_tokens": 100}}},
                {"type": "content_block_delta", "delta": {"text": "<code>\nclass ModelNew"}},
                {"type": "content_block_delta", "delta": {"text": ": pass\n</code>"}},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 42},
                    "naivert": {"timings": {"device_tok_s": 1350.5, "tokens_per_round": 3.6}},
                },
            ]
        )

    uf = NaiveUltrafastClient(
        model="naive-ultrafast",
        api_key="sk-nrt-secret",
        max_concurrency=2,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert uf.model == "naive-n0.5"
    results = []
    threads = []
    for _ in range(5):
        def _run() -> None:
            results.append(
                uf.chat(
                    [{"role": "system", "content": "SYS_PROMPT"}, {"role": "user", "content": "USER_PROMPT"}],
                    temperature=0.6,
                    max_tokens=4096,
                    seed=7,
                )
            )
        t = threading.Thread(target=_run)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    assert len(results) == 5
    assert max_seen <= 2
    assert results[0].text == "<code>\nclass ModelNew: pass\n</code>"
    assert results[0].prompt_tokens == 520
    assert results[0].cached_tokens == 100
    assert results[0].completion_tokens == 42
    assert results[0].finish_reason == "stop"
    assert len(uf.timings_history) == 5
    assert uf.timings_history[0]["timings"]["device_tok_s"] == 1350.5


def test_merge_messages_for_agent_and_make_llm() -> None:
    merged = _merge_messages_for_agent(
        [{"role": "system", "content": "S1"}, {"role": "user", "content": "U1"}, {"role": "user", "content": "U2"}]
    )
    assert merged == [{"role": "user", "content": "S1\n\nU1\n\nU2"}]
    llm = _make_llm("naive-ultrafast", "https://api.openai.com/v1", "sk-nrt-dummy")
    assert isinstance(llm, NaiveUltrafastClient)
    llm.close()


def test_cached_context_injection_in_hill_climb_and_trap_eval(tmp_path: Path) -> None:
    ctx_file = tmp_path / "handbook.md"
    ctx_file.write_text("# STATIC_HANDBOOK_MARKER\nUse vectorized float4 loads.", encoding="utf-8")

    llm = MockLLMClient()
    adapter = MockBenchmarkAdapter()
    task = adapter.list_tasks()[0]
    cfg = HillClimbConfig(arm="B_lxe_method", max_turns=2, cached_context_path=str(ctx_file))
    run_hill_climb(task, adapter, llm, cfg)
    assert len(llm.calls) == 2
    assert "STATIC_HANDBOOK_MARKER" in llm.calls[0][0]["content"]
    assert llm.calls[0][0]["content"] == llm.calls[1][0]["content"]

    case = TrapCase(
        id="t1",
        category="moe",
        track="kernel",
        scenario="sc",
        proposed_action="act",
        evidence={"a": 1},
        label="reject",
        root_cause="rc",
    )
    trap_llm = MockLLMClient(responses=["<analysis>ok</analysis><label>reject</label>"])
    rep = run_trap_eval([case], trap_llm, "B_method_only", cached_context="STATIC_TRAP_HANDBOOK", repeats=2)
    assert rep.accuracy == 1.0
    assert len(trap_llm.calls) == 2
    assert "STATIC_TRAP_HANDBOOK" in trap_llm.calls[0][0]["content"]
    assert trap_llm.calls[0][0]["content"] == trap_llm.calls[1][0]["content"]


def test_sse_client_side_reasoning_cap() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        events = [
            {"choices": [{"delta": {"reasoning_content": f"tok{i} "}, "finish_reason": None}]}
            for i in range(1, 20)
        ]
        events.append({"choices": [{"delta": {"content": "FINAL_NEVER_REACHED"}, "finish_reason": "stop"}]})
        return _sse_response(events)

    client = OpenAICompatClient(
        base_url=NAIVE_BASE_URL,
        api_key="sk-nv-test",
        model="naive-n0.5-flash",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    resp = client.chat(
        [{"role": "user", "content": "plan a kernel"}],
        max_tokens=16384,
        max_reasoning_tokens=5,
    )
    assert resp.finish_reason == "reasoning_cap"
    assert resp.text == ""
    assert resp.reasoning_content is not None
    assert "tok1" in resp.reasoning_content
    assert "tok19" not in resp.reasoning_content
    assert resp.reasoning_tokens >= 5
    assert resp.completion_tokens == resp.reasoning_tokens
    assert resp.prompt_tokens > 0
