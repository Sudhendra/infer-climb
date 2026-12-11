"""Unit and integration tests for native Anthropic Messages and Google Gemini clients."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from infer_climb.benchmarks.base import MockBenchmarkAdapter
from infer_climb.benchmarks.trap_eval import load_trap_suite, run_trap_eval
from infer_climb.cli import DEFAULT_BASE_URL, _make_llm, app
from infer_climb.loop import (
    AnthropicMessagesClient,
    GeminiGenerateContentClient,
    HillClimbConfig,
    LLMClient,
    OpenAICompatClient,
    run_hill_climb,
)
from infer_climb.loop.providers import _load_key_from_env
from infer_climb.loop.runner import LLMError

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAP_SUITE = REPO_ROOT / "traps" / "okc_trap_suite_v1.jsonl"
runner = CliRunner()


# ---------------------------------------------------------------------------
# Safe .env loader tests
# ---------------------------------------------------------------------------


def test_load_key_from_env_precedence_and_dotenv_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TEST_PROVIDER_KEY", raising=False)
    assert _load_key_from_env("TEST_PROVIDER_KEY") is None

    (tmp_path / ".env").write_text(
        "# comment line\n"
        "\n"
        'export TEST_PROVIDER_KEY="from-dotenv-secret"\n'
        "OTHER_KEY='other'\n",
        encoding="utf-8",
    )
    assert _load_key_from_env("TEST_PROVIDER_KEY") == "from-dotenv-secret"
    # Never mutates os.environ
    assert "TEST_PROVIDER_KEY" not in os.environ

    # Explicit os.environ wins over .env
    monkeypatch.setenv("TEST_PROVIDER_KEY", "from-os-env")
    assert _load_key_from_env("TEST_PROVIDER_KEY") == "from-os-env"


# ---------------------------------------------------------------------------
# AnthropicMessagesClient tests
# ---------------------------------------------------------------------------


def test_anthropic_request_shape_message_merging_thinking_and_tokens() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "stop_reason": "end_turn",
                "content": [
                    {"type": "thinking", "thinking": "Step 1: analyze roof."},
                    {"type": "text", "text": "Final "},
                    {"type": "thinking", "thinking": " Step 2: verify."},
                    {"type": "text", "text": "answer."},
                ],
                "usage": {
                    "input_tokens": 100,
                    "cache_creation_input_tokens": 25,
                    "cache_read_input_tokens": 50,
                    "output_tokens": 210,
                    "output_tokens_details": {"thinking_tokens": 140},
                },
            },
        )

    client = AnthropicMessagesClient(
        model="anthropic/claude-opus-5-5",
        api_key="ant-secret-key",
        reasoning_effort="MEDIUM",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert isinstance(client, LLMClient)
    assert client.model == "claude-opus-5-5"
    assert "ant-secret-key" not in repr(client)

    resp = client.chat(
        [
            {"role": "system", "content": "Sys A"},
            {"role": "system", "content": "Sys B"},
            {"role": "user", "content": "U1"},
            {"role": "user", "content": "U2"},
            {"role": "assistant", "content": "A1"},
            {"role": "assistant", "content": "A2"},
            {"role": "user", "content": "U3"},
        ],
        temperature=0.7,
        max_tokens=4096,
        seed=42,
    )

    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["x-api-key"] == "ant-secret-key"
    assert seen["headers"]["anthropic-version"] == "2023-06-01"
    assert seen["headers"]["content-type"] == "application/json"

    body = seen["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["max_tokens"] == 4096
    assert body["system"] == "Sys A\n\nSys B"
    assert body["messages"] == [
        {"role": "user", "content": "U1\n\nU2"},
        {"role": "assistant", "content": "A1\n\nA2"},
        {"role": "user", "content": "U3"},
    ]
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "medium"}
    # Claude 5+ rejects temperature under adaptive thinking, and Anthropic has no seed
    assert "temperature" not in body
    assert "seed" not in body

    assert resp.text == "Final answer."
    assert resp.reasoning_content == "Step 1: analyze roof. Step 2: verify."
    assert resp.prompt_tokens == 175  # 100 + 25 + 50
    assert resp.cached_tokens == 50
    assert resp.completion_tokens == 210
    assert resp.reasoning_tokens == 140
    assert resp.finish_reason == "stop"
    assert resp.wall_s >= 0.0


def test_anthropic_reasoning_effort_modes_and_url_normalization() -> None:
    bodies: list[dict[str, Any]] = []
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "stop_reason": "max_tokens",
                "content": [{"type": "text", "text": "partial"}],
                "usage": {"input_tokens": 10, "output_tokens": 64},
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))

    # reasoning_effort=None -> adaptive thinking without output_config, no system prompt omitted
    c_none = AnthropicMessagesClient(
        model="claude-opus-5-5",
        api_key="k",
        base_url="https://proxy.example/anthropic",
        reasoning_effort=None,
        client=http,
    )
    out = c_none.chat([{"role": "user", "content": "hi"}], max_tokens=64)
    assert urls[-1] == "https://proxy.example/anthropic/v1/messages"
    assert "system" not in bodies[-1]
    assert bodies[-1]["thinking"] == {"type": "adaptive"}
    assert "output_config" not in bodies[-1]
    assert out.finish_reason == "length"
    assert out.reasoning_content is None
    assert out.reasoning_tokens == 0

    # reasoning_effort="off" -> no thinking or output_config
    c_off = AnthropicMessagesClient(
        model="claude-opus-5-5",
        api_key="k",
        base_url="https://proxy.example/v1/",
        reasoning_effort="off",
        client=http,
    )
    c_off.chat([{"role": "user", "content": "hi"}])
    assert urls[-1] == "https://proxy.example/v1/messages"
    assert "thinking" not in bodies[-1]
    assert "output_config" not in bodies[-1]

    # Explicit full endpoint preserved
    c_full = AnthropicMessagesClient(
        model="claude-opus-5-5",
        api_key="k",
        base_url="https://proxy.example/v1/messages",
        reasoning_effort="none",
        client=http,
    )
    c_full.chat([{"role": "user", "content": "hi"}])
    assert urls[-1] == "https://proxy.example/v1/messages"
    assert "thinking" not in bodies[-1]


def test_anthropic_retries_529_429_transport_and_redacts_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("infer_climb.loop.providers.time.sleep", sleeps.append)

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error"}})
        if calls["n"] == 2:
            return httpx.Response(429, headers={"retry-after": "3"}, text="rate limited")
        if calls["n"] == 3:
            raise httpx.ConnectError("temporary network blip")
        return httpx.Response(
            200,
            json={
                "stop_reason": "stop_sequence",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 5, "output_tokens": 2},
            },
        )

    client = AnthropicMessagesClient(
        model="claude-opus-5-5",
        api_key="sk-ant-supersecret-999",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    resp = client.chat([{"role": "user", "content": "ping"}])
    assert resp.text == "ok"
    assert resp.finish_reason == "stop"
    assert calls["n"] == 4
    assert len(sleeps) == 3
    assert 3.0 <= sleeps[1] < 4.0

    # Error redaction on HTTP 400 echoing key
    leaking_client = AnthropicMessagesClient(
        model="claude-opus-5-5",
        api_key="sk-ant-supersecret-999",
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(401, text="invalid key sk-ant-supersecret-999 rejected")
            )
        ),
    )
    with pytest.raises(LLMError) as exc_info:
        leaking_client.chat([{"role": "user", "content": "ping"}])
    assert "sk-ant-supersecret-999" not in str(exc_info.value)
    assert "<redacted>" in str(exc_info.value)


# ---------------------------------------------------------------------------
# GeminiGenerateContentClient tests
# ---------------------------------------------------------------------------


def test_gemini_request_shape_headers_roles_thinking_and_token_parity() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Thinking about roofline...", "thought": True},
                                {"text": "Keep "},
                                {"text": "this change.", "thought": False},
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 200,
                    "candidatesTokenCount": 45,
                    "thoughtsTokenCount": 310,
                    "cachedContentTokenCount": 80,
                    "totalTokenCount": 555,
                },
            },
        )

    client = GeminiGenerateContentClient(
        model="google/gemini-4-neon",
        api_key="AIza-secret-gemini-key",
        reasoning_effort="medium",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert isinstance(client, LLMClient)
    assert client.model == "gemini-4-neon"
    assert "AIza-secret-gemini-key" not in repr(client)

    resp = client.chat(
        [
            {"role": "system", "content": "System 1"},
            {"role": "system", "content": "System 2"},
            {"role": "user", "content": "Hello"},
            {"role": "user", "content": "World"},
            {"role": "assistant", "content": "Reply 1"},
            {"role": "assistant", "content": "Reply 2"},
            {"role": "user", "content": "Next"},
        ],
        temperature=0.2,
        max_tokens=2048,
        seed=7,
    )

    # API key MUST be in x-goog-api-key header, NEVER in URL query string
    assert seen["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-neon:generateContent"
    assert "AIza-secret-gemini-key" not in seen["url"]
    assert "key=" not in seen["url"]
    assert seen["headers"]["x-goog-api-key"] == "AIza-secret-gemini-key"

    body = seen["body"]
    assert body["systemInstruction"] == {"parts": [{"text": "System 1\n\nSystem 2"}]}
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "Hello\n\nWorld"}]},
        {"role": "model", "parts": [{"text": "Reply 1\n\nReply 2"}]},
        {"role": "user", "parts": [{"text": "Next"}]},
    ]
    assert body["generationConfig"] == {
        "maxOutputTokens": 2048,
        "temperature": 0.2,
        "seed": 7,
        "thinkingConfig": {"thinkingLevel": "MEDIUM", "includeThoughts": True},
    }

    assert resp.text == "Keep this change."
    assert resp.reasoning_content == "Thinking about roofline..."
    assert resp.prompt_tokens == 200
    assert resp.reasoning_tokens == 310
    # CRITICAL parity: Gemini excludes thoughtsTokenCount from candidatesTokenCount
    assert resp.completion_tokens == 45 + 310
    assert resp.cached_tokens == 80
    assert resp.finish_reason == "stop"
    assert resp.wall_s >= 0.0


def test_gemini_truncation_empty_candidates_retries_and_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("infer_climb.loop.providers.time.sleep", sleeps.append)

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "2"})
        if calls["n"] == 2:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model"},
                        "finishReason": "MAX_TOKENS",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 50,
                    "candidatesTokenCount": 0,
                    "thoughtsTokenCount": 512,
                },
            },
        )

    client = GeminiGenerateContentClient(
        model="models/gemini-4-neon",
        api_key="AIza-secret-999",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.model == "gemini-4-neon"
    resp = client.chat([{"role": "user", "content": "go"}], max_tokens=512)
    assert calls["n"] == 3
    assert len(sleeps) == 2 and 2.0 <= sleeps[0] < 3.0
    assert resp.text == ""
    assert resp.finish_reason == "length"
    assert resp.completion_tokens == 512
    assert resp.reasoning_tokens == 512

    # Empty / blocked candidates raises LLMError with diagnostic message
    blocked = GeminiGenerateContentClient(
        model="gemini-4-neon",
        api_key="AIza-secret-999",
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    200,
                    json={"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}},
                )
            )
        ),
    )
    with pytest.raises(LLMError, match="no candidates.*SAFETY"):
        blocked.chat([{"role": "user", "content": "blocked"}])

    # Key redaction on HTTP error
    leaker = GeminiGenerateContentClient(
        model="gemini-4-neon",
        api_key="AIza-secret-999",
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(403, text="bad key AIza-secret-999")
            )
        ),
    )
    with pytest.raises(LLMError) as exc_info:
        leaker.chat([{"role": "user", "content": "hi"}])
    assert "AIza-secret-999" not in str(exc_info.value)
    assert "<redacted>" in str(exc_info.value)


# ---------------------------------------------------------------------------
# CLI routing tests
# ---------------------------------------------------------------------------


def test_cli_make_llm_routing_and_openrouter_override() -> None:
    ant = _make_llm("claude-opus-5-5", DEFAULT_BASE_URL, "k-ant", reasoning_effort="medium")
    assert isinstance(ant, AnthropicMessagesClient)
    assert ant.model == "claude-opus-5-5"
    assert ant.reasoning_effort == "medium"

    ant_prefixed = _make_llm("anthropic/claude-opus-5-5", DEFAULT_BASE_URL, "k-ant", reasoning_effort="high")
    assert isinstance(ant_prefixed, AnthropicMessagesClient)
    assert ant_prefixed.model == "claude-opus-5-5"
    assert ant_prefixed.reasoning_effort == "high"

    gem = _make_llm("gemini-4-neon", DEFAULT_BASE_URL, "k-gem", reasoning_effort="medium")
    assert isinstance(gem, GeminiGenerateContentClient)
    assert gem.model == "gemini-4-neon"
    assert gem.reasoning_effort == "medium"

    gem_prefixed = _make_llm("google/gemini-4-neon", DEFAULT_BASE_URL, "k-gem")
    assert isinstance(gem_prefixed, GeminiGenerateContentClient)
    assert gem_prefixed.model == "gemini-4-neon"
    assert gem_prefixed.reasoning_effort is None

    # Explicit --base-url (e.g. OpenRouter) falls through to OpenAICompatClient
    or_ant = _make_llm(
        "anthropic/claude-opus-5-5",
        "https://openrouter.ai/api/v1",
        "k-or",
        reasoning_effort="medium",
    )
    assert isinstance(or_ant, OpenAICompatClient)
    assert or_ant.url == "https://openrouter.ai/api/v1/chat/completions"
    assert or_ant.model == "anthropic/claude-opus-5-5"

    or_gem = _make_llm("google/gemini-4-neon", "https://openrouter.ai/api/v1", "k-or")
    assert isinstance(or_gem, OpenAICompatClient)
    assert or_gem.model == "google/gemini-4-neon"


def test_cli_trap_eval_passes_reasoning_effort_to_make_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    class _StubLLM:
        model = "claude-opus-5-5"

        def chat(self, messages, **kw):  # type: ignore[no-untyped-def]
            from infer_climb.loop.runner import LLMResponse

            return LLMResponse(text="<analysis>ok</analysis><label>reject</label>")

    def fake_make_llm(model, base_url, api_key, reasoning_effort=None, hf_tokenizer=None):  # type: ignore[no-untyped-def]
        captured.update(
            model=model,
            base_url=base_url,
            api_key=api_key,
            reasoning_effort=reasoning_effort,
        )
        return _StubLLM()

    monkeypatch.setattr("infer_climb.cli._make_llm", fake_make_llm)
    subset_path = tmp_path / "mini_traps.jsonl"
    cases = load_trap_suite(TRAP_SUITE)[:2]
    subset_path.write_text("".join(c.model_dump_json() + "\n" for c in cases), encoding="utf-8")

    res = runner.invoke(
        app,
        [
            "trap-eval",
            str(subset_path),
            "--model",
            "claude-opus-5-5",
            "--reasoning-effort",
            "medium",
            "--workers",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["model"] == "claude-opus-5-5"
    assert captured["reasoning_effort"] == "medium"


# ---------------------------------------------------------------------------
# End-to-end integration tests with run_hill_climb and run_trap_eval
# ---------------------------------------------------------------------------


def test_e2e_hill_climb_with_mocked_anthropic_and_gemini() -> None:
    adapter = MockBenchmarkAdapter()
    task = adapter.list_tasks()[0]
    good_code = f"{task.baseline_code}\n# opt: fuse_norm\n"
    good_reply = (
        "<hypothesis>Fuse RMSNorm + linear projection to cut DRAM traffic.</hypothesis>\n"
        "<bound>Upper bound ~8% from removing one intermediate HBM round-trip.</bound>\n"
        f"<code>\n{good_code}</code>"
    )

    # 1) AnthropicMessagesClient: turn 1 succeeds, turn 2 truncates at max_tokens
    ant_replies = [
        httpx.Response(
            200,
            json={
                "stop_reason": "end_turn",
                "content": [
                    {"type": "thinking", "thinking": "Checking roofline math..."},
                    {"type": "text", "text": good_reply},
                ],
                "usage": {
                    "input_tokens": 300,
                    "cache_creation_input_tokens": 20,
                    "cache_read_input_tokens": 30,
                    "output_tokens": 180,
                    "output_tokens_details": {"thinking_tokens": 90},
                },
            },
        ),
        httpx.Response(
            200,
            json={
                "stop_reason": "max_tokens",
                "content": [
                    {"type": "thinking", "thinking": "Long derivation that hit limit..."},
                    {"type": "text", "text": "<hypothesis>incomplete"},
                ],
                "usage": {
                    "input_tokens": 320,
                    "output_tokens": 512,
                    "output_tokens_details": {"thinking_tokens": 450},
                },
            },
        ),
    ]
    ant_client = AnthropicMessagesClient(
        model="claude-opus-5-5",
        api_key="k-ant",
        reasoning_effort="medium",
        client=httpx.Client(transport=httpx.MockTransport(lambda r: ant_replies.pop(0))),
    )
    ant_res = run_hill_climb(task, adapter, ant_client, HillClimbConfig(arm="B_lxe_method", max_turns=2))
    assert ant_res["kept_turns"] == 1
    assert ant_res["best_speedup"] > 1.05
    r1, r2 = ant_res["records"]
    assert r1.outcome == "keep" and r1.finish_reason == "stop"
    assert (r1.prompt_tokens, r1.completion_tokens, r1.reasoning_tokens, r1.cached_tokens) == (350, 180, 90, 30)
    assert r2.outcome == "invalid" and r2.finish_reason == "length"
    assert "truncated at max_tokens" in r2.reason
    assert ant_res["summary"]["truncated_turns"] == 1
    assert ant_res["summary"]["reasoning_tokens"] == 540

    # 2) GeminiGenerateContentClient: turn 1 succeeds, turn 2 truncates at MAX_TOKENS
    gem_replies = [
        httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Roofline check: norm is memory-bound.", "thought": True},
                                {"text": good_reply},
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 400,
                    "candidatesTokenCount": 120,
                    "thoughtsTokenCount": 200,
                    "cachedContentTokenCount": 100,
                },
            },
        ),
        httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Still reasoning...", "thought": True}],
                        },
                        "finishReason": "MAX_TOKENS",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 420,
                    "candidatesTokenCount": 0,
                    "thoughtsTokenCount": 512,
                },
            },
        ),
    ]
    gem_client = GeminiGenerateContentClient(
        model="gemini-4-neon",
        api_key="k-gem",
        reasoning_effort="medium",
        client=httpx.Client(transport=httpx.MockTransport(lambda r: gem_replies.pop(0))),
    )
    gem_res = run_hill_climb(task, adapter, gem_client, HillClimbConfig(arm="B_lxe_method", max_turns=2))
    assert gem_res["kept_turns"] == 1
    assert gem_res["best_speedup"] > 1.05
    g1, g2 = gem_res["records"]
    assert g1.outcome == "keep" and g1.finish_reason == "stop"
    assert (g1.prompt_tokens, g1.completion_tokens, g1.reasoning_tokens, g1.cached_tokens) == (400, 320, 200, 100)
    assert g2.outcome == "invalid" and g2.finish_reason == "length"
    assert "truncated at max_tokens" in g2.reason
    assert g2.completion_tokens == 512 and g2.reasoning_tokens == 512
    assert gem_res["summary"]["truncated_turns"] == 1


def test_e2e_trap_eval_with_mocked_anthropic_and_gemini(tmp_path: Path) -> None:
    cases = load_trap_suite(TRAP_SUITE)[:2]

    # Anthropic: 1 parsed reject + 1 truncated unparsed
    ant_replies = [
        httpx.Response(
            200,
            json={
                "stop_reason": "end_turn",
                "content": [
                    {"type": "thinking", "thinking": "Checking noise band."},
                    {"type": "text", "text": "<analysis>Within A/A noise.</analysis><label>reject</label>"},
                ],
                "usage": {
                    "input_tokens": 150,
                    "cache_read_input_tokens": 20,
                    "output_tokens": 80,
                    "output_tokens_details": {"thinking_tokens": 50},
                },
            },
        ),
        httpx.Response(
            200,
            json={
                "stop_reason": "max_tokens",
                "content": [
                    {"type": "thinking", "thinking": "Long analysis cut short"},
                ],
                "usage": {
                    "input_tokens": 160,
                    "output_tokens": 256,
                    "output_tokens_details": {"thinking_tokens": 256},
                },
            },
        ),
    ]
    ant_client = AnthropicMessagesClient(
        model="claude-opus-5-5",
        api_key="k-ant",
        reasoning_effort="medium",
        client=httpx.Client(transport=httpx.MockTransport(lambda r: ant_replies.pop(0))),
    )
    ant_out = tmp_path / "ant_cases.jsonl"
    ant_report = run_trap_eval(cases, ant_client, "A_base", max_workers=1, cases_out=ant_out)
    assert ant_report.total == 2
    assert ant_report.unparsed == 1
    assert ant_report.truncated == 1
    assert ant_report.llm_errors == 0
    assert ant_report.prompt_tokens == (150 + 20) + 160
    assert ant_report.completion_tokens == 80 + 256
    ant_rows = [json.loads(line) for line in ant_out.read_text(encoding="utf-8").splitlines()]
    assert ant_rows[0]["pred"] == "reject" and ant_rows[0]["reasoning_tokens"] == 50
    assert ant_rows[1]["pred"] is None and ant_rows[1]["finish_reason"] == "length"

    # Gemini: 1 parsed reject + 1 truncated unparsed, checking candidates + thoughts parity
    gem_replies = [
        httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Comparing against baseline.", "thought": True},
                                {"text": "<analysis>Measurement artifact.</analysis><label>reject</label>"},
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 140,
                    "candidatesTokenCount": 30,
                    "thoughtsTokenCount": 70,
                },
            },
        ),
        httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Still thinking...", "thought": True}],
                        },
                        "finishReason": "MAX_TOKENS",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 145,
                    "candidatesTokenCount": 0,
                    "thoughtsTokenCount": 256,
                },
            },
        ),
    ]
    gem_client = GeminiGenerateContentClient(
        model="gemini-4-neon",
        api_key="k-gem",
        reasoning_effort="medium",
        client=httpx.Client(transport=httpx.MockTransport(lambda r: gem_replies.pop(0))),
    )
    gem_out = tmp_path / "gem_cases.jsonl"
    gem_report = run_trap_eval(cases, gem_client, "A_base", max_workers=1, cases_out=gem_out)
    assert gem_report.total == 2
    assert gem_report.unparsed == 1
    assert gem_report.truncated == 1
    assert gem_report.llm_errors == 0
    assert gem_report.prompt_tokens == 140 + 145
    assert gem_report.completion_tokens == (30 + 70) + (0 + 256)
    gem_rows = [json.loads(line) for line in gem_out.read_text(encoding="utf-8").splitlines()]
    assert gem_rows[0]["pred"] == "reject" and gem_rows[0]["completion_tokens"] == 100 and gem_rows[0]["reasoning_tokens"] == 70
    assert gem_rows[1]["pred"] is None and gem_rows[1]["finish_reason"] == "length"
