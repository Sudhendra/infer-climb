"""Pure-httpx client for NaiveRT Ultrafast Studio (``/v1/agent`` SSE endpoint).

Supports the ``LLMClient`` protocol, enforces a strict thread-safe concurrency cap
(default ``max_concurrency=2``), parses Anthropic-style SSE events plus ``naivert.timings``
telemetry (on-device tok/s and speculative decoding tokens/round), and redacts key material
from all error messages.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import uuid
from typing import Any

import httpx

from infer_climb.loop.providers import _load_key_from_env, _redact_secret
from infer_climb.loop.runner import DEFAULT_MAX_TOKENS, LLMError, LLMResponse

DEFAULT_ULTRAFAST_URL = "https://ultrafast-api-prod.naiveai-dev.com/v1/agent"
_RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
_STOP_MAP = {
    "max_tokens": "length",
    "end_turn": "stop",
    "stop_sequence": "stop",
}


def _merge_messages_for_agent(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Fold system prompts into the first user turn and merge consecutive same-role turns.

    The NaiveRT ``/v1/agent`` endpoint does not accept a top-level ``system`` field or a
    ``system`` role inside ``messages``; prepending system instructions into the user turn
    preserves full context cleanly.
    """
    system_parts: list[str] = []
    turns: list[dict[str, str]] = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content") or ""
        if role == "system":
            if content:
                system_parts.append(content)
            continue
        mapped = "assistant" if role == "assistant" else "user"
        if turns and turns[-1]["role"] == mapped:
            prev = turns[-1]["content"]
            turns[-1]["content"] = f"{prev}\n\n{content}" if prev and content else (prev or content)
        else:
            turns.append({"role": mapped, "content": content})

    if system_parts:
        prefix = "\n\n".join(system_parts)
        if turns and turns[0]["role"] == "user":
            turns[0]["content"] = f"{prefix}\n\n{turns[0]['content']}" if turns[0]["content"] else prefix
        else:
            turns.insert(0, {"role": "user", "content": prefix})
    if not turns:
        turns = [{"role": "user", "content": ""}]
    return turns


class NaiveUltrafastClient:
    """Thread-safe pure-httpx SSE client for NaiveRT Ultrafast Studio (``naive-n0.5``)."""

    def __init__(
        self,
        model: str = "naive-n0.5",
        api_key: str | None = None,
        *,
        url: str | None = None,
        max_concurrency: int = 2,
        timeout: float = 180.0,
        max_retries: int = 6,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = "naive-n0.5" if model in ("naive-ultrafast", "naive-rt", "") else model
        self.api_key = api_key or _load_key_from_env("NAIVE_ULTRAFAST_API_KEY") or os.environ.get("NAIVE_ULTRAFAST_API_KEY")
        self.url = (url or DEFAULT_ULTRAFAST_URL).rstrip("/")
        self.max_concurrency = max(1, int(max_concurrency))
        self.timeout = timeout
        self.max_retries = max_retries
        self._sem = threading.Semaphore(self.max_concurrency)
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout)
        self._lock = threading.Lock()
        self.timings_history: list[dict[str, Any]] = []

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __repr__(self) -> str:
        return f"NaiveUltrafastClient(model={self.model!r}, url={self.url!r}, max_concurrency={self.max_concurrency})"

    @staticmethod
    def _backoff(attempt: int, retry_after: str | None = None) -> None:
        try:
            delay = float(retry_after) if retry_after else None
        except ValueError:
            delay = None
        if delay is None:
            delay = min(2.0**attempt, 30.0) * (0.5 + random.random())
        else:
            delay = max(0.0, delay) + random.random()
        time.sleep(delay)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        seed: int | None = None,
    ) -> LLMResponse:
        # /v1/agent rejects temperature and seed fields; kept in signature for LLMClient parity.
        del temperature, seed
        merged = _merge_messages_for_agent(messages)
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": merged,
            "stream": True,
            "web_tools": False,
            "code_tools": False,
            "canvas": False,
        }

        for attempt in range(self.max_retries + 1):
            final = attempt >= self.max_retries
            headers = {
                "Content-Type": "application/json",
                "X-Session-Id": f"ic-{uuid.uuid4().hex[:12]}",
                "User-Agent": "infer-climb/0.1",
            }
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            t0 = time.monotonic()
            ttft_s: float | None = None
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            usage: dict[str, Any] = {}
            timings: dict[str, Any] = {}
            stop_reason: str | None = None
            stream_err: str | None = None
            retry_after: str | None = None
            status_code: int | None = None

            try:
                with self._sem:
                    with self._client.stream("POST", self.url, headers=headers, json=body) as resp:
                        status_code = resp.status_code
                        retry_after = resp.headers.get("retry-after")
                        if status_code in _RETRY_STATUS and not final:
                            resp.read()
                        elif status_code >= 400:
                            err_body = _redact_secret(resp.read().decode("utf-8", errors="replace")[:500], self.api_key)
                            raise LLMError(f"HTTP {status_code} from {self.url}: {err_body}")
                        else:
                            for raw_line in resp.iter_lines():
                                line = raw_line.strip()
                                if not line or not line.startswith("data:"):
                                    continue
                                data_str = line[5:].strip()
                                if data_str == "[DONE]":
                                    break
                                try:
                                    ev = json.loads(data_str)
                                except ValueError:
                                    continue
                                if not isinstance(ev, dict):
                                    continue
                                if isinstance(ev.get("naivert"), dict):
                                    nt = ev["naivert"].get("timings")
                                    if isinstance(nt, dict):
                                        timings.update(nt)
                                    else:
                                        timings.update(ev["naivert"])
                                et = ev.get("type", "")
                                now = time.monotonic() - t0
                                if et == "message_start":
                                    u = (ev.get("message") or {}).get("usage")
                                    if isinstance(u, dict):
                                        usage.update(u)
                                elif et == "content_block_delta":
                                    delta = ev.get("delta") or {}
                                    th = delta.get("thinking")
                                    tx = delta.get("text")
                                    if th:
                                        if ttft_s is None:
                                            ttft_s = now
                                        thinking_parts.append(str(th))
                                    if tx:
                                        if ttft_s is None:
                                            ttft_s = now
                                        text_parts.append(str(tx))
                                elif et == "message_delta":
                                    u = ev.get("usage")
                                    if isinstance(u, dict):
                                        usage.update(u)
                                    sr = (ev.get("delta") or {}).get("stop_reason")
                                    if sr:
                                        stop_reason = str(sr)
                                elif et == "error":
                                    stream_err = _redact_secret(json.dumps(ev)[:500], self.api_key)
                                    break
            except httpx.TransportError as exc:
                if final:
                    msg = _redact_secret(f"{type(exc).__name__} after {attempt + 1} attempts: {exc}", self.api_key)
                    raise LLMError(msg) from exc
                self._backoff(attempt)
                continue

            if status_code in _RETRY_STATUS and not final:
                self._backoff(attempt, retry_after)
                continue
            if stream_err is not None:
                if final:
                    raise LLMError(f"Ultrafast stream error from {self.url}: {stream_err}")
                self._backoff(attempt)
                continue

            wall_s = time.monotonic() - t0
            in_toks = (
                int(usage.get("input_tokens") or 0)
                + int(usage.get("cache_creation_input_tokens") or 0)
                + int(usage.get("cache_read_input_tokens") or 0)
            )
            cached_toks = int(usage.get("cache_read_input_tokens") or 0)
            out_toks = int(usage.get("output_tokens") or 0)
            finish_reason = _STOP_MAP.get(stop_reason, stop_reason.lower()) if stop_reason else None

            if timings or out_toks:
                rec = {
                    "wall_s": round(wall_s, 3),
                    "ttft_ms": round((ttft_s or wall_s) * 1000.0, 1),
                    "prompt_tokens": in_toks,
                    "completion_tokens": out_toks,
                    "finish_reason": finish_reason,
                    "timings": timings,
                }
                with self._lock:
                    self.timings_history.append(rec)

            return LLMResponse(
                text="".join(text_parts),
                prompt_tokens=in_toks,
                completion_tokens=out_toks,
                reasoning_content="".join(thinking_parts) or None,
                finish_reason=finish_reason,
                reasoning_tokens=0,
                cached_tokens=cached_toks,
                wall_s=wall_s,
            )

        raise AssertionError("unreachable")  # pragma: no cover
