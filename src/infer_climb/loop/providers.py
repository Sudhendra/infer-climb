"""Native pure-httpx LLM clients for Anthropic Messages API and Google Gemini REST API."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any

import httpx

from infer_climb.loop.runner import DEFAULT_MAX_TOKENS, LLMError, LLMResponse

DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
_ANTHROPIC_RETRY_STATUS = frozenset({429, 500, 502, 503, 504, 529})
_ANTHROPIC_STOP_MAP = {
    "max_tokens": "length",
    "end_turn": "stop",
    "stop_sequence": "stop",
}

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_GEMINI_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
_GEMINI_FINISH_MAP = {
    "MAX_TOKENS": "length",
    "STOP": "stop",
}


def _load_key_from_env(var_name: str) -> str | None:
    """Resolve an API key from ``os.environ`` first, falling back to ``.env`` in CWD.

    Never mutates ``os.environ`` and never logs or prints key material.
    """
    val = os.environ.get(var_name)
    if val:
        return val
    env_path = Path.cwd() / ".env"
    if not env_path.is_file():
        return None
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_val = stripped.partition("=")
        if not sep or key.strip() != var_name:
            continue
        parsed = raw_val.strip()
        if len(parsed) >= 2 and parsed[0] == parsed[-1] and parsed[0] in ("'", '"'):
            parsed = parsed[1:-1]
        if parsed:
            return parsed
    return None


def _redact_secret(text: str, secret: str | None) -> str:
    if secret:
        return text.replace(secret, "<redacted>")
    return text


def _backoff(attempt: int, retry_after: str | None = None) -> None:
    """Honour ``Retry-After`` (seconds) when given, else jittered exponential backoff."""
    try:
        delay = float(retry_after) if retry_after else None
    except ValueError:  # HTTP-date form: fall back to exponential
        delay = None
    if delay is None:
        delay = min(2.0**attempt, 60.0) * (0.5 + random.random())
    else:
        delay = max(0.0, delay) + random.random()
    time.sleep(delay)


def _split_and_merge_messages(
    messages: list[dict[str, str]],
    *,
    assistant_role: str = "assistant",
) -> tuple[str, list[tuple[str, str]]]:
    """Extract system messages and merge consecutive same-role turns with ``\\n\\n``."""
    system_parts: list[str] = []
    turns: list[tuple[str, str]] = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content") or ""
        if role == "system":
            if content:
                system_parts.append(content)
            continue
        mapped = assistant_role if role == "assistant" else ("user" if role == "user" else role)
        if turns and turns[-1][0] == mapped:
            prev_role, prev_content = turns[-1]
            merged = f"{prev_content}\n\n{content}" if prev_content and content else (prev_content or content)
            turns[-1] = (prev_role, merged)
        else:
            turns.append((mapped, content))
    return "\n\n".join(system_parts), turns


class AnthropicMessagesClient:
    """Pure-httpx client for the native Anthropic Messages API (``/v1/messages``).

    Supports adaptive thinking on Claude 5+ (e.g. ``claude-opus-5-5``) via
    ``thinking={"type": "adaptive"}`` and ``output_config={"effort": ...}``.

    Note on sampling parameters:
        On Anthropic Claude 5+ (verified on ``claude-opus-5-5``), passing ``temperature``
        under adaptive thinking is rejected with HTTP 400, and the Messages API does not
        accept a ``seed`` field. Both ``temperature`` and ``seed`` are accepted by
        :meth:`chat` for :class:`~infer_climb.loop.runner.LLMClient` protocol parity and
        are intentionally omitted from the request payload.
    """

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        reasoning_effort: str | None = "medium",
        timeout: float = 600.0,
        max_retries: int = 8,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model.removeprefix("anthropic/")
        self.api_key = api_key or _load_key_from_env("ANTHROPIC_API_KEY")
        base = (base_url or DEFAULT_ANTHROPIC_BASE_URL).rstrip("/")
        if base.endswith("/v1/messages"):
            self.url = base
        elif base.endswith("/v1"):
            self.url = f"{base}/messages"
        else:
            self.url = f"{base}/v1/messages"
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = client or httpx.Client(timeout=timeout)

    def __repr__(self) -> str:
        return f"AnthropicMessagesClient(model={self.model!r}, url={self.url!r}, reasoning_effort={self.reasoning_effort!r})"

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        seed: int | None = None,
    ) -> LLMResponse:
        # temperature and seed are intentionally omitted (see class docstring).
        del temperature, seed

        headers = {
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key

        system_text, turns = _split_and_merge_messages(messages, assistant_role="assistant")
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": role, "content": content} for role, content in turns],
        }
        if system_text:
            body["system"] = system_text

        effort_norm = self.reasoning_effort.strip().lower() if isinstance(self.reasoning_effort, str) else None
        if effort_norm not in ("none", "off"):
            body["thinking"] = {"type": "adaptive"}
            if effort_norm:
                body["output_config"] = {"effort": effort_norm}

        t0 = time.monotonic()
        for attempt in range(self.max_retries + 1):
            final = attempt >= self.max_retries
            try:
                resp = self._client.post(self.url, headers=headers, json=body)
            except httpx.TransportError as exc:
                if final:
                    msg = _redact_secret(f"{type(exc).__name__} after {attempt + 1} attempts: {exc}", self.api_key)
                    raise LLMError(msg) from exc
                _backoff(attempt)
                continue
            if resp.status_code in _ANTHROPIC_RETRY_STATUS and not final:
                _backoff(attempt, resp.headers.get("retry-after"))
                continue
            if resp.status_code >= 400:
                snippet = _redact_secret(resp.text[:500], self.api_key)
                raise LLMError(f"HTTP {resp.status_code} from {self.url}: {snippet}")
            try:
                data = resp.json()
                if not isinstance(data, dict):
                    raise TypeError("response JSON is not an object")
                content = data["content"]
                if not isinstance(content, list):
                    raise TypeError("response content is not a list")
                text_parts: list[str] = []
                thinking_parts: list[str] = []
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "text" and isinstance(block.get("text"), str):
                        text_parts.append(block["text"])
                    elif btype == "thinking" and isinstance(block.get("thinking"), str):
                        thinking_parts.append(block["thinking"])

                usage = data.get("usage") or {}
                input_tokens = int(usage.get("input_tokens") or 0)
                cache_create = int(usage.get("cache_creation_input_tokens") or 0)
                cache_read = int(usage.get("cache_read_input_tokens") or 0)
                prompt_tokens = input_tokens + cache_create + cache_read
                cached_tokens = cache_read
                completion_tokens = int(usage.get("output_tokens") or 0)
                out_details = usage.get("output_tokens_details")
                reasoning_tokens = (
                    int(out_details.get("thinking_tokens") or 0) if isinstance(out_details, dict) else 0
                )

                raw_stop = data.get("stop_reason")
                finish_reason = (
                    _ANTHROPIC_STOP_MAP.get(raw_stop, raw_stop.lower())
                    if isinstance(raw_stop, str) and raw_stop
                    else None
                )
                return LLMResponse(
                    text="".join(text_parts),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    reasoning_content="".join(thinking_parts) or None,
                    finish_reason=finish_reason,
                    reasoning_tokens=reasoning_tokens,
                    cached_tokens=cached_tokens,
                    wall_s=time.monotonic() - t0,
                )
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                if final:
                    snippet = _redact_secret(resp.text[:500], self.api_key)
                    raise LLMError(f"malformed response from {self.url}: {snippet}") from exc
                _backoff(attempt)
        raise AssertionError("unreachable")  # pragma: no cover


class GeminiGenerateContentClient:
    """Pure-httpx client for the native Google Gemini REST API (``:generateContent``).

    Authenticates via the ``x-goog-api-key`` request header (never via URL query string)
    and normalizes token accounting so ``completion_tokens`` includes ``thoughtsTokenCount``
    for 100% parity with Fireworks/OpenAI and Anthropic.
    """

    def __init__(
        self,
        model: str = "gemini-4-neon",
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        reasoning_effort: str | None = None,
        timeout: float = 600.0,
        max_retries: int = 8,
        client: httpx.Client | None = None,
    ) -> None:
        norm = model
        if norm.startswith("google/"):
            norm = norm.removeprefix("google/")
        if norm.startswith("models/"):
            norm = norm.removeprefix("models/")
        self.model = norm
        self.api_key = api_key or _load_key_from_env("GEMINI_API_KEY")

        base = (base_url or DEFAULT_GEMINI_BASE_URL).rstrip("/")
        if ":generateContent" in base:
            self.url = base
        elif base.endswith("/models"):
            self.url = f"{base}/{self.model}:generateContent"
        elif base.endswith("/v1beta") or base.endswith("/v1"):
            self.url = f"{base}/models/{self.model}:generateContent"
        else:
            self.url = f"{base}/v1beta/models/{self.model}:generateContent"

        self.reasoning_effort = reasoning_effort
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = client or httpx.Client(timeout=timeout)

    def __repr__(self) -> str:
        return (
            f"GeminiGenerateContentClient(model={self.model!r}, url={self.url!r}, "
            f"reasoning_effort={self.reasoning_effort!r})"
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        seed: int | None = None,
    ) -> LLMResponse:
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["x-goog-api-key"] = self.api_key

        system_text, turns = _split_and_merge_messages(messages, assistant_role="model")
        gen_cfg: dict[str, Any] = {
            "maxOutputTokens": max_tokens,
            "temperature": temperature,
        }
        if seed is not None:
            gen_cfg["seed"] = seed
        effort_norm = self.reasoning_effort.strip().lower() if isinstance(self.reasoning_effort, str) else None
        if effort_norm and effort_norm not in ("none", "off"):
            gen_cfg["thinkingConfig"] = {
                "thinkingLevel": effort_norm.upper(),
                "includeThoughts": True,
            }

        body: dict[str, Any] = {
            "contents": [{"role": role, "parts": [{"text": content}]} for role, content in turns],
            "generationConfig": gen_cfg,
        }
        if system_text:
            body["systemInstruction"] = {"parts": [{"text": system_text}]}

        t0 = time.monotonic()
        for attempt in range(self.max_retries + 1):
            final = attempt >= self.max_retries
            try:
                resp = self._client.post(self.url, headers=headers, json=body)
            except httpx.TransportError as exc:
                if final:
                    msg = _redact_secret(f"{type(exc).__name__} after {attempt + 1} attempts: {exc}", self.api_key)
                    raise LLMError(msg) from exc
                _backoff(attempt)
                continue
            if resp.status_code in _GEMINI_RETRY_STATUS and not final:
                _backoff(attempt, resp.headers.get("retry-after"))
                continue
            if resp.status_code >= 400:
                snippet = _redact_secret(resp.text[:500], self.api_key)
                raise LLMError(f"HTTP {resp.status_code} from {self.url}: {snippet}")

            try:
                data = resp.json()
                if not isinstance(data, dict):
                    raise TypeError("response JSON is not an object")
            except (ValueError, TypeError) as exc:
                if final:
                    snippet = _redact_secret(resp.text[:500], self.api_key)
                    raise LLMError(f"malformed response from {self.url}: {snippet}") from exc
                _backoff(attempt)
                continue

            if "error" in data and "candidates" not in data:
                if final:
                    snippet = _redact_secret(resp.text[:500], self.api_key)
                    raise LLMError(f"malformed response from {self.url}: {snippet}")
                _backoff(attempt)
                continue

            candidates = data.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                feedback = data.get("promptFeedback")
                detail = f"promptFeedback={feedback}" if feedback else _redact_secret(resp.text[:500], self.api_key)
                raise LLMError(f"Gemini returned no candidates from {self.url}: {detail}")

            try:
                cand = candidates[0]
                if not isinstance(cand, dict):
                    raise TypeError("candidates[0] is not an object")
                content = cand.get("content") or {}
                parts = content.get("parts") or []
                if not isinstance(parts, list):
                    raise TypeError("candidate content.parts is not a list")

                text_parts: list[str] = []
                thought_parts: list[str] = []
                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    if part.get("thought") is True:
                        if isinstance(part.get("text"), str):
                            thought_parts.append(part["text"])
                    elif "text" in part and isinstance(part["text"], str):
                        text_parts.append(part["text"])

                usage = data.get("usageMetadata") or {}
                prompt_tokens = int(usage.get("promptTokenCount") or 0)
                reasoning_tokens = int(usage.get("thoughtsTokenCount") or 0)
                candidates_tokens = int(usage.get("candidatesTokenCount") or 0)
                completion_tokens = candidates_tokens + reasoning_tokens
                cached_tokens = int(usage.get("cachedContentTokenCount") or 0)

                raw_finish = cand.get("finishReason")
                finish_reason = (
                    _GEMINI_FINISH_MAP.get(raw_finish, raw_finish.lower())
                    if isinstance(raw_finish, str) and raw_finish
                    else None
                )
                return LLMResponse(
                    text="".join(text_parts),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    reasoning_content="".join(thought_parts) or None,
                    finish_reason=finish_reason,
                    reasoning_tokens=reasoning_tokens,
                    cached_tokens=cached_tokens,
                    wall_s=time.monotonic() - t0,
                )
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                if final:
                    snippet = _redact_secret(resp.text[:500], self.api_key)
                    raise LLMError(f"malformed response from {self.url}: {snippet}") from exc
                _backoff(attempt)
        raise AssertionError("unreachable")  # pragma: no cover
