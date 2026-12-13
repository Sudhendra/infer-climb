"""Drop-in LLMClient backed by Fireworks Serverless Training API's SamplingClient.

Allows evaluating any saved LoRA snapshot (``train-wreck/run-.../ckpt-...``) directly
on ``infer-climb run`` and ``infer-climb trap-eval`` with ~12s cold-start and $0
dedicated GPU cost — works identically for both ``glm-5p3-flash`` and ``inkling-2-small``.
"""

from __future__ import annotations

import re
import time
from typing import Any

import fireworks.training.sdk as sdk

from infer_climb.loop.runner import LLMError, LLMResponse
from infer_climb.train.fireworks_smoke import (
    SERVERLESS_TRAINING_URL,
    detect_model_family,
    load_chat_tokenizer,
    normalize_reasoning_effort,
    resolve_hf_tokenizer,
)

_INKLING_BLOCK_RE = re.compile(
    r"(?:<\|message_model\|>)?(<\|content_thinking\|>|<\|content_text\|>)"
    r"(.*?)"
    r"(?=<\|end_message\|>|<\|message_model\|>|<\|content_thinking\|>|<\|content_text\|>|<\|content_model_end_sampling\|>|\Z)",
    re.DOTALL,
)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def parse_sampler_uri(uri: str, hf_tokenizer: str | None = None) -> tuple[str, str]:
    """Parse ``fw-sampler://[family_or_repo::]<snapshot>`` into ``(snapshot_path, hf_tokenizer_repo)``.

    Examples:
        - ``fw-sampler://train-wreck/run-1/ckpt`` -> ``("train-wreck/run-1/ckpt", "zai-org/GLM-5.3-Flash")``
        - ``fw-sampler://inkling::train-wreck/run-1/ckpt`` -> ``("train-wreck/run-1/ckpt", "thinkingmachines/Inkling-2-Small")``
        - ``fw-sampler://train-wreck/run-1/inkling-smoke-2`` -> ``("train-wreck/run-1/inkling-smoke-2", "thinkingmachines/Inkling-2-Small")``
    """
    raw = uri.removeprefix("fw-sampler://").strip()
    prefix: str | None = None
    if "::" in raw:
        prefix, snap = raw.split("::", 1)
        prefix = prefix.strip()
        snap = snap.strip()
    else:
        snap = raw

    if hf_tokenizer:
        resolved_tok = resolve_hf_tokenizer(hf_tokenizer=hf_tokenizer)
    elif prefix:
        resolved_tok = resolve_hf_tokenizer(hf_tokenizer=prefix)
    else:
        resolved_tok = resolve_hf_tokenizer(base_model=snap)
    return snap, resolved_tok


def split_reasoning_and_content(decoded: str, *, starts_in_think: bool = True) -> tuple[str, str]:
    """Split raw decoded completion into ``(reasoning_content, content)`` across model families.

    - GLM-5.3-Flash (``starts_in_think=True``): prompt ends with ``<think>``, so completion
      starts inside reasoning and closes with ``</think>``.
    - Inkling-2-Small (``starts_in_think=False``): completion uses
      ``<|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>...<|end_message|>``.
    - Generic ``<think>...</think>`` models (``starts_in_think=False``): extracts think blocks.

    In all truncated-reasoning cases (no visible text after reasoning), returns ``content``
    prefixed with an unclosed ``<think>`` so downstream ``strip_reasoning()`` detects
    truncation instead of harvesting draft code.
    """
    if starts_in_think:
        end_tag = "</think>"
        idx = decoded.find(end_tag)
        if idx != -1:
            reasoning = decoded[:idx].strip()
            content = decoded[idx + len(end_tag) :].strip()
            return reasoning, content
        return decoded.strip(), f"<think>{decoded}"

    # Inkling-2-Small structured special-token blocks
    if (
        "<|content_thinking|>" in decoded
        or "<|content_text|>" in decoded
        or "<|message_model|>" in decoded
    ):
        thinking_parts: list[str] = []
        text_parts: list[str] = []
        for tag, body in _INKLING_BLOCK_RE.findall(decoded):
            if tag == "<|content_thinking|>":
                thinking_parts.append(body.strip())
            elif tag == "<|content_text|>":
                text_parts.append(body.strip())
        reasoning = "\n\n".join(p for p in thinking_parts if p).strip()
        content = "\n".join(p for p in text_parts if p).strip()
        if thinking_parts and not text_parts:
            return reasoning, f"<think>{reasoning}"
        return reasoning, content

    # Generic <think>...</think> when prompt did not open <think>
    if "<think>" in decoded:
        if "</think>" in decoded:
            thoughts = [m.strip() for m in _THINK_BLOCK_RE.findall(decoded) if m.strip()]
            content = _THINK_BLOCK_RE.sub("", decoded).strip()
            return "\n\n".join(thoughts), content
        after = decoded.split("<think>", 1)[1].strip()
        return after, decoded

    return "", decoded.strip()


def _split_think_prefix(decoded: str) -> tuple[str, str]:
    """Backward-compatible GLM-5.3-Flash splitter (prompt ended with ``<think>``)."""
    return split_reasoning_and_content(decoded, starts_in_think=True)


def parse_tinker_uri(uri: str, hf_tokenizer: str | None = None) -> tuple[str, str | None]:
    """Parse ``tinker://[family_or_repo::]<path>`` into ``(model_ref, hf_tokenizer_repo_or_None)``.

    Examples:
        - ``tinker://run-1/weights/ckpt`` -> ``("tinker://run-1/weights/ckpt", None)``
        - ``tinker://inkling::run-1/weights/ckpt`` -> ``("tinker://run-1/weights/ckpt", "thinkingmachines/Inkling-2-Small")``
        - ``tinker://run-1/weights/ckpt`` with ``hf_tokenizer="inkling"`` -> ``("tinker://run-1/weights/ckpt", "thinkingmachines/Inkling-2-Small")``
        - ``tinker://base::thinkingmachines/Inkling-2-Small`` -> ``("thinkingmachines/Inkling-2-Small", "thinkingmachines/Inkling-2-Small")``
    """
    raw = uri.strip()
    if raw.startswith("tinker://"):
        body = raw.removeprefix("tinker://").strip()
        if "::" in body:
            prefix, rest = body.split("::", 1)
            prefix = prefix.strip()
            rest = rest.strip()
            if prefix.lower() == "base":
                return rest, resolve_hf_tokenizer(base_model=rest, hf_tokenizer=hf_tokenizer)
            model_ref = rest if rest.startswith("tinker://") else f"tinker://{rest}"
            resolved = resolve_hf_tokenizer(hf_tokenizer=hf_tokenizer or prefix)
            return model_ref, resolved
        if hf_tokenizer:
            return raw, resolve_hf_tokenizer(hf_tokenizer=hf_tokenizer)
        if "inkling" in body.lower() or "glm" in body.lower():
            return raw, resolve_hf_tokenizer(base_model=body)
        return raw, None

    if hf_tokenizer:
        return raw, resolve_hf_tokenizer(hf_tokenizer=hf_tokenizer)
    return raw, resolve_hf_tokenizer(base_model=raw)


def _strip_trailing_stops(text: str, stop_strings: list[str]) -> str:
    changed = True
    while changed:
        changed = False
        for stop_tok in stop_strings:
            if stop_tok and text.endswith(stop_tok):
                text = text[: -len(stop_tok)]
                changed = True
    return text


class _BaseSamplerLLMClient:
    """Shared chat/decode implementation for Fireworks and Tinker SamplingClient backends."""

    model: str
    hf_tokenizer: str
    family: str
    reasoning_effort: str
    timeout_s: float
    max_retries: int
    _tok: Any
    _tmpl: Any
    _eos_id: int
    _stop_strings: list[str]
    _starts_in_think: bool
    _template_kwargs: dict[str, Any]
    _sampler: Any
    _types_mod: Any
    _provider_label: str

    def _init_tokenizer(self, resolved_hf_tok: str) -> None:
        self.hf_tokenizer = resolved_hf_tok
        self.family = detect_model_family(resolved_hf_tok)
        (
            self._tok,
            self._tmpl,
            self._eos_id,
            self._stop_strings,
            self._starts_in_think,
            self._template_kwargs,
        ) = load_chat_tokenizer(resolved_hf_tok)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.6,
        max_tokens: int = 16384,
        seed: int | None = None,
    ) -> LLMResponse:
        kw = dict(self._template_kwargs)
        kw["reasoning_effort"] = normalize_reasoning_effort(self.family, self.reasoning_effort)
        prompt_str = self._tmpl.render(
            messages=messages,
            add_generation_prompt=True,
            **kw,
        )
        prompt_ids = self._tok.encode(prompt_str, add_special_tokens=False).ids
        t0 = time.monotonic()
        params = self._types_mod.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            stop=self._stop_strings,
            seed=seed,
        )
        last_exc: Exception | None = None
        res = None
        for attempt in range(1, self.max_retries + 1):
            try:
                res = self._sampler.sample(
                    prompt=self._types_mod.ModelInput.from_ints(prompt_ids),
                    num_samples=1,
                    sampling_params=params,
                ).result(timeout=self.timeout_s)
                break
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(min(30.0, 3.0 * attempt))
        if res is None:
            raise LLMError(
                f"{self._provider_label} sampler error: {type(last_exc).__name__}: {last_exc}"
            ) from last_exc

        wall_s = time.monotonic() - t0
        if not res.sequences:
            raise LLMError(f"{self._provider_label} sampler returned empty sequences")
        seq = res.sequences[0]
        comp_ids = list(seq.tokens)
        decoded = self._tok.decode(comp_ids, skip_special_tokens=False)
        decoded = _strip_trailing_stops(decoded, self._stop_strings)
        reasoning, content = split_reasoning_and_content(decoded, starts_in_think=self._starts_in_think)
        stop_reason = str(getattr(seq, "stop_reason", "") or "stop").lower()
        finish_reason = "length" if "length" in stop_reason else "stop"
        reas_toks = len(self._tok.encode(reasoning, add_special_tokens=False).ids) if reasoning else 0

        return LLMResponse(
            text=content,
            reasoning_content=reasoning,
            finish_reason=finish_reason,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(comp_ids),
            reasoning_tokens=reas_toks,
            cached_tokens=int(getattr(res, "prompt_cache_hit_tokens", 0) or 0),
            wall_s=wall_s,
        )


class FireworksSamplerLLMClient(_BaseSamplerLLMClient):
    """Thread-safe drop-in replacement for OpenAICompatClient over a Fireworks LoRA snapshot."""

    def __init__(
        self,
        model_path: str,
        *,
        api_key: str,
        hf_tokenizer: str | None = None,
        reasoning_effort: str = "medium",
        base_url: str = SERVERLESS_TRAINING_URL,
        timeout_s: float = 600.0,
        max_retries: int = 4,
    ) -> None:
        resolved_snap, resolved_hf_tok = parse_sampler_uri(model_path, hf_tokenizer=hf_tokenizer)
        self.model = resolved_snap
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._types_mod = sdk
        self._provider_label = "Fireworks"
        self._init_tokenizer(resolved_hf_tok)
        self._svc = sdk.FiretitanServiceClient(api_key=api_key, base_url=base_url)
        self._sampler = self._svc.create_sampling_client(model_path=resolved_snap)

    def close(self) -> None:
        self._svc.close()

    def __enter__(self) -> "FireworksSamplerLLMClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class TinkerSamplerLLMClient(_BaseSamplerLLMClient):
    """Thread-safe drop-in replacement for OpenAICompatClient over a Tinker checkpoint or base model."""

    def __init__(
        self,
        model_path: str,
        *,
        api_key: str | None = None,
        hf_tokenizer: str | None = None,
        reasoning_effort: str = "medium",
        timeout_s: float = 600.0,
        max_retries: int = 4,
    ) -> None:
        import tinker

        model_ref, resolved_hf_tok = parse_tinker_uri(model_path, hf_tokenizer=hf_tokenizer)
        self.model = model_ref
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._types_mod = tinker.types
        self._provider_label = "Tinker"
        self._svc = tinker.ServiceClient(api_key=api_key) if api_key else tinker.ServiceClient()
        if model_ref.startswith("tinker://"):
            self._sampler = self._svc.create_sampling_client(model_path=model_ref).result()
        else:
            self._sampler = self._svc.create_sampling_client(base_model=model_ref).result()

        if resolved_hf_tok is None:
            base_model = None
            if hasattr(self._sampler, "get_base_model"):
                try:
                    base_model = self._sampler.get_base_model()
                except Exception:
                    base_model = None
            resolved_hf_tok = resolve_hf_tokenizer(base_model=base_model or model_ref)
        self._init_tokenizer(resolved_hf_tok)

    def close(self) -> None:
        if hasattr(self._svc, "close"):
            res = self._svc.close("success")
            if hasattr(res, "result"):
                res.result()

    def __enter__(self) -> "TinkerSamplerLLMClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
