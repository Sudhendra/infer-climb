"""Drop-in LLMClient backed by Fireworks Serverless Training API's SamplingClient.

Allows evaluating any saved LoRA snapshot (``train-wreck/run-.../ckpt-...``) directly
on ``infer-climb run`` and ``infer-climb trap-eval`` with ~12s cold-start and $0
dedicated GPU cost — works identically for both ``glm-5p3-flash`` and ``inkling-2-small``.
"""

from __future__ import annotations

import time
from typing import Any

import fireworks.training.sdk as sdk

from infer_climb.loop.runner import LLMError, LLMResponse
from infer_climb.train.fireworks_smoke import (
    DEFAULT_HF_TOKENIZER,
    SERVERLESS_TRAINING_URL,
    load_glm_tokenizer,
)


def _split_think_prefix(decoded: str) -> tuple[str, str]:
    """GLM-5.3-Flash's generation prompt ends with ``<think>``, so completion starts inside reasoning."""
    end_tag = "</think>"
    idx = decoded.find(end_tag)
    if idx != -1:
        reasoning = decoded[:idx].strip()
        content = decoded[idx + len(end_tag) :].strip()
        return reasoning, content
    # If </think> never appeared (e.g. truncated at max_tokens), keep raw text inside <think>
    # so strip_reasoning() properly detects truncation instead of harvesting draft code.
    return decoded.strip(), f"<think>{decoded}"


class FireworksSamplerLLMClient:
    """Thread-safe drop-in replacement for OpenAICompatClient over a Fireworks LoRA snapshot."""

    def __init__(
        self,
        model_path: str,
        *,
        api_key: str,
        hf_tokenizer: str = DEFAULT_HF_TOKENIZER,
        reasoning_effort: str = "medium",
        base_url: str = SERVERLESS_TRAINING_URL,
        timeout_s: float = 300.0,
    ) -> None:
        self.model = model_path
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s
        self._tok, self._tmpl, _eos_id = load_glm_tokenizer(hf_tokenizer)
        self._svc = sdk.FiretitanServiceClient(api_key=api_key, base_url=base_url)
        self._sampler = self._svc.create_sampling_client(model_path=model_path)

    def close(self) -> None:
        self._svc.close()

    def __enter__(self) -> "FireworksSamplerLLMClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.6,
        max_tokens: int = 16384,
        seed: int | None = None,
    ) -> LLMResponse:
        # Map "medium" -> GLM template's "low"/"high" cleanly? Keep exact template kwarg
        eff = self.reasoning_effort
        if eff == "medium":
            eff = "low"
        prompt_str = self._tmpl.render(
            messages=messages,
            add_generation_prompt=True,
            reasoning_effort=eff,
        )
        prompt_ids = self._tok.encode(prompt_str, add_special_tokens=False).ids
        t0 = time.monotonic()
        try:
            params = sdk.SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                stop=["<|endoftext|>", "<|user|>"],
                seed=seed,
            )
            res = self._sampler.sample(
                prompt=sdk.ModelInput.from_ints(prompt_ids),
                num_samples=1,
                sampling_params=params,
            ).result(timeout=self.timeout_s)
        except Exception as exc:
            raise LLMError(f"Fireworks sampler error: {type(exc).__name__}: {exc}") from exc

        wall_s = time.monotonic() - t0
        if not res.sequences:
            raise LLMError("Fireworks sampler returned empty sequences")
        seq = res.sequences[0]
        comp_ids = list(seq.tokens)
        decoded = self._tok.decode(comp_ids, skip_special_tokens=False)
        for stop_tok in ("<|endoftext|>", "<|user|>"):
            if decoded.endswith(stop_tok):
                decoded = decoded[: -len(stop_tok)]
        reasoning, content = _split_think_prefix(decoded)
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
