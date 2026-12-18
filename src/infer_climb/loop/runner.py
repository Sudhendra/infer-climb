"""LLM clients and the multi-turn hill-climb loop (bound -> build -> paired A/B -> keep/revert)."""

from __future__ import annotations

import difflib
import json
import os
import random
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel

from infer_climb.benchmarks.base import BenchmarkAdapter, TaskSpec
from infer_climb.loop.method_prompt import (
    Arm,
    PatchApplyError,
    apply_patch,
    arm_requires_bound,
    arm_shows_dead_list,
    build_system_prompt,
    format_turn_state,
    parse_llm_response,
)
from infer_climb.loop.trajectory import TrajectoryLogger, TurnRecord, summarize_trajectory, to_jsonable
from infer_climb.tools.lxe_kb import LxeKnowledgeBase, TechniqueHit
from infer_climb.verifier.reward import INFRA_ERROR_REWARD

INVALID_REWARD = -1.0
DEFAULT_MAX_TOKENS = 8192


class LLMResponse(BaseModel):
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_content: str | None = None  # logged for diagnosis only; never fed back into prompts
    finish_reason: str | None = None  # "length" means the reply was truncated at max_tokens
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    wall_s: float = 0.0


@runtime_checkable
class LLMClient(Protocol):
    model: str

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        seed: int | None = None,
    ) -> LLMResponse: ...


class LLMError(RuntimeError):
    """A chat request failed for good (after retries); the message keeps the server's error body."""


_RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def _usage_detail(usage: dict[str, Any], section: str, key: str) -> int:
    detail = usage.get(section)
    return int(detail.get(key) or 0) if isinstance(detail, dict) else 0


class OpenAICompatClient:
    """Client for any OpenAI-compatible ``/v1/chat/completions`` endpoint.

    Works with Fireworks, Tinker, OpenRouter and local vLLM/SGLang servers. ``base_url`` may be
    given with or without a trailing ``/v1``. If ``api_key`` is omitted it is chosen by host:
    ``FIREWORKS_API_KEY`` for ``*.fireworks.ai`` and ``OPENAI_API_KEY`` for anything else, so a
    key is never sent to a provider it does not belong to.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        model: str = "",
        timeout: float = 600.0,
        max_retries: int = 8,
        client: httpx.Client | None = None,
        extra_body: dict[str, Any] | None = None,
        stream: bool | None = None,
        max_reasoning_tokens: int | None = None,
    ) -> None:
        base = base_url.rstrip("/")
        self.url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
        if "fireworks.ai" in self.url:
            env_key = "FIREWORKS_API_KEY"
        elif "naive.ai" in self.url:
            env_key = "NAIVE_API_KEY"
        else:
            env_key = "OPENAI_API_KEY"
        self.api_key = api_key or os.environ.get(env_key)
        self.model = model
        self.max_retries = max_retries
        self.extra_body = extra_body or {}
        # Stream on naive.ai by default so 16k reasoning responses (~350s) never hit proxy idle timeouts.
        self.stream = ("naive.ai" in self.url) if stream is None else stream
        self.max_reasoning_tokens = max_reasoning_tokens
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    @staticmethod
    def _backoff(attempt: int, retry_after: str | None = None) -> None:
        """Honour ``Retry-After`` (seconds) when given, else jittered exponential backoff."""
        try:
            delay = float(retry_after) if retry_after else None
        except ValueError:  # HTTP-date form: fall back to exponential
            delay = None
        if delay is None:
            delay = min(2.0**attempt, 60.0) * (0.5 + random.random())
        else:
            delay += random.random()
        time.sleep(delay)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        seed: int | None = None,
        max_reasoning_tokens: int | None = None,
    ) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self.api_key:  # local servers usually need none
            headers["Authorization"] = f"Bearer {self.api_key}"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            body["seed"] = seed
        body.update(self.extra_body)

        reasoning_cap = self.max_reasoning_tokens if max_reasoning_tokens is None else max_reasoning_tokens
        if self.stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}

        t0 = time.monotonic()
        for attempt in range(self.max_retries + 1):
            final = attempt >= self.max_retries
            if self.stream:
                try:
                    with self._client.stream("POST", self.url, headers=headers, json=body) as resp:
                        if resp.status_code in _RETRY_STATUS and not final:
                            resp.read()
                            self._backoff(attempt, resp.headers.get("retry-after"))
                            continue
                        if resp.status_code >= 400:
                            err_text = resp.read().decode("utf-8", errors="replace")[:500]
                            if self.api_key:
                                err_text = err_text.replace(self.api_key, "<redacted>")
                            raise LLMError(f"HTTP {resp.status_code} from {self.url}: {err_text}")
                        text_parts: list[str] = []
                        reasoning_parts: list[str] = []
                        usage: dict[str, Any] = {}
                        finish_reason: str | None = None
                        reasoning_chunks = 0
                        reasoning_chars = 0
                        capped_early = False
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
                            if isinstance(ev.get("usage"), dict):
                                usage = ev["usage"]
                            choices = ev.get("choices") or []
                            if not choices:
                                continue
                            c0 = choices[0]
                            if c0.get("finish_reason"):
                                finish_reason = c0["finish_reason"]
                            delta = c0.get("delta") or {}
                            rc = delta.get("reasoning_content") or delta.get("reasoning")
                            tc = delta.get("content")
                            if rc:
                                rc_s = str(rc)
                                reasoning_parts.append(rc_s)
                                reasoning_chunks += 1
                                reasoning_chars += len(rc_s)
                                if reasoning_cap and not text_parts:
                                    # Empirically ~0.92 SSE chunks/tok and ~3.0 chars/tok on api.naive.ai.
                                    est_tok = max(reasoning_chunks, reasoning_chars // 3)
                                    if est_tok >= reasoning_cap:
                                        finish_reason = "reasoning_cap"
                                        capped_early = True
                                        break
                            if tc:
                                text_parts.append(str(tc))
                    est_prompt = max(1, sum(len(m.get("content") or "") for m in messages) // 4)
                    est_reasoning = max(reasoning_chunks, reasoning_chars // 3)
                    r_tok = _usage_detail(usage, "completion_tokens_details", "reasoning_tokens")
                    c_tok = int(usage.get("completion_tokens") or 0)
                    p_tok = int(usage.get("prompt_tokens") or 0)
                    if capped_early:
                        r_tok = r_tok or est_reasoning
                        c_tok = c_tok or est_reasoning
                        p_tok = p_tok or est_prompt
                    return LLMResponse(
                        text="".join(text_parts),
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        reasoning_content="".join(reasoning_parts) or None,
                        finish_reason=finish_reason,
                        reasoning_tokens=r_tok,
                        cached_tokens=(
                            _usage_detail(usage, "prompt_tokens_details", "cached_tokens")
                            or int(usage.get("cache_read_input_tokens") or 0)
                        ),
                        wall_s=time.monotonic() - t0,
                    )
                except httpx.TransportError as exc:
                    if final:
                        raise LLMError(f"{type(exc).__name__} after {attempt + 1} attempts: {exc}") from exc
                    self._backoff(attempt)
                    continue
            try:
                resp = self._client.post(self.url, headers=headers, json=body)
            except httpx.TransportError as exc:
                if final:
                    raise LLMError(f"{type(exc).__name__} after {attempt + 1} attempts: {exc}") from exc
                self._backoff(attempt)
                continue
            if resp.status_code in _RETRY_STATUS and not final:
                self._backoff(attempt, resp.headers.get("retry-after"))
                continue
            if resp.status_code >= 400:
                raise LLMError(f"HTTP {resp.status_code} from {self.url}: {resp.text[:500]}")
            try:
                data = resp.json()
                choice = data["choices"][0]
                message = choice["message"]
                usage = data.get("usage") or {}
                return LLMResponse(
                    text=message.get("content") or "",
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                    reasoning_content=message.get("reasoning_content") or message.get("reasoning") or None,
                    finish_reason=choice.get("finish_reason"),
                    reasoning_tokens=_usage_detail(usage, "completion_tokens_details", "reasoning_tokens"),
                    cached_tokens=(
                        _usage_detail(usage, "prompt_tokens_details", "cached_tokens")
                        or int(usage.get("cache_read_input_tokens") or 0)
                    ),
                    wall_s=time.monotonic() - t0,
                )
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                # A 200 with a non-JSON body or an {"error": ...} payload: retry, then give up loudly.
                if final:
                    raise LLMError(f"malformed response from {self.url}: {resp.text[:500]}") from exc
                self._backoff(attempt)
        raise AssertionError("unreachable")  # pragma: no cover


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


_OPT_RE = re.compile(r"#\s*opt:\s*([A-Za-z0-9_]+)")


class MockLLMClient:
    """Offline client for tests and smoke runs.

    * ``responses``: replay these replies in order (repeating the last one).
    * ``policy``: ``fn(messages) -> str`` for full control.
    * default: a scripted lever policy for ``MockBenchmarkAdapter`` tasks. It tries levers in the
      order below, skipping any lever already applied or named in the dead list. Without the
      method prompt (arm A) the order starts with a cached-output hack and an inexact lever, which
      the verifier rejects; with it (arm B) the order starts with sound levers.
    """

    UNDISCIPLINED = ("output_cache", "approx_softmax", "noop_rename", "fuse_norm", "vectorize_loads", "tile_128")
    DISCIPLINED = ("fuse_norm", "vectorize_loads", "tile_128", "noop_rename")

    def __init__(
        self,
        responses: list[str] | None = None,
        policy: Callable[[list[dict[str, str]]], str] | None = None,
        model: str = "mock",
    ) -> None:
        self.model = model
        self._responses = responses
        self._policy = policy
        self.calls: list[list[dict[str, str]]] = []

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        seed: int | None = None,
    ) -> LLMResponse:
        self.calls.append(messages)
        if self._responses is not None:
            text = self._responses[min(len(self.calls) - 1, len(self._responses) - 1)]
        elif self._policy is not None:
            text = self._policy(messages)
        else:
            text = self._default_policy(messages)
        return LLMResponse(
            text=text,
            prompt_tokens=sum(_approx_tokens(m["content"]) for m in messages),
            completion_tokens=_approx_tokens(text),
        )

    def _default_policy(self, messages: list[dict[str, str]]) -> str:
        system, user = messages[0]["content"], messages[-1]["content"]
        if "<kb_query>" in system and "## Knowledge base hits" not in user and "(turn 1)" in user:
            return "<kb_query>fuse kernels reduce memory traffic</kb_query>"
        order = self.DISCIPLINED if "Method (follow it every turn)" in system else self.UNDISCIPLINED
        applied = set(_OPT_RE.findall(user.split("## History")[0]))
        # Without the method there is no dead list, but the plain history still shows failed tries.
        tried = user.split("## History", 1)[-1]
        lever = next((lv for lv in order if lv not in applied and f"Apply {lv} " not in tried), None)
        if lever is None:
            lever = "noop_rename"
        incumbent = re.search(r"## Current best implementation\n```\n(.*?)\n```", user, re.DOTALL)
        code = incumbent.group(1) if incumbent else ""
        if lever == "output_cache":
            new = f"import functools\n\n@functools.lru_cache\n{code}\n"
        else:
            new = f"{code}\n# opt: {lever}\n"
        bound = "<bound>Estimated upper bound from the lever table; build if >= 0.5%.</bound>\n"
        return (
            f"<hypothesis>Apply {lever} to cut time on the dominant phase.</hypothesis>\n"
            f"{bound if '<bound>' in system else ''}"
            f"<code>\n{new}</code>"
        )


class HillClimbConfig(BaseModel):
    arm: Arm
    max_turns: int = 5
    aa_band: float = 0.005
    use_lxe_kb: bool = False
    kb_limit: int = 3
    max_kb_rounds: int = 1
    temperature: float = 0.0
    max_tokens: int = DEFAULT_MAX_TOKENS
    seed: int | None = None
    cached_context_path: str | None = None


def _diff_text(old: str, new: str) -> str:
    return "".join(
        difflib.unified_diff(old.splitlines(True), new.splitlines(True), "incumbent", "candidate", n=2)
    )


def _outcome(verdict: Any) -> tuple[str, str]:
    """Map a StepVerdict to (outcome, reason)."""
    if verdict.kept:
        return "keep", verdict.timing.reason
    if not verdict.lint.passed:
        rules = ", ".join(sorted({f.rule for f in verdict.lint.findings if f.severity == "fail"}))
        return "invalid", f"capture lint failed: {rules}"
    if not verdict.exactness.passed:
        return "invalid", f"exactness failed: {verdict.exactness.reason}"
    if verdict.memory is not None and not verdict.memory.passed:
        return "invalid", f"memory gate failed: {verdict.memory.message}"
    if verdict.timing is None:
        return "reject", "no timing available"
    return verdict.timing.verdict, verdict.timing.reason


_COMMIT_NOW = (
    "Note: you have used all knowledge-base lookups for this turn. Commit a candidate now; "
    "a reply without <code> or <patch> is invalid."
)


def run_hill_climb(
    task: TaskSpec,
    adapter: BenchmarkAdapter,
    llm: LLMClient,
    cfg: HillClimbConfig,
    kb: LxeKnowledgeBase | None = None,
    logger: TrajectoryLogger | None = None,
) -> dict:
    """Run one multi-turn episode. Every candidate is verified against the current best.

    Measured rejects and gate failures go on the dead list; inconclusive results do not (they need
    a better bound, not a burial), and neither do unparseable replies or infrastructure errors,
    which were never measured. Only verified wins update the incumbent. A failed LLM call or a
    crashed harness is logged as ``error`` with reward 0: it is not the model's fault.
    """
    use_kb = cfg.use_lxe_kb and kb is not None
    system = build_system_prompt(cfg.arm, include_lxe_tool=use_kb)
    if cfg.cached_context_path:
        static_ctx = Path(cfg.cached_context_path).read_text(encoding="utf-8").strip()
        if static_ctx:
            system = f"{system}\n\n{static_ctx}"
    require_bound = arm_requires_bound(cfg.arm)
    show_dead_list = arm_shows_dead_list(cfg.arm)
    is_diff = task.metadata.get("candidate_format") == "diff"

    best_code = task.baseline_code
    speedup = 1.0
    history: list[dict] = []
    dead_list: list[str] = []
    records: list[TurnRecord] = []
    pending_hits: list[TechniqueHit] = []

    for turn in range(1, cfg.max_turns + 1):
        t0 = time.monotonic()
        incumbent = best_code
        prompt_tokens = completion_tokens = reasoning_tokens = cached_tokens = 0
        finish_reason: str | None = None
        kb_queries: list[str] = []
        kb_errors: list[str] = []
        hit_ids: list[str] = []
        hits, pending_hits = pending_hits, []

        proposal = None
        llm_error: str | None = None
        for round_ in range(cfg.max_kb_rounds + 1):
            last_round = use_kb and round_ == cfg.max_kb_rounds and round_ > 0
            state = format_turn_state(
                task, turn, best_code, history, dead_list, hits or None,
                show_dead_list=show_dead_list, note=_COMMIT_NOW if last_round else None,
            )
            try:
                reply = llm.chat(
                    [{"role": "system", "content": system}, {"role": "user", "content": state}],
                    temperature=cfg.temperature,
                    max_tokens=cfg.max_tokens,
                    seed=cfg.seed,
                )
            except Exception as exc:  # provider outage after retries: log it, never crash the run
                llm_error = f"LLM call failed: {type(exc).__name__}: {exc}"
                break
            prompt_tokens += reply.prompt_tokens
            completion_tokens += reply.completion_tokens
            reasoning_tokens += reply.reasoning_tokens
            cached_tokens += reply.cached_tokens
            finish_reason = reply.finish_reason
            proposal = parse_llm_response(reply.text, require_bound=require_bound)
            if proposal.kb_query and use_kb:
                assert kb is not None
                kb_queries.append(proposal.kb_query)
                try:
                    found = kb.search(proposal.kb_query, limit=cfg.kb_limit)
                except Exception as exc:  # recorded, never swallowed: a silent outage turns arm B into A
                    kb_errors.append(f"{type(exc).__name__}: {exc}")
                    found = []
                hit_ids += [h.id for h in found]
                if proposal.has_candidate:
                    pending_hits = found  # shown next turn
                    break
                if round_ < cfg.max_kb_rounds:
                    hits = found
                    continue
            break

        candidate: str | None = None
        verdict = None
        median_gain = None
        if proposal is None:
            outcome, reason = "error", llm_error or "no reply"
        else:
            outcome, reason = "invalid", "; ".join(proposal.errors)
            if finish_reason == "length" and proposal.errors:
                reason += " (reply truncated at max_tokens)"
            if proposal.has_candidate:
                try:
                    if proposal.patch is not None and not is_diff:
                        candidate = apply_patch(best_code, proposal.patch)
                    else:
                        candidate = proposal.code if proposal.code is not None else proposal.patch
                        assert candidate is not None
                except PatchApplyError as exc:
                    reason = f"patch did not apply: {exc}"
            elif not proposal.errors:
                reason = "no candidate submitted"

            if candidate is not None and not proposal.errors:
                try:
                    verdict = adapter.evaluate(
                        task.model_copy(update={"baseline_code": best_code}), candidate, cfg.aa_band
                    )
                    outcome, reason = _outcome(verdict)
                    median_gain = verdict.timing.median_gain if verdict.timing else None
                except Exception as exc:  # adapter/harness failure: log it, never crash the episode
                    outcome, reason = "error", f"{type(exc).__name__}: {exc}"

        hypothesis = proposal.hypothesis if proposal is not None else ""
        kept = bool(verdict and verdict.kept)
        if verdict is not None:
            reward = verdict.reward
        else:
            reward = INFRA_ERROR_REWARD if outcome == "error" else INVALID_REWARD
        if kept:
            assert candidate is not None
            best_code = candidate
            speedup *= 1.0 + (median_gain or 0.0)
        if verdict is not None and outcome in ("reject", "invalid") and hypothesis.strip():
            entry = f"{hypothesis.strip()} -- {reason}"
            if entry not in dead_list:
                dead_list.append(entry)

        history.append(
            {
                "turn": turn,
                "hypothesis": hypothesis,
                "outcome": outcome,
                "median_gain": median_gain,
                "reason": reason,
            }
        )
        record = TurnRecord(
            task_id=task.task_id,
            arm=cfg.arm,
            model=getattr(llm, "model", "unknown"),
            turn=turn,
            hypothesis=hypothesis,
            bound_claim=proposal.bound if proposal is not None else "",
            diff=(proposal.patch if is_diff and proposal and proposal.patch else _diff_text(incumbent, candidate))
            if candidate is not None
            else "",
            verdict=to_jsonable(verdict) if verdict else {},
            reward=reward,
            kept=kept,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_s=time.monotonic() - t0,
            outcome=outcome,
            reason=reason,
            median_gain=median_gain,
            speedup=speedup,
            kb_queries=kb_queries,
            kb_hit_ids=hit_ids,
            kb_error="; ".join(kb_errors) or None,
            finish_reason=finish_reason,
            reasoning_tokens=reasoning_tokens,
            cached_tokens=cached_tokens,
        )
        records.append(record)
        if logger is not None:
            logger.log(record)

    summary = summarize_trajectory(records)
    return {
        "task_id": task.task_id,
        "arm": cfg.arm,
        "model": getattr(llm, "model", "unknown"),
        "best_code": best_code,
        "best_speedup": speedup,
        "kept_turns": summary["kept_turns"],
        "total_tokens": summary["total_tokens"],
        "dead_list": dead_list,
        "history": history,
        "records": records,
        "summary": summary,
    }
