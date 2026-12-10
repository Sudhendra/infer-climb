"""LLM clients and the multi-turn hill-climb loop (bound -> build -> paired A/B -> keep/revert)."""

from __future__ import annotations

import difflib
import os
import re
import time
from collections.abc import Callable
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel

from infer_climb.benchmarks.base import BenchmarkAdapter, TaskSpec
from infer_climb.loop.method_prompt import (
    Arm,
    PatchApplyError,
    apply_patch,
    build_system_prompt,
    format_turn_state,
    parse_llm_response,
)
from infer_climb.loop.trajectory import TrajectoryLogger, TurnRecord, summarize_trajectory, to_jsonable
from infer_climb.tools.lxe_kb import LxeKnowledgeBase, TechniqueHit

INVALID_REWARD = -1.0


class LLMResponse(BaseModel):
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


@runtime_checkable
class LLMClient(Protocol):
    model: str

    def chat(
        self, messages: list[dict[str, str]], *, temperature: float = 0.0, max_tokens: int = 4096
    ) -> LLMResponse: ...


class OpenAICompatClient:
    """Client for any OpenAI-compatible ``/v1/chat/completions`` endpoint.

    Works with Fireworks, Tinker, OpenRouter and local vLLM/SGLang servers. ``base_url`` may be
    given with or without a trailing ``/v1``. If ``api_key`` is omitted it is read from
    ``FIREWORKS_API_KEY`` and then ``OPENAI_API_KEY``.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        model: str = "",
        timeout: float = 300.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        base = base_url.rstrip("/")
        self.url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
        self.api_key = api_key or os.environ.get("FIREWORKS_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.model = model
        self.max_retries = max_retries
        self.extra_body = extra_body or {}
        self._client = client or httpx.Client(timeout=timeout)

    def chat(
        self, messages: list[dict[str, str]], *, temperature: float = 0.0, max_tokens: int = 4096
    ) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self.api_key:  # local servers usually need none
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **self.extra_body,
        }
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(self.url, headers=headers, json=body)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 20.0))
                    continue
                resp.raise_for_status()
                data = resp.json()
                usage = data.get("usage") or {}
                return LLMResponse(
                    text=data["choices"][0]["message"].get("content") or "",
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                )
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last = exc
                if attempt >= self.max_retries or isinstance(exc, httpx.HTTPStatusError):
                    raise
                time.sleep(min(2.0**attempt, 20.0))
        raise RuntimeError(f"unreachable: {last}")  # pragma: no cover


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
        self, messages: list[dict[str, str]], *, temperature: float = 0.0, max_tokens: int = 4096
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
        dead = user.split("## Dead list", 1)[-1] if "## Dead list" in user else ""
        lever = next((lv for lv in order if lv not in applied and lv not in dead), None)
        if lever is None:
            lever = "noop_rename"
        incumbent = re.search(r"## Current best implementation\n```\n(.*?)\n```", user, re.DOTALL)
        code = incumbent.group(1) if incumbent else ""
        if lever == "output_cache":
            new = f"import functools\n\n@functools.lru_cache\n{code}\n"
        else:
            new = f"{code}\n# opt: {lever}\n"
        return (
            f"<hypothesis>Apply {lever} to cut time on the dominant phase.</hypothesis>\n"
            f"<bound>Estimated upper bound from the lever table; build if >= 0.5%.</bound>\n"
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
    max_tokens: int = 4096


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


def run_hill_climb(
    task: TaskSpec,
    adapter: BenchmarkAdapter,
    llm: LLMClient,
    cfg: HillClimbConfig,
    kb: LxeKnowledgeBase | None = None,
    logger: TrajectoryLogger | None = None,
) -> dict:
    """Run one multi-turn episode. Every candidate is verified against the current best.

    Rejected and invalid directions go on the dead list; inconclusive ones do not (they need a
    better bound, not a burial). Only verified wins update the incumbent.
    """
    use_kb = cfg.use_lxe_kb and kb is not None
    system = build_system_prompt(cfg.arm, include_lxe_tool=use_kb)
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
        prompt_tokens = completion_tokens = 0
        kb_queries: list[str] = []
        hit_ids: list[str] = []
        hits, pending_hits = pending_hits, []

        proposal = None
        for round_ in range(cfg.max_kb_rounds + 1):
            state = format_turn_state(task, turn, best_code, history, dead_list, hits or None)
            reply = llm.chat(
                [{"role": "system", "content": system}, {"role": "user", "content": state}],
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
            )
            prompt_tokens += reply.prompt_tokens
            completion_tokens += reply.completion_tokens
            proposal = parse_llm_response(reply.text)
            if proposal.kb_query and use_kb:
                assert kb is not None
                kb_queries.append(proposal.kb_query)
                try:
                    found = kb.search(proposal.kb_query, limit=cfg.kb_limit)
                except Exception:  # a KB outage degrades to no hits rather than aborting the run
                    found = []
                hit_ids += [h.id for h in found]
                if proposal.has_candidate:
                    pending_hits = found  # shown next turn
                    break
                if round_ < cfg.max_kb_rounds:
                    hits = found
                    continue
            break
        assert proposal is not None

        outcome, reason, median_gain = "invalid", "; ".join(proposal.errors), None
        candidate: str | None = None
        verdict = None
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

        kept = bool(verdict and verdict.kept)
        reward = verdict.reward if verdict else INVALID_REWARD
        if kept:
            assert candidate is not None
            best_code = candidate
            speedup *= 1.0 + (median_gain or 0.0)
        if outcome in ("reject", "invalid"):
            label = (proposal.hypothesis or "(no hypothesis)").strip()
            entry = f"{label} -- {reason}"
            if entry not in dead_list:
                dead_list.append(entry)

        history.append(
            {
                "turn": turn,
                "hypothesis": proposal.hypothesis,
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
            hypothesis=proposal.hypothesis,
            bound_claim=proposal.bound,
            diff=(proposal.patch if is_diff and proposal.patch else _diff_text(incumbent, candidate))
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
