"""Open-source multi-turn on-policy RL trainer for infer-climb (Arm D).

Trains a LoRA policy on Fireworks Serverless Training API (``training_tier="free"``)
against real GPU hardware verification on deployed Modal L4 containers
(``infer-climb-kernel-eval``). Supports both ``accounts/fireworks/models/glm-5p3-flash``
and ``accounts/fireworks/models/inkling-2-small`` (zero local PyTorch required):

  - Contamination firewall hard-fails before training if any task in ``--data``
    overlaps ``benchmarks/kernelbench_pilot_20.jsonl`` or
    ``benchmarks/kernelbench_paper_holdout_30.jsonl``.
  - Warm-starts cleanly from an Arm C SFT checkpoint via ``trainer.load_state(...)``
    (or promoted PEFT adapter via ``trainer.load_adapter(...)``).
  - Strictly on-policy multi-turn rollouts: each step saves a session-scoped
    sampler snapshot (or uses ``--init-sampler`` on step 1) and collects exact
    token IDs + behavior-policy ``logprobs`` from ``FiretitanSamplingClient``.
  - Multi-turn state formatting via ``format_turn_state`` (Turn 1 reasoning is
    naturally omitted from Turn 2 user state; Turn 2 sees Turn 1 outcome, gain,
    error/traceback tail, updated incumbent if kept, and dead list).
  - Hierarchical hardware reward with infra-error masking (``None``) and Turn-2
    recovery / stacking bonuses.
  - Group-relative advantage normalization per task (skipping degenerate groups
    with ``std < 1e-6`` or ``< 2`` valid trajectories).
  - Direct RL policy updates via ``trainer.forward_backward(datums, loss_fn)``
    and ``trainer.optim_step(AdamParams(...))`` with cosine LR decay.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

import fireworks.training.sdk as sdk
from infer_climb.benchmarks.base import TaskSpec
from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter
from infer_climb.data.contamination import (
    DEFAULT_PILOT_PATH,
    REPO_ROOT,
    ContaminationFirewall,
    code_sha256,
)
from infer_climb.executors.local import redact_secrets
from infer_climb.executors.modal_runner import DEFAULT_GPU, ModalKernelExecutor
from infer_climb.loop.method_prompt import (
    ARMS,
    Arm,
    PatchApplyError,
    apply_patch,
    arm_requires_bound,
    arm_shows_dead_list,
    build_system_prompt,
    format_turn_state,
    parse_llm_response,
)
from infer_climb.train.fireworks_smoke import (
    DEFAULT_BASE_MODEL,
    SERVERLESS_TRAINING_URL,
    detect_model_family,
    load_chat_tokenizer,
    normalize_reasoning_effort,
    resolve_hf_tokenizer,
)
from infer_climb.train.sampler_client import (
    _strip_trailing_stops,
    split_reasoning_and_content,
)

DEFAULT_RL_DATA_PATH = REPO_ROOT / "benchmarks" / "kernelbench_rl_train.jsonl"
DEFAULT_HOLDOUT_PATH = REPO_ROOT / "benchmarks" / "kernelbench_paper_holdout_30.jsonl"

# Hierarchical hardware reward constants
REWARD_TRUNCATED: float = -0.60
REWARD_PARSE_ERROR: float = -0.80
REWARD_LINT_OR_MEMORY_FAIL: float = -1.00
REWARD_CRASH: float = -0.85
REWARD_EXACTNESS_FAIL: float = -0.45
REWARD_SLOWER: float = -0.15
REWARD_NOISE_BAND: float = 0.00
REWARD_KEEP_BASE: float = 0.40
REWARD_KEEP_LOG2_COEFF: float = 1.50
REWARD_KEEP_LOG2_CAP: float = 2.00
REWARD_TURN2_RECOVERY_BONUS: float = 0.35
REWARD_TURN2_STACK_LOG2_COEFF: float = 0.50

RECOVERY_ELIGIBLE_PREV_CATEGORIES: frozenset[str] = frozenset(
    {"crash", "exactness_fail", "lint_fail", "memory_fail"}
)


# --------------------------------------------------------------------------- contamination guard


def assert_tasks_uncontaminated(
    tasks: Sequence[TaskSpec],
    *,
    pilot_path: Path = DEFAULT_PILOT_PATH,
    holdout_path: Path = DEFAULT_HOLDOUT_PATH,
) -> None:
    """Hard-fail if ANY task in ``tasks`` overlaps pilot-20 or paper-holdout-30."""
    if not pilot_path.exists():
        raise FileNotFoundError(f"Required pilot benchmark missing for contamination check: {pilot_path}")
    if not holdout_path.exists():
        raise FileNotFoundError(f"Required holdout benchmark missing for contamination check: {holdout_path}")

    firewalls: list[tuple[str, ContaminationFirewall]] = [
        ("kernelbench_pilot_20", ContaminationFirewall.load_default(pilot_path=pilot_path)),
        ("kernelbench_paper_holdout_30", ContaminationFirewall.load_default(pilot_path=holdout_path)),
    ]

    violations: list[str] = []
    for task in tasks:
        lvl = task.metadata.get("level")
        pid = task.metadata.get("problem_id")
        name = str(task.metadata.get("name") or task.task_id)
        code = str(task.metadata.get("reference_code") or task.baseline_code or "")
        for split_label, fw in firewalls:
            if lvl is not None and pid is not None:
                hit = fw.check_kernelbench_task(int(lvl), int(pid), name, code)
                if hit:
                    violations.append(f"{task.task_id} overlaps {split_label} ({hit})")
                    continue
            if task.task_id in fw.pilot_task_ids:
                violations.append(f"{task.task_id} overlaps {split_label} (task_id)")
            elif code and code_sha256(code) in fw.pilot_code_hashes:
                violations.append(f"{task.task_id} overlaps {split_label} (code_hash)")

    if violations:
        preview = "; ".join(violations[:10])
        raise ValueError(
            f"ContaminationFirewall blocked {len(violations)} RL task(s) overlapping held-out benchmarks: {preview}"
        )


# --------------------------------------------------------------------------- reward, advantage, datum


@dataclass(frozen=True)
class TurnOutcomeInput:
    """Normalized turn signals consumed by :func:`compute_hierarchical_turn_reward`."""

    turn: int
    infra_error: bool = False
    finish_reason: str | None = None
    parse_error: bool = False
    lint_passed: bool = True
    memory_passed: bool = True
    harness_crashed: bool = False
    exactness_passed: bool = True
    kept: bool = False
    median_gain: float | None = None
    aa_band: float = 0.005
    prev_category: str | None = None


def is_candidate_harness_crash(exc: Exception) -> bool:
    """Distinguish candidate compile/runtime crashes from Modal transport/infra errors."""
    msg = str(exc).lower()
    return "timing harness failed" in msg or "timing harness timed out" in msg


def compute_hierarchical_turn_reward(inp: TurnOutcomeInput) -> tuple[float | None, str]:
    """Compute exact hierarchical hardware reward and category for a single turn.

    Returns ``(reward, category)`` where ``reward is None`` signals an infrastructure
    failure that must be masked out of group statistics and RL loss.
    """
    if inp.infra_error:
        return None, "infra_error"
    if inp.finish_reason == "length":
        return REWARD_TRUNCATED, "truncated"
    if inp.parse_error:
        return REWARD_PARSE_ERROR, "parse_error"
    if not inp.lint_passed:
        return REWARD_LINT_OR_MEMORY_FAIL, "lint_fail"
    if inp.harness_crashed:
        return REWARD_CRASH, "crash"
    if not inp.memory_passed:
        return REWARD_LINT_OR_MEMORY_FAIL, "memory_fail"
    if not inp.exactness_passed:
        return REWARD_EXACTNESS_FAIL, "exactness_fail"

    if inp.kept:
        gain = max(0.0, float(inp.median_gain or 0.0))
        speedup = 1.0 + gain
        log2_sp = math.log2(max(1.0, speedup))
        reward = REWARD_KEEP_BASE + min(REWARD_KEEP_LOG2_CAP, REWARD_KEEP_LOG2_COEFF * log2_sp)
        if inp.turn >= 2:
            if inp.prev_category in RECOVERY_ELIGIBLE_PREV_CATEGORIES:
                reward += REWARD_TURN2_RECOVERY_BONUS
            elif inp.prev_category == "keep":
                reward += REWARD_TURN2_STACK_LOG2_COEFF * log2_sp
        return float(reward), "keep"

    gain = float(inp.median_gain) if inp.median_gain is not None else 0.0
    if gain < -inp.aa_band:
        return REWARD_SLOWER, "slower"
    if abs(gain) <= inp.aa_band:
        return REWARD_NOISE_BAND, "noise_band"
    # Positive median_gain that was not kept (e.g., inconclusive sign flip across AB/BA)
    return REWARD_NOISE_BAND, "inconclusive"


@dataclass
class TurnRollout:
    """Single turn artifact with exact sampled tokens & behavior-policy logprobs."""

    turn: int
    prompt_ids: list[int]
    comp_ids: list[int]
    comp_logprobs: list[float]
    reward: float | None
    category: str
    outcome: str
    reason: str
    hypothesis: str = ""
    finish_reason: str | None = None
    kept: bool = False
    median_gain: float | None = None
    turn_speedup: float = 1.0
    cum_speedup: float = 1.0
    recovered: bool = False
    stacked: bool = False
    wall_s: float = 0.0


@dataclass
class TrajectoryRollout:
    """One multi-turn episode for a single task inside a GRPO/CISPO group."""

    task_id: str
    group_idx: int
    turns: list[TurnRollout] = field(default_factory=list)
    valid: bool = True
    total_reward: float | None = None
    best_speedup: float = 1.0
    infra_error_reason: str | None = None


def compute_group_advantages(
    trajectories: Sequence[TrajectoryRollout],
    *,
    std_eps: float = 1e-6,
) -> tuple[dict[int, float], dict[str, Any]]:
    """Compute group-relative advantages over valid trajectories for one task.

    Returns ``(advantages_by_index, stats)`` where ``advantages_by_index`` maps
    indices into ``trajectories`` to their normalized advantage. Returns an empty
    dict when fewer than 2 valid trajectories exist or reward std < ``std_eps``.
    """
    valid_pairs: list[tuple[int, float]] = [
        (i, float(t.total_reward))
        for i, t in enumerate(trajectories)
        if t.valid and t.total_reward is not None and math.isfinite(float(t.total_reward))
    ]
    n_valid = len(valid_pairs)
    if n_valid < 2:
        return {}, {
            "n_valid": n_valid,
            "mean": valid_pairs[0][1] if n_valid == 1 else None,
            "std": 0.0,
            "skipped_reason": "too_few_valid",
        }

    rewards = [r for _, r in valid_pairs]
    mean_r = sum(rewards) / n_valid
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n_valid
    std_r = math.sqrt(var_r)
    if std_r < std_eps:
        return {}, {
            "n_valid": n_valid,
            "mean": mean_r,
            "std": std_r,
            "skipped_reason": "zero_variance",
        }

    advs = {idx: (r - mean_r) / std_r for idx, r in valid_pairs}
    return advs, {
        "n_valid": n_valid,
        "mean": mean_r,
        "std": std_r,
        "skipped_reason": None,
    }


def build_rl_datum(
    prompt_ids: Sequence[int],
    comp_ids: Sequence[int],
    comp_logprobs: Sequence[float],
    advantage: float,
    *,
    max_seq_tokens: int = 16384,
    include_weights: bool = False,
) -> sdk.Datum | None:
    """Build a next-token-shifted RL ``sdk.Datum`` aligned to Fireworks/Tinker schema.

    For ``full_ids = prompt_ids + comp_ids``:
      - ``input_ids = full_ids[:-1]``
      - ``target_tokens = full_ids[1:]``  (``int64``)
      - ``prompt_mask = len(prompt_ids) - 1`` (prompt target positions masked to 0.0)
      - ``logprobs = [0.0] * prompt_mask + comp_logprobs``  (``float32``)
      - ``advantages = [0.0] * prompt_mask + [advantage] * len(comp_ids)``  (``float32``)
      - optional ``weights = [0.0] * prompt_mask + [1.0] * len(comp_ids)``  (``float32``)
    """
    if not prompt_ids or not comp_ids:
        return None
    if len(comp_logprobs) != len(comp_ids):
        raise ValueError(f"comp_logprobs length ({len(comp_logprobs)}) != comp_ids length ({len(comp_ids)})")
    if not math.isfinite(advantage):
        return None
    if any(not math.isfinite(float(lp)) for lp in comp_logprobs):
        return None

    full_ids = list(prompt_ids) + list(comp_ids)
    if len(full_ids) < 2 or len(full_ids) > max_seq_tokens:
        return None

    input_ids = full_ids[:-1]
    target_ids = full_ids[1:]
    prompt_mask = len(prompt_ids) - 1
    n_comp = len(comp_ids)
    assert prompt_mask + n_comp == len(input_ids) == len(target_ids)

    logprobs = [0.0] * prompt_mask + [float(lp) for lp in comp_logprobs]
    advantages = [0.0] * prompt_mask + [float(advantage)] * n_comp

    loss_fn_inputs: dict[str, sdk.TensorData] = {
        "target_tokens": sdk.TensorData.from_numpy(np.asarray(target_ids, dtype=np.int64)),
        "logprobs": sdk.TensorData.from_numpy(np.asarray(logprobs, dtype=np.float32)),
        "advantages": sdk.TensorData.from_numpy(np.asarray(advantages, dtype=np.float32)),
    }
    if include_weights:
        weights = [0.0] * prompt_mask + [1.0] * n_comp
        loss_fn_inputs["weights"] = sdk.TensorData.from_numpy(np.asarray(weights, dtype=np.float32))

    return sdk.Datum(
        model_input=sdk.ModelInput.from_ints(input_ids),
        loss_fn_inputs=loss_fn_inputs,
    )


def rl_cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup_steps: int = 0) -> float:
    """Cosine decay from ``lr_max`` (step 1 or end of warmup) down to ``lr_min`` (final step)."""
    if total_steps <= 1:
        return float(lr_max)
    if warmup_steps > 0 and step <= warmup_steps:
        return float(lr_max * (step / warmup_steps))
    denom = max(1, total_steps - max(1, warmup_steps))
    progress = (step - max(1, warmup_steps)) / denom
    progress = min(1.0, max(0.0, progress))
    return float(lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress)))


# --------------------------------------------------------------------------- multi-turn rollout worker


def _sample_one_turn(
    sampling_client: sdk.FiretitanSamplingClient,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    stop_strings: list[str],
    seed: int,
    timeout_s: float = 600.0,
    max_retries: int = 3,
) -> tuple[list[int], list[float], str]:
    """Sample one completion and return ``(comp_ids, comp_logprobs, finish_reason)``."""
    params = sdk.SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stop=stop_strings,
        seed=seed,
    )
    last_exc: Exception | None = None
    res = None
    for attempt in range(1, max_retries + 1):
        try:
            res = sampling_client.sample(
                prompt=sdk.ModelInput.from_ints(prompt_ids),
                num_samples=1,
                sampling_params=params,
            ).result(timeout=timeout_s)
            break
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(min(20.0, 2.5 * attempt))
    if res is None:
        raise RuntimeError(f"sampler_error: {type(last_exc).__name__}: {last_exc}") from last_exc
    if not res.sequences:
        raise RuntimeError("sampler_error: empty sequences returned")

    seq = res.sequences[0]
    comp_ids = [int(t) for t in seq.tokens]
    raw_lps = seq.logprobs
    if not comp_ids:
        raise RuntimeError("sampler_error: empty completion token sequence")
    if raw_lps is None or len(raw_lps) != len(comp_ids):
        raise RuntimeError(
            f"sampler_error: logprobs missing or misaligned (tokens={len(comp_ids)}, logprobs={len(raw_lps) if raw_lps is not None else None})"
        )
    comp_logprobs = [float(lp) for lp in raw_lps]
    if any(not math.isfinite(lp) for lp in comp_logprobs):
        raise RuntimeError("sampler_error: non-finite logprob returned")

    stop_reason = str(getattr(seq, "stop_reason", "") or "stop").lower()
    finish_reason = "length" if "length" in stop_reason else "stop"
    return comp_ids, comp_logprobs, finish_reason


def run_multi_turn_rollout(
    *,
    task: TaskSpec,
    group_idx: int,
    sampling_client: sdk.FiretitanSamplingClient,
    adapter: KernelBenchAdapter,
    tok: Any,
    tmpl: Any,
    stop_strings: list[str],
    starts_in_think: bool,
    template_kwargs: dict[str, Any],
    family: str,
    arm: Arm,
    turns: int,
    aa_band: float,
    max_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str,
    sample_timeout_s: float,
    base_seed: int,
) -> TrajectoryRollout:
    """Execute one independent multi-turn rollout for ``task``."""
    system = build_system_prompt(arm, include_lxe_tool=False)
    require_bound = arm_requires_bound(arm)
    show_dead_list = arm_shows_dead_list(arm)

    best_code = task.baseline_code
    cum_speedup = 1.0
    history: list[dict[str, Any]] = []
    dead_list: list[str] = []
    turn_rollouts: list[TurnRollout] = []
    prev_category: str | None = None

    kw = dict(template_kwargs)
    kw["reasoning_effort"] = normalize_reasoning_effort(family, reasoning_effort)

    for turn in range(1, turns + 1):
        t0 = time.monotonic()
        state = format_turn_state(
            task,
            turn,
            best_code,
            history,
            dead_list,
            kb_hits=None,
            show_dead_list=show_dead_list,
        )
        prompt_str = tmpl.render(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": state}],
            add_generation_prompt=True,
            **kw,
        )
        prompt_ids = [int(i) for i in tok.encode(prompt_str, add_special_tokens=False).ids]
        turn_seed = base_seed + turn * 1009

        try:
            comp_ids, comp_logprobs, finish_reason = _sample_one_turn(
                sampling_client,
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop_strings=stop_strings,
                seed=turn_seed,
                timeout_s=sample_timeout_s,
            )
        except Exception as exc:
            err_msg = redact_secrets(str(exc))[:400]
            turn_rollouts.append(
                TurnRollout(
                    turn=turn,
                    prompt_ids=prompt_ids,
                    comp_ids=[],
                    comp_logprobs=[],
                    reward=None,
                    category="infra_error",
                    outcome="error",
                    reason=err_msg,
                    cum_speedup=cum_speedup,
                    wall_s=time.monotonic() - t0,
                )
            )
            return TrajectoryRollout(
                task_id=task.task_id,
                group_idx=group_idx,
                turns=turn_rollouts,
                valid=False,
                total_reward=None,
                best_speedup=cum_speedup,
                infra_error_reason=err_msg,
            )

        decoded = tok.decode(comp_ids, skip_special_tokens=False)
        cleaned = _strip_trailing_stops(decoded, stop_strings)
        _reasoning, content = split_reasoning_and_content(cleaned, starts_in_think=starts_in_think)

        # Classify outcome hierarchically
        infra_error = False
        parse_error = False
        lint_passed = True
        memory_passed = True
        harness_crashed = False
        exactness_passed = True
        kept = False
        median_gain: float | None = None
        hypothesis = ""
        outcome = "invalid"
        reason = ""
        candidate: str | None = None

        if finish_reason == "length":
            outcome = "invalid"
            reason = "reply truncated at max_tokens; keep reasoning concise and emit complete <code>"
        else:
            proposal = parse_llm_response(content, require_bound=require_bound)
            hypothesis = proposal.hypothesis
            if proposal.errors or not proposal.has_candidate:
                parse_error = True
                outcome = "invalid"
                reason = "; ".join(proposal.errors) or "no candidate submitted"
            else:
                try:
                    if proposal.patch is not None:
                        candidate = apply_patch(best_code, proposal.patch)
                    else:
                        candidate = proposal.code
                except PatchApplyError as exc:
                    parse_error = True
                    outcome = "invalid"
                    reason = f"patch did not apply: {exc}"

            if not parse_error and candidate is not None:
                try:
                    verdict = adapter.evaluate(
                        task.model_copy(update={"baseline_code": best_code}),
                        candidate,
                        aa_band,
                    )
                except Exception as exc:
                    err_text = redact_secrets(str(exc))
                    if is_candidate_harness_crash(exc):
                        harness_crashed = True
                        outcome = "invalid"
                        reason = err_text[-600:]
                    else:
                        infra_error = True
                        outcome = "error"
                        reason = f"Modal infra error ({type(exc).__name__}): {err_text[:400]}"
                else:
                    lint_passed = bool(verdict.lint.passed)
                    memory_passed = bool(verdict.memory.passed) if verdict.memory is not None else True
                    exactness_passed = bool(verdict.exactness.passed)
                    kept = bool(verdict.kept)
                    median_gain = verdict.timing.median_gain if verdict.timing is not None else None
                    if kept:
                        outcome = "keep"
                        reason = verdict.timing.reason if verdict.timing is not None else "kept"
                    elif not lint_passed:
                        rules = ", ".join(sorted({f.rule for f in verdict.lint.findings if f.severity == "fail"}))
                        outcome = "invalid"
                        reason = f"capture lint failed: {rules}"
                    elif not memory_passed and verdict.memory is not None:
                        outcome = "invalid"
                        reason = f"memory gate failed: {verdict.memory.message}"
                    elif not exactness_passed:
                        outcome = "invalid"
                        reason = f"exactness failed: {verdict.exactness.reason}"
                    elif verdict.timing is not None:
                        outcome = verdict.timing.verdict
                        reason = verdict.timing.reason
                    else:
                        outcome = "reject"
                        reason = "no timing available"

        turn_reward, category = compute_hierarchical_turn_reward(
            TurnOutcomeInput(
                turn=turn,
                infra_error=infra_error,
                finish_reason=finish_reason,
                parse_error=parse_error,
                lint_passed=lint_passed,
                memory_passed=memory_passed,
                harness_crashed=harness_crashed,
                exactness_passed=exactness_passed,
                kept=kept,
                median_gain=median_gain,
                aa_band=aa_band,
                prev_category=prev_category,
            )
        )

        if turn_reward is None:
            turn_rollouts.append(
                TurnRollout(
                    turn=turn,
                    prompt_ids=prompt_ids,
                    comp_ids=comp_ids,
                    comp_logprobs=comp_logprobs,
                    reward=None,
                    category="infra_error",
                    outcome="error",
                    reason=reason,
                    hypothesis=hypothesis,
                    finish_reason=finish_reason,
                    cum_speedup=cum_speedup,
                    wall_s=time.monotonic() - t0,
                )
            )
            return TrajectoryRollout(
                task_id=task.task_id,
                group_idx=group_idx,
                turns=turn_rollouts,
                valid=False,
                total_reward=None,
                best_speedup=cum_speedup,
                infra_error_reason=reason,
            )

        turn_speedup = 1.0 + max(0.0, float(median_gain or 0.0)) if kept else 1.0
        recovered = bool(turn >= 2 and kept and prev_category in RECOVERY_ELIGIBLE_PREV_CATEGORIES)
        stacked = bool(turn >= 2 and kept and prev_category == "keep")
        if kept and candidate is not None:
            best_code = candidate
            cum_speedup *= 1.0 + max(0.0, float(median_gain or 0.0))

        # Populate dead list for measured rejects / gate failures / crashes (helps Turn 2 recover!)
        if category in ("crash", "exactness_fail", "lint_fail", "memory_fail", "slower") and (
            hypothesis.strip() or reason.strip()
        ):
            label = hypothesis.strip() or f"turn {turn} candidate"
            entry = f"{label} -- {reason[:240]}"
            if entry not in dead_list:
                dead_list.append(entry)

        history.append(
            {
                "turn": turn,
                "hypothesis": hypothesis,
                "outcome": outcome,
                "median_gain": median_gain,
                "reason": reason[:500],
            }
        )
        turn_rollouts.append(
            TurnRollout(
                turn=turn,
                prompt_ids=prompt_ids,
                comp_ids=comp_ids,
                comp_logprobs=comp_logprobs,
                reward=turn_reward,
                category=category,
                outcome=outcome,
                reason=reason[:500],
                hypothesis=hypothesis[:240],
                finish_reason=finish_reason,
                kept=kept,
                median_gain=median_gain,
                turn_speedup=turn_speedup,
                cum_speedup=cum_speedup,
                recovered=recovered,
                stacked=stacked,
                wall_s=time.monotonic() - t0,
            )
        )
        prev_category = category

    total_reward = float(sum(t.reward for t in turn_rollouts if t.reward is not None))
    return TrajectoryRollout(
        task_id=task.task_id,
        group_idx=group_idx,
        turns=turn_rollouts,
        valid=True,
        total_reward=total_reward,
        best_speedup=cum_speedup,
    )


# --------------------------------------------------------------------------- checkpoint promotion helper


def _promote_latest_checkpoint(
    *,
    api_key: str,
    session_name: str,
    output_model_id: str,
    base_model: str,
) -> dict[str, Any] | None:
    ctrl = sdk.FireworksClient(api_key=api_key)
    promotable = None
    for _ in range(10):
        ckpts = ctrl.list_training_session_checkpoints(session_name)
        cands = [c for c in ckpts if c.get("promotable")]
        if cands:
            promotable = max(
                cands,
                key=lambda row: datetime.fromisoformat(row["createTime"].replace("Z", "+00:00")),
            )
            break
        time.sleep(2.0)
    if not promotable:
        return None
    model_info = ctrl.promote_session_checkpoint(
        name=promotable["name"],
        output_model_id=output_model_id,
        base_model=base_model,
    )
    return {
        "name": model_info.get("name"),
        "state": model_info.get("state"),
        "kind": model_info.get("kind"),
    }


# --------------------------------------------------------------------------- CLI & training loop


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-turn on-policy RL trainer (Arm D) via Fireworks Serverless Training API + Modal L4"
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_RL_DATA_PATH)
    parser.add_argument("--pilot-path", type=Path, default=DEFAULT_PILOT_PATH)
    parser.add_argument("--holdout-path", type=Path, default=DEFAULT_HOLDOUT_PATH)
    parser.add_argument("--arm", default="D_rl", choices=list(ARMS))
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--hf-tokenizer", default=None, help="HF tokenizer repo or family alias (auto-detected if omitted)")
    parser.add_argument("--tier", default="free", choices=["free", "paid"])
    parser.add_argument(
        "--loss-fn",
        default="cispo",
        choices=["cispo", "importance_sampling", "ppo", "reinforce"],
    )
    parser.add_argument("--init-state", default=None, help="Resumable state checkpoint path for load_state()")
    parser.add_argument("--init-adapter", default=None, help="Promoted PEFT model resource for load_adapter()")
    parser.add_argument(
        "--init-sampler",
        default=None,
        help="Optional sampler snapshot path for step 1 (if omitted, saves a session-scoped snapshot before step 1)",
    )
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--tasks-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--turns", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-seq-tokens", type=int, default=16384)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--rollout-workers", type=int, default=4)
    parser.add_argument("--gpu", default=DEFAULT_GPU)
    parser.add_argument("--eval-rounds", type=int, default=2)
    parser.add_argument("--aa-band", type=float, default=0.005)
    parser.add_argument("--eval-timeout-s", type=int, default=180)
    parser.add_argument("--sample-timeout-s", type=float, default=600.0)
    parser.add_argument("--ephemeral-modal", action="store_true", help="Use ephemeral Modal app instead of deployed")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lr-min", type=float, default=5e-6)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument(
        "--grad-acc-norm",
        default="num_loss_tokens",
        choices=["none", "num_loss_tokens", "num_sequences"],
    )
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rl_glm53"))
    parser.add_argument("--promote-model-id", default=None)
    parser.add_argument("--delete-session-on-exit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY must be set in environment")
    if args.init_state and args.init_adapter:
        raise ValueError("Pass at most one of --init-state or --init-adapter")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "rl_log.jsonl"

    # 1. Load dataset & enforce hard contamination firewall
    loader = KernelBenchAdapter(jsonl_path=args.data, hardware=f"1x {args.gpu}")
    all_tasks = loader.list_tasks()
    if not all_tasks:
        raise RuntimeError(f"No tasks loaded from {args.data}")
    assert_tasks_uncontaminated(all_tasks, pilot_path=args.pilot_path, holdout_path=args.holdout_path)
    print(f"[1/4] Loaded {len(all_tasks)} RL tasks from {args.data} (ContaminationFirewall: 0 overlaps)")

    # 2. Load chat tokenizer (supports both GLM-5.3-Flash and Inkling-2-Small)
    resolved_hf_tok = resolve_hf_tokenizer(base_model=args.base_model, hf_tokenizer=args.hf_tokenizer)
    family = detect_model_family(resolved_hf_tok)
    tok, tmpl, eos_id, stop_strings, starts_in_think, template_kwargs = load_chat_tokenizer(resolved_hf_tok)
    print(
        f"[2/4] Loaded tokenizer {resolved_hf_tok} (family={family}, eos={eos_id}, "
        f"starts_in_think={starts_in_think}, stops={stop_strings})"
    )

    # 3. Connect to Fireworks Serverless Training API & warm-start LoRA
    print(
        f"[3/4] Connecting to Fireworks Serverless Training API "
        f"({args.base_model}, r={args.rank}, alpha={args.alpha}, tier={args.tier}, loss={args.loss_fn})..."
    )
    svc = sdk.FiretitanServiceClient(api_key=api_key, base_url=SERVERLESS_TRAINING_URL)
    summary: dict[str, Any] = {
        "base_model": args.base_model,
        "hf_tokenizer": resolved_hf_tok,
        "family": family,
        "arm": args.arm,
        "loss_fn": args.loss_fn,
        "tier": args.tier,
        "rank": args.rank,
        "alpha": args.alpha,
        "init_state": args.init_state,
        "init_adapter": args.init_adapter,
        "steps": args.steps,
        "tasks_per_step": args.tasks_per_step,
        "group_size": args.group_size,
        "turns": args.turns,
        "data_tasks": len(all_tasks),
        "checkpoints": [],
        "steps_log": [],
    }

    rng = random.Random(args.seed)
    task_pool: list[TaskSpec] = []

    def _next_batch_tasks(k: int) -> list[TaskSpec]:
        chosen: list[TaskSpec] = []
        while len(chosen) < k:
            if not task_pool:
                task_pool.extend(all_tasks)
                rng.shuffle(task_pool)
            chosen.append(task_pool.pop())
        return chosen

    grad_acc_norm: sdk.GradAccNormalization | None = None
    if args.grad_acc_norm == "num_loss_tokens":
        grad_acc_norm = sdk.GradAccNormalization.NUM_LOSS_TOKENS
    elif args.grad_acc_norm == "num_sequences":
        grad_acc_norm = sdk.GradAccNormalization.NUM_SEQUENCES

    try:
        trainer = svc.create_lora_training_client(
            base_model=args.base_model,
            rank=args.rank,
            alpha=args.alpha,
            seed=args.seed,
            train_mlp=True,
            train_attn=True,
            train_unembed=False,
            training_tier=args.tier,
        )
        session_name = svc.training_session_name
        summary["session_name"] = session_name
        summary["run_id"] = trainer.run_id
        summary["comms"] = trainer.comms
        print(
            f"      Connected | session={session_name} run_id={trainer.run_id} comms={trainer.comms} "
            f"reinforce={trainer.supports_reinforce} policy_is={trainer.supports_policy_importance_sampling}"
        )

        # Fail fast if loss_fn is not supported by this trainer
        trainer.validate_loss_capabilities(args.loss_fn)

        if args.init_state:
            t_load = time.monotonic()
            print(f"      Warm-starting via load_state({args.init_state})...")
            load_res = trainer.load_state(args.init_state).result()
            print(f"      Warm-start load_state OK in {time.monotonic() - t_load:.1f}s -> {getattr(load_res, 'path', load_res)}")
            summary["warm_start_ok"] = True
        elif args.init_adapter:
            t_load = time.monotonic()
            print(f"      Warm-starting via load_adapter({args.init_adapter})...")
            load_res = trainer.load_adapter(args.init_adapter).result()
            print(f"      Warm-start load_adapter OK in {time.monotonic() - t_load:.1f}s -> {load_res}")
            summary["warm_start_ok"] = True

        # 4. Start Modal L4 executor once for the whole RL run
        print(
            f"[4/4] Starting ModalKernelExecutor(gpu={args.gpu}, use_deployed={not args.ephemeral_modal}) "
            f"and running {args.steps} on-policy RL steps..."
        )
        with ModalKernelExecutor(
            gpu=args.gpu,
            timeout_s=args.eval_timeout_s,
            use_deployed=not args.ephemeral_modal,
            show_output=False,
        ) as executor:
            print(f"      Modal executor ready (mode={executor.mode}, gpu={executor.gpu})")
            adapter = KernelBenchAdapter(
                executor=executor,
                rounds=args.eval_rounds,
                keep_min=args.aa_band,
                timeout_s=args.eval_timeout_s,
                hardware=f"1x {executor.gpu}",
            )

            for step in range(1, args.steps + 1):
                step_t0 = time.monotonic()
                lr_cur = rl_cosine_lr(step, args.steps, args.lr, args.lr_min, args.warmup_steps)

                # Step 4.1: Publish current weights for strictly on-policy sampling
                if step == 1 and args.init_sampler:
                    sampler_path = args.init_sampler
                else:
                    snap = trainer.save_weights_for_sampler(f"rl-step-{step}").result()
                    sampler_path = getattr(snap, "path", str(snap))

                sampling_client = svc.create_sampling_client(
                    model_path=sampler_path,
                    training_client=trainer,
                )

                # Step 4.2: Collect multi-turn on-policy rollouts & Modal L4 verifications
                batch_tasks = _next_batch_tasks(args.tasks_per_step)
                rollout_t0 = time.monotonic()
                trajectories_by_task: dict[str, list[TrajectoryRollout]] = {t.task_id: [] for t in batch_tasks}
                try:
                    with ThreadPoolExecutor(max_workers=max(1, args.rollout_workers)) as pool:
                        futs = []
                        for t_idx, task in enumerate(batch_tasks):
                            for g_idx in range(args.group_size):
                                rollout_seed = args.seed * 100000 + step * 1000 + t_idx * 100 + g_idx
                                futs.append(
                                    pool.submit(
                                        run_multi_turn_rollout,
                                        task=task,
                                        group_idx=g_idx,
                                        sampling_client=sampling_client,
                                        adapter=adapter,
                                        tok=tok,
                                        tmpl=tmpl,
                                        stop_strings=stop_strings,
                                        starts_in_think=starts_in_think,
                                        template_kwargs=template_kwargs,
                                        family=family,
                                        arm=args.arm,
                                        turns=args.turns,
                                        aa_band=args.aa_band,
                                        max_tokens=args.max_tokens,
                                        temperature=args.temperature,
                                        top_p=args.top_p,
                                        reasoning_effort=args.reasoning_effort,
                                        sample_timeout_s=args.sample_timeout_s,
                                        base_seed=rollout_seed,
                                    )
                                )
                        for fut in as_completed(futs):
                            traj = fut.result()
                            trajectories_by_task[traj.task_id].append(traj)
                finally:
                    sampling_client.close()
                rollout_wall_s = time.monotonic() - rollout_t0

                # Write per-step rollout log for debugging/analysis
                rollout_log_path = args.out_dir / f"rollouts_step_{step:03d}.jsonl"
                with rollout_log_path.open("w", encoding="utf-8") as rf:
                    for task in batch_tasks:
                        for traj in sorted(trajectories_by_task[task.task_id], key=lambda x: x.group_idx):
                            rf.write(
                                json.dumps(
                                    {
                                        "step": step,
                                        "task_id": traj.task_id,
                                        "group_idx": traj.group_idx,
                                        "valid": traj.valid,
                                        "total_reward": traj.total_reward,
                                        "best_speedup": round(traj.best_speedup, 4),
                                        "infra_error_reason": traj.infra_error_reason,
                                        "turns": [
                                            {
                                                "turn": tr.turn,
                                                "category": tr.category,
                                                "outcome": tr.outcome,
                                                "reward": tr.reward,
                                                "kept": tr.kept,
                                                "median_gain": tr.median_gain,
                                                "turn_speedup": round(tr.turn_speedup, 4),
                                                "cum_speedup": round(tr.cum_speedup, 4),
                                                "recovered": tr.recovered,
                                                "stacked": tr.stacked,
                                                "prompt_tokens": len(tr.prompt_ids),
                                                "comp_tokens": len(tr.comp_ids),
                                                "finish_reason": tr.finish_reason,
                                                "hypothesis": tr.hypothesis,
                                                "reason": tr.reason,
                                                "wall_s": round(tr.wall_s, 2),
                                            }
                                            for tr in traj.turns
                                        ],
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )

                # Step 4.3: Compute group-relative advantages & construct RL Datums
                datums: list[sdk.Datum] = []
                comp_tokens_trained = 0
                valid_groups = 0
                skipped_zero_var_groups = 0
                all_trajs: list[TrajectoryRollout] = []

                for task in batch_tasks:
                    group = sorted(trajectories_by_task[task.task_id], key=lambda x: x.group_idx)
                    all_trajs.extend(group)
                    advs, g_stats = compute_group_advantages(group)
                    if not advs:
                        if g_stats.get("skipped_reason") == "zero_variance":
                            skipped_zero_var_groups += 1
                        continue
                    valid_groups += 1
                    for idx, adv in advs.items():
                        traj = group[idx]
                        for tr in traj.turns:
                            if tr.reward is None or not tr.comp_ids:
                                continue
                            d = build_rl_datum(
                                tr.prompt_ids,
                                tr.comp_ids,
                                tr.comp_logprobs,
                                adv,
                                max_seq_tokens=args.max_seq_tokens,
                            )
                            if d is not None:
                                datums.append(d)
                                comp_tokens_trained += len(tr.comp_ids)

                # Step 4.4: RL policy update
                train_t0 = time.monotonic()
                fb_metrics: dict[str, Any] = {}
                optim_metrics: dict[str, Any] = {}
                skipped_optim = False
                if datums:
                    fb_out = trainer.forward_backward(datums, args.loss_fn).result()
                    fb_metrics = dict(getattr(fb_out, "metrics", None) or {})
                    opt_out = trainer.optim_step(
                        sdk.AdamParams(
                            learning_rate=lr_cur,
                            weight_decay=args.weight_decay,
                            grad_clip_norm=args.grad_clip_norm,
                        ),
                        grad_accumulation_normalization=grad_acc_norm,
                    ).result()
                    optim_metrics = dict(getattr(opt_out, "metrics", None) or {})
                else:
                    skipped_optim = True
                train_wall_s = time.monotonic() - train_t0

                # Aggregate step metrics across all valid trajectories/turns
                valid_trajs = [t for t in all_trajs if t.valid and t.total_reward is not None]
                infra_trajs = [t for t in all_trajs if not t.valid]
                ep_rewards = [float(t.total_reward) for t in valid_trajs if t.total_reward is not None]
                valid_turns = [tr for t in valid_trajs for tr in t.turns]
                n_vt = max(1, len(valid_turns))
                t1_turns = [tr for tr in valid_turns if tr.turn == 1]
                t2_turns = [tr for tr in valid_turns if tr.turn == 2]

                mean_r = sum(ep_rewards) / len(ep_rewards) if ep_rewards else None
                std_r = (
                    math.sqrt(sum((r - mean_r) ** 2 for r in ep_rewards) / len(ep_rewards))
                    if ep_rewards and mean_r is not None
                    else None
                )
                mean_sp = (
                    sum(t.best_speedup for t in valid_trajs) / len(valid_trajs) if valid_trajs else 1.0
                )
                max_sp = max((t.best_speedup for t in valid_trajs), default=1.0)

                step_rec: dict[str, Any] = {
                    "step": step,
                    "lr": round(lr_cur, 8),
                    "sampler_path": sampler_path,
                    "loss_fn": args.loss_fn,
                    "tasks": [t.task_id for t in batch_tasks],
                    "total_trajectories": len(all_trajs),
                    "valid_trajectories": len(valid_trajs),
                    "infra_error_trajectories": len(infra_trajs),
                    "valid_groups": valid_groups,
                    "skipped_zero_var_groups": skipped_zero_var_groups,
                    "datums_used": len(datums),
                    "completion_tokens_trained": comp_tokens_trained,
                    "skipped_optim": skipped_optim,
                    "mean_reward": round(mean_r, 4) if mean_r is not None else None,
                    "std_reward": round(std_r, 4) if std_r is not None else None,
                    "min_reward": round(min(ep_rewards), 4) if ep_rewards else None,
                    "max_reward": round(max(ep_rewards), 4) if ep_rewards else None,
                    "keep_rate": round(sum(1 for tr in valid_turns if tr.kept) / n_vt, 4),
                    "turn1_keep_rate": round(
                        sum(1 for tr in t1_turns if tr.kept) / max(1, len(t1_turns)), 4
                    ),
                    "turn2_keep_rate": round(
                        sum(1 for tr in t2_turns if tr.kept) / max(1, len(t2_turns)), 4
                    )
                    if t2_turns
                    else None,
                    "recovery_rate": round(
                        sum(1 for tr in t2_turns if tr.recovered) / max(1, len(t2_turns)), 4
                    )
                    if t2_turns
                    else None,
                    "stack_rate": round(
                        sum(1 for tr in t2_turns if tr.stacked) / max(1, len(t2_turns)), 4
                    )
                    if t2_turns
                    else None,
                    "crash_rate": round(sum(1 for tr in valid_turns if tr.category == "crash") / n_vt, 4),
                    "exactness_fail_rate": round(
                        sum(1 for tr in valid_turns if tr.category == "exactness_fail") / n_vt, 4
                    ),
                    "lint_fail_rate": round(
                        sum(1 for tr in valid_turns if tr.category in ("lint_fail", "memory_fail")) / n_vt, 4
                    ),
                    "parse_error_rate": round(
                        sum(1 for tr in valid_turns if tr.category == "parse_error") / n_vt, 4
                    ),
                    "truncated_rate": round(
                        sum(1 for tr in valid_turns if tr.category == "truncated") / n_vt, 4
                    ),
                    "mean_speedup": round(mean_sp, 4),
                    "max_speedup": round(max_sp, 4),
                    "fb_metrics": fb_metrics,
                    "optim_metrics": optim_metrics,
                    "rollout_wall_s": round(rollout_wall_s, 2),
                    "train_wall_s": round(train_wall_s, 2),
                    "wall_s": round(time.monotonic() - step_t0, 2),
                }

                # Periodic checkpoints
                if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
                    ckpt_snap = trainer.save_weights_for_sampler(f"rl-ckpt-step-{step}").result()
                    ckpt_state = trainer.save_state(f"rl-state-step-{step}").result()
                    step_rec["ckpt_sampler_path"] = getattr(ckpt_snap, "path", str(ckpt_snap))
                    step_rec["ckpt_state_path"] = getattr(ckpt_state, "path", str(ckpt_state))
                    summary["checkpoints"].append(
                        {
                            "step": step,
                            "sampler_path": step_rec["ckpt_sampler_path"],
                            "state_path": step_rec["ckpt_state_path"],
                        }
                    )

                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(step_rec, ensure_ascii=False) + "\n")
                summary["steps_log"].append(step_rec)

                print(
                    f"      step {step}/{args.steps}: "
                    f"mean_r={step_rec['mean_reward']} keep={step_rec['keep_rate']:.2f} "
                    f"crash={step_rec['crash_rate']:.2f} ex_fail={step_rec['exactness_fail_rate']:.2f} "
                    f"mean_sp={step_rec['mean_speedup']:.3f}x "
                    f"groups={valid_groups}/{args.tasks_per_step} datums={len(datums)} "
                    f"toks={comp_tokens_trained} lr={lr_cur:.2e} "
                    f"(rollout={rollout_wall_s:.1f}s train={train_wall_s:.1f}s)"
                )

        # Save final checkpoint
        final_snap = trainer.save_weights_for_sampler("rl-final").result()
        final_state = trainer.save_state("rl-state-final").result()
        summary["final_sampler_path"] = getattr(final_snap, "path", str(final_snap))
        summary["final_state_path"] = getattr(final_state, "path", str(final_state))
        summary["checkpoints"].append(
            {
                "step": args.steps,
                "sampler_path": summary["final_sampler_path"],
                "state_path": summary["final_state_path"],
            }
        )

        if args.promote_model_id and session_name:
            print(f"      Promoting latest checkpoint to '{args.promote_model_id}'...")
            promoted = _promote_latest_checkpoint(
                api_key=api_key,
                session_name=session_name,
                output_model_id=args.promote_model_id,
                base_model=args.base_model,
            )
            if promoted:
                summary["promoted_model"] = promoted
                print(f"      Promoted -> {promoted.get('name')} ({promoted.get('state')})")
    finally:
        if args.delete_session_on_exit:
            try:
                sid = svc.training_session_id
                svc.delete_training_session()
                summary["session_deleted"] = True
                print(f"      Deleted serverless training session ({sid}) to free slot.")
            except Exception as exc:
                summary["session_deleted"] = False
                summary["session_delete_error"] = f"{type(exc).__name__}: {exc}"
                print(f"      Warning: failed to delete training session: {type(exc).__name__}: {exc}")
        svc.close()

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== RL TRAINING COMPLETE ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "steps_log"}, indent=2))
    return summary


if __name__ == "__main__":
    main()
