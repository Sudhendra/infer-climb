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
import re
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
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
from infer_climb.tools.lxe_kb import LxeKnowledgeBase, TechniqueHit
from infer_climb.train.fireworks_sft import (
    _extract_ce_nll_and_tokens,
    close_provider_service,
    encode_sft_record,
    get_provider_types,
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
from infer_climb.verifier import lint_patch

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
REWARD_KEEP_LOG2_CAP: float = 6.00
REWARD_TURN2_RECOVERY_BONUS: float = 0.35
REWARD_TURN2_STACK_LOG2_COEFF: float = 0.50

# v4_ceiling reward profile constants
REWARD_PROFILES: tuple[str, ...] = ("v2", "v4_ceiling")
REWARD_V4_CRASH: float = -0.45
REWARD_V4_SP_CAP: float = 10.0
REWARD_V4_LOG2_CAP: float = 4.50
REWARD_V4_STACK_LOG2_CAP: float = 3.00
REWARD_V4_MILESTONE_2P5: float = 0.50
REWARD_V4_MILESTONE_4P0: float = 0.75
REWARD_V4_TURN1_DOMINANCE: float = 0.30
REWARD_V4_TURN_CAP: float = 6.50
REWARD_V4_RETURN_CAP: float = 7.00

DEFAULT_GAMMA: float = 0.4
DEFAULT_ADV_STD_FLOOR: float = 0.25
DEFAULT_ADV_CLIP: float = 3.0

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
    prev_cum_speedup: float = 1.0
    cum_speedup: float | None = None


def is_candidate_harness_crash(exc: Exception) -> bool:
    """Distinguish candidate compile/runtime crashes from Modal transport/infra errors."""
    msg = str(exc).lower()
    return "timing harness failed" in msg or "timing harness timed out" in msg


def _compact_reason(reason: str, limit: int = 400) -> str:
    """Preserve both front (exception headline) and tail (traceback end) when compacting."""
    text = (reason or "").strip()
    if len(text) <= limit:
        return text
    if limit <= 130:
        half = max(1, (limit - 5) // 2)
        tail_len = max(1, limit - half - 5)
        return f"{text[:half]} ... {text[-tail_len:]}"
    head_len = limit - 120
    tail_len = 110
    return f"{text[:head_len]} ... {text[-tail_len:]}"


def compute_hierarchical_turn_reward(
    inp: TurnOutcomeInput,
    log2_cap: float = REWARD_KEEP_LOG2_CAP,
    *,
    reward_profile: str = "v2",
) -> tuple[float | None, str]:
    """Compute exact hierarchical hardware reward and category for a single turn.

    Returns ``(reward, category)`` where ``reward is None`` signals an infrastructure
    failure that must be masked out of group statistics and RL loss.
    """
    if reward_profile not in REWARD_PROFILES:
        raise ValueError(f"Unknown reward_profile {reward_profile!r}; expected one of {REWARD_PROFILES}")
    is_v4 = reward_profile == "v4_ceiling"

    if inp.infra_error:
        return None, "infra_error"
    if inp.finish_reason == "length":
        return REWARD_TRUNCATED, "truncated"
    if inp.parse_error:
        return REWARD_PARSE_ERROR, "parse_error"
    if not inp.lint_passed:
        return REWARD_LINT_OR_MEMORY_FAIL, "lint_fail"
    if inp.harness_crashed:
        return (REWARD_V4_CRASH if is_v4 else REWARD_CRASH), "crash"
    if not inp.memory_passed:
        return REWARD_LINT_OR_MEMORY_FAIL, "memory_fail"
    if not inp.exactness_passed:
        return REWARD_EXACTNESS_FAIL, "exactness_fail"

    if inp.kept:
        gain = max(0.0, float(inp.median_gain or 0.0))
        speedup = 1.0 + gain
        if is_v4:
            sp_capped = min(REWARD_V4_SP_CAP, speedup)
            log2_sp = math.log2(max(1.0, sp_capped))
            reward = REWARD_KEEP_BASE + min(REWARD_V4_LOG2_CAP, REWARD_KEEP_LOG2_COEFF * log2_sp)

            # Cumulative speedup first-crossing milestones (2.5x and 4.0x)
            prev_cum = max(1.0, float(inp.prev_cum_speedup))
            cum_sp = float(inp.cum_speedup) if inp.cum_speedup is not None else prev_cum * speedup
            if prev_cum < 2.5 <= cum_sp:
                reward += REWARD_V4_MILESTONE_2P5
            if prev_cum < 4.0 <= cum_sp:
                reward += REWARD_V4_MILESTONE_4P0

            # Turn-1 dominance bonus for strong immediate speedup (>= 2.5x)
            if inp.turn == 1 and speedup >= 2.5:
                reward += REWARD_V4_TURN1_DOMINANCE

            if inp.turn >= 2:
                if inp.prev_category in RECOVERY_ELIGIBLE_PREV_CATEGORIES:
                    reward += REWARD_TURN2_RECOVERY_BONUS
                elif inp.prev_category == "keep":
                    reward += REWARD_TURN2_STACK_LOG2_COEFF * min(REWARD_V4_STACK_LOG2_CAP, log2_sp)
            return float(min(REWARD_V4_TURN_CAP, reward)), "keep"

        log2_sp = math.log2(max(1.0, speedup))
        reward = REWARD_KEEP_BASE + min(log2_cap, REWARD_KEEP_LOG2_COEFF * log2_sp)
        if inp.turn >= 2:
            if inp.prev_category in RECOVERY_ELIGIBLE_PREV_CATEGORIES:
                reward += REWARD_TURN2_RECOVERY_BONUS
            elif inp.prev_category == "keep":
                reward += REWARD_TURN2_STACK_LOG2_COEFF * min(
                    log2_cap / REWARD_KEEP_LOG2_COEFF, log2_sp
                )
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
    arm: str = "D_rl"
    kb_query: str | None = None
    kb_hit_ids: list[str] = field(default_factory=list)
    kb_prompt_ids: list[int] | None = None
    kb_comp_ids: list[int] | None = None
    kb_comp_logprobs: list[float] | None = None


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
    arm: str = "D_rl"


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


def compute_turn_returns(
    turns: Sequence[TurnRollout | float],
    gamma: float = DEFAULT_GAMMA,
    *,
    return_cap: float | None = None,
) -> list[float]:
    """Compute gated discounted return-to-go per turn (RL v2 credit assignment).

    Iterates backwards from ``T - 1`` to ``0``:
      - If ``r_t < 0``: ``G_t = r_t`` (a crashing/failed/slower turn is NEVER boosted
        by a later recovery turn).
      - If ``r_t >= 0``: ``G_t = r_t + gamma * max(0.0, G_{t+1})`` (a winning/neutral
        turn receives discounted credit for positive future stacking, without being
        unfairly penalized by a later crash), optionally capped at ``return_cap``.
    """
    n = len(turns)
    if n == 0:
        return []
    returns = [0.0] * n
    next_g = 0.0
    for idx in range(n - 1, -1, -1):
        item = turns[idx]
        raw_r = item.reward if isinstance(item, TurnRollout) else item
        if raw_r is None or not math.isfinite(float(raw_r)):
            returns[idx] = 0.0
            next_g = 0.0
            continue
        r_t = float(raw_r)
        if r_t < 0.0:
            g_t = r_t
        else:
            g_t = r_t + gamma * max(0.0, next_g)
            if return_cap is not None:
                g_t = min(float(return_cap), g_t)
        returns[idx] = float(g_t)
        next_g = g_t
    return returns


def compute_turn_group_advantages(
    trajectories: Sequence[TrajectoryRollout],
    *,
    gamma: float = DEFAULT_GAMMA,
    std_floor: float = DEFAULT_ADV_STD_FLOOR,
    adv_clip: float = DEFAULT_ADV_CLIP,
    std_eps: float = 1e-6,
    return_cap: float | None = None,
) -> tuple[dict[tuple[int, int], float], dict[str, Any]]:
    """Compute per-turn group-relative advantages with Dr.GRPO variance floor & clipping.

    For each turn index ``t`` (0-based across ``traj.turns``), computes group mean
    ``mean_t`` and std ``std_t`` across all valid trajectories that reached turn ``t``
    using discounted per-turn returns :func:`compute_turn_returns`. Skips turn-group
    ``t`` when fewer than 2 valid trajectories exist or ``std_t < std_eps``.

    Returns ``(adv_by_traj_turn, stats)`` where ``adv_by_traj_turn`` maps
    ``(traj_idx, turn_idx) -> clipped_advantage``.
    """
    valid_returns: dict[int, list[float]] = {}
    max_turns = 0
    for idx, traj in enumerate(trajectories):
        if not traj.valid or not traj.turns:
            continue
        if any(tr.reward is None or not math.isfinite(float(tr.reward)) for tr in traj.turns):
            continue
        rets = compute_turn_returns(traj.turns, gamma=gamma, return_cap=return_cap)
        valid_returns[idx] = rets
        max_turns = max(max_turns, len(rets))

    n_valid = len(valid_returns)
    if n_valid < 2:
        return {}, {
            "n_valid": n_valid,
            "turns": {},
            "valid_turn_groups": 0,
            "skipped_zero_var_turns": 0,
            "skipped_reason": "too_few_valid",
        }

    adv_by_traj_turn: dict[tuple[int, int], float] = {}
    turn_stats: dict[int, dict[str, Any]] = {}
    valid_turn_groups = 0
    skipped_zero_var_turns = 0

    for t in range(max_turns):
        pairs = [(idx, rets[t]) for idx, rets in valid_returns.items() if t < len(rets)]
        if len(pairs) < 2:
            turn_stats[t] = {
                "n_valid": len(pairs),
                "mean": pairs[0][1] if len(pairs) == 1 else None,
                "std": 0.0,
                "denom": std_floor,
                "skipped_reason": "too_few_valid",
            }
            continue

        vals = [g for _, g in pairs]
        mean_t = sum(vals) / len(vals)
        var_t = sum((g - mean_t) ** 2 for g in vals) / len(vals)
        std_t = math.sqrt(var_t)
        if std_t < std_eps:
            skipped_zero_var_turns += 1
            turn_stats[t] = {
                "n_valid": len(pairs),
                "mean": mean_t,
                "std": std_t,
                "denom": max(std_t, std_floor),
                "skipped_reason": "zero_variance",
            }
            continue

        denom = max(std_t, std_floor)
        for idx, g_val in pairs:
            raw_adv = (g_val - mean_t) / denom
            clipped = max(-adv_clip, min(adv_clip, raw_adv))
            adv_by_traj_turn[(idx, t)] = float(clipped)
        valid_turn_groups += 1
        turn_stats[t] = {
            "n_valid": len(pairs),
            "mean": mean_t,
            "std": std_t,
            "denom": denom,
            "skipped_reason": None,
        }

    skipped_reason: str | None = None
    if not adv_by_traj_turn:
        skipped_reason = "zero_variance" if skipped_zero_var_turns > 0 else "too_few_valid"

    return adv_by_traj_turn, {
        "n_valid": n_valid,
        "turns": turn_stats,
        "valid_turn_groups": valid_turn_groups,
        "skipped_zero_var_turns": skipped_zero_var_turns,
        "skipped_reason": skipped_reason,
    }


def parse_levels_arg(levels_arg: str | None) -> set[int] | None:
    """Parse optional comma-separated ``--levels`` CLI argument (e.g. ``'1,2'`` -> ``{1, 2}``)."""
    if levels_arg is None:
        return None
    parts = [p.strip() for p in levels_arg.split(",") if p.strip()]
    if not parts:
        return None
    allowed: set[int] = set()
    for p in parts:
        try:
            allowed.add(int(p))
        except ValueError as exc:
            raise ValueError(f"Invalid level in --levels {levels_arg!r}: {p!r}") from exc
    return allowed


def filter_tasks_by_levels(
    tasks: Sequence[TaskSpec],
    levels: str | set[int] | None,
) -> list[TaskSpec]:
    """Filter tasks by ``int(t.metadata.get('level', 0)) in allowed_levels``."""
    allowed = parse_levels_arg(levels) if isinstance(levels, str) else levels
    if not allowed:
        return list(tasks)
    filtered = [t for t in tasks if int(t.metadata.get("level", 0)) in allowed]
    if not filtered:
        raise ValueError(f"No tasks matched --levels={sorted(allowed)}")
    return filtered


def parse_exclude_tasks_arg(exclude_arg: str | None) -> list[str]:
    """Parse comma-separated ``--exclude-tasks`` IDs or substrings (e.g. ``'kb-l1-012,kb-l2-042'``)."""
    if not exclude_arg:
        return []
    return [p.strip() for p in exclude_arg.split(",") if p.strip()]


def filter_tasks_excluding(
    tasks: Sequence[TaskSpec],
    exclude: str | Sequence[str] | None,
) -> list[TaskSpec]:
    """Drop any task whose ``task_id`` equals or contains any pattern in ``exclude``."""
    patterns = parse_exclude_tasks_arg(exclude) if isinstance(exclude, str) else [str(p).strip() for p in (exclude or []) if str(p).strip()]
    if not patterns:
        return list(tasks)
    kept = [t for t in tasks if not any(pat in t.task_id for pat in patterns)]
    if not kept:
        raise ValueError(f"All tasks excluded by --exclude-tasks={patterns!r}")
    return kept


def sample_stratified_task_batch(
    tasks: Sequence[TaskSpec],
    batch_size: int,
    rng: random.Random,
    level_pools: dict[str, list[TaskSpec]],
) -> list[TaskSpec]:
    """Sample a level-balanced task batch without replacement per epoch.

    Balances 50/50 across L1 vs L2/L3 (which is 50/50 L1 vs L2 when filtered to
    ``--levels 1,2``), or evenly across all present levels when L1 is absent
    (e.g. ``--levels 2,3``). Refills each stratum pool cleanly when exhausted
    and avoids duplicate task IDs within the same step whenever possible.
    """
    if batch_size <= 0 or not tasks:
        return []

    l1_tasks = [t for t in tasks if int(t.metadata.get("level", 0)) == 1]
    non_l1_tasks = [t for t in tasks if int(t.metadata.get("level", 0)) != 1]

    def _draw(key: str, source: list[TaskSpec], count: int, exclude_ids: set[str]) -> list[TaskSpec]:
        if count <= 0 or not source:
            return []
        pool = level_pools.setdefault(key, [])
        drawn: list[TaskSpec] = []
        for _ in range(count):
            if not pool:
                pool.extend(source)
                rng.shuffle(pool)
            if pool[-1].task_id in exclude_ids and len(pool) > 1:
                for swap_idx in range(len(pool) - 2, -1, -1):
                    if pool[swap_idx].task_id not in exclude_ids:
                        pool[-1], pool[swap_idx] = pool[swap_idx], pool[-1]
                        break
            picked = pool.pop()
            drawn.append(picked)
            exclude_ids.add(picked.task_id)
        return drawn

    chosen_ids: set[str] = set()
    if l1_tasks and non_l1_tasks:
        n_l1 = batch_size // 2
        n_other = batch_size - n_l1
        batch = _draw("l1", l1_tasks, n_l1, chosen_ids) + _draw("l2_l3", non_l1_tasks, n_other, chosen_ids)
    else:
        by_level: dict[int, list[TaskSpec]] = {}
        for t in tasks:
            lvl = int(t.metadata.get("level", 0))
            by_level.setdefault(lvl, []).append(t)
        levels_present = sorted(by_level)
        if len(levels_present) >= 2:
            base = batch_size // len(levels_present)
            rem = batch_size - base * len(levels_present)
            batch = []
            for idx, lvl in enumerate(levels_present):
                cnt = base + (1 if idx < rem else 0)
                batch.extend(_draw(f"l{lvl}", by_level[lvl], cnt, chosen_ids))
        elif l1_tasks:
            batch = _draw("l1", l1_tasks, batch_size, chosen_ids)
        else:
            batch = _draw("l2_l3", non_l1_tasks, batch_size, chosen_ids)

    rng.shuffle(batch)
    return batch


def build_rl_datum(
    prompt_ids: Sequence[int],
    comp_ids: Sequence[int],
    comp_logprobs: Sequence[float],
    advantage: float,
    *,
    max_seq_tokens: int = 16384,
    include_weights: bool = False,
    include_sequence_ratio_mask: bool = False,
    types_mod: Any = sdk,
) -> Any | None:
    """Build a next-token-shifted RL Datum aligned to Fireworks/Tinker schema.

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

    loss_fn_inputs: dict[str, Any] = {
        "target_tokens": types_mod.TensorData.from_numpy(np.asarray(target_ids, dtype=np.int64)),
        "logprobs": types_mod.TensorData.from_numpy(np.asarray(logprobs, dtype=np.float32)),
        "advantages": types_mod.TensorData.from_numpy(np.asarray(advantages, dtype=np.float32)),
    }
    if include_weights:
        weights = [0.0] * prompt_mask + [1.0] * n_comp
        loss_fn_inputs["weights"] = types_mod.TensorData.from_numpy(np.asarray(weights, dtype=np.float32))
    if include_sequence_ratio_mask:
        seq_mask = [0.0] * prompt_mask + [1.0] * n_comp
        loss_fn_inputs["sequence_ratio_mask"] = types_mod.TensorData.from_numpy(
            np.asarray(seq_mask, dtype=np.float32)
        )

    return types_mod.Datum(
        model_input=types_mod.ModelInput.from_ints(input_ids),
        loss_fn_inputs=loss_fn_inputs,
    )


def build_turn_rl_datums(
    tr: TurnRollout,
    advantage: float,
    *,
    max_seq_tokens: int = 16384,
    include_weights: bool = False,
    include_sequence_ratio_mask: bool = False,
    types_mod: Any = sdk,
) -> tuple[list[Any], int]:
    """Build RL Datum items for a turn (KB-search datum + code datum when KB was queried).

    Returns ``(datums, completion_tokens_count)``. Both the KB-search turn and the follow-up
    code turn share the turn's advantage so RL trains what to query AND how to use hits.
    """
    if tr.reward is None:
        return [], 0
    out: list[Any] = []
    comp_tokens = 0
    if tr.kb_prompt_ids and tr.kb_comp_ids and tr.kb_comp_logprobs:
        d_kb = build_rl_datum(
            tr.kb_prompt_ids,
            tr.kb_comp_ids,
            tr.kb_comp_logprobs,
            advantage,
            max_seq_tokens=max_seq_tokens,
            include_weights=include_weights,
            include_sequence_ratio_mask=include_sequence_ratio_mask,
            types_mod=types_mod,
        )
        if d_kb is not None:
            out.append(d_kb)
            comp_tokens += len(tr.kb_comp_ids)
    if tr.comp_ids and tr.comp_logprobs:
        d_code = build_rl_datum(
            tr.prompt_ids,
            tr.comp_ids,
            tr.comp_logprobs,
            advantage,
            max_seq_tokens=max_seq_tokens,
            include_weights=include_weights,
            include_sequence_ratio_mask=include_sequence_ratio_mask,
            types_mod=types_mod,
        )
        if d_code is not None:
            out.append(d_code)
            comp_tokens += len(tr.comp_ids)
    return out, comp_tokens


# --------------------------------------------------------------------------- SFT-anchor replay


def _datum_token_count(datum: Any) -> int:
    mi = getattr(datum, "model_input", None)
    if mi is None:
        return 0
    if hasattr(mi, "to_ints"):
        return len(mi.to_ints())
    return int(getattr(mi, "length", 0))


def load_sft_replay_datums(
    jsonl_path: Path,
    tok: Any,
    tmpl: Any,
    eos_id: int,
    *,
    max_seq_tokens: int = 16384,
    reasoning_effort: str = "low",
    template_kwargs: dict[str, Any] | None = None,
    min_tokens: int = 0,
    types_mod: Any = sdk,
) -> list[Any]:
    """Load and pre-encode an SFT JSONL dataset into ``cross_entropy`` Datum objects."""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"SFT replay dataset not found: {jsonl_path}")
    datums: list[Any] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        enc = encode_sft_record(
            tok,
            tmpl,
            eos_id,
            json.loads(line),
            max_seq_tokens=max_seq_tokens,
            reasoning_effort=reasoning_effort,
            template_kwargs=template_kwargs,
            types_mod=types_mod,
        )
        if enc is not None:
            datum, n_in, _n_resp = enc
            if min_tokens > 0 and n_in < min_tokens:
                continue
            datums.append(datum)
    return datums


class SftReplayPool:
    """Cycling shuffled without-replacement sampler over pre-encoded SFT datums."""

    def __init__(self, datums: Sequence[Any], *, seed: int = 42, min_tokens: int = 0) -> None:
        if min_tokens > 0:
            self._all: list[Any] = [d for d in datums if _datum_token_count(d) >= min_tokens]
        else:
            self._all = list(datums)
        self._rng = random.Random(seed)
        self._pool: list[Any] = []

    def __len__(self) -> int:
        return len(self._all)

    def sample_batch(self, batch_size: int) -> list[Any]:
        if batch_size <= 0 or not self._all:
            return []
        batch: list[Any] = []
        for _ in range(batch_size):
            if not self._pool:
                self._pool = list(self._all)
                self._rng.shuffle(self._pool)
            batch.append(self._pool.pop())
        return batch


def maybe_run_sft_replay_step(
    *,
    trainer: Any,
    step: int,
    lr_cur: float,
    replay_pool: SftReplayPool | None,
    replay_every: int,
    replay_batch: int,
    replay_lr_scale: float,
    weight_decay: float = 0.01,
    grad_clip_norm: float = 1.0,
    types_mod: Any = sdk,
) -> dict[str, Any] | None:
    """Run one gentle SFT-anchor ``cross_entropy`` update every ``replay_every`` RL steps."""
    if replay_pool is None or len(replay_pool) == 0 or replay_every <= 0 or replay_batch <= 0:
        return None
    if step <= 0 or step % replay_every != 0:
        return None
    batch = replay_pool.sample_batch(replay_batch)
    if not batch:
        return None
    t0 = time.monotonic()
    replay_lr = float(lr_cur) * float(replay_lr_scale)
    fb = trainer.forward_backward(batch, "cross_entropy").result()
    trainer.optim_step(
        types_mod.AdamParams(
            learning_rate=replay_lr,
            weight_decay=weight_decay,
            grad_clip_norm=grad_clip_norm,
        )
    ).result()
    metrics = dict(getattr(fb, "metrics", None) or {})
    _loss_sum, resp_toks, sft_loss = _extract_ce_nll_and_tokens(metrics, batch)
    return {
        "sft_replay_loss": round(float(sft_loss), 5),
        "sft_replay_lr": round(replay_lr, 8),
        "sft_replay_datums": len(batch),
        "sft_replay_response_tokens": resp_toks,
        "sft_replay_wall_s": round(time.monotonic() - t0, 2),
    }


# --------------------------------------------------------------------------- mixed bare + KB helpers


def assign_mixed_kb_arms(
    tasks: Sequence[TaskSpec],
    *,
    base_arm: Arm,
    mixed_kb_prob: float,
    rng: random.Random,
) -> list[Arm]:
    """Assign per-task arms balancing ``B_lxe_method`` (+KB) evenly across present task levels.

    When ``mixed_kb_prob == 0.5`` with e.g. 2 L1 + 2 L2 tasks, assigns exactly 1 L1 + 1 L2
    to ``B_lxe_method`` and the remaining 1 L1 + 1 L2 to ``base_arm``.
    """
    n = len(tasks)
    if n == 0:
        return []
    if mixed_kb_prob <= 0.0:
        return [base_arm] * n
    if mixed_kb_prob >= 1.0:
        return ["B_lxe_method"] * n

    target_kb = max(0, min(n, int(round(n * mixed_kb_prob))))
    by_level: dict[int, list[int]] = {}
    for idx, task in enumerate(tasks):
        lvl = int(task.metadata.get("level", 0))
        by_level.setdefault(lvl, []).append(idx)

    kb_indices: set[int] = set()
    remainders: list[tuple[float, float, int, list[int]]] = []
    for lvl in sorted(by_level):
        idxs = list(by_level[lvl])
        rng.shuffle(idxs)
        exact = len(idxs) * mixed_kb_prob
        take = int(math.floor(exact))
        kb_indices.update(idxs[:take])
        leftover = idxs[take:]
        if leftover:
            remainders.append((exact - take, rng.random(), lvl, leftover))

    needed = target_kb - len(kb_indices)
    if needed > 0 and remainders:
        remainders.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _frac, _tie, _lvl, leftover in remainders:
            if needed <= 0:
                break
            kb_indices.add(leftover[0])
            needed -= 1

    return ["B_lxe_method" if i in kb_indices else base_arm for i in range(n)]


def _safe_kb_search(
    kb: Any,
    query: str,
    *,
    hardware: str = "L4",
    limit: int = 3,
) -> list[TechniqueHit]:
    """Query ``kb`` with hardware filter and graceful unfiltered fallback; never raises."""
    hits: list[TechniqueHit] = []
    try:
        hits = list(kb.search(query, hardware=hardware, limit=limit) or [])
    except TypeError:
        try:
            hits = list(kb.search(query, limit=limit) or [])
        except Exception:
            return []
    except Exception:
        return []
    if not hits:
        try:
            hits = list(kb.search(query, limit=limit) or [])
        except Exception:
            return []
    return hits


def _format_kb_hits_message(query: str, hits: Sequence[TechniqueHit]) -> str:
    """Format follow-up KB hits message matching ``runner.py``'s ``B_lxe_method`` format."""
    lines = ["## Knowledge base hits"]
    if hits:
        for hit in hits:
            hw = ", ".join(hit.hardware) if hit.hardware else "any"
            lines.append(f"- [{hit.id}] {hit.name} ({hit.category}; hardware: {hw}; source: {hit.source})")
            lines.append(f"  {hit.summary.strip()}")
            if hit.body:
                lines.append("  " + hit.body.strip().replace("\n", "\n  "))
    else:
        lines.append(f"(no matching techniques found for query: {query!r})")
    lines += [
        "",
        "Note: you have used all knowledge-base lookups for this turn. Commit a candidate now; "
        "a reply without <code> or <patch> is invalid.",
        "",
        "Propose the next single change in the required response format.",
    ]
    return "\n".join(lines)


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


# --------------------------------------------------------------------------- Serverless SMI sampler & rolling deployer

FIREWORKS_API_BASE_URL = "https://api.fireworks.ai"
FIREWORKS_COMPLETIONS_URL = "https://api.fireworks.ai/inference/v1/completions"
SMI_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504})
_MODEL_ID_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def parse_keep_steps_arg(keep_steps_arg: str | None) -> set[int]:
    """Parse optional comma-separated ``--smi-keep-steps`` CLI argument (e.g. ``'6,12'`` -> ``{6, 12}``)."""
    if keep_steps_arg is None:
        return set()
    parts = [p.strip() for p in keep_steps_arg.split(",") if p.strip()]
    keep: set[int] = set()
    for part in parts:
        try:
            keep.add(int(part))
        except ValueError as exc:
            raise ValueError(f"Invalid step in --smi-keep-steps {keep_steps_arg!r}: {part!r}") from exc
    return keep


def _sanitize_model_id_prefix(raw: str, *, max_len: int = 56) -> str:
    """Convert an arbitrary string into a valid Fireworks lowercase model-ID prefix."""
    cleaned = re.sub(r"[^a-z0-9-]+", "-", raw.strip().lower()).strip("-")
    if not cleaned:
        cleaned = "infer-climb-rl-live"
    cleaned = cleaned[:max_len].rstrip("-")
    if not cleaned:
        cleaned = "infer-climb-rl-live"
    return cleaned


def _normalize_model_resource(account_id: str, model_name_or_id: str) -> tuple[str, str]:
    """Return ``(full_model_name, model_id)`` for either a short model ID or full resource name."""
    raw = model_name_or_id.strip().strip("/")
    if raw.startswith("accounts/"):
        parts = raw.split("/")
        if len(parts) >= 4 and parts[2] == "models":
            return raw, parts[3]
        return raw, parts[-1]
    if raw.startswith("models/"):
        model_id = raw.split("/", 1)[1]
        return f"accounts/{account_id}/models/{model_id}", model_id
    return f"accounts/{account_id}/models/{raw}", raw


def _normalize_dm_resource(account_id: str, dm_name_or_id: str) -> tuple[str, str]:
    """Return ``(full_dm_name, dm_id)`` for any deployedModel resource name or short ID."""
    raw = dm_name_or_id.strip().strip("/")
    if raw.startswith("accounts/"):
        parts = raw.split("/")
        if len(parts) >= 4 and parts[2] == "deployedModels":
            return raw, parts[3]
        return raw, parts[-1]
    if raw.startswith("deployedModels/"):
        dm_id = raw.split("/", 1)[1]
        return f"accounts/{account_id}/deployedModels/{dm_id}", dm_id
    return f"accounts/{account_id}/deployedModels/{raw}", raw


def _extract_account_id(
    api_key: str,
    *,
    session_name: str | None = None,
    init_model: str | None = None,
    api_base_url: str = FIREWORKS_API_BASE_URL,
    client: httpx.Client | None = None,
) -> str:
    """Resolve Fireworks account ID from ``session_name``, ``init_model``, or ``/v1/accounts``."""
    for resource in (session_name, init_model):
        if resource and resource.strip().startswith("accounts/"):
            parts = resource.strip().split("/")
            if len(parts) >= 2 and parts[1]:
                return parts[1]
    headers = {"Authorization": f"Bearer {api_key}"}
    url = f"{api_base_url.rstrip('/')}/v1/accounts"
    resp = client.get(url, headers=headers, timeout=20.0) if client is not None else httpx.get(url, headers=headers, timeout=20.0)
    resp.raise_for_status()
    accounts = resp.json().get("accounts") or []
    if not accounts:
        raise RuntimeError("No Fireworks accounts returned for API key")
    return str(accounts[0]["name"]).rstrip("/").rsplit("/", 1)[-1]


@dataclass(frozen=True)
class SMISampledSequence:
    """Drop-in ``SampledSequence`` compatible with ``FiretitanSamplingClient``."""

    tokens: list[int]
    logprobs: list[float]
    stop_reason: str
    text: str = ""


@dataclass(frozen=True)
class SMISampleResponse:
    """Drop-in ``SampleResponse`` compatible with ``FiretitanSamplingClient``."""

    sequences: list[SMISampledSequence]


class _ImmediateFuture:
    """Minimal ``Future``-compatible wrapper returned by :meth:`ServerlessSMISampler.sample`."""

    def __init__(self, value: SMISampleResponse) -> None:
        self._value = value

    def result(self, timeout: float | None = None) -> SMISampleResponse:  # noqa: ARG002
        return self._value


def _parse_smi_completions_response(data: Mapping[str, Any]) -> tuple[list[int], list[float], str, str]:
    """Parse Fireworks Serverless SMI ``/inference/v1/completions`` response strictly.

    Extracts exact completion token IDs and per-token logprobs, validating length equality
    and finiteness so a malformed server response marks the trajectory ``infra_error``
    instead of silently corrupting RL importance ratios.
    """
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("smi_sampler_error: empty choices returned")

    choice = choices[0] or {}
    lp_obj = choice.get("logprobs") or {}
    raw_obj = choice.get("raw_output") or {}

    raw_comp_ids = lp_obj.get("token_ids")
    if not raw_comp_ids:
        raw_comp_ids = raw_obj.get("completion_token_ids")
    if not raw_comp_ids:
        raise RuntimeError("smi_sampler_error: empty completion token_ids returned")

    raw_lps = lp_obj.get("token_logprobs")
    if raw_lps is None:
        raise RuntimeError(
            f"smi_sampler_error: token_logprobs missing (tokens={len(raw_comp_ids)})"
        )

    comp_ids = [int(t) for t in raw_comp_ids]
    if len(comp_ids) != len(raw_lps):
        raise RuntimeError(
            f"smi_sampler_error: token_ids/token_logprobs length mismatch "
            f"(tokens={len(comp_ids)}, logprobs={len(raw_lps)})"
        )

    comp_logprobs = [0.0 if lp is None else float(lp) for lp in raw_lps]
    if any(not math.isfinite(lp) for lp in comp_logprobs):
        raise RuntimeError("smi_sampler_error: non-finite logprob returned")

    text = str(choice.get("text") or "")
    raw_finish = str(choice.get("finish_reason") or "stop").lower()
    finish_reason = "length" if "length" in raw_finish else "stop"
    return comp_ids, comp_logprobs, finish_reason, text


class ServerlessSMISampler:
    """Drop-in on-policy sampler backed by Fireworks Serverless SMI ``/inference/v1/completions``.

    Sends exact integer ``prompt`` token IDs (zero re-tokenization drift) and parses exact
    ``logprobs.token_ids``, ``logprobs.token_logprobs``, and ``raw_output.completion_token_ids``.
    Exposes both :meth:`sample_tokens` and a ``FiretitanSamplingClient``-compatible
    :meth:`sample` method for seamless drop-in use in :func:`_sample_one_turn` and
    :func:`run_wave_rollouts`.
    """

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str,
        base_url: str = FIREWORKS_COMPLETIONS_URL,
        timeout_s: float = 180.0,
        max_retries: int = 5,
        backoff_base_s: float = 1.0,
        backoff_max_s: float = 30.0,
        max_connections: int = 64,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.timeout_s = float(timeout_s)
        self.max_retries = max(1, int(max_retries))
        self.backoff_base_s = float(backoff_base_s)
        self.backoff_max_s = float(backoff_max_s)
        self._sleep = sleep_fn
        self._owns_client = client is None
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if client is not None:
            self._client = client
        else:
            self._client = httpx.Client(
                timeout=httpx.Timeout(self.timeout_s),
                limits=httpx.Limits(
                    max_connections=max(32, max_connections),
                    max_keepalive_connections=max(16, max_connections // 2),
                ),
            )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> ServerlessSMISampler:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def sample_tokens(
        self,
        prompt_token_ids: Sequence[int],
        *,
        max_tokens: int = 4096,
        temperature: float = 0.8,
        top_p: float = 1.0,
        stop_strings: Sequence[str] | None = None,
        seed: int | None = None,
        timeout_s: float | None = None,
    ) -> tuple[list[int], list[float], str, str]:
        """POST integer ``prompt_token_ids`` to Serverless SMI and return ``(comp_ids, logprobs, finish_reason, text)``."""
        payload: dict[str, Any] = {
            "model": self.model_name,
            "prompt": [int(t) for t in prompt_token_ids],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "logprobs": 1,
            "raw_output": True,
        }
        stops = [str(s) for s in (stop_strings or []) if s]
        if stops:
            payload["stop"] = stops
        if seed is not None:
            payload["seed"] = int(seed)

        req_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        last_exc: Exception | None = None
        last_status: int | None = None
        last_body = ""

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.post(
                    self.base_url,
                    headers=self._headers,
                    json=payload,
                    timeout=req_timeout,
                )
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    delay = min(self.backoff_max_s, self.backoff_base_s * (2 ** (attempt - 1)))
                    self._sleep(delay)
                    continue
                raise RuntimeError(
                    f"smi_sampler_error: {type(exc).__name__}: {exc}"
                ) from exc

            if resp.status_code == 200:
                try:
                    data = resp.json()
                except Exception as exc:
                    raise RuntimeError(f"smi_sampler_error: invalid JSON response: {exc}") from exc
                return _parse_smi_completions_response(data)

            last_status = resp.status_code
            last_body = (resp.text or "")[:300]
            if resp.status_code in SMI_RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                retry_after = resp.headers.get("Retry-After")
                delay = min(self.backoff_max_s, self.backoff_base_s * (2 ** (attempt - 1)))
                if retry_after:
                    try:
                        delay = min(self.backoff_max_s, max(0.0, float(retry_after)))
                    except ValueError:
                        pass
                self._sleep(delay)
                continue

            raise RuntimeError(f"smi_sampler_error: HTTP {last_status}: {last_body}")

        if last_exc is not None:
            raise RuntimeError(f"smi_sampler_error: {type(last_exc).__name__}: {last_exc}") from last_exc
        raise RuntimeError(f"smi_sampler_error: HTTP {last_status}: {last_body}")

    def sample(
        self,
        prompt: Any,
        num_samples: int = 1,  # noqa: ARG002
        sampling_params: Any = None,
        *,
        timeout_s: float | None = None,
    ) -> _ImmediateFuture:
        """``FiretitanSamplingClient.sample(...)``-compatible entry point."""
        prompt_ids = prompt.to_ints() if hasattr(prompt, "to_ints") else [int(t) for t in prompt]
        max_tokens = 4096
        temperature = 0.8
        top_p = 1.0
        stop_strings: list[str] | None = None
        seed: int | None = None
        if sampling_params is not None:
            if getattr(sampling_params, "max_tokens", None) is not None:
                max_tokens = int(sampling_params.max_tokens)
            if getattr(sampling_params, "temperature", None) is not None:
                temperature = float(sampling_params.temperature)
            if getattr(sampling_params, "top_p", None) is not None:
                top_p = float(sampling_params.top_p)
            raw_stop = getattr(sampling_params, "stop", None)
            if isinstance(raw_stop, str):
                stop_strings = [raw_stop]
            elif raw_stop is not None:
                stop_strings = [str(s) for s in raw_stop if isinstance(s, str)]
            if getattr(sampling_params, "seed", None) is not None:
                seed = int(sampling_params.seed)

        comp_ids, comp_logprobs, finish_reason, text = self.sample_tokens(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_strings=stop_strings,
            seed=seed,
            timeout_s=timeout_s,
        )
        seq = SMISampledSequence(
            tokens=comp_ids,
            logprobs=comp_logprobs,
            stop_reason=finish_reason,
            text=text,
        )
        return _ImmediateFuture(SMISampleResponse(sequences=[seq]))


class ServerlessSMIRollingDeployer:
    """Rolling Serverless SMI LoRA swapper for strictly on-policy RL without exceeding the 3-slot limit.

    After each RL optimizer step ``s``, promotes the freshly saved sampler weights to
    ``{rolling_prefix}-s{s:02d}``, unloads the previous temporary rolling ``deployedModel``
    (never touching ``init_model``), deploys the new model onto Serverless SMI, waits until
    ``DEPLOYED``, deletes the previous temporary model unless its step is in ``keep_steps``
    (or it is ``init_model``), and returns a fresh :class:`ServerlessSMISampler`.
    """

    def __init__(
        self,
        *,
        api_key: str,
        account_id: str,
        session_name: str,
        base_model: str,
        rolling_prefix: str,
        init_model: str | None = None,
        keep_steps: set[int] | None = None,
        api_base_url: str = FIREWORKS_API_BASE_URL,
        completions_url: str = FIREWORKS_COMPLETIONS_URL,
        sample_timeout_s: float = 180.0,
        deploy_timeout_s: float = 300.0,
        deploy_poll_s: float = 3.0,
        ready_timeout_s: float = 120.0,
        ready_poll_s: float = 2.0,
        ckpt_poll_attempts: int = 15,
        ckpt_poll_s: float = 2.0,
        max_connections: int = 64,
        ctrl_client: Any = None,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key
        self.account_id = account_id
        self.session_name = session_name
        self.base_model = base_model
        self.rolling_prefix = rolling_prefix
        self.init_model: str | None = (
            _normalize_model_resource(account_id, init_model)[0] if init_model else None
        )
        self.keep_steps: set[int] = set(keep_steps or set())
        self.api_base_url = api_base_url.rstrip("/")
        self.completions_url = completions_url
        self.sample_timeout_s = float(sample_timeout_s)
        self.deploy_timeout_s = float(deploy_timeout_s)
        self.deploy_poll_s = float(deploy_poll_s)
        self.ready_timeout_s = float(ready_timeout_s)
        self.ready_poll_s = float(ready_poll_s)
        self.ckpt_poll_attempts = max(1, int(ckpt_poll_attempts))
        self.ckpt_poll_s = float(ckpt_poll_s)
        self.max_connections = int(max_connections)
        self._sleep = sleep_fn
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        self._owns_ctrl = ctrl_client is None
        self._ctrl = ctrl_client if ctrl_client is not None else sdk.FireworksClient(api_key=api_key)
        self._owns_http = http_client is None
        self._http = (
            http_client
            if http_client is not None
            else httpx.Client(timeout=httpx.Timeout(60.0))
        )

        # Rolling slot state — ONLY tracks temporary deployedModels/models created by this deployer
        self.current_dm_id: str | None = None
        self.current_dm_name: str | None = None
        self.current_model_id: str | None = None
        self.current_model_name: str | None = None
        self.current_step: int | None = None

        self.kept_models: list[str] = []
        self.deleted_models: list[str] = []
        self.deleted_deployed_models: list[str] = []
        self._promoted_ckpt_names: set[str] = set()

    def close(self) -> None:
        if self._owns_http:
            self._http.close()
        if self._owns_ctrl and hasattr(self._ctrl, "close"):
            self._ctrl.close()

    def model_id_for_step(self, step: int) -> str:
        return f"{self.rolling_prefix}-s{step:02d}"

    def make_sampler(self, model_name: str) -> ServerlessSMISampler:
        return ServerlessSMISampler(
            model_name=model_name,
            api_key=self.api_key,
            base_url=self.completions_url,
            timeout_s=self.sample_timeout_s,
            max_connections=self.max_connections,
            sleep_fn=self._sleep,
        )

    def make_init_sampler(self) -> ServerlessSMISampler:
        if not self.init_model:
            raise ValueError("init_model is not set on ServerlessSMIRollingDeployer")
        return self.make_sampler(self.init_model)

    def _find_promotable_checkpoint(self, ckpt_path: str, ckpt_label: str) -> dict[str, Any]:
        """Poll session checkpoints until the newly saved sampler checkpoint appears as promotable."""
        target_id = ckpt_path.rstrip("/").rsplit("/", 1)[-1] if ckpt_path else ckpt_label
        last_cands: list[dict[str, Any]] = []

        for attempt in range(1, self.ckpt_poll_attempts + 1):
            ckpts = self._ctrl.list_training_session_checkpoints(self.session_name)
            cands = [c for c in ckpts if c.get("promotable")]
            last_cands = cands
            if cands:
                # Prefer exact match on the saved checkpoint label/suffix
                for cand in cands:
                    cname = str(cand.get("name") or "")
                    cid = cname.rstrip("/").rsplit("/", 1)[-1]
                    if cid in (target_id, ckpt_label) or cname.endswith(f"/{ckpt_label}"):
                        return cand
                # If no exact label match on final attempt, fall back to newest unpromoted checkpoint
                if attempt == self.ckpt_poll_attempts:
                    unpromoted = [c for c in cands if c.get("name") not in self._promoted_ckpt_names]
                    pool = unpromoted or cands
                    return max(
                        pool,
                        key=lambda row: datetime.fromisoformat(
                            str(row.get("createTime", "1970-01-01T00:00:00Z")).replace("Z", "+00:00")
                        ),
                    )
            if attempt < self.ckpt_poll_attempts:
                self._sleep(self.ckpt_poll_s)

        raise RuntimeError(
            f"No promotable checkpoint matching {target_id!r} found in session {self.session_name} "
            f"(saw {len(last_cands)} promotable candidate(s))"
        )

    def wait_model_ready(self, full_model_name: str) -> dict[str, Any]:
        """Poll ``GET /v1/{full_model_name}`` until ``state == 'READY'``."""
        norm_name, _ = _normalize_model_resource(self.account_id, full_model_name)
        url = f"{self.api_base_url}/v1/{norm_name}"
        deadline = time.monotonic() + self.ready_timeout_s
        last_state: str | None = None
        while True:
            resp = self._http.get(url, headers=self._headers, timeout=30.0)
            if resp.status_code == 200:
                data = resp.json()
                last_state = str(data.get("state") or "")
                if last_state == "READY":
                    return data
                if last_state in ("FAILED", "ERROR", "DELETED"):
                    raise RuntimeError(f"Model {norm_name} entered terminal state {last_state}: {data}")
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Timed out after {self.ready_timeout_s:.0f}s waiting for model {norm_name} READY (last_state={last_state})"
                )
            self._sleep(self.ready_poll_s)

    def unload_deployed_model(self, dm_id_or_name: str) -> None:
        """Unload a Serverless SMI ``deployedModel`` so the 3-slot limit is never exceeded."""
        full_dm_name, dm_id = _normalize_dm_resource(self.account_id, dm_id_or_name)
        url = f"{self.api_base_url}/v1/accounts/{self.account_id}/deployedModels/{dm_id}"
        resp = self._http.delete(url, headers=self._headers, timeout=30.0)
        if resp.status_code not in (200, 202, 204, 404):
            raise RuntimeError(
                f"Failed to DELETE {full_dm_name} (HTTP {resp.status_code}): {(resp.text or '')[:300]}"
            )
        # If Fireworks marks it DELETING asynchronously, wait briefly until slot clears
        if resp.status_code in (200, 202) and resp.text:
            try:
                body = resp.json()
            except Exception:
                body = {}
            if str(body.get("state") or "") == "DELETING":
                deadline = time.monotonic() + 60.0
                while time.monotonic() < deadline:
                    gr = self._http.get(url, headers=self._headers, timeout=20.0)
                    if gr.status_code == 404:
                        break
                    if gr.status_code == 200 and str(gr.json().get("state") or "") != "DELETING":
                        break
                    self._sleep(1.5)
        self.deleted_deployed_models.append(dm_id)

    def deploy_serverless_model(self, full_model_name: str) -> tuple[str, str]:
        """Deploy ``full_model_name`` onto Serverless SMI and poll until ``state == 'DEPLOYED'``."""
        norm_model, _ = _normalize_model_resource(self.account_id, full_model_name)
        post_url = f"{self.api_base_url}/v1/accounts/{self.account_id}/deployedModels"
        payload = {"model": norm_model, "serverless": True}

        resp: httpx.Response | None = None
        for attempt in range(1, 6):
            resp = self._http.post(post_url, headers=self._headers, json=payload, timeout=30.0)
            if resp.status_code in (200, 201):
                break
            if resp.status_code in (409, 429, 502, 503, 504) and attempt < 5:
                self._sleep(min(15.0, 2.0 * attempt))
                continue
            raise RuntimeError(
                f"Failed to deploy {norm_model} on Serverless SMI (HTTP {resp.status_code}): {(resp.text or '')[:300]}"
            )
        assert resp is not None
        raw_dm_name = str(resp.json().get("name") or "")
        if not raw_dm_name:
            raise RuntimeError(f"deployedModels POST returned no 'name' for {norm_model}: {resp.text[:300]}")
        full_dm_name, dm_id = _normalize_dm_resource(self.account_id, raw_dm_name)
        poll_url = f"{self.api_base_url}/v1/accounts/{self.account_id}/deployedModels/{dm_id}"

        deadline = time.monotonic() + self.deploy_timeout_s
        last_state: str | None = None
        while True:
            gr = self._http.get(poll_url, headers=self._headers, timeout=30.0)
            if gr.status_code == 200:
                body = gr.json()
                last_state = str(body.get("state") or "")
                if last_state == "DEPLOYED":
                    return full_dm_name, dm_id
                if last_state in ("FAILED", "ERROR", "DELETED"):
                    raise RuntimeError(
                        f"DeployedModel {full_dm_name} entered terminal state {last_state}: {body}"
                    )
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Timed out after {self.deploy_timeout_s:.0f}s waiting for {full_dm_name} DEPLOYED (last_state={last_state})"
                )
            self._sleep(self.deploy_poll_s)

    def delete_model(self, model_id_or_name: str) -> None:
        """Delete a temporary promoted model (refuses to ever delete ``init_model``)."""
        full_name, model_id = _normalize_model_resource(self.account_id, model_id_or_name)
        if self.init_model and full_name == self.init_model:
            return
        url = f"{self.api_base_url}/v1/accounts/{self.account_id}/models/{model_id}"
        resp = self._http.delete(url, headers=self._headers, timeout=30.0)
        if resp.status_code not in (200, 202, 204, 404):
            raise RuntimeError(
                f"Failed to DELETE model {full_name} (HTTP {resp.status_code}): {(resp.text or '')[:300]}"
            )
        self.deleted_models.append(model_id)

    def swap_after_step(self, *, trainer: Any, step: int) -> ServerlessSMISampler:
        """Save, promote, swap Serverless SMI slot, clean up previous temporary model, and return a new sampler."""
        # 1. Save sampler weights
        ckpt_label = f"rl-smi-s{step:02d}"
        snap = trainer.save_weights_for_sampler(ckpt_label).result()
        ckpt_path = getattr(snap, "path", str(snap))

        # 2. Promote checkpoint to {prefix}-s{step:02d}
        output_model_id = self.model_id_for_step(step)
        promotable = self._find_promotable_checkpoint(ckpt_path, ckpt_label)
        model_info = self._ctrl.promote_session_checkpoint(
            name=promotable["name"],
            output_model_id=output_model_id,
            base_model=self.base_model,
        )
        self._promoted_ckpt_names.add(str(promotable["name"]))
        raw_model_name = str(model_info.get("name") or output_model_id)
        full_model_name, resolved_model_id = _normalize_model_resource(self.account_id, raw_model_name)

        # 3. Wait until promoted model is READY
        if str(model_info.get("state") or "") != "READY":
            self.wait_model_ready(full_model_name)

        # 4. Unload previous temporary rolling deployedModel BEFORE deploying new one (never exceeds 3-slot limit!)
        prev_dm_id = self.current_dm_id
        prev_model_id = self.current_model_id
        prev_model_name = self.current_model_name
        prev_step = self.current_step

        if prev_dm_id is not None:
            self.unload_deployed_model(prev_dm_id)
            self.current_dm_id = None
            self.current_dm_name = None

        # 5-6. Deploy new model onto Serverless SMI and poll until DEPLOYED
        dm_name, dm_id = self.deploy_serverless_model(full_model_name)
        self.current_dm_name = dm_name
        self.current_dm_id = dm_id
        self.current_model_id = resolved_model_id
        self.current_model_name = full_model_name
        self.current_step = step

        # 7. Delete previous temporary model unless its step is in keep_steps or it is init_model
        if prev_model_id is not None and prev_model_name != self.init_model:
            if prev_step is not None and prev_step in self.keep_steps:
                if prev_model_name and prev_model_name not in self.kept_models:
                    self.kept_models.append(prev_model_name)
            else:
                self.delete_model(prev_model_id)

        # 8. Return fresh ServerlessSMISampler for step + 1
        return self.make_sampler(full_model_name)

    def finalize(self, *, final_model_name: str | None = None) -> dict[str, Any]:
        """Leave the final promoted model cleanly deployed (if one was promoted) and summarize SMI state."""
        norm_final: str | None = (
            _normalize_model_resource(self.account_id, final_model_name)[0]
            if final_model_name
            else None
        )
        try:
            if (
                norm_final is not None
                and self.current_dm_id is not None
                and self.current_model_name != norm_final
            ):
                prev_dm_id = self.current_dm_id
                prev_model_id = self.current_model_id
                prev_model_name = self.current_model_name
                prev_step = self.current_step

                self.wait_model_ready(norm_final)
                self.unload_deployed_model(prev_dm_id)
                self.current_dm_id = None
                self.current_dm_name = None

                dm_name, dm_id = self.deploy_serverless_model(norm_final)
                self.current_dm_name = dm_name
                self.current_dm_id = dm_id
                self.current_model_name = norm_final
                self.current_model_id = _normalize_model_resource(self.account_id, norm_final)[1]

                if prev_model_id is not None and prev_model_name != self.init_model:
                    if prev_step is not None and prev_step in self.keep_steps:
                        if prev_model_name and prev_model_name not in self.kept_models:
                            self.kept_models.append(prev_model_name)
                    else:
                        self.delete_model(prev_model_id)
            elif (
                self.current_model_name is not None
                and self.current_step is not None
                and self.current_step in self.keep_steps
                and self.current_model_name not in self.kept_models
            ):
                self.kept_models.append(self.current_model_name)

            return {
                "deployed_model": self.current_model_name or self.init_model,
                "deployed_model_resource": self.current_dm_name,
                "deployed_step": self.current_step,
                "init_model": self.init_model,
                "final_promoted_model": norm_final,
                "kept_models": list(self.kept_models),
                "deleted_models": list(self.deleted_models),
                "deleted_deployed_models": list(self.deleted_deployed_models),
            }
        finally:
            self.close()


# --------------------------------------------------------------------------- multi-turn rollout worker


def _sample_one_turn(
    sampling_client: Any,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    stop_strings: list[str],
    seed: int,
    timeout_s: float = 600.0,
    max_retries: int = 3,
    types_mod: Any = sdk,
) -> tuple[list[int], list[float], str]:
    """Sample one completion and return ``(comp_ids, comp_logprobs, finish_reason)``."""
    params = types_mod.SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stop=stop_strings,
        seed=seed,
    )
    # ServerlessSMISampler already manages HTTP retry/backoff internally and should fail fast on data errors
    attempts = 1 if isinstance(sampling_client, ServerlessSMISampler) else max(1, int(max_retries))
    last_exc: Exception | None = None
    res = None
    for attempt in range(1, attempts + 1):
        try:
            if isinstance(sampling_client, ServerlessSMISampler):
                res = sampling_client.sample(
                    prompt=types_mod.ModelInput.from_ints(prompt_ids),
                    num_samples=1,
                    sampling_params=params,
                    timeout_s=timeout_s,
                ).result(timeout=timeout_s)
            else:
                res = sampling_client.sample(
                    prompt=types_mod.ModelInput.from_ints(prompt_ids),
                    num_samples=1,
                    sampling_params=params,
                ).result(timeout=timeout_s)
            break
        except Exception as exc:
            last_exc = exc
            if attempt < attempts:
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
    sampling_client: Any,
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
    reward_cap: float = REWARD_KEEP_LOG2_CAP,
    reward_profile: str = "v2",
    types_mod: Any = sdk,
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
                types_mod=types_mod,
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
                        reason = _compact_reason(err_text, limit=750)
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
                prev_cum_speedup=cum_speedup,
            ),
            log2_cap=reward_cap,
            reward_profile=reward_profile,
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
            entry = f"{label} -- {_compact_reason(reason, limit=320)}"
            if entry not in dead_list:
                dead_list.append(entry)

        compact_hist_reason = _compact_reason(reason, limit=550)
        history.append(
            {
                "turn": turn,
                "hypothesis": hypothesis,
                "outcome": outcome,
                "median_gain": median_gain,
                "reason": compact_hist_reason,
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
                reason=compact_hist_reason,
                hypothesis=hypothesis[:240],
                finish_reason=finish_reason,
                kept=kept,
                median_gain=median_gain,
                turn_speedup=turn_speedup,
                cum_speedup=cum_speedup,
                recovered=recovered,
                stacked=stacked,
                wall_s=time.monotonic() - t0,
                arm=arm,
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
        arm=arm,
    )


@dataclass
class _WaveTrajState:
    """Mutable per-trajectory state carried across synchronized wave turns."""

    task_idx: int
    task: TaskSpec
    group_idx: int
    rollout_seed: int
    best_code: str
    arm: Arm = "D_rl"
    use_kb: bool = False
    system_prompt: str = ""
    require_bound: bool = True
    show_dead_list: bool = True
    pending_hits: list[TechniqueHit] = field(default_factory=list)
    cum_speedup: float = 1.0
    history: list[dict[str, Any]] = field(default_factory=list)
    dead_list: list[str] = field(default_factory=list)
    turn_rollouts: list[TurnRollout] = field(default_factory=list)
    prev_category: str | None = None
    valid: bool = True
    infra_error_reason: str | None = None


def _run_local_lint(adapter: Any, task: TaskSpec, best_code: str, candidate_code: str) -> Any:
    """Run static anti-hack capture lint locally on CPU without touching the GPU executor."""
    if hasattr(adapter, "lint_only"):
        return adapter.lint_only(task.model_copy(update={"baseline_code": best_code}), candidate_code)
    return lint_patch(candidate_code, best_code, mode="kernel")


def run_wave_rollouts(
    *,
    tasks: Sequence[TaskSpec],
    group_size: int,
    sampling_client: Any,
    adapter: Any,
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
    sample_workers: int = 12,
    modal_workers: int = 8,
    reward_cap: float = REWARD_KEEP_LOG2_CAP,
    reward_profile: str = "v2",
    sample_fn: Any = None,
    kb: Any = None,
    mixed_kb_prob: float = 0.0,
    kb_hardware: str = "L4",
    kb_limit: int = 3,
    task_arms: Mapping[str, Arm] | Sequence[Arm] | None = None,
    types_mod: Any = sdk,
) -> dict[str, list[TrajectoryRollout]]:
    """Execute synchronized wave-batched multi-turn rollouts across all tasks in a step.

    For each turn ``1..turns``:
      - Wave 1 (Fireworks sampling): sample ALL active trajectories in parallel
        (``sample_workers``) with zero Modal GPU containers running.
      - Wave 1b (Optional KB follow-up): for KB-enabled ``B_lxe_method`` trajectories
        that emitted ``<kb_query>`` / ``<kb_search>`` without code/patch, run KB search
        and ONE parallel follow-up sampling wave (capped at 1 KB query per turn).
      - Wave 2 (Local CPU parse + AST lint): decode, parse ``<code/patch>``, apply
        patch, and run static anti-hack capture lint locally; drop truncated,
        parse-error, and lint-failing candidates before touching Modal.
      - Wave 3 (Modal GPU burst): submit ONLY lint-passing candidates to
        ``adapter.evaluate(...)`` in parallel (``modal_workers``) so all GPU evals
        run back-to-back and Modal containers spin down cleanly during the next
        turn's sampling wave.
      - Wave 4 (State update): compute hierarchical rewards, update incumbent code,
        cumulative speedup, dead list, history, and ``prev_category``.
    """
    if sample_fn is not None:
        sampler = sample_fn
    else:

        def sampler(client: Any, prompt_ids: list[int], **kwargs: Any) -> tuple[list[int], list[float], str]:
            return _sample_one_turn(client, prompt_ids, types_mod=types_mod, **kwargs)

    if isinstance(task_arms, Mapping):
        assigned_arms: list[Arm] = [task_arms.get(t.task_id, arm) for t in tasks]
    elif task_arms is not None:
        assigned_arms = list(task_arms)
        if len(assigned_arms) != len(tasks):
            raise ValueError(f"task_arms length ({len(assigned_arms)}) != tasks length ({len(tasks)})")
    else:
        assigned_arms = assign_mixed_kb_arms(
            tasks,
            base_arm=arm,
            mixed_kb_prob=mixed_kb_prob,
            rng=random.Random(base_seed),
        )

    prompt_cache: dict[tuple[Arm, bool], str] = {}

    def _get_system_prompt(a: Arm, use_kb_flag: bool) -> str:
        key = (a, use_kb_flag)
        if key not in prompt_cache:
            prompt_cache[key] = build_system_prompt(a, include_lxe_tool=use_kb_flag)
        return prompt_cache[key]

    kw = dict(template_kwargs)
    kw["reasoning_effort"] = normalize_reasoning_effort(family, reasoning_effort)

    states: list[_WaveTrajState] = []
    for t_idx, task in enumerate(tasks):
        t_arm = assigned_arms[t_idx]
        t_use_kb = bool(kb is not None and t_arm == "B_lxe_method")
        t_system = _get_system_prompt(t_arm, t_use_kb)
        t_req_bound = arm_requires_bound(t_arm)
        t_show_dead = arm_shows_dead_list(t_arm)
        for g_idx in range(group_size):
            states.append(
                _WaveTrajState(
                    task_idx=t_idx,
                    task=task,
                    group_idx=g_idx,
                    rollout_seed=base_seed + t_idx * 100 + g_idx,
                    best_code=task.baseline_code,
                    arm=t_arm,
                    use_kb=t_use_kb,
                    system_prompt=t_system,
                    require_bound=t_req_bound,
                    show_dead_list=t_show_dead,
                )
            )

    for turn in range(1, turns + 1):
        active_indices = [i for i, st in enumerate(states) if st.valid]
        if not active_indices:
            break

        # ---- Wave 1: Build prompts & sample ALL active trajectories on Fireworks ----
        prompt_ids_by_idx: dict[int, list[int]] = {}
        state_str_by_idx: dict[int, str] = {}
        turn_t0_by_idx: dict[int, float] = {}
        for i in active_indices:
            st = states[i]
            turn_t0_by_idx[i] = time.monotonic()
            state_str = format_turn_state(
                st.task,
                turn,
                st.best_code,
                st.history,
                st.dead_list,
                kb_hits=st.pending_hits or None,
                show_dead_list=st.show_dead_list,
            )
            st.pending_hits = []
            state_str_by_idx[i] = state_str
            prompt_str = tmpl.render(
                messages=[{"role": "system", "content": st.system_prompt}, {"role": "user", "content": state_str}],
                add_generation_prompt=True,
                **kw,
            )
            prompt_ids_by_idx[i] = [int(tid) for tid in tok.encode(prompt_str, add_special_tokens=False).ids]

        sampled_by_idx: dict[int, tuple[list[int], list[float], str]] = {}
        sample_err_by_idx: dict[int, str] = {}
        with ThreadPoolExecutor(max_workers=max(1, sample_workers)) as sample_pool:
            fut_to_idx = {
                sample_pool.submit(
                    sampler,
                    sampling_client,
                    prompt_ids_by_idx[i],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop_strings=stop_strings,
                    seed=states[i].rollout_seed + turn * 1009,
                    timeout_s=sample_timeout_s,
                ): i
                for i in active_indices
            }
            for fut in as_completed(fut_to_idx):
                i = fut_to_idx[fut]
                try:
                    sampled_by_idx[i] = fut.result()
                except Exception as exc:
                    sample_err_by_idx[i] = redact_secrets(str(exc))[:400]

        # Record sampler infra errors immediately
        for i, err_msg in sample_err_by_idx.items():
            st = states[i]
            st.turn_rollouts.append(
                TurnRollout(
                    turn=turn,
                    prompt_ids=prompt_ids_by_idx[i],
                    comp_ids=[],
                    comp_logprobs=[],
                    reward=None,
                    category="infra_error",
                    outcome="error",
                    reason=err_msg,
                    cum_speedup=st.cum_speedup,
                    wall_s=time.monotonic() - turn_t0_by_idx[i],
                    arm=st.arm,
                )
            )
            st.valid = False
            st.infra_error_reason = err_msg

        # ---- Wave 1b: Optional KB lookup + ONE follow-up sampling wave (capped at 1 per turn) ----
        kb_step_by_idx: dict[int, dict[str, Any]] = {}
        inline_kb_by_idx: dict[int, tuple[str, list[str]]] = {}
        if kb is not None:
            for i in active_indices:
                if i not in sampled_by_idx:
                    continue
                st = states[i]
                if not st.use_kb:
                    continue
                comp_ids, comp_logprobs, finish_reason = sampled_by_idx[i]
                if finish_reason == "length":
                    continue
                decoded = tok.decode(comp_ids, skip_special_tokens=False)
                cleaned = _strip_trailing_stops(decoded, stop_strings)
                _reasoning, content = split_reasoning_and_content(cleaned, starts_in_think=starts_in_think)
                proposal = parse_llm_response(content, require_bound=st.require_bound)
                if proposal.kb_query and not proposal.code and not proposal.patch:
                    kb_step_by_idx[i] = {
                        "kb_query": proposal.kb_query,
                        "kb_prompt_ids": prompt_ids_by_idx[i],
                        "kb_comp_ids": comp_ids,
                        "kb_comp_logprobs": comp_logprobs,
                        "first_content": content,
                        "kb_hit_ids": [],
                    }
                elif proposal.kb_query and proposal.has_candidate:
                    hits = _safe_kb_search(kb, proposal.kb_query, hardware=kb_hardware, limit=kb_limit)
                    st.pending_hits = hits
                    inline_kb_by_idx[i] = (proposal.kb_query, [h.id for h in hits])

        if kb_step_by_idx:
            kb_hits_by_idx: dict[int, list[TechniqueHit]] = {}
            with ThreadPoolExecutor(max_workers=min(len(kb_step_by_idx), max(1, sample_workers))) as kb_pool:
                kb_fut_to_idx = {
                    kb_pool.submit(
                        _safe_kb_search,
                        kb,
                        kb_rec["kb_query"],
                        hardware=kb_hardware,
                        limit=kb_limit,
                    ): i
                    for i, kb_rec in kb_step_by_idx.items()
                }
                for fut in as_completed(kb_fut_to_idx):
                    i = kb_fut_to_idx[fut]
                    try:
                        kb_hits_by_idx[i] = fut.result()
                    except Exception:
                        kb_hits_by_idx[i] = []

            for i, kb_rec in kb_step_by_idx.items():
                st = states[i]
                hits = kb_hits_by_idx.get(i, [])
                kb_rec["kb_hit_ids"] = [h.id for h in hits]
                kb_hits_msg = _format_kb_hits_message(kb_rec["kb_query"], hits)
                followup_prompt_str = tmpl.render(
                    messages=[
                        {"role": "system", "content": st.system_prompt},
                        {"role": "user", "content": state_str_by_idx[i]},
                        {"role": "assistant", "content": kb_rec["first_content"]},
                        {"role": "user", "content": kb_hits_msg},
                    ],
                    add_generation_prompt=True,
                    **kw,
                )
                prompt_ids_by_idx[i] = [
                    int(tid) for tid in tok.encode(followup_prompt_str, add_special_tokens=False).ids
                ]

            followup_err_by_idx: dict[int, str] = {}
            with ThreadPoolExecutor(max_workers=max(1, sample_workers)) as followup_pool:
                f_fut_to_idx = {
                    followup_pool.submit(
                        sampler,
                        sampling_client,
                        prompt_ids_by_idx[i],
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        stop_strings=stop_strings,
                        seed=states[i].rollout_seed + turn * 1009 + 503,
                        timeout_s=sample_timeout_s,
                    ): i
                    for i in kb_step_by_idx
                }
                for fut in as_completed(f_fut_to_idx):
                    i = f_fut_to_idx[fut]
                    try:
                        sampled_by_idx[i] = fut.result()
                    except Exception as exc:
                        followup_err_by_idx[i] = redact_secrets(str(exc))[:400]

            for i, err_msg in followup_err_by_idx.items():
                st = states[i]
                kb_rec = kb_step_by_idx[i]
                sampled_by_idx.pop(i, None)
                st.turn_rollouts.append(
                    TurnRollout(
                        turn=turn,
                        prompt_ids=prompt_ids_by_idx[i],
                        comp_ids=[],
                        comp_logprobs=[],
                        reward=None,
                        category="infra_error",
                        outcome="error",
                        reason=err_msg,
                        cum_speedup=st.cum_speedup,
                        wall_s=time.monotonic() - turn_t0_by_idx[i],
                        arm=st.arm,
                        kb_query=kb_rec["kb_query"],
                        kb_hit_ids=list(kb_rec["kb_hit_ids"]),
                        kb_prompt_ids=kb_rec["kb_prompt_ids"],
                        kb_comp_ids=kb_rec["kb_comp_ids"],
                        kb_comp_logprobs=kb_rec["kb_comp_logprobs"],
                    )
                )
                st.valid = False
                st.infra_error_reason = err_msg

        # ---- Wave 2: Local CPU decode, parse, patch-apply, and AST capture-lint ----
        parsed_by_idx: dict[int, dict[str, Any]] = {}
        gpu_eval_indices: list[int] = []
        for i in active_indices:
            if i not in sampled_by_idx:
                continue
            st = states[i]
            comp_ids, comp_logprobs, finish_reason = sampled_by_idx[i]
            decoded = tok.decode(comp_ids, skip_special_tokens=False)
            cleaned = _strip_trailing_stops(decoded, stop_strings)
            _reasoning, content = split_reasoning_and_content(cleaned, starts_in_think=starts_in_think)

            rec: dict[str, Any] = {
                "comp_ids": comp_ids,
                "comp_logprobs": comp_logprobs,
                "finish_reason": finish_reason,
                "infra_error": False,
                "parse_error": False,
                "lint_passed": True,
                "memory_passed": True,
                "harness_crashed": False,
                "exactness_passed": True,
                "kept": False,
                "median_gain": None,
                "hypothesis": "",
                "outcome": "invalid",
                "reason": "",
                "candidate": None,
            }

            if finish_reason == "length":
                rec["outcome"] = "invalid"
                rec["reason"] = (
                    "reply truncated at max_tokens; keep reasoning concise and emit complete <code>"
                )
            else:
                proposal = parse_llm_response(content, require_bound=st.require_bound)
                rec["hypothesis"] = proposal.hypothesis
                if proposal.errors or not proposal.has_candidate:
                    rec["parse_error"] = True
                    rec["outcome"] = "invalid"
                    rec["reason"] = "; ".join(proposal.errors) or "no candidate submitted"
                else:
                    try:
                        if proposal.patch is not None:
                            rec["candidate"] = apply_patch(st.best_code, proposal.patch)
                        else:
                            rec["candidate"] = proposal.code
                    except PatchApplyError as exc:
                        rec["parse_error"] = True
                        rec["outcome"] = "invalid"
                        rec["reason"] = f"patch did not apply: {exc}"

                if not rec["parse_error"] and rec["candidate"] is not None:
                    lint = _run_local_lint(adapter, st.task, st.best_code, rec["candidate"])
                    if not lint.passed:
                        rec["lint_passed"] = False
                        rules = ", ".join(sorted({f.rule for f in lint.findings if f.severity == "fail"}))
                        rec["outcome"] = "invalid"
                        rec["reason"] = f"capture lint failed: {rules}"
                    else:
                        gpu_eval_indices.append(i)

            parsed_by_idx[i] = rec

        # ---- Wave 3: Modal GPU burst (ONLY lint-passing candidates) ----
        if gpu_eval_indices:
            with ThreadPoolExecutor(max_workers=max(1, modal_workers)) as modal_pool:
                eval_fut_to_idx = {
                    modal_pool.submit(
                        adapter.evaluate,
                        states[i].task.model_copy(update={"baseline_code": states[i].best_code}),
                        parsed_by_idx[i]["candidate"],
                        aa_band,
                    ): i
                    for i in gpu_eval_indices
                }
                for fut in as_completed(eval_fut_to_idx):
                    i = eval_fut_to_idx[fut]
                    rec = parsed_by_idx[i]
                    try:
                        verdict = fut.result()
                    except Exception as exc:
                        err_text = redact_secrets(str(exc))
                        if is_candidate_harness_crash(exc):
                            rec["harness_crashed"] = True
                            rec["outcome"] = "invalid"
                            rec["reason"] = _compact_reason(err_text, limit=750)
                        else:
                            rec["infra_error"] = True
                            rec["outcome"] = "error"
                            rec["reason"] = f"Modal infra error ({type(exc).__name__}): {err_text[:400]}"
                    else:
                        rec["lint_passed"] = bool(verdict.lint.passed)
                        rec["memory_passed"] = (
                            bool(verdict.memory.passed) if verdict.memory is not None else True
                        )
                        rec["exactness_passed"] = bool(verdict.exactness.passed)
                        rec["kept"] = bool(verdict.kept)
                        rec["median_gain"] = (
                            verdict.timing.median_gain if verdict.timing is not None else None
                        )
                        if rec["kept"]:
                            rec["outcome"] = "keep"
                            rec["reason"] = (
                                verdict.timing.reason if verdict.timing is not None else "kept"
                            )
                        elif not rec["lint_passed"]:
                            rules = ", ".join(
                                sorted({f.rule for f in verdict.lint.findings if f.severity == "fail"})
                            )
                            rec["outcome"] = "invalid"
                            rec["reason"] = f"capture lint failed: {rules}"
                        elif not rec["memory_passed"] and verdict.memory is not None:
                            rec["outcome"] = "invalid"
                            rec["reason"] = f"memory gate failed: {verdict.memory.message}"
                        elif not rec["exactness_passed"]:
                            rec["outcome"] = "invalid"
                            rec["reason"] = f"exactness failed: {verdict.exactness.reason}"
                        elif verdict.timing is not None:
                            rec["outcome"] = verdict.timing.verdict
                            rec["reason"] = verdict.timing.reason
                        else:
                            rec["outcome"] = "reject"
                            rec["reason"] = "no timing available"

        # ---- Wave 4: State update ----
        for i in active_indices:
            if i not in parsed_by_idx:
                continue
            st = states[i]
            rec = parsed_by_idx[i]
            kb_rec = kb_step_by_idx.get(i)
            inline_kb = inline_kb_by_idx.get(i)
            tr_kb_query = (
                kb_rec["kb_query"]
                if kb_rec is not None
                else (inline_kb[0] if inline_kb is not None else None)
            )
            tr_kb_hit_ids = (
                list(kb_rec["kb_hit_ids"])
                if kb_rec is not None
                else (list(inline_kb[1]) if inline_kb is not None else [])
            )

            turn_reward, category = compute_hierarchical_turn_reward(
                TurnOutcomeInput(
                    turn=turn,
                    infra_error=rec["infra_error"],
                    finish_reason=rec["finish_reason"],
                    parse_error=rec["parse_error"],
                    lint_passed=rec["lint_passed"],
                    memory_passed=rec["memory_passed"],
                    harness_crashed=rec["harness_crashed"],
                    exactness_passed=rec["exactness_passed"],
                    kept=rec["kept"],
                    median_gain=rec["median_gain"],
                    aa_band=aa_band,
                    prev_category=st.prev_category,
                    prev_cum_speedup=st.cum_speedup,
                ),
                log2_cap=reward_cap,
                reward_profile=reward_profile,
            )

            if turn_reward is None:
                st.turn_rollouts.append(
                    TurnRollout(
                        turn=turn,
                        prompt_ids=prompt_ids_by_idx[i],
                        comp_ids=rec["comp_ids"],
                        comp_logprobs=rec["comp_logprobs"],
                        reward=None,
                        category="infra_error",
                        outcome="error",
                        reason=rec["reason"],
                        hypothesis=rec["hypothesis"],
                        finish_reason=rec["finish_reason"],
                        cum_speedup=st.cum_speedup,
                        wall_s=time.monotonic() - turn_t0_by_idx[i],
                        arm=st.arm,
                        kb_query=tr_kb_query,
                        kb_hit_ids=tr_kb_hit_ids,
                        kb_prompt_ids=kb_rec["kb_prompt_ids"] if kb_rec is not None else None,
                        kb_comp_ids=kb_rec["kb_comp_ids"] if kb_rec is not None else None,
                        kb_comp_logprobs=kb_rec["kb_comp_logprobs"] if kb_rec is not None else None,
                    )
                )
                st.valid = False
                st.infra_error_reason = rec["reason"]
                continue

            median_gain = rec["median_gain"]
            kept = rec["kept"]
            candidate = rec["candidate"]
            hypothesis = rec["hypothesis"]
            reason = rec["reason"]
            outcome = rec["outcome"]

            turn_speedup = 1.0 + max(0.0, float(median_gain or 0.0)) if kept else 1.0
            recovered = bool(
                turn >= 2 and kept and st.prev_category in RECOVERY_ELIGIBLE_PREV_CATEGORIES
            )
            stacked = bool(turn >= 2 and kept and st.prev_category == "keep")
            if kept and candidate is not None:
                st.best_code = candidate
                st.cum_speedup *= 1.0 + max(0.0, float(median_gain or 0.0))

            if category in ("crash", "exactness_fail", "lint_fail", "memory_fail", "slower") and (
                hypothesis.strip() or reason.strip()
            ):
                label = hypothesis.strip() or f"turn {turn} candidate"
                entry = f"{label} -- {_compact_reason(reason, limit=320)}"
                if entry not in st.dead_list:
                    st.dead_list.append(entry)

            compact_hist_reason = _compact_reason(reason, limit=550)
            st.history.append(
                {
                    "turn": turn,
                    "hypothesis": hypothesis,
                    "outcome": outcome,
                    "median_gain": median_gain,
                    "reason": compact_hist_reason,
                }
            )
            st.turn_rollouts.append(
                TurnRollout(
                    turn=turn,
                    prompt_ids=prompt_ids_by_idx[i],
                    comp_ids=rec["comp_ids"],
                    comp_logprobs=rec["comp_logprobs"],
                    reward=turn_reward,
                    category=category,
                    outcome=outcome,
                    reason=compact_hist_reason,
                    hypothesis=hypothesis[:240],
                    finish_reason=rec["finish_reason"],
                    kept=kept,
                    median_gain=median_gain,
                    turn_speedup=turn_speedup,
                    cum_speedup=st.cum_speedup,
                    recovered=recovered,
                    stacked=stacked,
                    wall_s=time.monotonic() - turn_t0_by_idx[i],
                    arm=st.arm,
                    kb_query=tr_kb_query,
                    kb_hit_ids=tr_kb_hit_ids,
                    kb_prompt_ids=kb_rec["kb_prompt_ids"] if kb_rec is not None else None,
                    kb_comp_ids=kb_rec["kb_comp_ids"] if kb_rec is not None else None,
                    kb_comp_logprobs=kb_rec["kb_comp_logprobs"] if kb_rec is not None else None,
                )
            )
            st.prev_category = category

    trajectories_by_task: dict[str, list[TrajectoryRollout]] = {t.task_id: [] for t in tasks}
    for st in states:
        total_reward = (
            float(sum(tr.reward for tr in st.turn_rollouts if tr.reward is not None))
            if st.valid
            else None
        )
        trajectories_by_task[st.task.task_id].append(
            TrajectoryRollout(
                task_id=st.task.task_id,
                group_idx=st.group_idx,
                turns=st.turn_rollouts,
                valid=st.valid,
                total_reward=total_reward,
                best_speedup=st.cum_speedup,
                infra_error_reason=st.infra_error_reason,
                arm=st.arm,
            )
        )
    for task_id in trajectories_by_task:
        trajectories_by_task[task_id].sort(key=lambda x: x.group_idx)
    return trajectories_by_task


# --------------------------------------------------------------------------- checkpoint promotion helper


def _promote_latest_checkpoint(
    *,
    api_key: str,
    session_name: str,
    output_model_id: str,
    base_model: str,
    preferred_label: str | None = None,
) -> dict[str, Any] | None:
    ctrl = sdk.FireworksClient(api_key=api_key)
    promotable = None
    for attempt in range(1, 11):
        ckpts = ctrl.list_training_session_checkpoints(session_name)
        cands = [c for c in ckpts if c.get("promotable")]
        if cands:
            if preferred_label:
                matched = [
                    c
                    for c in cands
                    if str(c.get("name") or "").rstrip("/").rsplit("/", 1)[-1] == preferred_label
                ]
                if matched:
                    promotable = matched[0]
                    break
                if attempt < 10:
                    time.sleep(2.0)
                    continue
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
        description="Multi-turn on-policy RL trainer (Arm D) via Fireworks or Tinker + Modal L4"
    )
    parser.add_argument("--provider", default="fireworks", choices=["fireworks", "tinker"])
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
        choices=["gspo", "dapo", "cispo", "ppo", "reinforce", "importance_sampling"],
    )
    parser.add_argument(
        "--credit-mode",
        default="per_turn",
        choices=["per_turn", "episode"],
        help="Credit assignment mode: per_turn (v2 discounted return-to-go + Dr.GRPO floor) or episode (v1 sum)",
    )
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA, help="Discount factor for per-turn return-to-go")
    parser.add_argument(
        "--adv-std-floor",
        type=float,
        default=DEFAULT_ADV_STD_FLOOR,
        help="Dr.GRPO advantage std floor to avoid amplifying micro-variance groups",
    )
    parser.add_argument("--adv-clip", type=float, default=DEFAULT_ADV_CLIP, help="Advantage clipping bound [-c, +c]")
    parser.add_argument(
        "--reward-cap",
        type=float,
        default=REWARD_KEEP_LOG2_CAP,
        help="Cap on 1.5 * log2(speedup) reward term (v2 default 6.0 covers up to 16x speedup)",
    )
    parser.add_argument(
        "--reward-profile",
        default="v2",
        choices=list(REWARD_PROFILES),
        help="Reward shaping profile: v2 (default) or v4_ceiling (crash=-0.45, sp<=10x, milestones, Turn-1 bonus, G_t<=7.0)",
    )
    parser.add_argument("--init-state", default=None, help="Resumable state checkpoint path for load_state()")
    parser.add_argument("--init-adapter", default=None, help="Promoted PEFT model resource for load_adapter()")
    parser.add_argument(
        "--init-sampler",
        default=None,
        help="Optional sampler snapshot path for step 1 (if omitted, saves a session-scoped snapshot before step 1; optional when --sampler-backend serverless_smi --smi-init-model is set)",
    )
    parser.add_argument(
        "--sampler-backend",
        default="training_sampler",
        choices=["training_sampler", "serverless_smi"],
        help="On-policy sampling backend: training_sampler (FiretitanSamplingClient) or serverless_smi (/inference/v1/completions with rolling LoRA swaps)",
    )
    parser.add_argument(
        "--smi-init-model",
        default=None,
        help="Optional full Fireworks model name already deployed on Serverless SMI for step 1 (e.g. accounts/train-wreck/models/infer-climb-glm53-restem-v3)",
    )
    parser.add_argument(
        "--smi-rolling-prefix",
        default=None,
        help="Model ID prefix for per-step promoted LoRAs on Serverless SMI (creates {prefix}-s{step:02d})",
    )
    parser.add_argument(
        "--smi-keep-steps",
        default=None,
        help="Optional comma-separated step numbers whose promoted Serverless SMI models are NOT deleted after swapping (e.g. '6,12')",
    )
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--step-offset",
        type=int,
        default=0,
        help="Starting step offset for resumed runs (continues global step numbering & cosine LR schedule)",
    )
    parser.add_argument("--tasks-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--turns", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-seq-tokens", type=int, default=16384)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--rollout-workers", type=int, default=4, help="Legacy worker flag (unused in wave mode)")
    parser.add_argument("--sample-workers", type=int, default=12, help="Parallel Fireworks sampling workers per wave")
    parser.add_argument("--modal-workers", type=int, default=8, help="Parallel Modal GPU eval workers per wave burst")
    parser.add_argument(
        "--stratify-levels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Draw level-balanced 50/50 L1 vs L2/L3 task batches per step",
    )
    parser.add_argument(
        "--levels",
        default=None,
        help="Optional comma-separated KernelBench levels to train on (e.g. '1,2'; default: all levels)",
    )
    parser.add_argument(
        "--exclude-tasks",
        default=None,
        help="Optional comma-separated task IDs or substrings to exclude from the RL training pool (e.g. 'kb-l1-012,kb-l2-042,kb-l2-080')",
    )
    parser.add_argument(
        "--sft-replay-data",
        type=Path,
        default=None,
        help="Optional SFT JSONL file for periodic cross_entropy anchor replay (e.g. data/sft_v1/train.jsonl)",
    )
    parser.add_argument(
        "--sft-replay-every",
        type=int,
        default=0,
        help="Run 1 SFT anchor cross_entropy update every N RL steps (0 disables replay)",
    )
    parser.add_argument(
        "--sft-replay-batch",
        type=int,
        default=8,
        help="Number of SFT datums per anchor replay update",
    )
    parser.add_argument(
        "--sft-replay-lr-scale",
        type=float,
        default=0.25,
        help="Multiplier on current RL learning rate for SFT anchor replay updates",
    )
    parser.add_argument(
        "--sft-replay-min-tokens",
        type=int,
        default=0,
        help="Minimum input token length for SFT replay datums (0 disables length filtering)",
    )
    parser.add_argument(
        "--mixed-kb-prob",
        type=float,
        default=0.0,
        help="Fraction [0.0, 1.0] of tasks per step run with B_lxe_method + live LxeKnowledgeBase",
    )
    parser.add_argument(
        "--lxe-repo",
        default=None,
        help="Optional local path to lxe/inference-optimization checkout for LxeKnowledgeBase",
    )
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
    parser.add_argument(
        "--save-state-every",
        type=int,
        default=10,
        help="Save resumable trainer state checkpoint every N steps (and at final step)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rl_glm53"))
    parser.add_argument("--promote-model-id", default=None)
    parser.add_argument("--delete-session-on-exit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.provider == "tinker":
        api_key = os.environ.get("TINKER_API_KEY")
        if not api_key:
            raise RuntimeError("TINKER_API_KEY must be set in environment")
        if args.init_adapter:
            raise ValueError("--init-adapter is only supported with --provider fireworks; use --init-state for tinker")
        if args.sampler_backend == "serverless_smi":
            raise ValueError("--sampler-backend serverless_smi is only supported with --provider fireworks")
        tinker_losses = {"cispo", "ppo", "gspo", "importance_sampling"}
        if args.loss_fn not in tinker_losses:
            raise ValueError(
                f"--loss-fn {args.loss_fn!r} is not supported with --provider tinker; expected one of {sorted(tinker_losses)}"
            )
    else:
        api_key = os.environ.get("FIREWORKS_API_KEY")
        if not api_key:
            raise RuntimeError("FIREWORKS_API_KEY must be set in environment")
    if args.init_state and args.init_adapter:
        raise ValueError("Pass at most one of --init-state or --init-adapter")
    if not (0.0 <= args.mixed_kb_prob <= 1.0):
        raise ValueError("--mixed-kb-prob must be in [0.0, 1.0]")
    if args.sft_replay_every < 0:
        raise ValueError("--sft-replay-every must be >= 0")
    if args.sft_replay_every > 0 and args.sft_replay_data is None:
        raise ValueError("--sft-replay-data must be set when --sft-replay-every > 0")
    if args.sft_replay_batch <= 0:
        raise ValueError("--sft-replay-batch must be > 0")
    if args.sft_replay_lr_scale < 0.0:
        raise ValueError("--sft-replay-lr-scale must be >= 0.0")
    if args.sft_replay_min_tokens < 0:
        raise ValueError("--sft-replay-min-tokens must be >= 0")
    smi_keep_steps = parse_keep_steps_arg(args.smi_keep_steps)
    if args.smi_rolling_prefix is not None:
        probe_id = f"{args.smi_rolling_prefix}-s01"
        if not _MODEL_ID_RE.match(probe_id):
            raise ValueError(
                f"Invalid --smi-rolling-prefix {args.smi_rolling_prefix!r}: "
                f"{probe_id!r} is not a valid Fireworks model ID (1-63 chars, lowercase a-z, 0-9, hyphen)"
            )

    types_mod = get_provider_types(args.provider)
    return_cap: float | None = REWARD_V4_RETURN_CAP if args.reward_profile == "v4_ceiling" else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "rl_log.jsonl"

    # 1. Load dataset & enforce hard contamination firewall
    loader = KernelBenchAdapter(jsonl_path=args.data, hardware=f"1x {args.gpu}")
    all_tasks = loader.list_tasks()
    if not all_tasks:
        raise RuntimeError(f"No tasks loaded from {args.data}")
    assert_tasks_uncontaminated(all_tasks, pilot_path=args.pilot_path, holdout_path=args.holdout_path)
    loaded_n = len(all_tasks)
    allowed_levels = parse_levels_arg(args.levels)
    if allowed_levels is not None:
        all_tasks = filter_tasks_by_levels(all_tasks, allowed_levels)
    exclude_patterns = parse_exclude_tasks_arg(args.exclude_tasks)
    if exclude_patterns:
        all_tasks = filter_tasks_excluding(all_tasks, exclude_patterns)
    filter_parts: list[str] = []
    if allowed_levels is not None:
        filter_parts.append(f"--levels={sorted(allowed_levels)}")
    if exclude_patterns:
        filter_parts.append(f"--exclude-tasks={exclude_patterns}")
    if filter_parts:
        print(
            f"[1/4] Loaded {loaded_n} RL tasks from {args.data} (ContaminationFirewall: 0 overlaps); "
            f"filtered to {len(all_tasks)} tasks ({', '.join(filter_parts)})"
        )
    else:
        print(f"[1/4] Loaded {len(all_tasks)} RL tasks from {args.data} (ContaminationFirewall: 0 overlaps)")

    # 2. Load chat tokenizer (supports both GLM-5.3-Flash and Inkling-2-Small)
    resolved_hf_tok = resolve_hf_tokenizer(base_model=args.base_model, hf_tokenizer=args.hf_tokenizer)
    family = detect_model_family(resolved_hf_tok)
    tok, tmpl, eos_id, stop_strings, starts_in_think, template_kwargs = load_chat_tokenizer(resolved_hf_tok)
    print(
        f"[2/4] Loaded tokenizer {resolved_hf_tok} (family={family}, eos={eos_id}, "
        f"starts_in_think={starts_in_think}, stops={stop_strings})"
    )

    sft_replay_pool: SftReplayPool | None = None
    if args.sft_replay_data is not None and args.sft_replay_every > 0:
        sft_datums = load_sft_replay_datums(
            args.sft_replay_data,
            tok,
            tmpl,
            eos_id,
            max_seq_tokens=args.max_seq_tokens,
            reasoning_effort=normalize_reasoning_effort(family, args.reasoning_effort),
            template_kwargs=template_kwargs,
            min_tokens=args.sft_replay_min_tokens,
            types_mod=types_mod,
        )
        if not sft_datums:
            raise RuntimeError(f"No valid SFT replay datums encoded from {args.sft_replay_data}")
        sft_replay_pool = SftReplayPool(
            sft_datums,
            seed=args.seed + 7919,
            min_tokens=args.sft_replay_min_tokens,
        )
        print(
            f"      Pre-encoded {len(sft_replay_pool)} SFT-anchor replay datums from {args.sft_replay_data} "
            f"(every={args.sft_replay_every}, batch={args.sft_replay_batch}, "
            f"lr_scale={args.sft_replay_lr_scale}, min_tokens={args.sft_replay_min_tokens})"
        )

    kb: LxeKnowledgeBase | None = None
    if args.mixed_kb_prob > 0.0 or args.lxe_repo is not None:
        kb = LxeKnowledgeBase(local_repo=args.lxe_repo)
        print(
            f"      Enabled mixed KB RL (mixed_kb_prob={args.mixed_kb_prob}, "
            f"lxe_repo={args.lxe_repo or 'live-http-api'})"
        )

    # 3. Connect to Training API (Fireworks or Tinker) & warm-start LoRA
    if args.provider == "tinker":
        import tinker

        print(
            f"[3/4] Connecting to Tinker Training API "
            f"({args.base_model}, r={args.rank}, loss={args.loss_fn})..."
        )
        svc: Any = tinker.ServiceClient(api_key=api_key)
    else:
        print(
            f"[3/4] Connecting to Fireworks Serverless Training API "
            f"({args.base_model}, r={args.rank}, alpha={args.alpha}, tier={args.tier}, loss={args.loss_fn})..."
        )
        svc = sdk.FiretitanServiceClient(api_key=api_key, base_url=SERVERLESS_TRAINING_URL)

    summary: dict[str, Any] = {
        "provider": args.provider,
        "base_model": args.base_model,
        "hf_tokenizer": resolved_hf_tok,
        "family": family,
        "arm": args.arm,
        "loss_fn": args.loss_fn,
        "credit_mode": args.credit_mode,
        "gamma": args.gamma,
        "adv_std_floor": args.adv_std_floor,
        "adv_clip": args.adv_clip,
        "reward_cap": args.reward_cap,
        "reward_profile": args.reward_profile,
        "stratify_levels": args.stratify_levels,
        "levels": sorted(allowed_levels) if allowed_levels is not None else None,
        "exclude_tasks": exclude_patterns,
        "sft_replay_data": str(args.sft_replay_data) if args.sft_replay_data is not None else None,
        "sft_replay_every": args.sft_replay_every,
        "sft_replay_batch": args.sft_replay_batch,
        "sft_replay_lr_scale": args.sft_replay_lr_scale,
        "sft_replay_min_tokens": args.sft_replay_min_tokens,
        "sft_replay_pool_size": len(sft_replay_pool) if sft_replay_pool is not None else 0,
        "mixed_kb_prob": args.mixed_kb_prob,
        "lxe_repo": args.lxe_repo,
        "sample_workers": args.sample_workers,
        "modal_workers": args.modal_workers,
        "save_state_every": args.save_state_every,
        "step_offset": args.step_offset,
        "tier": args.tier,
        "rank": args.rank,
        "alpha": args.alpha,
        "init_state": args.init_state,
        "init_adapter": args.init_adapter,
        "sampler_backend": args.sampler_backend,
        "smi_init_model": args.smi_init_model,
        "smi_rolling_prefix": args.smi_rolling_prefix,
        "smi_keep_steps": sorted(smi_keep_steps),
        "steps": args.steps,
        "tasks_per_step": args.tasks_per_step,
        "group_size": args.group_size,
        "turns": args.turns,
        "data_tasks": len(all_tasks),
        "checkpoints": [],
        "state_checkpoints": [],
        "steps_log": [],
    }

    rng = random.Random(args.seed)
    task_pool: list[TaskSpec] = []
    level_pools: dict[str, list[TaskSpec]] = {}

    def _next_batch_tasks(k: int) -> list[TaskSpec]:
        if args.stratify_levels:
            return sample_stratified_task_batch(all_tasks, k, rng, level_pools)
        chosen: list[TaskSpec] = []
        while len(chosen) < k:
            if not task_pool:
                task_pool.extend(all_tasks)
                rng.shuffle(task_pool)
            chosen.append(task_pool.pop())
        return chosen

    grad_acc_norm: sdk.GradAccNormalization | None = None
    if args.provider == "fireworks":
        if args.grad_acc_norm == "num_loss_tokens":
            grad_acc_norm = sdk.GradAccNormalization.NUM_LOSS_TOKENS
        elif args.grad_acc_norm == "num_sequences":
            grad_acc_norm = sdk.GradAccNormalization.NUM_SEQUENCES

    smi_deployer: ServerlessSMIRollingDeployer | None = None
    smi_sampler: ServerlessSMISampler | None = None
    final_promoted_model_name: str | None = None
    run_errored = False

    try:
        session_name: str | None = None
        if args.provider == "tinker":
            if args.init_state:
                t_load = time.monotonic()
                print(f"      Warm-starting Tinker via create_training_client_from_state({args.init_state})...")
                trainer = svc.create_training_client_from_state(args.init_state).result()
                print(f"      Connected Tinker from state in {time.monotonic() - t_load:.1f}s")
                summary["warm_start_ok"] = True
            else:
                trainer = svc.create_lora_training_client(
                    base_model=args.base_model,
                    rank=args.rank,
                    seed=args.seed,
                    train_mlp=True,
                    train_attn=True,
                    train_unembed=False,
                ).result()
                print(f"      Connected to Tinker ({args.base_model}, r={args.rank})")
            try:
                info = trainer.get_info()
                if getattr(info, "model_id", None):
                    summary["model_id"] = str(info.model_id)
            except Exception:
                pass
        else:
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

        # Prepare Serverless SMI rolling deployer & step-1 sampler when --sampler-backend serverless_smi
        if args.provider == "fireworks" and args.sampler_backend == "serverless_smi":
            account_id = _extract_account_id(
                api_key,
                session_name=session_name,
                init_model=args.smi_init_model,
            )
            smi_prefix = (
                args.smi_rolling_prefix
                if args.smi_rolling_prefix
                else _sanitize_model_id_prefix(f"infer-climb-rl-{int(time.time())}")
            )
            summary["smi_rolling_prefix"] = smi_prefix
            smi_deployer = ServerlessSMIRollingDeployer(
                api_key=api_key,
                account_id=account_id,
                session_name=session_name or "",
                base_model=args.base_model,
                rolling_prefix=smi_prefix,
                init_model=args.smi_init_model,
                keep_steps=smi_keep_steps,
                sample_timeout_s=min(180.0, float(args.sample_timeout_s)),
                max_connections=max(32, args.sample_workers * 2),
            )
            if args.smi_init_model:
                smi_sampler = smi_deployer.make_init_sampler()
                print(
                    f"      Serverless SMI backend ready | step-1 model={smi_sampler.model_name} "
                    f"(rolling_prefix={smi_prefix}, keep_steps={sorted(smi_keep_steps)})"
                )
            elif args.steps > 0:
                t_init_smi = time.monotonic()
                print(
                    f"      Serverless SMI backend: deploying initial weights "
                    f"({smi_deployer.model_id_for_step(args.step_offset)})..."
                )
                smi_sampler = smi_deployer.swap_after_step(trainer=trainer, step=args.step_offset)
                print(
                    f"      Serverless SMI init model deployed in {time.monotonic() - t_init_smi:.1f}s -> "
                    f"{smi_sampler.model_name}"
                )

        # 4. Start Modal L4 executor once for the whole RL run
        print(
            f"[4/4] Starting ModalKernelExecutor(gpu={args.gpu}, use_deployed={not args.ephemeral_modal}) "
            f"and running {args.steps} on-policy RL steps (provider={args.provider}, sampler_backend={args.sampler_backend})..."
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

            total_schedule_steps = args.step_offset + args.steps
            saved_final_checkpoint = False

            for step in range(1, args.steps + 1):
                global_step = args.step_offset + step
                step_t0 = time.monotonic()
                lr_cur = rl_cosine_lr(
                    global_step, total_schedule_steps, args.lr, args.lr_min, args.warmup_steps
                )

                # Step 4.1: Publish current weights for strictly on-policy sampling
                close_sampler_after_rollout = False
                if args.provider == "tinker":
                    if step == 1 and args.init_sampler:
                        sampler_path = args.init_sampler
                        sampling_client: Any = svc.create_sampling_client(model_path=sampler_path).result()
                    else:
                        sampling_client = trainer.save_weights_and_get_sampling_client().result()
                        sampler_path = f"tinker-snapshot-step-{global_step:03d}"
                elif args.sampler_backend == "serverless_smi":
                    assert smi_sampler is not None
                    sampling_client = smi_sampler
                    sampler_path = smi_sampler.model_name
                else:
                    if step == 1 and args.init_sampler:
                        sampler_path = args.init_sampler
                    else:
                        snap = trainer.save_weights_for_sampler(f"rl-step-{global_step:03d}").result()
                        sampler_path = getattr(snap, "path", str(snap))

                    sampling_client = svc.create_sampling_client(
                        model_path=sampler_path,
                        training_client=trainer,
                    )
                    close_sampler_after_rollout = True

                # Step 4.2: Synchronized wave-batched multi-turn rollouts & Modal L4 bursts
                batch_tasks = _next_batch_tasks(args.tasks_per_step)
                rollout_t0 = time.monotonic()
                try:
                    trajectories_by_task = run_wave_rollouts(
                        tasks=batch_tasks,
                        group_size=args.group_size,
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
                        base_seed=args.seed * 100000 + global_step * 1000,
                        sample_workers=args.sample_workers,
                        modal_workers=args.modal_workers,
                        reward_cap=args.reward_cap,
                        reward_profile=args.reward_profile,
                        kb=kb,
                        mixed_kb_prob=args.mixed_kb_prob,
                        kb_hardware=executor.gpu,
                        types_mod=types_mod,
                    )
                finally:
                    if close_sampler_after_rollout and hasattr(sampling_client, "close"):
                        sampling_client.close()
                rollout_wall_s = time.monotonic() - rollout_t0

                # Write per-step rollout log for debugging/analysis
                rollout_log_path = args.out_dir / f"rollouts_step_{global_step:03d}.jsonl"
                with rollout_log_path.open("w", encoding="utf-8") as rf:
                    for task in batch_tasks:
                        for traj in sorted(trajectories_by_task[task.task_id], key=lambda x: x.group_idx):
                            turn_returns = (
                                compute_turn_returns(traj.turns, gamma=args.gamma, return_cap=return_cap)
                                if traj.valid
                                else []
                            )
                            rf.write(
                                json.dumps(
                                    {
                                        "step": global_step,
                                        "task_id": traj.task_id,
                                        "arm": traj.arm,
                                        "group_idx": traj.group_idx,
                                        "valid": traj.valid,
                                        "total_reward": traj.total_reward,
                                        "turn_returns": [round(g, 4) for g in turn_returns],
                                        "best_speedup": round(traj.best_speedup, 4),
                                        "infra_error_reason": traj.infra_error_reason,
                                        "turns": [
                                            {
                                                "turn": tr.turn,
                                                "arm": tr.arm,
                                                "kb_query": tr.kb_query,
                                                "kb_hit_ids": tr.kb_hit_ids,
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
                                                "kb_comp_tokens": len(tr.kb_comp_ids) if tr.kb_comp_ids else 0,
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

                # Step 4.3: Compute advantages & construct RL Datums
                datums: list[Any] = []
                comp_tokens_trained = 0
                valid_groups = 0
                skipped_zero_var_groups = 0
                all_trajs: list[TrajectoryRollout] = []

                for task in batch_tasks:
                    group = sorted(trajectories_by_task[task.task_id], key=lambda x: x.group_idx)
                    all_trajs.extend(group)
                    if args.credit_mode == "per_turn":
                        adv_by_tt, g_stats = compute_turn_group_advantages(
                            group,
                            gamma=args.gamma,
                            std_floor=args.adv_std_floor,
                            adv_clip=args.adv_clip,
                            return_cap=return_cap,
                        )
                        if not adv_by_tt:
                            if g_stats.get("skipped_reason") == "zero_variance":
                                skipped_zero_var_groups += 1
                            continue
                        valid_groups += 1
                        for (idx, turn_idx), adv in sorted(adv_by_tt.items()):
                            tr = group[idx].turns[turn_idx]
                            t_datums, t_toks = build_turn_rl_datums(
                                tr,
                                adv,
                                max_seq_tokens=args.max_seq_tokens,
                                include_sequence_ratio_mask=(args.provider == "tinker" and args.loss_fn == "gspo"),
                                types_mod=types_mod,
                            )
                            datums.extend(t_datums)
                            comp_tokens_trained += t_toks
                    else:
                        advs, g_stats = compute_group_advantages(group)
                        if not advs:
                            if g_stats.get("skipped_reason") == "zero_variance":
                                skipped_zero_var_groups += 1
                            continue
                        valid_groups += 1
                        for idx, adv in advs.items():
                            traj = group[idx]
                            for tr in traj.turns:
                                t_datums, t_toks = build_turn_rl_datums(
                                    tr,
                                    adv,
                                    max_seq_tokens=args.max_seq_tokens,
                                    include_sequence_ratio_mask=(args.provider == "tinker" and args.loss_fn == "gspo"),
                                    types_mod=types_mod,
                                )
                                datums.extend(t_datums)
                                comp_tokens_trained += t_toks

                # Step 4.4: RL policy update (+ optional SFT-anchor replay)
                train_t0 = time.monotonic()
                fb_metrics: dict[str, Any] = {}
                optim_metrics: dict[str, Any] = {}
                sft_replay_info: dict[str, Any] | None = None
                skipped_optim = False
                if datums:
                    fb_out = trainer.forward_backward(datums, args.loss_fn).result()
                    fb_metrics = dict(getattr(fb_out, "metrics", None) or {})
                    adam_params = types_mod.AdamParams(
                        learning_rate=lr_cur,
                        weight_decay=args.weight_decay,
                        grad_clip_norm=args.grad_clip_norm,
                    )
                    if args.provider == "tinker":
                        opt_out = trainer.optim_step(adam_params).result()
                    else:
                        opt_out = trainer.optim_step(
                            adam_params,
                            grad_accumulation_normalization=grad_acc_norm,
                        ).result()
                    optim_metrics = dict(getattr(opt_out, "metrics", None) or {})
                    sft_replay_info = maybe_run_sft_replay_step(
                        trainer=trainer,
                        step=global_step,
                        lr_cur=lr_cur,
                        replay_pool=sft_replay_pool,
                        replay_every=args.sft_replay_every,
                        replay_batch=args.sft_replay_batch,
                        replay_lr_scale=args.sft_replay_lr_scale,
                        weight_decay=args.weight_decay,
                        grad_clip_norm=args.grad_clip_norm,
                        types_mod=types_mod,
                    )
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
                t3_turns = [tr for tr in valid_turns if tr.turn == 3]
                later_turns = [tr for tr in valid_turns if tr.turn >= 2]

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
                level_counts: dict[str, int] = {}
                for task in batch_tasks:
                    lvl_key = str(task.metadata.get("level", "unknown"))
                    level_counts[lvl_key] = level_counts.get(lvl_key, 0) + 1

                step_rec: dict[str, Any] = {
                    "step": global_step,
                    "lr": round(lr_cur, 8),
                    "sampler_path": sampler_path,
                    "loss_fn": args.loss_fn,
                    "credit_mode": args.credit_mode,
                    "tasks": [t.task_id for t in batch_tasks],
                    "level_counts": level_counts,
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
                    "turn3_keep_rate": round(
                        sum(1 for tr in t3_turns if tr.kept) / max(1, len(t3_turns)), 4
                    )
                    if t3_turns
                    else None,
                    "recovery_rate": round(
                        sum(1 for tr in later_turns if tr.recovered) / max(1, len(later_turns)), 4
                    )
                    if later_turns
                    else None,
                    "stack_rate": round(
                        sum(1 for tr in later_turns if tr.stacked) / max(1, len(later_turns)), 4
                    )
                    if later_turns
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
                    "kb_tasks": sum(
                        1
                        for task in batch_tasks
                        if trajectories_by_task[task.task_id]
                        and trajectories_by_task[task.task_id][0].arm == "B_lxe_method"
                    ),
                    "kb_queries": sum(1 for tr in valid_turns if tr.kb_query),
                    "sft_replay_loss": sft_replay_info["sft_replay_loss"] if sft_replay_info else None,
                    "sft_replay_lr": sft_replay_info["sft_replay_lr"] if sft_replay_info else None,
                    "sft_replay_datums": sft_replay_info["sft_replay_datums"] if sft_replay_info else 0,
                    "fb_metrics": fb_metrics,
                    "optim_metrics": optim_metrics,
                    "rollout_wall_s": round(rollout_wall_s, 2),
                    "train_wall_s": round(train_wall_s, 2),
                    "wall_s": round(time.monotonic() - step_t0, 2),
                }

                # Periodic & final checkpoints (decoupled sampler vs resumable state checkpoints)
                is_final_step = step == args.steps
                save_sampler_now = is_final_step or (
                    args.save_every > 0 and global_step % args.save_every == 0
                )
                save_state_now = args.save_state_every > 0 and (
                    is_final_step or global_step % args.save_state_every == 0
                )
                if save_sampler_now or save_state_now:
                    ckpt_entry: dict[str, Any] = {"step": global_step}
                    if save_sampler_now:
                        snap_name = "rl-final" if is_final_step else f"rl-ckpt-step-{global_step:03d}"
                        ckpt_snap = trainer.save_weights_for_sampler(snap_name).result()
                        ckpt_sampler_path = getattr(ckpt_snap, "path", str(ckpt_snap))
                        step_rec["ckpt_sampler_path"] = ckpt_sampler_path
                        ckpt_entry["sampler_path"] = ckpt_sampler_path
                        if is_final_step:
                            summary["final_sampler_path"] = ckpt_sampler_path
                    if save_state_now:
                        state_name = f"rl-state-step-{global_step:03d}"
                        ckpt_state = trainer.save_state(state_name).result()
                        ckpt_state_path = getattr(ckpt_state, "path", str(ckpt_state))
                        step_rec["ckpt_state_path"] = ckpt_state_path
                        step_rec["state_path"] = ckpt_state_path
                        ckpt_entry["state_path"] = ckpt_state_path
                        summary["state_checkpoints"].append(
                            {"step": global_step, "state_path": ckpt_state_path}
                        )
                        if is_final_step:
                            summary["final_state_path"] = ckpt_state_path
                    summary["checkpoints"].append(ckpt_entry)
                    if is_final_step:
                        saved_final_checkpoint = True

                # Rolling Serverless SMI swap for next step (strictly on-policy, <= 1 rolling slot)
                smi_swap_wall_s: float | None = None
                if args.sampler_backend == "serverless_smi" and step < args.steps:
                    assert smi_deployer is not None
                    if not skipped_optim or global_step in smi_keep_steps:
                        if smi_sampler is not None:
                            smi_sampler.close()
                        swap_t0 = time.monotonic()
                        smi_sampler = smi_deployer.swap_after_step(trainer=trainer, step=global_step)
                        smi_swap_wall_s = time.monotonic() - swap_t0
                        step_rec["smi_next_model"] = smi_sampler.model_name
                        step_rec["smi_swap_wall_s"] = round(smi_swap_wall_s, 2)
                        step_rec["wall_s"] = round(time.monotonic() - step_t0, 2)
                    else:
                        step_rec["smi_swap_skipped"] = True

                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(step_rec, ensure_ascii=False) + "\n")
                summary["steps_log"].append(step_rec)

                sft_str = (
                    f" sft_loss={step_rec['sft_replay_loss']:.4f}"
                    if step_rec["sft_replay_loss"] is not None
                    else ""
                )
                kb_str = f" kb_q={step_rec['kb_queries']}" if args.mixed_kb_prob > 0.0 else ""
                smi_str = f" smi_swap={smi_swap_wall_s:.1f}s" if smi_swap_wall_s is not None else ""
                print(
                    f"      step {global_step}/{total_schedule_steps}: "
                    f"mean_r={step_rec['mean_reward']} keep={step_rec['keep_rate']:.2f} "
                    f"crash={step_rec['crash_rate']:.2f} ex_fail={step_rec['exactness_fail_rate']:.2f} "
                    f"mean_sp={step_rec['mean_speedup']:.3f}x "
                    f"groups={valid_groups}/{args.tasks_per_step} datums={len(datums)} "
                    f"toks={comp_tokens_trained} lr={lr_cur:.2e}{sft_str}{kb_str} "
                    f"(rollout={rollout_wall_s:.1f}s train={train_wall_s:.1f}s{smi_str})"
                )

        # Fallback final checkpoint save (e.g. if --steps 0)
        final_global_step = args.step_offset + args.steps
        if not saved_final_checkpoint:
            final_snap = trainer.save_weights_for_sampler("rl-final").result()
            final_state = trainer.save_state(f"rl-state-step-{final_global_step:03d}").result()
            summary["final_sampler_path"] = getattr(final_snap, "path", str(final_snap))
            summary["final_state_path"] = getattr(final_state, "path", str(final_state))
            summary["state_checkpoints"].append(
                {"step": final_global_step, "state_path": summary["final_state_path"]}
            )
            summary["checkpoints"].append(
                {
                    "step": final_global_step,
                    "sampler_path": summary["final_sampler_path"],
                    "state_path": summary["final_state_path"],
                }
            )

        final_promote_id: str | None = args.promote_model_id
        if (
            final_promote_id is None
            and args.sampler_backend == "serverless_smi"
            and smi_deployer is not None
            and final_global_step in smi_keep_steps
        ):
            final_promote_id = smi_deployer.model_id_for_step(final_global_step)

        if args.provider == "fireworks" and final_promote_id and session_name:
            print(f"      Promoting latest checkpoint to '{final_promote_id}'...")
            promoted = _promote_latest_checkpoint(
                api_key=api_key,
                session_name=session_name,
                output_model_id=final_promote_id,
                base_model=args.base_model,
                preferred_label="rl-final",
            )
            if promoted:
                summary["promoted_model"] = promoted
                final_promoted_model_name = promoted.get("name")
                print(f"      Promoted -> {final_promoted_model_name} ({promoted.get('state')})")
    except BaseException:
        run_errored = True
        raise
    finally:
        if smi_sampler is not None:
            try:
                smi_sampler.close()
            except Exception:
                pass
        if smi_deployer is not None:
            try:
                smi_status = smi_deployer.finalize(final_model_name=final_promoted_model_name)
                summary["smi_status"] = smi_status
                print(
                    f"      Serverless SMI finalized | deployed={smi_status.get('deployed_model')} "
                    f"(dm={smi_status.get('deployed_model_resource')}) | "
                    f"kept={smi_status.get('kept_models')} | deleted={len(smi_status.get('deleted_models') or [])}"
                )
            except Exception as exc:
                summary["smi_finalize_error"] = f"{type(exc).__name__}: {exc}"
                print(
                    f"      Warning: Serverless SMI finalize error ({type(exc).__name__}: {exc}); "
                    f"current_deployed={smi_deployer.current_model_name} (dm={smi_deployer.current_dm_name})"
                )
        if args.provider == "fireworks" and args.delete_session_on_exit:
            try:
                sid = svc.training_session_id
                svc.delete_training_session()
                summary["session_deleted"] = True
                print(f"      Deleted serverless training session ({sid}) to free slot.")
            except Exception as exc:
                summary["session_deleted"] = False
                summary["session_delete_error"] = f"{type(exc).__name__}: {exc}"
                print(f"      Warning: failed to delete training session: {type(exc).__name__}: {exc}")
        close_provider_service(svc, args.provider, errored=run_errored)

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== RL TRAINING COMPLETE ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "steps_log"}, indent=2))
    return summary


if __name__ == "__main__":
    main()
