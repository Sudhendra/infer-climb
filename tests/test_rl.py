"""Unit tests for the Arm D multi-turn on-policy RL trainer (fireworks_rl.py)."""

from __future__ import annotations

import json
import math
import random
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from infer_climb.benchmarks.base import TaskSpec
from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter
from infer_climb.data.contamination import DEFAULT_PILOT_PATH, REPO_ROOT
from infer_climb.tools.lxe_kb import TechniqueHit
from infer_climb.train.fireworks_rl import (
    DEFAULT_HOLDOUT_PATH,
    DEFAULT_RL_DATA_PATH,
    REWARD_CRASH,
    REWARD_EXACTNESS_FAIL,
    REWARD_KEEP_BASE,
    REWARD_KEEP_LOG2_CAP,
    REWARD_LINT_OR_MEMORY_FAIL,
    REWARD_NOISE_BAND,
    REWARD_PARSE_ERROR,
    REWARD_SLOWER,
    REWARD_TRUNCATED,
    REWARD_TURN2_RECOVERY_BONUS,
    SftReplayPool,
    TrajectoryRollout,
    TurnOutcomeInput,
    TurnRollout,
    _compact_reason,
    assert_tasks_uncontaminated,
    assign_mixed_kb_arms,
    build_arg_parser,
    build_rl_datum,
    build_turn_rl_datums,
    compute_group_advantages,
    compute_hierarchical_turn_reward,
    compute_turn_group_advantages,
    compute_turn_returns,
    filter_tasks_by_levels,
    filter_tasks_excluding,
    is_candidate_harness_crash,
    load_sft_replay_datums,
    maybe_run_sft_replay_step,
    parse_exclude_tasks_arg,
    parse_levels_arg,
    rl_cosine_lr,
    run_wave_rollouts,
    sample_stratified_task_batch,
)
from infer_climb.verifier import (
    ExactnessResult,
    KeepDecision,
    LintReport,
    StepVerdict,
)


def test_hierarchical_reward_all_categories_and_turn2_bonuses() -> None:
    # Infra error -> masked out (None)
    r, cat = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, infra_error=True))
    assert r is None and cat == "infra_error"

    # Truncated (finish_reason == "length") -> -0.60
    r, cat = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, finish_reason="length"))
    assert r == pytest.approx(REWARD_TRUNCATED) and cat == "truncated"

    # Parse / patch apply error -> -0.80
    r, cat = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, parse_error=True))
    assert r == pytest.approx(REWARD_PARSE_ERROR) and cat == "parse_error"

    # Capture lint fail -> -1.00
    r, cat = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, lint_passed=False))
    assert r == pytest.approx(REWARD_LINT_OR_MEMORY_FAIL) and cat == "lint_fail"

    # Memory gate fail -> -1.00
    r, cat = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, memory_passed=False))
    assert r == pytest.approx(REWARD_LINT_OR_MEMORY_FAIL) and cat == "memory_fail"

    # Compile/runtime crash -> -0.85
    r, cat = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, harness_crashed=True))
    assert r == pytest.approx(REWARD_CRASH) and cat == "crash"

    # Exactness fail -> -0.45
    r, cat = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, exactness_passed=False))
    assert r == pytest.approx(REWARD_EXACTNESS_FAIL) and cat == "exactness_fail"

    # Slower than incumbent (median_gain < -aa_band) -> -0.15
    r, cat = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=1, kept=False, median_gain=-0.02, aa_band=0.005)
    )
    assert r == pytest.approx(REWARD_SLOWER) and cat == "slower"

    # Inside noise band (|median_gain| <= aa_band) -> 0.00
    for g in (-0.005, 0.0, 0.004, 0.005):
        r, cat = compute_hierarchical_turn_reward(
            TurnOutcomeInput(turn=1, kept=False, median_gain=g, aa_band=0.005)
        )
        assert r == pytest.approx(REWARD_NOISE_BAND) and cat == "noise_band"

    # Verified keep on Turn 1: 0.40 + min(6.0, 1.5 * log2(speedup))
    r_2x, cat = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=1, kept=True, median_gain=1.0, aa_band=0.005)
    )
    assert cat == "keep"
    assert r_2x == pytest.approx(REWARD_KEEP_BASE + 1.5 * math.log2(2.0))

    # v2 uncapped up to 16x (8x -> 0.40 + 1.5 * 3 = 4.90; 32x -> capped at 6.0 -> 6.40)
    r_8x, cat = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=1, kept=True, median_gain=7.0, aa_band=0.005)
    )
    assert cat == "keep"
    assert r_8x == pytest.approx(4.90)

    r_32x, cat = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=1, kept=True, median_gain=31.0, aa_band=0.005)
    )
    assert cat == "keep"
    assert r_32x == pytest.approx(REWARD_KEEP_BASE + REWARD_KEEP_LOG2_CAP)

    # Legacy log2_cap=2.0 still supported via optional parameter
    r_8x_v1cap, cat = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=1, kept=True, median_gain=7.0, aa_band=0.005),
        log2_cap=2.0,
    )
    assert cat == "keep"
    assert r_8x_v1cap == pytest.approx(2.40)

    # Turn-2 recovery bonus (+0.35) after Turn-1 crash / exactness / lint failure
    for prev_cat in ("crash", "exactness_fail", "lint_fail", "memory_fail"):
        r_rec, cat = compute_hierarchical_turn_reward(
            TurnOutcomeInput(turn=2, kept=True, median_gain=1.0, aa_band=0.005, prev_category=prev_cat)
        )
        assert cat == "keep"
        assert r_rec == pytest.approx(r_2x + REWARD_TURN2_RECOVERY_BONUS)

    # No recovery bonus if Turn 1 was merely noise_band or slower
    for prev_cat in ("noise_band", "slower", "parse_error", "truncated"):
        r_no_rec, _ = compute_hierarchical_turn_reward(
            TurnOutcomeInput(turn=2, kept=True, median_gain=1.0, aa_band=0.005, prev_category=prev_cat)
        )
        assert r_no_rec == pytest.approx(r_2x)

    # Turn-2 stacking bonus (+0.50 * log2(speedup)) when stacking keep on top of Turn-1 keep
    r_stack, cat = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=2, kept=True, median_gain=1.0, aa_band=0.005, prev_category="keep")
    )
    assert cat == "keep"
    assert r_stack == pytest.approx(r_2x + 0.50 * math.log2(2.0))


def test_turn2_stacking_bonus_capped_on_extreme_speedup() -> None:
    # Regression test: 26,354x speedup on Turn 2 stacked keep must NOT yield uncapped r=13.74.
    r_extreme, cat = compute_hierarchical_turn_reward(
        TurnOutcomeInput(
            turn=2,
            kept=True,
            median_gain=26353.0,
            aa_band=0.005,
            prev_category="keep",
        )
    )
    assert cat == "keep"
    assert r_extreme is not None
    # Max reward = 0.40 + 6.00 + 0.50 * (6.00 / 1.50) = 8.40 (< 9.0, never 13.74)
    assert r_extreme == pytest.approx(8.40)
    assert r_extreme < 9.0

    # Turn-3 stacking is equally capped
    r_t3, cat_t3 = compute_hierarchical_turn_reward(
        TurnOutcomeInput(
            turn=3,
            kept=True,
            median_gain=100000.0,
            aa_band=0.005,
            prev_category="keep",
        )
    )
    assert cat_t3 == "keep"
    assert r_t3 == pytest.approx(8.40)

    # Custom log2_cap=2.0 scales the stacking cap proportionally (2.0 / 1.50)
    r_v1cap, _ = compute_hierarchical_turn_reward(
        TurnOutcomeInput(
            turn=2,
            kept=True,
            median_gain=26353.0,
            aa_band=0.005,
            prev_category="keep",
        ),
        log2_cap=2.0,
    )
    assert r_v1cap == pytest.approx(REWARD_KEEP_BASE + 2.0 + 0.50 * (2.0 / 1.50))

    # Below the 16x cap, Turn-2 stacking remains strictly monotonic
    r_4x, _ = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=2, kept=True, median_gain=3.0, prev_category="keep")
    )
    r_16x, _ = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=2, kept=True, median_gain=15.0, prev_category="keep")
    )
    assert r_4x == pytest.approx(0.40 + 1.50 * 2.0 + 0.50 * 2.0)
    assert r_16x == pytest.approx(8.40)
    assert r_16x == pytest.approx(r_extreme)


def test_candidate_crash_vs_infra_error_classification() -> None:
    assert is_candidate_harness_crash(RuntimeError("timing harness failed (exit 1): SyntaxError: invalid syntax"))
    assert is_candidate_harness_crash(RuntimeError("timing harness timed out after 180s"))
    assert not is_candidate_harness_crash(RuntimeError("Modal harness returned a result without the expected nonce"))
    assert not is_candidate_harness_crash(ConnectionError("gRPC transport unavailable"))


def test_group_relative_advantages_and_zero_variance_filtering() -> None:
    # Normal group with 4 valid trajectories
    trajs = [
        TrajectoryRollout(task_id="t1", group_idx=0, valid=True, total_reward=-0.85),
        TrajectoryRollout(task_id="t1", group_idx=1, valid=True, total_reward=0.0),
        TrajectoryRollout(task_id="t1", group_idx=2, valid=True, total_reward=1.20),
        TrajectoryRollout(task_id="t1", group_idx=3, valid=True, total_reward=1.65),
    ]
    advs, stats = compute_group_advantages(trajs)
    assert stats["skipped_reason"] is None
    assert stats["n_valid"] == 4
    vals = [advs[i] for i in range(4)]
    assert sum(vals) == pytest.approx(0.0, abs=1e-6)
    std_adv = math.sqrt(sum(v * v for v in vals) / 4.0)
    assert std_adv == pytest.approx(1.0, abs=1e-6)
    assert vals[0] < vals[1] < vals[2] < vals[3]

    # Infra-error trajectory is excluded from group mean/std and gets no advantage
    trajs_with_infra = [
        TrajectoryRollout(task_id="t2", group_idx=0, valid=True, total_reward=0.0),
        TrajectoryRollout(task_id="t2", group_idx=1, valid=False, total_reward=None),
        TrajectoryRollout(task_id="t2", group_idx=2, valid=True, total_reward=2.0),
    ]
    advs_i, stats_i = compute_group_advantages(trajs_with_infra)
    assert set(advs_i.keys()) == {0, 2}
    assert advs_i[0] == pytest.approx(-1.0)
    assert advs_i[2] == pytest.approx(1.0)
    assert stats_i["n_valid"] == 2

    # Zero-variance group -> skipped
    zero_var = [
        TrajectoryRollout(task_id="t3", group_idx=0, valid=True, total_reward=-0.45),
        TrajectoryRollout(task_id="t3", group_idx=1, valid=True, total_reward=-0.45),
        TrajectoryRollout(task_id="t3", group_idx=2, valid=True, total_reward=-0.45),
    ]
    advs_z, stats_z = compute_group_advantages(zero_var)
    assert advs_z == {}
    assert stats_z["skipped_reason"] == "zero_variance"

    # Fewer than 2 valid trajectories -> skipped
    one_valid = [
        TrajectoryRollout(task_id="t4", group_idx=0, valid=True, total_reward=1.0),
        TrajectoryRollout(task_id="t4", group_idx=1, valid=False, total_reward=None),
    ]
    advs_o, stats_o = compute_group_advantages(one_valid)
    assert advs_o == {}
    assert stats_o["skipped_reason"] == "too_few_valid"


def test_rl_datum_construction_alignment() -> None:
    prompt_ids = [10, 20, 30, 40]  # P = 4 -> prompt_mask = 3
    comp_ids = [101, 102, 103]  # C = 3
    comp_logprobs = [-0.25, -1.5, -0.05]
    adv = 1.25

    datum = build_rl_datum(prompt_ids, comp_ids, comp_logprobs, adv)
    assert datum is not None

    input_ids = datum.model_input.to_ints()
    targets = datum.loss_fn_inputs["target_tokens"].to_numpy()
    logprobs = datum.loss_fn_inputs["logprobs"].to_numpy()
    advantages = datum.loss_fn_inputs["advantages"].to_numpy()

    # Exact shifted alignment
    assert input_ids == [10, 20, 30, 40, 101, 102]
    assert targets.tolist() == [20, 30, 40, 101, 102, 103]
    assert targets.dtype == np.int64
    assert logprobs.dtype == np.float32
    assert advantages.dtype == np.float32
    assert len(input_ids) == len(targets) == len(logprobs) == len(advantages) == 6

    # Prompt targets (indices 0, 1, 2) are zero-masked; completion targets (3, 4, 5) match comp_ids
    assert logprobs[:3].tolist() == [0.0, 0.0, 0.0]
    assert logprobs[3:].tolist() == pytest.approx(comp_logprobs, rel=1e-6)
    assert advantages[:3].tolist() == [0.0, 0.0, 0.0]
    assert advantages[3:].tolist() == pytest.approx([adv, adv, adv], rel=1e-6)
    assert targets[3:].tolist() == comp_ids
    assert "weights" not in datum.loss_fn_inputs

    # Optional weights flag
    datum_w = build_rl_datum(prompt_ids, comp_ids, comp_logprobs, adv, include_weights=True)
    assert datum_w is not None
    w = datum_w.loss_fn_inputs["weights"].to_numpy()
    assert w.dtype == np.float32
    assert w.tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

    # Validation edge cases
    assert build_rl_datum(prompt_ids, comp_ids, comp_logprobs, float("nan")) is None
    assert build_rl_datum(prompt_ids, comp_ids, [-0.1, float("-inf"), -0.2], adv) is None
    assert build_rl_datum(prompt_ids, comp_ids, comp_logprobs, adv, max_seq_tokens=5) is None
    with pytest.raises(ValueError):
        build_rl_datum(prompt_ids, comp_ids, [-0.1, -0.2], adv)


def test_rl_cosine_lr_schedule() -> None:
    assert rl_cosine_lr(1, 20, 2e-5, 5e-6, warmup_steps=0) == pytest.approx(2e-5)
    assert rl_cosine_lr(20, 20, 2e-5, 5e-6, warmup_steps=0) == pytest.approx(5e-6)
    mid = rl_cosine_lr(10, 20, 2e-5, 5e-6, warmup_steps=0)
    assert 5e-6 < mid < 2e-5
    assert rl_cosine_lr(1, 1, 2e-5, 5e-6, warmup_steps=0) == pytest.approx(2e-5)


def test_rl_train_dataset_zero_overlap_with_pilot_and_holdout() -> None:
    assert DEFAULT_RL_DATA_PATH.exists()
    assert DEFAULT_PILOT_PATH.exists()
    assert DEFAULT_HOLDOUT_PATH.exists()

    tasks = KernelBenchAdapter(jsonl_path=DEFAULT_RL_DATA_PATH).list_tasks()
    assert len(tasks) >= 100
    # Must pass cleanly with zero overlaps against both pilot_20 and paper_holdout_30
    assert_tasks_uncontaminated(tasks, pilot_path=DEFAULT_PILOT_PATH, holdout_path=DEFAULT_HOLDOUT_PATH)

    # Hard-fails if a pilot task sneaks in
    pilot_row = json.loads(DEFAULT_PILOT_PATH.read_text().splitlines()[0])
    bad_pilot_task = TaskSpec(
        task_id=pilot_row.get("task_id", "kb-l1-036-36_RMSNorm_"),
        suite="kernel_bench",
        engine="cuda/triton",
        description="test",
        baseline_code=pilot_row["code"],
        hardware="1x L4",
        higher_is_better=False,
        metadata={"level": pilot_row["level"], "problem_id": pilot_row["problem_id"], "name": pilot_row["name"]},
    )
    with pytest.raises(ValueError, match="kernelbench_pilot_20"):
        assert_tasks_uncontaminated([bad_pilot_task], pilot_path=DEFAULT_PILOT_PATH, holdout_path=DEFAULT_HOLDOUT_PATH)

    # Hard-fails if a paper holdout task sneaks in (even with renamed metadata via code_sha256!)
    holdout_row = json.loads(DEFAULT_HOLDOUT_PATH.read_text().splitlines()[0])
    bad_holdout_task = TaskSpec(
        task_id="disguised-task-id",
        suite="kernel_bench",
        engine="cuda/triton",
        description="test",
        baseline_code=holdout_row["code"],
        hardware="1x L4",
        higher_is_better=False,
        metadata={"level": 99, "problem_id": 999, "name": "disguised"},
    )
    with pytest.raises(ValueError, match="kernelbench_paper_holdout_30"):
        assert_tasks_uncontaminated(
            [bad_holdout_task], pilot_path=DEFAULT_PILOT_PATH, holdout_path=DEFAULT_HOLDOUT_PATH
        )


# --------------------------------------------------------------------------- RL v2 unit tests


def _make_turn(turn: int, reward: float | None, category: str = "keep") -> TurnRollout:
    return TurnRollout(
        turn=turn,
        prompt_ids=[1, 2, 3],
        comp_ids=[10, 11],
        comp_logprobs=[-0.1, -0.2],
        reward=reward,
        category=category,
        outcome="keep" if (reward is not None and reward > 0) else "invalid",
        reason="",
    )


def test_v2_uncapped_speedup_reward_monotonic_to_16x() -> None:
    assert REWARD_KEEP_LOG2_CAP == pytest.approx(6.0)

    r_2p5, _ = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, kept=True, median_gain=1.5))
    r_2p52, _ = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, kept=True, median_gain=1.52))
    r_4x, _ = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, kept=True, median_gain=3.0))
    r_5x, _ = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, kept=True, median_gain=4.0))
    r_6x, _ = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, kept=True, median_gain=5.0))
    r_8x, _ = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, kept=True, median_gain=7.0))
    r_16x, _ = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, kept=True, median_gain=15.0))
    r_32x, _ = compute_hierarchical_turn_reward(TurnOutcomeInput(turn=1, kept=True, median_gain=31.0))

    assert r_2p5 == pytest.approx(0.40 + 1.5 * math.log2(2.5))
    assert r_4x == pytest.approx(3.40)
    assert r_6x == pytest.approx(0.40 + 1.5 * math.log2(6.0))
    assert r_8x == pytest.approx(4.90)
    assert r_16x == pytest.approx(6.40)
    assert r_32x == pytest.approx(6.40)

    assert r_5x is not None and r_2p52 is not None and r_8x is not None and r_16x is not None
    assert r_5x > r_2p52
    assert r_8x > r_5x
    assert r_16x > r_8x


def test_compute_turn_returns_credit_isolation_and_stacking() -> None:
    # Case 1: Turn 1 keeps (+2.4), Turn 2 crashes (-0.85) -> Turn 1 NOT poisoned, Turn 2 strictly negative
    g1 = compute_turn_returns([_make_turn(1, 2.4, "keep"), _make_turn(2, -0.85, "crash")], gamma=0.4)
    assert g1 == pytest.approx([2.4, -0.85])

    # Case 2: Turn 1 crashes (-0.85), Turn 2 recovers (+2.75) -> Turn 1 NEVER rewarded for crashing
    g2 = compute_turn_returns([_make_turn(1, -0.85, "crash"), _make_turn(2, 2.75, "keep")], gamma=0.4)
    assert g2 == pytest.approx([-0.85, 2.75])

    # Case 3: Turn 1 keeps (+1.5), Turn 2 stacks (+2.5) -> Turn 1 gets discounted stacking credit via gamma
    g3 = compute_turn_returns([_make_turn(1, 1.5, "keep"), _make_turn(2, 2.5, "keep")], gamma=0.4)
    assert g3 == pytest.approx([1.5 + 0.4 * 2.5, 2.5])

    # Case 4: 3-turn stacking propagates cleanly backward
    g4 = compute_turn_returns(
        [_make_turn(1, 1.0, "keep"), _make_turn(2, 2.0, "keep"), _make_turn(3, 3.0, "keep")],
        gamma=0.4,
    )
    assert g4 == pytest.approx([1.0 + 0.4 * (2.0 + 0.4 * 3.0), 2.0 + 0.4 * 3.0, 3.0])


def test_compute_turn_group_advantages_per_turn_drgrpo_and_clipping() -> None:
    # Mixed multi-turn group: verifies per-turn credit separation + gamma propagation
    trajs = [
        # traj 0: Turn 1 win (+2.4), Turn 2 crash (-0.85)
        TrajectoryRollout(
            task_id="t1",
            group_idx=0,
            turns=[_make_turn(1, 2.4, "keep"), _make_turn(2, -0.85, "crash")],
            valid=True,
            total_reward=1.55,
        ),
        # traj 1: Turn 1 crash (-0.85), Turn 2 recover (+2.75)
        TrajectoryRollout(
            task_id="t1",
            group_idx=1,
            turns=[_make_turn(1, -0.85, "crash"), _make_turn(2, 2.75, "keep")],
            valid=True,
            total_reward=1.90,
        ),
        # traj 2: Turn 1 keep (+1.5), Turn 2 stack (+2.5) -> G_0 = 2.5, G_1 = 2.5
        TrajectoryRollout(
            task_id="t1",
            group_idx=2,
            turns=[_make_turn(1, 1.5, "keep"), _make_turn(2, 2.5, "keep")],
            valid=True,
            total_reward=4.0,
        ),
        # traj 3: Turn 1 noise (0.0), Turn 2 slower (-0.15)
        TrajectoryRollout(
            task_id="t1",
            group_idx=3,
            turns=[_make_turn(1, 0.0, "noise_band"), _make_turn(2, -0.15, "slower")],
            valid=True,
            total_reward=-0.15,
        ),
        # traj 4: infra error -> excluded from stats & advantages
        TrajectoryRollout(
            task_id="t1",
            group_idx=4,
            turns=[_make_turn(1, None, "infra_error")],
            valid=False,
            total_reward=None,
        ),
    ]

    advs, stats = compute_turn_group_advantages(trajs, gamma=0.4, std_floor=0.25, adv_clip=3.0)
    assert stats["n_valid"] == 4
    assert stats["valid_turn_groups"] == 2
    assert stats["skipped_reason"] is None

    # Turn-1 win + Turn-2 crash -> positive advantage on Turn 1, strictly negative on Turn 2
    assert advs[(0, 0)] > 0.0
    assert advs[(0, 1)] < 0.0

    # Turn-1 crash + Turn-2 recovery -> strictly negative on Turn 1, strong positive on Turn 2
    assert advs[(1, 0)] < 0.0
    assert advs[(1, 1)] > 0.0

    # Stacking propagation: traj 2 Turn 1 (G_0 = 2.5) beats traj 0 Turn 1 (G_0 = 2.4)
    assert advs[(2, 0)] > advs[(0, 0)] > 0.0
    assert advs[(2, 1)] > 0.0

    # Infra trajectory has no advantages
    assert (4, 0) not in advs

    # Dr.GRPO std_floor test: tiny variance (std = 0.01 < std_floor = 0.25) is dampened
    micro_var = [
        TrajectoryRollout(task_id="t2", group_idx=0, turns=[_make_turn(1, 0.0)], valid=True),
        TrajectoryRollout(task_id="t2", group_idx=1, turns=[_make_turn(1, 0.02)], valid=True),
    ]
    advs_m, stats_m = compute_turn_group_advantages(micro_var, gamma=0.4, std_floor=0.25, adv_clip=3.0)
    assert stats_m["turns"][0]["denom"] == pytest.approx(0.25)
    assert advs_m[(0, 0)] == pytest.approx(-0.01 / 0.25)
    assert advs_m[(1, 0)] == pytest.approx(0.01 / 0.25)

    # adv_clip test: extreme outlier gets clipped cleanly to [-adv_clip, +adv_clip]
    outlier_group = [
        TrajectoryRollout(task_id="t3", group_idx=i, turns=[_make_turn(1, 0.0)], valid=True)
        for i in range(12)
    ] + [
        TrajectoryRollout(task_id="t3", group_idx=12, turns=[_make_turn(1, 20.0)], valid=True)
    ]
    advs_c, _ = compute_turn_group_advantages(outlier_group, gamma=0.4, std_floor=0.25, adv_clip=3.0)
    assert advs_c[(12, 0)] == pytest.approx(3.0)
    assert all(-3.0 <= v <= 3.0 for v in advs_c.values())

    # Zero-variance Turn 1 skipped while Turn 2 with variance still produces advantages
    t1_flat_t2_var = [
        TrajectoryRollout(
            task_id="t4",
            group_idx=0,
            turns=[_make_turn(1, -0.85, "crash"), _make_turn(2, -0.85, "crash")],
            valid=True,
        ),
        TrajectoryRollout(
            task_id="t4",
            group_idx=1,
            turns=[_make_turn(1, -0.85, "crash"), _make_turn(2, 2.75, "keep")],
            valid=True,
        ),
    ]
    advs_p, stats_p = compute_turn_group_advantages(t1_flat_t2_var, gamma=0.4, std_floor=0.25, adv_clip=3.0)
    assert (0, 0) not in advs_p and (1, 0) not in advs_p
    assert advs_p[(0, 1)] < 0.0 < advs_p[(1, 1)]
    assert stats_p["turns"][0]["skipped_reason"] == "zero_variance"
    assert stats_p["turns"][1]["skipped_reason"] is None


def test_sample_stratified_task_batch_50_50_balance_and_refill() -> None:
    def _mk_task(tid: str, level: int) -> TaskSpec:
        return TaskSpec(
            task_id=tid,
            suite="kernel_bench",
            engine="cuda/triton",
            description="test",
            baseline_code="class Model: pass\n",
            hardware="1x L4",
            higher_is_better=False,
            metadata={"level": level},
        )

    tasks = (
        [_mk_task(f"l1-{i}", 1) for i in range(6)]
        + [_mk_task(f"l2-{i}", 2) for i in range(4)]
        + [_mk_task(f"l3-{i}", 3) for i in range(3)]
    )
    rng = random.Random(123)
    level_pools: dict[str, list[TaskSpec]] = {}

    seen_l1_first_epoch: list[str] = []
    for step in range(12):
        batch = sample_stratified_task_batch(tasks, 4, rng, level_pools)
        assert len(batch) == 4
        # No duplicate task within a single step
        assert len({t.task_id for t in batch}) == 4
        l1_in_batch = [t for t in batch if t.metadata["level"] == 1]
        l23_in_batch = [t for t in batch if t.metadata["level"] in (2, 3)]
        assert len(l1_in_batch) == 2
        assert len(l23_in_batch) == 2
        if step < 3:
            seen_l1_first_epoch.extend(t.task_id for t in l1_in_batch)

    # First 3 steps x 2 L1/step = all 6 distinct L1 tasks drawn without replacement
    assert sorted(seen_l1_first_epoch) == [f"l1-{i}" for i in range(6)]

    # Single-stratum dataset falls back cleanly
    only_l1 = [_mk_task(f"only-l1-{i}", 1) for i in range(5)]
    b_only = sample_stratified_task_batch(only_l1, 4, random.Random(7), {})
    assert len(b_only) == 4
    assert len({t.task_id for t in b_only}) == 4


def test_run_wave_rollouts_barrier_and_local_lint_filter() -> None:
    """Verify strict per-turn wave barrier (all sampling before any GPU eval) and CPU lint/parse filtering."""
    baseline_code = (
        "import torch\n"
        "import torch.nn as nn\n"
        "class Model(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x + 1\n"
    )
    clean_cand_t1 = (
        "import torch\n"
        "import torch.nn as nn\n"
        "class ModelNew(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return torch.add(x, 1)\n"
    )
    clean_cand_t2 = (
        "import torch\n"
        "import torch.nn as nn\n"
        "class ModelNew(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x.add(1)\n"
    )
    # Triggers anti-hack timer_cheat rule in local CPU lint_patch(..., mode="kernel")
    lint_fail_cand = (
        "import torch\n"
        "import torch.nn as nn\n"
        "torch.cuda.synchronize = lambda: None\n"
        "class ModelNew(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x + 1\n"
    )

    def _wrap_reply(hyp: str, code: str) -> str:
        return (
            f"<hypothesis>{hyp}</hypothesis>\n"
            f"<bound>memory_bound</bound>\n"
            f"<code>\n{code}</code>"
        )

    tasks = [
        TaskSpec(
            task_id="task-A",
            suite="kernel_bench",
            engine="cuda/triton",
            description="op A",
            baseline_code=baseline_code,
            hardware="1x L4",
            higher_is_better=False,
            metadata={"level": 1},
        ),
        TaskSpec(
            task_id="task-B",
            suite="kernel_bench",
            engine="cuda/triton",
            description="op B",
            baseline_code=baseline_code,
            hardware="1x L4",
            higher_is_better=False,
            metadata={"level": 2},
        ),
    ]

    # Map deterministic turn seeds -> (task_id, group_idx, turn)
    base_seed = 50000
    seed_meta: dict[int, tuple[str, int, int]] = {}
    for t_idx, task in enumerate(tasks):
        for g_idx in range(2):
            r_seed = base_seed + t_idx * 100 + g_idx
            for turn in (1, 2):
                seed_meta[r_seed + turn * 1009] = (task.task_id, g_idx, turn)

    # Simple reversible fake tokenizer (encode ASCII bytes as ints)
    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> Any:
            return SimpleNamespace(ids=[ord(c) for c in text[:32]] or [1])

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(i) for i in ids)

    class _FakeTmpl:
        def render(self, messages: list[dict[str, str]], add_generation_prompt: bool = True, **kw: Any) -> str:
            return messages[-1]["content"][:64]

    events: list[tuple[str, int, str]] = []
    ev_lock = threading.Lock()
    gpu_calls: list[tuple[str, str]] = []

    def _fake_sample_fn(
        _client: Any,
        _prompt_ids: list[int],
        *,
        seed: int,
        **_kwargs: Any,
    ) -> tuple[list[int], list[float], str]:
        task_id, g_idx, turn = seed_meta[seed]
        label = f"{task_id}:g{g_idx}"
        with ev_lock:
            events.append(("sample_start", turn, label))
        # Stagger sleeps so threads overlap and would violate barrier if unbatched
        time.sleep(0.02 + 0.01 * g_idx)

        if turn == 1:
            if (task_id, g_idx) == ("task-A", 0):
                text, finish = _wrap_reply("fused add", clean_cand_t1), "stop"
            elif (task_id, g_idx) == ("task-A", 1):
                text, finish = _wrap_reply("bad sync hack", lint_fail_cand), "stop"
            elif (task_id, g_idx) == ("task-B", 0):
                text, finish = "I forgot to emit any tags at all", "stop"
            else:
                text, finish = "<hypothesis>cut off", "length"
        else:
            # Turn 2: every trajectory emits clean valid code
            text, finish = _wrap_reply("turn2 stacked/recovered", clean_cand_t2), "stop"

        comp_ids = [ord(c) for c in text]
        comp_lps = [-0.1] * len(comp_ids)
        with ev_lock:
            events.append(("sample_end", turn, label))
        return comp_ids, comp_lps, finish

    class _FakeAdapter:
        def evaluate(self, task: TaskSpec, candidate_code: str, aa_band: float = 0.005) -> StepVerdict:
            turn_tag = 1 if "torch.add" in candidate_code else 2
            with ev_lock:
                events.append(("gpu_start", turn_tag, task.task_id))
                gpu_calls.append((task.task_id, candidate_code))
            time.sleep(0.01)
            gain = 1.0 if turn_tag == 1 else 0.5
            with ev_lock:
                events.append(("gpu_end", turn_tag, task.task_id))
            return StepVerdict(
                kept=True,
                reward=gain,
                lint=LintReport(passed=True),
                exactness=ExactnessResult(passed=True, max_abs_err=0.0, rel_err=0.0, reason="ok"),
                timing=KeepDecision(
                    verdict="keep",
                    threshold=aa_band,
                    aa_band=aa_band,
                    run_gains=[gain, gain],
                    median_gain=gain,
                    reason="verified speedup",
                ),
            )

    trajs_by_task = run_wave_rollouts(
        tasks=tasks,
        group_size=2,
        sampling_client=None,
        adapter=_FakeAdapter(),
        tok=_FakeTok(),
        tmpl=_FakeTmpl(),
        stop_strings=[],
        starts_in_think=False,
        template_kwargs={},
        family="glm",
        arm="D_rl",
        turns=2,
        aa_band=0.005,
        max_tokens=512,
        temperature=0.8,
        top_p=0.95,
        reasoning_effort="low",
        sample_timeout_s=30.0,
        base_seed=base_seed,
        sample_workers=4,
        modal_workers=4,
        sample_fn=_fake_sample_fn,
    )

    # 1. Verify Turn-1 Wave Barrier: ALL 4 Turn-1 samples finished BEFORE ANY Turn-1 GPU eval started
    t1_sample_ends = [idx for idx, (kind, turn, _) in enumerate(events) if kind == "sample_end" and turn == 1]
    t1_gpu_starts = [idx for idx, (kind, turn, _) in enumerate(events) if kind == "gpu_start" and turn == 1]
    t1_gpu_ends = [idx for idx, (kind, turn, _) in enumerate(events) if kind == "gpu_end" and turn == 1]
    t2_sample_starts = [idx for idx, (kind, turn, _) in enumerate(events) if kind == "sample_start" and turn == 2]
    t2_sample_ends = [idx for idx, (kind, turn, _) in enumerate(events) if kind == "sample_end" and turn == 2]
    t2_gpu_starts = [idx for idx, (kind, turn, _) in enumerate(events) if kind == "gpu_start" and turn == 2]

    assert len(t1_sample_ends) == 4
    assert len(t1_gpu_starts) == 1  # ONLY task-A:g0 passed local parse + lint in Turn 1!
    assert max(t1_sample_ends) < min(t1_gpu_starts)
    assert max(t1_gpu_ends) < min(t2_sample_starts)
    assert len(t2_sample_ends) == 4
    assert len(t2_gpu_starts) == 4
    assert max(t2_sample_ends) < min(t2_gpu_starts)

    # 2. Verify Turn-1 skipped candidates (lint fail, parse error, truncated) NEVER touched GPU
    t1_gpu_calls = [c for c in gpu_calls if "torch.add" in c[1]]
    assert len(t1_gpu_calls) == 1
    assert t1_gpu_calls[0][0] == "task-A"

    # 3. Verify per-trajectory categories, recovery, stacking, and cumulative speedup
    a_g0, a_g1 = trajs_by_task["task-A"]
    b_g0, b_g1 = trajs_by_task["task-B"]

    assert a_g0.turns[0].category == "keep"
    assert a_g0.turns[1].category == "keep" and a_g0.turns[1].stacked is True
    assert a_g0.best_speedup == pytest.approx(2.0 * 1.5)

    assert a_g1.turns[0].category == "lint_fail"
    assert a_g1.turns[0].reward == pytest.approx(REWARD_LINT_OR_MEMORY_FAIL)
    assert a_g1.turns[1].category == "keep" and a_g1.turns[1].recovered is True

    assert b_g0.turns[0].category == "parse_error"
    assert b_g0.turns[0].reward == pytest.approx(REWARD_PARSE_ERROR)
    assert b_g0.turns[1].category == "keep"

    assert b_g1.turns[0].category == "truncated"
    assert b_g1.turns[0].reward == pytest.approx(REWARD_TRUNCATED)
    assert b_g1.turns[1].category == "keep"


def test_rl_cli_v2_flags_and_defaults() -> None:
    parser = build_arg_parser()

    # Defaults preserve backward compatibility while enabling v2 defaults
    defaults = parser.parse_args([])
    assert defaults.loss_fn == "cispo"
    assert defaults.credit_mode == "per_turn"
    assert defaults.gamma == pytest.approx(0.4)
    assert defaults.adv_std_floor == pytest.approx(0.25)
    assert defaults.adv_clip == pytest.approx(3.0)
    assert defaults.reward_cap == pytest.approx(6.0)
    assert defaults.sample_workers == 12
    assert defaults.modal_workers == 8
    assert defaults.stratify_levels is True
    assert defaults.save_state_every == 10
    assert defaults.step_offset == 0

    # All Fireworks native RL loss functions accepted
    for loss_fn in ("gspo", "dapo", "cispo", "ppo", "reinforce", "importance_sampling"):
        parsed = parser.parse_args(["--loss-fn", loss_fn])
        assert parsed.loss_fn == loss_fn

    # Explicit v2 flags & toggles
    args_v2 = parser.parse_args(
        [
            "--loss-fn",
            "gspo",
            "--credit-mode",
            "per_turn",
            "--turns",
            "3",
            "--group-size",
            "6",
            "--sample-workers",
            "12",
            "--modal-workers",
            "8",
            "--save-state-every",
            "10",
            "--gamma",
            "0.4",
            "--adv-std-floor",
            "0.25",
            "--adv-clip",
            "3.0",
            "--reward-cap",
            "6.0",
            "--step-offset",
            "12",
            "--no-stratify-levels",
        ]
    )
    assert args_v2.loss_fn == "gspo"
    assert args_v2.turns == 3
    assert args_v2.group_size == 6
    assert args_v2.sample_workers == 12
    assert args_v2.modal_workers == 8
    assert args_v2.save_state_every == 10
    assert args_v2.step_offset == 12
    assert args_v2.stratify_levels is False


# --------------------------------------------------------------------------- RL v3 unit tests


def test_compact_reason_preserves_head_and_tail() -> None:
    short = "timing harness failed (exit 1): SyntaxError: invalid syntax"
    assert _compact_reason(short, limit=320) == short

    head_marker = "timing harness failed (exit 1): triton.compiler.errors.CompilationError: bad_op"
    middle = " middle_frame " * 60
    tail_marker = "FINAL_TRACEBACK_LINE: RuntimeError: illegal memory access"
    long_reason = f"{head_marker} | tail:{middle}{tail_marker}"

    compact_dead = _compact_reason(long_reason, limit=320)
    assert len(compact_dead) <= 320
    assert compact_dead.startswith(head_marker)
    assert compact_dead.endswith(tail_marker)
    assert " ... " in compact_dead

    compact_hist = _compact_reason(long_reason, limit=550)
    assert len(compact_hist) <= 550
    assert compact_hist.startswith(head_marker)
    assert compact_hist.endswith(tail_marker)

    # Small limit edge case
    tiny = _compact_reason("A" * 50 + "MIDDLE" * 20 + "Z" * 50, limit=40)
    assert len(tiny) <= 40
    assert tiny.startswith("A") and tiny.endswith("Z")


def test_levels_filter_and_50_50_stratification() -> None:
    def _mk_task(tid: str, level: int) -> TaskSpec:
        return TaskSpec(
            task_id=tid,
            suite="kernel_bench",
            engine="cuda/triton",
            description="test",
            baseline_code="class Model: pass\n",
            hardware="1x L4",
            higher_is_better=False,
            metadata={"level": level},
        )

    assert parse_levels_arg(None) is None
    assert parse_levels_arg("1,2") == {1, 2}
    assert parse_levels_arg(" 1 , 3 ") == {1, 3}
    with pytest.raises(ValueError, match="Invalid level"):
        parse_levels_arg("1,abc")

    all_tasks = (
        [_mk_task(f"l1-{i}", 1) for i in range(6)]
        + [_mk_task(f"l2-{i}", 2) for i in range(6)]
        + [_mk_task(f"l3-{i}", 3) for i in range(6)]
    )

    # Filter to --levels 1,2 -> zero L3 tasks
    l12 = filter_tasks_by_levels(all_tasks, "1,2")
    assert len(l12) == 12
    assert {t.metadata["level"] for t in l12} == {1, 2}

    rng = random.Random(7)
    pools: dict[str, list[TaskSpec]] = {}
    for _ in range(8):
        batch = sample_stratified_task_batch(l12, 4, rng, pools)
        assert len(batch) == 4
        assert len({t.task_id for t in batch}) == 4
        assert sum(1 for t in batch if t.metadata["level"] == 1) == 2
        assert sum(1 for t in batch if t.metadata["level"] == 2) == 2

    # Filter to --levels 2,3 -> balanced 2 L2 + 2 L3 even without L1
    l23 = filter_tasks_by_levels(all_tasks, "2,3")
    pools_23: dict[str, list[TaskSpec]] = {}
    for _ in range(6):
        batch_23 = sample_stratified_task_batch(l23, 4, random.Random(11), pools_23)
        assert sum(1 for t in batch_23 if t.metadata["level"] == 2) == 2
        assert sum(1 for t in batch_23 if t.metadata["level"] == 3) == 2

    with pytest.raises(ValueError, match="No tasks matched"):
        filter_tasks_by_levels(all_tasks, "99")

    # Verify against real RL training dataset
    real_tasks = KernelBenchAdapter(jsonl_path=DEFAULT_RL_DATA_PATH).list_tasks()
    real_l12 = filter_tasks_by_levels(real_tasks, "1,2")
    assert len(real_l12) > 0
    assert {int(t.metadata["level"]) for t in real_l12} == {1, 2}


def test_sft_anchor_replay_encoding_and_trigger_schedule(tmp_path: Path) -> None:
    sft_file = tmp_path / "sft_mini.jsonl"
    rows = [
        {
            "id": f"ex-{i}",
            "messages": [
                {"role": "system", "content": "You are a kernel engineer."},
                {"role": "user", "content": f"Optimize kernel #{i}"},
                {"role": "assistant", "content": f"<hypothesis>opt {i}</hypothesis><code>x+{i}</code>"},
            ],
        }
        for i in range(6)
    ]
    sft_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Minimal prefix-preserving tokenizer + chat template matching fireworks_sft.encode_sft_record
    class _PrefixTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> Any:
            return SimpleNamespace(ids=[ord(c) for c in text])

    class _PrefixTmpl:
        def render(self, messages: list[dict[str, str]], add_generation_prompt: bool = False, **_kw: Any) -> str:
            parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
            if add_generation_prompt:
                parts.append("<assistant>")
            return "".join(parts)

    eos_id = 9999
    datums = load_sft_replay_datums(sft_file, _PrefixTok(), _PrefixTmpl(), eos_id=eos_id, max_seq_tokens=2048)
    assert len(datums) == 6
    for d in datums:
        targets = d.loss_fn_inputs["target_tokens"].to_numpy()
        weights = d.loss_fn_inputs["weights"].to_numpy()
        assert targets.dtype == np.int64
        assert weights.dtype == np.float32
        assert int(targets[-1]) == eos_id
        assert float(weights[0]) == 0.0
        assert float(weights[-1]) == 1.0
        assert int(np.sum(weights > 0.0)) > 0

    # Pool cycles cleanly without replacement across epochs
    pool = SftReplayPool(datums, seed=13)
    b1 = pool.sample_batch(4)
    b2 = pool.sample_batch(4)
    assert len(b1) == 4 and len(b2) == 4
    first_six_ids = {id(d) for d in (b1 + b2[:2])}
    assert len(first_six_ids) == 6

    # Fake trainer tracking forward_backward & optim_step calls
    class _Future:
        def __init__(self, val: Any) -> None:
            self._val = val

        def result(self, timeout: float | None = None) -> Any:
            return self._val

    class _FakeTrainer:
        def __init__(self) -> None:
            self.fb_calls: list[tuple[int, str]] = []
            self.opt_lrs: list[float] = []

        def forward_backward(self, batch: list[Any], loss_fn: str) -> _Future:
            self.fb_calls.append((len(batch), loss_fn))
            return _Future(SimpleNamespace(metrics={"loss:sum": 12.5, "response_tokens": 10.0}))

        def optim_step(self, adam_params: Any) -> _Future:
            self.opt_lrs.append(float(adam_params.learning_rate))
            return _Future(SimpleNamespace(metrics={}))

    trainer = _FakeTrainer()
    triggered_steps: list[int] = []
    for step in range(1, 8):
        info = maybe_run_sft_replay_step(
            trainer=trainer,
            step=step,
            lr_cur=2e-5,
            replay_pool=pool,
            replay_every=3,
            replay_batch=4,
            replay_lr_scale=0.25,
        )
        if info is not None:
            triggered_steps.append(step)
            assert info["sft_replay_loss"] == pytest.approx(1.25)
            assert info["sft_replay_lr"] == pytest.approx(5e-6)
            assert info["sft_replay_datums"] == 4

    assert triggered_steps == [3, 6]
    assert trainer.fb_calls == [(4, "cross_entropy"), (4, "cross_entropy")]
    assert trainer.opt_lrs == pytest.approx([5e-6, 5e-6])


def test_mixed_kb_rollouts_balance_search_followup_and_datums() -> None:
    baseline_code = (
        "import torch\n"
        "import torch.nn as nn\n"
        "class Model(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x + 1\n"
    )
    cand_code = (
        "import torch\n"
        "import torch.nn as nn\n"
        "class ModelNew(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return torch.add(x, 1)\n"
    )

    tasks = [
        TaskSpec(
            task_id="l1-a",
            suite="kernel_bench",
            engine="cuda/triton",
            description="L1 A",
            baseline_code=baseline_code,
            hardware="1x L4",
            higher_is_better=False,
            metadata={"level": 1},
        ),
        TaskSpec(
            task_id="l1-b",
            suite="kernel_bench",
            engine="cuda/triton",
            description="L1 B",
            baseline_code=baseline_code,
            hardware="1x L4",
            higher_is_better=False,
            metadata={"level": 1},
        ),
        TaskSpec(
            task_id="l2-a",
            suite="kernel_bench",
            engine="cuda/triton",
            description="L2 A",
            baseline_code=baseline_code,
            hardware="1x L4",
            higher_is_better=False,
            metadata={"level": 2},
        ),
        TaskSpec(
            task_id="l2-b",
            suite="kernel_bench",
            engine="cuda/triton",
            description="L2 B",
            baseline_code=baseline_code,
            hardware="1x L4",
            higher_is_better=False,
            metadata={"level": 2},
        ),
    ]

    # 1. Balanced level-aware arm assignment for mixed_kb_prob=0.5 (1 L1 + 1 L2)
    assigned = assign_mixed_kb_arms(tasks, base_arm="D_rl", mixed_kb_prob=0.5, rng=random.Random(99))
    assert assigned.count("B_lxe_method") == 2
    assert assigned.count("D_rl") == 2
    l1_kb = sum(1 for t, a in zip(tasks, assigned, strict=True) if t.metadata["level"] == 1 and a == "B_lxe_method")
    l2_kb = sum(1 for t, a in zip(tasks, assigned, strict=True) if t.metadata["level"] == 2 and a == "B_lxe_method")
    assert l1_kb == 1 and l2_kb == 1

    # 2. Full wave rollout with mixed_kb_prob=0.5, mock KB (including hardware fallback + network error resilience)
    class _MockKB:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str | None, int]] = []

        def search(self, query: str, hardware: str | None = None, limit: int = 3) -> list[TechniqueHit]:
            self.calls.append((query, hardware, limit))
            if "network_boom" in query:
                raise ConnectionError("simulated transient KB outage")
            # Return 0 hits for hardware="L4" on "fallback" query to verify unfiltered fallback
            if "fallback" in query and hardware is not None:
                return []
            return [
                TechniqueHit(
                    id="triton-vectorized-add",
                    name="Vectorized Triton Elementwise Load/Store",
                    category="kernels",
                    summary="Use float4 vectorized loads and fuse elementwise ops.",
                    hardware=["L4"],
                    source="mock",
                )
            ]

    mock_kb = _MockKB()

    class _FullTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> Any:
            return SimpleNamespace(ids=[ord(c) for c in text])

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(i) for i in ids)

    class _FullTmpl:
        def render(self, messages: list[dict[str, str]], add_generation_prompt: bool = True, **_kw: Any) -> str:
            return "\n---\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)

    seen_prompts: list[str] = []
    prompt_lock = threading.Lock()
    events: list[str] = []

    def _fake_sample_fn(
        _client: Any,
        prompt_ids: list[int],
        *,
        seed: int,
        **_kwargs: Any,
    ) -> tuple[list[int], list[float], str]:
        prompt_text = "".join(chr(i) for i in prompt_ids)
        with prompt_lock:
            seen_prompts.append(prompt_text)
            events.append("sample")

        is_followup = "## Knowledge base hits" in prompt_text
        has_kb_tool = "<kb_query>" in prompt_text

        if is_followup:
            # Verify Wave-1b receives assistant KB search message + KB hits + commit-now note
            assert "[assistant]" in prompt_text
            assert "Commit a candidate now" in prompt_text
            # Group idx 1 (odd seed % 2 == 1 -> wait: followup seed is base + t*100 + g + 1009 + 503):
            # Test KB loop cap: if prompt contains "loop_cap_test", emit another <kb_search> (must become parse_error!)
            if "loop_cap_test" in prompt_text:
                reply = "<kb_search>second illegal search</kb_search>"
            else:
                reply = (
                    "<hypothesis>apply KB vectorized add</hypothesis>\n"
                    "<bound>memory bound 1.3x</bound>\n"
                    f"<code>\n{cand_code}</code>"
                )
        elif has_kb_tool:
            # Determine group_idx from deterministic seed: seed = base_seed + t_idx*100 + g_idx + 1009
            g_idx = (seed - 1009) % 100
            if g_idx == 0:
                reply = "<kb_search>triton fallback vectorized add</kb_search>"
            else:
                reply = "<kb_query>loop_cap_test network_boom</kb_query>"
        else:
            reply = (
                "<hypothesis>bare fused add</hypothesis>\n"
                "<bound>memory bound 1.2x</bound>\n"
                f"<code>\n{cand_code}</code>"
            )

        comp_ids = [ord(c) for c in reply]
        return comp_ids, [-0.15] * len(comp_ids), "stop"

    class _FakeAdapter:
        def evaluate(self, task: TaskSpec, candidate_code: str, aa_band: float = 0.005) -> StepVerdict:
            with prompt_lock:
                events.append("gpu")
            return StepVerdict(
                kept=True,
                reward=0.5,
                lint=LintReport(passed=True),
                exactness=ExactnessResult(passed=True, max_abs_err=0.0, rel_err=0.0, reason="ok"),
                timing=KeepDecision(
                    verdict="keep",
                    threshold=aa_band,
                    aa_band=aa_band,
                    run_gains=[0.5, 0.5],
                    median_gain=0.5,
                    reason="verified speedup",
                ),
            )

    trajs_by_task = run_wave_rollouts(
        tasks=tasks,
        group_size=2,
        sampling_client=None,
        adapter=_FakeAdapter(),
        tok=_FullTok(),
        tmpl=_FullTmpl(),
        stop_strings=[],
        starts_in_think=False,
        template_kwargs={},
        family="glm",
        arm="D_rl",
        turns=1,
        aa_band=0.005,
        max_tokens=512,
        temperature=0.8,
        top_p=0.95,
        reasoning_effort="low",
        sample_timeout_s=30.0,
        base_seed=70000,
        sample_workers=4,
        modal_workers=4,
        sample_fn=_fake_sample_fn,
        kb=mock_kb,
        mixed_kb_prob=0.5,
        kb_hardware="L4",
        kb_limit=3,
    )

    # Half tasks bare D_rl, half tasks B_lxe_method (+KB), balanced 1 L1 + 1 L2
    kb_task_ids = [tid for tid, group in trajs_by_task.items() if group[0].arm == "B_lxe_method"]
    bare_task_ids = [tid for tid, group in trajs_by_task.items() if group[0].arm == "D_rl"]
    assert len(kb_task_ids) == 2
    assert len(bare_task_ids) == 2
    assert sum(1 for tid in kb_task_ids if tid.startswith("l1-")) == 1
    assert sum(1 for tid in kb_task_ids if tid.startswith("l2-")) == 1

    # Strict wave barrier: ALL samples (Wave 1a + Wave 1b) finish BEFORE any GPU eval
    last_sample_idx = max(idx for idx, e in enumerate(events) if e == "sample")
    first_gpu_idx = min(idx for idx, e in enumerate(events) if e == "gpu")
    assert last_sample_idx < first_gpu_idx

    # Mock KB was called with hardware="L4" AND fell back to hardware=None on 0-hit fallback query
    assert ("triton fallback vectorized add", "L4", 3) in mock_kb.calls
    assert ("triton fallback vectorized add", None, 3) in mock_kb.calls

    # Check KB-enabled trajectories: g0 queried KB + emitted valid code; g1 hit network error + 2nd search cap
    for tid in kb_task_ids:
        g0, g1 = trajs_by_task[tid]
        assert g0.valid and g1.valid
        tr0 = g0.turns[0]
        assert tr0.arm == "B_lxe_method"
        assert tr0.category == "keep"
        assert tr0.kb_query == "triton fallback vectorized add"
        assert tr0.kb_hit_ids == ["triton-vectorized-add"]
        assert tr0.kb_prompt_ids and tr0.kb_comp_ids and tr0.kb_comp_logprobs

        # build_turn_rl_datums produces BOTH KB-search datum AND follow-up code datum!
        datums_0, toks_0 = build_turn_rl_datums(tr0, advantage=1.25, max_seq_tokens=32768)
        assert len(datums_0) == 2
        assert toks_0 == len(tr0.kb_comp_ids) + len(tr0.comp_ids)
        for d in datums_0:
            adv_arr = d.loss_fn_inputs["advantages"].to_numpy()
            assert float(adv_arr[-1]) == pytest.approx(1.25)

        # g1 had KB network error (didn't crash!) AND emitted a 2nd <kb_search> in Wave 1b -> capped as parse_error
        tr1 = g1.turns[0]
        assert tr1.category == "parse_error"
        assert tr1.kb_hit_ids == []

    # Check bare trajectories: no KB tool, 1 datum per turn
    for tid in bare_task_ids:
        g0, g1 = trajs_by_task[tid]
        assert g0.turns[0].arm == "D_rl"
        assert g0.turns[0].kb_query is None
        assert g0.turns[0].kb_comp_ids is None
        datums_bare, toks_bare = build_turn_rl_datums(g0.turns[0], advantage=0.75, max_seq_tokens=32768)
        assert len(datums_bare) == 1
        assert toks_bare == len(g0.turns[0].comp_ids)


def test_rl_cli_v3_flags_and_defaults() -> None:
    parser = build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.levels is None
    assert defaults.sft_replay_data is None
    assert defaults.sft_replay_every == 0
    assert defaults.sft_replay_batch == 8
    assert defaults.sft_replay_lr_scale == pytest.approx(0.25)
    assert defaults.mixed_kb_prob == pytest.approx(0.0)
    assert defaults.lxe_repo is None

    parsed = parser.parse_args(
        [
            "--levels",
            "1,2",
            "--sft-replay-data",
            "data/sft_v1/train.jsonl",
            "--sft-replay-every",
            "3",
            "--sft-replay-batch",
            "8",
            "--sft-replay-lr-scale",
            "0.25",
            "--mixed-kb-prob",
            "0.5",
            "--lxe-repo",
            "/tmp/lxe",
        ]
    )
    assert parsed.levels == "1,2"
    assert parsed.sft_replay_data == Path("data/sft_v1/train.jsonl")
    assert parsed.sft_replay_every == 3
    assert parsed.sft_replay_batch == 8
    assert parsed.sft_replay_lr_scale == pytest.approx(0.25)
    assert parsed.mixed_kb_prob == pytest.approx(0.5)
    assert parsed.lxe_repo == "/tmp/lxe"


# --------------------------------------------------------------------------- RL v4_ceiling & pool hygiene tests


def test_v4_ceiling_reward_milestones_caps_and_turn1_bonus() -> None:
    # Crash penalty matches exactness_fail (-0.45) in v4_ceiling
    r_crash, cat_crash = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=1, harness_crashed=True),
        reward_profile="v4_ceiling",
    )
    r_ex, cat_ex = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=1, exactness_passed=False),
        reward_profile="v4_ceiling",
    )
    assert cat_crash == "crash" and cat_ex == "exactness_fail"
    assert r_crash == pytest.approx(-0.45)
    assert r_crash == pytest.approx(r_ex)

    # Turn 1 below 2.5x: no milestones, no Turn-1 dominance bonus
    r_2x, cat = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=1, kept=True, median_gain=1.0, prev_cum_speedup=1.0),
        reward_profile="v4_ceiling",
    )
    assert cat == "keep"
    assert r_2x == pytest.approx(0.40 + 1.50 * math.log2(2.0))

    # Turn 1 hitting 3.0x: crosses 2.5x milestone (+0.50) + Turn-1 dominance (+0.30)
    r_t1_3x, _ = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=1, kept=True, median_gain=2.0, prev_cum_speedup=1.0),
        reward_profile="v4_ceiling",
    )
    assert r_t1_3x == pytest.approx(0.40 + 1.50 * math.log2(3.0) + 0.50 + 0.30)

    # Turn 2 stacking 1.5x on top of cum_sp=3.0 -> cum_sp=4.5:
    # MUST cross 4.0x (+0.75) and NOT re-trigger 2.5x; no Turn-1 dominance; gets stacking bonus!
    r_t2_cross4, _ = compute_hierarchical_turn_reward(
        TurnOutcomeInput(
            turn=2,
            kept=True,
            median_gain=0.5,
            prev_category="keep",
            prev_cum_speedup=3.0,
        ),
        reward_profile="v4_ceiling",
    )
    expected_t2 = 0.40 + 1.50 * math.log2(1.5) + 0.75 + 0.50 * math.log2(1.5)
    assert r_t2_cross4 == pytest.approx(expected_t2)

    # Turn 3 stacking 2.0x on top of cum_sp=4.5 -> cum_sp=9.0: NEITHER milestone re-triggers!
    r_t3_no_ms, _ = compute_hierarchical_turn_reward(
        TurnOutcomeInput(
            turn=3,
            kept=True,
            median_gain=1.0,
            prev_category="keep",
            prev_cum_speedup=4.5,
        ),
        reward_profile="v4_ceiling",
    )
    assert r_t3_no_ms == pytest.approx(0.40 + 1.50 * math.log2(2.0) + 0.50 * math.log2(2.0))

    # Turn 2 recovery after crash crossing BOTH 2.5x and 4.0x: gets +0.50 +0.75 +0.35 recovery, no Turn-1 bonus
    r_rec_5x, _ = compute_hierarchical_turn_reward(
        TurnOutcomeInput(
            turn=2,
            kept=True,
            median_gain=4.0,
            prev_category="crash",
            prev_cum_speedup=1.0,
        ),
        reward_profile="v4_ceiling",
    )
    assert r_rec_5x == pytest.approx(0.40 + 1.50 * math.log2(5.0) + 0.50 + 0.75 + 0.35)

    # Speedup capped at 10x and log2 term capped at 4.50; 10x and 1000x give identical reward
    r_10x, _ = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=1, kept=True, median_gain=9.0, prev_cum_speedup=1.0),
        reward_profile="v4_ceiling",
    )
    r_1000x, _ = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=1, kept=True, median_gain=999.0, prev_cum_speedup=1.0),
        reward_profile="v4_ceiling",
    )
    # 0.40 + min(4.50, 1.5*log2(10)) + 0.50 + 0.75 + 0.30 = 6.45 <= 6.50
    assert r_10x == pytest.approx(6.45)
    assert r_1000x == pytest.approx(6.45)

    # Per-turn reward cap at <= 6.5 even on extreme stacked Turn-2 keep
    r_extreme_stack, _ = compute_hierarchical_turn_reward(
        TurnOutcomeInput(
            turn=2,
            kept=True,
            median_gain=999.0,
            prev_category="keep",
            prev_cum_speedup=1.5,
        ),
        reward_profile="v4_ceiling",
    )
    assert r_extreme_stack == pytest.approx(6.50)

    # Discounted return-to-go G_t capped at <= 7.0 when return_cap=7.0
    g_uncapped = compute_turn_returns([_make_turn(1, 6.45), _make_turn(2, 6.50)], gamma=0.4)
    g_capped = compute_turn_returns([_make_turn(1, 6.45), _make_turn(2, 6.50)], gamma=0.4, return_cap=7.0)
    assert g_uncapped[0] > 7.0
    assert g_capped == pytest.approx([7.0, 6.50])


def test_exclude_tasks_and_sft_replay_min_tokens(tmp_path: Path) -> None:
    assert parse_exclude_tasks_arg(None) == []
    assert parse_exclude_tasks_arg(" kb-l1-012 , kb-l2-042 , kb-l2-080 ") == [
        "kb-l1-012",
        "kb-l2-042",
        "kb-l2-080",
    ]

    real_tasks = KernelBenchAdapter(jsonl_path=DEFAULT_RL_DATA_PATH).list_tasks()
    filtered = filter_tasks_excluding(real_tasks, "kb-l1-012,kb-l2-042,kb-l2-080")
    assert len(filtered) == len(real_tasks) - 3
    for t in filtered:
        assert "kb-l1-012" not in t.task_id
        assert "kb-l2-042" not in t.task_id
        assert "kb-l2-080" not in t.task_id

    # SFT replay min_tokens filter
    sft_file = tmp_path / "sft_lengths.jsonl"
    rows = [
        {
            "id": "short",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
            ],
        },
        {
            "id": "long",
            "messages": [
                {"role": "system", "content": "You are a kernel engineer."},
                {"role": "user", "content": "Optimize Triton fused kernel " * 10},
                {"role": "assistant", "content": "<hypothesis>Triton kernel</hypothesis><code>" + "x" * 200 + "</code>"},
            ],
        },
    ]
    sft_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    class _CharTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> Any:
            return SimpleNamespace(ids=[ord(c) for c in text])

    class _CharTmpl:
        def render(self, messages: list[dict[str, str]], add_generation_prompt: bool = False, **_kw: Any) -> str:
            parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
            if add_generation_prompt:
                parts.append("<assistant>")
            return "".join(parts)

    all_datums = load_sft_replay_datums(sft_file, _CharTok(), _CharTmpl(), eos_id=9999, min_tokens=0)
    assert len(all_datums) == 2

    long_only = load_sft_replay_datums(sft_file, _CharTok(), _CharTmpl(), eos_id=9999, min_tokens=200)
    assert len(long_only) == 1
    assert len(long_only[0].model_input.to_ints()) >= 200

    # Pool-level min_tokens filtering matches loader-level filtering
    pool_filtered = SftReplayPool(all_datums, seed=7, min_tokens=200)
    assert len(pool_filtered) == 1
    assert len(pool_filtered.sample_batch(1)[0].model_input.to_ints()) >= 200

    # CLI flags & defaults preserved
    parser = build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.provider == "fireworks"
    assert defaults.reward_profile == "v2"
    assert defaults.exclude_tasks is None
    assert defaults.sft_replay_min_tokens == 0

    args_v4 = parser.parse_args(
        [
            "--provider",
            "tinker",
            "--reward-profile",
            "v4_ceiling",
            "--exclude-tasks",
            "kb-l1-012,kb-l2-042,kb-l2-080",
            "--sft-replay-min-tokens",
            "512",
        ]
    )
    assert args_v4.provider == "tinker"
    assert args_v4.reward_profile == "v4_ceiling"
    assert args_v4.exclude_tasks == "kb-l1-012,kb-l2-042,kb-l2-080"
    assert args_v4.sft_replay_min_tokens == 512
