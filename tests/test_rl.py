"""Unit tests for the Arm D multi-turn on-policy RL trainer (fireworks_rl.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from infer_climb.benchmarks.base import TaskSpec
from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter
from infer_climb.data.contamination import DEFAULT_PILOT_PATH, REPO_ROOT
from infer_climb.train.fireworks_rl import (
    DEFAULT_HOLDOUT_PATH,
    DEFAULT_RL_DATA_PATH,
    REWARD_CRASH,
    REWARD_EXACTNESS_FAIL,
    REWARD_KEEP_BASE,
    REWARD_LINT_OR_MEMORY_FAIL,
    REWARD_NOISE_BAND,
    REWARD_PARSE_ERROR,
    REWARD_SLOWER,
    REWARD_TRUNCATED,
    REWARD_TURN2_RECOVERY_BONUS,
    TrajectoryRollout,
    TurnOutcomeInput,
    assert_tasks_uncontaminated,
    build_rl_datum,
    compute_group_advantages,
    compute_hierarchical_turn_reward,
    is_candidate_harness_crash,
    rl_cosine_lr,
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

    # Verified keep on Turn 1: 0.40 + min(2.0, 1.5 * log2(speedup))
    r_2x, cat = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=1, kept=True, median_gain=1.0, aa_band=0.005)
    )
    assert cat == "keep"
    assert r_2x == pytest.approx(REWARD_KEEP_BASE + 1.5 * math.log2(2.0))

    # Capped keep speedup reward (8x -> 1.5 * 3 = 4.5 capped at 2.0 -> total 2.40)
    r_8x, cat = compute_hierarchical_turn_reward(
        TurnOutcomeInput(turn=1, kept=True, median_gain=7.0, aa_band=0.005)
    )
    assert cat == "keep"
    assert r_8x == pytest.approx(2.40)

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
