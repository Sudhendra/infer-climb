"""RL / GRPO-ready reward aggregation over lint, exactness, memory, and paired A/B gates."""

from __future__ import annotations

import math

from pydantic import BaseModel

from infer_climb.verifier.capture_lint import LintReport
from infer_climb.verifier.exactness import ExactnessResult, MemoryGateResult
from infer_climb.verifier.paired_ab import KeepDecision

LINT_FAIL_PENALTY: float = -1.0
EXACTNESS_FAIL_PENALTY: float = -1.0
MEMORY_FAIL_PENALTY: float = -0.5
MAX_SPEEDUP_REWARD: float = 2.0
# Infrastructure failures (LLM outage, crashed harness, missing hooks) are not the model's doing:
# they score 0 and should be masked out of RL batches, never penalised like a reward hack.
INFRA_ERROR_REWARD: float = 0.0


class StepVerdict(BaseModel):
    lint: LintReport
    exactness: ExactnessResult
    memory: MemoryGateResult | None = None
    timing: KeepDecision | None = None
    reward: float
    kept: bool


def compute_reward(
    lint: LintReport,
    exactness: ExactnessResult,
    timing: KeepDecision | None,
    memory: MemoryGateResult | None = None,
) -> StepVerdict:
    """Combine verifier gates into a single StepVerdict suitable for hill-climbing & GRPO/RFT.

    Reward policy:
    - Lint failure -> kept=False, reward=-1.0 (hard anti-hack / graph-safety penalty).
    - Exactness failure -> kept=False, reward=-1.0 (hard numerical correctness penalty).
    - Memory gate failure -> kept=False, reward=-0.5 (GPU memory budget violation).
    - Missing timing, reject, or inconclusive -> kept=False, reward=0.0 (zero reward on
      noise-floor rejection to prevent noise-chasing).
    - Kept (verdict == 'keep') -> kept=True, smooth capped log2 speedup reward
      min(2.0, log2(1 + max(0, median_gain))).
    """
    if not lint.passed:
        return StepVerdict(
            lint=lint,
            exactness=exactness,
            memory=memory,
            timing=timing,
            reward=LINT_FAIL_PENALTY,
            kept=False,
        )

    if not exactness.passed:
        return StepVerdict(
            lint=lint,
            exactness=exactness,
            memory=memory,
            timing=timing,
            reward=EXACTNESS_FAIL_PENALTY,
            kept=False,
        )

    if memory is not None and not memory.passed:
        return StepVerdict(
            lint=lint,
            exactness=exactness,
            memory=memory,
            timing=timing,
            reward=MEMORY_FAIL_PENALTY,
            kept=False,
        )

    if timing is None or timing.verdict != "keep":
        return StepVerdict(
            lint=lint,
            exactness=exactness,
            memory=memory,
            timing=timing,
            reward=0.0,
            kept=False,
        )

    gain = max(0.0, timing.median_gain)
    reward = min(MAX_SPEEDUP_REWARD, math.log1p(gain) / math.log(2.0))
    return StepVerdict(
        lint=lint,
        exactness=exactness,
        memory=memory,
        timing=timing,
        reward=float(reward),
        kept=True,
    )
