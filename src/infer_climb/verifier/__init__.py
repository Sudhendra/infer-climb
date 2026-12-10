"""Verifier package: capture lint, paired A/B gating, memory/exactness checks, and reward."""

from infer_climb.verifier.capture_lint import LintFinding, LintReport, lint_patch
from infer_climb.verifier.exactness import (
    MIB_TO_GB,
    ExactnessResult,
    MemoryGateResult,
    check_exactness,
    check_memory_gate,
)
from infer_climb.verifier.paired_ab import (
    KeepDecision,
    PairedRun,
    calibrate_aa_band,
    evaluate_paired_ab,
)
from infer_climb.verifier.reward import StepVerdict, compute_reward

__all__ = [
    "LintFinding",
    "LintReport",
    "lint_patch",
    "PairedRun",
    "KeepDecision",
    "calibrate_aa_band",
    "evaluate_paired_ab",
    "MIB_TO_GB",
    "MemoryGateResult",
    "ExactnessResult",
    "check_memory_gate",
    "check_exactness",
    "StepVerdict",
    "compute_reward",
]
