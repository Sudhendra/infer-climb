"""Order-swapped paired A/B gating with A/A noise-floor calibration."""

from __future__ import annotations

import statistics
from typing import Literal

from pydantic import BaseModel, Field


class PairedRun(BaseModel):
    order: Literal["AB", "BA"]
    # Finite and positive: an `inf` from a crashed timing must not become a capped max reward.
    base_metric: float = Field(..., gt=0.0, allow_inf_nan=False)
    cand_metric: float = Field(..., gt=0.0, allow_inf_nan=False)
    higher_is_better: bool = True

    @property
    def rel_gain(self) -> float:
        if self.higher_is_better:
            return (self.cand_metric / self.base_metric) - 1.0
        return (self.base_metric / self.cand_metric) - 1.0


class KeepDecision(BaseModel):
    verdict: Literal["keep", "reject", "inconclusive"]
    threshold: float
    aa_band: float
    run_gains: list[float]
    median_gain: float
    reason: str


def calibrate_aa_band(aa_ratios: list[float], min_floor: float = 0.003) -> float:
    """Calibrate noise band from A/A control ratios: max(min_floor, 2 * max(|r - 1.0|)).

    The factor 2 is the only safety margin: :func:`evaluate_paired_ab` uses the band as-is.
    """
    if min_floor < 0.0:
        raise ValueError("min_floor must be non-negative")
    if not aa_ratios:
        return float(min_floor)
    max_dev = max(abs(r - 1.0) for r in aa_ratios)
    return float(max(min_floor, 2.0 * max_dev))


def evaluate_paired_ab(
    runs: list[PairedRun],
    aa_band: float,
    keep_min: float = 0.005,
    require_order_swap: bool = True,
) -> KeepDecision:
    """Evaluate 2-stage order-swapped paired A/B timing runs against the noise floor.

    Rules:
    - threshold = max(keep_min, aa_band); ``aa_band`` already carries its safety margin
      (see :func:`calibrate_aa_band`), so it is not doubled again here.
    - Empty runs -> inconclusive.
    - median_gain <= threshold -> reject (fails to clear noise floor / stage-1 early reject).
    - If median_gain > threshold:
      - If any individual run has rel_gain <= 0 (sign flip) -> inconclusive.
      - If require_order_swap is True and the AB and BA counts are not equal and non-zero
        -> inconclusive (an unbalanced design lets slot position bias the median).
      - Otherwise -> keep.
    """
    if aa_band < 0.0:
        raise ValueError("aa_band must be non-negative")
    if keep_min < 0.0:
        raise ValueError("keep_min must be non-negative")

    threshold = float(max(keep_min, aa_band))

    if not runs:
        return KeepDecision(
            verdict="inconclusive",
            threshold=threshold,
            aa_band=aa_band,
            run_gains=[],
            median_gain=0.0,
            reason="No paired runs provided.",
        )

    gains = [r.rel_gain for r in runs]
    median_gain = float(statistics.median(gains))
    n_ab = sum(1 for r in runs if r.order == "AB")
    n_ba = len(runs) - n_ab

    if median_gain <= threshold:
        return KeepDecision(
            verdict="reject",
            threshold=threshold,
            aa_band=aa_band,
            run_gains=gains,
            median_gain=median_gain,
            reason=(
                f"Median gain {median_gain:+.4%} did not exceed threshold "
                f"{threshold:.4%} (max(keep_min={keep_min:.4%}, aa_band={aa_band:.4%}))."
            ),
        )

    min_gain = min(gains)
    if min_gain <= 0.0:
        return KeepDecision(
            verdict="inconclusive",
            threshold=threshold,
            aa_band=aa_band,
            run_gains=gains,
            median_gain=median_gain,
            reason=(
                f"Median gain {median_gain:+.4%} cleared threshold {threshold:.4%}, "
                f"but at least one run flipped non-positive (min={min_gain:+.4%})."
            ),
        )

    if require_order_swap and (n_ab == 0 or n_ab != n_ba):
        missing = [o for o, n in (("AB", n_ab), ("BA", n_ba)) if n == 0]
        problem = (
            f"required order-swapped run(s) missing: {', '.join(missing)}"
            if missing
            else f"order counts are unbalanced (AB={n_ab}, BA={n_ba})"
        )
        return KeepDecision(
            verdict="inconclusive",
            threshold=threshold,
            aa_band=aa_band,
            run_gains=gains,
            median_gain=median_gain,
            reason=f"Median gain {median_gain:+.4%} cleared threshold {threshold:.4%}, but {problem}.",
        )

    return KeepDecision(
        verdict="keep",
        threshold=threshold,
        aa_band=aa_band,
        run_gains=gains,
        median_gain=median_gain,
        reason=(
            f"All {len(runs)} runs positive (min={min_gain:+.4%}) and median gain "
            f"{median_gain:+.4%} exceeded threshold {threshold:.4%}."
        ),
    )
