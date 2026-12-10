"""GPU peak memory gate (decimal GB over stock) and numerical exactness verification."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel

MIB_TO_GB: float = 1.048576 / 1000.0
LOADED_TRANSIENT_WARN_GB: float = 1.0


class MemoryGateResult(BaseModel):
    passed: bool
    status: Literal["pass", "warn", "fail"]
    max_over_stock_gb: float
    loaded_transient_gb: float | None = None
    message: str


class ExactnessResult(BaseModel):
    passed: bool
    max_abs_err: float | None = None
    rel_err: float | None = None
    kl_div: float | None = None
    agreement: float | None = None
    reason: str


def _gpu_sort_key(gpu_id: str) -> tuple[int, int | str]:
    try:
        return (0, int(gpu_id))
    except ValueError:
        return (1, gpu_id)


def check_memory_gate(
    stock_peak_mib: dict[str, float],
    cand_peak_mib: dict[str, float],
    limit_gb: float = 2.0,
    margin_gb: float = 0.3,
    loaded_transient_mib: float | None = None,
) -> MemoryGateResult:
    """Compare candidate vs stock per-GPU and node peak memory in decimal GB.

    Reading = max(max_g(cand[g] - stock[g]), max_g(cand[g]) - max_g(stock[g])) * (1.048576 / 1000).
    PASS when reading <= limit_gb - margin_gb, WARN when <= limit_gb, FAIL above limit_gb.
    Optional loaded_transient_mib adds a warning when > 1.0 decimal GB (does not flip pass->fail).
    """
    loaded_gb = (
        loaded_transient_mib * MIB_TO_GB if loaded_transient_mib is not None else None
    )

    common_gpus = sorted(set(stock_peak_mib) & set(cand_peak_mib), key=_gpu_sort_key)
    if not common_gpus:
        return MemoryGateResult(
            passed=False,
            status="fail",
            max_over_stock_gb=0.0,
            loaded_transient_gb=loaded_gb,
            message="mem over stock: FAIL (no common GPU keys between stock and candidate)",
        )

    per_gpu_deltas = [
        (cand_peak_mib[g] - stock_peak_mib[g]) * MIB_TO_GB for g in common_gpus
    ]
    per_gpu = max(per_gpu_deltas)
    node = (
        max(cand_peak_mib[g] for g in common_gpus)
        - max(stock_peak_mib[g] for g in common_gpus)
    ) * MIB_TO_GB
    reading = max(per_gpu, node)

    pass_bound = limit_gb - margin_gb
    if reading <= pass_bound:
        status: Literal["pass", "warn", "fail"] = "pass"
        passed = True
    elif reading <= limit_gb:
        status = "warn"
        passed = True
    else:
        status = "fail"
        passed = False

    message = (
        f"mem over stock: {reading:+.2f} GB {status.upper()} "
        f"(limit {limit_gb:.1f}, pass <= {pass_bound:.1f}; "
        f"per-GPU {per_gpu:+.2f}, node {node:+.2f})"
    )

    if loaded_gb is not None:
        transient_warn = loaded_gb > LOADED_TRANSIENT_WARN_GB
        if transient_warn and status == "pass":
            status = "warn"
        message += (
            f"; loaded transient over stock {loaded_gb:+.2f} GB"
            f"{' WARN (> 1.0 GB)' if transient_warn else ''}"
        )

    return MemoryGateResult(
        passed=passed,
        status=status,
        max_over_stock_gb=reading,
        loaded_transient_gb=loaded_gb,
        message=message,
    )


def _is_finite(value: float) -> bool:
    return not (math.isnan(value) or math.isinf(value))


def check_exactness(
    max_abs_err: float | None = None,
    rel_err: float | None = None,
    kl_div: float | None = None,
    agreement: float | None = None,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    max_kl: float = 0.08,
    min_agreement: float = 0.90,
) -> ExactnessResult:
    """Verify numerical exactness metrics against tolerances."""
    provided = [
        m for m in (max_abs_err, rel_err, kl_div, agreement) if m is not None
    ]
    if not provided:
        return ExactnessResult(
            passed=False,
            max_abs_err=max_abs_err,
            rel_err=rel_err,
            kl_div=kl_div,
            agreement=agreement,
            reason="No exactness metrics provided.",
        )

    failures: list[str] = []

    if max_abs_err is not None:
        if not _is_finite(max_abs_err):
            failures.append(f"max_abs_err is non-finite ({max_abs_err})")
        elif max_abs_err < 0.0 or max_abs_err > atol:
            failures.append(f"max_abs_err {max_abs_err:.6g} exceeds atol {atol:.6g}")

    if rel_err is not None:
        if not _is_finite(rel_err):
            failures.append(f"rel_err is non-finite ({rel_err})")
        elif rel_err < 0.0 or rel_err > rtol:
            failures.append(f"rel_err {rel_err:.6g} exceeds rtol {rtol:.6g}")

    if kl_div is not None:
        if not _is_finite(kl_div):
            failures.append(f"kl_div is non-finite ({kl_div})")
        elif kl_div < -1e-6:
            failures.append(f"kl_div {kl_div:.6g} is invalid (< 0)")
        elif kl_div > max_kl:
            failures.append(f"kl_div {kl_div:.6g} exceeds max_kl {max_kl:.6g}")

    if agreement is not None:
        if not _is_finite(agreement):
            failures.append(f"agreement is non-finite ({agreement})")
        elif agreement < min_agreement or agreement > 1.0:
            failures.append(
                f"agreement {agreement:.4f} outside [{min_agreement:.4f}, 1.0]"
            )

    if failures:
        return ExactnessResult(
            passed=False,
            max_abs_err=max_abs_err,
            rel_err=rel_err,
            kl_div=kl_div,
            agreement=agreement,
            reason="; ".join(failures),
        )

    return ExactnessResult(
        passed=True,
        max_abs_err=max_abs_err,
        rel_err=rel_err,
        kl_div=kl_div,
        agreement=agreement,
        reason="All provided exactness checks passed.",
    )
