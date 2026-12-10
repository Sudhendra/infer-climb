"""Profiler phase breakdown, Amdahl's-law gain ceiling, and EP straggler detection."""

from __future__ import annotations

from pydantic import BaseModel, Field

_COLLECTIVE_KEYWORDS: tuple[str, ...] = (
    "nccl",
    "allreduce",
    "all_reduce",
    "allgather",
    "all_gather",
    "reduce_scatter",
    "reducescatter",
    "alltoall",
    "all_to_all",
    "a2a",
    "collective",
    "comm",
    "ep_dispatch",
    "ep_combine",
    "dispatch",
    "combine",
)


class BottleneckSummary(BaseModel):
    dominant_phase: str
    phase_ms: dict[str, float]
    total_ms: float
    max_theoretical_gain_pct: float
    notes: list[str] = Field(default_factory=list)


def _is_collective_phase(phase_name: str) -> bool:
    lowered = phase_name.lower()
    return any(kw in lowered for kw in _COLLECTIVE_KEYWORDS)


def summarize_profile(
    phase_ms: dict[str, float],
    target_phase: str | None = None,
    straggler_ms: float | None = None,
) -> BottleneckSummary:
    """Summarize kernel/serving phase timings with Amdahl ceiling and EP straggler diagnosis.

    - Computes total_ms, dominant_phase, and percentage share of every phase.
    - Computes max_theoretical_gain_pct (Amdahl latency reduction ceiling: target_ms / total_ms * 100)
      for target_phase (or dominant_phase if target_phase is None).
    - Flags EP straggler wait disguised as NCCL collective time when straggler_ms > 50% of
      total collective phase duration.
    """
    cleaned = {k: float(v) for k, v in phase_ms.items()}
    if any(v < 0.0 for v in cleaned.values()):
        raise ValueError("phase_ms values must be non-negative")

    total_ms = sum(cleaned.values())
    if not cleaned or total_ms <= 0.0:
        return BottleneckSummary(
            dominant_phase="",
            phase_ms=cleaned,
            total_ms=0.0,
            max_theoretical_gain_pct=0.0,
            notes=["Empty or zero-duration profile; no bottleneck identified."],
        )

    ranked = sorted(cleaned.items(), key=lambda kv: (-kv[1], kv[0]))
    dominant_phase = ranked[0][0]
    notes: list[str] = []

    shares_str = ", ".join(
        f"{name}={ms / total_ms * 100.0:.1f}% ({ms:.2f} ms)" for name, ms in ranked
    )
    notes.append(f"Phase shares: {shares_str}.")

    focus = target_phase if target_phase is not None else dominant_phase
    if focus not in cleaned:
        max_gain_pct = 0.0
        notes.append(
            f"Target phase '{focus}' not present in profile; Amdahl ceiling is 0.0%."
        )
    else:
        focus_ms = cleaned[focus]
        share = focus_ms / total_ms
        max_gain_pct = share * 100.0
        if share < 1.0:
            speedup_cap = 1.0 / (1.0 - share)
            notes.append(
                f"Amdahl bound for '{focus}': max {max_gain_pct:.1f}% latency reduction "
                f"(up to {speedup_cap:.2f}x end-to-end speedup if eliminated)."
            )
        else:
            notes.append(
                f"Amdahl bound for '{focus}': 100.0% of total profiled time."
            )
        if target_phase is not None and share < 0.05:
            notes.append(
                f"Low-impact target: '{focus}' is only {max_gain_pct:.1f}% of runtime; "
                f"prioritize dominant phase '{dominant_phase}' ({cleaned[dominant_phase] / total_ms * 100.0:.1f}%)."
            )

    collective_ms = sum(ms for name, ms in cleaned.items() if _is_collective_phase(name))
    if straggler_ms is not None:
        if straggler_ms < 0.0:
            raise ValueError("straggler_ms must be non-negative")
        if collective_ms > 0.0:
            straggler_ratio = straggler_ms / collective_ms
            if straggler_ratio > 0.5:
                notes.append(
                    f"EP straggler-wait disguised as NCCL collective: straggler_ms "
                    f"({straggler_ms:.2f} ms) accounts for {straggler_ratio * 100.0:.1f}% "
                    f"(>50%) of collective time ({collective_ms:.2f} ms). "
                    "Fix expert load imbalance / straggler rank before tuning NCCL transport."
                )
            else:
                notes.append(
                    f"Collective wait breakdown: straggler_ms ({straggler_ms:.2f} ms) is "
                    f"{straggler_ratio * 100.0:.1f}% of collective time ({collective_ms:.2f} ms)."
                )
        elif straggler_ms > 0.0:
            notes.append(
                f"straggler_ms ({straggler_ms:.2f} ms) reported with no labeled collective phase."
            )

    return BottleneckSummary(
        dominant_phase=dominant_phase,
        phase_ms=cleaned,
        total_ms=total_ms,
        max_theoretical_gain_pct=max_gain_pct,
        notes=notes,
    )
