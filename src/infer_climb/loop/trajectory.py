"""Per-turn trajectory records, JSONL logging and run summaries."""

from __future__ import annotations

import dataclasses
import json
import math
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def to_jsonable(obj: Any) -> Any:
    """Convert verifier results (Pydantic models or dataclasses) to strict-JSON data.

    Non-finite floats become ``None`` so every line stays valid JSON.
    """
    if isinstance(obj, BaseModel):
        return to_jsonable(obj.model_dump())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    return repr(obj)


class TurnRecord(BaseModel):
    """One turn of a hill-climb; one JSONL line."""

    task_id: str
    arm: str
    model: str
    turn: int
    hypothesis: str = ""
    bound_claim: str = ""
    diff: str = ""
    verdict: dict[str, Any] = Field(default_factory=dict)
    reward: float = 0.0
    kept: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_s: float = 0.0
    # Extras beyond the contract's required keys.
    outcome: str = ""  # keep | reject | inconclusive | invalid | error
    reason: str = ""
    median_gain: float | None = None
    speedup: float = 1.0  # cumulative verified speedup over the task baseline after this turn
    kb_queries: list[str] = Field(default_factory=list)
    kb_hit_ids: list[str] = Field(default_factory=list)
    kb_error: str | None = None  # set when a KB lookup failed; the turn then ran without hits
    finish_reason: str | None = None  # of the last LLM reply this turn ("length" = truncated)
    reasoning_tokens: int = 0
    cached_tokens: int = 0


class TrajectoryLogger:
    """Thread-safe append-only JSONL writer for :class:`TurnRecord`."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(self, record: TurnRecord) -> None:
        line = json.dumps(to_jsonable(record), ensure_ascii=False, allow_nan=False)
        with self._lock:
            with self.output_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def read(self) -> list[TurnRecord]:
        return read_trajectory(self.output_path)


def read_trajectory(path: str | Path) -> list[TurnRecord]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [TurnRecord.model_validate_json(line) for line in fh if line.strip()]


def summarize_trajectory(source: Iterable[TurnRecord] | str | Path) -> dict[str, Any]:
    """Summarize ONE run (one task, arm and model) from a JSONL path or in-memory records.

    ``pareto`` describes the cost/quality trade-off of the run: ``frontier`` lists
    every point at which the best verified speedup improved together with the
    cumulative tokens and wall time spent to get there.
    """
    records = sorted(
        read_trajectory(source) if isinstance(source, (str, Path)) else source, key=lambda r: r.turn
    )
    prompt_tokens = sum(r.prompt_tokens for r in records)
    completion_tokens = sum(r.completion_tokens for r in records)
    total_tokens = prompt_tokens + completion_tokens

    outcomes: dict[str, int] = {}
    frontier: list[dict[str, Any]] = []
    best_speedup, cum_tokens, cum_wall = 1.0, 0, 0.0
    for r in records:
        outcomes[r.outcome or ("keep" if r.kept else "reject")] = (
            outcomes.get(r.outcome or ("keep" if r.kept else "reject"), 0) + 1
        )
        cum_tokens += r.prompt_tokens + r.completion_tokens
        cum_wall += r.wall_s
        if r.kept and r.speedup > best_speedup:
            best_speedup = r.speedup
            frontier.append(
                {
                    "turn": r.turn,
                    "cum_tokens": cum_tokens,
                    "cum_wall_s": round(cum_wall, 6),
                    "speedup": r.speedup,
                }
            )

    gain_pct = (best_speedup - 1.0) * 100.0
    tokens_to_best = frontier[-1]["cum_tokens"] if frontier else None
    return {
        "total_turns": len(records),
        "kept_turns": sum(1 for r in records if r.kept),
        "outcomes": outcomes,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "wall_s": sum(r.wall_s for r in records),
        "cached_tokens": sum(r.cached_tokens for r in records),
        "reasoning_tokens": sum(r.reasoning_tokens for r in records),
        "truncated_turns": sum(1 for r in records if r.finish_reason == "length"),
        "kb_errors": sum(1 for r in records if r.kb_error),
        "total_reward": sum(r.reward for r in records),
        "best_speedup": best_speedup,
        "pareto": {
            "frontier": frontier,
            "turns_to_best": frontier[-1]["turn"] if frontier else None,
            "tokens_to_best": tokens_to_best,
            "gain_pct_per_1k_tokens": (gain_pct / (total_tokens / 1000.0)) if total_tokens else 0.0,
            "tokens_wasted_after_best": (total_tokens - tokens_to_best) if tokens_to_best is not None else total_tokens,
        },
    }


def summarize_by_run(records: Iterable[TurnRecord]) -> dict[str, dict[str, Any]]:
    """Group a mixed JSONL file by ``task_id|arm|model`` and summarize each run."""
    groups: dict[str, list[TurnRecord]] = {}
    for r in records:
        groups.setdefault(f"{r.task_id}|{r.arm}|{r.model}", []).append(r)
    return {key: summarize_trajectory(group) for key, group in groups.items()}
