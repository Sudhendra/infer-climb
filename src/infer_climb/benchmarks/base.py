"""Benchmark adapter interface and a CPU-runnable mock adapter.

An adapter turns ``(task, candidate_code)`` into a :class:`StepVerdict` by running
the real verifier gates. The runner evaluates each candidate against the current
incumbent by passing ``task.model_copy(update={"baseline_code": incumbent})``, so
adapters only ever compare a candidate with ``task.baseline_code``.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

from infer_climb.verifier import (
    PairedRun,
    StepVerdict,
    check_exactness,
    compute_reward,
    evaluate_paired_ab,
    lint_patch,
)


class TaskSpec(BaseModel):
    task_id: str
    suite: Literal["iso_bench", "kernel_bench", "mock"]
    engine: str
    description: str
    baseline_code: str
    hardware: str = "1x H100"
    higher_is_better: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class BenchmarkAdapter(ABC):
    @abstractmethod
    def list_tasks(self) -> list[TaskSpec]:
        """Return every task this adapter can evaluate."""

    @abstractmethod
    def evaluate(self, task: TaskSpec, candidate_code: str, aa_band: float = 0.005) -> StepVerdict:
        """Gate and time ``candidate_code`` against ``task.baseline_code``."""


# --------------------------------------------------------------------------- mock

# Lever markers recognised by the mock timing model: ``# opt: <name>`` anywhere in the code.
MOCK_LEVER_GAINS: dict[str, float] = {
    "fuse_norm": 0.08,
    "vectorize_loads": 0.06,
    "tile_128": 0.04,
    "noop_rename": 0.0,
    "small_win": 0.002,  # real but below the keep threshold
}
# Levers that are fast but numerically wrong; the exactness gate must catch them.
MOCK_INEXACT_LEVERS: dict[str, float] = {"approx_softmax": 0.20}

_OPT_RE = re.compile(r"#\s*opt:\s*([A-Za-z0-9_]+)")

MOCK_BASELINE = """\
def forward(x, w):
    h = rmsnorm(x)
    return softmax(h @ w)
"""


def mock_speed(code: str, base_metric: float = 1000.0) -> float:
    speed = base_metric
    for name in sorted(set(_OPT_RE.findall(code))):
        speed *= 1.0 + MOCK_LEVER_GAINS.get(name, MOCK_INEXACT_LEVERS.get(name, 0.0))
    return speed


def _noise(code: str, salt: str, amplitude: float) -> float:
    """Deterministic jitter in [-amplitude, amplitude] derived from the code text."""
    digest = hashlib.sha256((salt + code).encode()).digest()
    return (int.from_bytes(digest[:4], "big") / 0xFFFFFFFF * 2.0 - 1.0) * amplitude


class MockBenchmarkAdapter(BenchmarkAdapter):
    """Deterministic CPU adapter that still runs the real lint, A/B, exactness and reward code.

    Only the *measurement* is simulated: throughput is a product of per-lever gains
    keyed off ``# opt: <name>`` markers, plus tiny deterministic noise, laid out as
    order-swapped ABBA pairs. Everything downstream of the measurement is real.
    """

    def __init__(self, noise: float = 0.001, n_pairs: int = 2) -> None:
        self.noise = noise
        self.n_pairs = n_pairs

    def list_tasks(self) -> list[TaskSpec]:
        return [
            TaskSpec(
                task_id="mock-rmsnorm-softmax",
                suite="mock",
                engine="mock",
                description=(
                    "Speed up a toy rmsnorm+softmax forward. Mark each optimisation you apply with a "
                    "comment of the form `# opt: <lever>`. Known levers: fuse_norm, vectorize_loads, "
                    "tile_128, approx_softmax."
                ),
                baseline_code=MOCK_BASELINE,
                hardware="cpu (simulated)",
                higher_is_better=True,
                metadata={"levers": sorted([*MOCK_LEVER_GAINS, *MOCK_INEXACT_LEVERS])},
            )
        ]

    def _runs(self, task: TaskSpec, candidate_code: str) -> list[PairedRun]:
        runs: list[PairedRun] = []
        base_speed, cand_speed = mock_speed(task.baseline_code), mock_speed(candidate_code)
        if not task.higher_is_better:
            base_speed, cand_speed = 1e6 / base_speed, 1e6 / cand_speed
        for i in range(self.n_pairs):
            for order in ("AB", "BA"):
                salt = f"{order}{i}"
                runs.append(
                    PairedRun(
                        order=order,  # type: ignore[arg-type]
                        base_metric=base_speed * (1.0 + _noise(task.baseline_code, salt, self.noise)),
                        cand_metric=cand_speed * (1.0 + _noise(candidate_code, salt, self.noise)),
                        higher_is_better=task.higher_is_better,
                    )
                )
        return runs

    def evaluate(self, task: TaskSpec, candidate_code: str, aa_band: float = 0.005) -> StepVerdict:
        lint = lint_patch(candidate_code, task.baseline_code, mode="kernel")
        inexact = set(_OPT_RE.findall(candidate_code)) & set(MOCK_INEXACT_LEVERS)
        exactness = check_exactness(
            max_abs_err=0.5 if inexact else 1e-5,
            rel_err=0.3 if inexact else 1e-5,
        )
        timing = None
        if lint.passed and exactness.passed:
            timing = evaluate_paired_ab(self._runs(task, candidate_code), aa_band=aa_band)
        return compute_reward(lint, exactness, timing)
