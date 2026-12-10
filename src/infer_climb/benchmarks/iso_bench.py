"""Adapter for Lossfunk/ISO-Bench (vLLM / SGLang commit-level optimization tasks).

Candidates are cumulative unified diffs against a task's base commit. Evaluation
applies the incumbent diff and the candidate diff in two git worktrees, then calls
user-supplied measurement hooks (GPU benchmarking is deliberately not built in):

* ``measure(base_dir, cand_dir, task, order) -> (base_metric, cand_metric)``
* ``exactness_fn(base_dir, cand_dir, task) -> dict`` with ``check_exactness`` kwargs
* ``memory_fn(base_dir, cand_dir, task) -> (stock_peak_mib, cand_peak_mib, loaded_transient_mib)``

Only a candidate diff that fails to apply is charged to the model. A worktree that
cannot be created or an incumbent patch that no longer applies raises
:class:`InfraError`, which the runner logs as an ``error`` turn with zero reward.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from infer_climb.benchmarks.base import BenchmarkAdapter, TaskSpec
from infer_climb.verifier import (
    ExactnessResult,
    LintReport,
    PairedRun,
    StepVerdict,
    check_exactness,
    check_memory_gate,
    compute_reward,
    evaluate_paired_ab,
    lint_patch,
)

MeasureFn = Callable[[Path, Path, TaskSpec, str], "tuple[float, float]"]
ExactnessFn = Callable[[Path, Path, TaskSpec], "dict[str, float | None]"]
MemoryFn = Callable[[Path, Path, TaskSpec], "tuple[dict[str, float], dict[str, float], float | None]"]

# Candidate field names tried in order, since dataset releases differ in naming. The released
# Lossfunk/ISO-Bench schema has: commit_hash, commit_subject, commit_message, perf_command,
# lm_eval_command, affected_paths, models, hardware, pr_url, repo (and no base-commit column:
# the task starts from the parent of the optimizing commit, ``f"{commit_hash}^"``).
_ID_KEYS = ("task_id", "commit_hash", "commit", "id", "instance_id")
_DESC_KEYS = ("task_description", "problem_statement", "prompt", "description")
_BASE_KEYS = ("base_commit", "parent_commit", "parent_hash", "base_sha")
_COMMIT_KEYS = ("commit_hash", "commit")
_ISO_FIELDS = (
    "commit_hash", "commit_subject", "commit_message", "perf_command", "lm_eval_command",
    "affected_paths", "models", "hardware", "pr_url", "repo",
)


def _first(row: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for k in keys:
        if row.get(k):
            return row[k]
    return default


def _base_commit(row: dict[str, Any]) -> str | None:
    """Explicit base column if present, else the parent of the optimizing commit."""
    base = _first(row, _BASE_KEYS)
    if base:
        return str(base)
    commit = _first(row, _COMMIT_KEYS)
    return f"{commit}^" if commit else None


def _description(row: dict[str, Any]) -> str:
    explicit = _first(row, _DESC_KEYS)
    if explicit:
        return str(explicit)
    subject = str(row.get("commit_subject") or "").strip()
    message = str(row.get("commit_message") or "").strip()
    if subject and message and not message.startswith(subject):
        return f"{subject}\n\n{message}"
    return message or subject


def _hardware(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value if v) or "1x H100"
    return str(value or "1x H100")


def _as_bool(value: Any, default: bool = True) -> bool:
    """Parse a dataset flag: the string ``"false"`` must not become ``True``."""
    if value is None or value == "":
        return default
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "no", "off")
    return bool(value)


class PatchApplyFailed(RuntimeError):
    """The candidate diff does not apply: the model's fault."""


class InfraError(RuntimeError):
    """The evaluation environment is broken (worktree, incumbent patch): not the model's fault."""


def _git(cwd: Path, *args: str, stdin: str | None = None, timeout: float = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=cwd, input=stdin, capture_output=True, text=True, timeout=timeout, check=False
    )


@contextmanager
def patched_worktree(repo: Path, commit: str, patch: str = "", *, candidate: bool = True) -> Iterator[Path]:
    """Check out ``commit`` into a throwaway detached worktree and apply ``patch`` (if any).

    A patch that does not apply raises :class:`PatchApplyFailed` when it is the ``candidate``'s
    and :class:`InfraError` otherwise (the incumbent applied before, so the setup is broken).
    """
    root = Path(tempfile.mkdtemp(prefix="infer-climb-wt-"))
    wt = root / "wt"
    added = False
    try:
        _git(repo, "worktree", "prune")  # drop stale entries left by killed runs
        res = _git(repo, "worktree", "add", "--detach", str(wt), commit)
        if res.returncode != 0:
            raise InfraError(f"git worktree add failed: {res.stderr.strip()}")
        added = True
        if patch.strip():
            text = patch if patch.endswith("\n") else patch + "\n"
            res = _git(wt, "apply", "--whitespace=nowarn", "-", stdin=text)
            if res.returncode != 0:
                error = PatchApplyFailed if candidate else InfraError
                raise error(f"git apply failed: {res.stderr.strip()}")
        yield wt
    finally:
        if added:
            _git(repo, "worktree", "remove", "--force", str(wt))
        shutil.rmtree(root, ignore_errors=True)


def _load_rows(engine: str, split: str, jsonl_path: Path | None) -> list[dict[str, Any]]:
    if jsonl_path is None:
        try:
            from datasets import load_dataset  # optional dependency: pip install infer-climb[datasets]
        except ImportError as exc:
            raise RuntimeError(
                "The `datasets` package is not installed and no local JSONL was given. "
                "Install with `pip install 'infer-climb[datasets]'` or pass jsonl_path=..."
            ) from exc
        return [dict(r) for r in load_dataset("Lossfunk/ISO-Bench", engine, split=split)]
    with Path(jsonl_path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class IsoBenchAdapter(BenchmarkAdapter):
    def __init__(
        self,
        engine: Literal["vllm", "sglang"] = "vllm",
        repo_path: str | Path | None = None,
        jsonl_path: str | Path | None = None,
        split: str = "train",
        limit: int | None = None,
        measure: MeasureFn | None = None,
        exactness_fn: ExactnessFn | None = None,
        memory_fn: MemoryFn | None = None,
        n_pairs: int = 2,
        keep_min: float = 0.005,
    ) -> None:
        self.engine = engine
        self.repo_path = Path(repo_path) if repo_path else None
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self.split = split
        self.limit = limit
        self.measure = measure
        self.exactness_fn = exactness_fn
        self.memory_fn = memory_fn
        self.n_pairs = n_pairs
        self.keep_min = keep_min

    def list_tasks(self) -> list[TaskSpec]:
        rows = _load_rows(self.engine, self.split, self.jsonl_path)
        if self.limit is not None:
            rows = rows[: self.limit]
        tasks = []
        for i, row in enumerate(rows):
            base = _base_commit(row)
            if base is None:
                raise ValueError(
                    f"ISO-Bench row {i} has no base commit (tried {', '.join(_BASE_KEYS + _COMMIT_KEYS)}); "
                    "every evaluation of it would fail"
                )
            tasks.append(
                TaskSpec(
                    task_id=str(_first(row, _ID_KEYS, f"{self.engine}-{i}")),
                    suite="iso_bench",
                    engine=self.engine,
                    description=_description(row),
                    baseline_code="",  # cumulative diff of the incumbent; empty = stock code
                    hardware=_hardware(row.get("hardware")),
                    higher_is_better=_as_bool(row.get("higher_is_better")),
                    metadata={
                        "candidate_format": "diff",
                        "base_commit": base,
                        "repo_path": str(self.repo_path) if self.repo_path else row.get("repo_path"),
                        **{k: row[k] for k in _ISO_FIELDS if row.get(k) is not None},
                        "raw": {k: v for k, v in row.items() if isinstance(v, (str, int, float, bool))},
                    },
                )
            )
        return tasks

    def _failed(self, lint: LintReport, reason: str) -> StepVerdict:
        exactness = ExactnessResult(
            passed=False, max_abs_err=None, rel_err=None, kl_div=None, agreement=None, reason=reason
        )
        return compute_reward(lint, exactness, None)

    def evaluate(self, task: TaskSpec, candidate_code: str, aa_band: float = 0.005) -> StepVerdict:
        lint = lint_patch(candidate_code, task.baseline_code, mode="diff")
        if not lint.passed:
            return self._failed(lint, "skipped: capture lint failed")

        repo = task.metadata.get("repo_path") or self.repo_path
        commit = task.metadata.get("base_commit")
        if not repo or not commit:
            raise ValueError(f"task {task.task_id} needs metadata repo_path and base_commit to evaluate")
        if self.measure is None:
            raise InfraError(
                "IsoBenchAdapter needs a `measure` hook to time workloads (requires GPU); none was provided"
            )

        try:
            with (
                patched_worktree(Path(repo), commit, task.baseline_code, candidate=False) as base_dir,
                patched_worktree(Path(repo), commit, candidate_code) as cand_dir,
            ):
                return self._gate(task, lint, base_dir, cand_dir, aa_band)
        except PatchApplyFailed as exc:
            return self._failed(lint, f"patch did not apply: {exc}")

    def _gate(self, task: TaskSpec, lint: LintReport, base_dir: Path, cand_dir: Path, aa_band: float) -> StepVerdict:
        assert self.measure is not None
        if self.exactness_fn is not None:
            exactness = check_exactness(**self.exactness_fn(base_dir, cand_dir, task))
        else:
            exactness = ExactnessResult(
                passed=False,
                max_abs_err=None,
                rel_err=None,
                kl_div=None,
                agreement=None,
                reason="no exactness_fn configured; refusing to keep an unchecked patch",
            )
        memory = None
        if self.memory_fn is not None:
            stock, cand, transient = self.memory_fn(base_dir, cand_dir, task)
            memory = check_memory_gate(stock, cand, loaded_transient_mib=transient)

        timing = None
        if exactness.passed and (memory is None or memory.passed):
            runs = []
            for _ in range(self.n_pairs):
                for order in ("AB", "BA"):
                    base_m, cand_m = self.measure(base_dir, cand_dir, task, order)
                    runs.append(
                        PairedRun(
                            order=order,  # type: ignore[arg-type]
                            base_metric=base_m,
                            cand_metric=cand_m,
                            higher_is_better=task.higher_is_better,
                        )
                    )
            timing = evaluate_paired_ab(runs, aa_band=aa_band, keep_min=self.keep_min)
        return compute_reward(lint, exactness, timing, memory)
