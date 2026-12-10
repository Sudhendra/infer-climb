"""Benchmark adapters (mock, ISO-Bench, KernelBench) and the OKC trap suite evaluator."""

from infer_climb.benchmarks.base import BenchmarkAdapter, MockBenchmarkAdapter, TaskSpec
from infer_climb.benchmarks.iso_bench import InfraError, IsoBenchAdapter
from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter
from infer_climb.benchmarks.trap_eval import (
    CLEAN_EXCLUDE_PROJECTS,
    TRAP_ARMS,
    ArmComparison,
    TrapCase,
    TrapEvalReport,
    compare_arms,
    load_trap_suite,
    run_trap_eval,
    score_trap_predictions,
)

__all__ = [
    "TaskSpec",
    "BenchmarkAdapter",
    "MockBenchmarkAdapter",
    "IsoBenchAdapter",
    "InfraError",
    "KernelBenchAdapter",
    "TrapCase",
    "TrapEvalReport",
    "load_trap_suite",
    "score_trap_predictions",
    "run_trap_eval",
    "compare_arms",
    "ArmComparison",
    "TRAP_ARMS",
    "CLEAN_EXCLUDE_PROJECTS",
]
