"""Benchmark adapters (mock, ISO-Bench, KernelBench) and the OKC trap suite evaluator."""

from infer_climb.benchmarks.base import BenchmarkAdapter, MockBenchmarkAdapter, TaskSpec
from infer_climb.benchmarks.iso_bench import IsoBenchAdapter
from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter
from infer_climb.benchmarks.trap_eval import (
    TrapCase,
    TrapEvalReport,
    load_trap_suite,
    run_trap_eval,
    score_trap_predictions,
)

__all__ = [
    "TaskSpec",
    "BenchmarkAdapter",
    "MockBenchmarkAdapter",
    "IsoBenchAdapter",
    "KernelBenchAdapter",
    "TrapCase",
    "TrapEvalReport",
    "load_trap_suite",
    "score_trap_predictions",
    "run_trap_eval",
]
