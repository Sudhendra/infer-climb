"""Harness executors: local subprocess and Modal GPU (``pip install 'infer-climb[modal]'``)."""

from __future__ import annotations

from typing import Any

from infer_climb.executors.local import (
    KernelExecutor,
    LocalKernelExecutor,
    harness_env,
    redact_secrets,
    run_harness_job,
    run_harness_sources,
)

__all__ = [
    "KernelExecutor",
    "LocalKernelExecutor",
    "ModalKernelExecutor",
    "harness_env",
    "redact_secrets",
    "run_harness_job",
    "run_harness_sources",
]


def __getattr__(name: str) -> Any:
    # Lazy: `modal` is an optional dependency and only needed for the Modal executor.
    if name == "ModalKernelExecutor":
        from infer_climb.executors.modal_runner import ModalKernelExecutor

        return ModalKernelExecutor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
