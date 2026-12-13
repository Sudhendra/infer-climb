"""Run a generated timing harness in a scrubbed child process.

Standard library only: this module is also imported inside the Modal container, which runs
the exact same :func:`run_harness_sources` on the GPU host.

Protocol: the harness, reference, incumbent and candidate sources are written into a fresh
temporary directory; the parent sends ``{"result_path", "nonce"}`` on stdin (read by the
harness before any task code is imported); the harness writes ``{"nonce": ..., ...}`` JSON to
the result path, which lives in a *different* temporary directory; the parent rejects a
missing or mismatched nonce. Results never travel over stdout, which candidate code shares.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

REFERENCE_FILE = "ref.py"
BASELINE_FILE = "base.py"
CANDIDATE_FILE = "cand.py"
HARNESS_FILE = "harness.py"

# Only these variables reach candidate code; API keys and other secrets never do.
SAFE_ENV_KEYS = (
    "PATH", "HOME", "LANG", "TMPDIR", "CUDA_HOME", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH",
    "TORCH_EXTENSIONS_DIR", "TORCH_CUDA_ARCH_LIST", "TRITON_CACHE_DIR", "CC", "CXX",
)
_SECRET_RE = re.compile(r"fw_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{8,}")
_SECRET_NAME_RE = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.IGNORECASE)
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


class KernelExecutor(Protocol):
    """Runs one harness evaluation and returns its nonce-checked result dict (nonce removed).

    ``ref_src`` is the pinned ground-truth reference; ``base_src`` is the incumbent being beaten.
    """

    def __call__(
        self,
        harness_src: str,
        base_src: str,
        cand_src: str,
        nonce: str,
        timeout_s: float | None = None,
        *,
        ref_src: str,
    ) -> dict[str, Any]: ...


def harness_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    environ = os.environ if environ is None else environ
    return {k: environ[k] for k in SAFE_ENV_KEYS if k in environ}


def redact_secrets(text: str) -> str:
    """Scrub API keys from harness output before it reaches logs, trajectories or prompts."""
    for name, value in os.environ.items():
        if _SECRET_NAME_RE.search(name) and len(value) >= 8:
            text = text.replace(value, "<redacted>")
    return _SECRET_RE.sub("<redacted>", text)


def run_harness_job(
    argv: Sequence[str],
    nonce: str,
    timeout_s: float,
    *,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    keep_nonce: bool = False,
) -> dict[str, Any]:
    """Run ``argv`` with ``env`` (scrubbed by default); return its nonce-checked result file."""
    if not nonce:
        raise ValueError("nonce must be non-empty")
    with tempfile.TemporaryDirectory(prefix="infer-climb-res-") as result_dir:  # not the candidate's dir
        result_path = Path(result_dir) / f"result_{nonce}.json"
        job = json.dumps({"result_path": str(result_path), "nonce": nonce}) + "\n"
        try:
            res = subprocess.run(
                list(argv), cwd=cwd, input=job, capture_output=True, text=True, timeout=timeout_s,
                check=False, env=dict(harness_env() if env is None else env),
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"timing harness timed out after {timeout_s:g}s") from None
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            result = None
    if not isinstance(result, dict) or result.get("nonce") != nonce:
        raw_out = res.stderr if (res.stderr or "").strip() else (res.stdout or "")
        raw = _ANSI_RE.sub("", raw_out)
        non_empty = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        # Skip pure caret/pointer lines (e.g. "^", "^^^^^", "~~~") common in Triton CompilationError / SyntaxError.
        meaningful = [ln for ln in non_empty if not re.fullmatch(r"[\^\~\-\|\s]+", ln)]
        exc_line = ""
        for ln in reversed(meaningful):
            if re.search(r"(?:Error|Exception|Warning|Assertion|Timeout|Fault)\b", ln):
                exc_line = ln
                break
        if not exc_line and meaningful:
            exc_line = meaningful[-1]
        if exc_line:
            detail = f"{exc_line} | tail: {raw[-600:]}"
        else:
            detail = raw[-800:]
        detail = redact_secrets(detail)
        raise RuntimeError(f"timing harness failed (exit {res.returncode}): {detail}")
    if not keep_nonce:
        del result["nonce"]
    return result


def run_harness_sources(
    harness_src: str,
    base_src: str,
    cand_src: str,
    nonce: str,
    timeout_s: float,
    *,
    ref_src: str,
    python: str = sys.executable,
    env: Mapping[str, str] | None = None,
    keep_nonce: bool = False,
) -> dict[str, Any]:
    """Write the four sources into a fresh temp dir and run the harness there."""
    with tempfile.TemporaryDirectory(prefix="infer-climb-kb-") as work:
        root = Path(work)
        for name, src in (
            (REFERENCE_FILE, ref_src),
            (BASELINE_FILE, base_src),
            (CANDIDATE_FILE, cand_src),
            (HARNESS_FILE, harness_src),
        ):
            (root / name).write_text(src, encoding="utf-8")
        return run_harness_job(
            [python, HARNESS_FILE], nonce, timeout_s, cwd=root, env=env, keep_nonce=keep_nonce
        )


class LocalKernelExecutor:
    """Runs the harness on this machine's GPU. A context manager only for parity with Modal."""

    def __init__(self, python: str = sys.executable, timeout_s: float = 900.0) -> None:
        self.python = python
        self.timeout_s = timeout_s
        self.gpu: str | None = None  # whatever this host has; the harness reports gpu_name

    def __enter__(self) -> LocalKernelExecutor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def __call__(
        self,
        harness_src: str,
        base_src: str,
        cand_src: str,
        nonce: str,
        timeout_s: float | None = None,
        *,
        ref_src: str,
    ) -> dict[str, Any]:
        return run_harness_sources(
            harness_src, base_src, cand_src, nonce, timeout_s or self.timeout_s,
            ref_src=ref_src, python=self.python,
        )
