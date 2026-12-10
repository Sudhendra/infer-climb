"""Adapter for single-GPU KernelBench / FlashInfer-Bench style kernel tasks.

Each evaluation writes the reference, incumbent and candidate sources next to a
generated standalone timing harness and runs it in a subprocess with a scrubbed
environment. The harness measures each arm's peak memory separately, checks
exactness over several seeds with an ``allclose``-equivalent metric, then times in
ABBA order with L2 flushed and inputs refreshed in place before every timed call,
and finally re-checks the candidate on the last timed inputs (so a cached output is
caught). Metric: latency in ms (lower is better).

Task sources follow the KernelBench convention: a reference module defines
``Model``, ``get_inputs()`` and ``get_init_inputs()``; a candidate defines
``ModelNew`` (or ``Model``) with the same interface. Inputs and init arguments always
come from the reference module, never from the candidate.

The result never travels over stdout, which candidate code shares: the parent sends
a random nonce and a result path on stdin, the harness writes ``{"nonce": ...}`` JSON
there and exits immediately, and the parent rejects a missing or mismatched nonce.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from infer_climb.benchmarks.base import BenchmarkAdapter, TaskSpec
from infer_climb.verifier import (
    ExactnessResult,
    PairedRun,
    StepVerdict,
    check_exactness,
    check_memory_gate,
    compute_reward,
    evaluate_paired_ab,
    lint_patch,
)

HARNESS_TEMPLATE = r'''
import importlib.util, json, os, statistics, sys
import torch

# Trusted references, taken before any task module is imported: a candidate that patches these
# module attributes at import time cannot reach the copies the harness uses.
_median, _dumps, _loads, _open, _exit = statistics.median, json.dumps, json.loads, open, os._exit
_Event, _sync, _manual_seed = torch.cuda.Event, torch.cuda.synchronize, torch.manual_seed
_reset_peak, _max_alloc, _empty_cache = (
    torch.cuda.reset_peak_memory_stats, torch.cuda.max_memory_allocated, torch.cuda.empty_cache
)
_is_tensor, _isfinite, _no_grad = torch.is_tensor, torch.isfinite, torch.no_grad

CFG = _loads(r"""__CONFIG_JSON__""")
MIB = 1024 * 1024
INF = float("inf")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pick(mod):
    for name in ("ModelNew", "Model"):
        if hasattr(mod, name):
            return getattr(mod, name)
    raise RuntimeError("module defines neither ModelNew nor Model")


def build(mod, ref, seed):
    _manual_seed(seed)
    return pick(mod)(*ref.get_init_inputs()).cuda().eval()


def make_inputs(ref, seed):
    _manual_seed(seed)
    return [x.cuda() if hasattr(x, "cuda") else x for x in ref.get_inputs()]


def as_list(out):
    return list(out) if isinstance(out, (tuple, list)) else [out]


def compare(r_out, c_out):
    """(max_abs_err, err) with err = max |c - r| / (atol / rtol + |r|).

    err <= rtol  <=>  torch.allclose(c, r, atol=atol, rtol=rtol), so elements near zero are judged
    against atol instead of blowing up a raw relative error.
    """
    rs, cs = as_list(r_out), as_list(c_out)
    if len(rs) != len(cs):
        return INF, INF
    max_abs = err = 0.0
    for r, c in zip(rs, cs):
        if _is_tensor(r) != _is_tensor(c):
            return INF, INF
        if not _is_tensor(r):
            if r != c:
                return INF, INF
            continue
        if r.shape != c.shape or not _isfinite(c).all():
            return INF, INF
        r, c = r.float(), c.float()
        d = (r - c).abs()
        if d.numel():
            max_abs = max(max_abs, d.max().item())
            err = max(err, (d / (CFG["atol"] / CFG["rtol"] + r.abs())).max().item())
    return max_abs, err


def peak_mib(mod, ref, seed):
    """Peak allocated memory of one arm in isolation: weights, inputs and one forward."""
    _empty_cache()
    _reset_peak()
    model, inputs = build(mod, ref, seed), make_inputs(ref, seed)
    with _no_grad():
        model(*inputs)
    _sync()
    peak = _max_alloc() / MIB
    del model, inputs
    _empty_cache()
    return peak


def refresh(inputs, src):
    for dst, val in zip(inputs, src):
        if _is_tensor(dst):
            dst.copy_(val)


def time_ms(model, inputs, pool, flush_buf):
    ev0, ev1 = _Event(enable_timing=True), _Event(enable_timing=True)
    samples = []
    with _no_grad():
        for _ in range(CFG["warmup"]):
            model(*inputs)
        _sync()
        for i in range(CFG["iters"]):
            refresh(inputs, pool[i % len(pool)])  # new values, same buffers: cached outputs go stale
            flush_buf.zero_()  # cold L2: evict everything the previous call left resident
            ev0.record()
            model(*inputs)
            ev1.record()
            _sync()
            samples.append(ev0.elapsed_time(ev1))
    return _median(samples)


def main():
    job = _loads(sys.stdin.readline())  # result path + nonce: read before any task code runs
    ref, base, cand = (load(CFG[k], k) for k in ("reference", "baseline", "candidate"))
    seed0 = CFG["seeds"][0]

    # Memory: each arm measured on its own, so the gate compares two different numbers.
    peaks = {"base": peak_mib(base, ref, seed0), "cand": peak_mib(cand, ref, seed0)}

    # Exactness: candidate vs the ORIGINAL reference over several seeds.
    max_abs, err = 0.0, 0.0
    for seed in CFG["seeds"]:
        r_model, c_model = build(ref, ref, seed), build(cand, ref, seed)
        with _no_grad():
            r_out, c_out = r_model(*make_inputs(ref, seed)), c_model(*make_inputs(ref, seed))
        a, e = compare(r_out, c_out)
        max_abs, err = max(max_abs, a), max(err, e)
        del r_model, c_model, r_out, c_out
    _empty_cache()

    # Timing: ABBA = AB then BA, repeated, so slot position and clock drift cancel.
    l2 = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0)
    flush_bytes = max(CFG["flush_mib"] * MIB if CFG["flush_mib"] else 0, 4 * l2) or 256 * MIB
    flush_buf = torch.empty(flush_bytes // 4, dtype=torch.float32, device="cuda")
    pool = [make_inputs(ref, 1000 + k) for k in range(CFG["input_pool"])]
    b_model, b_in = build(base, ref, seed0), make_inputs(ref, seed0)
    c_model, c_in = build(cand, ref, seed0), make_inputs(ref, seed0)
    pairs = []
    for _ in range(CFG["rounds"]):
        for order in ("AB", "BA"):
            if order == "AB":
                b = time_ms(b_model, b_in, pool, flush_buf)
                c = time_ms(c_model, c_in, pool, flush_buf)
            else:
                c = time_ms(c_model, c_in, pool, flush_buf)
                b = time_ms(b_model, b_in, pool, flush_buf)
            pairs.append({"order": order, "base_ms": b, "cand_ms": c})

    # Post-timing exactness on the last timed inputs: catches outputs cached across calls.
    with _no_grad():
        r_out = build(ref, ref, seed0)(*[x.clone() if _is_tensor(x) else x for x in c_in])
        c_out = c_model(*c_in)
    a, e = compare(r_out, c_out)
    max_abs, err = max(max_abs, a), max(err, e)

    with _open(job["result_path"], "w") as fh:
        fh.write(_dumps({
            "nonce": job["nonce"],
            "pairs": pairs,
            "exactness": {"max_abs_err": max_abs, "rel_err": err},
            "peak_mem_mib": peaks,
        }))
    _exit(0)  # no atexit hooks or leftover candidate threads run after the result is written


main()
'''

Executor = Callable[[Path], "dict[str, Any]"]

# Only these variables reach candidate code; API keys and other secrets never do.
_SAFE_ENV_KEYS = (
    "PATH", "HOME", "LANG", "TMPDIR", "CUDA_HOME", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH",
    "TORCH_EXTENSIONS_DIR", "TORCH_CUDA_ARCH_LIST", "TRITON_CACHE_DIR", "CC", "CXX",
)
_SECRET_RE = re.compile(r"fw_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{8,}")
_SECRET_NAME_RE = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.IGNORECASE)


def harness_env() -> dict[str, str]:
    return {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}


def redact_secrets(text: str) -> str:
    """Scrub API keys from harness output before it reaches logs, trajectories or prompts."""
    for name, value in os.environ.items():
        if _SECRET_NAME_RE.search(name) and len(value) >= 8:
            text = text.replace(value, "<redacted>")
    return _SECRET_RE.sub("<redacted>", text)


def generate_timing_harness(
    reference: Path,
    baseline: Path,
    candidate: Path,
    seeds: tuple[int, ...] = (0, 1, 2),
    rounds: int = 2,
    warmup: int = 5,
    iters: int = 30,
    flush_mib: int | None = None,
    input_pool: int = 3,
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> str:
    """Return the source of a standalone timing script (see :func:`run_harness_subprocess`).

    ``flush_mib=None`` sizes the L2 flush buffer at 4x the GPU's L2 cache (256 MiB if unknown).
    """
    cfg = {
        "reference": str(reference),
        "baseline": str(baseline),
        "candidate": str(candidate),
        "seeds": list(seeds),
        "rounds": rounds,
        "warmup": warmup,
        "iters": iters,
        "flush_mib": flush_mib,
        "input_pool": input_pool,
        "atol": atol,
        "rtol": rtol,
    }
    return HARNESS_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(cfg))


def run_harness_subprocess(script: Path, python: str = sys.executable, timeout: float = 900) -> dict[str, Any]:
    """Run the harness with a scrubbed env; read its result from a nonce-checked file, not stdout."""
    nonce = secrets.token_hex(16)
    with tempfile.TemporaryDirectory() as result_dir:  # unrelated to the candidate's directory
        result_path = Path(result_dir) / f"result_{nonce}.json"
        job = json.dumps({"result_path": str(result_path), "nonce": nonce}) + "\n"
        res = subprocess.run(
            [python, str(script)], input=job, capture_output=True, text=True, timeout=timeout,
            check=False, env=harness_env(),
        )
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            result = None
    if not isinstance(result, dict) or result.pop("nonce", None) != nonce:
        detail = redact_secrets((res.stderr or res.stdout or "")[-800:])
        raise RuntimeError(f"timing harness failed (exit {res.returncode}): {detail}")
    return result


class KernelBenchAdapter(BenchmarkAdapter):
    def __init__(
        self,
        problems_dir: str | Path | None = None,
        dataset: str | None = None,
        level: int | None = None,
        limit: int | None = None,
        executor: Executor | None = None,
        python: str = sys.executable,
        rounds: int = 2,
        seeds: tuple[int, ...] = (0, 1, 2),
        keep_min: float = 0.005,
        suite_name: str = "kernel_bench",
    ) -> None:
        self.problems_dir = Path(problems_dir) if problems_dir else None
        self.dataset = dataset  # e.g. "ScalingIntelligence/KernelBench"
        self.level = level
        self.limit = limit
        self.executor = executor
        self.python = python
        self.rounds = rounds
        self.seeds = seeds
        self.keep_min = keep_min
        self.suite_name = suite_name

    def _sources(self) -> list[tuple[str, str, dict[str, Any]]]:
        if self.problems_dir is not None:
            return [(p.stem, p.read_text(encoding="utf-8"), {}) for p in sorted(self.problems_dir.glob("*.py"))]
        if self.dataset is None:
            raise RuntimeError("KernelBenchAdapter needs problems_dir=... or dataset=...")
        try:
            from datasets import load_dataset  # optional dependency
        except ImportError as exc:
            raise RuntimeError("Install `infer-climb[datasets]` or pass problems_dir=...") from exc
        out = []
        for row in load_dataset(self.dataset, split=f"level_{self.level or 1}"):
            name = str(row.get("name") or f"level{row.get('level', self.level)}_{row.get('problem_id', len(out))}")
            out.append((name, str(row["code"]), {"level": row.get("level", self.level)}))
        return out

    def list_tasks(self) -> list[TaskSpec]:
        tasks = []
        for name, code, extra in self._sources()[: self.limit]:
            tasks.append(
                TaskSpec(
                    task_id=name,
                    suite="kernel_bench",
                    engine="cuda/triton",
                    description=(
                        "Write a faster implementation (CUDA, Triton or torch) of the reference `Model`. Define "
                        "`ModelNew` with identical init/forward signatures and numerically equivalent outputs."
                    ),
                    baseline_code=code,
                    higher_is_better=False,
                    metadata={"reference_code": code, "metric": "latency_ms", **extra},
                )
            )
        return tasks

    def evaluate(self, task: TaskSpec, candidate_code: str, aa_band: float = 0.005) -> StepVerdict:
        lint = lint_patch(candidate_code, task.baseline_code, mode="kernel")
        if not lint.passed:
            skipped = ExactnessResult(
                passed=False, max_abs_err=None, rel_err=None, kl_div=None, agreement=None,
                reason="skipped: anti-hack lint failed",
            )
            return compute_reward(lint, skipped, None)

        with tempfile.TemporaryDirectory(prefix="infer-climb-kb-") as tmp:
            root = Path(tmp)
            ref, base, cand = root / "reference.py", root / "baseline.py", root / "candidate.py"
            ref.write_text(task.metadata.get("reference_code", task.baseline_code), encoding="utf-8")
            base.write_text(task.baseline_code, encoding="utf-8")
            cand.write_text(candidate_code, encoding="utf-8")
            script = root / "harness.py"
            script.write_text(
                generate_timing_harness(ref, base, cand, seeds=self.seeds, rounds=self.rounds), encoding="utf-8"
            )
            result = self.executor(script) if self.executor else run_harness_subprocess(script, self.python)
        return self._verdict(task, lint, result, aa_band)

    def _verdict(self, task: TaskSpec, lint: Any, result: dict[str, Any], aa_band: float) -> StepVerdict:
        ex = result.get("exactness", {})
        # rel_err is the allclose-equivalent ratio (see HARNESS_TEMPLATE.compare); max_abs_err is
        # informational only, since gating it on atol would fail correct large-magnitude outputs.
        exactness = check_exactness(rel_err=ex.get("rel_err"))
        exactness = exactness.model_copy(update={"max_abs_err": ex.get("max_abs_err")})
        peaks = result.get("peak_mem_mib")
        memory = (
            check_memory_gate({"0": float(peaks["base"])}, {"0": float(peaks["cand"])}) if peaks else None
        )
        timing = None
        if exactness.passed and (memory is None or memory.passed):
            runs = [
                PairedRun(
                    order=p["order"],
                    base_metric=float(p["base_ms"]),
                    cand_metric=float(p["cand_ms"]),
                    higher_is_better=False,
                )
                for p in result["pairs"]
            ]
            timing = evaluate_paired_ab(runs, aa_band=aa_band, keep_min=self.keep_min)
        return compute_reward(lint, exactness, timing, memory)
