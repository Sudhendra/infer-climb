"""Adapter for single-GPU KernelBench / FlashInfer-Bench style kernel tasks.

Each evaluation writes the reference, incumbent and candidate sources next to a
generated standalone timing harness and runs it in a subprocess. The harness
flushes L2 before every timed call, times in ABBA order, and checks exactness over
several seeds. Metric: latency in ms (lower is better).

Task sources follow the KernelBench convention: a reference module defines
``Model``, ``get_inputs()`` and ``get_init_inputs()``; a candidate defines
``ModelNew`` (or ``Model``) with the same interface.
"""

from __future__ import annotations

import json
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
import importlib.util, json, statistics, sys
import torch

CFG = json.loads(r"""__CONFIG_JSON__""")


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


def build(mod, seed):
    torch.manual_seed(seed)
    model = pick(mod)(*mod.get_init_inputs()).cuda().eval()
    torch.manual_seed(seed)
    inputs = [x.cuda() if hasattr(x, "cuda") else x for x in mod.get_inputs()]
    return model, inputs


def time_ms(model, inputs, flush_buf):
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = []
    with torch.no_grad():
        for _ in range(CFG["warmup"]):
            model(*inputs)
        torch.cuda.synchronize()
        for _ in range(CFG["iters"]):
            flush_buf.zero_()  # cold L2: evict everything the previous call left resident
            ev0.record()
            model(*inputs)
            ev1.record()
            torch.cuda.synchronize()
            samples.append(ev0.elapsed_time(ev1))
    return statistics.median(samples)


def main():
    ref, base, cand = (load(CFG[k], k) for k in ("reference", "baseline", "candidate"))
    flush_buf = torch.empty(CFG["flush_mib"] * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")

    # Exactness: candidate vs the ORIGINAL reference over several seeds.
    max_abs, max_rel = 0.0, 0.0
    for seed in CFG["seeds"]:
        r_model, r_in = build(ref, seed)
        c_model, c_in = build(cand, seed)
        with torch.no_grad():
            r_out, c_out = r_model(*r_in), c_model(*c_in)
        if r_out.shape != c_out.shape or not torch.isfinite(c_out).all():
            max_abs, max_rel = float("inf"), float("inf")
            break
        diff = (r_out.float() - c_out.float()).abs()
        max_abs = max(max_abs, diff.max().item())
        max_rel = max(max_rel, (diff / r_out.float().abs().clamp_min(1e-6)).max().item())

    # Timing: ABBA = AB then BA, repeated, so slot position and clock drift cancel.
    b_model, b_in = build(base, CFG["seeds"][0])
    c_model, c_in = build(cand, CFG["seeds"][0])
    pairs = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(CFG["rounds"]):
        for order in ("AB", "BA"):
            if order == "AB":
                b = time_ms(b_model, b_in, flush_buf)
                c = time_ms(c_model, c_in, flush_buf)
            else:
                c = time_ms(c_model, c_in, flush_buf)
                b = time_ms(b_model, b_in, flush_buf)
            pairs.append({"order": order, "base_ms": b, "cand_ms": c})
    peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print("INFER_CLIMB_RESULT " + json.dumps({
        "pairs": pairs,
        "exactness": {"max_abs_err": max_abs, "rel_err": max_rel},
        "peak_mem_mib": {"cand": peak, "base": peak},
    }))


main()
'''

Executor = Callable[[Path], "dict[str, Any]"]


def generate_timing_harness(
    reference: Path,
    baseline: Path,
    candidate: Path,
    seeds: tuple[int, ...] = (0, 1, 2),
    rounds: int = 2,
    warmup: int = 5,
    iters: int = 30,
    flush_mib: int = 256,
) -> str:
    """Return the source of a standalone script that prints one ``INFER_CLIMB_RESULT {json}`` line."""
    cfg = {
        "reference": str(reference),
        "baseline": str(baseline),
        "candidate": str(candidate),
        "seeds": list(seeds),
        "rounds": rounds,
        "warmup": warmup,
        "iters": iters,
        "flush_mib": flush_mib,
    }
    return HARNESS_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(cfg))


def run_harness_subprocess(script: Path, python: str = sys.executable, timeout: float = 900) -> dict[str, Any]:
    res = subprocess.run([python, str(script)], capture_output=True, text=True, timeout=timeout, check=False)
    for line in res.stdout.splitlines():
        if line.startswith("INFER_CLIMB_RESULT "):
            return json.loads(line.removeprefix("INFER_CLIMB_RESULT "))
    raise RuntimeError(f"timing harness failed (exit {res.returncode}): {(res.stderr or res.stdout)[-800:]}")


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
        exactness = check_exactness(max_abs_err=ex.get("max_abs_err"), rel_err=ex.get("rel_err"))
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
