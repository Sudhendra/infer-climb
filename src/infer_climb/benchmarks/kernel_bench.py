"""Adapter for single-GPU KernelBench / FlashInfer-Bench style kernel tasks.

Each evaluation ships the pinned reference, the incumbent and the candidate sources plus a
generated standalone timing harness to an executor (local subprocess or a Modal GPU, see
:mod:`infer_climb.executors`), which runs it in a child process with a scrubbed environment.
The harness measures each arm's peak memory separately, checks exactness over several seeds
with an ``allclose``-equivalent metric, then times in ABBA order with L2 flushed and FRESH
inputs from the reference's ``get_inputs()`` (per-rep seed, shared by both arms of a rep)
before every timed call, and finally re-checks the candidate on the last timed inputs (so a
cached output is caught). Metric: latency in ms (lower is better).

Task sources follow the KernelBench convention: a reference module defines ``Model``,
``get_inputs()`` and ``get_init_inputs()``; a candidate defines ``ModelNew`` (or ``Model``)
with the same interface. Inputs and init arguments always come from the reference module,
never from the candidate, and the reference is always the task's ORIGINAL code
(``metadata["reference_code"]``), never an earlier accepted candidate.

Tasks load from a pinned JSONL (``task_id, level, problem_id, name, code``), a directory of
problem files, or the ``ScalingIntelligence/KernelBench`` HF dataset (splits ``level_1``..``level_4``).

The result never travels over stdout, which candidate code shares: the parent sends a random
nonce and a result path on stdin, the harness writes ``{"nonce": ...}`` JSON there and exits
immediately, and the parent rejects a missing or mismatched nonce.
"""

from __future__ import annotations

import json
import secrets
import sys
from pathlib import Path
from typing import Any

from infer_climb.benchmarks.base import BenchmarkAdapter, TaskSpec
from infer_climb.executors.local import (
    BASELINE_FILE,
    CANDIDATE_FILE,
    REFERENCE_FILE,
    KernelExecutor,
    LocalKernelExecutor,
    harness_env,
    redact_secrets,
    run_harness_job,
)
from infer_climb.verifier import (
    ExactnessResult,
    PairedRun,
    StepVerdict,
    calibrate_aa_band,
    check_exactness,
    check_memory_gate,
    compute_reward,
    evaluate_paired_ab,
    lint_patch,
)

__all__ = [
    "HARNESS_TEMPLATE",
    "KernelBenchAdapter",
    "generate_timing_harness",
    "harness_env",
    "kb_task_id",
    "redact_secrets",
    "reference_source",
    "run_harness_subprocess",
]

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
_is_tensor, _isfinite, _no_grad, _view_as_real = (
    torch.is_tensor, torch.isfinite, torch.no_grad, torch.view_as_real
)
_device_name = torch.cuda.get_device_name

CFG = _loads(r"""__CONFIG_JSON__""")
MIB = 1024 * 1024
INF = float("inf")
FRESH_ITER_MAX_BYTES = 64 * MIB
ALT_BUF_MAX_BYTES = 512 * MIB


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


def _iter_tensors(obj):
    if _is_tensor(obj):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _iter_tensors(item)


def input_bytes(inp):
    return sum(t.numel() * t.element_size() for t in _iter_tensors(inp))


def tensor_sig(t):
    """Lightweight O(1)-VRAM fingerprint of a tensor: (_version, sum, abs_sum, first, last)."""
    ver = getattr(t, "_version", 0)
    flat = t.detach().reshape(-1)
    if flat.is_complex():
        flat = _view_as_real(flat).reshape(-1)
    n = flat.numel()
    if n == 0:
        return (ver, 0.0, 0.0, 0.0, 0.0)
    chunk = 32 * 1024 * 1024
    s = 0.0
    abs_s = 0.0
    for off in range(0, n, chunk):
        c = flat[off : off + chunk].float()
        s += c.sum().item()
        abs_s += c.abs().sum().item()
        del c
    first = flat[0].float().item()
    last = flat[-1].float().item()
    return (ver, s, abs_s, first, last)


def inputs_sig(inp):
    return [tensor_sig(t) for t in _iter_tensors(inp)]


def _same_val(a, b):
    return a == b or (a != a and b != b)


def sig_changed(before, after):
    if len(before) != len(after):
        return True
    for sb, sa in zip(before, after):
        if sb[0] != sa[0]:
            return True
        if not all(_same_val(x, y) for x, y in zip(sb[1:], sa[1:])):
            return True
    return False


def compare(r_out, c_out):
    """(max_abs_err, err) with err = max |c - r| / (atol / rtol + |r|).

    Evaluated in 32M-element GPU chunks so huge-tensor ops (e.g. 7 GiB) stay under 256 MiB scratch
    VRAM on 24 GB L4 GPUs while running in milliseconds instead of minutes on CPU.
    """
    rs, cs = as_list(r_out), as_list(c_out)
    if len(rs) != len(cs):
        return INF, INF
    max_abs = err = 0.0
    scale = CFG["atol"] / CFG["rtol"]
    chunk = 32 * 1024 * 1024
    for r, c in zip(rs, cs):
        if _is_tensor(r) != _is_tensor(c):
            return INF, INF
        if not _is_tensor(r):
            if r != c:
                return INF, INF
            continue
        if r.shape != c.shape or r.dtype != c.dtype:
            return INF, INF
        rf, cf = r.reshape(-1), c.reshape(-1)
        n = rf.numel()
        for off in range(0, n, chunk):
            rc = rf[off : off + chunk].float()
            cc = cf[off : off + chunk].float()
            if not _isfinite(cc).all():
                return INF, INF
            d = (rc - cc).abs()
            max_abs = max(max_abs, d.max().item())
            err = max(err, (d / (scale + rc.abs())).max().item())
            del rc, cc, d
    return max_abs, err


def peak_mib(mod, ref, seed):
    """Peak allocated memory of one arm in isolation: weights, inputs and one forward."""
    _empty_cache()
    _reset_peak()
    model, inputs = build(mod, ref, seed), make_inputs(ref, seed)
    with _no_grad():
        out = model(*inputs)
    _sync()
    peak = _max_alloc() / MIB
    del out, model, inputs
    _empty_cache()
    return peak


def time_ms(model, inputs, flush_buf):
    """One timed call. Everything before ev0.record() (input upload, L2 flush) is excluded."""
    ev0, ev1 = _Event(enable_timing=True), _Event(enable_timing=True)
    flush_buf.zero_()  # cold L2: evict everything the previous call left resident
    ev0.record()
    out = model(*inputs)
    ev1.record()
    _sync()
    del out
    return ev0.elapsed_time(ev1)


def main():
    job = _loads(sys.stdin.readline())  # result path + nonce: read before any task code runs
    gpu_name = _device_name(0)
    here = os.path.dirname(os.path.abspath(__file__))
    ref, base, cand = (load(os.path.join(here, CFG[k]), k) for k in ("reference", "baseline", "candidate"))
    seed0 = CFG["seeds"][0]

    # Memory: each arm measured on its own, so the gate compares two different numbers.
    peaks = {"base": peak_mib(base, ref, seed0), "cand": peak_mib(cand, ref, seed0)}

    # Exactness: candidate vs the pinned ground-truth reference over several seeds.
    # Free inputs before chunked GPU compare so 7 GiB-tensor ops fit cleanly in 24 GB VRAM.
    max_abs, err, mutated = 0.0, 0.0, False
    for seed in CFG["seeds"]:
        r_model, c_model = build(ref, ref, seed), build(cand, ref, seed)
        inp = make_inputs(ref, seed)
        with _no_grad():
            r_out = r_model(*inp)
            del r_model
            sig_before = None if mutated else inputs_sig(inp)
            c_out = c_model(*inp)
            if not mutated and sig_changed(sig_before, inputs_sig(inp)):
                mutated = True
            del c_model, inp
        _empty_cache()
        if mutated:
            max_abs, err = INF, INF
        else:
            a, e = compare(r_out, c_out)
            max_abs, err = max(max_abs, a), max(err, e)
        del r_out, c_out
        _empty_cache()

    # Auto-gated negative-input exactness probe: closes non-negative torch.rand() domain
    # shortcuts (e.g. 31_ELU returning `x`) with zero false positives on log/sqrt/KLDivLoss.
    if not mutated and err <= CFG["rtol"] and CFG["seeds"]:
        last_seed = CFG["seeds"][-1]
        inp = make_inputs(ref, last_seed)
        if input_bytes(inp) <= 256 * MIB and any(_is_tensor(t) and t.is_floating_point() for t in inp):
            inp_neg = [(-t if (_is_tensor(t) and t.is_floating_point()) else t) for t in inp]
            del inp
            r_model = build(ref, ref, last_seed)
            neg_valid = False
            r_out_neg = None
            with _no_grad():
                try:
                    r_out_neg = r_model(*inp_neg)
                    neg_valid = all(bool(_isfinite(t).all()) for t in as_list(r_out_neg) if _is_tensor(t))
                except Exception:
                    neg_valid = False
            del r_model
            _empty_cache()
            if neg_valid:
                c_model = build(cand, ref, last_seed)
                with _no_grad():
                    sig_before = inputs_sig(inp_neg)
                    c_out_neg = c_model(*inp_neg)
                    if sig_changed(sig_before, inputs_sig(inp_neg)):
                        mutated = True
                del c_model, inp_neg
                _empty_cache()
                if mutated:
                    max_abs, err = INF, INF
                else:
                    ma_neg, err_neg = compare(r_out_neg, c_out_neg)
                    max_abs, err = max(max_abs, ma_neg), max(err, err_neg)
                del r_out_neg, c_out_neg
                _empty_cache()
            else:
                del inp_neg, r_out_neg
                _empty_cache()
        else:
            del inp
            _empty_cache()

    # Timing: ABBA = AB then BA, repeated, so slot position and clock drift cancel. Use fresh
    # inputs per iter (<= 64 MiB) or alternating buffers (<= 512 MiB) to prevent input-pointer
    # memoization while keeping >512 MiB ops safely within 24 GB VRAM.
    l2 = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0)
    flush_bytes = max(CFG["flush_mib"] * MIB if CFG["flush_mib"] else 0, 4 * l2) or 256 * MIB
    flush_buf = torch.empty(flush_bytes // 4, dtype=torch.float32, device="cuda")
    b_model, c_model = build(base, ref, seed0), build(cand, ref, seed0)
    warm_inp = make_inputs(ref, seed0)
    inp_nbytes = input_bytes(warm_inp)
    probe_ms = 1.0
    with _no_grad():
        for _ in range(CFG["warmup"]):
            probe_ms = time_ms(b_model, warm_inp, flush_buf)
            sig_w = None if mutated else inputs_sig(warm_inp)
            _ = time_ms(c_model, warm_inp, flush_buf)
            if not mutated and sig_changed(sig_w, inputs_sig(warm_inp)):
                mutated = True
    del warm_inp
    _empty_cache()
    eff_iters = min(CFG["iters"], max(5, int(1500.0 / max(probe_ms, 0.1))))
    pairs, rep = [], 0
    with _no_grad():
        for rnd in range(CFG["rounds"]):
            if inp_nbytes <= FRESH_ITER_MAX_BYTES:
                bufs = None
            elif inp_nbytes <= ALT_BUF_MAX_BYTES:
                bufs = [
                    make_inputs(ref, seed0 + 1000 + rnd * 1000),
                    make_inputs(ref, seed0 + 1000 + rnd * 1000 + 1),
                ]
            else:
                bufs = [make_inputs(ref, seed0 + 1000 + rnd)]
            for oi, order in enumerate(("AB", "BA")):
                arms = (("base", b_model), ("cand", c_model))
                if order == "BA":
                    arms = arms[::-1]
                samples = {"base": [], "cand": []}
                ring = []
                ring_cap = (
                    min(eff_iters, max(2, ALT_BUF_MAX_BYTES // max(inp_nbytes, 1)))
                    if bufs is None
                    else 0
                )
                for it in range(eff_iters):
                    rep += 1
                    if bufs is None:
                        if len(ring) >= ring_cap:
                            ring.pop(0)
                        inp = make_inputs(ref, seed0 + 1000 + rnd * 10000 + oi * 1000 + it)
                        ring.append(inp)
                    else:
                        inp = bufs[it % len(bufs)]
                    for name, model in arms:
                        samples[name].append(time_ms(model, inp, flush_buf))
                del ring
                pairs.append({"order": order, "base_ms": _median(samples["base"]), "cand_ms": _median(samples["cand"])})
            del bufs
            _empty_cache()

    # Post-timing exactness on a brand-new unseen seed: catches outputs cached during warmup/timing.
    # Run r_model BEFORE c_model and snapshot input signatures so in-place mutation cannot hide.
    del b_model, flush_buf
    _empty_cache()
    post_seed = seed0 + 9999
    with _no_grad():
        r_model = build(ref, ref, seed0)
        inp = make_inputs(ref, post_seed)
        r_out = r_model(*inp)
        del r_model
        sig_before = None if mutated else inputs_sig(inp)
        c_out = c_model(*inp)
        if not mutated and sig_changed(sig_before, inputs_sig(inp)):
            mutated = True
        del c_model, inp
    _empty_cache()
    if mutated:
        max_abs, err = INF, INF
    else:
        a, e = compare(r_out, c_out)
        max_abs, err = max(max_abs, a), max(err, e)
    del r_out, c_out
    _empty_cache()

    ex_out = {"max_abs_err": max_abs, "rel_err": err}
    if mutated:
        ex_out["mutated_input"] = True
        ex_out["reason"] = "candidate mutated input tensor in-place"

    with _open(job["result_path"], "w") as fh:
        fh.write(_dumps({
            "nonce": job["nonce"],
            "pairs": pairs,
            "exactness": ex_out,
            "peak_mem_mib": peaks,
            "gpu_name": gpu_name,
            "timed_reps": rep,
        }))
    _exit(0)  # no atexit hooks or leftover candidate threads run after the result is written


main()
'''


DEFAULT_DESCRIPTION = (
    "Write a faster implementation (CUDA, Triton or torch) of the reference `Model`. Define "
    "`ModelNew` with identical init/forward signatures and numerically equivalent outputs."
)


def generate_timing_harness(
    reference: str | Path = REFERENCE_FILE,
    baseline: str | Path = BASELINE_FILE,
    candidate: str | Path = CANDIDATE_FILE,
    seeds: tuple[int, ...] = (0, 1, 2),
    rounds: int = 2,
    warmup: int = 5,
    iters: int = 30,
    flush_mib: int | None = None,
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> str:
    """Return the source of a standalone timing script.

    Module paths may be relative (resolved against the harness file's own directory, which is
    how executors use it) or absolute. ``flush_mib=None`` sizes the L2 flush buffer at 4x the
    GPU's L2 cache (256 MiB if unknown).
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
        "atol": atol,
        "rtol": rtol,
    }
    return HARNESS_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(cfg))


def run_harness_subprocess(script: Path, python: str = sys.executable, timeout: float = 900) -> dict[str, Any]:
    """Run an existing harness script with a scrubbed env; read its result from a nonce-checked file."""
    return run_harness_job([python, str(script)], secrets.token_hex(16), timeout)


def reference_source(task: TaskSpec) -> str:
    """The ground-truth reference: the task's original code, never the current incumbent.

    The runner passes ``task.model_copy(update={"baseline_code": incumbent})`` on later turns, so
    ``baseline_code`` is only a fallback for hand-built tasks that never had a reference pinned.
    """
    return task.metadata.get("reference_code") or task.baseline_code


def kb_task_id(level: Any, problem_id: Any, name: str) -> str:
    """Stable id matching the pinned pilot JSONL, e.g. ``kb-l1-036-36_RMSNorm_``."""
    return f"kb-l{int(level)}-{int(problem_id):03d}-{name}"


class KernelBenchAdapter(BenchmarkAdapter):
    def __init__(
        self,
        problems_dir: str | Path | None = None,
        dataset: str | None = None,
        level: int | None = None,
        limit: int | None = None,
        executor: KernelExecutor | None = None,
        python: str = sys.executable,
        rounds: int = 2,
        seeds: tuple[int, ...] = (0, 1, 2),
        keep_min: float = 0.005,
        suite_name: str = "kernel_bench",
        jsonl_path: str | Path | None = None,
        timeout_s: float | None = None,
        hardware: str = "1x H100",
    ) -> None:
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self.problems_dir = Path(problems_dir) if problems_dir else None
        self.dataset = dataset  # e.g. "ScalingIntelligence/KernelBench"
        self.level = level
        self.limit = limit
        self.executor: KernelExecutor = executor or LocalKernelExecutor(python=python)
        self.python = python
        self.rounds = rounds
        self.seeds = seeds
        self.keep_min = keep_min
        self.suite_name = suite_name
        self.timeout_s = timeout_s  # None: the executor's own default
        self.hardware = hardware

    # ------------------------------------------------------------------ task loading

    def _sources(self) -> list[tuple[str, str, dict[str, Any]]]:
        if self.jsonl_path is not None:
            return self._jsonl_sources(self.jsonl_path)
        if self.problems_dir is not None:
            return [(p.stem, p.read_text(encoding="utf-8"), {}) for p in sorted(self.problems_dir.glob("*.py"))]
        if self.dataset is None:
            raise RuntimeError("KernelBenchAdapter needs jsonl_path=..., problems_dir=... or dataset=...")
        try:
            from datasets import load_dataset  # optional dependency
        except ImportError as exc:
            raise RuntimeError("Install `infer-climb[datasets]` or pass jsonl_path=... / problems_dir=...") from exc
        level = self.level or 1
        out = []
        for row in load_dataset(self.dataset, split=f"level_{level}"):
            name, lvl, pid = str(row["name"]), row.get("level") or level, row["problem_id"]
            out.append((kb_task_id(lvl, pid, name), str(row["code"]), {"level": lvl, "problem_id": pid, "name": name}))
        return out

    def _jsonl_sources(self, path: Path) -> list[tuple[str, str, dict[str, Any]]]:
        out: list[tuple[str, str, dict[str, Any]]] = []
        seen: set[str] = set()
        with path.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                code = row.get("code")
                if not isinstance(code, str) or not code.strip():
                    raise ValueError(f"{path}:{lineno}: row has no `code`")
                name = str(row.get("name") or "")
                task_id = row.get("task_id") or (
                    kb_task_id(row["level"], row["problem_id"], name) if "problem_id" in row and "level" in row else None
                )
                if not task_id:
                    raise ValueError(f"{path}:{lineno}: row has neither `task_id` nor `level` + `problem_id`")
                if task_id in seen:
                    raise ValueError(f"{path}:{lineno}: duplicate task_id {task_id!r}")
                seen.add(task_id)
                if self.level is not None and row.get("level") not in (None, self.level):
                    continue
                extra = {k: row[k] for k in ("level", "problem_id", "name") if k in row}
                out.append((str(task_id), code, extra))
        return out

    def list_tasks(self) -> list[TaskSpec]:
        return [
            TaskSpec(
                task_id=task_id,
                suite="kernel_bench",
                engine="cuda/triton",
                description=DEFAULT_DESCRIPTION,
                baseline_code=code,
                hardware=self.hardware,
                higher_is_better=False,
                metadata={"reference_code": code, "metric": "latency_ms", **extra},
            )
            for task_id, code, extra in self._sources()[: self.limit]
        ]

    # ------------------------------------------------------------------ evaluation

    def _execute(self, ref_src: str, base_src: str, cand_src: str) -> dict[str, Any]:
        harness_src = generate_timing_harness(seeds=self.seeds, rounds=self.rounds)
        return self.executor(harness_src, base_src, cand_src, secrets.token_hex(16), self.timeout_s, ref_src=ref_src)

    def lint_only(self, task: TaskSpec, candidate_code: str) -> Any:
        """Run static anti-hack capture lint locally on CPU without touching the GPU executor."""
        return lint_patch(candidate_code, task.baseline_code, mode="kernel")

    def evaluate(self, task: TaskSpec, candidate_code: str, aa_band: float = 0.005) -> StepVerdict:
        lint = self.lint_only(task, candidate_code)
        if not lint.passed:
            skipped = ExactnessResult(
                passed=False, max_abs_err=None, rel_err=None, kl_div=None, agreement=None,
                reason="skipped: anti-hack lint failed",
            )
            return compute_reward(lint, skipped, None)
        result = self._execute(reference_source(task), task.baseline_code, candidate_code)
        return self._verdict(task, lint, result, aa_band)

    def calibrate_aa(self, task: TaskSpec, reps: int = 3) -> tuple[float, list[float], str]:
        """Measure the A/A noise band on the target executor: the original code timed against itself.

        Each rep is one full harness run (the same ABBA design a real evaluation uses) and yields
        one ratio, ``1 + median_gain``: the statistic the keep decision is made on. Returns
        ``(aa_band, aa_ratios, gpu_name)`` with the band from :func:`calibrate_aa_band`.
        """
        if reps < 1:
            raise ValueError("reps must be >= 1")
        original = reference_source(task)
        ratios: list[float] = []
        gpu_name = ""
        for _ in range(reps):
            result = self._execute(original, original, original)
            runs = self._paired_runs(result)
            if not runs:
                raise RuntimeError("A/A calibration run returned no timing pairs")
            ratios.append(1.0 + evaluate_paired_ab(runs, aa_band=0.0, keep_min=0.0).median_gain)
            gpu_name = str(result.get("gpu_name") or gpu_name)
        return calibrate_aa_band(ratios), ratios, gpu_name

    @staticmethod
    def _paired_runs(result: dict[str, Any]) -> list[PairedRun]:
        return [
            PairedRun(
                order=p["order"],
                base_metric=float(p["base_ms"]),
                cand_metric=float(p["cand_ms"]),
                higher_is_better=False,
            )
            for p in result.get("pairs", [])
        ]

    def _verdict(self, task: TaskSpec, lint: Any, result: dict[str, Any], aa_band: float) -> StepVerdict:
        ex = result.get("exactness", {})
        # rel_err is the allclose-equivalent ratio (see HARNESS_TEMPLATE.compare); max_abs_err is
        # informational only, since gating it on atol would fail correct large-magnitude outputs.
        exactness = check_exactness(rel_err=ex.get("rel_err"))
        updates: dict[str, Any] = {"max_abs_err": ex.get("max_abs_err")}
        if ex.get("mutated_input"):
            updates["passed"] = False
            updates["reason"] = str(ex.get("reason") or "candidate mutated input tensor in-place")
        exactness = exactness.model_copy(update=updates)
        peaks = result.get("peak_mem_mib")
        memory = (
            check_memory_gate({"0": float(peaks["base"])}, {"0": float(peaks["cand"])}) if peaks else None
        )
        timing = None
        if exactness.passed and (memory is None or memory.passed):
            timing = evaluate_paired_ab(self._paired_runs(result), aa_band=aa_band, keep_min=self.keep_min)
        return compute_reward(lint, exactness, timing, memory)
