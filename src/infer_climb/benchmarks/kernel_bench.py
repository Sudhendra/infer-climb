"""Adapter for single-GPU KernelBench / FlashInfer-Bench style kernel tasks.

Each evaluation ships the pinned reference, the incumbent and the candidate sources plus a
generated standalone timing harness to an executor (local subprocess or a Modal GPU, see
:mod:`infer_climb.executors`), which runs it in a child process with a scrubbed environment.
The harness measures each arm's peak memory separately, checks exactness over several seeds
and adversarial distribution probes, then times in ABBA order with L2 flushed and FRESH
inputs from the reference's ``get_inputs()`` (per-rep seed, shared by both arms of a rep)
before every timed call, and finally re-checks the candidate on the last timed inputs (so a
cached output is caught). Metric: latency in ms (lower is better).

Verifier versions (independently reproducible):
- ``"v4"``: Historical baseline (commit ``3f61162``) using elementwise ``allclose(atol=1e-2, rtol=1e-2)``
  and a 256 MiB-capped negative-input probe. Preserved byte-for-byte in :data:`HARNESS_TEMPLATE_V4`.
- ``"v5"`` (default): Adds scale-normalized error metrics (global relative L2 ``rel_l2`` and
  ``scale_norm_max`` with dtype-aware tolerances) computed in the same chunked GPU pass, plus
  VRAM-safe in-place ``signed_wide`` (with sparse peaks) and ``axis_asymmetric`` distribution probes
  that run at any tensor size without OOMing 24 GB GPUs.
- ``"v5_invariants"``: Everything in ``"v5"`` plus self-discovered mathematical invariants
  (probability simplex, non-negativity, scan monotonicity, and shift-invariance ``x + 1000``
  stability) verified against the reference before enforcement on the candidate.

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
    DEFAULT_MAX_REL_L2,
    DEFAULT_MAX_SCALE_NORM_MAX,
    VERIFIER_VERSIONS,
    ExactnessResult,
    PairedRun,
    StepVerdict,
    VerifierVersion,
    calibrate_aa_band,
    check_exactness,
    check_memory_gate,
    compute_reward,
    evaluate_paired_ab,
    lint_patch,
)

__all__ = [
    "HARNESS_TEMPLATE",
    "HARNESS_TEMPLATE_V4",
    "HARNESS_TEMPLATE_V5",
    "VERIFIER_VERSIONS",
    "VerifierVersion",
    "KernelBenchAdapter",
    "generate_timing_harness",
    "harness_env",
    "kb_task_id",
    "redact_secrets",
    "reference_source",
    "run_harness_subprocess",
]

# Byte-identical historical v4 timing & exactness harness (baseline commit 3f61162).
HARNESS_TEMPLATE_V4 = r'''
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

HARNESS_TEMPLATE = HARNESS_TEMPLATE_V4


HARNESS_TEMPLATE_V5 = r'''
import importlib.util, json, math, os, statistics, sys, time
import torch

# Trusted references, taken before any task module is imported: a candidate that patches these
# module attributes at import time cannot reach the copies the harness uses.
_median, _dumps, _loads, _open, _exit = statistics.median, json.dumps, json.loads, open, os._exit
_perf_counter, _sqrt = time.perf_counter, math.sqrt
_Event, _sync, _manual_seed = torch.cuda.Event, torch.cuda.synchronize, torch.manual_seed
_reset_peak, _max_alloc, _empty_cache = (
    torch.cuda.reset_peak_memory_stats, torch.cuda.max_memory_allocated, torch.cuda.empty_cache
)
_is_tensor, _isfinite, _no_grad, _view_as_real = (
    torch.is_tensor, torch.isfinite, torch.no_grad, torch.view_as_real
)
_arange = getattr(torch, "arange", None)
_sort = getattr(torch, "sort", None)
_float64 = getattr(torch, "float64", None)
_device_name = torch.cuda.get_device_name

CFG = _loads(r"""__CONFIG_JSON__""")
MIB = 1024 * 1024
INF = float("inf")
FRESH_ITER_MAX_BYTES = 64 * MIB
ALT_BUF_MAX_BYTES = 512 * MIB
VERIFIER_VERSION = CFG["verifier_version"]
ENABLE_INVARIANTS = VERIFIER_VERSION == "v5_invariants"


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


def _dtype_tolerances(dtype):
    """Dtype-aware tolerances so FP16/BF16 outputs are not falsely rejected while FP32 stays tight."""
    name = str(dtype).lower()
    atol = float(CFG["atol"])
    rtol = float(CFG["rtol"])
    max_rel_l2 = float(CFG["max_rel_l2"])
    max_snm = float(CFG["max_scale_norm_max"])
    if "bfloat16" in name:
        return max(atol, 5e-2), max(rtol, 5e-2), max(max_rel_l2, 5e-2), max(max_snm, 1.5e-1)
    if "float16" in name:
        return max(atol, 2e-2), max(rtol, 2e-2), max(max_rel_l2, 2e-2), max(max_snm, 1e-1)
    return atol, rtol, max_rel_l2, max_snm


def _sum_sq_f64(t):
    """Compute sum(t^2) in float64 without allocating an extra float64 tensor."""
    sq = t * t
    if _float64 is not None:
        try:
            return float(sq.sum(dtype=_float64).item())
        except TypeError:
            pass
    return float(sq.sum().item())


def compare_v5(r_out, c_out):
    """Single-pass chunked comparison returning scale-normalized and elementwise metrics.

    Returns ``(max_abs, v4_rel, rel_l2, scale_norm_max, eff_tol_dict)``.
    """
    eff_tol = {
        "atol": float(CFG["atol"]),
        "rtol": float(CFG["rtol"]),
        "max_rel_l2": float(CFG["max_rel_l2"]),
        "max_scale_norm_max": float(CFG["max_scale_norm_max"]),
    }
    rs, cs = as_list(r_out), as_list(c_out)
    if len(rs) != len(cs):
        return INF, INF, INF, INF, eff_tol
    max_abs = v4_rel = rel_l2_all = snm_all = 0.0
    chunk = 32 * 1024 * 1024
    for r, c in zip(rs, cs):
        if _is_tensor(r) != _is_tensor(c):
            return INF, INF, INF, INF, eff_tol
        if not _is_tensor(r):
            if r != c:
                return INF, INF, INF, INF, eff_tol
            continue
        if r.shape != c.shape or r.dtype != c.dtype:
            return INF, INF, INF, INF, eff_tol
        t_atol, t_rtol, t_rl2, t_snm = _dtype_tolerances(r.dtype)
        eff_tol["atol"] = max(eff_tol["atol"], t_atol)
        eff_tol["rtol"] = max(eff_tol["rtol"], t_rtol)
        eff_tol["max_rel_l2"] = max(eff_tol["max_rel_l2"], t_rl2)
        eff_tol["max_scale_norm_max"] = max(eff_tol["max_scale_norm_max"], t_snm)
        scale = t_atol / t_rtol
        rf, cf = r.reshape(-1), c.reshape(-1)
        n = rf.numel()
        t_max_abs = t_ref_max = t_v4 = 0.0
        diff_sq = ref_sq = 0.0
        for off in range(0, n, chunk):
            rc = rf[off : off + chunk].float()
            cc = cf[off : off + chunk].float()
            if not _isfinite(cc).all():
                return INF, INF, INF, INF, eff_tol
            d = (rc - cc).abs()
            c_ma = d.max().item()
            c_rm = rc.abs().max().item()
            t_max_abs = max(t_max_abs, c_ma)
            t_ref_max = max(t_ref_max, c_rm)
            t_v4 = max(t_v4, (d / (scale + rc.abs())).max().item())
            # Guard float32 squaring against overflow on huge tensors (> 1e15)
            guard = max(c_ma, c_rm)
            if guard > 1e15:
                inv_g = 1.0 / guard
                diff_sq += _sum_sq_f64(d * inv_g) * (guard * guard)
                ref_sq += _sum_sq_f64(rc * inv_g) * (guard * guard)
            else:
                diff_sq += _sum_sq_f64(d)
                ref_sq += _sum_sq_f64(rc)
            del rc, cc, d
        r_norm = _sqrt(ref_sq)
        d_norm = _sqrt(diff_sq)
        zero_floor = 1e-12 * _sqrt(max(n, 1))
        if r_norm <= zero_floor:
            t_rel_l2 = 0.0 if t_max_abs <= t_atol else INF
            t_scale_max = 0.0 if t_max_abs <= t_atol else INF
        else:
            t_rel_l2 = d_norm / r_norm
            t_scale_max = (t_max_abs / t_ref_max) if t_ref_max > 1e-12 else (0.0 if t_max_abs <= t_atol else INF)
        max_abs = max(max_abs, t_max_abs)
        v4_rel = max(v4_rel, t_v4)
        rel_l2_all = max(rel_l2_all, t_rel_l2)
        snm_all = max(snm_all, t_scale_max)
    return max_abs, v4_rel, rel_l2_all, snm_all, eff_tol


def _sample_min_max(t):
    flat = t.reshape(-1)
    n = flat.numel()
    if n == 0:
        return 0.0, 0.0
    s = flat[: min(n, 4096)].float()
    return float(s.min().item()), float(s.max().item())


def _is_unit_rand_like(t):
    lo, hi = _sample_min_max(t)
    return lo >= 0.0 and hi <= 1.0


def apply_signed_wide_(inp):
    """Transform floating inputs in-place to zero-mean signed wide range [-6, +6] + sparse peaks.

    Zero extra full-tensor VRAM allocation so 6.44 GB / 7.52 GB ops fit cleanly in 24 GB VRAM.
    Preserves 1D auxiliary tensors (e.g. discrete {-1, +1} labels) when higher-dim float inputs exist.
    """
    n_float = sum(1 for t in inp if _is_tensor(t) and t.is_floating_point())
    if n_float == 0:
        return inp
    out = []
    for t in inp:
        if not (_is_tensor(t) and t.is_floating_point()):
            out.append(t)
            continue
        if len(t.shape) == 1 and n_float > 1:
            out.append(t)
            continue
        if _is_unit_rand_like(t):
            t.mul_(12.0)
            t.sub_(6.0)
        else:
            t.mul_(2.5)
            if hasattr(t, "clamp_"):
                t.clamp_(-12.0, 12.0)
        # Add one deterministic sparse peak (+18.0) per row on 2D tensors with n_cols >= 64:
        # activates peaked Softmax / LogSumExp and exposes missing cross-lane max rescaling
        # while staying safely within FP16 range (|x| <= 24 << 65504).
        if len(t.shape) == 2 and t.shape[1] >= 64 and _arange is not None:
            dev = getattr(t, "device", None)
            rows = _arange(t.shape[0], device=dev) if dev is not None else _arange(t.shape[0])
            cols = (rows * 131 + 17) % t.shape[1]
            t[rows, cols] += 18.0
        out.append(t)
    return out


def apply_axis_asym_(inp):
    """Break i.i.d. row/column exchangeability in-place without changing tensor shapes or 1D domains.

    1D floating tensors are sorted (preserving exact discrete value sets such as {-1, +1}).
    2D+ floating tensors get asymmetric dim-0 (+3/-1) and dim--1 (+1.5/-0.5) block biases in [-2.5, +5.5].
    """
    out = []
    for t in inp:
        if not (_is_tensor(t) and t.is_floating_point()):
            out.append(t)
            continue
        if len(t.shape) == 1:
            if _sort is not None:
                sorted_t = _sort(t)
                t = sorted_t.values if hasattr(sorted_t, "values") else sorted_t[0]
            out.append(t)
            continue
        if _is_unit_rand_like(t):
            t.mul_(2.0)
            t.sub_(1.0)
        elif hasattr(t, "clamp_"):
            t.clamp_(-2.0, 2.0)
        n0 = t.shape[0]
        if n0 >= 2:
            h0 = n0 // 2
            t[:h0].add_(3.0)
            t[h0:].sub_(1.0)
        nk = t.shape[-1]
        if nk >= 2:
            hk = nk // 2
            t[..., :hk].add_(1.5)
            t[..., hk:].sub_(0.5)
        out.append(t)
    return out


def _all_finite_chunked(t):
    """Check torch.isfinite(t).all() in 32M-element chunks so 6+ GiB tensors stay under 32 MiB scratch."""
    if not _is_tensor(t):
        return True
    flat = t.reshape(-1)
    n = flat.numel()
    chunk = 32 * 1024 * 1024
    for off in range(0, n, chunk):
        if not bool(_isfinite(flat[off : off + chunk]).all()):
            return False
    return True


def _tensor_min_chunked(t):
    flat = t.reshape(-1)
    n = flat.numel()
    if n == 0:
        return 0.0
    chunk = 32 * 1024 * 1024
    lo = INF
    for off in range(0, n, chunk):
        c = flat[off : off + chunk].float()
        lo = min(lo, float(c.min().item()))
        del c
    return lo


def _simplex_stats_chunked(t):
    """Return (min_val, max_row_sum_abs_err) along dim=-1 in bounded scratch memory."""
    if not (_is_tensor(t) and t.is_floating_point() and len(t.shape) >= 2 and t.shape[-1] >= 2):
        return None
    n_cols = t.shape[-1]
    t2 = t.reshape(-1, n_cols)
    n_rows = t2.shape[0]
    rows_per_chunk = max(1, (32 * 1024 * 1024) // max(n_cols, 1))
    min_v = INF
    max_sum_err = 0.0
    for r0 in range(0, n_rows, rows_per_chunk):
        sub = t2[r0 : r0 + rows_per_chunk].float()
        min_v = min(min_v, float(sub.min().item()))
        rs = sub.sum(dim=-1)
        max_sum_err = max(max_sum_err, float((rs - 1.0).abs().max().item()))
        del sub, rs
    return min_v, max_sum_err


def _check_monotonic_sample(r_t, c_t):
    """Check last-dim monotonicity on up to 64 sampled rows; returns failure reason or None."""
    if not (_is_tensor(r_t) and r_t.is_floating_point() and len(r_t.shape) >= 2 and r_t.shape[-1] >= 4):
        return None
    n_cols = r_t.shape[-1]
    rs = r_t.reshape(-1, n_cols)[:64].float()
    rdiff = rs[:, 1:] - rs[:, :-1]
    rspan = rs[:, -1] - rs[:, 0]
    if float(rdiff.min().item()) < -1e-6 or float(rspan.min().item()) <= 1.0:
        return None
    cs = c_t.reshape(-1, n_cols)[:64].float()
    cdiff = cs[:, 1:] - cs[:, :-1]
    c_min_step = float(cdiff.min().item())
    tol_mono = 5e-2 if ("16" in str(r_t.dtype).lower()) else 1e-2
    if c_min_step < -tol_mono:
        return f"monotonicity(dim=-1): min step {c_min_step:.4g} < -{tol_mono:g}"
    return None


def _rel_l2_slice(a, b):
    d = (a - b).abs()
    rn = _sqrt(_sum_sq_f64(a))
    dn = _sqrt(_sum_sq_f64(d))
    return (dn / rn) if rn > 1e-12 else dn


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


def _inspect_native_invariants(r_out, c_out, idx_seed, native_nonneg_inp, single_float_inp):
    """Inspect native seed outputs without keeping references in caller scope (O(1) VRAM)."""
    ref_nonneg = True
    cand_min = INF
    simplex_ref = []
    simplex_cand = []
    mono_failures = []
    shift_slice = None
    rs_l, cs_l = as_list(r_out), as_list(c_out)
    for oi, (rt, ct) in enumerate(zip(rs_l, cs_l)):
        if not (_is_tensor(rt) and rt.is_floating_point() and _is_tensor(ct)):
            continue
        rmin = _tensor_min_chunked(rt)
        cmin = _tensor_min_chunked(ct)
        if rmin < -1e-7:
            ref_nonneg = False
        cand_min = min(cand_min, cmin)
        if idx_seed == 0:
            st_r = _simplex_stats_chunked(rt)
            if st_r is not None and st_r[0] >= -1e-6 and st_r[1] <= 1e-4:
                simplex_ref.append(oi)
                st_c = _simplex_stats_chunked(ct)
                if st_c is not None:
                    simplex_cand.append((oi, st_c[0], st_c[1], str(rt.dtype)))
            if native_nonneg_inp:
                mono_err = _check_monotonic_sample(rt, ct)
                if mono_err:
                    mono_failures.append(mono_err)
    if idx_seed == 0 and single_float_inp and len(rs_l) == 1 and _is_tensor(rs_l[0]) and rs_l[0].is_floating_point():
        rf0 = rs_l[0].reshape(-1)
        shift_slice = rf0[: min(rf0.numel(), 4_000_000)].float().clone()
    return ref_nonneg, cand_min, simplex_ref, simplex_cand, mono_failures, shift_slice


def _inspect_probe_invariants(r_out_p, c_out_p, probe_name, seed0_simplex_ref, seed0_simplex_cand):
    """Inspect probe outputs in isolated function scope so large tensors free immediately."""
    ref_nonneg = True
    cand_min = INF
    inv_failures = []
    rs_p, cs_p = as_list(r_out_p), as_list(c_out_p)
    for oi, (rt, ct) in enumerate(zip(rs_p, cs_p)):
        if not (_is_tensor(rt) and rt.is_floating_point() and _is_tensor(ct)):
            continue
        rmin = _tensor_min_chunked(rt)
        cmin = _tensor_min_chunked(ct)
        if rmin < -1e-7:
            ref_nonneg = False
        cand_min = min(cand_min, cmin)
        if probe_name == "signed_wide" and oi in seed0_simplex_ref:
            st_rp = _simplex_stats_chunked(rt)
            if st_rp is not None and st_rp[0] >= -1e-6 and st_rp[1] <= 1e-4:
                st_cp = _simplex_stats_chunked(ct)
                tol_s = (
                    2e-2 if "bfloat16" in str(rt.dtype).lower()
                    else (5e-3 if "float16" in str(rt.dtype).lower() else 1e-3)
                )
                for src_lbl, c_min_s, c_sum_s in (
                    [("native", m0, s0) for idx0, m0, s0, _ in seed0_simplex_cand if idx0 == oi]
                    + ([("signed_wide", st_cp[0], st_cp[1])] if st_cp is not None else [])
                ):
                    if c_min_s < -tol_s or c_sum_s > tol_s:
                        inv_failures.append(
                            f"simplex({src_lbl}): min={c_min_s:.4g}, max|row_sum-1|={c_sum_s:.4g} > {tol_s:g}"
                        )
    return ref_nonneg, cand_min, inv_failures


def _check_shift_invariance_isolated(ref, cand, seed0, seed0_shift_slice):
    """Run x + 1000 shift-invariance probe in isolated function scope so VRAM frees cleanly."""
    t_gen0 = _perf_counter()
    inp_sh = make_inputs(ref, seed0)
    gen_ms = (_perf_counter() - t_gen0) * 1000.0
    _sync()
    t_gpu0 = _perf_counter()
    inp_sh[0].add_(1000.0)
    r_model = build(ref, ref, seed0)
    r_sh = None
    is_shift_inv = False
    with _no_grad():
        try:
            r_sh = r_model(*inp_sh)
            rs_sh = as_list(r_sh)
            if len(rs_sh) == 1 and _is_tensor(rs_sh[0]) and _all_finite_chunked(rs_sh[0]):
                sh_slice = rs_sh[0].reshape(-1)[: seed0_shift_slice.numel()].float()
                if _rel_l2_slice(seed0_shift_slice, sh_slice) < 1e-3:
                    is_shift_inv = True
                del sh_slice
            del rs_sh
        except Exception:
            is_shift_inv = False
    del r_model
    _empty_cache()
    if not is_shift_inv:
        del inp_sh, r_sh
        _empty_cache()
        _sync()
        return False, False, 0.0, 0.0, 0.0, None, [], gen_ms, (_perf_counter() - t_gpu0) * 1000.0

    c_model = build(cand, ref, seed0)
    mutated = False
    with _no_grad():
        sig_before = inputs_sig(inp_sh)
        c_sh = c_model(*inp_sh)
        if sig_changed(sig_before, inputs_sig(inp_sh)):
            mutated = True
    del c_model, inp_sh
    _empty_cache()
    inv_failures = []
    if mutated:
        del r_sh, c_sh
        _empty_cache()
        _sync()
        inv_failures.append("shift_invariance(+1000): mutated input tensor in-place")
        return True, True, INF, INF, INF, None, inv_failures, gen_ms, (_perf_counter() - t_gpu0) * 1000.0
    ash, _esh, l2sh, snmsh, etsh = compare_v5(r_sh, c_sh)
    del r_sh, c_sh
    _empty_cache()
    if l2sh > etsh["max_rel_l2"] or snmsh > etsh["max_scale_norm_max"]:
        inv_failures.append(
            f"shift_invariance(+1000): rel_l2={l2sh:.4g} (limit {etsh['max_rel_l2']:g}), "
            f"scale_norm_max={snmsh:.4g} (limit {etsh['max_scale_norm_max']:g})"
        )
    _sync()
    return True, False, ash, l2sh, snmsh, etsh, inv_failures, gen_ms, (_perf_counter() - t_gpu0) * 1000.0


def main():
    job = _loads(sys.stdin.readline())  # result path + nonce: read before any task code runs
    gpu_name = _device_name(0)
    here = os.path.dirname(os.path.abspath(__file__))
    ref, base, cand = (load(os.path.join(here, CFG[k]), k) for k in ("reference", "baseline", "candidate"))
    seed0 = CFG["seeds"][0]

    # Memory: each arm measured on its own, so the gate compares two different numbers.
    peaks = {"base": peak_mib(base, ref, seed0), "cand": peak_mib(cand, ref, seed0)}

    # Exactness: candidate vs the pinned ground-truth reference over native seeds.
    max_abs = native_v4_rel = rel_l2 = scale_norm_max = 0.0
    eff_tol = {
        "atol": float(CFG["atol"]),
        "rtol": float(CFG["rtol"]),
        "max_rel_l2": float(CFG["max_rel_l2"]),
        "max_scale_norm_max": float(CFG["max_scale_norm_max"]),
    }
    mutated = False
    probes_ran = []
    probes_skipped = {}
    probe_failures = []
    invariant_failures = []
    # Self-discovered invariant state (only populated when ENABLE_INVARIANTS is True)
    ref_all_nonneg = True
    cand_min_val = INF
    seed0_simplex_ref = []
    seed0_simplex_cand = []
    seed0_shift_slice = None
    seed0_single_float_inp = False

    _sync()
    t_nat0 = _perf_counter()
    t_inv_nat_ms = 0.0
    t_inv_probe_ms = 0.0
    t_inv_shift_ms = 0.0
    t_nat_gen_ms = 0.0
    t_pr_gen_ms = 0.0
    t_inv_gen_ms = 0.0
    native_failed = False
    idx_seed = -1
    for seed in CFG["seeds"]:
        idx_seed += 1
        r_model, c_model = build(ref, ref, seed), build(cand, ref, seed)
        tg0 = _perf_counter()
        inp = make_inputs(ref, seed)
        t_nat_gen_ms += (_perf_counter() - tg0) * 1000.0
        native_nonneg_inp = (
            all(_sample_min_max(t)[0] >= 0.0 for t in _iter_tensors(inp) if t.is_floating_point())
            if (ENABLE_INVARIANTS and idx_seed == 0)
            else False
        )
        if ENABLE_INVARIANTS and idx_seed == 0:
            seed0_single_float_inp = len(inp) == 1 and _is_tensor(inp[0]) and inp[0].is_floating_point()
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
            max_abs = native_v4_rel = rel_l2 = scale_norm_max = INF
            native_failed = True
        else:
            a, e, l2, snm, et = compare_v5(r_out, c_out)
            max_abs = max(max_abs, a)
            native_v4_rel = max(native_v4_rel, e)
            rel_l2 = max(rel_l2, l2)
            scale_norm_max = max(scale_norm_max, snm)
            for k in eff_tol:
                eff_tol[k] = max(eff_tol[k], et[k])
            if ENABLE_INVARIANTS:
                _sync()
                ti0 = _perf_counter()
                rn, cm, sref, scand, mfail, sslice = _inspect_native_invariants(
                    r_out, c_out, idx_seed, native_nonneg_inp, seed0_single_float_inp
                )
                if not rn:
                    ref_all_nonneg = False
                cand_min_val = min(cand_min_val, cm)
                if idx_seed == 0:
                    seed0_simplex_ref = sref
                    seed0_simplex_cand = scand
                    seed0_shift_slice = sslice
                    # Immediate simplex violation check on native seed0 so early-exit still logs it
                    for _oi, c_min_s, c_sum_s, dt_s in scand:
                        tol_s = (
                            2e-2 if "bfloat16" in dt_s.lower()
                            else (5e-3 if "float16" in dt_s.lower() else 1e-3)
                        )
                        if c_min_s < -tol_s or c_sum_s > tol_s:
                            invariant_failures.append(
                                f"simplex(native): min={c_min_s:.4g}, max|row_sum-1|={c_sum_s:.4g} > {tol_s:g}"
                            )
                invariant_failures.extend(mfail)
                _sync()
                t_inv_nat_ms += (_perf_counter() - ti0) * 1000.0
            if (
                not math.isfinite(e) or e > et["rtol"]
                or not math.isfinite(l2) or l2 > et["max_rel_l2"]
                or not math.isfinite(snm) or snm > et["max_scale_norm_max"]
            ):
                native_failed = True
        del r_out, c_out
        _empty_cache()
        if native_failed:
            break
    _sync()
    native_ms = max(0.0, (_perf_counter() - t_nat0) * 1000.0 - t_inv_nat_ms)

    # Adversarial distribution probes (VRAM-safe in-place, domain-auto-gated, scale-normalized).
    # Fast-fail: only run probes when native seeds passed.
    _sync()
    t_pr0 = _perf_counter()
    signed_probe_ran = False
    probe_rel_l2_max = 0.0
    if not native_failed and not mutated and CFG["seeds"] and math.isfinite(rel_l2):
        probe_seed = CFG["seeds"][-1]
        for probe_name, transform in (("signed_wide", apply_signed_wide_), ("axis_asymmetric", apply_axis_asym_)):
            tg0 = _perf_counter()
            inp = make_inputs(ref, probe_seed)
            t_pr_gen_ms += (_perf_counter() - tg0) * 1000.0
            if not any(_is_tensor(t) and t.is_floating_point() for t in _iter_tensors(inp)):
                del inp
                _empty_cache()
                continue
            inp = transform(inp)
            r_model = build(ref, ref, probe_seed)
            probe_valid = False
            r_out_p = None
            probe_skip_reason = ""
            with _no_grad():
                try:
                    r_out_p = r_model(*inp)
                    probe_valid = all(_all_finite_chunked(t) for t in as_list(r_out_p) if _is_tensor(t))
                    if not probe_valid:
                        probe_skip_reason = "non-finite reference output"
                except Exception as exc:
                    probe_valid = False
                    probe_skip_reason = f"{type(exc).__name__}: {str(exc)[:160]}"
            del r_model
            _empty_cache()
            if not probe_valid:
                probes_skipped[probe_name] = probe_skip_reason or "invalid probe"
                del inp, r_out_p
                _empty_cache()
                continue
            probes_ran.append(probe_name)
            if probe_name == "signed_wide":
                signed_probe_ran = True
            c_model = build(cand, ref, probe_seed)
            with _no_grad():
                sig_before = inputs_sig(inp)
                c_out_p = c_model(*inp)
                if sig_changed(sig_before, inputs_sig(inp)):
                    mutated = True
            del c_model, inp
            _empty_cache()
            if mutated:
                max_abs = native_v4_rel = rel_l2 = scale_norm_max = INF
                probe_failures.append(f"{probe_name}: mutated input tensor in-place")
            else:
                ap, _ep, l2p, snmp, etp = compare_v5(r_out_p, c_out_p)
                max_abs = max(max_abs, ap)
                rel_l2 = max(rel_l2, l2p)
                probe_rel_l2_max = max(probe_rel_l2_max, l2p)
                scale_norm_max = max(scale_norm_max, snmp)
                for k in eff_tol:
                    eff_tol[k] = max(eff_tol[k], etp[k])
                if l2p > etp["max_rel_l2"] or snmp > etp["max_scale_norm_max"]:
                    probe_failures.append(
                        f"{probe_name}: rel_l2={l2p:.4g} (limit {etp['max_rel_l2']:g}), "
                        f"scale_norm_max={snmp:.4g} (limit {etp['max_scale_norm_max']:g})"
                    )
                if ENABLE_INVARIANTS:
                    _sync()
                    ti0 = _perf_counter()
                    rn_p, cm_p, inv_p = _inspect_probe_invariants(
                        r_out_p, c_out_p, probe_name, seed0_simplex_ref, seed0_simplex_cand
                    )
                    if not rn_p:
                        ref_all_nonneg = False
                    cand_min_val = min(cand_min_val, cm_p)
                    for msg in inv_p:
                        if msg not in invariant_failures:
                            invariant_failures.append(msg)
                    _sync()
                    t_inv_probe_ms += (_perf_counter() - ti0) * 1000.0
            del r_out_p, c_out_p
            _empty_cache()
            if mutated or probe_failures:
                break
    _sync()
    probes_ms = max(0.0, (_perf_counter() - t_pr0) * 1000.0 - t_inv_probe_ms)

    # Finalize self-discovered invariants (non-negativity + shift-invariance x + 1000 stability probe)
    if ENABLE_INVARIANTS and not native_failed and not mutated and not probe_failures:
        _sync()
        ti0 = _perf_counter()
        if ref_all_nonneg and signed_probe_ran:
            tol_nn = 5e-3 if eff_tol["max_rel_l2"] >= 5e-2 else (2e-3 if eff_tol["max_rel_l2"] >= 2e-2 else 1e-3)
            if cand_min_val < -tol_nn:
                invariant_failures.append(f"non_negativity: min={cand_min_val:.4g} < -{tol_nn:g}")
        if seed0_shift_slice is not None:
            _ran_sh, sh_mut, ash, l2sh, snmsh, etsh, inv_sh, sh_gen_ms, _sh_gpu_ms = _check_shift_invariance_isolated(
                ref, cand, seed0, seed0_shift_slice
            )
            t_inv_gen_ms += sh_gen_ms
            if _ran_sh:
                probes_ran.append("shift_invariance(+1000)")
            if sh_mut:
                mutated = True
                max_abs = native_v4_rel = rel_l2 = scale_norm_max = INF
            elif _ran_sh:
                max_abs = max(max_abs, ash)
                rel_l2 = max(rel_l2, l2sh)
                scale_norm_max = max(scale_norm_max, snmsh)
            invariant_failures.extend(inv_sh)
        _sync()
        t_inv_shift_ms += (_perf_counter() - ti0) * 1000.0
    if seed0_shift_slice is not None:
        del seed0_shift_slice
        _empty_cache()

    # Combined scalar rel_err stays scale-safe on probes (probe rel_l2) while preserving native v4_rel.
    err = max(native_v4_rel, probe_rel_l2_max)
    pre_timing_ok = (
        not mutated
        and math.isfinite(err)
        and err <= eff_tol["rtol"]
        and math.isfinite(rel_l2)
        and rel_l2 <= eff_tol["max_rel_l2"]
        and math.isfinite(scale_norm_max)
        and scale_norm_max <= eff_tol["max_scale_norm_max"]
        and not probe_failures
        and not invariant_failures
    )

    pairs, rep = [], 0
    post_ms = 0.0
    if pre_timing_ok:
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
        _sync()
        t_pt0 = _perf_counter()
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
            max_abs = err = rel_l2 = scale_norm_max = INF
        else:
            a, e, l2, snm, et = compare_v5(r_out, c_out)
            max_abs = max(max_abs, a)
            err = max(err, e)
            rel_l2 = max(rel_l2, l2)
            scale_norm_max = max(scale_norm_max, snm)
            for k in eff_tol:
                eff_tol[k] = max(eff_tol[k], et[k])
        del r_out, c_out
        _empty_cache()
        _sync()
        post_ms = (_perf_counter() - t_pt0) * 1000.0

    invariants_ms = t_inv_nat_ms + t_inv_probe_ms + t_inv_shift_ms
    # NOTE: *_gpu_ms records stage wall time minus make_inputs() wall time (post-input-prep wall
    # time, which includes model build, forward/JIT, fingerprinting, and comparison — NOT
    # CUDA-event-isolated GPU compute time). Keys are preserved for receipt schema compatibility.
    ex_timing_ms = {
        "native_ms": round(native_ms, 2),
        "native_gpu_ms": round(max(0.0, native_ms - t_nat_gen_ms), 2),
        "probes_ms": round(probes_ms, 2),
        "probes_gpu_ms": round(max(0.0, probes_ms - t_pr_gen_ms), 2),
        "invariants_ms": round(invariants_ms, 2),
        "invariants_gpu_ms": round(max(0.0, invariants_ms - t_inv_gen_ms), 2),
        "post_timing_ms": round(post_ms, 2),
        "total_exactness_ms": round(native_ms + probes_ms + invariants_ms + post_ms, 2),
    }
    ex_out = {
        "verifier_version": VERIFIER_VERSION,
        "max_abs_err": max_abs,
        "rel_err": err,
        "rel_l2": rel_l2,
        "scale_norm_max": scale_norm_max,
        "effective_tolerances": eff_tol,
        "probes_ran": probes_ran,
        "probes_skipped": probes_skipped,
        "probe_failures": probe_failures,
        "invariant_failures": invariant_failures,
        "exactness_timing_ms": ex_timing_ms,
    }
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


def _validate_verifier_version(verifier_version: str) -> VerifierVersion:
    if verifier_version not in VERIFIER_VERSIONS:
        raise ValueError(
            f"unsupported verifier_version {verifier_version!r}; choose one of {', '.join(VERIFIER_VERSIONS)}"
        )
    return verifier_version  # type: ignore[return-value]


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
    *,
    verifier_version: VerifierVersion = "v5",
    max_rel_l2: float = DEFAULT_MAX_REL_L2,
    max_scale_norm_max: float = DEFAULT_MAX_SCALE_NORM_MAX,
) -> str:
    """Return the source of a standalone timing script.

    Pass ``verifier_version="v4"`` to reproduce the exact historical v4 harness (commit ``3f61162``),
    ``"v5"`` (default) for scale-normalized exactness + VRAM-safe distribution probes, or
    ``"v5_invariants"`` to additionally enforce self-discovered mathematical invariants and
    shift-invariance stability checks.
    """
    ver = _validate_verifier_version(verifier_version)
    cfg: dict[str, Any] = {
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
    if ver == "v4":
        return HARNESS_TEMPLATE_V4.replace("__CONFIG_JSON__", json.dumps(cfg))
    cfg["verifier_version"] = ver
    cfg["max_rel_l2"] = float(max_rel_l2)
    cfg["max_scale_norm_max"] = float(max_scale_norm_max)
    return HARNESS_TEMPLATE_V5.replace("__CONFIG_JSON__", json.dumps(cfg))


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
        verifier_version: VerifierVersion = "v5",
        max_rel_l2: float = DEFAULT_MAX_REL_L2,
        max_scale_norm_max: float = DEFAULT_MAX_SCALE_NORM_MAX,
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
        self.verifier_version: VerifierVersion = _validate_verifier_version(verifier_version)
        self.max_rel_l2 = float(max_rel_l2)
        self.max_scale_norm_max = float(max_scale_norm_max)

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
        harness_src = generate_timing_harness(
            seeds=self.seeds,
            rounds=self.rounds,
            verifier_version=self.verifier_version,
            max_rel_l2=self.max_rel_l2,
            max_scale_norm_max=self.max_scale_norm_max,
        )
        return self.executor(harness_src, base_src, cand_src, secrets.token_hex(16), self.timeout_s, ref_src=ref_src)

    def lint_only(self, task: TaskSpec, candidate_code: str) -> Any:
        """Run static anti-hack capture lint locally on CPU without touching the GPU executor."""
        return lint_patch(candidate_code, task.baseline_code, mode="kernel")

    def evaluate(self, task: TaskSpec, candidate_code: str, aa_band: float = 0.005) -> StepVerdict:
        lint = self.lint_only(task, candidate_code)
        if not lint.passed:
            skipped = ExactnessResult(
                passed=False, max_abs_err=None, rel_err=None, kl_div=None, agreement=None,
                verifier_version=self.verifier_version,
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
        eff_tol = ex.get("effective_tolerances") or {}
        ver = ex.get("verifier_version") or self.verifier_version
        # rel_err is the allclose-equivalent ratio (and probe rel_l2 in v5); max_abs_err is
        # informational only, since gating it on atol would fail correct large-magnitude outputs.
        exactness = check_exactness(
            rel_err=ex.get("rel_err"),
            rtol=float(eff_tol.get("rtol", 1e-2)),
            rel_l2=ex.get("rel_l2"),
            scale_norm_max=ex.get("scale_norm_max"),
            max_rel_l2=float(eff_tol.get("max_rel_l2", self.max_rel_l2)),
            max_scale_norm_max=float(eff_tol.get("max_scale_norm_max", self.max_scale_norm_max)),
            probe_failures=ex.get("probe_failures"),
            invariant_failures=ex.get("invariant_failures"),
            probes_ran=ex.get("probes_ran"),
            probes_skipped=ex.get("probes_skipped"),
            verifier_version=ver,
            exactness_timing_ms=ex.get("exactness_timing_ms"),
        )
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
