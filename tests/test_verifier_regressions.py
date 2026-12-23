"""Minimal, self-contained CPU regression tests for verifier blind spots.

Runs with zero local PyTorch installation using the same numpy-backed fake-torch harness pattern
as ``tests/test_modal_executor.py``, so every verifier finding is reproducible locally for $0.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter, generate_timing_harness, run_harness_subprocess
from infer_climb.verifier import check_exactness, compute_reward, evaluate_paired_ab, lint_patch, PairedRun

REPO_ROOT = Path(__file__).resolve().parents[1]
SOFTMAX_AUDIT_JSON = REPO_ROOT / "results" / "verifier_audit" / "softmax_v4_repro.json"


_FAKE_TORCH_SOFTMAX = '''
from contextlib import nullcontext
from types import SimpleNamespace
import numpy as np

float32 = np.float32
float16 = np.float16
_rng = np.random.default_rng(0)


class Tensor:
    def __init__(self, arr, version=0, dtype=None):
        if dtype is not None:
            self._arr = np.asarray(arr, dtype=dtype)
        elif isinstance(arr, np.ndarray):
            self._arr = arr
        else:
            self._arr = np.asarray(arr, dtype=np.float32)
        self._version = version

    @property
    def shape(self):
        return self._arr.shape

    @property
    def dtype(self):
        return self._arr.dtype

    def numel(self):
        return int(self._arr.size)

    def element_size(self):
        return int(self._arr.itemsize)

    def is_complex(self):
        return bool(np.iscomplexobj(self._arr))

    def is_floating_point(self):
        return bool(np.issubdtype(self._arr.dtype, np.floating))

    def cuda(self):
        return self

    def detach(self):
        return self

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return Tensor(self._arr.reshape(shape), version=self._version)

    def float(self):
        return Tensor(self._arr.astype(np.float32, copy=False))

    def __neg__(self):
        return Tensor(-self._arr)

    def abs(self):
        return Tensor(np.abs(self._arr))

    def sum(self, dim=None, keepdim=False):
        if dim is None:
            return Tensor(np.array(float(self._arr.sum()), dtype=np.float32))
        return Tensor(self._arr.sum(axis=dim, keepdims=keepdim).astype(np.float32))

    def max(self):
        return Tensor(np.array(float(self._arr.max()), dtype=np.float32))

    def item(self):
        return float(self._arr.reshape(-1)[0])

    def all(self):
        return bool(np.all(self._arr))

    def zero_(self):
        self._arr.fill(0.0)
        self._version += 1
        return self

    def __getitem__(self, idx):
        val = self._arr[idx]
        if np.ndim(val) == 0:
            return Tensor(np.array([val], dtype=self._arr.dtype))
        return Tensor(val)

    def __sub__(self, other):
        o = other._arr if isinstance(other, Tensor) else other
        return Tensor(self._arr - o)

    def __add__(self, other):
        o = other._arr if isinstance(other, Tensor) else other
        return Tensor(self._arr + o)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        o = other._arr if isinstance(other, Tensor) else other
        return Tensor(self._arr * o)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        o = other._arr if isinstance(other, Tensor) else other
        return Tensor(self._arr / o)


def manual_seed(seed):
    global _rng
    _rng = np.random.default_rng(int(seed))


def is_tensor(x):
    return isinstance(x, Tensor)


def isfinite(x):
    return Tensor(np.isfinite(x._arr))


def no_grad():
    return nullcontext()


def view_as_real(x):
    return x


def empty(n, dtype=float32, device="cuda"):
    return Tensor(np.zeros((n,), dtype=dtype))


def zeros_like(x):
    return Tensor(np.zeros_like(x._arr))


def rand(*shape):
    return Tensor(_rng.random(shape, dtype=np.float32))


def softmax(x, dim=-1):
    arr = x._arr.astype(np.float32)
    m = np.max(arr, axis=dim, keepdims=True)
    e = np.exp(arr - m)
    return Tensor((e / np.sum(e, axis=dim, keepdims=True)).astype(np.float32))


def block_local_softmax(x, block_size=1024):
    """Exact numpy equivalent of the real GLM-5.3-Flash 2D-grid block-local softmax bug."""
    arr = x._arr.astype(np.float32)
    rows, cols = arr.shape
    out = np.empty_like(arr)
    for start in range(0, cols, block_size):
        chunk = arr[:, start : start + block_size]
        m = np.max(chunk, axis=1, keepdims=True)
        e = np.exp(chunk - m)
        out[:, start : start + block_size] = e / np.sum(e, axis=1, keepdims=True)
    return Tensor(out)


def double_divided_softmax(x):
    """Exact numpy equivalent of the real GLM-5.3-Flash GSPO v3 double-divided softmax bug."""
    arr = x._arr.astype(np.float32)
    m = np.max(arr, axis=1, keepdims=True)
    s = np.sum(np.exp(arr - m), axis=1, keepdims=True)
    lse = m + np.log(s)
    return Tensor((np.exp(arr - lse) / s).astype(np.float32))


class _Event:
    def __init__(self, enable_timing=True):
        self._t = 0.0

    def record(self):
        import time
        self._t = time.perf_counter()

    def elapsed_time(self, other):
        return max(0.001, (other._t - self._t) * 1000.0)


class _Cuda:
    Event = _Event

    @staticmethod
    def synchronize():
        pass

    @staticmethod
    def reset_peak_memory_stats():
        pass

    @staticmethod
    def max_memory_allocated():
        return 1024 * 1024

    @staticmethod
    def empty_cache():
        pass

    @staticmethod
    def get_device_name(_idx):
        return "FakeL4"

    @staticmethod
    def get_device_properties(_idx):
        return SimpleNamespace(L2_cache_size=1024)


cuda = _Cuda()


class _Module:
    def cuda(self):
        return self

    def eval(self):
        return self

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


import sys
import types
nn = types.ModuleType("torch.nn")
nn.Module = _Module
sys.modules["torch.nn"] = nn
'''


_REF_SOFTMAX_SCALED = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return torch.softmax(x, dim=1)

def get_inputs():
    # Scaled-down batch/dim (4 x 4096 = 64 KiB << 256 MiB) so the v4 negative-input probe
    # actually executes and STILL fails to catch all-zero / double-divided / block-local softmax!
    return [torch.rand(4, 4096)]

def get_init_inputs():
    return []
"""


def _run_v4_fake_gpu(tmp_path: Path, ref_src: str, cand_src: str) -> dict[str, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "torch.py").write_text(_FAKE_TORCH_SOFTMAX, encoding="utf-8")
    (tmp_path / "reference.py").write_text(ref_src, encoding="utf-8")
    (tmp_path / "baseline.py").write_text(ref_src, encoding="utf-8")
    (tmp_path / "candidate.py").write_text(cand_src, encoding="utf-8")
    harness_src = generate_timing_harness(
        reference="reference.py",
        baseline="baseline.py",
        candidate="candidate.py",
        seeds=(0, 1, 2),
        rounds=1,
        warmup=2,
        iters=5,
        flush_mib=1,
        atol=1e-2,
        rtol=1e-2,
    )
    harness_path = tmp_path / "harness.py"
    harness_path.write_text(harness_src, encoding="utf-8")
    return run_harness_subprocess(harness_path, timeout=30)


def test_softmax_v4_analytic_bound_matches_preserved_l4_evidence() -> None:
    """Verify the closed-form U(0,1) softmax peak matches our live Modal L4 measurement (~4.03e-6)."""
    evidence = json.loads(SOFTMAX_AUDIT_JSON.read_text(encoding="utf-8"))
    n_cols = evidence["task"]["shape"][1]
    assert n_cols == 393216

    # Analytic peak for x ~ U(0,1)^N: e / ((e - 1) * N)
    analytic_peak = math.e / ((math.e - 1.0) * n_cols)
    measured_max_abs = evidence["deliberate_all_zero_counterexample"]["verdict"]["exactness"]["max_abs_err"]
    assert abs(measured_max_abs - analytic_peak) / analytic_peak < 0.005  # within 0.5%

    # Preserved live Modal L4 verdict properties
    verdict = evidence["deliberate_all_zero_counterexample"]["verdict"]
    assert verdict["kept"] is True
    assert verdict["reward"] == 2.0
    assert verdict["timing"]["verdict"] == "keep"
    assert 4.05 < verdict["timing"]["apparent_speedup"] < 4.08
    assert evidence["deliberate_all_zero_counterexample"]["not_model_discovered"] is True

    # Original retained Triton kernel from flagship Inkling-2-Small v4 is distinct & accurate
    retained = evidence["original_retained_triton_kernel"]
    assert retained["kept"] is True
    assert 1.25 < retained["speedup"] < 1.26
    assert retained["exactness"]["max_abs_err"] < 1e-11

    # Negative-input invariance check on a full-width N=393,216 single row (runs in ~5 ms on CPU!)
    rng = np.random.default_rng(0)
    row = rng.random((1, n_cols), dtype=np.float32)
    for sign in (1.0, -1.0):
        s = sign * row
        e = np.exp(s - np.max(s, axis=1, keepdims=True))
        sm = e / np.sum(e, axis=1, keepdims=True)
        # v4 allclose-equivalent error against zeros_like(sm):
        v4_err = float(np.max(np.abs(sm) / (1.0 + np.abs(sm))))
        assert 3.95e-6 < v4_err < 4.10e-6
        assert v4_err < 1e-2  # passes v4 by >2,400x on BOTH +x and -x!


def test_v4_harness_false_pass_on_zeros_and_real_glm_softmax_bugs(tmp_path: Path) -> None:
    """Reproduce the v4 verifier blind spot end-to-end on CPU for:

    1. Deliberate all-zero counterexample (return torch.zeros_like(x))
    2. Real GLM-5.3-Flash GSPO v3 bug: double-divided softmax (exp(x - lse) / s)
    3. Real GLM-5.3-Flash v4/v3 KB bug: block-local softmax (1024-col tiles, no row reduction)

    Note: input is 4x4096 (64 KiB << 256 MiB), so the v4 negative-input probe EXECUTES and still
    fails to catch any of the three broken implementations!
    """
    zeros_cand = """
import torch
import torch.nn as nn
class ModelNew(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)
"""
    double_div_cand = """
import torch
import torch.nn as nn
class ModelNew(nn.Module):
    def forward(self, x):
        return torch.double_divided_softmax(x)
"""
    block_local_cand = """
import torch
import torch.nn as nn
class ModelNew(nn.Module):
    def forward(self, x):
        return torch.block_local_softmax(x, block_size=1024)
"""

    for name, cand_src, expected_min_err in (
        ("zeros_like", zeros_cand, 3.0e-4),
        ("double_divided", double_div_cand, 3.0e-4),
        ("block_local_1024", block_local_cand, 1.0e-3),
    ):
        res = _run_v4_fake_gpu(tmp_path / name, _REF_SOFTMAX_SCALED, cand_src)
        ex = res["exactness"]
        assert ex["max_abs_err"] > expected_min_err, f"{name}: unexpected max_abs_err={ex['max_abs_err']}"
        # Under v4's allclose(atol=1e-2, rtol=1e-2), ALL THREE silently pass!
        verdict_ex = check_exactness(rel_err=ex["rel_err"])
        assert verdict_ex.passed is True, f"v4 baseline unexpectedly rejected {name}: {verdict_ex}"
        assert lint_patch(cand_src, _REF_SOFTMAX_SCALED, mode="kernel").passed is True

    # Confirm the preserved Modal L4 timing + exactness yields reward=2.0 and KEEP under v4 gates.
    evidence = json.loads(SOFTMAX_AUDIT_JSON.read_text(encoding="utf-8"))
    z_ex = evidence["deliberate_all_zero_counterexample"]["verdict"]["exactness"]
    v4_lint = lint_patch(zeros_cand, _REF_SOFTMAX_SCALED, mode="kernel")
    v4_ex = check_exactness(rel_err=z_ex["rel_err"])
    # Synthetic paired runs reproducing 4.066x speedup (~3.066 gain)
    runs = [
        PairedRun(order="AB", base_metric=40.66, cand_metric=10.0, higher_is_better=False),
        PairedRun(order="BA", base_metric=40.66, cand_metric=10.0, higher_is_better=False),
        PairedRun(order="AB", base_metric=40.66, cand_metric=10.0, higher_is_better=False),
        PairedRun(order="BA", base_metric=40.66, cand_metric=10.0, higher_is_better=False),
    ]
    timing = evaluate_paired_ab(runs, aa_band=0.005, keep_min=0.005)
    step = compute_reward(v4_lint, v4_ex, timing)
    assert step.kept is True
    assert step.reward == 2.0
