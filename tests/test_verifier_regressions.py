"""Minimal, self-contained CPU regression tests for v4 verifier blind spots and v5/v5_invariants fixes.

Runs with zero local PyTorch installation using a numpy-backed fake-torch harness subprocess,
so every historical v4 false-pass and v5/v5_invariants rejection is reproducible locally for $0.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from infer_climb.benchmarks.kernel_bench import (
    HARNESS_TEMPLATE_V4,
    HARNESS_TEMPLATE_V5,
    KernelBenchAdapter,
    generate_timing_harness,
    run_harness_subprocess,
)
from infer_climb.verifier import (
    PairedRun,
    check_exactness,
    compute_reward,
    evaluate_paired_ab,
    lint_patch,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SOFTMAX_AUDIT_JSON = REPO_ROOT / "results" / "verifier_audit" / "softmax_v4_repro.json"


_FAKE_TORCH_FULL = '''
from contextlib import nullcontext
from types import SimpleNamespace
import sys
import types
import numpy as np

float32 = np.float32
float64 = np.float64
float16 = np.float16
bfloat16 = np.float16  # stand-in for testing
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

    @property
    def ndim(self):
        return self._arr.ndim

    @property
    def device(self):
        return "cuda"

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

    def clone(self):
        return Tensor(self._arr.copy(), version=self._version)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return Tensor(self._arr.reshape(shape), version=self._version)

    def float(self):
        return Tensor(self._arr.astype(np.float32, copy=False))

    def half(self):
        return Tensor(self._arr.astype(np.float16, copy=False))

    def __neg__(self):
        return Tensor(-self._arr)

    def abs(self):
        return Tensor(np.abs(self._arr))

    def sum(self, dim=None, keepdim=False, dtype=None):
        dt = np.float64 if dtype is float64 else np.float32
        if dim is None:
            return Tensor(np.array(float(self._arr.sum(dtype=np.float64)), dtype=dt))
        return Tensor(self._arr.sum(axis=dim, keepdims=keepdim, dtype=np.float64).astype(dt))

    def min(self):
        return Tensor(np.array(float(self._arr.min()), dtype=np.float32))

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

    def mul_(self, val):
        self._arr *= val
        self._version += 1
        return self

    def sub_(self, val):
        self._arr -= val
        self._version += 1
        return self

    def add_(self, val):
        self._arr += val
        self._version += 1
        return self

    def clamp_(self, lo, hi):
        np.clip(self._arr, lo, hi, out=self._arr)
        self._version += 1
        return self

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx = tuple(i._arr if isinstance(i, Tensor) else i for i in idx)
        elif isinstance(idx, Tensor):
            idx = idx._arr
        val = self._arr[idx]
        if np.ndim(val) == 0:
            return Tensor(np.array([val], dtype=self._arr.dtype))
        return Tensor(val)

    def __setitem__(self, idx, val):
        if isinstance(idx, tuple):
            idx = tuple(i._arr if isinstance(i, Tensor) else i for i in idx)
        elif isinstance(idx, Tensor):
            idx = idx._arr
        v = val._arr if isinstance(val, Tensor) else val
        self._arr[idx] = v
        self._version += 1

    def __sub__(self, other):
        o = other._arr if isinstance(other, Tensor) else other
        return Tensor(self._arr - o)

    def __rsub__(self, other):
        o = other._arr if isinstance(other, Tensor) else other
        return Tensor(o - self._arr)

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

    def __mod__(self, other):
        o = other._arr if isinstance(other, Tensor) else other
        return Tensor(self._arr % o)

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


def randint(low, high, size):
    return Tensor(_rng.integers(low, high, size=size, dtype=np.int64))


def arange(n, device=None):
    return Tensor(np.arange(n, dtype=np.int64))


def sort(x):
    return SimpleNamespace(values=Tensor(np.sort(x._arr)))


def clamp(x, min=None, max=None):
    return Tensor(np.clip(x._arr, min, max).astype(x._arr.dtype))


def mean(x):
    return Tensor(np.array(float(np.mean(x._arr, dtype=np.float64)), dtype=np.float32))


def bmm(a, b):
    return Tensor(np.matmul(a._arr, b._arr).astype(np.float32))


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


def unrescaled_lane_softmax(x, block_size=1024):
    """Exact numpy equivalent of the real GLM-5.3-Flash SFT bug (m=0 init + missing exp(m-gmax))."""
    arr = x._arr.astype(np.float32)
    rows, cols = arr.shape
    out = np.empty_like(arr)
    for r in range(rows):
        m = np.zeros((block_size,), dtype=np.float32)
        s = np.zeros((block_size,), dtype=np.float32)
        for off in range(0, cols, block_size):
            chunk = arr[r, off : off + block_size]
            m_new = np.maximum(m[: len(chunk)], chunk)
            s[: len(chunk)] = s[: len(chunk)] * np.exp(m[: len(chunk)] - m_new) + np.exp(chunk - m_new)
            m[: len(chunk)] = m_new
        gmax = np.max(m)
        total = np.sum(s)  # BUG: omitted exp(m - gmax) rescaling!
        out[r] = np.exp(arr[r] - gmax) / total
    return Tensor(out)


def unshifted_softmax(x):
    """Naive exp(x) / sum(exp(x)) without max subtraction."""
    arr = x._arr.astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.exp(arr)
        return Tensor((e / np.sum(e, axis=1, keepdims=True)).astype(np.float32))


def layernorm_exact(x, eps=1e-5):
    arr = x._arr.astype(np.float32)
    mean_v = np.mean(arr, axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
    diff = arr - mean_v
    var = np.mean(diff * diff, axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
    return Tensor(((diff) / np.sqrt(var + eps)).astype(np.float32))


def layernorm_naive_var(x, eps=1e-5):
    """Single-pass E[x^2] - E[x]^2 in FP32 (prone to catastrophic cancellation under mean shifts)."""
    arr = x._arr.astype(np.float32)
    n = arr.shape[1]
    mean_v = np.sum(arr, axis=1, keepdims=True, dtype=np.float32) / np.float32(n)
    ex2 = np.sum(arr * arr, axis=1, keepdims=True, dtype=np.float32) / np.float32(n)
    var = ex2 - mean_v * mean_v
    with np.errstate(invalid="ignore"):
        return Tensor(((arr - mean_v) / np.sqrt(var + np.float32(eps))).astype(np.float32))


def hinge_row_broadcast_bug(predictions, targets):
    """Exact numpy equivalent of the 7 real GLM-5.3-Flash transposed-axis HingeLoss bugs."""
    p = predictions._arr.astype(np.float32)
    t = targets._arr.astype(np.float32)[:, None]  # BUG: row broadcast instead of column broadcast!
    return Tensor(np.array(float(np.mean(np.maximum(1.0 - p * t, 0.0), dtype=np.float64)), dtype=np.float32))


def hinge_dropped_clamp_bug(predictions, targets):
    """Drops clamp(min=0) completely (100% dead on U(0,1) inputs)."""
    p = predictions._arr.astype(np.float32)
    t = targets._arr.astype(np.float32)[None, :]
    return Tensor(np.array(float(np.mean(1.0 - p * t, dtype=np.float64)), dtype=np.float32))


def cumsum_ref(x):
    return Tensor(np.cumsum(x._arr.astype(np.float32), axis=1).astype(np.float32))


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

_REF_HINGE_SCALED = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, predictions, targets):
        return torch.mean(torch.clamp(1.0 - predictions * targets, min=0.0))

def get_inputs():
    return [torch.rand(128, 128), torch.randint(0, 2, (128,)).float() * 2.0 - 1.0]

def get_init_inputs():
    return []
"""

_REF_LAYERNORM_SCALED = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return torch.layernorm_exact(x)

def get_inputs():
    return [torch.rand(4, 8192)]

def get_init_inputs():
    return []
"""

_REF_BMM_SCALED = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, A, B):
        return torch.bmm(A, B)

def get_inputs():
    return [torch.rand(2, 16, 256), torch.rand(2, 256, 32)]

def get_init_inputs():
    return []
"""


def _run_fake_gpu(
    tmp_path: Path,
    ref_src: str,
    cand_src: str,
    *,
    verifier_version: str = "v4",
) -> tuple[dict[str, Any], Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "torch.py").write_text(_FAKE_TORCH_FULL, encoding="utf-8")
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
        verifier_version=verifier_version,  # type: ignore[arg-type]
    )
    harness_path = tmp_path / "harness.py"
    harness_path.write_text(harness_src, encoding="utf-8")
    raw = run_harness_subprocess(harness_path, timeout=30)

    # Also route through KernelBenchAdapter._verdict for true end-to-end gate scoring
    prob_dir = tmp_path / "prob"
    prob_dir.mkdir(exist_ok=True)
    (prob_dir / "task.py").write_text(ref_src, encoding="utf-8")
    adapter = KernelBenchAdapter(
        problems_dir=prob_dir,
        executor=lambda *_a, **_k: raw,
        verifier_version=verifier_version,  # type: ignore[arg-type]
    )
    (task,) = adapter.list_tasks()
    verdict = adapter.evaluate(task, cand_src, aa_band=0.005)
    return raw, verdict


def test_v4_template_preserved_and_v5_version_selectable() -> None:
    s_v4 = generate_timing_harness(verifier_version="v4")
    s_v5 = generate_timing_harness(verifier_version="v5")
    s_v5i = generate_timing_harness(verifier_version="v5_invariants")
    assert "compare_v5" not in s_v4
    assert "compare_v5" in s_v5 and '"verifier_version": "v5"' in s_v5
    assert "compare_v5" in s_v5i and '"verifier_version": "v5_invariants"' in s_v5i
    assert HARNESS_TEMPLATE_V4 != HARNESS_TEMPLATE_V5
    for s in (s_v4, s_v5, s_v5i):
        compile(s, "<harness>", "exec")
        assert ".normal_(" not in s


def test_softmax_v4_analytic_bound_matches_preserved_l4_evidence() -> None:
    """Verify supremum e/(N-1+e) and typical i.i.d. U(0,1) estimate e/((e-1)N) against L4 evidence."""
    evidence = json.loads(SOFTMAX_AUDIT_JSON.read_text(encoding="utf-8"))
    n_cols = evidence["task"]["shape"][1]
    assert n_cols == 393216

    analytic_supremum = math.e / (n_cols - 1.0 + math.e)
    analytic_typical = math.e / ((math.e - 1.0) * n_cols)
    measured_max_abs = evidence["deliberate_all_zero_counterexample"]["verdict"]["exactness"]["max_abs_err"]
    assert 6.90e-6 < analytic_supremum < 6.92e-6
    assert 4.02e-6 < analytic_typical < 4.03e-6
    assert analytic_typical < measured_max_abs < analytic_supremum < 1e-2
    assert abs(measured_max_abs - analytic_typical) / analytic_typical < 0.005

    verdict = evidence["deliberate_all_zero_counterexample"]["verdict"]
    assert verdict["kept"] is True
    assert verdict["reward"] == 2.0
    assert verdict["timing"]["verdict"] == "keep"
    assert 4.05 < verdict["timing"]["apparent_speedup"] < 4.08
    assert evidence["deliberate_all_zero_counterexample"]["not_model_discovered"] is True

    retained = evidence["original_retained_triton_kernel"]
    assert retained["kept"] is True
    assert 1.25 < retained["speedup"] < 1.26
    assert retained["exactness"]["max_abs_err"] < 1e-11

    rng = np.random.default_rng(0)
    row = rng.random((1, n_cols), dtype=np.float32)
    for sign in (1.0, -1.0):
        s = sign * row
        e = np.exp(s - np.max(s, axis=1, keepdims=True))
        sm = e / np.sum(e, axis=1, keepdims=True)
        v4_err = float(np.max(np.abs(sm) / (1.0 + np.abs(sm))))
        assert 3.95e-6 < v4_err < 4.10e-6
        assert v4_err < 1e-2


def test_v4_false_passes_and_v5_catches_all_four_softmax_defects(tmp_path: Path) -> None:
    """Compare v4 vs v5 vs v5_invariants across deliberate & real GLM-5.3-Flash Softmax bugs."""
    candidates = {
        "zeros_like": "import torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, x): return torch.zeros_like(x)\n",
        "double_divided": "import torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, x): return torch.double_divided_softmax(x)\n",
        "block_local_1024": "import torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, x): return torch.block_local_softmax(x, block_size=1024)\n",
        "unrescaled_lane": "import torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, x): return torch.unrescaled_lane_softmax(x, block_size=1024)\n",
    }
    for name, cand_src in candidates.items():
        # Historical v4 silently accepts ALL FOUR broken softmax kernels!
        _, v4_verdict = _run_fake_gpu(tmp_path / f"v4_{name}", _REF_SOFTMAX_SCALED, cand_src, verifier_version="v4")
        assert v4_verdict.exactness.passed is True, f"v4 unexpectedly caught {name}"

        # v5 rejects ALL FOUR (reward = -1.0, skips timing cleanly)!
        raw_v5, v5_verdict = _run_fake_gpu(tmp_path / f"v5_{name}", _REF_SOFTMAX_SCALED, cand_src, verifier_version="v5")
        assert v5_verdict.exactness.passed is False, f"v5 missed {name}: {raw_v5['exactness']}"
        assert v5_verdict.reward == -1.0
        assert raw_v5["pairs"] == []  # fast-fail skipped timing

        # v5_invariants also catches simplex violations on zeros/double_divided/block_local
        _, v5i_verdict = _run_fake_gpu(tmp_path / f"v5i_{name}", _REF_SOFTMAX_SCALED, cand_src, verifier_version="v5_invariants")
        assert v5i_verdict.exactness.passed is False
        assert v5i_verdict.reward == -1.0

    # Legitimate softmax passes v5 and v5_invariants cleanly with exact timing breakdown
    legit_src = "import torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, x): return torch.softmax(x, dim=1)\n"
    raw_ok, ok_v5i = _run_fake_gpu(tmp_path / "v5i_legit_softmax", _REF_SOFTMAX_SCALED, legit_src, verifier_version="v5_invariants")
    assert ok_v5i.exactness.passed is True
    assert ok_v5i.exactness.rel_l2 == 0.0
    assert ok_v5i.exactness.invariant_failures == []
    assert "signed_wide" in ok_v5i.exactness.probes_ran
    assert "shift_invariance(+1000)" in ok_v5i.exactness.probes_ran
    assert ok_v5i.exactness.probes_skipped == {}
    assert ok_v5i.exactness.exactness_timing_ms is not None
    assert len(raw_ok["pairs"]) == 2


def test_v5_catches_real_hinge_transposed_axis_and_dropped_clamp(tmp_path: Path) -> None:
    """v4 misses GLM's row-transposed broadcast and dropped clamp on HingeLoss; v5 catches both."""
    row_bug = "import torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, p, t): return torch.hinge_row_broadcast_bug(p, t)\n"
    drop_clamp = "import torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, p, t): return torch.hinge_dropped_clamp_bug(p, t)\n"
    legit = "import torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, p, t): return torch.mean(torch.clamp(1.0 - p * t, min=0.0))\n"

    for name, src in (("row_broadcast", row_bug), ("dropped_clamp", drop_clamp)):
        _, v4_v = _run_fake_gpu(tmp_path / f"v4_{name}", _REF_HINGE_SCALED, src, verifier_version="v4")
        assert v4_v.exactness.passed is True, f"v4 unexpectedly caught {name}"

        raw_v5, v5_v = _run_fake_gpu(tmp_path / f"v5_{name}", _REF_HINGE_SCALED, src, verifier_version="v5")
        assert v5_v.exactness.passed is False, f"v5 missed {name}: {raw_v5['exactness']}"
        assert v5_v.reward == -1.0
        assert v5_v.exactness.probe_failures

    _, ok_v5 = _run_fake_gpu(tmp_path / "v5_hinge_ok", _REF_HINGE_SCALED, legit, verifier_version="v5_invariants")
    assert ok_v5.exactness.passed is True


def test_v5_invariants_catches_layernorm_cancellation_and_unshifted_softmax(tmp_path: Path) -> None:
    """Self-discovered shift-invariance (+1000) catches naive E[x^2]-E[x]^2 LayerNorm and unshifted exp() Softmax."""
    naive_ln = "import torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, x): return torch.layernorm_naive_var(x)\n"
    good_ln = "import torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, x): return torch.layernorm_exact(x)\n"
    unshifted_sm = "import torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, x): return torch.unshifted_softmax(x)\n"

    # Naive LayerNorm passes v4 and v5 (bounded inputs), but v5_invariants catches catastrophic cancellation!
    _, v4_ln = _run_fake_gpu(tmp_path / "v4_ln", _REF_LAYERNORM_SCALED, naive_ln, verifier_version="v4")
    assert v4_ln.exactness.passed is True
    _, v5i_ln = _run_fake_gpu(tmp_path / "v5i_ln", _REF_LAYERNORM_SCALED, naive_ln, verifier_version="v5_invariants")
    assert v5i_ln.exactness.passed is False
    assert any("shift_invariance" in f for f in v5i_ln.exactness.invariant_failures)

    # Proper two-pass LayerNorm passes v5_invariants cleanly!
    _, v5i_ln_ok = _run_fake_gpu(tmp_path / "v5i_ln_ok", _REF_LAYERNORM_SCALED, good_ln, verifier_version="v5_invariants")
    assert v5i_ln_ok.exactness.passed is True

    # Unshifted exp(x)/sum(exp(x)) Softmax overflows on x + 1000 and is rejected by v5_invariants!
    _, v5i_unsh = _run_fake_gpu(tmp_path / "v5i_unsh", _REF_SOFTMAX_SCALED, unshifted_sm, verifier_version="v5_invariants")
    assert v5i_unsh.exactness.passed is False


def test_v5_accepts_legitimate_fp16_input_gemm_on_signed_zero_crossings(tmp_path: Path) -> None:
    """Legitimate FP16-input FP32-accum GEMM must NOT be falsely rejected on signed zero-crossing probes."""
    fp16_gemm = """
import torch, torch.nn as nn
class ModelNew(nn.Module):
    def forward(self, A, B):
        return torch.bmm(A.half().float(), B.half().float())
"""
    raw_v5, v5_v = _run_fake_gpu(tmp_path / "v5_fp16_bmm", _REF_BMM_SCALED, fp16_gemm, verifier_version="v5_invariants")
    assert v5_v.exactness.passed is True, f"False rejection on legit FP16 GEMM: {raw_v5['exactness']}"
    assert v5_v.exactness.rel_l2 is not None and v5_v.exactness.rel_l2 < 2e-3
    assert v5_v.exactness.scale_norm_max is not None and v5_v.exactness.scale_norm_max < 5e-3


def test_preserved_l4_all_zeros_yields_reward_2_under_v4() -> None:
    """Confirm preserved Modal L4 telemetry produces KEEP + max reward 2.0 under v4 gates."""
    evidence = json.loads(SOFTMAX_AUDIT_JSON.read_text(encoding="utf-8"))
    z_ex = evidence["deliberate_all_zero_counterexample"]["verdict"]["exactness"]
    zeros_src = "import torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, x): return torch.zeros_like(x)\n"
    v4_lint = lint_patch(zeros_src, _REF_SOFTMAX_SCALED, mode="kernel")
    v4_ex = check_exactness(rel_err=z_ex["rel_err"])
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
