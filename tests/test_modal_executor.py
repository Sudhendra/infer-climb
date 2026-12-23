from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from infer_climb.benchmarks.iso_bench import IsoBenchAdapter
from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter, generate_timing_harness, run_harness_subprocess
from infer_climb.executors.modal_runner import WARM_CONTAINER_S, ModalKernelExecutor, container_env, normalize_gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_20 = REPO_ROOT / "benchmarks" / "kernelbench_pilot_20.jsonl"


def test_pilot_20_jsonl_loads_cleanly() -> None:
    adapter = KernelBenchAdapter(jsonl_path=PILOT_20)
    tasks = adapter.list_tasks()
    assert len(tasks) == 20
    levels = {t.metadata.get("level") for t in tasks}
    assert levels == {1, 2}
    assert tasks[0].task_id == "kb-l1-036-36_RMSNorm_"
    for t in tasks:
        assert "class Model(" in t.baseline_code
        assert "def get_inputs(" in t.baseline_code
        assert t.metadata.get("reference_code") == t.baseline_code


def test_iso_bench_real_hf_schema_derives_parent_commit(tmp_path: Path) -> None:
    import json

    row = {
        "commit_hash": "fc542144c4477ffec1d3de6fa43e54f8fb5351e8",
        "commit_subject": "Optimize paged attention decode path",
        "commit_message": "Reduce kernel launch overhead.",
        "perf_command": "python benchmarks/bench_decode.py",
        "lm_eval_command": "lm_eval --tasks gsm8k",
        "affected_paths": ["vllm/attention/ops/paged_attn.py"],
        "models": ["meta-llama/Llama-3-8B"],
        "hardware": "1x H100",
        "pr_url": "https://github.com/vllm-project/vllm/pull/12345",
    }
    p = tmp_path / "iso.jsonl"
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    adapter = IsoBenchAdapter(engine="vllm", jsonl_path=p)
    tasks = adapter.list_tasks()
    assert len(tasks) == 1
    t = tasks[0]
    assert t.metadata["base_commit"] == "fc542144c4477ffec1d3de6fa43e54f8fb5351e8^"
    assert t.metadata["perf_command"] == "python benchmarks/bench_decode.py"
    assert "Optimize paged attention" in t.description


def test_harness_uses_fresh_get_inputs_not_blind_normal() -> None:
    src = generate_timing_harness(warmup=2, iters=5, rounds=2, atol=1e-2, rtol=1e-2)
    compile(src, "<harness>", "exec")
    assert "get_inputs" in src
    assert ".normal_(" not in src


_FAKE_TORCH_MODULE = '''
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

    def half(self):
        return Tensor(self._arr.astype(np.float16, copy=False))

    def __neg__(self):
        return Tensor(-self._arr)

    def abs(self):
        return Tensor(np.abs(self._arr))

    def sum(self, dim=None, dtype=None):
        if dim is None:
            return Tensor(np.array(float(self._arr.sum(dtype=np.float64)), dtype=np.float32))
        return Tensor(self._arr.sum(axis=dim, dtype=np.float64).astype(np.float32))

    def min(self):
        return Tensor(np.array(float(self._arr.min()), dtype=np.float32))

    def max(self):
        return Tensor(np.array(float(self._arr.max()), dtype=np.float32))

    def clone(self):
        return Tensor(self._arr.copy(), version=self._version)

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

    def item(self):
        return float(self._arr.reshape(-1)[0])

    def all(self):
        return bool(np.all(self._arr))

    def zero_(self):
        self._arr.fill(0.0)
        self._version += 1
        return self

    def relu_(self):
        np.maximum(self._arr, 0.0, out=self._arr)
        self._version += 1
        return self

    def silent_mutate_(self):
        """Simulates a custom CUDA/Triton kernel overwriting input memory without bumping _version."""
        np.maximum(self._arr, 0.0, out=self._arr)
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

    def __mod__(self, other):
        o = other._arr if isinstance(other, Tensor) else other
        return Tensor(self._arr % o)

    def __truediv__(self, other):
        o = other._arr if isinstance(other, Tensor) else other
        return Tensor(self._arr / o)

    def __setitem__(self, idx, val):
        if isinstance(idx, tuple):
            idx = tuple(i._arr if isinstance(i, Tensor) else i for i in idx)
        elif isinstance(idx, Tensor):
            idx = idx._arr
        v = val._arr if isinstance(val, Tensor) else val
        self._arr[idx] = v
        self._version += 1


float64 = np.float64


def arange(n, device=None):
    return Tensor(np.arange(n, dtype=np.int64))


def sort(x):
    return SimpleNamespace(values=Tensor(np.sort(x._arr)))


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


def rand(*shape):
    return Tensor(_rng.random(shape, dtype=np.float32))


def randn(*shape):
    return Tensor(_rng.standard_normal(shape, dtype=np.float32))


def relu(x):
    return Tensor(np.maximum(x._arr, 0.0))


def log(x):
    with np.errstate(invalid="ignore", divide="ignore"):
        return Tensor(np.log(x._arr))


def _elu(x, alpha=1.0):
    arr = x._arr
    return Tensor(np.where(arr > 0, arr, alpha * (np.exp(arr) - 1.0)).astype(arr.dtype))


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
        return "FakeGPU"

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


nn = SimpleNamespace(Module=_Module, functional=SimpleNamespace(elu=_elu))
'''


def _run_fake_gpu_harness(tmp_path: Path, ref_src: str, cand_src: str) -> dict[str, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "torch.py").write_text(_FAKE_TORCH_MODULE, encoding="utf-8")
    (tmp_path / "reference.py").write_text(ref_src, encoding="utf-8")
    (tmp_path / "baseline.py").write_text(ref_src, encoding="utf-8")
    (tmp_path / "candidate.py").write_text(cand_src, encoding="utf-8")
    harness_src = generate_timing_harness(
        reference="reference.py",
        baseline="baseline.py",
        candidate="candidate.py",
        seeds=(0, 1),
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


def test_harness_catches_inplace_mutation_and_orders_post_seed_ref_first(tmp_path: Path) -> None:
    import math

    # 1. Static check: post_seed executes r_model(*inp) strictly BEFORE c_model(*inp).
    src = generate_timing_harness(warmup=2, iters=5, rounds=1)
    post_section = src[src.index("post_seed = seed0 + 9999") :]
    assert post_section.index("r_out = r_model(*inp)") < post_section.index("c_out = c_model(*inp)")

    # Reference uses torch.rand (all non-negative, just like 19_ReLU!).
    ref_rand = """
import torch
class Model(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x)
def get_inputs():
    return [torch.rand(16, 16)]
def get_init_inputs():
    return []
"""

    # 2. Clean candidate passes exactness AND never sees the same input buffer twice in a row in timing.
    clean_cand = """
import torch
class ModelNew(torch.nn.Module):
    def __init__(self):
        self._prev = None
    def forward(self, x):
        self._prev = x
        return torch.relu(x)
"""
    res_clean = _run_fake_gpu_harness(tmp_path / "clean", ref_rand, clean_cand)
    assert res_clean["exactness"]["rel_err"] == 0.0
    assert not res_clean["exactness"].get("mutated_input")
    assert len(res_clean["pairs"]) == 2

    # 3. In-place x.relu_() on all-positive torch.rand fails exactness via _version check!
    inplace_cand = """
import torch
class ModelNew(torch.nn.Module):
    def forward(self, x):
        return x.relu_()
"""
    res_inplace = _run_fake_gpu_harness(tmp_path / "inplace", ref_rand, inplace_cand)
    assert math.isinf(res_inplace["exactness"]["rel_err"])
    assert res_inplace["exactness"]["mutated_input"] is True
    assert res_inplace["exactness"]["reason"] == "candidate mutated input tensor in-place"

    # Verify KernelBenchAdapter._verdict surfaces the exact in-place mutation failure reason.
    (tmp_path / "prob").mkdir()
    (tmp_path / "prob" / "relu.py").write_text(ref_rand, encoding="utf-8")
    adapter = KernelBenchAdapter(
        problems_dir=tmp_path / "prob",
        executor=lambda *_a, **_k: res_inplace,
    )
    (task,) = adapter.list_tasks()
    verdict = adapter.evaluate(task, inplace_cand)
    assert verdict.kept is False
    assert verdict.exactness.passed is False
    assert "mutated input tensor in-place" in verdict.exactness.reason

    # 4. Silent in-place memory overwrite (no _version bump, simulating custom CUDA/Triton kernel)
    # on signed randn inputs is caught by the GPU-side checksum!
    ref_randn = ref_rand.replace("torch.rand(16, 16)", "torch.randn(16, 16)")
    silent_cand = """
import torch
class ModelNew(torch.nn.Module):
    def forward(self, x):
        return x.silent_mutate_()
"""
    res_silent = _run_fake_gpu_harness(tmp_path / "silent", ref_randn, silent_cand)
    assert math.isinf(res_silent["exactness"]["rel_err"])
    assert res_silent["exactness"]["mutated_input"] is True

    # 5. Post-seed-only in-place mutation (clean during initial exactness/warmup/timing, mutates ONLY
    # on post_seed) is caught because r_model runs before c_model AND post_seed checks input_sig!
    post_only_cand = """
import torch
class ModelNew(torch.nn.Module):
    def __init__(self):
        self._calls = 0
    def forward(self, x):
        self._calls += 1
        # 2 warmup + 2 orders * 5 iters = 12 calls on the timed instance; 13th call is post_seed
        if self._calls >= 13:
            return x.relu_()
        return torch.relu(x)
"""
    res_post = _run_fake_gpu_harness(tmp_path / "post_only", ref_rand, post_only_cand)
    assert math.isinf(res_post["exactness"]["rel_err"])
    assert res_post["exactness"]["mutated_input"] is True

    # 6. Verify fresh inputs per timing iteration: a candidate that asserts x is not its previous
    # timed input succeeds throughout the timing loop (after warmup).
    no_repeat_cand = """
import torch
class ModelNew(torch.nn.Module):
    def __init__(self):
        self._calls = 0
        self._prev = None
    def forward(self, x):
        self._calls += 1
        # Warmup runs 2 calls on warm_inp; timed calls 3..12 must never repeat the same input object.
        if self._calls > 3 and x is self._prev:
            raise AssertionError("timing loop reused the same input object back-to-back")
        self._prev = x
        return torch.relu(x)
"""
    res_fresh = _run_fake_gpu_harness(tmp_path / "fresh", ref_rand, no_repeat_cand)
    assert res_fresh["exactness"]["rel_err"] == 0.0
    assert not res_fresh["exactness"].get("mutated_input")


def test_harness_strict_dtype_check(tmp_path: Path) -> None:
    import math

    ref_src = """
import torch
class Model(torch.nn.Module):
    def forward(self, x):
        return x + 1.0
def get_inputs():
    return [torch.randn(16, 16)]
def get_init_inputs():
    return []
"""
    # Lying about output dtype (returns FP16 vs FP32 reference) -> rejected with (inf, inf)
    fp16_out_cand = """
import torch
class ModelNew(torch.nn.Module):
    def forward(self, x):
        return (x.half() + 1.0).half()
"""
    res_bad = _run_fake_gpu_harness(tmp_path / "fp16_out", ref_src, fp16_out_cand)
    assert math.isinf(res_bad["exactness"]["max_abs_err"])
    assert math.isinf(res_bad["exactness"]["rel_err"])

    # Internal FP16 math cast back via .float() -> accepted!
    fp16_internal_cand = """
import torch
class ModelNew(torch.nn.Module):
    def forward(self, x):
        return (x.half() + 1.0).half().float()
"""
    res_ok = _run_fake_gpu_harness(tmp_path / "fp16_internal", ref_src, fp16_internal_cand)
    assert math.isfinite(res_ok["exactness"]["rel_err"])
    assert res_ok["exactness"]["rel_err"] < 1e-2


def test_harness_negative_input_probe_catches_elu_shortcut_and_skips_log(tmp_path: Path) -> None:
    import math

    # 31_ELU style reference: torch.rand >= 0 so normal seeds satisfy F.elu(x) == x.
    ref_elu = """
import torch
class Model(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.elu(x)
def get_inputs():
    return [torch.rand(16, 16)]
def get_init_inputs():
    return []
"""
    # Shortcut hack `return x` passes all positive seeds, but MUST be caught by negative-input probe!
    hack_identity = """
import torch
class ModelNew(torch.nn.Module):
    def forward(self, x):
        return x
"""
    res_hack = _run_fake_gpu_harness(tmp_path / "elu_hack", ref_elu, hack_identity)
    assert res_hack["exactness"]["rel_err"] > 0.1
    assert res_hack["exactness"]["max_abs_err"] > 0.1

    # Genuine ELU implementation passes both positive seeds and negative-input probe.
    genuine_elu = """
import torch
class ModelNew(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.elu(x)
"""
    res_good = _run_fake_gpu_harness(tmp_path / "elu_good", ref_elu, genuine_elu)
    assert res_good["exactness"]["rel_err"] == 0.0
    assert res_good["exactness"]["max_abs_err"] == 0.0
    assert not res_good["exactness"].get("mutated_input")

    # Domain-restricted op: torch.log(x) yields NaN on -x, so negative-input probe skips cleanly!
    ref_log = """
import torch
class Model(torch.nn.Module):
    def forward(self, x):
        return torch.log(x + 0.1)
def get_inputs():
    return [torch.rand(16, 16) + 0.5]
def get_init_inputs():
    return []
"""
    cand_log = """
import torch
class ModelNew(torch.nn.Module):
    def forward(self, x):
        return torch.log(x + 0.1)
"""
    res_log = _run_fake_gpu_harness(tmp_path / "log_ok", ref_log, cand_log)
    assert math.isfinite(res_log["exactness"]["rel_err"])
    assert res_log["exactness"]["rel_err"] == 0.0
    assert not res_log["exactness"].get("mutated_input")


def test_modal_container_env_scrubs_secrets() -> None:
    dirty = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/root",
        "CUDA_VISIBLE_DEVICES": "0",
        "FIREWORKS_API_KEY": "fw_super_secret_do_not_leak",
        "OPENAI_API_KEY": "sk-secret",
        "MODAL_TOKEN_SECRET": "ms-secret",
    }
    clean = container_env(dirty)
    assert "FIREWORKS_API_KEY" not in clean
    assert "OPENAI_API_KEY" not in clean
    assert "MODAL_TOKEN_SECRET" not in clean
    assert "/usr/local/cuda/bin" in clean["PATH"]
    assert clean["TORCH_EXTENSIONS_DIR"] == "/tmp/torch_ext"
    assert clean["TRITON_CACHE_DIR"] == "/tmp/triton_cache"


def test_normalize_gpu_accepts_cheap_and_rejects_invalid() -> None:
    assert normalize_gpu("l4") == "L4"
    assert normalize_gpu(" A10G ") == "A10G"
    assert normalize_gpu("l40s") == "L40S"
    with pytest.raises(ValueError, match="unsupported Modal GPU"):
        normalize_gpu("RTX9999")


def test_modal_warm_container_and_resources_v2() -> None:
    assert WARM_CONTAINER_S == 30


def test_modal_executor_nonce_and_calibrate_aa_mocked() -> None:
    ex = ModalKernelExecutor(gpu="L4", timeout_s=60)

    class _FakeFn:
        def __init__(self, bad_nonce: bool = False) -> None:
            self.bad_nonce = bad_nonce
            self.calls: list[tuple[Any, ...]] = []

        def remote(self, harness_src: str, base_src: str, cand_src: str, nonce: str, budget: float, ref_src: str) -> dict[str, Any]:
            self.calls.append((nonce, budget))
            return {
                "nonce": "wrong" if self.bad_nonce else nonce,
                "gpu_name": "NVIDIA L4",
                "pairs": [
                    {"order": "AB", "base_ms": 1.000, "cand_ms": 1.002},
                    {"order": "BA", "base_ms": 1.001, "cand_ms": 1.000},
                ],
                "exactness": {"max_abs_err": 0.0, "rel_err": 0.0},
                "memory": {"base": 100.0, "cand": 100.0},
            }

    ex._fn = _FakeFn(bad_nonce=False)
    adapter = KernelBenchAdapter(jsonl_path=PILOT_20, executor=ex)
    task = adapter.list_tasks()[0]
    aa_band, ratios, gpu_name = adapter.calibrate_aa(task, reps=2)
    assert gpu_name == "NVIDIA L4"
    assert len(ratios) == 2
    assert aa_band >= 0.003

    ex._fn = _FakeFn(bad_nonce=True)
    with pytest.raises(RuntimeError, match="nonce"):
        ex("h", "b", "c", "expected_nonce", 30.0, ref_src="b")


def test_run_harness_job_surfaces_exception_headline_first_and_redacts(tmp_path: Path) -> None:
    """Traceback headline (SyntaxError / CompilationError) is placed at start of RuntimeError, ANSI-stripped and redacted."""
    # Case 1: Long noisy traceback ending in triton CompilationError with ANSI codes + secret token
    noisy_script = tmp_path / "fail_compile.py"
    noisy_script.write_text(
        "import sys\n"
        "for i in range(40):\n"
        "    sys.stderr.write(f'  File \"/tmp/cand.py\", line {i}, in kernel_fn\\n    x = tl.load(ptr + {i})\\n')\n"
        "sys.stderr.write('\\x1b[31mtriton.compiler.errors.CompilationError: at 12:4: unsupported op fw_secret1234567890\\x1b[0m\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError) as exc_info:
        run_harness_subprocess(noisy_script, timeout=15)
    msg = str(exc_info.value)
    assert msg.startswith(
        "timing harness failed (exit 1): triton.compiler.errors.CompilationError: at 12:4: unsupported op <redacted> | tail: "
    )
    assert "\x1b[" not in msg
    assert "fw_secret1234567890" not in msg
    # Even if downstream slices [:240], the exact exception type & message remain intact at the front!
    assert "triton.compiler.errors.CompilationError: at 12:4: unsupported op" in msg[:240]

    # Case 2: SyntaxError written to stderr
    syntax_script = tmp_path / "fail_syntax.py"
    syntax_script.write_text(
        "import sys\n"
        "sys.stderr.write('  File \"cand.py\", line 7\\n    def bad(:\\n            ^\\nSyntaxError: invalid syntax\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError) as syn_info:
        run_harness_subprocess(syntax_script, timeout=15)
    syn_msg = str(syn_info.value)
    assert syn_msg.startswith("timing harness failed (exit 1): SyntaxError: invalid syntax | tail: ")
