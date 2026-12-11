from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from infer_climb.benchmarks.iso_bench import IsoBenchAdapter
from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter, generate_timing_harness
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
