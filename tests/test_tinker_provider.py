"""Unit tests for Tinker provider support across RL, SFT, and eval sampler clients."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import tinker
import tinker.types as tinker_types

from infer_climb.cli import _make_llm
from infer_climb.train import fireworks_rl, fireworks_sft, sampler_client
from infer_climb.train.fireworks_smoke import DEFAULT_HF_TOKENIZER, INKLING_HF_TOKENIZER
from infer_climb.train.sampler_client import TinkerSamplerLLMClient, parse_tinker_uri


class _Future:
    def __init__(self, val: Any) -> None:
        self._val = val

    def result(self, timeout: float | None = None) -> Any:  # noqa: ARG002
        return self._val


class _CharTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> Any:  # noqa: ARG002
        return SimpleNamespace(ids=[ord(c) for c in text] or [1])

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:  # noqa: ARG002
        return "".join(chr(int(i)) for i in ids)


class _CharTmpl:
    def render(self, messages: list[dict[str, str]], add_generation_prompt: bool = False, **_kw: Any) -> str:
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)


def test_parse_tinker_uri_variants() -> None:
    assert parse_tinker_uri("tinker://run-123/weights/rl-final") == (
        "tinker://run-123/weights/rl-final",
        None,
    )
    assert parse_tinker_uri("tinker://run-123/weights/rl-final", hf_tokenizer="inkling") == (
        "tinker://run-123/weights/rl-final",
        INKLING_HF_TOKENIZER,
    )
    assert parse_tinker_uri("tinker://inkling::run-123/weights/rl-final") == (
        "tinker://run-123/weights/rl-final",
        INKLING_HF_TOKENIZER,
    )
    assert parse_tinker_uri("tinker://glm::run-123/weights/rl-final") == (
        "tinker://run-123/weights/rl-final",
        DEFAULT_HF_TOKENIZER,
    )
    assert parse_tinker_uri("tinker://base::thinkingmachines/Inkling-2-Small") == (
        "thinkingmachines/Inkling-2-Small",
        INKLING_HF_TOKENIZER,
    )


def test_tinker_datum_construction_uses_real_tinker_types() -> None:
    d_rl = fireworks_rl.build_rl_datum(
        [10, 20, 30],
        [40, 50],
        [-0.2, -0.3],
        1.5,
        types_mod=tinker_types,
    )
    assert isinstance(d_rl, tinker_types.Datum)
    assert d_rl.model_input.to_ints() == [10, 20, 30, 40]
    assert d_rl.loss_fn_inputs["target_tokens"].to_numpy().tolist() == [20, 30, 40, 50]
    assert d_rl.loss_fn_inputs["advantages"].to_numpy().tolist() == pytest.approx([0.0, 0.0, 1.5, 1.5])

    enc = fireworks_sft.encode_sft_record(
        _CharTok(),
        _CharTmpl(),
        9999,
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello world"},
                {"role": "assistant", "content": "ok done"},
            ]
        },
        types_mod=tinker_types,
    )
    assert enc is not None
    d_sft, n_in, n_resp = enc
    assert isinstance(d_sft, tinker_types.Datum)
    assert n_in > 0 and n_resp > 0
    assert int(d_sft.loss_fn_inputs["target_tokens"].to_numpy()[-1]) == 9999
    assert float(d_sft.loss_fn_inputs["weights"].to_numpy()[-1]) == 1.0


def test_tinker_sampler_client_and_cli_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {"closed": []}

    class _FakeSampler:
        def get_base_model(self) -> str:
            return "thinkingmachines/Inkling-2-Small"

        def sample(
            self,
            *,
            prompt: Any,
            num_samples: int,
            sampling_params: Any,
        ) -> _Future:
            assert isinstance(prompt, tinker_types.ModelInput)
            assert isinstance(sampling_params, tinker_types.SamplingParams)
            assert num_samples == 1
            captured["sampling_params"] = sampling_params
            reply = (
                "<|message_model|><|content_thinking|>check bound<|end_message|>"
                "<|message_model|><|content_text|><label>reject</label><|end_message|>"
                "<|content_model_end_sampling|>"
            )
            toks = [ord(c) for c in reply]
            seq = SimpleNamespace(tokens=toks, logprobs=[-0.1] * len(toks), stop_reason="stop")
            return _Future(SimpleNamespace(sequences=[seq], prompt_cache_hit_tokens=12))

    class _FakeServiceClient:
        def __init__(self, *, api_key: str | None = None) -> None:
            captured["api_key"] = api_key

        def create_sampling_client(
            self,
            *,
            model_path: str | None = None,
            base_model: str | None = None,
        ) -> _Future:
            captured["model_path"] = model_path
            captured["base_model"] = base_model
            return _Future(_FakeSampler())

        def close(self, status: str) -> _Future:
            captured["closed"].append(status)
            return _Future(None)

    monkeypatch.setattr(tinker, "ServiceClient", _FakeServiceClient)
    monkeypatch.setattr(
        sampler_client,
        "load_chat_tokenizer",
        lambda repo: (
            _CharTok(),
            _CharTmpl(),
            9999,
            ["<|content_model_end_sampling|>"],
            False,
            {"reasoning_effort": "low"},
        ),
    )
    monkeypatch.setenv("TINKER_API_KEY", "tk_test_key")

    llm = _make_llm(
        "tinker://run-abc/weights/rl-final",
        "https://api.openai.com/v1",
        None,
        reasoning_effort="low",
        hf_tokenizer=None,
    )
    assert isinstance(llm, TinkerSamplerLLMClient)
    assert llm.hf_tokenizer == INKLING_HF_TOKENIZER
    assert llm.family == "inkling"
    assert captured["api_key"] == "tk_test_key"
    assert captured["model_path"] == "tinker://run-abc/weights/rl-final"
    assert captured["base_model"] is None

    resp = llm.chat([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=64, seed=7)
    assert resp.text == "<label>reject</label>"
    assert resp.reasoning_content == "check bound"
    assert resp.finish_reason == "stop"
    assert resp.cached_tokens == 12

    llm.close()
    assert captured["closed"] == ["success"]


def test_tinker_rl_end_to_end_fresh_and_init_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Write tiny 2-task non-contaminated JSONL
    rl_data = tmp_path / "rl_tasks.jsonl"
    base_code = (
        "import torch\n"
        "import torch.nn as nn\n"
        "class Model(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x + 1\n"
        "def get_inputs():\n"
        "    return [torch.randn(4, 4)]\n"
        "def get_init_inputs():\n"
        "    return []\n"
    )
    tasks_rows = [
        {"task_id": "synthetic-l1-001", "level": 1, "problem_id": 901, "name": "syn1", "code": base_code},
        {"task_id": "synthetic-l2-002", "level": 2, "problem_id": 902, "name": "syn2", "code": base_code},
    ]
    rl_data.write_text("\n".join(json.dumps(r) for r in tasks_rows) + "\n", encoding="utf-8")

    state: dict[str, Any] = {
        "created_from_state": [],
        "created_lora": [],
        "fb_calls": [],
        "optim_calls": [],
        "saved_states": [],
        "saved_samplers": [],
        "ephemeral_samplers": 0,
        "closed": [],
        "promote_called": False,
    }

    cand_code = (
        "import torch\n"
        "import torch.nn as nn\n"
        "class ModelNew(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return torch.add(x, 1)\n"
    )
    sample_counter = {"n": 0}

    class _FakeTinkerSampler:
        def sample(self, *, prompt: Any, num_samples: int, sampling_params: Any) -> _Future:
            assert isinstance(prompt, tinker_types.ModelInput)
            assert isinstance(sampling_params, tinker_types.SamplingParams)
            assert num_samples == 1
            sample_counter["n"] += 1
            # Alternate between valid candidate and parse error to guarantee non-zero group variance!
            if sample_counter["n"] % 2 == 1:
                text = (
                    "<|message_model|><|content_thinking|>fuse<|end_message|>"
                    f"<|message_model|><|content_text|><hypothesis>h</hypothesis><bound>b</bound><code>\n{cand_code}</code><|end_message|>"
                )
            else:
                text = "<|message_model|><|content_text|>missing tags<|end_message|>"
            toks = [ord(c) for c in text]
            seq = SimpleNamespace(tokens=toks, logprobs=[-0.2] * len(toks), stop_reason="stop")
            return _Future(SimpleNamespace(sequences=[seq]))

    class _FakeTinkerTrainer:
        def get_info(self) -> Any:
            return SimpleNamespace(model_id="tinker-run-xyz")

        def save_weights_and_get_sampling_client(self) -> _Future:
            state["ephemeral_samplers"] += 1
            return _Future(_FakeTinkerSampler())

        def forward_backward(self, datums: list[Any], loss_fn: str) -> _Future:
            assert all(isinstance(d, tinker_types.Datum) for d in datums)
            state["fb_calls"].append((len(datums), loss_fn))
            return _Future(SimpleNamespace(metrics={"loss:sum": -0.5}))

        def optim_step(self, adam_params: Any) -> _Future:
            # Must NOT receive Fireworks-only grad_accumulation_normalization kwarg
            assert isinstance(adam_params, tinker_types.AdamParams)
            state["optim_calls"].append(float(adam_params.learning_rate))
            return _Future(SimpleNamespace(metrics={"grad_norm": 0.42}))

        def save_weights_for_sampler(self, name: str) -> _Future:
            path = f"tinker://run-xyz/sampler_weights/{name}"
            state["saved_samplers"].append(path)
            return _Future(SimpleNamespace(path=path))

        def save_state(self, name: str) -> _Future:
            path = f"tinker://run-xyz/weights/{name}"
            state["saved_states"].append(path)
            return _Future(SimpleNamespace(path=path))

    class _FakeTinkerServiceClient:
        def __init__(self, *, api_key: str | None = None) -> None:
            state["api_key"] = api_key

        def create_lora_training_client(self, **kwargs: Any) -> _Future:
            state["created_lora"].append(kwargs)
            return _Future(_FakeTinkerTrainer())

        def create_training_client_from_state(self, path: str) -> _Future:
            state["created_from_state"].append(path)
            return _Future(_FakeTinkerTrainer())

        def create_sampling_client(self, *, model_path: str) -> _Future:
            return _Future(_FakeTinkerSampler())

        def close(self, status: str) -> _Future:
            state["closed"].append(status)
            return _Future(None)

    class _FakeModalExecutor:
        def __init__(self, **kwargs: Any) -> None:
            self.mode = "mock"
            self.gpu = kwargs.get("gpu", "L4")

        def __enter__(self) -> "_FakeModalExecutor":
            return self

        def __exit__(self, *_: Any) -> None:
            pass

        def __call__(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {
                "pairs": [
                    {"order": "AB", "base_ms": 2.0, "cand_ms": 0.5},
                    {"order": "BA", "base_ms": 2.0, "cand_ms": 0.5},
                ],
                "exactness": {"max_abs_err": 0.0, "rel_err": 0.0},
                "peak_mem_mib": {"base": 100.0, "cand": 100.0},
                "gpu_name": "NVIDIA L4",
            }

    monkeypatch.setattr(tinker, "ServiceClient", _FakeTinkerServiceClient)
    monkeypatch.setattr(fireworks_rl, "ModalKernelExecutor", _FakeModalExecutor)
    monkeypatch.setattr(
        fireworks_rl,
        "load_chat_tokenizer",
        lambda repo: (
            _CharTok(),
            _CharTmpl(),
            9999,
            ["<|content_model_end_sampling|>"],
            False,
            {"reasoning_effort": "low"},
        ),
    )
    monkeypatch.setattr(
        fireworks_rl,
        "_promote_latest_checkpoint",
        lambda **_kw: state.__setitem__("promote_called", True),
    )
    monkeypatch.setenv("TINKER_API_KEY", "tk_rl_key")

    # 1. Fresh Tinker LoRA RL run (1 step, v4_ceiling)
    out_fresh = tmp_path / "rl_tinker_fresh"
    summary1 = fireworks_rl.main(
        [
            "--provider",
            "tinker",
            "--base-model",
            "thinkingmachines/Inkling-2-Small",
            "--data",
            str(rl_data),
            "--steps",
            "1",
            "--tasks-per-step",
            "1",
            "--group-size",
            "2",
            "--turns",
            "1",
            "--reward-profile",
            "v4_ceiling",
            "--promote-model-id",
            "should-be-skipped",
            "--out-dir",
            str(out_fresh),
        ]
    )
    assert summary1["provider"] == "tinker"
    assert summary1["reward_profile"] == "v4_ceiling"
    assert summary1["final_sampler_path"].startswith("tinker://")
    assert summary1["final_state_path"].startswith("tinker://")
    assert "promoted_model" not in summary1
    assert state["promote_called"] is False
    assert len(state["created_lora"]) == 1
    assert state["created_lora"][0]["base_model"] == "thinkingmachines/Inkling-2-Small"
    assert state["ephemeral_samplers"] == 1
    assert state["fb_calls"] == [(2, "cispo")]
    assert len(state["optim_calls"]) == 1
    assert state["closed"] == ["success"]
    assert (out_fresh / "summary.json").exists()

    # 2. Warm-start from --init-state tinker://...
    out_resume = tmp_path / "rl_tinker_resume"
    summary2 = fireworks_rl.main(
        [
            "--provider",
            "tinker",
            "--base-model",
            "thinkingmachines/Inkling-2-Small",
            "--init-state",
            "tinker://run-prev/weights/sft-state-final",
            "--data",
            str(rl_data),
            "--steps",
            "0",
            "--out-dir",
            str(out_resume),
        ]
    )
    assert summary2["warm_start_ok"] is True
    assert state["created_from_state"] == ["tinker://run-prev/weights/sft-state-final"]
    assert summary2["final_state_path"].startswith("tinker://")
    assert state["closed"] == ["success", "success"]

    # 3. Guardrails on invalid Fireworks-only flags with --provider tinker
    with pytest.raises(ValueError, match="init-adapter"):
        fireworks_rl.main(["--provider", "tinker", "--init-adapter", "accounts/x/models/y"])
    with pytest.raises(ValueError, match="serverless_smi"):
        fireworks_rl.main(["--provider", "tinker", "--sampler-backend", "serverless_smi"])
    with pytest.raises(ValueError, match="loss-fn"):
        fireworks_rl.main(["--provider", "tinker", "--loss-fn", "dapo"])


def test_tinker_sft_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train_file = tmp_path / "train.jsonl"
    val_file = tmp_path / "val.jsonl"
    rec = {
        "messages": [
            {"role": "system", "content": "You are a kernel engineer."},
            {"role": "user", "content": "Optimize fused elementwise op."},
            {"role": "assistant", "content": "<hypothesis>Fuse</hypothesis><code>pass</code>"},
        ]
    }
    train_file.write_text("\n".join(json.dumps(rec) for _ in range(3)) + "\n", encoding="utf-8")
    val_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    calls: dict[str, Any] = {"fb": 0, "opt": 0, "fwd": 0, "closed": []}

    class _FakeTrainer:
        def forward(self, batch: list[Any], loss_fn: str) -> _Future:
            assert all(isinstance(d, tinker_types.Datum) for d in batch)
            assert loss_fn == "cross_entropy"
            calls["fwd"] += 1
            return _Future(SimpleNamespace(metrics={"loss:sum": 20.0}))

        def forward_backward(self, batch: list[Any], loss_fn: str) -> _Future:
            assert all(isinstance(d, tinker_types.Datum) for d in batch)
            assert loss_fn == "cross_entropy"
            calls["fb"] += 1
            return _Future(SimpleNamespace(metrics={"loss:sum": 15.0}))

        def optim_step(self, adam_params: Any) -> _Future:
            assert isinstance(adam_params, tinker_types.AdamParams)
            calls["opt"] += 1
            return _Future(SimpleNamespace(metrics={}))

        def save_weights_for_sampler(self, name: str) -> _Future:
            return _Future(SimpleNamespace(path=f"tinker://sft-run/sampler_weights/{name}"))

        def save_state(self, name: str) -> _Future:
            return _Future(SimpleNamespace(path=f"tinker://sft-run/weights/{name}"))

    class _FakeServiceClient:
        def __init__(self, *, api_key: str | None = None) -> None:
            calls["api_key"] = api_key

        def create_lora_training_client(self, **kwargs: Any) -> _Future:
            calls["lora_kwargs"] = kwargs
            return _Future(_FakeTrainer())

        def close(self, status: str) -> _Future:
            calls["closed"].append(status)
            return _Future(None)

    monkeypatch.setattr(tinker, "ServiceClient", _FakeServiceClient)
    monkeypatch.setattr(
        fireworks_sft,
        "load_chat_tokenizer",
        lambda repo: (
            _CharTok(),
            _CharTmpl(),
            9999,
            ["<|content_model_end_sampling|>"],
            False,
            {"reasoning_effort": "low"},
        ),
    )
    monkeypatch.setenv("TINKER_API_KEY", "tk_sft_key")

    out_dir = tmp_path / "sft_tinker"
    summary = fireworks_sft.main(
        [
            "--provider",
            "tinker",
            "--base-model",
            "thinkingmachines/Inkling-2-Small",
            "--train",
            str(train_file),
            "--val",
            str(val_file),
            "--epochs",
            "1",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert summary["provider"] == "tinker"
    assert summary["final_state_path"] == "tinker://sft-run/weights/sft-state-final"
    assert summary["final_sampler_path"] == "tinker://sft-run/sampler_weights/sft-final"
    assert "promoted_model" not in summary
    assert calls["api_key"] == "tk_sft_key"
    assert calls["fb"] == 1
    assert calls["opt"] == 1
    assert calls["fwd"] >= 2  # step 0 + epoch end
    assert calls["closed"] == ["success"]
    disk_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert disk_summary["final_state_path"] == "tinker://sft-run/weights/sft-state-final"
    assert disk_summary["final_sampler_path"] == "tinker://sft-run/sampler_weights/sft-final"
