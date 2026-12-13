"""Unit tests for ServerlessSMISampler and ServerlessSMIRollingDeployer."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import fireworks.training.sdk as sdk
from infer_climb.benchmarks.base import TaskSpec
from infer_climb.train.fireworks_rl import (
    FIREWORKS_COMPLETIONS_URL,
    ServerlessSMIRollingDeployer,
    ServerlessSMISampler,
    _sample_one_turn,
    build_arg_parser,
    build_rl_datum,
    parse_keep_steps_arg,
    run_wave_rollouts,
)
from infer_climb.train.sampler_client import _strip_trailing_stops, split_reasoning_and_content
from infer_climb.verifier import ExactnessResult, KeepDecision, LintReport, StepVerdict


def _make_mock_client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# --------------------------------------------------------------------------- ServerlessSMISampler tests


def test_smi_sampler_exact_payload_and_response_parsing() -> None:
    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == FIREWORKS_COMPLETIONS_URL
        assert request.method == "POST"
        assert request.headers["Authorization"] == "Bearer fw-test-key"
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "text": "fast thought</think>final answer",
                        "finish_reason": "stop",
                        "logprobs": {
                            "token_ids": [101, 102, 103, 154820],
                            "token_logprobs": [-0.12, None, -0.45, -0.33],
                        },
                        "raw_output": {
                            "prompt_token_ids": [1, 2, 3],
                            "completion_token_ids": [101, 102, 103, 154820],
                        },
                    }
                ]
            },
        )

    client = _make_mock_client(handler)
    sampler = ServerlessSMISampler(
        model_name="accounts/train-wreck/models/infer-climb-glm53-restem-v3",
        api_key="fw-test-key",
        client=client,
        sleep_fn=lambda _: None,
    )

    comp_ids, comp_lps, finish_reason, text = sampler.sample_tokens(
        [1, 2, 3],
        max_tokens=256,
        temperature=0.8,
        top_p=1.0,
        stop_strings=["<|endoftext|>", "<|user|>"],
        seed=42,
    )

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req == {
        "model": "accounts/train-wreck/models/infer-climb-glm53-restem-v3",
        "prompt": [1, 2, 3],
        "max_tokens": 256,
        "temperature": 0.8,
        "top_p": 1.0,
        "logprobs": 1,
        "raw_output": True,
        "stop": ["<|endoftext|>", "<|user|>"],
        "seed": 42,
    }

    # Exact token_ids including EOS 154820; None logprob replaced with 0.0
    assert comp_ids == [101, 102, 103, 154820]
    assert comp_lps == pytest.approx([-0.12, 0.0, -0.45, -0.33])
    assert finish_reason == "stop"
    assert text == "fast thought</think>final answer"

    # Drop-in FiretitanSamplingClient-compatible .sample().result() interface
    res = sampler.sample(
        prompt=sdk.ModelInput.from_ints([1, 2, 3]),
        num_samples=1,
        sampling_params=sdk.SamplingParams(
            max_tokens=256,
            temperature=0.8,
            top_p=1.0,
            stop=["<|endoftext|>"],
            seed=7,
        ),
    ).result(timeout=30.0)
    assert len(res.sequences) == 1
    assert res.sequences[0].tokens == [101, 102, 103, 154820]
    assert res.sequences[0].logprobs == pytest.approx([-0.12, 0.0, -0.45, -0.33])
    assert res.sequences[0].stop_reason == "stop"
    assert res.sequences[0].text == "fast thought</think>final answer"


def test_smi_sampler_fallback_to_raw_output_completion_token_ids_and_length_finish() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "text": "partial reasoning",
                        "finish_reason": "length",
                        "logprobs": {
                            "token_logprobs": [-0.5, -0.25, -0.1],
                        },
                        "raw_output": {
                            "completion_token_ids": [50, 51, 52],
                        },
                    }
                ]
            },
        )

    sampler = ServerlessSMISampler(
        model_name="accounts/a/models/m",
        api_key="k",
        client=_make_mock_client(handler),
        sleep_fn=lambda _: None,
    )
    comp_ids, comp_lps, finish_reason = _sample_one_turn(
        sampler,
        [10, 20],
        max_tokens=3,
        temperature=0.7,
        top_p=1.0,
        stop_strings=["<|endoftext|>"],
        seed=99,
    )
    assert comp_ids == [50, 51, 52]
    assert comp_lps == pytest.approx([-0.5, -0.25, -0.1])
    assert finish_reason == "length"


@pytest.mark.parametrize(
    "payload,match",
    [
        ({"choices": []}, "empty choices"),
        (
            {"choices": [{"text": "", "logprobs": {"token_ids": [], "token_logprobs": []}}]},
            "empty completion token_ids",
        ),
        (
            {"choices": [{"text": "x", "logprobs": {"token_ids": [1, 2, 3], "token_logprobs": [-0.1, -0.2]}}]},
            "length mismatch",
        ),
        (
            {"choices": [{"text": "x", "logprobs": {"token_ids": [1, 2]}}]},
            "token_logprobs missing",
        ),
        (
            {
                "choices": [
                    {"text": "x", "logprobs": {"token_ids": [1, 2], "token_logprobs": [-0.1, float("nan")]}}
                ]
            },
            "non-finite",
        ),
    ],
)
def test_smi_sampler_raises_clean_runtime_error_on_malformed_or_mismatched_response(
    payload: dict[str, Any], match: str
) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, content=json.dumps(payload, allow_nan=True).encode("utf-8"))

    sleeps: list[float] = []
    sampler = ServerlessSMISampler(
        model_name="accounts/a/models/m",
        api_key="k",
        client=_make_mock_client(handler),
        sleep_fn=sleeps.append,
    )
    with pytest.raises(RuntimeError, match=match):
        _sample_one_turn(
            sampler,
            [1, 2, 3],
            max_tokens=32,
            temperature=0.8,
            top_p=1.0,
            stop_strings=[],
            seed=1,
        )
    # Must fail fast without retrying non-transient data corruption errors
    assert calls == 1
    assert sleeps == []


def test_smi_sampler_retries_transient_http_and_transport_errors_with_backoff() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, text="rate limited")
        if attempts == 2:
            raise httpx.ReadTimeout("simulated read timeout")
        if attempts == 3:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "text": "ok",
                        "finish_reason": "stop",
                        "logprobs": {"token_ids": [7, 154820], "token_logprobs": [-0.2, -0.05]},
                    }
                ]
            },
        )

    sampler = ServerlessSMISampler(
        model_name="accounts/a/models/m",
        api_key="k",
        max_retries=5,
        backoff_base_s=1.0,
        client=_make_mock_client(handler),
        sleep_fn=sleeps.append,
    )
    comp_ids, comp_lps, finish_reason, text = sampler.sample_tokens([1, 2], max_tokens=16, temperature=0.5)
    assert attempts == 4
    assert sleeps == [1.5, 2.0, 4.0]
    assert comp_ids == [7, 154820]
    assert comp_lps == pytest.approx([-0.2, -0.05])
    assert finish_reason == "stop"
    assert text == "ok"


def test_smi_sampler_does_not_retry_400_client_error() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, text="invalid prompt")

    sampler = ServerlessSMISampler(
        model_name="accounts/a/models/m",
        api_key="k",
        max_retries=5,
        client=_make_mock_client(handler),
        sleep_fn=sleeps.append,
    )
    with pytest.raises(RuntimeError, match="HTTP 400"):
        sampler.sample_tokens([1, 2], max_tokens=16, temperature=0.5)
    assert attempts == 1
    assert sleeps == []


def test_smi_sampler_glm_and_inkling_decode_parity_and_wave_rollout_infra_masking() -> None:
    """Verify GLM starts_in_think=True + EOS stripping and wave rollout infra_error masking on mismatch."""
    baseline_code = (
        "import torch\n"
        "import torch.nn as nn\n"
        "class Model(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x + 1\n"
    )
    cand_code = (
        "import torch\n"
        "import torch.nn as nn\n"
        "class ModelNew(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return torch.add(x, 1)\n"
    )
    glm_stop = "<|endoftext|>"
    glm_completion = (
        "Let us fuse the add op.</think>"
        "<hypothesis>Use torch.add</hypothesis>\n"
        "<bound>memory_bound 1.2x</bound>\n"
        f"<code>\n{cand_code}</code>{glm_stop}"
    )

    # Reversible ASCII + special token fake tokenizer
    EOS_ID = 154820

    class _GlmFakeTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> Any:
            return SimpleNamespace(ids=[ord(c) for c in text[:48]] or [1])

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            out: list[str] = []
            for tid in ids:
                out.append(glm_stop if tid == EOS_ID else chr(tid))
            return "".join(out)

    class _FakeTmpl:
        def render(self, messages: list[dict[str, str]], add_generation_prompt: bool = True, **_kw: Any) -> str:
            return messages[-1]["content"][:64] + "<think>"

    glm_ids = [ord(c) for c in glm_completion[: -len(glm_stop)]] + [EOS_ID]
    decoded = _GlmFakeTok().decode(glm_ids, skip_special_tokens=False)
    cleaned = _strip_trailing_stops(decoded, [glm_stop, "<|user|>"])
    reasoning, content = split_reasoning_and_content(cleaned, starts_in_think=True)
    assert reasoning == "Let us fuse the add op."
    assert content.startswith("<hypothesis>Use torch.add</hypothesis>")
    assert glm_stop not in content

    # Also verify Inkling starts_in_think=False parity
    inkling_decoded = (
        "<|message_model|><|content_thinking|>check memory bound<|end_message|>"
        "<|message_model|><|content_text|><hypothesis>fuse</hypothesis><code>x</code><|end_message|>"
        "<|content_model_end_sampling|>"
    )
    ink_clean = _strip_trailing_stops(inkling_decoded, ["<|content_model_end_sampling|>"])
    ink_reas, ink_content = split_reasoning_and_content(ink_clean, starts_in_think=False)
    assert ink_reas == "check memory bound"
    assert ink_content == "<hypothesis>fuse</hypothesis><code>x</code>"

    # Now run through run_wave_rollouts: group 0 succeeds, group 1 returns mismatched logprobs -> infra_error
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        # seed = base_seed + t_idx*100 + g_idx + turn*1009 -> g_idx=0 is even, g_idx=1 is odd
        if (body["seed"] - 1009) % 2 == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "text": "bad",
                            "finish_reason": "stop",
                            "logprobs": {"token_ids": [1, 2, 3], "token_logprobs": [-0.1]},
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "text": glm_completion[: -len(glm_stop)],
                        "finish_reason": "stop",
                        "logprobs": {
                            "token_ids": glm_ids,
                            "token_logprobs": [-0.15] * len(glm_ids),
                        },
                    }
                ]
            },
        )

    sampler = ServerlessSMISampler(
        model_name="accounts/train-wreck/models/test",
        api_key="k",
        client=_make_mock_client(handler),
        sleep_fn=lambda _: None,
    )

    class _FakeAdapter:
        def evaluate(self, _task: TaskSpec, _cand: str, aa_band: float = 0.005) -> StepVerdict:
            return StepVerdict(
                kept=True,
                reward=0.5,
                lint=LintReport(passed=True),
                exactness=ExactnessResult(passed=True, max_abs_err=0.0, rel_err=0.0, reason="ok"),
                timing=KeepDecision(
                    verdict="keep",
                    threshold=aa_band,
                    aa_band=aa_band,
                    run_gains=[0.5, 0.5],
                    median_gain=0.5,
                    reason="verified speedup",
                ),
            )

    task = TaskSpec(
        task_id="kb-test-1",
        suite="kernel_bench",
        engine="cuda/triton",
        description="test",
        baseline_code=baseline_code,
        hardware="1x L4",
        higher_is_better=False,
        metadata={"level": 1},
    )

    trajs = run_wave_rollouts(
        tasks=[task],
        group_size=2,
        sampling_client=sampler,
        adapter=_FakeAdapter(),
        tok=_GlmFakeTok(),
        tmpl=_FakeTmpl(),
        stop_strings=[glm_stop, "<|user|>"],
        starts_in_think=True,
        template_kwargs={},
        family="glm",
        arm="D_rl",
        turns=1,
        aa_band=0.005,
        max_tokens=256,
        temperature=0.8,
        top_p=1.0,
        reasoning_effort="low",
        sample_timeout_s=30.0,
        base_seed=10000,
        sample_workers=2,
        modal_workers=2,
    )["kb-test-1"]

    g0, g1 = trajs
    assert g0.valid is True
    assert g0.turns[0].category == "keep"
    assert g0.turns[0].comp_ids[-1] == EOS_ID
    datum = build_rl_datum(g0.turns[0].prompt_ids, g0.turns[0].comp_ids, g0.turns[0].comp_logprobs, 1.0)
    assert datum is not None
    assert int(datum.loss_fn_inputs["target_tokens"].to_numpy()[-1]) == EOS_ID

    assert g1.valid is False
    assert g1.turns[0].category == "infra_error"
    assert g1.turns[0].reward is None
    assert "length mismatch" in (g1.infra_error_reason or "")


# --------------------------------------------------------------------------- ServerlessSMIRollingDeployer tests


class _FakeFuture:
    def __init__(self, val: Any) -> None:
        self._val = val

    def result(self, timeout: float | None = None) -> Any:  # noqa: ARG002
        return self._val


class _FakeTrainer:
    def __init__(self, session_name: str, ckpt_store: list[dict[str, Any]]) -> None:
        self._session_name = session_name
        self._ckpt_store = ckpt_store
        self.saved_labels: list[str] = []

    def save_weights_for_sampler(self, name: str) -> _FakeFuture:
        self.saved_labels.append(name)
        idx = len(self.saved_labels)
        self._ckpt_store.append(
            {
                "name": f"{self._session_name}/checkpoints/{name}",
                "promotable": True,
                "createTime": f"2026-12-12T10:00:{idx:02d}Z",
            }
        )
        return _FakeFuture(SimpleNamespace(path=f"train-wreck/run-xyz/{name}"))


class _FakeFireworksCtrl:
    def __init__(self, ckpt_store: list[dict[str, Any]], models_state: dict[str, str]) -> None:
        self._ckpt_store = ckpt_store
        self._models_state = models_state
        self.promoted_calls: list[dict[str, str]] = []
        self.closed = False

    def list_training_session_checkpoints(self, session_name: str) -> list[dict[str, Any]]:
        assert session_name
        return list(self._ckpt_store)

    def promote_session_checkpoint(self, name: str, output_model_id: str, base_model: str) -> dict[str, Any]:
        self.promoted_calls.append(
            {"name": name, "output_model_id": output_model_id, "base_model": base_model}
        )
        full_name = f"accounts/train-wreck/models/{output_model_id}"
        # Simulate first model needing 1 READY poll, subsequent models immediately READY
        initial_state = "CREATING" if output_model_id.endswith("-s01") else "READY"
        self._models_state[output_model_id] = initial_state
        return {"name": full_name, "state": initial_state, "kind": "HF_PEFT_ADDON"}

    def close(self) -> None:
        self.closed = True


def test_rolling_deployer_slot_cap_init_model_safety_and_keep_steps() -> None:
    """Verify rolling swap NEVER exceeds 1 rolling slot, NEVER touches init_model, and respects keep_steps."""
    account = "train-wreck"
    init_model = f"accounts/{account}/models/infer-climb-glm53-restem-v3"
    prefix = "infer-climb-glm53-gspo-v3-live"
    session_name = f"accounts/{account}/trainingSessions/sess-1"

    ckpt_store: list[dict[str, Any]] = []
    models_state: dict[str, str] = {"infer-climb-glm53-restem-v3": "READY"}
    active_rolling_dms: dict[str, dict[str, Any]] = {}
    peak_rolling_slots = 0
    dm_counter = 0
    dm_polls: dict[str, int] = {}
    model_polls: dict[str, int] = {}
    events: list[tuple[str, str]] = []
    deleted_models_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal peak_rolling_slots, dm_counter
        path = request.url.path
        method = request.method

        # GET /v1/accounts/{account}/models/{model_id}
        if method == "GET" and f"/v1/accounts/{account}/models/" in path:
            model_id = path.rsplit("/", 1)[-1]
            model_polls[model_id] = model_polls.get(model_id, 0) + 1
            # Transition CREATING -> READY on 2nd poll
            if models_state.get(model_id) == "CREATING" and model_polls[model_id] >= 2:
                models_state[model_id] = "READY"
            return httpx.Response(200, json={"name": f"accounts/{account}/models/{model_id}", "state": models_state[model_id]})

        # DELETE /v1/accounts/{account}/models/{model_id}
        if method == "DELETE" and f"/v1/accounts/{account}/models/" in path:
            model_id = path.rsplit("/", 1)[-1]
            assert model_id != "infer-climb-glm53-restem-v3", "init_model must NEVER be deleted!"
            events.append(("DELETE_MODEL", model_id))
            deleted_models_seen.append(model_id)
            models_state.pop(model_id, None)
            return httpx.Response(200, json={})

        # POST /v1/accounts/{account}/deployedModels
        if method == "POST" and path == f"/v1/accounts/{account}/deployedModels":
            body = json.loads(request.content.decode("utf-8"))
            # Verify exact payload: NO deployment field, NO default field!
            assert body == {"model": body["model"], "serverless": True}
            assert "deployment" not in body
            assert "default" not in body
            # Must NEVER exceed 1 active rolling slot!
            assert len(active_rolling_dms) == 0, f"Rolling slot leak! Active: {active_rolling_dms}"
            dm_counter += 1
            dm_id = f"dm-roll-{dm_counter}"
            dm_name = f"accounts/{account}/deployedModels/{dm_id}"
            active_rolling_dms[dm_id] = {"name": dm_name, "model": body["model"], "state": "DEPLOYING"}
            peak_rolling_slots = max(peak_rolling_slots, len(active_rolling_dms))
            events.append(("POST_DM", body["model"].rsplit("/", 1)[-1]))
            return httpx.Response(200, json={"name": dm_name, "state": "DEPLOYING"})

        # GET /v1/accounts/{account}/deployedModels/{dm_id}
        if method == "GET" and f"/v1/accounts/{account}/deployedModels/" in path:
            dm_id = path.rsplit("/", 1)[-1]
            if dm_id not in active_rolling_dms:
                return httpx.Response(404, json={"error": "not found"})
            dm_polls[dm_id] = dm_polls.get(dm_id, 0) + 1
            if active_rolling_dms[dm_id]["state"] == "DELETING":
                # Simulate async deletion finishing on poll
                active_rolling_dms.pop(dm_id)
                return httpx.Response(404, json={"error": "deleted"})
            if dm_polls[dm_id] >= 2:
                active_rolling_dms[dm_id]["state"] = "DEPLOYED"
            return httpx.Response(200, json=active_rolling_dms[dm_id])

        # DELETE /v1/accounts/{account}/deployedModels/{dm_id}
        if method == "DELETE" and f"/v1/accounts/{account}/deployedModels/" in path:
            dm_id = path.rsplit("/", 1)[-1]
            assert dm_id in active_rolling_dms
            events.append(("DELETE_DM", dm_id))
            # Test async DELETING path on dm-roll-1 and immediate delete on others
            if dm_id == "dm-roll-1":
                active_rolling_dms[dm_id]["state"] = "DELETING"
                return httpx.Response(200, json={"name": active_rolling_dms[dm_id]["name"], "state": "DELETING"})
            active_rolling_dms.pop(dm_id)
            return httpx.Response(200, json={})

        raise AssertionError(f"Unexpected HTTP request: {method} {path}")

    trainer = _FakeTrainer(session_name, ckpt_store)
    ctrl = _FakeFireworksCtrl(ckpt_store, models_state)
    http_client = _make_mock_client(handler)

    deployer = ServerlessSMIRollingDeployer(
        api_key="fw-test-key",
        account_id=account,
        session_name=session_name,
        base_model="accounts/fireworks/models/glm-5p3-flash",
        rolling_prefix=prefix,
        init_model=init_model,
        keep_steps={2, 4},
        ctrl_client=ctrl,
        http_client=http_client,
        sleep_fn=lambda _: None,
    )

    # Step 1 uses init_model directly with 0 deploys
    s1 = deployer.make_init_sampler()
    assert s1.model_name == init_model
    assert len(active_rolling_dms) == 0
    s1.close()

    # After step 1 -> deploy s01 (init_model NOT deleted, 0 previous DMs)
    s2 = deployer.swap_after_step(trainer=trainer, step=1)
    assert s2.model_name == f"accounts/{account}/models/{prefix}-s01"
    assert deployer.current_dm_id == "dm-roll-1"
    assert deleted_models_seen == []
    s2.close()

    # After step 2 -> unload dm-roll-1, deploy s02, delete s01 (1 not in {2, 4})
    s3 = deployer.swap_after_step(trainer=trainer, step=2)
    assert s3.model_name == f"accounts/{account}/models/{prefix}-s02"
    assert deployer.current_dm_id == "dm-roll-2"
    assert deleted_models_seen == [f"{prefix}-s01"]
    s3.close()

    # After step 3 -> unload dm-roll-2, deploy s03, KEEP s02 (2 in {2, 4}!)
    s4 = deployer.swap_after_step(trainer=trainer, step=3)
    assert s4.model_name == f"accounts/{account}/models/{prefix}-s03"
    assert deployer.current_dm_id == "dm-roll-3"
    assert deleted_models_seen == [f"{prefix}-s01"]  # s02 NOT deleted!
    assert f"accounts/{account}/models/{prefix}-s02" in deployer.kept_models
    s4.close()

    # Final step 4 promotes s04, then finalize() swaps dm-roll-3 -> s04 and deletes temporary s03!
    final_model_id = f"{prefix}-s04"
    final_model_name = f"accounts/{account}/models/{final_model_id}"
    models_state[final_model_id] = "READY"
    status = deployer.finalize(final_model_name=final_model_name)

    assert peak_rolling_slots == 1
    assert status["deployed_model"] == final_model_name
    assert status["deployed_model_resource"] == f"accounts/{account}/deployedModels/dm-roll-4"
    assert status["init_model"] == init_model
    assert f"accounts/{account}/models/{prefix}-s02" in status["kept_models"]
    assert status["deleted_models"] == [f"{prefix}-s01", f"{prefix}-s03"]
    assert status["deleted_deployed_models"] == ["dm-roll-1", "dm-roll-2", "dm-roll-3"]

    # Verify strict ordering: every DELETE_DM happened strictly before the next POST_DM
    assert events == [
        ("POST_DM", f"{prefix}-s01"),
        ("DELETE_DM", "dm-roll-1"),
        ("POST_DM", f"{prefix}-s02"),
        ("DELETE_MODEL", f"{prefix}-s01"),
        ("DELETE_DM", "dm-roll-2"),
        ("POST_DM", f"{prefix}-s03"),
        ("DELETE_DM", "dm-roll-3"),
        ("POST_DM", f"{prefix}-s04"),
        ("DELETE_MODEL", f"{prefix}-s03"),
    ]
    # init_model and kept s02 and final s04 remain intact
    assert "infer-climb-glm53-restem-v3" in models_state
    assert f"{prefix}-s02" in models_state
    assert f"{prefix}-s04" in models_state


def test_rolling_deployer_finalize_without_final_model_reports_current_state() -> None:
    account = "train-wreck"
    init_model = f"accounts/{account}/models/infer-climb-glm53-restem-v3"
    deployer = ServerlessSMIRollingDeployer(
        api_key="k",
        account_id=account,
        session_name=f"accounts/{account}/trainingSessions/s1",
        base_model="accounts/fireworks/models/glm-5p3-flash",
        rolling_prefix="test-live",
        init_model=init_model,
        keep_steps={6, 12},
        ctrl_client=SimpleNamespace(close=lambda: None),
        http_client=_make_mock_client(lambda _req: httpx.Response(200, json={})),
        sleep_fn=lambda _: None,
    )
    status = deployer.finalize(final_model_name=None)
    assert status["deployed_model"] == init_model
    assert status["deployed_model_resource"] is None
    assert status["deleted_models"] == []
    assert status["deleted_deployed_models"] == []


# --------------------------------------------------------------------------- CLI flag tests


def test_serverless_smi_cli_flags_and_keep_steps_parser() -> None:
    parser = build_arg_parser()

    defaults = parser.parse_args([])
    assert defaults.sampler_backend == "training_sampler"
    assert defaults.smi_init_model is None
    assert defaults.smi_rolling_prefix is None
    assert defaults.smi_keep_steps is None
    assert defaults.init_sampler is None

    # --init-sampler is optional when --sampler-backend serverless_smi --smi-init-model ... is set
    parsed = parser.parse_args(
        [
            "--sampler-backend",
            "serverless_smi",
            "--smi-init-model",
            "accounts/train-wreck/models/infer-climb-glm53-restem-v3",
            "--smi-rolling-prefix",
            "infer-climb-glm53-gspo-v3-live",
            "--smi-keep-steps",
            "6,12",
        ]
    )
    assert parsed.sampler_backend == "serverless_smi"
    assert parsed.smi_init_model == "accounts/train-wreck/models/infer-climb-glm53-restem-v3"
    assert parsed.smi_rolling_prefix == "infer-climb-glm53-gspo-v3-live"
    assert parsed.smi_keep_steps == "6,12"
    assert parsed.init_sampler is None

    assert parse_keep_steps_arg(None) == set()
    assert parse_keep_steps_arg("") == set()
    assert parse_keep_steps_arg("6,12") == {6, 12}
    assert parse_keep_steps_arg(" 6 , 12 , 6 ") == {6, 12}
    with pytest.raises(ValueError, match="Invalid step"):
        parse_keep_steps_arg("6,bad")
