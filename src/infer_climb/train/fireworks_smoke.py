"""Fireworks Serverless Training API smoke test (multi-model: GLM-5.3-Flash & Inkling-2-Small).

Verifies the full end-to-end lifecycle on ``accounts/fireworks/models/glm-5p3-flash``
or ``accounts/fireworks/models/inkling-2-small`` (free tier, LoRA r=32, attention+MLP
only, zero local PyTorch required):
  1. Connect to Fireworks Serverless Training API (``training_tier="free"``).
  2. Run SFT steps with assistant-only cross-entropy loss masking.
  3. Save a sampler checkpoint (``save_weights_for_sampler``).
  4. Optionally sample directly from the saved snapshot via ``FireworksSamplerLLMClient``.
  5. Optionally promote the checkpoint to a Fireworks account model, test serverless
     inference, and inspect downloaded PEFT weights.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import jinja2
import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

import fireworks.training.sdk as sdk

SERVERLESS_TRAINING_URL = "https://api.fireworks.ai/training/v1/serverless"
INFERENCE_BASE_URL = "https://api.fireworks.ai/inference/v1"
DEFAULT_BASE_MODEL = "accounts/fireworks/models/glm-5p3-flash"
DEFAULT_HF_TOKENIZER = "zai-org/GLM-5.3-Flash"
INKLING_BASE_MODEL = "accounts/fireworks/models/inkling-2-small"
INKLING_HF_TOKENIZER = "thinkingmachines/Inkling-2-Small"

MODEL_FAMILY_DEFAULTS: dict[str, tuple[str, str]] = {
    "glm": (DEFAULT_BASE_MODEL, DEFAULT_HF_TOKENIZER),
    "inkling": (INKLING_BASE_MODEL, INKLING_HF_TOKENIZER),
}

_GENERATION_TAG_RE = re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")


SMOKE_EXAMPLES: list[dict[str, str]] = [
    {
        "system": "You are an inference-performance engineer. Bound each lever before building it.",
        "user": "Task: Optimize RMSNorm on NVIDIA L4 (300 GB/s HBM). Reference uses eager x.pow(2).mean().rsqrt().",
        "reasoning": "Reference does 4 HBM passes (~9.4 GB). Fusing into a single Triton pass cuts traffic to 2 passes (~3.7 GB), bounding speedup at ~2.5x.",
        "assistant": (
            "<hypothesis>Fuse RMSNorm variance, rsqrt, and scaling into a single-pass Triton kernel.</hypothesis>\n"
            "<bound>HBM traffic drops from 4 passes to 2 passes -> upper bound ~2.0-2.5x on L4.</bound>\n"
            "<code>\n# fused triton rmsnorm placeholder\n</code>"
        ),
    },
    {
        "system": "You are an inference-performance engineer. Bound each lever before building it.",
        "user": "Task: Optimize Gemm + Scale + Hardtanh + GELU on NVIDIA L4. GEMM is 2048x8192x8192.",
        "reasoning": "GEMM is ~95% of time, epilogue is 3 separate elementwise passes (67 MB each). Fusing the 3 epilogue ops saves ~2 passes (~450 us).",
        "assistant": (
            "<hypothesis>Fuse scale, hardtanh, and GELU into one Triton epilogue kernel.</hypothesis>\n"
            "<bound>Saves 2x 67 MB HBM round-trips (~0.45 ms) -> upper bound ~5-10% total speedup.</bound>\n"
            "<code>\n# fused epilogue placeholder\n</code>"
        ),
    },
    {
        "system": "You are an inference-performance engineer. Bound each lever before building it.",
        "user": "Task: Candidate gained +0.18% with A/A noise band +/-0.50% across ABBA pairs. Verdict?",
        "reasoning": "Gain 0.18% is strictly inside the 0.50% noise band, so it is unresolved noise and must be rejected.",
        "assistant": (
            "<hypothesis>Reject: +0.18% is inside the +/-0.50% A/A noise band and unresolved.</hypothesis>\n"
            "<bound>Signal < noise floor (0.18% < 0.50%); discard and pick a larger lever.</bound>\n"
            "<code>\n# revert to incumbent\n</code>"
        ),
    },
    {
        "system": "You are an inference-performance engineer. Bound each lever before building it.",
        "user": "Task: Optimize Softmax over dim=-1 for (16, 16384) fp32 on L4.",
        "reasoning": "Online safe softmax in a single Triton pass avoids separate max, exp, sum, and div passes.",
        "assistant": (
            "<hypothesis>Use a single-pass online softmax Triton kernel with vectorized row loads.</hypothesis>\n"
            "<bound>Cuts HBM passes from 4 to 2 -> upper bound ~1.8-2.0x.</bound>\n"
            "<code>\n# online softmax placeholder\n</code>"
        ),
    },
]


def detect_model_family(model_or_repo: str | None) -> str:
    """Detect model family (``'inkling'`` or ``'glm'``) from a model ID, snapshot path, or HF repo."""
    text = (model_or_repo or "").strip().lower()
    if "inkling" in text:
        return "inkling"
    return "glm"


def resolve_hf_tokenizer(base_model: str | None = None, hf_tokenizer: str | None = None) -> str:
    """Resolve an HF tokenizer repo from an explicit repo/alias or by auto-detecting from ``base_model``."""
    if hf_tokenizer:
        alias = hf_tokenizer.strip().lower()
        if alias in MODEL_FAMILY_DEFAULTS:
            return MODEL_FAMILY_DEFAULTS[alias][1]
        return hf_tokenizer.strip()
    family = detect_model_family(base_model or DEFAULT_BASE_MODEL)
    return MODEL_FAMILY_DEFAULTS[family][1]


def normalize_reasoning_effort(family: str, reasoning_effort: str | None, *, default: str = "low") -> str:
    """Map generic effort names onto the valid enum accepted by each family's chat template."""
    eff = (reasoning_effort or default).strip().lower()
    if family == "inkling":
        valid_inkling = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
        if eff in valid_inkling:
            return eff
        return default
    # GLM-5.3-Flash template checks `reasoning_effort in ['low', 'high'] else 'max'`
    if eff in ("none", "minimal", "low", "medium"):
        return "low"
    if eff == "high":
        return "high"
    if eff in ("xhigh", "max"):
        return "max"
    return "low"


def compile_chat_template(template_src: str) -> jinja2.Template:
    """Compile an HF ``chat_template.jinja`` source string into a Jinja2 Template.

    Handles ``{%- generation -%}`` / ``{%- endgeneration -%}`` tags, ``tojson`` kwargs
    (``ensure_ascii``, ``sort_keys``, ``separators``), and ``raise_exception``.
    """
    cleaned = _GENERATION_TAG_RE.sub("", template_src)
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])

    def _tojson(v: Any, **kw: Any) -> str:
        return json.dumps(
            v,
            ensure_ascii=kw.get("ensure_ascii", False),
            sort_keys=kw.get("sort_keys", False),
            separators=kw.get("separators"),
        )

    def _raise_exception(msg: str) -> Any:
        raise jinja2.TemplateRuntimeError(str(msg))

    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    return env.from_string(cleaned)


def _extract_stop_strings(
    tok: Tokenizer,
    gen_cfg: dict[str, Any],
    tok_cfg: dict[str, Any],
    eos_ids: list[int],
) -> list[str]:
    """Derive turn-ending stop strings dynamically from tokenizer & generation configs."""
    stops: list[str] = []

    def _add(s: str | None) -> None:
        if s and s not in stops:
            stops.append(s)

    for tid in eos_ids:
        _add(tok.decode([int(tid)], skip_special_tokens=False))

    pad_id = gen_cfg.get("pad_token_id")
    if isinstance(pad_id, int):
        _add(tok.decode([pad_id], skip_special_tokens=False))

    eos_tok = tok_cfg.get("eos_token")
    if isinstance(eos_tok, dict):
        eos_tok = eos_tok.get("content")
    if isinstance(eos_tok, str):
        _add(eos_tok)

    extra = tok_cfg.get("extra_special_tokens")
    if isinstance(extra, dict):
        for k in ("content_model_end_sampling", "endoftext", "message_user"):
            v = extra.get(k)
            if isinstance(v, str):
                _add(v)
    elif isinstance(extra, list):
        for tok_str in extra:
            if tok_str in ("<|endoftext|>", "<|user|>", "<|message_user|>", "<|content_model_end_sampling|>"):
                _add(tok_str)

    return stops


def load_chat_tokenizer(
    hf_repo: str = DEFAULT_HF_TOKENIZER,
) -> tuple[Tokenizer, jinja2.Template, int, list[str], bool, dict[str, Any]]:
    """Load tokenizer, compiled Jinja chat template, EOS id, stop strings, think-prefix flag, and template kwargs.

    Works cleanly for both ``zai-org/GLM-5.3-Flash`` and ``thinkingmachines/Inkling-2-Small``
    (downloads ONLY small tokenizer/config files, never model weights).
    """
    resolved_repo = resolve_hf_tokenizer(hf_tokenizer=hf_repo)
    tok = Tokenizer.from_file(hf_hub_download(resolved_repo, "tokenizer.json"))
    ct_src = Path(hf_hub_download(resolved_repo, "chat_template.jinja")).read_text(encoding="utf-8")
    gen_cfg = json.loads(Path(hf_hub_download(resolved_repo, "generation_config.json")).read_text(encoding="utf-8"))
    tok_cfg = json.loads(Path(hf_hub_download(resolved_repo, "tokenizer_config.json")).read_text(encoding="utf-8"))

    eos = gen_cfg.get("eos_token_id", 154820)
    eos_ids = [int(x) for x in eos] if isinstance(eos, list) else [int(eos)]
    eos_id = eos_ids[0]

    tmpl = compile_chat_template(ct_src)
    stop_strings = _extract_stop_strings(tok, gen_cfg, tok_cfg, eos_ids)

    family = detect_model_family(resolved_repo)
    template_kwargs: dict[str, Any] = {"reasoning_effort": normalize_reasoning_effort(family, "low")}

    probe_prompt = tmpl.render(
        messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        add_generation_prompt=True,
        **template_kwargs,
    )
    starts_in_think = probe_prompt.endswith("<think>") or probe_prompt.endswith("<|content_thinking|>")

    return tok, tmpl, eos_id, stop_strings, starts_in_think, template_kwargs


def load_glm_tokenizer(hf_repo: str = DEFAULT_HF_TOKENIZER) -> tuple[Tokenizer, jinja2.Template, int]:
    """Backward-compatible wrapper returning ``(tok, tmpl, eos_id)``."""
    tok, tmpl, eos_id, _stops, _starts_in_think, _kw = load_chat_tokenizer(hf_repo)
    return tok, tmpl, eos_id


def build_sft_datum(
    tok: Tokenizer,
    tmpl: jinja2.Template,
    eos_id: int,
    example: dict[str, str],
    reasoning_effort: str = "low",
    template_kwargs: dict[str, Any] | None = None,
) -> sdk.Datum:
    prompt_msgs = [
        {"role": "system", "content": example["system"]},
        {"role": "user", "content": example["user"]},
    ]
    full_msgs = prompt_msgs + [
        {
            "role": "assistant",
            "reasoning_content": example["reasoning"],
            "content": example["assistant"],
        }
    ]
    kw = dict(template_kwargs) if template_kwargs is not None else {"reasoning_effort": reasoning_effort}
    prompt_str = tmpl.render(messages=prompt_msgs, add_generation_prompt=True, **kw)
    full_str = tmpl.render(messages=full_msgs, add_generation_prompt=False, **kw)
    assert full_str.startswith(prompt_str), "Template mismatch: full string does not start with prompt"

    prompt_ids = tok.encode(prompt_str, add_special_tokens=False).ids
    full_ids = tok.encode(full_str, add_special_tokens=False).ids
    if not full_ids or full_ids[-1] != eos_id:
        full_ids = full_ids + [eos_id]
    assert full_ids[: len(prompt_ids)] == prompt_ids, "Token prefix mismatch between prompt and full sequence"

    input_ids = full_ids[:-1]
    target_ids = full_ids[1:]
    # Mask prompt tokens (weight=0.0); supervise assistant reasoning + reply + EOS (weight=1.0).
    # Target index i predicts full_ids[i + 1], which is an assistant token iff (i + 1) >= len(prompt_ids).
    n_prompt_targets = max(0, len(prompt_ids) - 1)
    weights = [0.0] * n_prompt_targets + [1.0] * (len(target_ids) - n_prompt_targets)

    return sdk.Datum(
        model_input=sdk.ModelInput.from_ints(input_ids),
        loss_fn_inputs={
            "target_tokens": sdk.TensorData.from_numpy(np.asarray(target_ids, dtype=np.int64)),
            "weights": sdk.TensorData.from_numpy(np.asarray(weights, dtype=np.float32)),
        },
    )


def _extract_loss(fb_out: Any) -> float | None:
    metrics = getattr(fb_out, "metrics", None) or {}
    if isinstance(metrics, dict):
        for k in ("loss:sum", "loss", "cross_entropy", "mean_loss"):
            if k in metrics:
                return float(metrics[k])
        for k, v in metrics.items():
            if "loss" in str(k).lower() and isinstance(v, (int, float)):
                return float(v)
    return None


def _get_account_id(api_key: str) -> str:
    r = httpx.get(
        "https://api.fireworks.ai/v1/accounts",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=20,
    )
    r.raise_for_status()
    accts = r.json().get("accounts", [])
    if not accts:
        raise RuntimeError("No Fireworks accounts returned for API key")
    return accts[0]["name"].split("/")[-1]


def run_smoke(
    base_model: str = DEFAULT_BASE_MODEL,
    hf_tokenizer: str | None = None,
    output_model_id: str = "infer-climb-smoke-glm53",
    steps: int = 5,
    rank: int = 32,
    lr: float = 1e-4,
    cleanup_model: bool = False,
    ckpt_label: str | None = None,
    skip_promote: bool = False,
    test_sampler: bool = False,
) -> dict[str, Any]:
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY must be set in environment")

    resolved_hf_tok = resolve_hf_tokenizer(base_model=base_model, hf_tokenizer=hf_tokenizer)
    family = detect_model_family(resolved_hf_tok)
    account_id = _get_account_id(api_key)
    print(f"[1/6] Loading tokenizer ({resolved_hf_tok}, family={family}) for account={account_id}...")
    tok, tmpl, eos_id, stop_strings, starts_in_think, template_kwargs = load_chat_tokenizer(resolved_hf_tok)
    batch = [build_sft_datum(tok, tmpl, eos_id, ex, template_kwargs=template_kwargs) for ex in SMOKE_EXAMPLES]
    total_toks = sum(len(d.model_input.to_ints()) for d in batch)
    print(
        f"      Built batch of {len(batch)} datums ({total_toks} input tokens/step) | "
        f"eos_id={eos_id} stops={stop_strings} starts_in_think={starts_in_think}"
    )

    print(f"[2/6] Connecting to Fireworks Serverless Training API ({base_model}, rank={rank}, tier=free)...")
    t0 = time.monotonic()
    svc = sdk.FiretitanServiceClient(api_key=api_key, base_url=SERVERLESS_TRAINING_URL)
    result_summary: dict[str, Any] = {
        "account_id": account_id,
        "base_model": base_model,
        "hf_tokenizer": resolved_hf_tok,
        "family": family,
        "output_model_id": output_model_id,
        "steps": [],
    }
    full_model_name = f"accounts/{account_id}/models/{output_model_id}"
    try:
        trainer = svc.create_lora_training_client(
            base_model=base_model,
            rank=rank,
            alpha=rank,
            train_mlp=True,
            train_attn=True,
            train_unembed=False,
            training_tier="free",
        )
        session_name = svc.training_session_name
        print(f"      Connected in {time.monotonic() - t0:.1f}s | session={session_name}")
        result_summary["session_name"] = session_name

        print(f"[3/6] Running {steps} SFT steps (cross_entropy, lr={lr})...")
        for step in range(1, steps + 1):
            st = time.monotonic()
            fb = trainer.forward_backward(batch, "cross_entropy").result()
            trainer.optim_step(sdk.AdamParams(learning_rate=lr, weight_decay=0.01)).result()
            loss = _extract_loss(fb)
            metrics = dict(getattr(fb, "metrics", None) or {})
            dt = time.monotonic() - st
            print(f"      step {step}/{steps}: loss={loss} metrics={metrics} ({dt:.2f}s)")
            result_summary["steps"].append({"step": step, "loss": loss, "metrics": metrics, "wall_s": round(dt, 2)})

        label = ckpt_label or f"smoke-step-{steps}"
        print(f"[4/6] Saving sampler checkpoint '{label}'...")
        save_res = trainer.save_weights_for_sampler(label).result()
        snap_path = getattr(save_res, "path", str(save_res))
        print(f"      Saved sampler snapshot: path={snap_path}")
        result_summary["sampler_snapshot"] = snap_path

        if not skip_promote:
            ctrl = sdk.FireworksClient(api_key=api_key)
            # Wait briefly for GCS checkpoint scan to see the newly saved checkpoint
            promotable = None
            for _attempt in range(10):
                ckpts = ctrl.list_training_session_checkpoints(session_name)
                cands = [c for c in ckpts if c.get("promotable")]
                if cands:
                    promotable = max(
                        cands,
                        key=lambda row: datetime.fromisoformat(row["createTime"].replace("Z", "+00:00")),
                    )
                    break
                time.sleep(2.0)
            if not promotable:
                raise RuntimeError(f"No promotable checkpoint found in session {session_name}; saw {ckpts}")
            print(f"      Found promotable checkpoint: {promotable['name']} (type={promotable.get('checkpointType')})")

            model_info = ctrl.promote_session_checkpoint(
                name=promotable["name"],
                output_model_id=output_model_id,
                base_model=base_model,
            )
            full_model_name = model_info.get("name", full_model_name)
            print(f"      Promoted -> {full_model_name} | state={model_info.get('state')} kind={model_info.get('kind')}")
            result_summary["promoted_model"] = {
                "name": full_model_name,
                "state": model_info.get("state"),
                "kind": model_info.get("kind"),
            }
    finally:
        svc.close()

    if test_sampler:
        from infer_climb.train.sampler_client import FireworksSamplerLLMClient

        print(f"[sampler] Testing 1 live sample from {result_summary['sampler_snapshot']} ({resolved_hf_tok})...")
        with FireworksSamplerLLMClient(
            result_summary["sampler_snapshot"],
            api_key=api_key,
            hf_tokenizer=resolved_hf_tok,
            reasoning_effort="low",
        ) as client:
            resp = client.chat(
                [
                    {"role": "system", "content": "You are an inference-performance engineer."},
                    {"role": "user", "content": "In one sentence, what is the noise-band rule for paired ABBA timing?"},
                ],
                temperature=0.0,
                max_tokens=512,
                seed=42,
            )
        print(
            f"          Sampler reply ({resp.wall_s:.2f}s, prompt={resp.prompt_tokens}, comp={resp.completion_tokens}, "
            f"reas={resp.reasoning_tokens}, finish={resp.finish_reason}): {resp.text[:240]!r}"
        )
        result_summary["sampler_check"] = {
            "ok": True,
            "finish_reason": resp.finish_reason,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "reasoning_tokens": resp.reasoning_tokens,
            "wall_s": round(resp.wall_s, 2),
            "reasoning_preview": resp.reasoning_content[:240],
            "content_preview": resp.text[:240],
        }

    if skip_promote:
        return result_summary

    # Wait until model is READY, then load onto serverless LoRA pool (SMI)
    print(f"[5/6] Loading {full_model_name} onto Fireworks serverless LoRA pool and testing inference...")
    for _ in range(30):
        r = httpx.get(
            f"https://api.fireworks.ai/v1/{full_model_name}",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20,
        )
        if r.status_code == 200 and r.json().get("state") == "READY":
            data = r.json()
            print(f"      Model READY | supportsServerlessLora={data.get('supportsServerlessLora')} kind={data.get('kind')}")
            result_summary["promoted_model"]["state"] = "READY"
            result_summary["promoted_model"]["kind"] = data.get("kind")
            break
        time.sleep(2.0)

    dm_resp = httpx.post(
        f"https://api.fireworks.ai/v1/accounts/{account_id}/deployedModels",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": full_model_name, "serverless": True, "default": True},
        timeout=30,
    )
    dm_name: str | None = None
    if dm_resp.status_code in (200, 201):
        dm_name = dm_resp.json().get("name")
        print(f"      Created serverless DeployedModel: {dm_name} (waiting for DEPLOYED...)")
        for _ in range(90):
            gr = httpx.get(
                f"https://api.fireworks.ai/v1/{dm_name}",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=20,
            )
            if gr.status_code == 200 and gr.json().get("state") == "DEPLOYED":
                print("      Serverless LoRA DEPLOYED!")
                break
            time.sleep(5.0)
    else:
        print(f"      deployedModels POST HTTP {dm_resp.status_code}: {dm_resp.text[:300]}")

    inf_resp = httpx.post(
        f"{INFERENCE_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": full_model_name,
            "messages": [
                {"role": "system", "content": "You are an inference-performance engineer."},
                {"role": "user", "content": "In one sentence, what is the noise-band rule for paired ABBA timing?"},
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
        timeout=60,
    )
    print(f"      Serverless inference HTTP {inf_resp.status_code}")
    if inf_resp.status_code == 200:
        body = inf_resp.json()
        msg = body["choices"][0]["message"]
        print(f"      Reply: {str(msg.get('content', ''))[:240]!r}")
        result_summary["serverless_inference"] = {
            "ok": True,
            "status_code": 200,
            "content_preview": str(msg.get("content", ""))[:240],
            "usage": body.get("usage"),
        }
    else:
        print(f"      Inference error body: {inf_resp.text[:400]}")
        result_summary["serverless_inference"] = {
            "ok": False,
            "status_code": inf_resp.status_code,
            "error": inf_resp.text[:400],
        }

    # Test firectl model download (requires interactive `firectl signin`, not API keys)
    print(f"[6/6] Checking firectl model download for {output_model_id}...")
    firectl_bin = shutil.which("firectl") or str(Path.home() / ".local" / "bin" / "firectl")
    dl_dir = Path("/tmp/fw_lora_smoke_check")
    if dl_dir.exists():
        shutil.rmtree(dl_dir)
    dl_dir.mkdir(parents=True)
    auth_ini = Path.home() / ".fireworks" / "auth.ini"
    files_found: list[dict[str, Any]] = []
    adapter_cfg: dict[str, Any] | None = None
    if auth_ini.exists():
        proc = subprocess.run(
            [firectl_bin, "model", "download", output_model_id, str(dl_dir), "-a", account_id, "--quiet"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode == 0:
            for p in sorted(dl_dir.rglob("*")):
                if p.is_file():
                    files_found.append({"path": str(p.relative_to(dl_dir)), "bytes": p.stat().st_size})
                    if p.name == "adapter_config.json":
                        adapter_cfg = json.loads(p.read_text())
            print(f"      firectl download OK! Files: {files_found}")
        else:
            print(f"      firectl download FAILED (rc={proc.returncode}): {proc.stderr[:300]}")
        result_summary["firectl_download"] = {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "files": files_found,
            "adapter_config": adapter_cfg,
            "stderr": proc.stderr[:300] if proc.returncode != 0 else "",
        }
    else:
        msg = "Skipped: ~/.fireworks/auth.ini missing (model downloads require `firectl signin`, not API keys)."
        print(f"      {msg}")
        result_summary["firectl_download"] = {"ok": None, "note": msg}
    shutil.rmtree(dl_dir, ignore_errors=True)

    if dm_name and cleanup_model:
        httpx.delete(
            f"https://api.fireworks.ai/v1/{dm_name}",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20,
        )
    if cleanup_model:
        del_r = httpx.delete(
            f"https://api.fireworks.ai/v1/{full_model_name}",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20,
        )
        print(f"      Cleanup DELETE {full_model_name}: HTTP {del_r.status_code}")
        result_summary["cleanup_delete_status"] = del_r.status_code

    return result_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fireworks Serverless Training API multi-model smoke test")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--hf-tokenizer", default=None, help="HF tokenizer repo or family alias (auto-detected if omitted)")
    parser.add_argument("--output-model-id", default=f"infer-climb-smoke-{int(time.time())}")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ckpt-label", default=None, help="Checkpoint label for save_weights_for_sampler")
    parser.add_argument("--skip-promote", action="store_true", help="Skip promote/deploy/download steps")
    parser.add_argument("--test-sampler", action="store_true", help="Run 1 live sample from saved sampler snapshot")
    parser.add_argument("--cleanup-model", action="store_true", help="Delete the promoted smoke model after verifying download")
    args = parser.parse_args()
    summary = run_smoke(
        base_model=args.base_model,
        hf_tokenizer=args.hf_tokenizer,
        output_model_id=args.output_model_id,
        steps=args.steps,
        rank=args.rank,
        lr=args.lr,
        cleanup_model=args.cleanup_model,
        ckpt_label=args.ckpt_label,
        skip_promote=args.skip_promote,
        test_sampler=args.test_sampler,
    )
    print("\n=== SMOKE SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
