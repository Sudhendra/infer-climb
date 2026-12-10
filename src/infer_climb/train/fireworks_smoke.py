"""5-step Fireworks Serverless Training API smoke test.

Verifies the full end-to-end lifecycle on ``accounts/fireworks/models/glm-5p3-flash``
(free tier, LoRA r=32, attention+MLP only, zero local PyTorch required):
  1. Connect to Fireworks Serverless Training API (``training_tier="free"``).
  2. Run 5 SFT steps with assistant-only cross-entropy loss masking.
  3. Save a sampler checkpoint (``save_weights_for_sampler``).
  4. Promote the checkpoint to a Fireworks account model (``promote_session_checkpoint``).
  5. Test serverless inference on the promoted LoRA model.
  6. Download the LoRA PEFT weights via ``firectl model download`` and inspect
     ``adapter_config.json`` + ``adapter_model.safetensors``.
"""

from __future__ import annotations

import argparse
import json
import os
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


def load_glm_tokenizer(hf_repo: str = DEFAULT_HF_TOKENIZER) -> tuple[Tokenizer, jinja2.Template, int]:
    tok = Tokenizer.from_file(hf_hub_download(hf_repo, "tokenizer.json"))
    ct_src = Path(hf_hub_download(hf_repo, "chat_template.jinja")).read_text()
    gen_cfg = json.loads(Path(hf_hub_download(hf_repo, "generation_config.json")).read_text())
    eos = gen_cfg.get("eos_token_id", 154820)
    eos_id = eos[0] if isinstance(eos, list) else int(eos)

    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
    tmpl = env.from_string(ct_src)
    return tok, tmpl, eos_id


def build_sft_datum(
    tok: Tokenizer,
    tmpl: jinja2.Template,
    eos_id: int,
    example: dict[str, str],
    reasoning_effort: str = "low",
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
    prompt_str = tmpl.render(messages=prompt_msgs, add_generation_prompt=True, reasoning_effort=reasoning_effort)
    full_str = tmpl.render(messages=full_msgs, add_generation_prompt=False, reasoning_effort=reasoning_effort)
    assert full_str.startswith(prompt_str), "Template mismatch: full string does not start with prompt"

    prompt_ids = tok.encode(prompt_str, add_special_tokens=False).ids
    full_ids = tok.encode(full_str, add_special_tokens=False).ids + [eos_id]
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
    output_model_id: str = "infer-climb-smoke-glm53",
    steps: int = 5,
    rank: int = 32,
    lr: float = 1e-4,
    cleanup_model: bool = False,
) -> dict[str, Any]:
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY must be set in environment")

    account_id = _get_account_id(api_key)
    print(f"[1/6] Loading tokenizer ({DEFAULT_HF_TOKENIZER}) for account={account_id}...")
    tok, tmpl, eos_id = load_glm_tokenizer()
    batch = [build_sft_datum(tok, tmpl, eos_id, ex) for ex in SMOKE_EXAMPLES]
    total_toks = sum(len(d.model_input.to_ints()) for d in batch)
    print(f"      Built batch of {len(batch)} datums ({total_toks} input tokens/step).")

    print(f"[2/6] Connecting to Fireworks Serverless Training API ({base_model}, rank={rank}, tier=free)...")
    t0 = time.monotonic()
    svc = sdk.FiretitanServiceClient(api_key=api_key, base_url=SERVERLESS_TRAINING_URL)
    result_summary: dict[str, Any] = {
        "account_id": account_id,
        "base_model": base_model,
        "output_model_id": output_model_id,
        "steps": [],
    }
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

        ckpt_label = f"smoke-step-{steps}"
        print(f"[4/6] Saving sampler checkpoint '{ckpt_label}'...")
        save_res = trainer.save_weights_for_sampler(ckpt_label).result()
        print(f"      Saved sampler snapshot: path={getattr(save_res, 'path', save_res)}")
        result_summary["sampler_snapshot"] = getattr(save_res, "path", str(save_res))

        ctrl = sdk.FireworksClient(api_key=api_key)
        # Wait briefly for GCS checkpoint scan to see the newly saved checkpoint
        promotable = None
        for attempt in range(10):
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

        # Append timestamp suffix if model id already exists? Use explicit output_model_id.
        model_info = ctrl.promote_session_checkpoint(
            name=promotable["name"],
            output_model_id=output_model_id,
            base_model=base_model,
        )
        full_model_name = model_info.get("name", f"accounts/{account_id}/models/{output_model_id}")
        print(f"      Promoted -> {full_model_name} | state={model_info.get('state')} kind={model_info.get('kind')}")
        result_summary["promoted_model"] = {
            "name": full_model_name,
            "state": model_info.get("state"),
            "kind": model_info.get("kind"),
        }
    finally:
        svc.close()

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
    parser = argparse.ArgumentParser(description="5-step Fireworks Serverless Training API smoke test")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-model-id", default=f"infer-climb-smoke-{int(time.time())}")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--cleanup-model", action="store_true", help="Delete the promoted smoke model after verifying download")
    args = parser.parse_args()
    summary = run_smoke(
        base_model=args.base_model,
        output_model_id=args.output_model_id,
        steps=args.steps,
        rank=args.rank,
        lr=args.lr,
        cleanup_model=args.cleanup_model,
    )
    print("\n=== SMOKE SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
