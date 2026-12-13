"""Open-source Fireworks Serverless Training API LoRA SFT trainer for infer-climb (Arm C).

Trains a LoRA adapter (r=32..64, attention + MLP, train_unembed=False) on
``accounts/fireworks/models/glm-5p3-flash`` (or ``inkling-2-small``) using
Fireworks' free Serverless Training tier (zero local PyTorch required):
  - Exact ``chat_template.jinja`` rendering with strict assistant-only loss masking
    (prompt tokens weight=0.0; reasoning + structured reply + EOS weight=1.0).
  - Large token-budgeted macro-batches (default 48-64 datums / <=110k tokens per step)
    to amortize shared free-tier queue latency (~60-80s/step).
  - Cosine LR schedule with linear warmup + AdamW weight decay + grad clipping.
  - Held-out validation NLL (step 0 baseline + every ``--eval-every`` steps).
  - Saves both resumable trainer state (``save_state`` for Step 4 GRPO RL init) and
    inference sampler snapshots (``save_weights_for_sampler`` for immediate Arm C eval
    and ``promote_session_checkpoint`` registration).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

import fireworks.training.sdk as sdk
from infer_climb.train.fireworks_smoke import (
    DEFAULT_BASE_MODEL,
    SERVERLESS_TRAINING_URL,
    detect_model_family,
    load_chat_tokenizer,
    resolve_hf_tokenizer,
)


def get_provider_types(provider: str) -> Any:
    """Return the SDK types module (``fireworks.training.sdk`` or ``tinker.types``) for ``provider``."""
    if provider == "fireworks":
        return sdk
    if provider == "tinker":
        import tinker.types as tinker_types

        return tinker_types
    raise ValueError(f"Unsupported provider {provider!r}; expected 'fireworks' or 'tinker'")


def close_provider_service(svc: Any, provider: str, *, errored: bool = False) -> None:
    """Close a Fireworks or Tinker ServiceClient cleanly."""
    if svc is None or not hasattr(svc, "close"):
        return
    if provider == "tinker":
        status = "errored" if errored else "success"
        res = svc.close(status)
        if hasattr(res, "result"):
            res.result()
    else:
        svc.close()


def _batch_response_tokens(batch: Sequence[Any]) -> float:
    total = 0.0
    for d in batch:
        inputs = getattr(d, "loss_fn_inputs", None) or {}
        w = inputs.get("weights")
        if w is not None and hasattr(w, "to_numpy"):
            total += float(np.sum(w.to_numpy() > 0.0))
    return total


def _extract_ce_nll_and_tokens(metrics: dict[str, Any], batch: Sequence[Any]) -> tuple[float, float, float]:
    """Return ``(loss_sum, resp_tokens, nll)`` across both Fireworks and Tinker metrics schemas."""
    resp_toks = float(metrics.get("response_tokens", 0.0) or 0.0)
    if resp_toks <= 0.0:
        resp_toks = _batch_response_tokens(batch)
    if "loss:sum" in metrics:
        loss_sum = float(metrics["loss:sum"])
        nll = loss_sum / max(1.0, resp_toks)
        return loss_sum, resp_toks, nll
    if "loss:mean" in metrics:
        nll = float(metrics["loss:mean"])
        loss_sum = nll * max(1.0, resp_toks)
        return loss_sum, resp_toks, nll
    loss_val = float(metrics.get("loss", 0.0) or 0.0)
    nll = loss_val / max(1.0, resp_toks) if resp_toks > 0.0 else loss_val
    return loss_val, resp_toks, nll


def encode_sft_record(
    tok: Any,
    tmpl: Any,
    eos_id: int,
    rec: dict[str, Any],
    *,
    max_seq_tokens: int = 16384,
    reasoning_effort: str = "low",
    template_kwargs: dict[str, Any] | None = None,
    types_mod: Any = sdk,
) -> tuple[Any, int, int] | None:
    """Convert one SFT JSONL record into a next-token-shifted assistant-masked Datum."""
    msgs = rec["messages"]
    prompt_msgs = msgs[:-1]
    kw = dict(template_kwargs) if template_kwargs is not None else {"reasoning_effort": reasoning_effort}
    prompt_str = tmpl.render(messages=prompt_msgs, add_generation_prompt=True, **kw)
    full_str = tmpl.render(messages=msgs, add_generation_prompt=False, **kw)
    if not full_str.startswith(prompt_str):
        return None

    prompt_ids = tok.encode(prompt_str, add_special_tokens=False).ids
    full_ids = tok.encode(full_str, add_special_tokens=False).ids
    if not full_ids or full_ids[-1] != eos_id:
        full_ids = full_ids + [eos_id]
    if len(full_ids) < 8 or len(full_ids) > max_seq_tokens:
        return None
    if full_ids[: len(prompt_ids)] != prompt_ids:
        return None

    input_ids = full_ids[:-1]
    target_ids = full_ids[1:]
    n_prompt_targets = max(0, len(prompt_ids) - 1)
    n_resp = len(target_ids) - n_prompt_targets
    if n_resp <= 0:
        return None
    weights = [0.0] * n_prompt_targets + [1.0] * n_resp

    datum = types_mod.Datum(
        model_input=types_mod.ModelInput.from_ints(input_ids),
        loss_fn_inputs={
            "target_tokens": types_mod.TensorData.from_numpy(np.asarray(target_ids, dtype=np.int64)),
            "weights": types_mod.TensorData.from_numpy(np.asarray(weights, dtype=np.float32)),
        },
    )
    return datum, len(input_ids), n_resp


def make_token_batches(
    items: list[tuple[sdk.Datum, int, int]],
    *,
    max_batch_size: int = 48,
    max_batch_tokens: int = 96000,
    seed: int = 42,
) -> list[list[sdk.Datum]]:
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)
    batches: list[list[sdk.Datum]] = []
    cur: list[sdk.Datum] = []
    cur_toks = 0
    for datum, n_toks, _n_resp in shuffled:
        if cur and (len(cur) >= max_batch_size or cur_toks + n_toks > max_batch_tokens):
            batches.append(cur)
            cur = []
            cur_toks = 0
        cur.append(datum)
        cur_toks += n_toks
    if cur:
        batches.append(cur)
    return batches


def cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup_steps: int) -> float:
    if step <= warmup_steps and warmup_steps > 0:
        return lr_max * (step / warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def eval_validation_loss(trainer: Any, val_batches: list[list[Any]]) -> dict[str, float]:
    total_loss = 0.0
    total_resp = 0.0
    for vb in val_batches:
        out = trainer.forward(vb, "cross_entropy").result()
        m = dict(getattr(out, "metrics", None) or {})
        lsum, rtoks, _nll = _extract_ce_nll_and_tokens(m, vb)
        total_loss += lsum
        total_resp += rtoks
    nll = total_loss / max(1.0, total_resp)
    return {"val_loss_sum": round(total_loss, 4), "val_resp_tokens": total_resp, "val_nll": round(nll, 5)}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Arm C LoRA via Fireworks or Tinker Serverless Training API")
    parser.add_argument("--provider", default="fireworks", choices=["fireworks", "tinker"])
    parser.add_argument("--train", type=Path, default=Path("data/sft_v1/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("data/sft_v1/val.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/sft_v1_glm53"))
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--hf-tokenizer", default=None, help="HF tokenizer repo or family alias (auto-detected if omitted)")
    parser.add_argument("--init-state", default=None, help="Optional resumable state checkpoint path")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-batch-size", type=int, default=48)
    parser.add_argument("--max-batch-tokens", type=int, default=96000)
    parser.add_argument("--max-seq-tokens", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-min", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--tier", default="free", choices=["free", "paid"])
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--promote-model-id", default="infer-climb-glm53-sft-v1")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.provider == "tinker":
        api_key = os.environ.get("TINKER_API_KEY")
        if not api_key:
            raise RuntimeError("TINKER_API_KEY must be set in environment")
    else:
        api_key = os.environ.get("FIREWORKS_API_KEY")
        if not api_key:
            raise RuntimeError("FIREWORKS_API_KEY must be set in environment")

    types_mod = get_provider_types(args.provider)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "train_log.jsonl"

    resolved_hf_tok = resolve_hf_tokenizer(base_model=args.base_model, hf_tokenizer=args.hf_tokenizer)
    family = detect_model_family(resolved_hf_tok)
    print(f"[1/4] Loading tokenizer ({resolved_hf_tok}, family={family}) and encoding train/val datasets...")
    tok, tmpl, eos_id, _stop_strings, _starts_in_think, template_kwargs = load_chat_tokenizer(resolved_hf_tok)
    train_items = []
    for ln in args.train.read_text().splitlines():
        if ln.strip():
            enc = encode_sft_record(
                tok,
                tmpl,
                eos_id,
                json.loads(ln),
                max_seq_tokens=args.max_seq_tokens,
                template_kwargs=template_kwargs,
                types_mod=types_mod,
            )
            if enc is not None:
                train_items.append(enc)
    val_items = []
    if args.val.exists():
        for ln in args.val.read_text().splitlines():
            if ln.strip():
                enc = encode_sft_record(
                    tok,
                    tmpl,
                    eos_id,
                    json.loads(ln),
                    max_seq_tokens=args.max_seq_tokens,
                    template_kwargs=template_kwargs,
                    types_mod=types_mod,
                )
                if enc is not None:
                    val_items.append(enc)
    if not train_items:
        raise RuntimeError(f"No valid training datums encoded from {args.train}")

    epoch_batches = [
        make_token_batches(
            train_items,
            max_batch_size=args.max_batch_size,
            max_batch_tokens=args.max_batch_tokens,
            seed=args.seed + ep,
        )
        for ep in range(args.epochs)
    ]
    val_batches = make_token_batches(val_items, max_batch_size=32, max_batch_tokens=64000, seed=0) if val_items else []
    total_steps = sum(len(b) for b in epoch_batches)
    warmup_steps = max(2, int(total_steps * 0.05))
    total_train_toks = sum(x[1] for x in train_items) * args.epochs
    print(
        f"      Encoded train={len(train_items)} val={len(val_items)} | "
        f"epochs={args.epochs} total_steps={total_steps} warmup={warmup_steps} | "
        f"total_tokens={total_train_toks/1e6:.2f}M"
    )

    if args.provider == "tinker":
        import tinker

        print(f"[2/4] Connecting to Tinker Training API ({args.base_model}, r={args.rank})...")
        svc: Any = tinker.ServiceClient(api_key=api_key)
    else:
        print(f"[2/4] Connecting to Fireworks Serverless Training API ({args.base_model}, r={args.rank}, tier={args.tier})...")
        svc = sdk.FiretitanServiceClient(api_key=api_key, base_url=SERVERLESS_TRAINING_URL)

    summary: dict[str, Any] = {
        "provider": args.provider,
        "base_model": args.base_model,
        "hf_tokenizer": resolved_hf_tok,
        "family": family,
        "init_state": args.init_state,
        "rank": args.rank,
        "alpha": args.alpha,
        "epochs": args.epochs,
        "train_rows": len(train_items),
        "val_rows": len(val_items),
        "total_steps": total_steps,
        "checkpoints": [],
    }
    run_errored = False
    try:
        session_name: str | None = None
        if args.provider == "tinker":
            if args.init_state:
                trainer = svc.create_training_client_from_state(args.init_state).result()
            else:
                trainer = svc.create_lora_training_client(
                    base_model=args.base_model,
                    rank=args.rank,
                    seed=args.seed,
                    train_mlp=True,
                    train_attn=True,
                    train_unembed=False,
                ).result()
            print(f"      Connected to Tinker ({args.base_model})")
        else:
            trainer = svc.create_lora_training_client(
                base_model=args.base_model,
                rank=args.rank,
                alpha=args.alpha,
                seed=args.seed,
                train_mlp=True,
                train_attn=True,
                train_unembed=False,
                training_tier=args.tier,
            )
            if args.init_state:
                trainer.load_state(args.init_state).result()
            session_name = svc.training_session_name
            summary["session_name"] = session_name
            print(f"      Connected | session={session_name}")

        # Step 0 validation baseline
        if val_batches:
            v0 = eval_validation_loss(trainer, val_batches)
            print(f"      step 0 (base): val_nll={v0['val_nll']} ({int(v0['val_resp_tokens'])} resp toks)")
            with log_path.open("a") as lf:
                lf.write(json.dumps({"step": 0, "epoch": 0.0, **v0}) + "\n")
            summary["step0_val"] = v0

        print(f"[3/4] Starting SFT training ({total_steps} optimizer steps)...")
        global_step = 0
        best_val_nll = float("inf")
        best_sampler_path = ""
        best_state_path = ""

        for ep_idx, batches in enumerate(epoch_batches, 1):
            for b_idx, batch in enumerate(batches, 1):
                global_step += 1
                lr_cur = cosine_lr(global_step, total_steps, args.lr, args.lr_min, warmup_steps)
                st = time.monotonic()
                fb = trainer.forward_backward(batch, "cross_entropy").result()
                trainer.optim_step(
                    types_mod.AdamParams(
                        learning_rate=lr_cur,
                        weight_decay=args.weight_decay,
                        grad_clip_norm=args.grad_clip_norm,
                    )
                ).result()
                dt = time.monotonic() - st
                m = dict(getattr(fb, "metrics", None) or {})
                _loss_sum, resp_toks, nll = _extract_ce_nll_and_tokens(m, batch)
                rec: dict[str, Any] = {
                    "step": global_step,
                    "epoch": round((ep_idx - 1) + b_idx / len(batches), 4),
                    "lr": round(lr_cur, 8),
                    "batch_size": len(batch),
                    "total_tokens": m.get("total_tokens:sum"),
                    "response_tokens": resp_toks,
                    "train_nll": round(nll, 5),
                    "wall_s": round(dt, 2),
                }
                print(
                    f"      step {global_step}/{total_steps} (ep {rec['epoch']:.2f}): "
                    f"train_nll={nll:.4f} lr={lr_cur:.2e} bs={len(batch)} resp={int(resp_toks)} ({dt:.1f}s)"
                )

                is_epoch_end = b_idx == len(batches)
                if val_batches and (global_step % args.eval_every == 0 or is_epoch_end):
                    val_m = eval_validation_loss(trainer, val_batches)
                    rec.update(val_m)
                    print(f"      -> VAL step {global_step}: val_nll={val_m['val_nll']:.4f}")
                    if val_m["val_nll"] < best_val_nll:
                        best_val_nll = val_m["val_nll"]
                        snap = trainer.save_weights_for_sampler(f"sft-best-step-{global_step}").result()
                        state = trainer.save_state(f"sft-state-best-step-{global_step}").result()
                        best_sampler_path = getattr(snap, "path", str(snap))
                        best_state_path = getattr(state, "path", str(state))
                        rec["best_sampler_path"] = best_sampler_path
                        rec["best_state_path"] = best_state_path
                        summary["checkpoints"].append(
                            {
                                "step": global_step,
                                "val_nll": val_m["val_nll"],
                                "sampler_path": best_sampler_path,
                                "state_path": best_state_path,
                            }
                        )
                        print(f"      -> Saved new BEST checkpoint: sampler={best_sampler_path} state={best_state_path}")
                elif global_step % args.save_every == 0 or is_epoch_end:
                    snap = trainer.save_weights_for_sampler(f"sft-step-{global_step}").result()
                    state = trainer.save_state(f"sft-state-step-{global_step}").result()
                    rec["sampler_path"] = getattr(snap, "path", str(snap))
                    rec["state_path"] = getattr(state, "path", str(state))
                    summary["checkpoints"].append(
                        {"step": global_step, "sampler_path": rec["sampler_path"], "state_path": rec["state_path"]}
                    )

                with log_path.open("a") as lf:
                    lf.write(json.dumps(rec) + "\n")

        # Save final checkpoint
        final_snap = trainer.save_weights_for_sampler("sft-final").result()
        final_state = trainer.save_state("sft-state-final").result()
        summary["final_sampler_path"] = getattr(final_snap, "path", str(final_snap))
        summary["final_state_path"] = getattr(final_state, "path", str(final_state))
        summary["best_sampler_path"] = best_sampler_path or summary["final_sampler_path"]
        summary["best_state_path"] = best_state_path or summary["final_state_path"]
        summary["best_val_nll"] = best_val_nll if best_val_nll < float("inf") else None

        # Promote best/final checkpoint to Fireworks account registry (Fireworks only)
        if args.provider == "fireworks" and args.promote_model_id and session_name:
            print(f"[4/4] Promoting latest checkpoint to '{args.promote_model_id}'...")
            ctrl = sdk.FireworksClient(api_key=api_key)
            promotable = None
            for _ in range(10):
                ckpts = ctrl.list_training_session_checkpoints(session_name)
                cands = [c for c in ckpts if c.get("promotable")]
                if cands:
                    promotable = max(
                        cands,
                        key=lambda row: datetime.fromisoformat(row["createTime"].replace("Z", "+00:00")),
                    )
                    break
                time.sleep(2.0)
            if promotable:
                model_info = ctrl.promote_session_checkpoint(
                    name=promotable["name"],
                    output_model_id=args.promote_model_id,
                    base_model=args.base_model,
                )
                summary["promoted_model"] = {
                    "name": model_info.get("name"),
                    "state": model_info.get("state"),
                    "kind": model_info.get("kind"),
                }
                print(f"      Promoted -> {model_info.get('name')} ({model_info.get('state')})")
    except BaseException:
        run_errored = True
        raise
    finally:
        close_provider_service(svc, args.provider, errored=run_errored)

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SFT TRAINING COMPLETE ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
