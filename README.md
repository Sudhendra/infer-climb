# infer-climb

`infer-climb` is an anti-hacked GPU kernel verifier, SFT data pipeline, and live-GPU RL trainer for CUDA/Triton kernel and LLM serving optimization. Across 4 models and 12 configurations on held-out NVIDIA L4 kernels and unseen Hopper systems cases, two-stage SFT + RL on 17–18B-active open MoEs (`GLM-5.3-Flash`, `Inkling-2-Small`) matches cold frontier fused-kernel speedups (`2.71×` vs `2.70×–2.84×`) at `32×–82×` lower API cost.

![RL-trained open models match frontier GPU kernels at 32-82x lower cost](assets/plots/hero_x_card.png)

## Results at a glance

All 12 runs share the same 20 held-out KernelBench tasks (`10` single-op + `10` fused multi-op, `3` turns/task on Modal 1× NVIDIA L4), dead-end ledger, and paired GPU verifier. Costs normalize pilot tokens to published per-1M rates (`GLM-5.3-Flash` `$0.15/$0.50`, `Inkling-2-Small` `$0.30/$1.00`, `Claude Opus 5.5` `$4/$20`, `Gemini 4 Neon` `$3/$15`); exact 4-decimal numbers are in [`results/scoreboard_4models_12arms_v1.json`](results/scoreboard_4models_12arms_v1.json).

| Model | Method | Overall (19 ops) | Single-Op (10) | Fused Ops (9) | ≥2× / ≥3× | Tokens | API Cost | Cutoffs | Triage Acc (30×3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GLM-5.3-Flash` | Base | 1.43× | 1.60× | 1.26× | 5 / 3 | 246k | $0.10 | 0 | 93.3% (1) |
| `GLM-5.3-Flash` | +Prompt & KB | 1.48× | 1.55× | 1.40× | 6 / 4 | 461k | $0.20 | 2 | 83.3% (11) |
| `GLM-5.3-Flash` | +SFT | 1.74× | 1.63× | 1.86× | 8 / 2 | 233k | $0.09 | 1 | 86.7% (0) |
| `GLM-5.3-Flash` | +RL | **1.81×** | 1.26× | **2.71×** | **10 / 6** | 229k | **$0.09** | **0** | **90.0% (0)** |
| `Inkling-2-Small` | Base | 1.32× | 1.55× | 1.10× | 4 / 2 | 222k | $0.18 | 0 | 86.7% (5) |
| `Inkling-2-Small` | +Prompt & KB | 1.37× | 1.51× | 1.23× | 5 / 2 | 332k | $0.25 | 0 | 80.0% (12) |
| `Inkling-2-Small` | +SFT | 1.65× | 1.45× | 1.91× | 7 / 3 | 240k | $0.19 | 2 | 86.7% (0) |
| `Inkling-2-Small` | +RL | **1.94×** | 1.52× | **2.55×** | **10 / 5** | 224k | **$0.17** | **0** | **90.0% (0)** |
| `Claude Opus 5.5` | Base | 2.38× | **2.02×** | 2.84× | 13 / 9 | **219k** | $2.89 | **0** | **93.3% (0)** |
| `Claude Opus 5.5` | +Prompt & KB | 2.67× | 1.95× | 3.79× | 15 / 11 | 300k | $3.87 | **0** | **93.3% (0)** |
| `Gemini 4 Neon` | Base | 2.26× | 1.93× | 2.70× | 13 / 9 | 561k | $7.37 | 3 | **93.3% (0)** |
| `Gemini 4 Neon` | +Prompt & KB | **2.93×** | 1.98× | **4.54×** | **15 / 13** | 715k | $8.96 | 1 | **93.3% (0)** |

- **Why 19 ops (outlier note):** Task `#14` (`sum(x @ W.T / 2) * s`) admits a 1-line GEMM-to-GEMV rewrite (`12.5×–90.8×`), which shifts a 20-task geomean by `>0.3×` from one problem; 20-task totals incl. `#14` are GLM `1.76× / 1.65× / 1.69× / 1.76×`, Inkling `1.48× / 1.53× / 1.61× / 1.88×`, Opus `2.59× / 2.89×`, Neon `2.47× / 3.16×`.
- **What Triage Acc measures:** 30 unseen H100/H200 GPU serving & kernel engineering cases (`keep`, `fix bug`, or `reject`, 3 repeats each; majority baseline `46.7%`; cutoffs in parentheses) testing whether optimization judgment transfers across hardware without overfitting.

## Key findings

- **RL-trained open models match cold frontier on fused kernels at `32×–82×` lower cost:** `GLM-5.3-Flash +RL` hits `2.71×` on fused ops at `$0.09`/run, matching cold `Gemini 4 Neon` (`2.70×` at `$7.37`) and tracking cold `Claude Opus 5.5` (`2.84×` at `$2.89`). `Inkling-2-Small +RL` reaches `1.94×` overall and `2.55×` on fused ops at `$0.17`.
- **Prompting is capability-gated:** Adding methodology prompts + a roofline knowledge base lifts frontier fused-kernel speedups by `+34%` on Opus (`3.79×`) and `+68%` on Neon (`4.54×`), but bloats open-MoE tokens `+50%–87%` for only `+11%–12%` fused gain while dropping triage accuracy `-7` to `-10` pts (`11–12` cutoffs).
- **Baking skills into weights transfers across hardware:** SFT + live-GPU RL eliminates length cutoffs (`11–12 → 0`) and restores both open MoEs to `90.0%` (`27/30`) on unseen Hopper triage cases — within 1 case of the `93.3%` (`28/30`) frontier ceiling.
- **Frontier head-to-head:** Cold `Claude Opus 5.5` beats cold `Gemini 4 Neon` on overall (`2.38×` vs `2.26×`) and fused speedup (`2.84×` vs `2.70×`) with `0` cutoffs at `2.6×` lower cost (`$2.89` vs `$7.37`), while `Gemini 4 Neon +Prompt & KB` sets the ceiling at `2.93×` overall and `4.54×` fused (`$8.96`).

## Detailed ablations & dynamics

![Cost vs speedup Pareto frontier across all 12 open-MoE and frontier runs](assets/plots/fig4_frontier_cost_pareto.png)

![Speedup vs inference tokens across Base, +Prompt & KB, +SFT, and +RL](assets/plots/fig1_pareto_frontier.png)

![Per-task fused kernel speedups on NVIDIA L4 for GLM-5.3-Flash and Inkling-2-Small](assets/plots/fig2_per_task_l2_speedups.png)

![Unseen Hopper triage accuracy and live-GPU RL progress for Inkling-2-Small](assets/plots/fig3_rl_dynamics_and_traps.png)

## Anti-hacked GPU verifier

Every candidate kernel passes five sequential gates (`src/infer_climb/verifier/`) before receiving a keep verdict or positive RL reward:

- **Static AST & CUDA-graph lint:** Blocks timer monkey-patching, output caching, skipped work, and CUDA-graph capture footguns (`.item()`/`.tolist()` stalls, pageable H2D copies, `record_stream` OOMs, Hopper `wgmma` serialization triggers).
- **Isolated Modal subprocess:** Runs in a fresh, network-blocked, secret-free container (`block_network=True`, `restrict_modal_access=True`) with trusted `torch.cuda.Event` / `synchronize` / `manual_seed` references captured before importing candidate code.
- **Multi-seed exactness:** Validates outputs against the pinned reference across seeds `(0, 1, 2)` plus a fresh post-timing seed (`seed0 + 9999`) to catch memoized warmup outputs (`atol=1e-2, rtol=1e-2`).
- **Peak VRAM gate:** Measures baseline and candidate peak allocated memory independently and rejects regressions above headroom.
- **L2-flushed paired ABBA timing:** Zeroes a `≥4× L2` flush buffer before every timed call, runs order-swapped `AB` and `BA` blocks, and accepts only when both orders agree and `median_gain ≥ 0.5%`.

## Leak-free dataset

`infer-climb-sft-v1` has **2,077 train** and **135 validation** rows (**6.04M** tokens under the `GLM-5.3-Flash` template; `p50=2,017`, `max=8,179`; audit in [`results/sft_v1_audit_report.json`](results/sft_v1_audit_report.json)).

| Mix | Train | Val | Source | License |
|---|---:|---:|---|---|
| `kernel_chains` | 874 | 58 | GPUMODE `kernelbot-data` (verified speedup & bugfix diffs) | `CC-BY-4.0` |
| `lxe_decisions` | 479 | 45 | `lxe/inference-optimization` (roofline bounds & pruning) | `CC0-1.0` |
| `serving_diffs` | 384 | 21 | Public SGLang diffs with reconstructed pre-patch context | `Apache-2.0` |
| `star_l4` | 340 | 11 | On-policy Modal L4 verified wins & bug recoveries (2× upsampled) | `on-policy-open-weight` |
| **Total** | **2,077** | **135** | **0 contamination violations, 0 frontier transcripts** | — |

`ContaminationFirewall` enforces a disjoint 4-way KernelBench split (`20` pilot, `23` reserved holdout, `153` RL train), blocks all 30 Hopper triage reference IDs, and blocks all 54 pinned `Lossfunk/ISO-Bench` commits.

## Quick reproduction commands

```bash
# Install & run tests (no local torch needed; CUDA runs on Modal)
uv pip install -e ".[dev]" && pytest -q

# Evaluate an RL adapter on the 20-task L4 pilot
export FIREWORKS_API_KEY=...
infer-climb run --suite kernel_bench --data benchmarks/kernelbench_pilot_20.jsonl \
  --arm D_rl --model accounts/<account>/models/infer-climb-glm53-rl-v1 \
  --max-turns 3 --temperature 0.6 --aa-band 0.005 \
  --executor modal --gpu L4 --deployed --workers 8 --out runs/pilot_eval.jsonl

# Evaluate frontier models (Claude Opus 5.5 via ANTHROPIC_API_KEY, Gemini 4 Neon via GEMINI_API_KEY)
infer-climb run --suite kernel_bench --data benchmarks/kernelbench_pilot_20.jsonl \
  --arm B_lxe_method --use-lxe-kb --model claude-opus-5-5 \
  --max-turns 3 --aa-band 0.005 --executor modal --gpu L4 --deployed --workers 8 \
  --out runs/opus55_prompt_kb.jsonl

# Evaluate on the 30-case unseen Hopper triage suite (3 repeats)
infer-climb trap-eval traps/okc_trap_suite_v1.jsonl --arm D_rl \
  --model accounts/<account>/models/infer-climb-glm53-rl-v1 --repeats 3 --out runs/triage_eval.json

# Stage 1 SFT + Stage 2 live-GPU RL (Fireworks Serverless Training API)
python -m infer_climb.train.fireworks_sft --train data/sft_v1/train.jsonl --val data/sft_v1/val.jsonl \
  --base-model accounts/fireworks/models/glm-5p3-flash --rank 32 --alpha 32 --epochs 2 --lr 1e-4 --lr-min 1e-5 \
  --out-dir runs/sft_v1_glm53 --promote-model-id infer-climb-glm53-sft-v1

python -m infer_climb.train.fireworks_rl --data benchmarks/kernelbench_rl_train.jsonl \
  --base-model accounts/fireworks/models/glm-5p3-flash --init-state <sft_state_path> \
  --loss-fn cispo --rank 32 --alpha 32 --steps 20 --tasks-per-step 4 --group-size 4 --turns 2 \
  --lr 2e-5 --lr-min 5e-6 --gpu L4 --aa-band 0.005 --out-dir runs/rl_v1_glm53 --promote-model-id infer-climb-glm53-rl-v1

# Regenerate all figures (add --rebuild-scoreboard to recompute JSON from raw logs)
python scripts/make_plots.py
```

## Released artifacts

- **Dataset & pinned splits:** `<hf-user>/infer-climb-sft-v1`
- **`GLM-5.3-Flash` RL LoRA (`r=32`, SFT + 20-step RL):** `<hf-user>/infer-climb-glm53-rl-v1`
- **`Inkling-2-Small` RL LoRA (`r=32`, SFT + 16-step RL):** `<hf-user>/infer-climb-inkling2s-rl-v1`

## Limitations

- **Single-seed 20-task L4 pilot:** Variance across seeds, H100/B200 hardware, and the 23-task reserved holdout remains unmeasured.
- **GLM-5.3-Flash single-op trade-off under RL:** Under the fused-heavy RL mix, `GLM-5.3-Flash +RL` traded single-op geomean (`1.63× → 1.26×`) for fused-kernel gains (`1.86× → 2.71×`); `Inkling-2-Small +RL` improved both (`1.45× → 1.52×` single-op, `1.91× → 2.55×` fused).
- **Sampling & serving differences:** `claude-opus-5-5` omits `temperature`/`seed` under Anthropic adaptive thinking (HTTP 400 if passed), while Fireworks/Gemini use `temperature=0.6` on kernels and `0.0` on triage. `Inkling-2-Small` `+SFT`/`+RL` ran on Fireworks' training sampler rather than serverless SMI; costs normalize to published base-model pricing.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
