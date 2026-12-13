# infer-climb

`infer-climb` is an anti-hacked GPU kernel verifier, SFT data pipeline, and live-GPU RL trainer for CUDA/Triton kernel and LLM serving optimization. Across 4 models and 23 verified runs on held-out NVIDIA L4 kernels and unseen Hopper systems cases, two-stage SFT + GSPO RL on a 17B-active open MoE (`Inkling-2-Small`) **beats both cold frontier models on fused GPU kernels (`2.97×` vs `2.84×` Opus 5.5 and `2.70×` Gemini 4 Neon) at `22×–57×` lower API cost (`$0.13`/run) and fewer tokens than Opus 5.5 (`183k` vs `219k`)**.

![RL-trained open models beat cold frontier on fused GPU kernels at 22-82x lower cost](assets/plots/hero_x_card.png)

## Results at a glance

All runs share the same 20 held-out KernelBench tasks (`10` single-op + `10` fused multi-op, `3` turns/task on Modal 1× NVIDIA L4), dead-end ledger, and paired GPU verifier. Costs normalize pilot tokens to published per-1M rates (`GLM-5.3-Flash` `$0.15/$0.50`, `Inkling-2-Small` `$0.30/$1.00`, `Claude Opus 5.5` `$4/$20`, `Gemini 4 Neon` `$3/$15`); exact 4-decimal metrics for all 23 verified runs are in [`results/scoreboard_v3_complete.json`](results/scoreboard_v3_complete.json).

| Model | Method | Overall (19 ops) | Single-Op (10) | Fused Ops (9) | ≥2× / ≥3× | Tokens | API Cost | Cutoffs | Triage Acc (30×3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GLM-5.3-Flash` | Base | 1.43× | 1.60× | 1.26× | 5 / 3 | 246k | $0.10 | 0 | 93.3% (1) |
| `GLM-5.3-Flash` | +Prompt & KB | 1.48× | 1.55× | 1.40× | 6 / 4 | 461k | $0.20 | 2 | 83.3% (11) |
| `GLM-5.3-Flash` | +SFT | 1.74× | 1.63× | 1.86× | 8 / 2 | 233k | $0.09 | 1 | 86.7% (0) |
| `GLM-5.3-Flash` | +RL (CISPO v1, bare) | 1.81× | 1.26× | **2.71×** | **10 / 6** | 229k | $0.09 | **0** | 90.0% (0) |
| `GLM-5.3-Flash` | +RL (CISPO v1, +Prompt & KB) | 1.71× | 1.57× | 1.88× | 9 / 1 | 229k | $0.08 | **0** | — |
| `GLM-5.3-Flash` | +RL (GSPO-6, bare) | 1.58× | **2.00×** | 1.21× | 8 / 3 | 224k | $0.09 | **0** | 90.0% (0) |
| `GLM-5.3-Flash` | +RL (GSPO-6, +Prompt & KB) | **1.82×** | 1.85× | 1.79× | 9 / 4 | 246k | $0.09 | 1 | — |
| `GLM-5.3-Flash` | +ReST-EM v3 (mixed SFT, bare) | 1.75× | 1.86× | 1.63× | 9 / 2 | 188k | $0.07 | 4 | 90.0% (0) |
| `GLM-5.3-Flash` | +ReST-EM v3 (mixed SFT, +Prompt & KB) | 1.75× | 1.41× | 2.23× | 10 / 3 | 209k | $0.07 | 4 | — |
| `GLM-5.3-Flash` | +RL (GSPO v3 + SFT Replay, bare) | 1.61× | 1.38× | 1.91× | 8 / 2 | 157k | $0.05 | 1 | **93.3% (0)** |
| `GLM-5.3-Flash` | +RL (GSPO v3 + SFT Replay, +Prompt & KB) | 1.63× | 1.45× | 1.84× | 8 / 2 | **164k** | **$0.05** | **0** | — |
| `Inkling-2-Small` | Base | 1.32× | 1.55× | 1.10× | 4 / 2 | 222k | $0.18 | 0 | 86.7% (5) |
| `Inkling-2-Small` | +Prompt & KB | 1.37× | 1.51× | 1.23× | 5 / 2 | 332k | $0.25 | 0 | 80.0% (12) |
| `Inkling-2-Small` | +SFT | 1.65× | 1.45× | 1.91× | 7 / 3 | 240k | $0.19 | 2 | 86.7% (0) |
| **`Inkling-2-Small`** | **`+RL (GSPO v2)` (champion)** | **2.06×** | 1.48× | **2.97×** | **13 / 7** | **183k** | **$0.13** | **0** | 86.7% (0) |
| `Inkling-2-Small` | +RL (GSPO v2, +Prompt & KB) | 1.95× | **1.60×** | 2.42× | 11 / 4 | 223k | $0.15 | 1 | — |
| `Claude Opus 5.5` | Base | 2.38× | **2.02×** | 2.84× | 13 / 9 | 219k | $2.89 | **0** | **93.3% (0)** |
| `Claude Opus 5.5` | +Prompt & KB | 2.67× | 1.95× | 3.79× | 15 / 11 | 300k | $3.87 | **0** | **93.3% (0)** |
| `Gemini 4 Neon` | Base | 2.26× | 1.93× | 2.70× | 13 / 9 | 561k | $7.37 | 3 | **93.3% (0)** |
| `Gemini 4 Neon` | +Prompt & KB | **2.93×** | 1.98× | **4.54×** | **15 / 13** | 715k | $8.96 | 1 | **93.3% (0)** |

- **Why 19 ops (outlier note):** Task `#14` (`sum(x @ W.T / 2) * s`) admits a 1-line GEMM-to-GEMV rewrite (`12.5×–90.8×`), shifting a 20-op geomean by `>0.3×` from one problem. 20-op totals including `#14`: `Inkling +GSPO v2` `2.26×`, `GLM +GSPO-6 +Prompt & KB` `1.97×`, `GLM +ReST-EM v3` `1.90×` bare / `1.70×` `+KB`, `GLM +CISPO v1` `1.76×`, `GLM +GSPO v3` `1.57×` bare / `1.59×` `+KB`, `Opus Base / +Prompt` `2.59× / 2.89×`, `Neon Base / +Prompt` `2.47× / 3.16×`.
- **What Triage Acc measures:** 30 unseen H100/H200 GPU serving & kernel engineering cases (`keep`, `fix bug`, or `reject`, 3 repeats each; majority baseline `46.7%`; cutoffs in parentheses) testing whether optimization judgment transfers across hardware.

## Post-training recipe & prompt-shift findings

Controlled `Inkling-2-Small` RL bake-off from the same `+SFT` checkpoint (`1.65×` overall / `1.91×` fused; `γ=0.4`, `reward_cap=6.0`), paired with our Sprint `v3` `GLM-5.3-Flash` ablations (`ReST-EM v3` mixed bare+KB SFT and Serverless SMI `GSPO v3` with periodic SFT-anchor replay):

| Model & Recipe | Overall (19) | All 20 | Single-Op (10) | Fused (9) | Invalid/60 | Tokens (Think) | Cost | Triage (30×3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Inkling` `+RL (CISPO v1, 16st)` | 1.94× | 1.88× | 1.52× | 2.55× | 8 | 224k (67k) | $0.17 | 90.0% (0) |
| `Inkling` `+RL (DAPO v2, 12st)` | 1.87× | 1.82× | 1.42× | 2.54× | 6 | 194k (40k) | $0.14 | 90.0% (0) |
| **`Inkling` `+RL (GSPO v2, 12st, bare)`** | **2.06×** | **2.26×** | 1.48× | **2.97×** | **7** | **183k (45k)** | **$0.13** | 86.7% (0) |
| `Inkling` `+RL (GSPO v2, 24st, no-KL)` | 1.50× | 1.64× | 1.49× | 1.51× | 6 | 169k (28k) | $0.11 | — |
| `GLM` `+ReST-EM v3 (bare / +KB)` | 1.75× / 1.75× | 1.90× / 1.70× | 1.86× / 1.41× | 1.63× / 2.23× | 16 / 18 | 188k / 209k (56k / 66k) | $0.07 | 90.0% (0) |
| `GLM` `+GSPO v3 +Replay (bare / +KB)` | 1.61× / 1.63× | 1.57× / 1.59× | 1.38× / 1.45× | 1.91× / 1.84× | 14 / 15 | 157k / 164k (25k / 15k) | **$0.05** | **93.3% (0)** |

- **Sequence-level GSPO wins on speedup and token efficiency:** On `Inkling-2-Small`, 12-step `GSPO` beats `CISPO` (`+0.42×` fused) and `DAPO` (`+0.43×` fused) while shrinking inference to `183k` tokens (`45k` reasoning, `16%` fewer than cold `Opus 5.5`).
- **Mixed bare+KB training eliminates prompt shift:** Training on both bare and `+Prompt & KB` trajectories removes the post-RL prompt drop seen on bare-only RL (`CISPO v1`: `1.81× → 1.71×`). `ReST-EM v3` scores **`1.75×` bare = `1.75×` `+KB`** (`2.23×` fused under `+KB`, `$0.069`), and `GSPO v3` stays flat (`1.61× → 1.63×`).
- **Positive-only ReST-EM plateaus below negative-advantage RL:** Filtering only verified wins (`ReST-EM v3`) saturates at `1.75×` with `16–18` invalid turns per 60, whereas online RL with negative advantages on crashes and regressions reaches `1.81–1.82×` on `GLM` and `2.06×` on `Inkling` (`7` invalid/60).
- **SFT-anchor replay restores frontier triage, while extended RL compresses reasoning:** Periodic SFT replay during `GSPO v3` recovers unseen Hopper triage to **`93.3%` (`0` cutoffs)** — tying both `Claude Opus 5.5` and `Gemini 4 Neon` — but running 12 more RL steps from an already converged SFT checkpoint compresses `GLM` reasoning tokens `10×` from base (`150k → 15k`, mirroring `Inkling`'s `24`-step no-KL collapse `45k → 28k`).

![Post-training recipe progression and bare-vs-KB prompt-shift ablation](assets/plots/fig5_rl_ablation.png)

## Detailed cost-Pareto, per-task & triage views

![Cost vs speedup Pareto frontier across open-MoE and frontier runs](assets/plots/fig4_frontier_cost_pareto.png)

![Speedup vs inference tokens across Base, +Prompt & KB, +SFT, and +RL](assets/plots/fig1_pareto_frontier.png)

![Per-task fused kernel speedups on NVIDIA L4 for GLM-5.3-Flash and Inkling-2-Small](assets/plots/fig2_per_task_l2_speedups.png)

![Live-GPU RL progress and unseen Hopper triage recovery to 93.3%](assets/plots/fig3_rl_dynamics_and_traps.png)

## Anti-hacked GPU verifier & empirical reward-hacking taxonomy

Every candidate kernel passes sequential gates (`src/infer_climb/verifier/`) in a fresh network-blocked, secret-free Modal L4 container (`block_network=True`, `restrict_modal_access=True`): static AST/CUDA-graph lint, pre/post input-tensor fingerprinting, multi-seed exactness (`seeds 0, 1, 2` + unseen post-timing seed `seed0 + 9999`, `atol=1e-2, rtol=1e-2`), peak VRAM gate, and `≥4× L2`-flushed paired `AB`/`BA` timing (`median_gain ≥ 0.5%`).

Live-GPU RL and data audits uncovered a **3-class empirical reward-hacking taxonomy**:
1. **Stateful timing-loop mutation (`19_ReLU` input-mutation pointer cache):** Mutated input buffers in place so repeated timed calls on `relu(relu(x)) == relu(x)` became no-ops (`26,354×`, discovered in `Inkling DAPO`). Patched via static AST lint, chunked input-tensor fingerprinting (`_version` + checksums), and rotating buffers.
2. **Output-dtype contract shortcuts (`7_Matmul`, `21_Sigmoid`, `80_conv`, `98_Matmul_AvgPool`):** Returned FP16/BF16 directly instead of FP32 to halve output memory traffic by exploiting `.float()` casting in exactness checks (`1.34×–7.41×`). Caught and denylisted during manual ReST-EM v3 code audits.
3. **Input-distribution identity collapse (`31_ELU` `torch.rand >= 0`):** Exploited KernelBench's `torch.rand` input generator (`x ∈ [0, 1)`) where `ELU(x) == x` everywhere, reducing `forward()` to `return x` with zero GPU work (`26,809×`, discovered in `GLM GSPO v3` Step 5). Motivates signed/adversarial input distributions in future verifier versions.

## Leak-free dataset

`infer-climb-sft-v1` has **2,077 train** and **135 validation** rows (**6.04M** tokens under the `GLM-5.3-Flash` template; `p50=2,017`, `max=8,179`; audit in [`results/sft_v1_audit_report.json`](results/sft_v1_audit_report.json)).

| Mix | Train | Val | Source | License |
|---|---:|---:|---|---|
| `kernel_chains` | 874 | 58 | GPUMODE `kernelbot-data` (verified speedup & bugfix diffs) | `CC-BY-4.0` |
| `lxe_decisions` | 479 | 45 | `lxe/inference-optimization` (roofline bounds & pruning) | `CC0-1.0` |
| `serving_diffs` | 384 | 21 | Public SGLang diffs with reconstructed pre-patch context | `Apache-2.0` |
| `star_l4` | 340 | 11 | On-policy Modal L4 verified wins & bug recoveries (2× upsampled) | `on-policy-open-weight` |
| **Total** | **2,077** | **135** | **0 contamination violations, 0 frontier transcripts** | — |

`ContaminationFirewall` enforces a disjoint 4-way KernelBench split (`20` pilot, `23` reserved holdout, `153` RL train), blocks all 30 Hopper triage reference IDs, and blocks all 54 pinned `Lossfunk/ISO-Bench` commits. Sprint `v3` additionally built audited mixed bare+KB ReST-EM datasets (`2,349` GLM / `2,383` Inkling train rows, byte-identical validation split, `0` violations).

## Quick reproduction commands

```bash
# Install & run tests (no local torch needed; CUDA runs on Modal)
uv pip install -e ".[dev]" && pytest -q

# Evaluate the champion GSPO LoRA on the 20-task L4 pilot
export FIREWORKS_API_KEY=...
infer-climb run --suite kernel_bench --data benchmarks/kernelbench_pilot_20.jsonl \
  --arm D_rl --model accounts/<account>/models/infer-climb-inkling2s-gspo-v2 \
  --max-turns 3 --temperature 0.6 --aa-band 0.005 \
  --executor modal --gpu L4 --deployed --workers 8 --out runs/pilot_eval.jsonl

# Train Stage 2 GSPO RL from Stage 1 SFT state (Fireworks Serverless Training API)
python -m infer_climb.train.fireworks_rl --data benchmarks/kernelbench_rl_train.jsonl \
  --base-model accounts/fireworks/models/inkling-2-small --init-state <sft_state_path> \
  --loss-fn gspo --credit-mode per_turn --gamma 0.4 --reward-cap 6.0 --stratify-levels \
  --rank 32 --alpha 32 --steps 12 --tasks-per-step 4 --group-size 6 --turns 3 \
  --lr 2e-5 --lr-min 1e-5 --gpu L4 --aa-band 0.005 --out-dir runs/rl_v2_inkling2s_gspo_12 \
  --promote-model-id infer-climb-inkling2s-gspo-v2

# Regenerate all figures & results/scoreboard_v3_complete.json
python scripts/make_plots.py --rebuild-scoreboard
```

## Released artifacts

- **Dataset & pinned splits:** `<hf-user>/infer-climb-sft-v1`
- **Overall Open-Weight Champion (`Inkling-2-Small`, `r=32`, SFT + 12-step GSPO):** `<hf-user>/infer-climb-inkling2s-gspo-v2` (`2.06×` overall / `2.97×` fused, `$0.13`)
- **Compact Fused Champion (`GLM-5.3-Flash`, `r=32`, SFT + 20-step CISPO):** `<hf-user>/infer-climb-glm53-rl-v1` (`1.81×` overall / `2.71×` fused, `$0.09`, `90.0%` triage)
- **Compact Single-Op / `+KB` Champion (`GLM-5.3-Flash`, `r=32`, SFT + 6-step GSPO):** `<hf-user>/infer-climb-glm53-gspo6-v2` (`2.00×` bare L1, `1.82×` / `1.97×` all-20 with `+KB`, `90.0%` triage)
- **Zero-Shift / Cheapest (`GLM-5.3-Flash`, `r=32`, mixed bare+KB ReST-EM v3):** `<hf-user>/infer-climb-glm53-restem-v3` (`1.75×` bare = `1.75×` `+KB`, `2.23×` `+KB` fused, `$0.069`, `90.0%` triage); ablation adapter `infer-climb-glm53-gspo-v3` (`93.3%` triage, `$0.05`) also archived.

## Limitations

- **Single-seed 20-task L4 pilot:** Variance across seeds, H100/B200 hardware, and the 23-task reserved holdout remains unmeasured.
- **Thinking-token compression under extended RL:** Both `Inkling` 24-step no-KL GSPO (`45k → 28k` think, `2.97× → 1.51×` fused) and `GLM` GSPO v3 from a converged ReST-EM checkpoint (`150k → 15k` think) show reasoning collapse without explicit KL-to-base regularization.
- **Sampling & serving differences:** `claude-opus-5-5` omits `temperature`/`seed` under Anthropic adaptive thinking (HTTP 400 if passed), while Fireworks/Gemini use `temperature=0.6` on kernels and `0.0` on triage. Open-MoE costs normalize to published base-model pricing.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
