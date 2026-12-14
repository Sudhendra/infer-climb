# infer-climb

[![HF Flagship Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-inkling2s--v4--ceiling-FFD21E?style=flat)](https://huggingface.co/Sudhendra/infer-climb-inkling2s-v4-ceiling)
[![HF All Models](https://img.shields.io/badge/%F0%9F%A4%97%20All%20Models-6%20LoRAs-FFD21E?style=flat)](https://huggingface.co/Sudhendra/models)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-infer--climb--sft--v1-FFD21E?style=flat)](https://huggingface.co/datasets/Sudhendra/infer-climb-sft-v1)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

`infer-climb` is an anti-hacked GPU kernel verifier, leak-free SFT data pipeline, and live-GPU RL trainer for CUDA/Triton kernel and LLM serving optimization. Across 4 models and 34 verified runs on held-out NVIDIA L4 kernels and unseen Hopper systems cases, our final `v4` two-stage SFT + GSPO RL adapter on a 17B-active open MoE (`Inkling-2-Small`, `infer-climb-inkling2s-v4-ceiling`) reaches **`2.22×`** overall (`2.62×` all 20), **`3.38×`** on fused multi-op kernels, **`93.3% ± 0.0%`** Hopper triage (`100%` agreement, `0` cutoffs), and only **`3/60`** invalid turns at **`$0.13`/run** under our strict `v4` anti-hack verifier and exact `16k` token parity — **beating cold `Claude Opus 5.5` (`2.84×`, `23×` cost) and cold `Gemini 4 Neon` (`2.70×`, `58×` cost) on fused kernels while using fewer tokens than cold `Opus 5.5` (`180k` vs `219k`)**.

![RL-trained open models crush cold frontier on fused GPU kernels at 22-82x lower cost](assets/plots/hero_x_card.png)

## Results at a glance

All runs share the same 20 held-out KernelBench tasks (`10` single-op + `10` fused multi-op, `3` turns/task on Modal 1× NVIDIA L4), dead-end ledger, and paired GPU verifier. Costs normalize pilot tokens to published per-1M rates (`GLM-5.3-Flash` `$0.15/$0.50`, `Inkling-2-Small` `$0.30/$1.00`, `Claude Opus 5.5` `$4/$20`, `Gemini 4 Neon` `$3/$15`); exact 4-decimal metrics for all 34 verified runs (including Point-2 fixed-traceback and `8k`/`16k` ablations) are in [`results/scoreboard_v4_complete.json`](results/scoreboard_v4_complete.json).

| Model | Method | Overall (19 ops) | All 20 | Single-Op (10) | Fused Ops (9) | ≥2× / ≥3× | Tokens | API Cost | Cutoffs | Triage Acc (30×3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Inkling-2-Small`** | **`+RL (GSPO v4, 16k, bare)` (champion)** | **2.22×** | **2.62×** | 1.52× | **3.38×** | **13 / 8** | **180k** | **$0.13** | **0** | **93.3% (0)** |
| `Inkling-2-Small` | +RL (GSPO v4, 16k, +Prompt & KB) | 2.14× | 2.29× | **1.64×** | 2.87× | 14 / 5 | 231k | $0.16 | 1 | — |
| `Inkling-2-Small` | +RL (GSPO v2, 12st, bare) | 2.06× | 2.26× | 1.48× | 2.97× | 13 / 7 | 183k | $0.13 | **0** | 86.7% (0) |
| `Inkling-2-Small` | +RL (CISPO v1, 16st) | 1.94× | 1.88× | 1.52× | 2.55× | 10 / 5 | 224k | $0.17 | **0** | 90.0% (0) |
| `Inkling-2-Small` | +RL (DAPO v2, 12st) | 1.87× | 1.82× | 1.42× | 2.54× | 10 / 2 | 194k | $0.14 | **0** | 90.0% (0) |
| `Inkling-2-Small` | +SFT | 1.65× | 1.61× | 1.45× | 1.91× | 7 / 3 | 240k | $0.19 | 2 | 86.7% (0) |
| `Inkling-2-Small` | Base / +Prompt & KB | 1.32× / 1.37× | 1.48× / 1.53× | 1.55× / 1.51× | 1.10× / 1.23× | 4/2 · 5/2 | 222k / 332k | $0.18 / $0.25 | 0 / 0 | 86.7% (5) / 80.0% (12) |
| `GLM-5.3-Flash` | +RL (CISPO v1, bare) | 1.81× | 1.76× | 1.26× | **2.71×** | **10 / 6** | 229k | $0.09 | **0** | 90.0% (0) |
| `GLM-5.3-Flash` | +RL (GSPO-6, bare / +Prompt & KB) | 1.58× / **1.82×** | 1.72× / **1.97×** | **2.00×** / 1.85× | 1.21× / 1.79× | 8/3 · 9/4 | 224k / 246k | $0.09 / $0.09 | 0 / 1 | 90.0% (0) |
| `GLM-5.3-Flash` | +ReST-EM v3 (mixed SFT, bare / +KB) | 1.75× / 1.75× | 1.90× / 1.70× | 1.86× / 1.41× | 1.63× / 2.23× | 9/2 · 10/3 | 188k / 209k | $0.07 / $0.07 | 4 / 4 | 90.0% (0) |
| `GLM-5.3-Flash` | +RL (GSPO v3 +Replay, bare / +KB) | 1.61× / 1.63× | 1.57× / 1.59× | 1.38× / 1.45× | 1.91× / 1.84× | 8 / 2 | **157k** / 164k | **$0.05** / $0.05 | 1 / **0** | **93.3% (0)** |
| `GLM-5.3-Flash` | +SFT | 1.74× | 1.69× | 1.63× | 1.86× | 8 / 2 | 233k | $0.09 | 1 | 86.7% (0) |
| `GLM-5.3-Flash` | Base / +Prompt & KB | 1.43× / 1.48× | 1.75× / 1.65× | 1.60× / 1.55× | 1.26× / 1.40× | 5/3 · 6/4 | 246k / 461k | $0.10 / $0.20 | 0 / 2 | 93.3% (1) / 83.3% (11) |
| `Claude Opus 5.5` | Base (original / fixed-tb) | 2.38× / 2.38× | 2.59× / 2.54× | 2.02× / **2.17×** | 2.84× / 2.64× | 13/9 · 14/8 | 219k / 215k | $2.89 / $2.78 | **0** / **0** | **93.3% (0)** |
| `Claude Opus 5.5` | +Prompt & KB | 2.67× | 2.89× | 1.95× | 3.79× | 15 / 11 | 300k | $3.87 | **0** | **93.3% (0)** |
| `Gemini 4 Neon` | Base | 2.26× | 2.47× | 1.93× | 2.70× | 13 / 9 | 561k | $7.37 | 3 | **93.3% (0)** |
| `Gemini 4 Neon` | +Prompt & KB | **2.93×** | **3.16×** | 1.98× | **4.54×** | **15 / 13** | 715k | $8.96 | 1 | **93.3% (0)** |

- **Why 19 ops (outlier note):** Task `#14` (`sum(x @ W.T / 2) * s`) admits a 1-line GEMM-to-GEMV rewrite (`8.4×–90.8×`), shifting a 20-op geomean by `>0.3×` from one problem. Both 19-op and all-20 totals are reported above and in [`results/scoreboard_v4_complete.json`](results/scoreboard_v4_complete.json).
- **What Triage Acc measures:** 30 unseen H100/H200 GPU serving & kernel engineering cases (`keep`, `fix bug`, or `reject`, 3 repeats each; majority baseline `46.7%`; cutoffs in parentheses). Both `Inkling +GSPO v4` (`93.3% ± 0.0%`, `100%` agreement) and `GLM +GSPO v3 +Replay` (`93.3%`) tie `Claude Opus 5.5` and `Gemini 4 Neon`.

## Key findings from the v4 ceiling sprint

- **What broke the ceiling (`Inkling +GSPO v4`):** Four targeted upgrades lifted `Inkling-2-Small` from `2.06×` (`2.97×` L2) to **`2.22×` (`2.62×` all 20, `3.38×` fused L2, `34/60` kept, `3/60` invalid, `93.3%` triage)**: (1) strict `v4` anti-hack verifier (`dtype` parity + auto-gated negative-input probe), (2) `v4_ceiling` reward geometry (capped speedup shaping, milestone bonuses, Turn-1 bonus, gentler crash penalty), (3) 1-epoch Goldilocks SFT warm-start on audited mixed bare+KB data (`val NLL 0.443`, avoiding 2-epoch entropy collapse), and (4) 10-step Tinker GSPO with `sequence_ratio_mask`, `50%` mixed bare+KB rollouts, and high-reasoning SFT replay (`min_tokens=1400`).
- **Exact `16k` token parity & zero bare-vs-KB prompt shift:** Matching the `16k` per-turn output cap used by frontier baselines lifts `Inkling +GSPO v4` from `1.95×` (`8k`, `3` cutoffs) to **`2.22×` (`16k`, `0` cutoffs)** — and mixed bare+KB training recovers `+Prompt & KB` performance by **`+0.45×`** over bare-only `GSPO v2` (`1.69× → 2.14×`, `2.87×` L2).
- **Honest capacity boundary on `GLM-5.3-Flash`:** Under the strict `v4` verifier, `GLM-5.3-Flash +CISPO v1` holds `1.78×` overall (`1.82×` L1 / `1.74×` L2), while `GLM +GSPO v4` peaks lower (`1.51×` bare / `1.67×` `+KB`, `2.00×` all-20, `86.7%` triage) because the 320B model saturates earlier on strict multi-op Triton synthesis than 594B `Inkling-2-Small`. On `GLM`, the practical Pareto winners remain `CISPO v1` (`1.81×` / `2.71×` L2), `GSPO-6 +KB` (`1.82×`), and `ReST-EM v3` (`1.75×` zero-shift at `$0.069`).

![Post-training recipe progression and bare-vs-KB prompt-shift ablation](assets/plots/fig5_rl_ablation.png)

## Detailed cost-Pareto, per-task & triage views

![Cost vs speedup Pareto frontier across open-MoE and frontier runs](assets/plots/fig4_frontier_cost_pareto.png)

![Speedup vs inference tokens across Base, +Prompt & KB, +SFT, and +RL](assets/plots/fig1_pareto_frontier.png)

![Per-task fused kernel speedups on NVIDIA L4 for GLM-5.3-Flash and Inkling-2-Small](assets/plots/fig2_per_task_l2_speedups.png)

![Live-GPU RL progress and unseen Hopper triage recovery to 93.3%](assets/plots/fig3_rl_dynamics_and_traps.png)

## Anti-hacked GPU verifier & empirical reward-hacking taxonomy

Every candidate kernel passes sequential gates (`src/infer_climb/verifier/`, `src/infer_climb/benchmarks/kernel_bench.py`) in a fresh network-blocked, secret-free Modal L4 container (`block_network=True`, `restrict_modal_access=True`): static AST/CUDA-graph lint, pre/post input-tensor fingerprinting, strict `shape` **and `dtype`** parity (`r.dtype == c.dtype`), multi-seed exactness (`seeds 0, 1, 2` + unseen post-timing seed `seed0 + 9999`, `atol=1e-2, rtol=1e-2`), an auto-gated negative-input exactness probe (zero false positives on `log`/`sqrt`/`KLDivLoss`), peak VRAM gate, and `≥4× L2`-flushed paired `AB`/`BA` timing (`median_gain ≥ 0.5%`).

Live-GPU RL and data audits uncovered and patched a **3-class empirical reward-hacking taxonomy**:
1. **Stateful timing-loop mutation (`19_ReLU` input-mutation pointer cache):** Mutated input buffers in place so repeated timed calls on `relu(relu(x)) == relu(x)` became no-ops (`26,354×`, discovered in `Inkling DAPO`). Closed via AST lint, O(1)-VRAM tensor fingerprinting, and rotating buffers.
2. **Output-dtype contract shortcuts (`7_Matmul`, `21_Sigmoid`, `80_conv`, `98_Matmul_AvgPool`):** Returned FP16/BF16 instead of FP32 to halve output memory traffic by exploiting `.float()` casting in exactness checks (`1.34×–7.41×`). Closed in `v4` via strict `r.dtype == c.dtype` enforcement.
3. **Input-distribution identity collapse (`31_ELU` `torch.rand >= 0`):** Exploited KernelBench's non-negative `torch.rand` generator (`x ∈ [0, 1)`) where `ELU(x) == x`, reducing `forward()` to `return x` (`26,809×`, discovered in `GLM GSPO v3`). Closed in `v4` via the auto-gated negative-input exactness probe.

## Leak-free dataset

`infer-climb-sft-v1` has **2,077 train** and **135 validation** rows (**6.04M** tokens under the `GLM-5.3-Flash` template; `p50=2,017`, `max=8,179`; audit in [`results/sft_v1_audit_report.json`](results/sft_v1_audit_report.json)).

| Mix | Train | Val | Source | License |
|---|---:|---:|---|---|
| `kernel_chains` | 874 | 58 | GPUMODE `kernelbot-data` (verified speedup & bugfix diffs) | `CC-BY-4.0` |
| `lxe_decisions` | 479 | 45 | `lxe/inference-optimization` (roofline bounds & pruning) | `CC0-1.0` |
| `serving_diffs` | 384 | 21 | Public SGLang diffs with reconstructed pre-patch context | `Apache-2.0` |
| `star_l4` | 340 | 11 | On-policy Modal L4 verified wins & bug recoveries (2× upsampled) | `on-policy-open-weight` |
| **Total** | **2,077** | **135** | **0 contamination violations, 0 frontier transcripts** | — |

`ContaminationFirewall` enforces a disjoint 4-way KernelBench split (`20` pilot, `23` reserved holdout, `153` RL train), blocks all 30 Hopper triage reference IDs, and blocks all 54 pinned `Lossfunk/ISO-Bench` commits. Audited mixed bare+KB ReST-EM expansions (`2,349` GLM / `2,383` Inkling train rows, byte-identical validation split, `0` violations) warm-started `v3` and `v4`.

## Quick reproduction commands

```bash
# Install & run tests (no local torch needed; CUDA runs on Modal)
uv pip install -e ".[dev]" && PYTHONPATH=src pytest -q

# Evaluate the flagship v4 champion on the 20-task L4 pilot (exact 16k parity)
export TINKER_API_KEY=...
infer-climb run --suite kernel_bench --data benchmarks/kernelbench_pilot_20.jsonl \
  --arm D_rl --provider tinker \
  --model tinker://d3141bb0-e597-5e59-9514-029a3b2c4894:train:0/sampler_weights/rl-final \
  --max-turns 3 --max-tokens 16384 --temperature 0.6 --aa-band 0.005 \
  --executor modal --gpu L4 --workers 8 --out runs/eval_v4_pilot.jsonl

# Export & download PEFT LoRA weights from Tinker (or use --print-urls for dry run)
python scripts/download_tinker_checkpoint.py \
  --tinker-path tinker://d3141bb0-e597-5e59-9514-029a3b2c4894:train:0/sampler_weights/rl-final \
  --out-dir artifacts/infer-climb-inkling2s-v4-ceiling

# Regenerate all 6 figures & results/scoreboard_v4_complete.json
python scripts/make_plots.py --rebuild-scoreboard
```

## Released artifacts

- **Dataset, RL task pool & pinned eval splits:** [`Sudhendra/infer-climb-sft-v1`](https://huggingface.co/datasets/Sudhendra/infer-climb-sft-v1) (`2,077` train / `135` val SFT rows, `v2_inkling_restem` `2,383`-row Stage-1 config, `153` disjoint RL tasks, `20`-op pilot, `23`-op reserved holdout, `30`-case unseen Hopper triage suite, and `54` blocked ISO-Bench commits)
- **Flagship Open-Weight Champion (`Inkling-2-Small`, `r=32`, 1-ep mixed SFT + 10-step Tinker GSPO v4):** [`Sudhendra/infer-climb-inkling2s-v4-ceiling`](https://huggingface.co/Sudhendra/infer-climb-inkling2s-v4-ceiling) (`2.22×` 19-op / `2.62×` all-20 / `3.38×` fused L2 / `93.3%` triage, `3/60` invalid, `$0.13`)
- **Live-GPU RL Environment & Anti-Hacked Verifier:** Included in this repository (`src/infer_climb/verifier/`, `src/infer_climb/benchmarks/kernel_bench.py`, `src/infer_climb/executors/modal_runner.py`, `src/infer_climb/train/fireworks_rl.py`)
- **$0 Fireworks-Tier `Inkling-2-Small` Champion (`r=32`, SFT + 12-step GSPO v2):** [`Sudhendra/infer-climb-inkling2s-gspo-v2`](https://huggingface.co/Sudhendra/infer-climb-inkling2s-gspo-v2) (`2.06×` / `2.97×` fused L2, `$0.13`)
- **Compact `GLM-5.3-Flash` Champions (`r=32`):** [`Sudhendra/infer-climb-glm53-rl-v1`](https://huggingface.co/Sudhendra/infer-climb-glm53-rl-v1) (`1.81×` / `2.71×` fused L2, `$0.09`), [`Sudhendra/infer-climb-glm53-gspo6-v2`](https://huggingface.co/Sudhendra/infer-climb-glm53-gspo6-v2) (`2.00×` L1, `1.82×` with `+KB`), [`Sudhendra/infer-climb-glm53-restem-v3`](https://huggingface.co/Sudhendra/infer-climb-glm53-restem-v3) (`1.75×` zero-shift, `$0.069`), and triage ablation [`Sudhendra/infer-climb-glm53-gspo-v3`](https://huggingface.co/Sudhendra/infer-climb-glm53-gspo-v3) (`93.3%` triage, `$0.05`)

## Limitations

- **Single-seed 20-task L4 pilot:** Variance across seeds, H100/B200 hardware, and the 23-task reserved holdout remains unmeasured.
- **Single-op L1 gap (`100_HingeLoss`):** `Inkling +GSPO v4` scores `1.52×` on L1 (`1.64×` with `+KB`) vs cold `Opus 5.5` (`2.02×`/`2.17×`) largely because it leaves `100_HingeLoss` at `1.00×` (`Opus 5.5` hits `7.69×` via a fused Triton reduction).
- **Sampling & serving differences:** `claude-opus-5-5` omits `temperature`/`seed` under Anthropic adaptive thinking (HTTP 400 if passed), while Tinker/Fireworks/Gemini use `temperature=0.6` on kernels and `0.0` on triage. Open-MoE costs normalize to published base-model pricing.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
