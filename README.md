# infer-climb

`infer-climb` is an anti-hacked, noise-calibrated execution harness, SFT dataset pipeline, and multi-turn CISPO RL trainer for GPU kernel and LLM inference optimization. Across a controlled 4-model, 12-arm evaluation on held-out KernelBench (`pilot_20` on Modal NVIDIA L4) and the 30-case OOD Hopper (`sm_90a`) OKC Serving Trap Suite, baking optimization methodology into LoRA weights via SFT + verifier-grounded CISPO RL (`D_rl`) strictly Pareto-dominates prompt-stuffed methodology + RAG (`B_lxe`) on two 17B–18B-active open MoEs (`GLM-5.3-Flash`, `Inkling-2-Small`) and matches cold frontier L2 fused-kernel speedups (`2.71x` vs `2.70x`–`2.84x`) at `32x`–`82x` lower API cost.

## 4-Model / 12-Arm Held-Out Scoreboard

All 12 arms use identical task prompts, dead-end ledger, and Modal 1x NVIDIA L4 verifier (`benchmarks/kernelbench_pilot_20.jsonl`: 10 L1 + 10 L2 ops, 3 turns/task = 60 turns/arm, `aa_band=0.005`) plus the 30-case OOD Hopper (`sm_90a`) OKC Serving Trap Suite (`traps/okc_trap_suite_v1.jsonl`, 3 repeats/case). API costs normalize pilot tokens to published per-1M rates (`GLM-5.3-Flash`: `$0.15/$0.50`; `Inkling-2-Small`: `$0.30/$1.00`; `Claude Opus 5.5`: `$4.00/$20.00`; `Gemini 4 Neon`: `$3.00/$15.00`). Machine-computed metrics for all 12 arms are archived in [`results/scoreboard_4models_12arms_v1.json`](results/scoreboard_4models_12arms_v1.json) (prior 8-arm archive: [`results/scoreboard_2x4_v1.json`](results/scoreboard_2x4_v1.json)).

| Model | Arm | Overall GM (excl. `#14`) | L1 GM (10 ops) | L2 GM (excl. `#14`, 9 ops) | `>=1.5x` | `>=2.0x` | `>=3.0x` | Kept / 60 | Total Tokens | Est. API Cost | Pilot Trunc | OOD Trap Acc (30x3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GLM-5.3-Flash` | `A_base` | 1.4259x | 1.5989x | 1.2554x | 5 | 5 | 3 | 22 | 245,924 | $0.1029 | 0 | 93.3% (1 trunc) |
| `GLM-5.3-Flash` | `B_lxe` | 1.4777x | 1.5478x | 1.4036x | 8 | 6 | 4 | 25 | 460,627 | $0.1961 | 2 | 83.3% (11 trunc) |
| `GLM-5.3-Flash` | `C_baked` (SFT) | 1.7377x | 1.6320x | 1.8632x | 9 | 8 | 2 | 27 | 232,538 | $0.0915 | 1 | 86.7% (0 trunc) |
| `GLM-5.3-Flash` | `D_rl` (CISPO) | **1.8148x** | 1.2630x | **2.7147x** | 10 | 10 | **6** | 23 | 229,222 | **$0.0896** | **0** | **90.0% (0 trunc)** |
| `Inkling-2-Small` | `A_base` | 1.3184x | 1.5474x | 1.1034x | 5 | 4 | 2 | 20 | 221,542 | $0.1766 | 0 | 86.7% (5 trunc) |
| `Inkling-2-Small` | `B_lxe` | 1.3676x | 1.5065x | 1.2282x | 6 | 5 | 2 | 20 | 331,985 | $0.2465 | 0 | 80.0% (12 trunc) |
| `Inkling-2-Small` | `C_baked` (SFT) | 1.6514x | 1.4478x | 1.9113x | 10 | 7 | 3 | 24 | 240,396 | $0.1857 | 2 | 86.7% (0 trunc) |
| `Inkling-2-Small` | `D_rl` (CISPO) | **1.9444x** | 1.5240x | **2.5489x** | **11** | **10** | 5 | **26** | 224,209 | **$0.1657** | **0** | **90.0% (0 trunc)** |
| `Claude Opus 5.5` | `A_base` | 2.3761x | **2.0242x** | 2.8392x | 15 | 13 | 9 | **38** | **218,618** | $2.8852 | **0** | **93.3% (0 trunc)** |
| `Claude Opus 5.5` | `B_lxe` | 2.6678x | 1.9452x | 3.7895x | **16** | **15** | 11 | **38** | 300,339 | $3.8671 | **0** | **93.3% (0 trunc)** |
| `Gemini 4 Neon` | `A_base` | 2.2612x | 1.9276x | 2.7001x | 14 | 13 | 9 | 30 | 561,309 | $7.3690 | 3 | **93.3% (0 trunc)** |
| `Gemini 4 Neon` | `B_lxe` | **2.9324x** | 1.9778x | **4.5423x** | **16** | **15** | **13** | **38** | 715,425 | $8.9644 | 1 | **93.3% (0 trunc)** |

Overall geomean *including* outlier task `#14` (`14_Gemm_Divide_Sum_Scaling`): `GLM-5.3-Flash` `1.7550x / 1.6483x / 1.6908x / 1.7615x` (`A/B/C/D`); `Inkling-2-Small` `1.4780x / 1.5273x / 1.6105x / 1.8808x` (`A/B/C/D`); `Claude Opus 5.5` `2.5938x / 2.8881x` (`A/B`); `Gemini 4 Neon` `2.4653x / 3.1551x` (`A/B`).

![Cost-speedup Pareto frontier across all 12 open-MoE and frontier arms](assets/plots/fig4_frontier_cost_pareto.png)

## Key findings

- **Weight-baked RL matches cold frontier on hard L2 fused kernels at `32x`–`82x` lower cost**: `GLM-5.3-Flash D_rl` reaches `2.7147x` L2 geomean at `$0.0896` per 20-task run, matching cold `Gemini 4 Neon A_base` (`2.7001x` at `$7.3690`, `82x` cost ratio) and tracking cold `Claude Opus 5.5 A_base` (`2.8392x` at `$2.8852`, `32x` cost ratio). `Inkling-2-Small D_rl` reaches `1.9444x` overall and `2.5489x` L2 at `$0.1657`.
- **Capability-gated prompting effect**: Adding methodology + `lxe` RAG (`B_lxe`) bloats token usage and hurts OOD trap accuracy on 17B–18B-active open MoEs (`+87.3%` / `+49.9%` pilot tokens for only `+3.6%` / `+3.7%` overall speedup; trap accuracy drops `-10.0` / `-6.7` pts with `11`–`12` truncations). On frontier models, the identical `B_lxe` prompt boosts L2 fused-kernel geomean by `+33.5%` on `Claude Opus 5.5` (`2.8392x -> 3.7895x`, `0` truncations) and `+68.2%` on `Gemini 4 Neon` (`2.7001x -> 4.5423x`).
- **OOD Hopper trap recovery within 1 case of frontier**: Baking methodology into weights via SFT + CISPO RL eliminates trap truncations (`11`–`12 -> 0`) and restores both `GLM-5.3-Flash D_rl` and `Inkling-2-Small D_rl` to `90.0%` majority-vote accuracy (`27/30`), within 1 trap (`3.3` pts) of the `93.3%` (`28/30`, `0` truncations) ceiling hit by all four frontier arms.
- **Frontier head-to-head**: Cold `Claude Opus 5.5 A_base` beats cold `Gemini 4 Neon A_base` on overall speedup (`2.3761x` vs `2.2612x`), L2 speedup (`2.8392x` vs `2.7001x`), kept turns (`38` vs `30`), and truncations (`0` vs `3`) at `2.6x` lower API cost (`$2.8852` vs `$7.3690`). With `B_lxe`, `Gemini 4 Neon` sets the raw speedup ceiling at `2.9324x` overall (`3.1551x` incl. `#14`) and `4.5423x` L2 (`$8.9644`).

![Pareto frontier: held-out speedup vs total inference tokens across Arms A, B, C, and D](assets/plots/fig1_pareto_frontier.png)

![Per-task held-out L2 fused kernel speedups across all 9 non-outlier tasks](assets/plots/fig2_per_task_l2_speedups.png)

![OOD OKC Serving Trap Suite accuracy with truncation counts and Inkling-2-Small CISPO RL training dynamics](assets/plots/fig3_rl_dynamics_and_traps.png)

## What is in this repo

- `src/infer_climb/verifier/` — static & CUDA-graph anti-hack linter (`capture_lint.py`), exactness + VRAM peak gate (`exactness.py`), A/A-calibrated ABBA paired timing (`paired_ab.py`), scalarized step reward (`reward.py`).
- `src/infer_climb/benchmarks/` and `src/infer_climb/executors/` — `KernelBenchAdapter` (isolated subprocess CUDA harness), `ModalKernelExecutor` (network-blocked Modal GPU execution), `IsoBenchAdapter`, and OOD `trap_eval.py`.
- `src/infer_climb/loop/` — 4-arm prompt builders (`A_base`, `B_lxe_method`, `C_baked`, `D_rl`), native Anthropic Messages and Gemini REST API clients (`providers.py`), dead-end ledger, multi-turn runner, JSONL trajectory logger.
- `src/infer_climb/data/` — SFT dataset assembly (`build_sft_v1.py`), `ContaminationFirewall` + auditor (`contamination.py`), disjoint KernelBench split builder (`build_kernelbench_train.py`), Modal L4 STaR collector (`collect_star_modal.py`).
- `src/infer_climb/train/` — Fireworks Serverless Training API LoRA SFT (`fireworks_sft.py`), multi-turn on-policy CISPO RL against live Modal L4 verifiers (`fireworks_rl.py`), and session sampler client (`sampler_client.py`).
- `traps/okc_trap_suite_v1.jsonl` — 30 eval-only Hopper (`sm_90a`) serving, kernel, and methodology traps (`14 reject`, `8 fix_bug`, `8 keep`; majority baseline `46.7%`).
- `scripts/make_plots.py` — reproducible scoreboard builder (`results/scoreboard_4models_12arms_v1.json`) and figure generator writing 300-DPI PNG + SVG to `assets/plots/`.
- `results/` — archived 12-arm scoreboard (`results/scoreboard_4models_12arms_v1.json`), 2x4 scoreboard (`results/scoreboard_2x4_v1.json`), and SFT audit (`results/sft_v1_audit_report.json`).

## Verifier & anti-hacking protocol

Every candidate edit passes sequential gates before receiving a keep verdict or positive RL reward:

- **Static AST & CUDA-graph lint (`capture_lint.py`)**: blocks benchmark/evaluator tampering (output caching, skipped work, monkey-patched timers), CUDA-graph capture footguns (`.item()`/`.tolist()` scalar freezes, pageable H2D sync stalls, `record_stream` host-lead OOM patterns, Hopper `ptxas C75xx` `wgmma` serialization triggers).
- **Subprocess CUDA isolation**: each evaluation runs in a fresh child process inside a network-blocked, secret-free Modal container (`block_network=True`, `restrict_modal_access=True`) with a scrubbed environment. Results return via a stdin-supplied nonce-checked file rather than stdout, and the harness captures trusted references to `torch.cuda.Event`, `synchronize`, and `manual_seed` before importing candidate code.
- **Multi-seed output exactness**: checks candidate outputs against the pinned original `reference_code` (never a prior incumbent) across pre-timing seeds `(0, 1, 2)` plus a fresh unseen post-timing seed (`seed0 + 9999`) to catch memoized warmup outputs (`atol=1e-2, rtol=1e-2`, chunked on GPU).
- **Peak memory gate**: measures baseline and candidate peak allocated VRAM independently in isolation and rejects candidates exceeding headroom.
- **L2-flushed paired ABBA timing**: allocates a `>=4x L2` flush buffer zeroed before every timed call, runs order-swapped `AB` and `BA` blocks (`rounds=2`), and accepts only when both orders agree in direction and `median_gain >= max(keep_min, aa_band)` with `aa_band=0.005`.
- **Transparent outlier reporting**: KernelBench L2 task `#14` (`14_Gemm_Divide_Sum_Scaling`) computes `sum(x @ W.T / 2, dim=1) * s`, which collapses algebraically to a GEMV (`x @ W.sum(0)`), producing `12.5x`–`90.8x` speedups depending on whether an arm spots the rewrite. We report geomeans both excluding `#14` (primary) and including `#14`.

## Dataset & contamination firewall

`infer-climb-sft-v1` contains **2,077 train** and **135 validation** rows (**6,042,007** total tokens under the `GLM-5.3-Flash` chat template; `p50=2,017`, `p95=6,578`, `max=8,179`; 168 longer rows dropped). Full machine-generated counts are in [`results/sft_v1_audit_report.json`](results/sft_v1_audit_report.json).

| Mix | Train | Val | Source | License |
|---|---:|---:|---|---|
| `kernel_chains` | 874 | 58 | GPUMODE `kernelbot-data` (verified speedup & bugfix diffs) | `CC-BY-4.0` |
| `lxe_decisions` | 479 | 45 | `lxe/inference-optimization` (roofline bounds & regime pruning) | `CC0-1.0` |
| `serving_diffs` | 384 | 21 | Public SGLang unified diffs with reconstructed pre-patch context | `Apache-2.0` |
| `star_l4` | 340 | 11 | On-policy Modal L4 verified wins & Turn-2/3 recoveries (train 2x upsampled from 170 unique) | `on-policy-open-weight` |
| **Total** | **2,077** | **135** | **0 violations, 0 Claude / frontier transcripts** | — |

`ContaminationFirewall` enforces strict separation across a 4-way KernelBench partition (`pilot_20`: 20 ops; `paper_holdout_30`: 23 ops; `rl_train`: 153 ops, containing the 100-op `train_fast_100` STaR subset; remaining heavy ops excluded), blocks all 30 OKC trap `reference_technique_id`s and `other:sudhendra-okc-2026`, and blocks all **54 pinned `Lossfunk/ISO-Bench` commits** (`benchmarks/isobench_heldout_commits.json`).

## Reproducing eval, SFT, and RL

Install editable package (no local `torch` required on macOS; kernel harnesses run on Modal):

```bash
uv pip install -e ".[dev]"
pytest -q
```

Evaluate an open-weight Fireworks model on the 20-task held-out KernelBench pilot on Modal 1x L4:

```bash
export FIREWORKS_API_KEY=...
infer-climb run \
  --suite kernel_bench \
  --data benchmarks/kernelbench_pilot_20.jsonl \
  --arm D_rl \
  --model accounts/<account>/models/infer-climb-glm53-rl-v1 \
  --max-turns 3 --temperature 0.6 --aa-band 0.005 \
  --executor modal --gpu L4 --deployed --workers 8 \
  --out runs/pilot_eval.jsonl
```

Evaluate frontier models (`claude-opus-5-5` via native Anthropic Messages API, `gemini-4-neon` via native Gemini REST API) on the identical pilot and OOD trap suites:

```bash
# Claude Opus 5.5 (A_base or B_lxe_method + --use-lxe-kb)
export ANTHROPIC_API_KEY=...
infer-climb run \
  --suite kernel_bench \
  --data benchmarks/kernelbench_pilot_20.jsonl \
  --arm B_lxe_method --use-lxe-kb \
  --model claude-opus-5-5 \
  --max-turns 3 --aa-band 0.005 \
  --executor modal --gpu L4 --deployed --workers 8 \
  --out runs/pilot_l4_v1/opus55_B_lxe_method.jsonl

infer-climb trap-eval traps/okc_trap_suite_v1.jsonl \
  --arm B_method_plus_clean_lxe \
  --model claude-opus-5-5 \
  --repeats 3 \
  --out runs/day3_signal/opus55_B_lxe_traps.json

# Gemini 4 Neon (A_base or B_lxe_method + --use-lxe-kb)
export GEMINI_API_KEY=...
infer-climb run \
  --suite kernel_bench \
  --data benchmarks/kernelbench_pilot_20.jsonl \
  --arm B_lxe_method --use-lxe-kb \
  --model gemini-4-neon \
  --max-turns 3 --temperature 0.6 --aa-band 0.005 \
  --executor modal --gpu L4 --deployed --workers 8 \
  --out runs/pilot_l4_v1/neon4_B_lxe_method.jsonl

infer-climb trap-eval traps/okc_trap_suite_v1.jsonl \
  --arm B_method_plus_clean_lxe \
  --model gemini-4-neon \
  --repeats 3 \
  --out runs/day3_signal/neon4_B_lxe_traps.json
```

Evaluate an open-weight model on the OOD OKC Serving Trap Suite (30 traps x 3 repeats):

```bash
infer-climb trap-eval traps/okc_trap_suite_v1.jsonl \
  --arm D_rl \
  --model accounts/<account>/models/infer-climb-glm53-rl-v1 \
  --repeats 3 \
  --out runs/traps_eval.json
```

Train Stage 1 SFT (`r=32, alpha=32`, 2 epochs) via Fireworks Serverless Training API:

```bash
python -m infer_climb.train.fireworks_sft \
  --train data/sft_v1/train.jsonl \
  --val data/sft_v1/val.jsonl \
  --base-model accounts/fireworks/models/glm-5p3-flash \
  --rank 32 --alpha 32 --epochs 2 --lr 1e-4 --lr-min 1e-5 \
  --out-dir runs/sft_v1_glm53 \
  --promote-model-id infer-climb-glm53-sft-v1
```

Train Stage 2 multi-turn CISPO RL warm-started from SFT state against live Modal L4 verifiers:

```bash
python -m infer_climb.train.fireworks_rl \
  --data benchmarks/kernelbench_rl_train.jsonl \
  --base-model accounts/fireworks/models/glm-5p3-flash \
  --init-state <sft_state_path> \
  --loss-fn cispo --rank 32 --alpha 32 \
  --steps 20 --tasks-per-step 4 --group-size 4 --turns 2 \
  --lr 2e-5 --lr-min 5e-6 --gpu L4 --aa-band 0.005 \
  --out-dir runs/rl_v1_glm53 \
  --promote-model-id infer-climb-glm53-rl-v1
```

Regenerate the 12-arm scoreboard JSON and all four paper figures from raw run logs:

```bash
python scripts/make_plots.py
```

## Released artifacts

- Dataset + pinned splits: `<hf-user>/infer-climb-sft-v1`
- `GLM-5.3-Flash` LoRA (`r=32, alpha=32`, SFT + 20-step CISPO RL): `<hf-user>/infer-climb-glm53-rl-v1`
- `Inkling-2-Small` LoRA (`r=32, alpha=32`, SFT + 16-step CISPO RL): `<hf-user>/infer-climb-inkling2s-rl-v1`

## Known limitations

- **Single-seed 20-task pilot**: primary kernel results are single-seed, 3 turns/task on 1x NVIDIA L4; variance across seeds, H100/B200 GPUs, and `kernelbench_paper_holdout_30.jsonl` remains to be measured.
- **Task `#14` eager baseline outlier**: `14_Gemm_Divide_Sum_Scaling` dominates unadjusted geomeans via an algebraic GEMM-to-GEMV rewrite (`12.5x`–`90.8x`); all headline comparisons exclude `#14` and report the full 20-task figure alongside it.
- **Anthropic adaptive-thinking sampling constraint**: `claude-opus-5-5` omits `temperature` and `seed` under Anthropic Claude 5+ adaptive thinking (passing either returns HTTP 400), whereas Fireworks and Gemini arms use `temperature=0.6` on the 20-task pilot and `temperature=0.0` on the OOD trap suite.
- **GLM-5.3-Flash L1 regression under RL**: under the L2-heavy RL reward mix, `GLM-5.3-Flash` `D_rl` traded L1 geomean (`1.6320x -> 1.2630x`, dropping `#100 HingeLoss` and `#36 RMSNorm`) for strong L2 fused-kernel gains (`1.8632x -> 2.7147x`). `Inkling-2-Small` `D_rl` improved both L1 (`1.4478x -> 1.5240x`) and L2 (`1.9113x -> 2.5489x`).
- **Serving backend asymmetry**: `GLM-5.3-Flash` C and D were evaluated on Fireworks serverless SMI promoted checkpoints, whereas `Inkling-2-Small` C and D were evaluated via the Fireworks training sampler (`fw-sampler://`); API cost estimates normalize token counts to each base model's published pricing.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
