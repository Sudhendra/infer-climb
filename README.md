# infer-climb

`infer-climb` is an anti-hacked, noise-calibrated execution harness, SFT dataset pipeline, and multi-turn CISPO RL trainer for GPU kernel and LLM inference optimization. Baking optimization methodology into LoRA weights via SFT plus verifier-grounded CISPO RL strictly Pareto-dominates prompt-stuffed methodology and retrieval (`B_lxe`) across two distinct MoE architectures (`GLM-5.3-Flash` 320B/18B active and `Inkling-2-Small` 594B/17B active), delivering `1.81x`–`1.94x` held-out geomean speedup (`2.55x`–`2.71x` on hard L2 fused kernels) at `32%`–`50%` lower inference token cost and `0` truncations.

## 2x4 Held-Out Scoreboard

All 8 arms are evaluated on the same 20 held-out KernelBench tasks (`benchmarks/kernelbench_pilot_20.jsonl`: 10 L1 + 10 L2, 3 turns/task = 60 turns/arm) on Modal 1x NVIDIA L4 (`aa_band=0.005`) and on the 30-case OOD Hopper (`sm_90a`) OKC Serving Trap Suite (`traps/okc_trap_suite_v1.jsonl`, 3 repeats/case). Raw metrics are archived in [`results/scoreboard_2x4_v1.json`](results/scoreboard_2x4_v1.json).

| Model | Arm | Overall GM (excl. `#14`) | L1 GM (10 ops) | L2 GM (excl. `#14`, 9 ops) | `>=1.5x` | `>=2.0x` | Kept / 60 | Total Tokens | Est. API Cost | Pilot Trunc | OOD Trap Acc (30x3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GLM-5.3-Flash` | `A_base` | 1.4259x | 1.5989x | 1.2554x | 5 | 5 | 22 | 245,924 | $0.1029 | 0 | 93.3% (1 trunc) |
| `GLM-5.3-Flash` | `B_lxe` | 1.4777x | 1.5478x | 1.4036x | 8 | 6 | 25 | 460,627 | $0.1961 | 2 | 83.3% (11 trunc) |
| `GLM-5.3-Flash` | `C_baked` (SFT) | 1.7377x | 1.6320x | 1.8632x | 9 | 8 | 27 | 232,538 | $0.0915 | 1 | 86.7% (0 trunc) |
| `GLM-5.3-Flash` | `D_rl` (CISPO) | **1.8148x** | 1.2630x | **2.7147x** | **10** | **10** | 23 | **229,222** | **$0.0896** | **0** | **90.0% (0 trunc)** |
| `Inkling-2-Small` | `A_base` | 1.3184x | 1.5474x | 1.1034x | 5 | 4 | 20 | 221,542 | $0.1766 | 0 | 86.7% (5 trunc) |
| `Inkling-2-Small` | `B_lxe` | 1.3676x | 1.5065x | 1.2282x | 6 | 5 | 20 | 331,985 | $0.2465 | 0 | 80.0% (12 trunc) |
| `Inkling-2-Small` | `C_baked` (SFT) | 1.6514x | 1.4478x | 1.9113x | 10 | 7 | 24 | 240,396 | $0.1857 | 2 | 86.7% (0 trunc) |
| `Inkling-2-Small` | `D_rl` (CISPO) | **1.9444x** | 1.5240x | **2.5489x** | **11** | **10** | **26** | 224,209 | **$0.1657** | **0** | **90.0% (0 trunc)** |

Overall geomean *including* outlier task `#14` (`14_Gemm_Divide_Sum_Scaling`): `GLM-5.3-Flash` `1.7550x / 1.6483x / 1.6908x / 1.7615x` (`A/B/C/D`); `Inkling-2-Small` `1.4780x / 1.5273x / 1.6105x / 1.8808x` (`A/B/C/D`).

![Pareto frontier: held-out speedup vs total inference tokens across Arms A, B, C, and D](assets/plots/fig1_pareto_frontier.png)

![Per-task held-out L2 fused kernel speedups across all 9 non-outlier tasks](assets/plots/fig2_per_task_l2_speedups.png)

![OOD OKC Serving Trap Suite accuracy with truncation counts and Inkling-2-Small CISPO RL training dynamics](assets/plots/fig3_rl_dynamics_and_traps.png)

## What is in this repo

- `src/infer_climb/verifier/` — static & CUDA-graph anti-hack linter (`capture_lint.py`), exactness + VRAM peak gate (`exactness.py`), A/A-calibrated ABBA paired timing (`paired_ab.py`), scalarized step reward (`reward.py`).
- `src/infer_climb/benchmarks/` and `src/infer_climb/executors/` — `KernelBenchAdapter` (isolated subprocess CUDA harness), `ModalKernelExecutor` (network-blocked Modal GPU execution), `IsoBenchAdapter`, and OOD `trap_eval.py`.
- `src/infer_climb/loop/` — 4-arm prompt builders (`A_base`, `B_lxe_method`, `C_baked`, `D_rl`), dead-end ledger, multi-turn runner, JSONL trajectory logger.
- `src/infer_climb/data/` — SFT dataset assembly (`build_sft_v1.py`), `ContaminationFirewall` + auditor (`contamination.py`), disjoint KernelBench split builder (`build_kernelbench_train.py`), Modal L4 STaR collector (`collect_star_modal.py`).
- `src/infer_climb/train/` — Fireworks Serverless Training API LoRA SFT (`fireworks_sft.py`), multi-turn on-policy CISPO RL against live Modal L4 verifiers (`fireworks_rl.py`), and session sampler client (`sampler_client.py`).
- `traps/okc_trap_suite_v1.jsonl` — 30 eval-only Hopper (`sm_90a`) serving, kernel, and methodology traps (`14 reject`, `8 fix_bug`, `8 keep`; majority baseline `46.7%`).
- `scripts/make_plots.py` — reproducible figure generator writing 300-DPI PNG + SVG to `assets/plots/`.
- `results/` — archived 2x4 scoreboard (`results/scoreboard_2x4_v1.json`) and SFT audit (`results/sft_v1_audit_report.json`).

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

Evaluate an arm on the 20-task held-out KernelBench pilot on Modal 1x L4:

```bash
export FIREWORKS_API_KEY=...
infer-climb run \
  --suite kernel_bench \
  --data benchmarks/kernelbench_pilot_20.jsonl \
  --arm D_rl \
  --model accounts/<account>/models/infer-climb-glm53-rl-v1 \
  --max-turns 3 \
  --aa-band 0.005 \
  --executor modal --gpu L4 --deployed --workers 8 \
  --out runs/pilot_eval.jsonl
```

Evaluate on the OOD OKC Serving Trap Suite (30 traps x 3 repeats):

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

Regenerate all paper figures from raw run logs:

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
- **GLM-5.3-Flash L1 regression under RL**: under the L2-heavy RL reward mix, `GLM-5.3-Flash` `D_rl` traded L1 geomean (`1.6320x -> 1.2630x`, dropping `#100 HingeLoss` and `#36 RMSNorm`) for strong L2 fused-kernel gains (`1.8632x -> 2.7147x`). `Inkling-2-Small` `D_rl` improved both L1 (`1.4478x -> 1.5240x`) and L2 (`1.9113x -> 2.5489x`).
- **Serving backend asymmetry**: `GLM-5.3-Flash` C and D were evaluated on Fireworks serverless SMI promoted checkpoints, whereas `Inkling-2-Small` C and D were evaluated via the Fireworks training sampler (`fw-sampler://`); API cost estimates normalize token counts to each base model's published pricing.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
