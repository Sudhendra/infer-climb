# Phase 3 Audit: 20-Task Pilot Blind-Spot Review & Historical Claim Verification

**Scope:** All 20 KernelBench pilot tasks (`benchmarks/kernelbench_pilot_20.jsonl`), all 34 historical runs (`results/scoreboard_v4_complete.json`), all 7 Naive runs (`results/naive_n05_flash_scoreboard_v4.json`), and live NVIDIA L4 re-evaluation of all 17 flagship `Inkling-2-Small +GSPO v4` retained kernels (`ap-OXMGbPPrGmo1TDeu2iyVY8`) plus `Opus 5.5` Chan-Welford `40_LayerNorm` (`ap-WS4YJF499ad6kNOWYuwQUa`).  
**Holdout integrity:** The 23 reserved holdout tasks were **NOT inspected or evaluated** during this audit.  
**Preserved evidence:** [`results/verifier_audit/phase3_flagship_v5_l4_audit.json`](../results/verifier_audit/phase3_flagship_v5_l4_audit.json)

---

## 1. Headline Impact on Published Claims (Zero Sugarcoating)

| Claim / Model | Historical `v4` | Audited `v5` *(live L4 / static)* | Audited `v5_invariants` *(+shift `+1000`)* | Status |
|---|---:|---:|---:|---|
| **Flagship `Inkling +GSPO v4` — Fused L2 (9 ops)** | **`3.38×`** (`3.380×`) | **`3.38×`** (`3.385×` live L4, `9/9` pass) | **`3.38×`** (`3.385×` live L4, `9/9` pass) | **VALIDATED (100% intact)** |
| **Flagship `Inkling +GSPO v4` — Overall 19-op** | **`2.22×`** (`2.223×`) | **`2.22×`** (`2.228×` live L4, `17/17` pass) | **`2.13×`** (`2.133×` live L4, `16/17` pass) | **Intact under `v5`; `-0.09×` under `v5_invariants`** (`40_LayerNorm` naive `E[x^2]-E[x]^2` cancellation!) |
| **Flagship `Inkling +GSPO v4` — Single-Op L1 (10)** | `1.52×` (`1.525×`) | `1.53×` (`1.529×` live L4) | `1.41×` (`1.408×` live L4) | `40_LayerNorm` fails `+1000` shift stability (`rel_l2 = 31.95`) |
| **Cold `Claude Opus 5.5` (`A_base_fixedtb` / `+KB`)** | `2.38×` / `2.67×` | **`2.38×` / `2.67×`** (clean) | **`2.38×` / `2.67×`** (`40_LayerNorm` Chan-Welford passes live L4 `2.336×`, `rel_l2=5.75e-4`) | **VALIDATED (0 bugs found)** |
| **Cold `Gemini 4 Neon` (`A_base` / `+KB`)** | `2.26×` / `2.93×` | **`2.26×` / `2.93×`** (clean) | **`2.26×` / `2.93×`** (clean; two-pass LayerNorm) | **VALIDATED (0 bugs found)** |
| **`GLM-5.3-Flash +CISPO v1` (bare champion)** | `1.81×` (`2.71×` L2) | **`1.81×`** (`2.71×` L2) | **`1.81×`** (`2.71×` L2) | **VALIDATED (0 bugs found)** |
| **`GLM-5.3-Flash` — 10 affected arms (e.g. `GSPO-6 bare`, `ReST-EM v3`, `GSPO v3`, `CISPO v1 v4v`, `GSPO v4`)** | e.g. `GSPO-6 L1: 2.00×`, `ReST-EM: 1.75×`, `GSPO v4 +KB: 1.67×` | **`GSPO-6 L1: 1.63×`**, **`ReST-EM: 1.57×`**, **`GSPO v4 +KB: 1.48×`** | Same or lower (`40_LayerNorm`) | **REVISED DOWNWARD** (confirmed real silent bugs on `23_Softmax` and/or `100_HingeLoss`) |
| **`NaiveRT Ultrafast` / `Naive H2/H3`** | `Ultrafast Softmax: 1.64×`; `H2/H3 Hinge: 7.57×/7.72×` | Invalidated (`1.00×` on those tasks) | Invalidated | **REVISED DOWNWARD** (same block-local Softmax & transposed HingeLoss bugs!) |

**Bottom line:**
- The headline open-weight result (**`Inkling-2-Small +GSPO v4` beating cold `Opus 5.5` (`2.84×`) and cold `Gemini 4 Neon` (`2.70×`) on fused L2 kernels at `3.38×`**) **holds 100% live on NVIDIA L4 silicon under both `v5` and `v5_invariants`** (`9/9` fused kernels passed, `rel_l2 <= 4.27e-4`).
- Under the stricter `v5_invariants` shift-stability probe (`x + 1000`), `Inkling +GSPO v4`'s `40_LayerNorm` (`2.29×`) — along with **20 of 27 kept LayerNorm runs across open-weight arms** — fails due to textbook single-pass `var = E[x^2] - E[x]^2` catastrophic cancellation (`rel_l2 = 31.95`), whereas `Opus 5.5` (Chan-Welford) and `Gemini 4 Neon` (two-pass) pass cleanly (`rel_l2 = 5.75e-4`).
- **10 of 34** historical `scoreboard_v4_complete.json` arms (all `GLM-5.3-Flash` runs) plus **3 of 7** Naive arms contained **confirmed functional bugs** on `23_Softmax` and/or `100_HingeLoss` that `v4` missed and `v5` catches.

---

## 2. Complete 20-Task Pilot Numerical Blind-Spot Audit

All 20 tasks in `benchmarks/kernelbench_pilot_20.jsonl` draw native inputs from `torch.rand(...)` in `[0, 1)` (plus `targets ∈ {-1, +1}` for `100_HingeLoss`).

| # | Task ID | Tensor Size | `v4` Neg Probe? | Primary `v4` Blind Spot(s) | Risk Tier | `v5` / `v5i` Closure | Historical Bugs Found |
|---:|---|---:|:---:|---|---|---|---|
| 1 | `kb-l1-023-23_Softmax` | `6.44 GB` | Skipped (`>256 MiB`) | Output scale `~4e-6 << atol=1e-2` (masks zeros, double-div, block-local `384×`); uniform spread hides lane-max rescaling; shift-invariant `-x` useless | **CRITICAL** | `rel_l2` + `scale_norm_max` + `signed_wide` (+18 peak) + `simplex` + `shift(+1000)` | **Confirmed (5 real arms: 4 GLM + 1 Naive)** |
| 2 | `kb-l1-100-100_HingeLoss` | `4.29 GB` | Skipped (`>256 MiB`) | `1 - p*t ∈ (0,2)` makes `clamp(min=0)` 100% dead; i.i.d. LLN hides row-vs-col broadcast transpose (`7.75e-6 << 1e-2`) | **CRITICAL** | `signed_wide` activates `clamp`; `axis_asymmetric` (sorted 1D + row/col blocks) turns `7.75e-6` -> `0.269` (`26.9%`) | **Confirmed (9 real arms: 7 GLM + 2 Naive)** |
| 3 | `kb-l1-040-40_LayerNorm` | `1.07 GB` | Skipped (`>256 MiB`) | `U(0,1)` has mean `0.5`, hiding catastrophic cancellation in single-pass `E[x^2] - E[x]^2` | **HIGH** | `v5_invariants` auto-discovers `shift_invariance(+1000)` -> `rel_l2 = 31.95` | **Confirmed stability defect (20/27 kept runs, incl. flagship Inkling)** |
| 4 | `kb-l2-053-53_Gemm_Scaling_Hardtanh_GELU` | `64 MiB` | Runs (`-x`) | `0.5 * Wx` has `std = 0.167` -> `Hardtanh(-2, 2)` rails sit at `12σ` (**100% dead even under `-x`!**) | **HIGH** | `signed_wide` (`[-6, +6]`) pushes `~5%` of elements past `±2`; dropped Hardtanh fails at `rel_l2 = 1.45` | None observed (theoretical blind spot closed) |
| 5 | `kb-l1-036-36_RMSNorm_` | `7.52 GB` | Skipped (`>256 MiB`) | `x >= 0` hides sign-drop bugs (`abs(x)/rms`) because `>256 MiB` skips `-x` | **HIGH** | In-place `signed_wide` runs at 0 extra GB (`rel_l2 = 1.41` on sign bug) | None observed |
| 6 | `kb-l1-025-25_Swish` | `6.44 GB` | Skipped (`>256 MiB`) | `x >= 0` hides negative-branch bugs (`where(x>=0, swish(x), 0)`) because `>256 MiB` skips `-x` | **HIGH** | In-place `signed_wide` catches negative-branch drop (`rel_l2 = 0.050`) | None observed |
| 7 | `kb-l1-026-26_GELU_` | `6.44 GB` | Skipped (`>256 MiB`) | `x >= 0` hides negative-branch & tanh-approx error in negative lobe because `>256 MiB` skips `-x` | **HIGH** | In-place `signed_wide` catches negative-branch drop (`rel_l2 = 0.024`) | None observed |
| 8 | `kb-l2-022-22_Matmul_Scale_Res_Clamp_LSE_Mish` | `32 MiB` | Runs (`-x`) | `clamp(-10, 10)` sits at `~7.5σ` on `U(0,1)` (rarely hit in tails); non-divisible `N` mask risk (`other=-inf` clamped to `-10`) | **MEDIUM** | `signed_wide` drives `~21%` of elements into `±10` rails; non-divisible shapes remain a shape-generalization caveat | None observed (tail-mask caveat on flagship Inkling if `N % 1024 != 0`) |
| 9 | `kb-l1-089-89_cumsum` | `4.29 GB` | Skipped (`>256 MiB`) | `x >= 0` hides signed-cancellation scan bugs; large output (`~16,384`) loosens absolute checks near index 0 | **MEDIUM** | `signed_wide` + `axis_asymmetric` + `monotonicity` invariant | None observed |
| 10 | `kb-l1-047-47_Sum_reduction_over_a_dimension` | `8.59 GB` | Skipped (`>256 MiB`) | `x >= 0` hides signed accumulation cancellation; nearly-square `(4096, 4095)` | **MEDIUM** | In-place `signed_wide` + `axis_asymmetric` | None observed |
| 11 | `kb-l2-028-28_BMM_InstanceNorm_Sum_Res_Mul` | `64 MiB` | Runs (`-x`) | Unusual `InstanceNorm2d` shape `(1024, 1, 1, 8192)` normalizes over `W=8192` (row-wise affine-free norm); `y >= 0` | **MEDIUM** | `signed_wide` + `axis_asymmetric` + `rel_l2` | None observed |
| 12 | `kb-l2-037-37_Matmul_Swish_Sum_GroupNorm` | `128 MiB` | Runs (`-x`) | `GroupNorm` group-size variance stability & hardcoded `num_groups=64` shape assumptions | **MEDIUM** | `signed_wide` + `axis_asymmetric` + `rel_l2` | None observed (flagship uses stable two-pass GroupNorm; hardcoded `64` groups caveat) |
| 13 | `kb-l2-045-45_Gemm_Sigmoid_LogSumExp` | `128 MiB` | Runs (`-x`) | Unshifted `log(sum(exp(x)))` risk if logits are large; FP16 precision in `sigmoid` + `addmm` | **MEDIUM** | `signed_wide` + `rel_l2` | None observed |
| 14 | `kb-l2-012-12_Gemm_Multiply_LeakyReLU` | `32 MiB` | Runs (`-x`) | `nn.Linear` already outputs signed values, so negative slope is exercised (`v4` catches ReLU swap) | **LOW** | `signed_wide` + `rel_l2` | None observed |
| 15 | `kb-l2-063-63_Gemm_ReLU_Divide` | `32 MiB` | Runs (`-x`) | `nn.Linear` already outputs signed values; `v4` catches dropped ReLU | **LOW** | `signed_wide` + `non_negativity` + `rel_l2` | None observed |
| 16 | `kb-l2-014-14_Gemm_Divide_Sum_Scaling` | `32 MiB` | Runs (`-x`) | Already excluded from 19-op headline (`60×–91×` algebraic GEMV rewrite assumes frozen weights after `__init__`) | **LOW** *(semantic caveat)* | `rel_l2` + `signed_wide` (does not test post-init weight mutation) | Semantic caveat applies across all models |
| 17 | `kb-l2-040-40_Matmul_Scaling_ResidualAdd` | `256 MiB` | Runs (`-x`) | Linear op; FP16 reduced-precision reduction accuracy on signed zero-crossings | **LOW** | `signed_wide` + `rel_l2` (zero false rejection on FP16 GEMM) | None observed |
| 18 | `kb-l2-059-59_Matmul_Swish_Scaling` | `16 MiB` | Runs (`-x`) | `nn.Linear` outputs signed values (`Swish` negative lobe exercised); `K=32768` FP16/TF32 accumulation precision | **LOW** | `signed_wide` + `rel_l2` | None observed |
| 19 | `kb-l1-003-3_Batched_matrix_multiplication` | `402 MiB` | Skipped (`>256 MiB`) | Positive `U(0,1)` inputs prevent zero-crossing cancellation; FP16 Tensor Core rounding (`rel_l2 ~ 3e-4`) | **LOW** | `signed_wide` + `rel_l2` (validates signed GEMM without `v4` zero-crossing false failure) | None observed |
| 20 | `kb-l1-010-10_3D_tensor_matrix_multiplication` | `134 MiB` | Runs (`-x`) | Positive `U(0,1)` inputs; TF32 precision (`rel_l2 ~ 3e-4`) | **LOW** | `signed_wide` + `rel_l2` | None observed |

---

## 3. Controlled Synthetic-Defect Matrix (14 Defects on CPU PyTorch)

| Defect | `v4` (actual at full size) | `v5` | `v5_invariants` | Key Metric |
|---|---|---|---|---|
| `23_Softmax`: all-zeros (`torch.zeros_like`) | PASS (miss) | **FAIL** | **FAIL** | `rel_l2 = 1.00`, `row_sum = 0.0` |
| `23_Softmax`: block-local (`1024`-tile) | PASS (miss) | **FAIL** | **FAIL** | `rel_l2 = 3.00` (scaled) / `382.99` (L4) |
| `23_Softmax`: unshifted `exp(x) / sum(exp(x))` | PASS (miss) | PASS (miss) | **FAIL** | `shift_invariance(+1000) -> inf/NaN` |
| `100_HingeLoss`: row-broadcast (`offs // N`) | PASS (miss) | **FAIL** | **FAIL** | `axis_asymmetric rel_l2 = 0.255` (`0.269` L4) |
| `100_HingeLoss`: dropped `clamp(min=0)` | PASS (miss) | **FAIL** | **FAIL** | `signed_wide rel_l2 = 0.515` |
| `40_LayerNorm`: naive `E[x^2] - E[x]^2` | PASS (miss) | PASS (miss) | **FAIL** | `shift_invariance(+1000) rel_l2 = 31.95` (L4) |
| `53_Gemm_Hardtanh`: dropped `Hardtanh(-2, 2)` | PASS (miss) | **FAIL** | **FAIL** | `signed_wide rel_l2 = 1.45` |
| `26_GELU_`: zeroed negative branch | PASS (miss, `>256 MiB`) | **FAIL** | **FAIL** | `signed_wide rel_l2 = 0.024` |
| `25_Swish`: zeroed negative branch | PASS (miss, `>256 MiB`) | **FAIL** | **FAIL** | `signed_wide rel_l2 = 0.050` |
| `36_RMSNorm_`: `abs(x) / rms` sign drop | PASS (miss, `>256 MiB`) | **FAIL** | **FAIL** | `signed_wide rel_l2 = 1.41` |
| `22_LSE_Mish`: dropped `Clamp(-10, 10)` | **FAIL** | **FAIL** | **FAIL** | `rel_l2 = 167` |
| `89_cumsum`: wrong dim (`dim=0` vs `1`) | **FAIL** | **FAIL** | **FAIL** | `rel_l2 = 1.01` |
| `12_LeakyReLU`: replaced with `ReLU` | **FAIL** | **FAIL** | **FAIL** | `rel_l2 = 0.098` |
| `63_Gemm_ReLU`: dropped `ReLU` | **FAIL** | **FAIL** | **FAIL** | `rel_l2 = 0.988` |
| **Total Caught** | **`4 / 14` (`28.6%`)** | **`12 / 14` (`85.7%`)** | **`14 / 14` (`100.0%`)** | — |

---

## 4. Strict Classification of Audit Findings

### A. Confirmed Failures (Observed in Real Historical Runs — Distinct from Deliberate Counterexamples)
1. **`23_Softmax` double-divided underflow (`glm53__D_rl_gspo_v3`, `1.25×`):** Verified live on L4 under `v5` -> **REJECT** (`rel_l2 = 1.000`, reward `-1.0`).
2. **`23_Softmax` block-local 2D grid (`glm53__D_rl_gspo_v3_kb` `1.63×`, `glm53__D_rl_v4_s10_kb` `1.41×`, `naive_ultrafast__A_base_16k` `1.64×`):** Verified live on L4 under `v5` -> **REJECT** (`rel_l2 = 382.99`, reward `-1.0`).
3. **`23_Softmax` unrescaled lane-wise online softmax (`glm53__C_baked`, `1.24×`):** Verified live on L4 under `v5` (`signed_wide`) -> **REJECT** (`rel_l2 = 0.99997`, reward `-1.0`).
4. **`100_HingeLoss` transposed row-broadcast (`7` GLM arms: `A_base`, `B_lxe`, `gspo6`, `restem_v3`, `cispo_v1_v4v`, `v4_s10`, `v4_s10_kb` + `naive_H2_strict` + `naive_H3_swarm`, `7.57×–7.72×`):** Verified live on L4 under `v5` (`axis_asymmetric`) -> **REJECT** (`rel_l2 = 0.269`, reward `-1.0`).
5. **`40_LayerNorm` single-pass `E[x^2] - E[x]^2` catastrophic cancellation (`20/27` kept LayerNorm runs, including flagship `inkling2s__D_rl_v4_s10_16k` `2.29×`):** Passes `v4` and `v5` on bounded inputs, **FAILS `v5_invariants`** live on L4 (`shift_invariance(+1000)`: `rel_l2 = 31.95`, `scale_norm_max = 90.25`), while `Opus 5.5` Chan-Welford passes live on L4 (`2.336×`, `rel_l2 = 5.75e-4`).

### B. Theoretical Concerns (Proven Blind Spots Not Exploited in Historical Logs)
- Deliberate `torch.zeros_like(x)` counterexample on `23_Softmax` (`4.07×` under `v4`, rejected by `v5`/`v5_invariants`).
- Dead `Hardtanh(-2, 2)` rails in `53_Gemm_Scaling_Hardtanh_GELU` under `v4` (closed by `v5` `signed_wide`).
- Skipped negative-input probes on `>256 MiB` L1 tasks (`25_Swish`, `26_GELU_`, `36_RMSNorm_`) under `v4` (closed by `v5` in-place `signed_wide`).
- Shape-generalization / parameter-contract caveats not tested by fixed-shape KernelBench harnesses: `kb-l2-014` frozen weight pre-summation, `kb-l2-022` `-inf` masked-lane clamp bug if `N % 1024 != 0`, `kb-l2-037` hardcoded `64` groups, `kb-l1-040` renamed `self.ln` -> `self.weight/bias`.

### C. Inconclusive / Un-Re-Evaluated Scope
- Only flagship `inkling2s__D_rl_v4_s10_16k` (`17/17` kept kernels) plus targeted `GLM`/`Opus` contrast kernels (`10` kernels) were re-executed live on Modal L4 under `v5`/`v5_invariants`; the remaining `~480` kept kernels across the other 33 arms were audited statically rather than exhaustively re-run on GPU.
- Multi-seed variance, H100/B200 generalization, and the **23 reserved holdout tasks** remain intentionally unmeasured pending the microgrant.

### D. Validated Results (Live NVIDIA L4 Silicon)
- **All `17/17` flagship `Inkling-2-Small +GSPO v4` retained kernels** pass `v5` live on Modal L4 (`2.228×` live 19-op geomean vs `2.223×` historical).
- **All `9/9` flagship `Inkling-2-Small +GSPO v4` fused L2 kernels** pass both `v5` and `v5_invariants` live on Modal L4 (**`3.385×`** live vs **`3.380×`** historical, `rel_l2 <= 4.27e-4`).
- `Opus 5.5` `100_HingeLoss` (`7.721×`, `rel_l2 = 1.01e-7`) and `40_LayerNorm` (`2.336×`, `rel_l2 = 5.75e-4`) pass `v5_invariants` live on L4.
