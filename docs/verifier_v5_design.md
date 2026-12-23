# Verifier `v5` & `v5_invariants` Design Document

This document explains the design decisions, tradeoffs, rejected alternatives, and backward-compatibility behavior for the `v5` verifier upgrade in `infer-climb`.

---

## 1. Versioned Profiles & Reproducibility

Every verifier profile is independently selectable via `KernelBenchAdapter(..., verifier_version=...)`, `generate_timing_harness(..., verifier_version=...)`, and `infer-climb run --verifier-version ...`:

| Profile | Harness Template | Exactness Metrics | Distribution Probes | Operator Invariants | Historical Role |
|---|---|---|---|---|---|
| **`v4`** | `HARNESS_TEMPLATE_V4` (byte-identical to commit `3f61162`) | Elementwise `allclose` (`atol=rtol=1e-2`) | `-x` (skipped if `> 256 MiB`) | None | Reproduces historical `v4` verifier behavior bit-for-bit |
| **`v5`** *(default)* | `HARNESS_TEMPLATE_V5` | Native `allclose` + single-pass **`rel_l2`** + **`scale_norm_max`** (dtype-aware) | VRAM-safe in-place **`signed_wide`** (with sparse peaks) + **`axis_asymmetric`** (all tensor sizes) | None | Default RL/eval verifier (~0 extra full-tensor VRAM, skips timing on exactness fail) |
| **`v5_invariants`** | `HARNESS_TEMPLATE_V5` | Same as `v5` | Same as `v5` | Self-discovered **simplex**, **non-negativity**, **scan monotonicity**, and **shift-invariance (`x + 1000`)** | Stricter audit verifier catching numerical cancellation & domain violations |

---

## 2. Core Design Decisions & Alternatives Considered

### 2.1 Why Scale-Normalized Metrics (`rel_l2` + `scale_norm_max`) Instead of Tightening `atol`

**Problem:** Elementwise `torch.allclose` (`|c - r| <= atol + rtol * |r|`) fails in **both directions**:
1. **Too loose on small-magnitude outputs (`|r| << atol`):** On `23_Softmax` (`N = 393,216`, `U(0,1)`), the theoretical supremum over $[0,1)^N$ is $e/(N - 1 + e) \approx 6.91 \times 10^{-6}$, the typical i.i.d. uniform peak is $e/((e - 1)N) \approx 4.02 \times 10^{-6}$, and the observed L4 maximum is `4.030e-6`. Thus `atol = 1e-2` dominates by `2,481×` — passing `zeros_like`, double-divided softmax, and `384×` block-local softmax.
2. **Too tight on large-magnitude zero-crossing outputs:** On signed `torch.bmm(A, B)` (`K = 2048`, `std(AB) ~ 500`), a legitimate FP16-input/FP32-accum Tensor Core GEMM has `rel_l2 = 3.0e-4` (`0.03%`) but absolute error `~0.65` near zero crossings, causing `v4`'s unscaled `|c - r| / (1 + |r|)` to spike to **`0.266 >> 0.01`** (false rejection).

**Rejected alternative:** Tightening global `atol` (e.g., `atol = 1e-6`) breaks legitimate TF32/FP16 GEMMs and LayerNorm/GroupNorm zero crossings. Hardcoding per-task `atol` violates generality and leaks task structure.

**Chosen design:** Compute two scale-invariant metrics in **one single chunked GPU pass** (`32M` elements/chunk, FP64 scalar sum reduction, `<= 256 MiB` scratch):
- **Global relative L2:** $\text{rel\_l2} = \|c - r\|_2 / \|r\|_2$ (default limit `1e-2` FP32, `2e-2` FP16, `5e-2` BF16; falls back to `max_abs <= atol` when $\|r\|_2 \le 10^{-12}\sqrt{n}$ so true all-zero outputs like `ReLU(-|x|)` never divide by zero).
- **Scale-normalized max error:** $\text{scale\_norm\_max} = \max_i |c_i - r_i| / \max_i |r_i|$ (default limit `5e-2` FP32, `1e-1` FP16, `1.5e-1` BF16) — catches localized bugs (e.g., a single unmasked tail block) that global L2 might dilute across `10^9` elements.
- Native `get_inputs()` seeds enforce `v4_rel <= rtol` **and** `rel_l2` **and** `scale_norm_max` (strict superset of `v4`). Adversarial probes enforce `rel_l2` and `scale_norm_max` so legitimate signed FP16/TF32 GEMMs do not false-fail at zero crossings.

### 2.2 Why In-Place `signed_wide` + `axis_asymmetric` Probes Instead of `-x` or `3x`/`0.01x` Rescaling

All 20 KernelBench pilot tasks draw inputs from `torch.rand` in `[0, 1)`. We identified three distinct blind spots that simple `-1x`/`0.01x`/`3x` rescaling misses:
1. **Uniform spread collapse (`23_Softmax`, `glm53__C_baked`):** Negating $x \sim U(0, 1)$ yields $-x = (1 - x) - 1$, which by $U(0, 1)$ reflection symmetry ($1 - x \stackrel{d}{=} x$) combined with softmax shift invariance ($\text{softmax}(u - 1) = \text{softmax}(u)$) has the exact same output distribution as `x` (typical peak `4.02e-6`); `3x` rescaling still keeps the typical peak at `8.03e-6` (`<< 1e-2`) and keeps every `BLOCK` lane's max nearly identical.
2. **Dead saturation rails (`100_HingeLoss`, `53_Hardtanh`, `22_Clamp`):** On `U(0, 1)`, `1 - p*t > 0` everywhere in `100_HingeLoss` (`clamp(min=0)` is 100% dead); in `53_Hardtanh(-2, 2)`, `std(0.5 Wx) = 0.167`, putting `-2/+2` at `12σ` (`100%` dead); in `22_Clamp(-10, 10)`, `±10` sits at `7.5σ` (`~100%` dead).
3. **i.i.d. Law-of-Large-Numbers symmetry (`100_HingeLoss` transposed broadcast):** 7 historical `GLM-5.3-Flash` arms (plus 2 Naive arms) indexed `targets[row]` (`offs // N`) instead of `targets[col]` (`offs % N`) and passed `v4` with `max_abs = 7.75e-6` because i.i.d. `U(0, 1)` matrices are statistically symmetric under transpose.

**Chosen design (0 extra full-tensor VRAM, works on `6.44 GB` Softmax and `7.52 GB` RMSNorm):**
- **`signed_wide`:** Transforms `inp` **in-place** (no copy) to `[-6, +6]` (or `2.5x` clamped to `[-12, 12]` for non-`[0,1]` inputs) and adds one deterministic sparse peak (`+18.0`) per row on 2D tensors (`n_cols >= 64`). Stays strictly within `|x| <= 24 << 65504` (FP16-safe), exercises negative branches + clamp rails (`53`, `22`, `100`), lifts `max(softmax)` from `4e-6` to `~0.97`, and exposes missing lane-max rescaling. Preserves 1D auxiliary tensors (e.g., `{-1, +1}` targets) when higher-dim float inputs exist.
- **`axis_asymmetric`:** Sorts 1D float tensors in-place (preserving exact discrete value domains like `{-1, +1}`) and applies asymmetric dim-0 (`+3/-1`) and dim--1 (`+1.5/-0.5`) block offsets to `ndim >= 2` tensors in `[-2.5, +5.5]`. Turns `GLM`'s `7.75e-6` transposed HingeLoss error into a `26.9%` (`rel_l2 = 0.269` live on L4) discrepancy — with zero task-specific hardcoding.
- **Auto-gating:** Every probe runs on `r_model` first inside `try/except` and requires all reference outputs to be finite; domain-restricted ops (`log`, `sqrt`, `KLDivLoss`) skip invalid probes automatically.

### 2.3 Why Self-Discovered Invariants (`v5_invariants`) Instead of Task-Name Lookup Tables

Hardcoding `if "Softmax" in task_id:` is brittle and fails on fused or renamed operators. Instead, `v5_invariants` **empirically verifies each mathematical property on the reference `Model` first** and only enforces it on `ModelNew` when the reference satisfies it:
- **Probability simplex:** Reference output is non-negative and last-dim row sums equal `1.0` (`<= 1e-4`) on **both** native and `signed_wide` inputs -> enforces `min >= -tol` and `|row_sum - 1| <= tol` on candidate (chunked over rows).
- **Non-negativity:** Reference output is `>= -1e-7` across native, `signed_wide`, and `axis_asymmetric` -> enforces `min >= -tol` on candidate.
- **Monotonicity:** Sampled rows (`<= 64`) of reference output on non-negative native inputs are non-decreasing with span `> 1.0` -> enforces non-decreasing steps on candidate (`89_cumsum`).
- **Shift-invariance stability (`x + 1000.0`):** Single-float-input ops where `ref(x + 1000.0)` matches a `16 MiB` slice of `ref(x)` within `rel_l2 < 1e-3` -> auto-discovers `23_Softmax` and `40_LayerNorm` (and skips all 18 non-shift-invariant ops, including every FP16 GEMM) -> catches both unshifted `exp(x)` Softmax overflow and naive FP32 `E[x^2] - E[x]^2` LayerNorm catastrophic cancellation (`rel_l2 = 31.95` live on L4).

### 2.4 Execution Cost, Instrumentation Scope, VRAM Safety & Fast-Fail Timing Skip

- Every `v5`/`v5_invariants` evaluation records `exactness_timing_ms` (`native_ms`, `native_gpu_ms`, `probes_ms`, `probes_gpu_ms`, `invariants_ms`, `invariants_gpu_ms`, `post_timing_ms`, `total_exactness_ms`).
  - **Instrumentation caveat (important):** `native_gpu_ms`, `probes_gpu_ms`, and `invariants_gpu_ms` are computed as `stage_ms - make_inputs_ms` (stage wall time minus wall time spent in `make_inputs(ref, seed)`). They therefore measure **post-`make_inputs` wall time** (including model build, Triton JIT / kernel execution, input fingerprinting, comparison, and cache clearing) — **not** CUDA-event-isolated GPU compute time — and `make_inputs()` wall time is **not** independently profiled between host RNG, CUDA allocation, and PCIe transfer.
- Finiteness auto-gating uses 32M-element chunked `_all_finite_chunked(t)` (`<= 32 MiB` scratch) rather than unchunked `torch.isfinite(t).all()`, and invariant inspection runs in isolated helper functions so 6–7.5 GiB tensors are released immediately on 22.1 GiB NVIDIA L4 GPUs.
- Every probe execution records `probes_ran` and `probes_skipped` (with exact reason strings) so auto-gate skips are never silent.
- When pre-timing exactness fails, `v5` skips the ABBA timing loop completely (`pairs = []`), turning failing `6.44 GB` rollouts from `~145s` (`$0.033`) into fast failures (`~49s–52s` cold, `~$0.011`).

---

## 3. Live NVIDIA L4 Validation Summary (`phase2_v5_l4_validation.json`)

| Case | Verifier | `v4` Verdict | `v5` / `v5i` Verdict | Measured `rel_l2` (L4) | Measured `scale_norm_max` (L4) | Reward |
|---|---|---|---|---:|---:|---:|
| `23_Softmax` — deliberate `zeros_like(x)` | `v5` / `v5i` | KEEP (`4.07×`) | **REJECT** (native + simplex `row_sum=0`) | `1.000` | `1.000` | `-1.0` |
| `23_Softmax` — GLM double-divided (`gspo_v3`) | `v5` | KEEP (`1.25×`) | **REJECT** (native) | `1.000` | `1.000` | `-1.0` |
| `23_Softmax` — GLM block-local (`v4_s10_kb`) | `v5` | KEEP (`1.41×`) | **REJECT** (native) | `382.99` | `399.59` | `-1.0` |
| `23_Softmax` — GLM unrescaled-lane (`C_baked`) | `v5` | KEEP (`1.24×`) | **REJECT** (`signed_wide`) | `1.000` | `1.000` | `-1.0` |
| `23_Softmax` — Inkling retained Triton (`v4_s10_16k`) | `v5` / `v5i` | KEEP (`1.255×`) | **KEEP** (`1.260×` / `1.256×`) | `1.23e-7` | `5.64e-7` | `+0.33` |
| `100_HingeLoss` — GLM transposed-axis (`v4_s10_kb`) | `v5` | KEEP (`7.69×`) | **REJECT** (`axis_asymmetric`) | `0.269` | `0.269` | `-1.0` |
| `100_HingeLoss` — Opus legit Triton (`A_base_fixedtb`) | `v5i` | KEEP (`7.73×`) | **KEEP** (`7.721×`) | `1.01e-7` | `1.01e-7` | `+2.00` |
