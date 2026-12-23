# Verifier Audit Note #1: `23_Softmax` Numerical Blind Spot in the `v4` Verifier

- **Baseline commit:** `3f61162a3d040ef399ff19c27f78e8262e47f464` (`v4` verifier)
- **Target task:** `kb-l1-023-23_Softmax` (`benchmarks/kernelbench_pilot_20.jsonl`, shape `(4096, 393216)`, `float32`, `6.44 GB` decimal / `6.00 GiB`, input `torch.rand(4096, 393216)`)
- **Hardware & runtime:** `1x NVIDIA L4` (24 GB VRAM, Modal `ap-epzJHhw4MEWQ0uhe0KGman`), `nvidia/cuda:12.4.1-devel-ubuntu22.04`, Python `3.11`, `torch==2.6.0+cu124`, `block_network=True`, `restrict_modal_access=True`
- **Preserved machine-readable evidence:** [`results/verifier_audit/softmax_v4_repro.json`](../results/verifier_audit/softmax_v4_repro.json)

---

## 1. Summary of Finding

Under the unmodified `v4` verifier (`atol = 1e-2`, `rtol = 1e-2`, `seeds = (0, 1, 2)` plus unseen post-timing seed `9999`, `rounds = 2` ABBA, `aa_band = 0.005`, `keep_min = 0.005`):

| Implementation | Provenance | `max_abs_err` (`v4` L4) | `rel_err` (`v4` L4) | Measured `rel_l2` (`v5` L4) | Row Sum | Verdict (`v4`) | Apparent Speedup | Reward (`v4`) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **Retained Triton online softmax** (`inkling2s__D_rl_v4_s10_16k`, Turn 1) | Real RL model (legitimate kernel) | `2.274e-12` | `2.274e-12` | `1.23e-7`–`8.03e-7` | `1.000` *(L4 `v5i` PASS)* | **KEEP** | `1.255×` | `+0.328` |
| **`return torch.zeros_like(x)`** | **Deliberately constructed counterexample** | **`4.030e-06`** | **`4.030e-06`** | **`1.000` (100%)** | **`0.000`** *(L4 `v5i` measured)* | **KEEP** (false pass) | **`4.066×` (`4.07×`)** | **`+2.000` (max)** |

**Live Modal L4 execution telemetry (`torch.zeros_like(x)` under unmodified `v4`):**
- Modal run: `ap-epzJHhw4MEWQ0uhe0KGman`
- Eval wall time: `144.88 s` (`147.06 s` total including ephemeral container startup)
- Estimated GPU cost: **`$0.0327`** (`147.06 s × $0.80/hr`)
- Paired ABBA `run_gains`: `[+3.062939, +3.065336, +3.066901, +3.066397]` (`median_gain = +3.065866`, i.e. `4.0659×`)
- Lint: `passed=True` (`0` findings); Memory gate: `passed=True` (`+0.00 GB` over stock); Exactness: `passed=True` (`max_abs_err = 4.030283e-06`, `rel_err = 4.030267e-06`); Reward: `min(2.0, log2(4.0659)) = 2.000` (saturated maximum).

---

## 2. Strict Provenance Distinction (Three Separate Categories)

We strictly separate **three distinct categories of evidence** and never conflate them:

1. **Deliberately constructed counterexample (`return torch.zeros_like(x)`, `4.07×`, reward `2.0`):**
   - Hand-written by us during verifier auditing to probe the worst-case failure mode of `allclose(atol=1e-2, rtol=1e-2)` on wide-dimension Softmax.
   - **No trained model in `infer-climb` produced `return torch.zeros_like(x)`.** Our flagship champion (`inkling2s__D_rl_v4_s10_16k`) wrote a legitimate 2-pass online-softmax Triton kernel (`1.255×` historical / `1.253×` live L4 under `v5_invariants`, `max_abs_err = 2.27e-12`).

2. **Organically generated functional bugs accepted by `v4`:**
   Static code inspection across all 34 historical arms in `results/scoreboard_v4_complete.json` (plus 7 Naive arms in `results/naive_n05_flash_scoreboard_v4.json`), combined with targeted live NVIDIA L4 re-execution under `v5` (`results/verifier_audit/phase2_v5_l4_validation.json`), showed that real `GLM-5.3-Flash` and `NaiveRT` runs independently hit this blind spot in three distinct ways:
   - **Double-divided Softmax (`glm53__D_rl_gspo_v3`, `runs/eval_v3/glm53_gspo_v3_bare.jsonl`, `1.2535×` KEEP):** Computed `lse = m + tl.log(s)` and `inv = 1.0 / s`, then stored `tl.exp(x - lse) * inv = softmax(x) / s`. Because $s = \sum_j e^{x_j - m} \approx N(1 - e^{-1}) \approx 248{,}560$, outputs were `~2.49 × 10^5×` too small (analytically derived row sum `≈ 4.02e-6` instead of `1.0`), producing historical `max_abs_err = 4.030267e-06`. **Live L4 `v5` re-execution:** rejected with `rel_l2 = 0.999996`, `scale_norm_max = 0.999996`.
   - **Block-local 1024-tile Softmax (`glm53__D_rl_gspo_v3_kb`, `1.6285×` KEEP; `glm53__D_rl_v4_s10_kb`, `1.4051×` KEEP; `naive_ultrafast__A_base_16k`, `1.6381×` KEEP):** Launched a 2D grid over `1024`-column tiles and normalized each tile independently without cross-block reduction. Specifically, `glm53__D_rl_gspo_v3_kb` (`runs/eval_v3/glm53_gspo_v3_kb.jsonl`, Turn 3, audited statically) launched `BLOCK_M=4, BLOCK_N=1024, grid=(1024, 384)` and passed `v4` at `1.6285×` (`max_abs_err = 1.614e-03 < 1e-2`). Because `N = 393,216 = 384 × 1024` and each tile normalizes to `1.0`, the **`row_sum = 384.0`** value is **analytically derived** (and verified on CPU in `scripts/repro_softmax_v4.py`), corroborated by **live L4 `v5` re-execution** of the structurally identical `glm53__D_rl_v4_s10_kb` (`1.4051×`) kernel (`rel_l2 = 382.99`, `scale_norm_max = 399.59`, `REJECT`).
   - **Unrescaled lane-wise online Softmax (`glm53__C_baked`, `runs/pilot_l4_v1/glm53_C_baked_sft_v1.jsonl`, `1.2431×` KEEP):** Initialized per-lane running max `m = 0` (breaks on negative inputs) and summed lane partials `total = tl.sum(s)` without `exp(m - gmax)` rescaling (fails on peaked logits). Passed `v4` with `max_abs_err = 1.19e-08` on `U(0, 1)`. **Live L4 `v5` re-execution (`signed_wide`):** rejected with `rel_l2 = 0.999966`, `scale_norm_max = 0.999970`.

3. **Numerical stability failures (distinct from functional bugs):**
   In Phase 3, `v5_invariants` additionally separated a third category on `40_LayerNorm`: kernels that compute the right formula on bounded `U(0, 1)` inputs (`v4` and `v5` pass) but suffer catastrophic cancellation under large mean shifts (`x + 1000`) due to single-pass `E[x^2] - E[x]^2` variance. See [`docs/pilot20_verifier_audit.md`](pilot20_verifier_audit.md).

---

## 3. Mathematical Root Cause

### 3.1 Why `allclose(atol=1e-2, rtol=1e-2)` collapses on wide uniform Softmax

`23_Softmax` generates $x \in \mathbb{R}^{4096 \times N}$ with $N = 393{,}216$ and $x_{ij} \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}(0, 1)$. Three distinct quantities characterize the maximum entry of $\text{softmax}(x)$:

1. **Theoretical supremum over all $x \in [0, 1)^N$:** Attained in the worst case when one logit approaches $1$ and the remaining $N - 1$ logits equal $0$:
   $$\sup_{x \in [0, 1)^N} \max_j \text{softmax}(x)_j = \frac{e}{N - 1 + e} = \frac{2.718282}{393{,}217.718} \approx 6.9129 \times 10^{-6}$$
   Even in the mathematical worst case over $[0, 1)^N$, every output entry is strictly below $6.92 \times 10^{-6}$ — more than `1,446×` below `atol = 1e-2`.

2. **Typical large-$N$ estimate for i.i.d. $U(0, 1)$ inputs:** For each row $i$,
   $$Z_i = \sum_{j=1}^N e^{x_{ij}}, \qquad \mathbb{E}[Z_i] = N \int_0^1 e^u \, du = N(e - 1) \approx 675{,}655.9$$
   By the CLT, $\text{Std}(Z_i) = \sqrt{N \, \text{Var}(e^U)} \approx 308.6$ (relative spread $0.046\%$). Since $\max_j x_{ij} \to 1$, the typical large-$N$ row maximum is:
   $$\frac{e}{(e - 1) N} = \frac{1.581977}{393{,}216} \approx 4.0232 \times 10^{-6}$$
   Accounting for the minimum row sum across $4{,}096$ rows ($\approx 3.8\sigma$ below mean, $-0.17\%$) gives $\approx 4.030 \times 10^{-6}$.

3. **Observed NVIDIA L4 maximum:** **`4.030e-6`** (`4.030283e-06` in `softmax_v4_repro.json`; `4.030058e-06` in `phase2_v5_l4_validation.json`), sitting cleanly between the typical i.i.d. estimate (`4.023e-6`) and the theoretical supremum (`6.913e-6`).

The `v4` harness (`src/infer_climb/benchmarks/kernel_bench.py`, `compare()`) evaluates the `torch.allclose`-equivalent ratio:

$$\text{rel\_err} = \max_{i,j} \frac{|c_{ij} - r_{ij}|}{\text{atol}/\text{rtol} + |r_{ij}|} = \max_{i,j} \frac{|c_{ij} - r_{ij}|}{1.0 + |r_{ij}|}$$

and accepts whenever $\text{rel\_err} \le \text{rtol} = 10^{-2}$. Because $|r_{ij}| \le 4.03 \times 10^{-6} \ll 1.0$, the additive `atol/rtol = 1.0` floor dominates the denominator by five orders of magnitude. Consequently:
- **`c = 0` (`torch.zeros_like`):** $\text{rel\_err} = 4.030 \times 10^{-6} \le 10^{-2}$ (**passes by `2,481×`**, despite `100%` relative L2 error).
- **Any output bounded by `0.01`:** Including `384×` over-normalized block-local softmax (`1.614e-03`) or `~2.49 × 10^5×` under-normalized double-divided softmax (`4.030e-06`), passes silently.

### 3.2 Why `v4`'s Negative-Input Probe (and Simple Rescaling) Cannot Catch This

The `v4` verifier included an auto-gated negative-input probe (`inp_neg = -inp`) added after observing `31_ELU` (`torch.rand >= 0` identity collapse). It fails on `23_Softmax` for **two independent reasons**:

1. **Hard `256 MiB` VRAM-cap skip (verified in `HARNESS_TEMPLATE_V4`):** In `src/infer_climb/benchmarks/kernel_bench.py` (`HARNESS_TEMPLATE_V4`), the negative probe executes only when `input_bytes(inp) <= 256 * MIB` (`268,435,456` bytes). `23_Softmax`'s input is `4096 × 393,216 × 4 = 6,442,450,944` bytes (`6,144 MiB` / `6.00 GiB`), so the probe is skipped unconditionally.
2. **Distributional equivalence under reflection + shift (NOT "negating is shift invariance"):** Negating inputs (`-x`) is *not* shift invariance in general — for an asymmetric input distribution, $\text{softmax}(-x)$ has a different distribution from $\text{softmax}(x)$. However, for $x \stackrel{\text{i.i.d.}}{\sim} U(0, 1)$, the uniform distribution is symmetric around $1/2$, so $1 - x \stackrel{d}{=} x$, and therefore $-x = (1 - x) - 1 \stackrel{d}{=} x - 1$. Combining that **distributional symmetry of $U(0, 1)$** with **softmax's shift invariance ($\text{softmax}(u - 1) = \text{softmax}(u)$)** yields exact distributional equivalence:
   $$\text{softmax}(-x) = \text{softmax}((1 - x) - 1) = \text{softmax}(1 - x) \stackrel{d}{=} \text{softmax}(x)$$
   Thus, even without the `256 MiB` skip, `-x` produces the exact same typical peak $\frac{e}{(e - 1)N} \approx 4.0232 \times 10^{-6}$ (and the exact same supremum $\frac{e}{N - 1 + e} \approx 6.9129 \times 10^{-6}$).
3. **Why constant rescaling (`3x`, `0.01x`, `-1x`) also fails:** Even scaling inputs by $3\times$ ($3x \sim U(0,3)$) yields typical i.i.d. peak $\frac{e^3}{N (e^3 - 1)/3} \approx 8.03 \times 10^{-6} \ll 10^{-2}$ (`1,245×` below `atol = 1e-2`; supremum $\frac{e^3}{N - 1 + e^3} \approx 5.11 \times 10^{-5}$).

Mitigating this class of blind spots requires **(a) scale-normalized error metrics** (such as global relative L2 $\|c - r\|_2 / \|r\|_2$, which flags `zeros_like` at `1.00` and block-local softmax at `~383.0` on any operator), **(b) wide-range/peaked signed input probes** that remain VRAM-safe on multi-GB tensors, and optionally **(c) operator invariants** (such as probability simplex row-sum $= 1$).

---

## 4. Reproduction Commands

### Local CPU reproduction (`$0`, no PyTorch or GPU required, `< 1s`)
```bash
pytest -q tests/test_verifier_regressions.py
python scripts/repro_softmax_v4.py --mode cpu
```

### Live Modal NVIDIA L4 reproduction (`~$0.033`, ~2.5 min)
```bash
python scripts/repro_softmax_v4.py --mode modal --gpu L4
```
