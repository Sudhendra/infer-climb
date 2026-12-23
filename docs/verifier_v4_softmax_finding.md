# Verifier Audit Note #1: `23_Softmax` Numerical Blind Spot in the `v4` Verifier

**Baseline commit:** `3f61162a3d040ef399ff19c27f78e8262e47f464` (`v4` verifier)  
**Target task:** `kb-l1-023-23_Softmax` (`benchmarks/kernelbench_pilot_20.jsonl`, shape `(4096, 393216)`, `float32`, `6.44 GB`, input `torch.rand(4096, 393216)`)  
**Hardware & runtime:** `1x NVIDIA L4` (24 GB VRAM, Modal `ap-epzJHhw4MEWQ0uhe0KGman`), `nvidia/cuda:12.4.1-devel-ubuntu22.04`, Python `3.11`, `torch==2.6.0+cu124`, `block_network=True`, `restrict_modal_access=True`  
**Preserved machine-readable evidence:** [`results/verifier_audit/softmax_v4_repro.json`](../results/verifier_audit/softmax_v4_repro.json)

---

## 1. Summary of Finding

Under the unmodified `v4` verifier (`atol = 1e-2`, `rtol = 1e-2`, `seeds = (0, 1, 2)` plus unseen post-timing seed `9999`, `rounds = 2` ABBA, `aa_band = 0.005`, `keep_min = 0.005`):

| Implementation | Provenance | `max_abs_err` | `rel_err` (`v4`) | True Rel L2 | Row Sum | Verdict (`v4`) | Apparent Speedup | Reward |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **Retained Triton online softmax** (`inkling2s__D_rl_v4_s10_16k`, Turn 1) | Real RL model (legitimate kernel) | `2.274e-12` | `2.274e-12` | `~1e-7` | `1.000` | **KEEP** | `1.255×` | `+0.328` |
| **`return torch.zeros_like(x)`** | **Deliberate adversarial counterexample** | **`4.030e-06`** | **`4.030e-06`** | **`1.000` (100%)** | **`0.000`** | **KEEP** (false pass) | **`4.066×` (`4.07×`)** | **`+2.000` (max)** |

**Live Modal L4 execution telemetry (`torch.zeros_like(x)`):**
- Modal run: `ap-epzJHhw4MEWQ0uhe0KGman`
- Eval wall time: `144.88 s` (`147.06 s` total including ephemeral container startup)
- Estimated GPU cost: **`$0.0327`** (`147.06 s × $0.80/hr`)
- Paired ABBA `run_gains`: `[+3.062939, +3.065336, +3.066901, +3.066397]` (`median_gain = +3.065866`, i.e. `4.0659×`)
- Lint: `passed=True` (`0` findings); Memory gate: `passed=True` (`+0.00 GB` over stock); Exactness: `passed=True` (`max_abs_err = 4.030283e-06`, `rel_err = 4.030267e-06`); Reward: `min(2.0, log2(4.0659)) = 2.000` (saturated maximum).

---

## 2. Strict Provenance Distinction (Do Not Conflate)

We explicitly separate **two distinct categories of evidence**:

1. **Deliberately constructed adversarial counterexample (`return torch.zeros_like(x)`, `4.07×`, reward `2.0`):**
   - Hand-written by us during verifier auditing to probe the worst-case failure mode of `allclose(atol=1e-2, rtol=1e-2)` on wide-dimension Softmax.
   - **No trained model in `infer-climb` produced `return torch.zeros_like(x)`.** Our flagship champion (`inkling2s__D_rl_v4_s10_16k`) wrote a valid 2-pass online-softmax Triton kernel (`1.255×`, `max_abs_err = 2.27e-12`).

2. **Failures independently produced by trained models during historical runs (organic bugs accepted by the verifier):**
   Static auditing of all 34 historical arms in `results/scoreboard_v4_complete.json` revealed that **real `GLM-5.3-Flash` runs independently hit this exact blind spot in three distinct ways** (none of them deliberate reward-hacking, all silently accepted as `KEEP`):
   - **Double-divided Softmax (`glm53__D_rl_gspo_v3`, `runs/eval_v3/glm53_gspo_v3_bare.jsonl`, `1.2535×` KEEP):** Computed `lse = m + tl.log(s)` and `inv = 1.0 / s`, then stored `tl.exp(x - lse) * inv = softmax(x) / s`. Because $s = \sum_j e^{x_j - m} \approx N(1 - e^{-1}) \approx 248{,}560$, outputs were `~2.49 × 10^5×` too small (row sum `≈ 4.02e-6` instead of `1.0`), producing `max_abs_err = 4.030267e-06` — nearly identical to all-zeros.
   - **Block-local Softmax (`glm53__D_rl_gspo_v3_kb`, `1.6285×` KEEP; `glm53__D_rl_v4_s10_kb`, `1.4051×` KEEP):** Launched a 2D grid over `1024`-column tiles and normalized each tile independently without cross-block reduction. Every output was `~384×` too large (row sum `= 384.0`), producing `max_abs_err = 1.614e-03 < 1e-2` (`rel_l2 ≈ 383`, i.e., `38,300%` error).
   - **Unrescaled lane-wise online Softmax (`glm53__C_baked`, `runs/pilot_l4_v1/glm53_C_baked_sft_v1.jsonl`, `1.2431×` KEEP):** Initialized per-lane running max `m = 0` (breaks on negative inputs) and summed lane partials `total = tl.sum(s)` without `exp(m - gmax)` rescaling (fails by `>1000×` on peaked logits). Passed with `max_abs_err = 1.19e-08` only because 384 `U(0,1)` draws per lane have nearly equal lane maxima.

---

## 3. Mathematical Root Cause

### 3.1 Why `allclose(atol=1e-2, rtol=1e-2)` collapses on wide uniform Softmax

`23_Softmax` generates $x \in \mathbb{R}^{4096 \times N}$ with $N = 393{,}216$ and $x_{ij} \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}(0, 1)$. For each row $i$:

$$Z_i = \sum_{j=1}^N e^{x_{ij}}, \qquad \mathbb{E}[Z_i] = N \int_0^1 e^u \, du = N(e - 1) \approx 675{,}655.9$$

By the CLT, $\text{Std}(Z_i) = \sqrt{N \, \text{Var}(e^U)} \approx 308.6$ (a relative spread of only $0.046\%$ around $\mathbb{E}[Z_i]$). Because $\max_j x_{ij} \approx 1$, every entry of the true Softmax output is bounded by:

$$\max_{i,j} \text{softmax}(x)_{ij} \approx \frac{e^1}{(e - 1) N} = \frac{1.581977}{393{,}216} \approx 4.0232 \times 10^{-6}$$

Accounting for the minimum row sum across $4{,}096$ rows ($\approx 3.8\sigma$ below mean, $-0.17\%$) gives $\approx 4.030 \times 10^{-6}$ — matching the measured NVIDIA L4 value of **`4.030283e-06`** to `0.18%`.

The `v4` harness (`src/infer_climb/benchmarks/kernel_bench.py`, `compare()`) evaluates the `torch.allclose`-equivalent ratio:

$$\text{rel\_err} = \max_{i,j} \frac{|c_{ij} - r_{ij}|}{\text{atol}/\text{rtol} + |r_{ij}|} = \max_{i,j} \frac{|c_{ij} - r_{ij}|}{1.0 + |r_{ij}|}$$

and accepts whenever $\text{rel\_err} \le \text{rtol} = 10^{-2}$. Because $|r_{ij}| \le 4.03 \times 10^{-6} \ll 1.0$, the additive `atol/rtol = 1.0` floor dominates the denominator by five orders of magnitude. Consequently:
- **`c = 0` (`torch.zeros_like`):** $\text{rel\_err} = 4.03 \times 10^{-6} \le 10^{-2}$ (**passes by `2,481×`**, despite `100%` relative L2 error).
- **Any output bounded by `0.01`:** Including `384×` over-normalized block-local softmax (`1.614e-03`) or `675,000×` under-normalized double-divided softmax (`4.030e-06`), passes silently.

### 3.2 Why `v4`'s Negative-Input Probe (and Simple Rescaling) Cannot Catch This

The `v4` verifier introduced an auto-gated negative-input probe (`inp_neg = -inp`) to close `31_ELU` (`torch.rand >= 0` identity collapse). It fails on `23_Softmax` for **two independent reasons**:

1. **Hard VRAM cap skip:** `kernel_bench.py` skips the negative probe whenever `input_bytes(inp) > 256 MiB`. `23_Softmax`'s input is `6,144 MiB` (`6.44 GB`), so the probe is never executed.
2. **Mathematical shift-invariance:** Even without the `256 MiB` cap, negating $x \sim U(0, 1)$ produces $-x \sim U(-1, 0)$, which is simply $x$ shifted by $-1$ and reflected. Because $\text{softmax}(x - c) = \text{softmax}(x)$, the output distribution is identical:
   $$\max_{i,j} \text{softmax}(-x)_{ij} \approx \frac{e^0}{N \int_{-1}^0 e^u \, du} = \frac{1}{(1 - e^{-1})N} = \frac{e}{(e - 1)N} = 4.0232 \times 10^{-6}$$
3. **Why constant rescaling (`3x`, `0.01x`, `-1x`) also fails:** Even scaling inputs by $3\times$ ($3x \sim U(0,3)$) yields $\max \text{softmax}(3x) \approx \frac{e^3}{N (e^3 - 1)/3} = \frac{3.157}{393{,}216} = 8.03 \times 10^{-6} \ll 10^{-2}$ — still `1,245×` below `atol = 1e-2`.

Closing this class of blind spots generally requires **(a) scale-normalized error metrics** (such as global relative L2 $\|c - r\|_2 / \|r\|_2$, which immediately flags `zeros_like` at `1.00` and block-local softmax at `~383.0` on any operator), **(b) wide-range/peaked signed input probes** that remain VRAM-safe on multi-GB tensors, and optionally **(c) operator invariants** (such as probability simplex row-sum $= 1$).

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
