# Microgrant Research Baseline: When Should a Kernel Agent Check Its Work?

- **Status:** Preliminary baseline & paired-search study plan (Phases 1–3 live NVIDIA L4 evidence; `$0.5357` spent to date; full 4-week study NOT yet executed).
- **Proposed Grant:** GPU MODE Microgrant — **`$250` total (`$200` Modal GPU compute + `$50` OpenRouter API)**.
- **Scope Discipline:** Selected KernelBench pilot tasks (`benchmarks/kernelbench_pilot_20.jsonl`); the **`23` reserved holdout tasks remain strictly untouched** throughout all baseline and grant work.

---

## 1. Central Research Question

> **In multi-turn LLM kernel search, does catching a silent numerical bug early (inside the search loop, within an extra `~100 ms`/turn verification budget) produce faster valid kernels for the same token budget than running stricter checks only at final scoring — and does skipping timing benchmarks on rejected kernels pay for the extra checks?**

In our historical `infer-climb` runs (`34` arms × `20` KernelBench pilot tasks = `680` three-turn searches on Modal L4), **`504` of `680` searches (`74.1%`)** kept a candidate kernel with at least one turn remaining. Any silent numerical bug accepted on Turn 1 or Turn 2 becomes the incumbent the model tries to optimize for the rest of the search.

For example, in `runs/eval_v4/glm53_v4_s10_kb.jsonl` on `kb-l1-023-23_Softmax` (`4096 × 393,216`, `fp32`, `6.44 GB`):
- **Turn 1 (`KEEP`, `1.4051×`):** `GLM-5.3-Flash` launched a 2D grid (`BLOCK_SIZE = 1024`) normalizing each tile independently (`max_abs_err = 0.001614 < 0.01`, analytically derived row sum `= 393,216 / 1024 = 384`, live L4 `v5` `rel_l2 = 382.99`).
- **Turn 2 (`error`):** Attempted a single-program-per-row kernel (`BLOCK_SIZE = triton.next_power_of_2(n_cols)`) and hit the `180 s` harness timeout.
- **Turn 3 (`reject`, `-1.79%` slower):** Returned to tuning the broken Turn-1 incumbent with a 1-line diff (`BLOCK_SIZE = 1024 -> 256`, `max_abs_err = 0.006811 < 0.01`, analytically derived row sum `= 1,536`). It passed `v4` exactness and was rejected only for being slower.

Post-hoc auditing (`v5` / `v5_invariants`) can invalidate Turn 1's score after the fact, but it cannot recover what the model would have done on Turns 2–3 if Turn 1 had been rejected with diagnostic feedback.

---

## 2. Prior Work & Our Specific Open Gap

| Prior Work | Core Mechanism | Strength | Specific Gap Our Study Complements |
|---|---|---|---|
| **`KernelBench-M`** (*Measuring the Checker*, arXiv:2609.22220) | Offline mutation analysis injecting `10,303` compilable faults across `188` KernelBench ops (`7,384` kill witnesses) | Quantifies *static* oracle blindness (`16.9%` overall miss rate, `78.6%` on precision faults) | Measures *which* bugs a checker catches offline, not **search dynamics**: how often catching a bug mid-search rescues remaining turns into a faster valid kernel vs. filtering at the end. |
| **GPU MODE `KernelGuard`** (`gpu-mode/kernelguard`; Baslak et al., OpenReview) | Expert-seeded static rules + conservative physics-floor checks + distilled adversarial LLM judge | Production-proven on `>182,000` KernelBot submissions over 32 days (`3.45% -> 0.37%` flagged hacks) | Targets adversarial exploits (timer tampering, side streams, physics-impossible speedups). Real in-band numerical bugs (`1.24×–1.64×` Softmax, `7.69×` transposed HingeLoss, `2.29×` `E[x^2]-E[x]^2` LayerNorm) sit inside hardware rooflines with zero adversarial syntax. |
| **Stanford `KernelBench`** (arXiv:2502.10517) & **`KernelBench-Verified`** (arXiv:2607.16241) | PyTorch-to-CUDA/Triton benchmark (`fast_p`); Verified adds TF32 baselines, `-1x`/`0.01x`/`3x` rescaling, memory tracking, and static checks | Addressed non-TF32 baseline inflation and trivial static shortcuts | Analytically still misses wide `23_Softmax` (`N = 393,216`, `U(0, 1)`: supremum `6.91e-6`, typical i.i.d. `4.02e-6`, observed L4 `4.03e-6`; `-x` is distributionally equivalent to `x` via $U(0,1)$ reflection symmetry + softmax shift invariance; `3x` typical peak `8.03e-6 << 1e-2`), LLN axis-transpose (`100_HingeLoss`), `12σ` dead clamp rails (`53_Hardtanh`), and `+1000` shift cancellation (`40_LayerNorm`). |
| **Formal GPU Verifiers** (`Volta` PTX symbolic execution; `Tatva` PyTorch/Triton DAG-to-Z3 SMT; Lean/`VerCors`) | Symbolic execution, SMT solving, or theorem proving | Strongest all-input equivalence and concurrency guarantees | Too slow (`seconds–minutes`) or IR-restricted for online multi-turn agent loops; best paired as offline certification after fast in-loop checks. |

**Our distinct contribution:** Using `KernelBench-M` and our Phase 1–3 audit to define what bugs escape weak checkers, we directly measure the **online counterfactual**: *given the same search budget, how much valid speedup, recovery rate, false-rejection cost, and wall-time savings come from spending `~100 ms`/turn on early in-loop checks vs. post-hoc filtering?*

---

## 3. Preliminary Measured Evidence (Phases 1–3, `$0.5357` Spent on Modal L4)

Before proposing the grant, we built versioned verifiers (`v4` preserved baseline `3f61162`, `v5` default, `v5_invariants` stricter audit), statically inspected `34` historical arms (`scoreboard_v4_complete.json`) + `7` Naive arms, and ran `28` final validated live NVIDIA L4 evaluations (`results/verifier_audit/`).

### 3.1 Defect-Catch & False-Rejection Baseline (Live L4 vs. Static Inspection)

| Benchmark Slice | Coverage Type | `v4` (`allclose 1e-2`, `-x <=256 MiB`) | `v5` (`+rel_l2`, `scale_norm_max`, `signed_wide`, `axis_asymmetric`) | `v5_invariants` (`+simplex`, `non_neg`, `mono`, `shift(+1000)`) | Evidence Artifact |
|---|---|---:|---:|---:|---|
| **14 controlled synthetic defects** | Local CPU | `4 / 14` (`28.6%`) | `12 / 14` (`85.7%`) | **`14 / 14` (`100.0%`)** | `tests/test_verifier_regressions.py`, `docs/pilot20_verifier_audit.md` |
| **9 targeted contrast cases** (legit + real GLM/Opus + deliberate `zeros_like`) | **Live NVIDIA L4** | Missed `5/5` defects | **`9 / 9` matched** (`0` false rejects) | **`9 / 9` matched** | `results/verifier_audit/phase2_v5_l4_validation.json` |
| **Flagship `Inkling +GSPO v4` (`17` kept kernels)** | **Live NVIDIA L4** (`v5_invariants` run) | Historical `2.2232×` 19-op / `3.3796×` L2 | **`17/17` pass `v5` checks** (`2.2232×` hist. 19-op; `40_LN` not separately re-timed under `v5`) | **`16/17` PASS** (**`3.3852×` -> `3.39×` pure live L4 fused L2 `9/9`**; `40_LN` fails `+1000` shift -> **`2.1330×` pure live L4 19-op** / `2.1285×` hist.) | `results/verifier_audit/phase3_flagship_v5_l4_audit.json` |
| **`Opus 5.5` contrast (`40_LayerNorm` Chan-Welford & `100_HingeLoss`)** | **Live NVIDIA L4** | Pass | **Pass** | **Pass** (`40_LN` `2.336×`, `rel_l2=5.75e-4`; `100_Hinge` `7.721×`, `rel_l2=1.01e-7`) | `phase2_v5_l4_validation.json`, `phase3_flagship_v5_l4_audit.json` |
| **34 historical arms + 7 Naive arms** | **Static inspection** (+ targeted L4) | `0` caught (all passed `v4`) | **10/34 historical + 3/7 Naive arms** flagged (`23_Softmax` & `100_HingeLoss` functional bugs) | `+ 20/27` kept `40_LayerNorm` runs flagged (`E[x^2]-E[x]^2` stability failure) | `docs/pilot20_verifier_audit.md` |

> **Three-way provenance separation:** We strictly separate (1) the deliberately constructed `torch.zeros_like(x)` counterexample (`4.07×` / reward `+2.0` under `v4`), (2) organically generated functional bugs (`GLM-5.3-Flash`, `NaiveRT`), and (3) numerical stability failures (`40_LayerNorm` single-pass `E[x^2] - E[x]^2` under `+1000` shift).

### 3.2 Measured Pre-Timing Wall Time on Three Large-Tensor L4 Workloads (Why Input Prep Matters)

**Instrumentation caveat:** In `HARNESS_TEMPLATE_V5`, `native_gpu_ms`, `probes_gpu_ms`, and `invariants_gpu_ms` record `stage_ms - make_inputs_ms` (post-`make_inputs` wall time, NOT CUDA-event-isolated GPU compute time), and `make_inputs()` wall time is not separately profiled between host RNG, CUDA allocation, and PCIe H2D transfer.

Using **pre-timing exactness wall time** (`pre_tot = native_ms + probes_ms + invariants_ms`, excluding `post_timing_ms`) as the exact denominator across the three `1.07–6.44 GB` L4 workloads with full `v5_invariants` receipts:

| Workload & Tensor Footprint (1× NVIDIA L4) | Native (`3` seeds) Total / Post-`make_inputs` | Probes (`2`) Total / Post-`make_inputs` | Invariants Total / Post-`make_inputs` | `make_inputs()` Share of `pre_tot` |
|---|---:|---:|---:|---:|
| **`23_Softmax` (`6.44 GB`, `Inkling` legit, `v5_invariants`)** | `41,791 ms` / `4,504 ms` | `25,221 ms` / `896 ms` | `13,007 ms` / `562 ms` | **`92.5%`** (`74,058 / 80,020 ms`) |
| **`23_Softmax` (`6.44 GB`, `zeros_like` fast-fail, `v5_invariants`)** | `13,940 ms` / `1,583 ms` (`1` seed) | `0.02 ms` / `0.02 ms` *(early exit)* | `161 ms` / `161 ms` *(simplex only)* | **`87.6%`** (`12,357 / 14,101 ms`) |
| **`100_HingeLoss` (`4.29 GB`, `Opus 5.5` legit, `v5_invariants`)** | `25,716 ms` / `993 ms` | `17,482 ms` / `981 ms` | `1.11 ms` / `1.11 ms` *(non-neg)* | **`95.4%`** (`41,224 / 43,200 ms`) |
| **`40_LayerNorm` (`1.07 GB`, `Opus 5.5` Chan-Welford, `v5_invariants`)** | `2,080 ms` / `554 ms` | `1,216 ms` / `246 ms` | `609 ms` / `121 ms` *(`+1000` shift)* | **`76.4%`** (`2,983 / 3,904 ms`) |

**Key implication for the in-loop `~100 ms`/turn check budget:** Full host re-allocation of `4–6.44 GB` tensors takes seconds on L4, so an in-loop `~100 ms` check budget cannot re-run full-size host `make_inputs()` probes every turn. Instead, the in-loop checker focuses on **zero-copy metrics piggybacked on existing native outputs** (`rel_l2`, `scale_norm_max`, sampled row sums / non-negativity) plus **small-shape or GPU-generated probes** (measured end-to-end, including any probe input prep), while reserving heavy full-size probes for independent final held-out evaluation. Meanwhile, skipping ABBA timing on rejected `23_Softmax` kernels already cut failing L4 evals from `144.88 s` (`$0.0327`) under `v4` to `48.9–51.9 s` (`$0.011`) under `v5` — directly motivating our wall-time payback measurement.

---

## 4. Proposed 4-Week `$250` Paired-Search Study (Not Yet Executed)

### 4.1 Experimental Design: Paired Counterfactual Search Forking

- **Scope:** `5` KernelBench pilot ops (`3` ops with known silent-bug risk + `2` mixed-precision controls picked with GPU MODE community input) × `2` models × `10` independent starts per model per op = **`100` paired searches** (with `23` reserved holdout tasks strictly untouched).
- **Copy-on-Disagree Paired Forking:**
  - Every search shares its prefix until the first turn where the baseline verifier (`v4`) and the budgeted in-loop verifier (`~100 ms`/turn: `rel_l2`, sampled invariants, and small/GPU-generated probes) **disagree** (either catching a silent bug or triggering a false rejection).
  - At the point of disagreement, the search forks into two branches for the remaining turns (out of 3 turns total; up to `100` shared first attempts + `400` follow-ups max, with lazy forking redirecting unused duplicate-turn budget into additional starts if disagreement rates are low):
    - **Branch A (Late / Post-Hoc):** Continues with the baseline `v4` verifier; stricter checks are applied only at final scoring.
    - **Branch B (Early / In-Loop):** Returns the stricter in-loop verifier's accept/reject verdict and diagnostic error summary immediately, skipping ABBA timing on rejected candidates.
- **Independent Final Evaluation:** Every candidate from both branches is evaluated on a stronger **held-out test oracle** (full-size wide/asymmetric probes, shift-invariance where applicable, and extra seeds) to measure:
  1. Best valid speedup per search (falling back to PyTorch `1.0×` if no candidate passes the held-out oracle).
  2. Bug-rescue rate (how often early rejection leads to a faster valid kernel on remaining turns).
  3. False-rejection rate on the mixed-precision controls and legitimate optimized kernels.
  4. End-to-end wall time (testing whether skipping ABBA timing on bad kernels pays for the extra in-loop verification time).

### 4.2 Calibrated `$250` Budget Breakdown (Separating Token Inference vs. GPU Compute)

| Budget Line | Purpose & Unit Economics | Allocation |
|---|---|---:|
| **OpenRouter API (Token Inference)** | Up to `100` shared Turn-1 attempts + `400` follow-ups across `2` models (`5` ops × `10` starts; lazy forking stretches budget to additional starts if agreement is high) | **`$50`** |
| **Modal GPU Compute (L4 + H100 spot-checks)** | Running both search branches on Modal L4 (`$0.80/hr`), independent held-out oracle evaluation of every candidate, repeated ABBA timings for variance control, and targeted H100 (`$3.95/hr`) spot-checks on verifier disagreements and mixed-precision tolerances | **`$200`** |
| **Total Microgrant Request** | Evaluation token inference + GPU verification compute only (no model training) | **`$250`** |

### 4.3 Four-Week Public Milestones & Deliverables

- **Week 1:** Finalize the 5-op mix (3 bug-prone + 2 mixed-precision controls) and tolerances with GPU MODE community input; implement the `~100 ms` in-loop checker (zero-copy `rel_l2` + sampled invariants + small/GPU-generated probes) with clean wall-time & CUDA-event instrumentation; run initial paired searches in a public channel.
- **Week 2:** Deliver a GPU MODE talk sharing preliminary paired-fork results, divergence rates, and false-rejection behavior.
- **Week 3:** Complete full paired-search runs, independent held-out oracle evaluations, repeated timings, and H100 disagreement spot-checks.
- **Week 4:** Release full public artifacts — all search traces, fork/replay harness code, held-out oracle scripts, and per-op speedup, recovery, false-reject, and wall-time results (23 reserved holdout tasks still untouched).
