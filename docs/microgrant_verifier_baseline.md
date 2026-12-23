# Microgrant Research Baseline: Per-Rollout Cost-vs-Catch Pareto Verification for AI-Generated GPU Kernels

- **Status:** Preliminary baseline & gap analysis (Phases 1–3 live NVIDIA L4 evidence; `$0.5357` spent to date; full 4-week study NOT yet executed).
- **Proposed Grant:** GPU MODE Microgrant — **`$250` total (`$200` Modal GPU compute + `$50` OpenRouter API)**.
- **Scope Discipline:** `20` KernelBench pilot tasks (`benchmarks/kernelbench_pilot_20.jsonl`); the **`23` reserved holdout tasks remain strictly untouched** throughout all baseline and grant work.

---

## 1. Central Research Question

> **If someone training a kernel-optimizing LLM can afford an additional `100 ms` of end-to-end verification budget per RL rollout, where should they spend it — and what failure classes will they still miss?**

Online reinforcement learning for GPU kernels (e.g., multi-turn GRPO/GSPO/CISPO loops on Triton and CUDA) evaluates thousands to tens of thousands of candidate kernels on live GPUs. Every rollout must pass a correctness gate before timing and reward assignment:

- If the verifier is **too weak** (standard `torch.allclose(atol=1e-2)` on `U(0, 1)`), models and search loops can pass silent numerical bugs that corrupt rewards and inflate apparent speedups.
- If the verifier is **too heavy** (formal SMT equivalence checking, `compute-sanitizer`, or multi-second host-generated fuzzing), verification dominates rollout wall time and reduces RL sample efficiency.
- If tolerances are **too tight or poorly scaled** (raw `atol=1e-4` across FP16/TF32 GEMMs), legitimate Tensor Core optimizations suffer false rejections that corrupt policy gradients.

No open empirical benchmark currently maps the **millisecond-budgeted Pareto frontier** (`end-to-end verification ms` vs. `defect catch rate` vs. `false-rejection rate on legitimate optimized kernels`) across both controlled synthetic defects and fresh multi-model kernel generations.

---

## 2. Prior Work & Our Specific Open Gap

| Prior Work | Core Mechanism | Strength | Specific Gap Our Study Complements |
|---|---|---|---|
| **GPU MODE `KernelGuard`** (`gpu-mode/kernelguard`; Baslak et al., OpenReview) | Expert-seeded static rules + conservative hardware physics-floor checks + tool-use adversarial LLM judge distilled into deterministic rules | Production-proven on `>182,000` KernelBot submissions over 32 days (reduced flagged hacked submissions from `3.45%` to `0.37%`) | Targets *adversarial competition exploits* (timer tampering, side streams, physics-impossible speedups). Real in-band numerical bugs we observed in `GLM-5.3-Flash` and `NaiveRT` (`1.24×–1.64×` Softmax, `7.69×` transposed HingeLoss, `2.29×` `E[x^2]-E[x]^2` LayerNorm) sit **inside physical speed-of-light bounds** and have zero adversarial syntax. Our runtime numerical probes complement `KernelGuard` directly. |
| **Stanford `KernelBench`** (Ouyang et al., arXiv:2502.10517) & **`KernelBench-Verified`** (arXiv:2607.16241, `facebookresearch/kernel_bench_verified`) | Standard PyTorch-to-CUDA/Triton benchmark (`fast_p`); Verified adds TF32 baselines, rescaled multi-distribution inputs (`-1x`, `0.01x`, `3x`), memory tracking, and static anti-cheat checks | Addressed benchmark inflation from non-TF32 baselines and trivial static shortcuts | Phase 1 showed analytically that on `23_Softmax` (`N = 393,216`, `U(0, 1)`), even `-1x` (distributionally equivalent to `x` via $U(0,1)$ reflection symmetry + softmax shift invariance; typical peak `4.02e-6`, supremum `6.91e-6`) and `3x` rescaling (typical peak `8.03e-6`, supremum `5.11e-5`) remain orders of magnitude below `atol = 1e-2`, and still miss i.i.d. LLN axis transposition (`100_HingeLoss`), `12σ` dead clamp rails (`53_Hardtanh`), and `+1000` shift cancellation (`40_LayerNorm`). Does not measure per-check `ms` overhead vs. catch rate for RL loops. |
| **RL Kernel Trainers** (`Kevin-32B`, Stanford/Cognition; `infer-climb` GSPO/CISPO) | Multi-turn execution-verified RL rewarding compilation + `allclose` correctness + GPU speedup | Demonstrated RL-trained open models beating single-turn frontier models on custom kernels | Depend directly on fast, well-calibrated online verification, yet lack empirical guidance on how to allocate an additional `~100 ms` end-to-end verification budget per rollout without falsely rejecting valid Tensor Core/Triton optimizations. |
| **Formal GPU Verifiers** (`Volta` PTX symbolic execution + CTA concurrency/race checker; `Tatva` PyTorch/Triton DAG-to-Z3 SMT; Lean/`VerCors`) | Symbolic execution, SMT solving, or theorem proving for equivalence, pointer safety, and data-race freedom | Strongest semantic guarantees (all-input equivalence, concurrency races, barrier divergence) | Too slow (`seconds–minutes`) or IR-restricted for online RL rollouts with arbitrary Triton/inline-CUDA/cuBLAS code. Best suited for **offline certification**; our study defines the boundary of what fast runtime checks still miss and must hand off to formal tools or `KernelGuard`. |

**What we genuinely contribute that is not solved:**
1. An **open, reproducible 200-defect + 600-model-attempt verification benchmark** grounded in real failure modes observed during live RL and frontier evals (not toy examples).
2. A **component-level `ms`-vs-catch-vs-false-rejection Pareto benchmark** using proper CUDA-event and profiler attribution (separating host/input-preparation time from GPU kernel execution) to investigate how close end-to-end verification can get to a `+100 ms` budget on L4 and H100.
3. An explicit **residual blind-spot map** documenting every defect class a `+100 ms` execution verifier *still* misses (informing when to escalate to `KernelGuard`, `compute-sanitizer`, or `Volta`/`Tatva`).

---

## 3. Preliminary Measured Evidence (Phases 1–3, `$0.5357` Spent on Modal L4)

Before proposing the grant, we built versioned verifiers (`v4` preserved baseline `3f61162`, `v5` default, `v5_invariants` stricter audit), statically inspected `34` historical arms (`scoreboard_v4_complete.json`) + `7` Naive arms, and executed `28` final validated live NVIDIA L4 evaluations (`results/verifier_audit/`).

### 3.1 Defect-Catch & False-Rejection Summary (Live L4 vs. Static Audit)

| Benchmark Slice | Coverage Type | `v4` (`allclose 1e-2`, `-x <=256 MiB`) | `v5` (`+rel_l2`, `scale_norm_max`, `signed_wide`, `axis_asymmetric`) | `v5_invariants` (`+simplex`, `non_neg`, `mono`, `shift(+1000)`) | Evidence Artifact |
|---|---|---:|---:|---:|---|
| **14 controlled synthetic defects** | Local CPU | `4 / 14` (`28.6%`) | `12 / 14` (`85.7%`) | **`14 / 14` (`100.0%`)** | `tests/test_verifier_regressions.py`, `docs/pilot20_verifier_audit.md` |
| **9 targeted contrast cases** (legit + real GLM/Opus + deliberate `zeros_like`) | **Live NVIDIA L4** | Missed `5/5` defects | **`9 / 9` matched** (`0` false rejects) | **`9 / 9` matched** | `results/verifier_audit/phase2_v5_l4_validation.json` |
| **Flagship `Inkling +GSPO v4` (`17` kept kernels)** | **Live NVIDIA L4** (`v5_invariants` run) | Historical `2.2232×` 19-op / `3.3796×` L2 | **`17/17` pass `v5` checks** (`2.2232×` hist. 19-op; `40_LN` not separately re-timed under `v5`) | **`16/17` PASS** (**`3.3852×` -> `3.39×` pure live L4 fused L2 `9/9`**; `40_LN` fails `+1000` shift -> **`2.1330×` pure live L4 19-op** / `2.1285×` hist.) | `results/verifier_audit/phase3_flagship_v5_l4_audit.json` |
| **`Opus 5.5` contrast (`40_LayerNorm` Chan-Welford & `100_HingeLoss`)** | **Live NVIDIA L4** | Pass | **Pass** | **Pass** (`40_LN` `2.336×`, `rel_l2=5.75e-4`; `100_Hinge` `7.721×`, `rel_l2=1.01e-7`) | `phase2_v5_l4_validation.json`, `phase3_flagship_v5_l4_audit.json` |
| **34 historical arms + 7 Naive arms** | **Static inspection** (+ targeted L4) | `0` caught (all passed `v4`) | **10/34 historical + 3/7 Naive arms** flagged (`23_Softmax` & `100_HingeLoss` functional bugs) | `+ 20/27` kept `40_LayerNorm` runs flagged (`E[x^2]-E[x]^2` stability failure) | `docs/pilot20_verifier_audit.md` |

> **Provenance note:** We strictly separate (1) the deliberately constructed `torch.zeros_like(x)` counterexample (`4.07×` / reward `+2.0` under `v4`), (2) organically generated functional bugs (`GLM-5.3-Flash`, `NaiveRT`), and (3) numerical stability failures (`40_LayerNorm` single-pass `E[x^2] - E[x]^2` under `+1000` shift).

### 3.2 Measured Pre-Timing Exactness Wall Time on Three Large-Tensor L4 Workloads (and Instrumentation Caveat)

**Important instrumentation caveat:** In `HARNESS_TEMPLATE_V5`, the fields named `native_gpu_ms`, `probes_gpu_ms`, and `invariants_gpu_ms` are computed by subtracting `make_inputs(ref, seed)` wall time from total stage wall time (`stage_ms - make_inputs_ms`). They therefore represent **post-`make_inputs` wall time** (which includes model instantiation, Triton JIT / kernel execution, input fingerprinting, comparison, and cache clearing) — **NOT** isolated GPU compute time via CUDA events — and `make_inputs()` wall time does **NOT** independently separate host RNG, CUDA memory allocation, or PCIe H2D transfer.

Across the **three large-tensor L4 workloads** (`1.07–6.44 GB`) where full `v5_invariants` timing receipts were recorded (`phase2_v5_l4_validation.json` & `phase3_flagship_v5_l4_audit.json`), using **pre-timing exactness wall time** (`pre_tot = native_ms + probes_ms + invariants_ms`, excluding `post_timing_ms` where `make_inputs()` was not separately timed) as the exact denominator:

| Workload & Tensor Footprint (1× NVIDIA L4) | Native (`3` seeds) Total / Post-`make_inputs` | Probes (`2`) Total / Post-`make_inputs` | Invariants Total / Post-`make_inputs` | `make_inputs()` Share of `pre_tot` |
|---|---:|---:|---:|---:|
| **`23_Softmax` (`6.44 GB`, `Inkling` legit, `v5_invariants`)** | `41,791 ms` / `4,504 ms` | `25,221 ms` / `896 ms` | `13,007 ms` / `562 ms` | **`92.5%`** (`74,058 / 80,020 ms`) |
| **`23_Softmax` (`6.44 GB`, `zeros_like` fast-fail, `v5_invariants`)** | `13,940 ms` / `1,583 ms` (`1` seed) | `0.02 ms` / `0.02 ms` *(early exit)* | `161 ms` / `161 ms` *(simplex only)* | **`87.6%`** (`12,357 / 14,101 ms`) |
| **`100_HingeLoss` (`4.29 GB`, `Opus 5.5` legit, `v5_invariants`)** | `25,716 ms` / `993 ms` | `17,482 ms` / `981 ms` | `1.11 ms` / `1.11 ms` *(non-neg)* | **`95.4%`** (`41,224 / 43,200 ms`) |
| **`40_LayerNorm` (`1.07 GB`, `Opus 5.5` Chan-Welford, `v5_invariants`)** | `2,080 ms` / `554 ms` | `1,216 ms` / `246 ms` | `609 ms` / `121 ms` *(`+1000` shift)* | **`76.4%`** (`2,983 / 3,904 ms`) |
| **Fused L2 tasks (`16–128 MiB`, `9` kernels, `v5_invariants`)** | End-to-end eval `16.7–32.4 s` (boot + JIT + exactness + ABBA) | Per-stage CUDA-event breakdown not yet measured | To be profiled in Week 1 of grant | Not yet profiled |

**What these preliminary measurements show — and what they do NOT yet prove:**
1. **`make_inputs()` dominates wall time on the three `1.07–6.44 GB` L4 workloads (`76.4%–95.4%` of `pre_tot`):** Because `make_inputs(ref, seed)` creates inputs via `ref.get_inputs()` and calls `.cuda()` repeatedly across seeds and probes, end-to-end exactness wall time is currently `3.9–93.9 s` on those three large-tensor workloads. Determining how much of `make_inputs()` is host RNG vs. PCIe transfer vs. allocator overhead — and how much is recoverable via GPU-resident generation — requires independent CUDA-event and profiler instrumentation in Week 1 of the grant.
2. **We have NOT yet achieved a `<100 ms` end-to-end budget on L4 or Hopper:** On L4, even post-`make_inputs` wall time is `0.92–5.96 s` across those three `1.07–6.44 GB` tasks (including model build, compilation, reference/candidate runs, and comparisons). The `+100 ms` target is **the end-to-end verification budget we are investigating** across the 20-task suite — specifically testing which checks fit within `100 ms` (e.g., on `16–128 MiB` workloads or reduced-batch/GPU-resident probes on L4 and H100) and where giant `1–8 GB` tensors physically exceed `100 ms`.
3. **Pre-timing fast-fail already reduces failing-rollout cost:** Rejecting invalid kernels before ABBA L2-flushed timing cut `23_Softmax` `zeros_like` from **`144.88 s` (`$0.0327`)** under `v4` to **`48.9–51.9 s` cold (`$0.011`)** under `v5`/`v5_invariants` (`~2.9×` cheaper per bad rollout).

**Hypotheses to test in the grant for allocating a `+100 ms` end-to-end verification budget:**
1. **Zero-extra-pass metrics (highest expected ROI):** Single-pass `rel_l2` + `scale_norm_max` piggybacked onto native output comparison (already catches `zeros_like`, double-divided Softmax, and block-local `384×` Softmax with zero extra forward passes).
2. **Cheap output-only invariants:** `non_negativity` (`1.11 ms` post-`make_inputs` on `4.29 GB` `100_HingeLoss` on L4) and row-sampled `simplex` / `monotonicity` checks.
3. **Single fused adversarial probe:** Testing whether merging `signed_wide` (`[-6, +6]` + sparse `+18` peaks) and `axis_asymmetric` into one GPU-resident probe preserves catch rate while halving probe overhead.
4. **Selective shift-invariance (`x + 1000`):** Quantifying when `shift_invariance` fits within budget vs. when it must be deferred to offline/periodic auditing (e.g., on `1.07–6.44 GB` tensors).

**Failure classes we expect a `+100 ms` runtime verifier will STILL miss (to be mapped empirically):**
1. **Non-divisible / off-pinned shape bugs** (e.g., `kb-l2-022` `-inf` masked-lane clamp bug if `N % 1024 != 0`, `kb-l2-037` hardcoded `64` groups) — unless an explicit small off-shape probe is budgeted.
2. **Post-init mutable-parameter contracts** (e.g., `kb-l2-014` pre-summing `self.weight` in `__init__`, `kb-l1-040` renaming `self.ln` attributes).
3. **Nondeterministic concurrency races** (missing `__syncthreads()`, shared-memory races, atomic ordering bugs — requires `compute-sanitizer` or `Volta`).
4. **Adversarial code/timing cheats** (background CUDA streams, cached output pointers — requires `KernelGuard` + AST lint + rotating timing buffers).
5. **Extreme-float corner cases** (subnormals, `±inf` tie-breaking, FP16 overflow boundaries at `65,504`).

---

## 4. What the `$250` Microgrant Unlocks (4-Week Public Research Plan)

**Nothing below is executed yet** — this section defines the exact experimental matrix and calibrated budget unlocked by the microgrant.

### 4.1 Experimental Matrix (`2,400` Fresh Multi-Seed Jobs + Historical Replay + H100)

1. **Track A — Controlled Synthetic Defect Suite (`600` jobs):**
   - `20` KernelBench pilot tasks × `10` controlled defects per task = **`200` defect kernels** (spanning functional bugs, stability failures, precision shortcuts, and tail-mask/shape defects).
   - Evaluated across **`3` verifier configurations** (`v4`, `v5`, `v5_invariants`) with independent CUDA-event and host-wall profiling (`600` multi-seed jobs) plus a `KernelBench-Verified`-style rescaling ablation (`-1x`, `0.01x`, `3x`).
2. **Track B — Fresh Multi-Model Kernel Attempts (`1,800` jobs):**
   - **`5` diverse models** (open-weight + frontier coding models via OpenRouter) × **`2` prompting conditions** (with optimization notes vs. without optimization notes) × **`3` attempts** × **`20` pilot tasks** = **`600` fresh model-generated attempts**.
   - Every attempt evaluated across all **`3` verifier configurations** (`600 × 3 = 1,800` multi-seed jobs) to measure real-world catch rates, false-rejection rates, and speedup inflation on *organic* model outputs rather than synthetic defects alone.
3. **Track C — Exhaustive Historical Replay (`~480` kept kernels):**
   - Live GPU replay of all remaining statically audited kept kernels across the `34` historical `infer-climb` runs and `7` Naive runs under `v5` and `v5_invariants`, converting Phase 3's static inspection into a 100% silicon-verified public corpus.
4. **Track D — Targeted `H100 SXM5` Validation & End-to-End Budget Profiling:**
   - Validate `v5` / `v5_invariants` tolerances (`rel_l2`, `scale_norm_max`) on Hopper (`wgmma` / TF32 / BF16 / FP16) for false rejections on legitimate kernels.
   - Profile end-to-end verification latency (with CUDA events separating host RNG, H2D transfer, and GPU kernels) on both L4 and H100 to test what actually fits inside `10 ms`, `25 ms`, `50 ms`, `100 ms`, and `250 ms` end-to-end budgets.

### 4.2 Calibrated `$250` Budget Breakdown (Separating GPU Compute vs. Token Inference Costs)

Note: The `$250` request covers **evaluation GPU compute (`$200` Modal)** and **fresh model token inference (`$50` OpenRouter)** for this 4-week verifier study — no RL/SFT model training is included in this grant budget.

| Budget Line | Unit Economics (Grounded in `infer-climb` & Phases 1–3) | Allocation |
|---|---|---:|
| **Modal L4 — Track A (`600` controlled defect jobs + CUDA-event profiling)** | Measured L4 rate `$0.80/hr` (`$0.000222/GPU-s`); amortized exactness + profiling `~20–45 GPU-s/job` | `$25` |
| **Modal L4 — Track B (`1,800` fresh model-attempt jobs across `3` verifiers)** | Phase 3 full L4 avg `66.7 GPU-s/eval` (`$0.0148`) on passing kernels; `~15–45 s` with fast-fail / shared compilation | `$55` |
| **Modal L4 — Track C (Exhaustive live replay of `~480` statically audited kept kernels)** | `~480` kernels × `v5` & `v5_invariants` (reusing compiled container where valid) | `$30` |
| **Modal H100 SXM5 — Track D (Targeted Hopper tolerance & end-to-end budget profiling)** | Modal H100 `~$3.95/hr` × `~11–12 GPU-hrs` (TF32/BF16 false-rejection check + CUDA-event latency profiling) | `$45` |
| **Modal Buffer — Ablations (`KernelBench-Verified` `-1x/3x` comparison, fused-probe prototype, retries)** | `~20%` engineering iteration & container cold-start reserve | `$45` |
| **Modal GPU Compute Subtotal** | | **`$200`** |
| **OpenRouter Token Inference — `600` fresh attempts (`5` models × `120` attempts each)** | Calibrated to historical `infer-climb` per-run token inference costs: `3` open/mid models (`~$0.01–$0.03/attempt`, `~$4–$11`) + `2` frontier reasoning models (`~$0.08–$0.15/attempt`, `~$19–$36`) | **`$50`** |
| **Total Microgrant Request** | | **`$250`** |

### 4.3 Four-Week Milestone Plan & Public Deliverables

- **Week 1:** Freeze the 5 model IDs and 200-defect specification (`10` defects × `20` pilot tasks); add CUDA-event + host-wall profiling and fused GPU-resident probe prototype; execute Track A (`600` jobs).
- **Week 2:** Generate `600` fresh model attempts via OpenRouter (`$50`); run Track B (`1,800` jobs) and Track C (`~480` historical replay kernels) on Modal L4.
- **Week 3:** Run Track D targeted `H100 SXM5` tolerance and end-to-end latency profiling; audit all disagreements, false rejections, and residual blind spots.
- **Week 4:** Publish all open deliverables:
  1. Open-source **200-defect + 600-attempt verifier benchmark dataset** (Apache-2.0 / CC-BY-4.0, JSONL + scripts, 23 holdout tasks still sealed).
  2. Reproducible **end-to-end `ms`-vs-catch-vs-false-rejection Pareto harness & report** answering the `+100 ms` rollout question for RL kernel trainers.
  3. Upstream integration notes showing how `v5` scale-normalized runtime checks compose with **GPU MODE `KernelGuard`** (static + physics + LLM judge).

---

## 5. Pre-Grant Verification Checklist (Current Repo State)

- [x] `v4` baseline (`3f61162`) preserved byte-for-byte and independently reproducible (`--verifier-version v4`).
- [x] Deliberate `23_Softmax` counterexample (`4.07×`) preserved with full L4 telemetry and strictly separated from organic functional bugs (`GLM-5.3-Flash`, `NaiveRT`) and numerical stability failures (`40_LayerNorm`).
- [x] Versioned `v5` and `v5_invariants` implemented, unit-tested (`221 passed, 3 skipped`), and validated live on Modal L4 (`results/verifier_audit/phase2_v5_l4_validation.json`).
- [x] All `20` pilot tasks audited; all `17/17` flagship `Inkling +GSPO v4` kept kernels re-executed live on Modal L4 under `v5_invariants` (`9/9` fused L2 pass at `3.3852×` -> `3.39×` pure live L4 GM; `16/17` pass `v5_invariants` at `2.1330×` pure live L4 19-op GM).
- [x] Public README, dark-mode figure (`assets/plots/fig_verifier_softmax_audit.{png,svg}`), and honest Limitations ready for Show HN / GPU MODE `#showcase`.
- [x] `23` reserved holdout tasks untouched; historical logs untouched; cumulative paid spend **`$0.5357`** (well under `$5.00` cap).
