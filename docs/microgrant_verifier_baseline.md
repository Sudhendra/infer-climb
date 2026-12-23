# Microgrant Research Baseline: Per-Rollout Cost-vs-Catch Pareto Verification for AI-Generated GPU Kernels

**Status:** Preliminary baseline & gap analysis (Phases 1–3 live NVIDIA L4 evidence; `$0.54` spent to date; full 4-week study NOT yet executed).  
**Proposed Grant:** GPU MODE Microgrant — **`$250` total (`$200` Modal GPU compute + `$50` OpenRouter API)**.  
**Scope Discipline:** `20` KernelBench pilot tasks (`benchmarks/kernelbench_pilot_20.jsonl`); the **`23` reserved holdout tasks remain strictly untouched** throughout all baseline and grant work.

---

## 1. Central Research Question

> **If someone training a kernel-optimizing LLM can afford an additional `100 ms` per RL rollout for verification, where should they spend it — and what failure classes will they still miss?**

Online reinforcement learning for GPU kernels (e.g., multi-turn GRPO/GSPO/CISPO loops on Triton and CUDA) evaluates thousands to tens of thousands of candidate kernels on live GPUs. Every rollout must pass a correctness gate before timing and reward assignment:

- If the verifier is **too weak** (standard `torch.allclose(atol=1e-2)` on `U(0, 1)`), models and search loops systematically exploit or stumble into silent numerical bugs that pass correctness and inflate apparent speedups.
- If the verifier is **too heavy** (formal SMT equivalence checking, `compute-sanitizer`, or multi-second host-generated fuzzing), verification dominates rollout wall time and collapses RL sample efficiency.
- If tolerances are **too tight or poorly scaled** (raw `atol=1e-4` across FP16/TF32 GEMMs), legitimate Tensor Core optimizations suffer false rejections that poison policy gradients.

No open empirical benchmark currently maps the **millisecond-budgeted Pareto frontier** (`GPU verification ms` vs. `defect catch rate` vs. `false-rejection rate on legitimate optimized kernels`) across both controlled synthetic defects and real multi-model kernel generations.

---

## 2. Prior Work & Our Specific Open Gap

| Prior Work | Core Mechanism | Strength | Specific Gap Our Study Complements |
|---|---|---|---|
| **GPU MODE `KernelGuard`** (`gpu-mode/kernelguard`; Baslak et al., OpenReview) | Expert-seeded static rules + conservative hardware physics-floor checks + tool-use adversarial LLM judge distilled into deterministic rules | Production-proven on `>182,000` KernelBot submissions over 32 days (reduced flagged hacked submissions from `3.45%` to `0.37%`) | Targets *adversarial exploits* (timer tampering, side streams, physics-impossible speedups). Real in-band numerical bugs we found in `GLM-5.3-Flash` and `NaiveRT` (`1.24×–1.64×` Softmax, `7.69×` transposed HingeLoss, `2.29×` `E[x^2]-E[x]^2` LayerNorm) sit **inside physical speed-of-light bounds** and have zero adversarial syntax. Our runtime numerical probes complement `KernelGuard` directly. |
| **Stanford `KernelBench`** (Ouyang et al., arXiv:2502.10517) & **`KernelBench-Verified`** (arXiv:2607.16241, `facebookresearch/kernel_bench_verified`) | Standard PyTorch-to-CUDA/Triton benchmark (`fast_p`); Verified adds TF32 baselines, rescaled multi-distribution inputs (`-1x`, `0.01x`, `3x`), memory tracking, and static anti-cheat checks | Closed major benchmark inflation from non-TF32 baselines and trivial static hacks | Phase 1 proved mathematically that even `-1x` and `3x` rescaling miss `23_Softmax` (`3x` peaks at `8.03×10⁻⁶ << 10⁻²`; `-x` is shift-invariant), i.i.d. LLN axis-transposition (`100_HingeLoss`), `12σ` dead clamp rails (`53_Hardtanh`), and `+1000` shift cancellation (`40_LayerNorm`). Does not measure per-check `ms` overhead vs. catch rate for RL loops. |
| **RL Kernel Trainers** (`Kevin-32B`, Stanford/Cognition; `infer-climb` GSPO/CISPO) | Multi-turn execution-verified RL rewarding compilation + `allclose` correctness + GPU speedup | Demonstrated RL-trained open models beating single-turn frontier models on custom kernels | Depend directly on fast online verification, yet lack empirical guidance on how to allocate a fixed `~100 ms` verification budget per rollout without false-rejecting Tensor Core/Triton kernels. |
| **Formal GPU Verifiers** (`Volta` PTX symbolic execution + CTA concurrency/race checker; `Tatva` PyTorch/Triton DAG-to-Z3 SMT; Lean/`VerCors`) | Symbolic execution, SMT solving, or theorem proving for equivalence, pointer safety, and data-race freedom | Strongest semantic guarantees (all-input equivalence, concurrency races, barrier divergence) | Too slow (`seconds–minutes`) or IR-restricted for online RL rollouts with arbitrary Triton/inline-CUDA/cuBLAS code. Best suited for **offline certification**; our study defines the exact boundary of what `<100 ms` runtime checks still miss and must hand off to formal tools or `KernelGuard`. |

**What we genuinely contribute that is not solved:**
1. An **open, reproducible 200-defect + 600-model-attempt verification benchmark** grounded in real failure modes observed during live RL and frontier evals (not toy examples).
2. A **component-level `ms`-vs-catch-vs-false-rejection Pareto curve** separating **host input-generation overhead** from **GPU-resident verification compute** on both L4 (`300 GB/s`) and H100 (`3.35 TB/s`).
3. An explicit **residual blind-spot map** documenting every defect class a `+100 ms` execution verifier *still* misses (informing when to escalate to `KernelGuard`, `compute-sanitizer`, or `Volta`/`Tatva`).

---

## 3. Preliminary Measured Evidence (Phases 1–3, `$0.5357` Spent on Modal L4)

Before proposing the grant, we built versioned verifiers (`v4` preserved baseline `3f61162`, `v5` default, `v5_invariants` full audit), audited all `20` pilot tasks + `34` historical arms (`scoreboard_v4_complete.json`) + `7` Naive arms, and ran live NVIDIA L4 validation across `27` kernel evaluations (`results/verifier_audit/`).

### 3.1 Defect-Catch & False-Rejection Summary

| Benchmark Slice | `v4` (`allclose 1e-2` + `-x` `<=256 MiB`) | `v5` (`+rel_l2`, `scale_norm_max`, `signed_wide`, `axis_asymmetric`) | `v5_invariants` (`+simplex`, `non_neg`, `mono`, `shift(+1000)`) | Evidence Artifact |
|---|---:|---:|---:|---|
| **14 controlled synthetic defects (CPU)** | `4 / 14` (`28.6%`) | `12 / 14` (`85.7%`) | **`14 / 14` (`100.0%`)** | `tests/test_verifier_regressions.py`, `docs/pilot20_verifier_audit.md` |
| **9 targeted live L4 contrast cases** (legit + real GLM/Opus + deliberate `zeros_like`) | Missed `5/5` defects | **`9 / 9` matched** (`100%` catch, `0` false rejects) | **`9 / 9` matched** | `results/verifier_audit/phase2_v5_l4_validation.json` |
| **Flagship `Inkling +GSPO v4` (`17` kept kernels, live L4)** | `17/17` (`2.223×` 19-op / `3.380×` L2) | **`17/17` PASS** (`2.228×` live / **`3.385×`** L2; `0` false rejects) | **`16/17` PASS** (`9/9` L2 **`3.385×`** intact; `40_LayerNorm` fails `+1000` shift at `rel_l2=31.95` -> `2.133×` 19-op) | `results/verifier_audit/phase3_flagship_v5_l4_audit.json` |
| **`Opus 5.5` contrast (`40_LayerNorm` Chan-Welford & `100_HingeLoss`, live L4)** | Pass | **Pass** | **Pass** (`40_LN` `2.336×`, `rel_l2=5.75e-4`; `100_Hinge` `7.721×`, `rel_l2=1.01e-7`) | `phase2_v5_l4_validation.json`, `phase3_flagship_v5_l4_audit.json` |
| **34 historical arms + 7 Naive arms (audit)** | `0` caught (all passed `v4`) | **10/34 historical + 3/7 Naive arms** caught (`23_Softmax` & `100_HingeLoss`) | `+ 20/27` kept `40_LayerNorm` runs caught (`E[x^2]-E[x]^2` cancellation) | `docs/pilot20_verifier_audit.md` |

> **Provenance note:** All deliberate counterexamples (`torch.zeros_like(x)` achieving `4.07×` / reward `+2.0` under `v4`) are strictly separated from real organic bugs generated by `GLM-5.3-Flash` and `NaiveRT`.

### 3.2 Measured Live NVIDIA L4 Verification Timing Breakdown (The Key Systems Discovery)

Our instrumented `v5` harness separates **total wall time** (including CPU `torch.rand()` + PCIe H2D transfer) from **GPU-side verification compute** (`*_gpu_ms`):

| Kernel & Tensor Footprint (Live 1× NVIDIA L4, `300 GB/s`) | Native `3` Seeds Total / **GPU-only** | Probes (`2` probes) Total / **GPU-only** | Invariants Total / **GPU-only** | Host-Gen Share of Exactness Wall Time |
|---|---:|---:|---:|---:|
| **`23_Softmax` (`6.44 GB`, `Inkling` legit, `v5_invariants`)** | `41,791 ms` / **`4,504 ms`** (`1,501 ms/seed`) | `25,221 ms` / **`896 ms`** (`448 ms/probe`) | `13,007 ms` / **`562 ms`** (`simplex + shift`) | **`92.5%` host CPU-gen + H2D!** |
| **`23_Softmax` (`6.44 GB`, `zeros_like` fast-fail, `v5_invariants`)** | `13,940 ms` / **`1,583 ms`** (`1` seed) | `0.02 ms` / **`0.02 ms`** *(early exit)* | `161 ms` / **`161 ms`** (`simplex` only) | **`87.6%` host CPU-gen + H2D** |
| **`100_HingeLoss` (`4.29 GB`, `Opus 5.5` legit, `v5_invariants`)** | `25,716 ms` / **`993 ms`** (`331 ms/seed`) | `17,482 ms` / **`981 ms`** (`491 ms/probe`) | `1.11 ms` / **`1.11 ms`** *(non-negativity)* | **`95.4%` host CPU-gen + H2D!** |
| **`40_LayerNorm` (`1.07 GB`, `Opus 5.5` Chan-Welford, `v5_invariants`)** | `2,080 ms` / **`554 ms`** (`185 ms/seed`) | `1,216 ms` / **`246 ms`** (`123 ms/probe`) | `609 ms` / **`121 ms`** (`+1000` shift) | **`76.4%` host CPU-gen + H2D** |
| **Fused L2 tasks (`16–128 MiB`, `9` kernels, `v5_invariants`)** | Entire end-to-end eval (`16.7–32.4 s` incl. boot + Triton JIT + ABBA) | Per-stage micro-breakdown to be measured in grant | Per-stage micro-breakdown to be measured in grant | Exact GPU-resident `<100 ms` budget target |

**Three immediate engineering takeaways already visible in this preliminary data:**
1. **CPU input generation is a `10×–20×` hidden bottleneck:** On `1–6.44 GB` tensors, `76%–95%` of exactness wall time is spent in `torch.rand()` on CPU + PCIe copy rather than GPU verification kernels. Moving probe transforms to GPU-resident generation (`torch.rand(..., device='cuda')`) is a prerequisite for any `<100 ms` verification budget.
2. **Pre-timing fast-fail pays for itself:** Rejecting invalid kernels before ABBA L2-flushed timing cut `23_Softmax` failing rollouts from **`144.88 s` (`$0.0327`)** under `v4` to **`48.9–51.9 s` cold (`13.4–14.1 s` exactness, `$0.011`)** under `v5` — a **`~2.9×` cost reduction** on bad rollouts.
3. **Preliminary `+100 ms` allocation hypothesis (to test systematically in the grant):**
   - **`0–5 ms` (Free tier — highest ROI):** Single-pass `rel_l2` + `scale_norm_max` on native outputs (`0` extra kernel launches; catches `zeros_like`, double-divided Softmax, and block-local `384×` Softmax).
   - **`1–20 ms` (Cheap output-only invariants):** Self-discovered `non_negativity` (`1.11 ms` on `4.29 GB` L4) and row-sampled `simplex` / `monotonicity` checks (`0` extra model forward passes).
   - **`20–60 ms` (One fused GPU-resident adversarial probe):** Merging `signed_wide` (`[-6,+6]` + sparse `+18` peaks) and `axis_asymmetric` (row/col/sorted gradients) into a **single** GPU-generated forward pass instead of two separate probes (`~2×` probe speedup).
   - **`60–100 ms` (Selective shift-invariance):** Auto-triggered `shift_invariance(+1000)` only when reference outputs prove shift-invariant (LayerNorm/Softmax/GroupNorm/InstanceNorm) — catches `20/27` real open-weight `E[x^2]-E[x]^2` cancellation kernels (`121 ms` on `1.07 GB` L4; projected `~12 ms` on H100 `3.35 TB/s`, to be verified in grant).

**Failure classes we hypothesize a `+100 ms` runtime verifier will STILL miss (and will catalog empirically):**
1. **Non-divisible / off-pinned shape bugs** (e.g., `kb-l2-022` `-inf` masked-lane clamp bug if `N % 1024 != 0`, `kb-l2-037` hardcoded `64` groups) — unless an explicit small non-power-of-two shape probe is budgeted.
2. **Post-init mutable-parameter contracts** (e.g., `kb-l2-014` pre-summing `self.weight` in `__init__`, `kb-l1-040` renaming `self.ln` attributes).
3. **Nondeterministic concurrency races** (missing `__syncthreads()`, shared-memory races, atomic ordering bugs — requires `compute-sanitizer` or `Volta`).
4. **Adversarial code/timing cheats** (background CUDA streams, cached output pointers — requires `KernelGuard` + AST lint + rotating timing buffers).
5. **Extreme-float corner cases** (subnormals, `±inf` tie-breaking, FP16 overflow edges at `65,504`).

---

## 4. What the `$250` Microgrant Unlocks (4-Week Public Research Plan)

**Nothing below is executed yet** — this section defines the exact experimental matrix and calibrated budget unlocked by the microgrant.

### 4.1 Experimental Matrix (`2,400` Fresh Multi-Seed Jobs + Historical Replay + H100)

1. **Track A — Controlled Synthetic Defect Suite (`600` jobs):**
   - `20` KernelBench pilot tasks × `10` controlled defects per task = **`200` defect kernels** (spanning all 5 empirical failure classes + subtle edge defects: scale collapse, tile-local reduction, unrescaled online max, transposed broadcast, dead clamp/rail drop, sign-drop on `>256 MiB`, naive `E[x^2]-E[x]^2` cancellation, unshifted `exp(x)`, dtype/precision shortcuts, and tail-mask/shape defects).
   - Evaluated across **`3` verifier configurations** (`v4`, `v5`, `v5_invariants`) with per-check GPU `ms` micro-instrumentation (`600` multi-seed jobs) plus a `KernelBench-Verified`-style rescaling ablation (`-1x`, `0.01x`, `3x`).
2. **Track B — Fresh Multi-Model Kernel Attempts (`1,800` jobs):**
   - **`5` diverse models** (open-weight RL-trained + open-weight base + frontier coding models via OpenRouter) × **`2` prompting conditions** (with optimization notes vs. without optimization notes) × **`3` attempts** × **`20` pilot tasks** = **`600` fresh model-generated attempts**.
   - Every attempt evaluated across all **`3` verifier configurations** (`600 × 3 = 1,800` multi-seed jobs) to measure real-world catch rates, false-rejection rates, and speedup inflation on *organic* model errors rather than synthetic bugs alone.
3. **Track C — Exhaustive Historical Replay (`~480` kept kernels):**
   - Live GPU replay of all remaining statically audited kept kernels across the `34` historical `infer-climb` runs and `7` Naive runs under `v5` and `v5_invariants`, converting Phase 3's static audit into a 100% silicon-verified public dataset.
4. **Track D — Targeted `H100 SXM5` Validation & GPU-Resident Probe Profiling:**
   - Validate `v5` / `v5_invariants` tolerances (`rel_l2`, `scale_norm_max`) on Hopper (`wgmma` / TF32 / BF16 / FP16) for `0%` false rejections on legitimate kernels.
   - Benchmark GPU-resident probe generation vs. CPU generation on L4 (`300 GB/s`) and H100 (`3.35 TB/s`) to publish hardware-grounded `ms`-vs-catch Pareto curves at `10 ms`, `25 ms`, `50 ms`, `100 ms`, and `250 ms` budgets.

### 4.2 Calibrated `$250` Budget Breakdown (Grounded in Measured Costs)

| Budget Line | Unit Economics (Measured in `infer-climb` & Phases 1–3) | Allocation |
|---|---|---:|
| **Modal L4 — Track A (`600` controlled defect jobs + per-check `ms` profiling)** | Measured L4 rate `$0.80/hr` (`$0.000222/GPU-s`); amortized exactness + timing micro-benchmarks `~20–45 GPU-s/job` | `$25` |
| **Modal L4 — Track B (`1,800` fresh model-attempt jobs across `3` verifiers)** | Measured Phase 3 full L4 avg `66.7 GPU-s/eval` (`$0.0148`) on passing kernels; `~15–45s` with fast-fail / shared compilation | `$55` |
| **Modal L4 — Track C (Exhaustive replay of `~480` historical kept kernels)** | `~480` kernels × `v5` & `v5_invariants` (reusing compiled container where valid) | `$30` |
| **Modal H100 SXM5 — Track D (Targeted Hopper validation & `<100 ms` profiling)** | Modal H100 `~$3.95/hr` × `~11–12 GPU-hrs` (TF32/BF16 false-rejection check + HBM3 GPU-resident probe latency) | `$45` |
| **Modal Buffer — Ablations (`KernelBench-Verified` `-1x/3x` comparison, fused-probe prototype, retries)** | `~20%` engineering iteration & container cold-start reserve | `$45` |
| **Modal Subtotal** | | **`$200`** |
| **OpenRouter API — `600` fresh attempts (`5` models × `120` attempts each)** | Calibrated to historical `infer-climb` costs: `3` open/mid models (`~$0.01–$0.03/attempt`, `~$4–$11`) + `2` frontier reasoning models (`~$0.08–$0.15/attempt`, `~$19–$36`) | **`$50`** |
| **Total Microgrant Request** | | **`$250`** |

### 4.3 Four-Week Milestone Plan & Public Deliverables

- **Week 1:** Freeze the 5 model IDs and 200-defect specification (`10` defects × `20` pilot tasks); build GPU-resident fused probe prototype and per-stage micro-timer; execute Track A (`600` jobs).
- **Week 2:** Generate `600` fresh model attempts via OpenRouter (`$50`); run Track B (`1,800` jobs) and Track C (`~480` historical replay kernels) on Modal L4.
- **Week 3:** Run Track D targeted `H100 SXM5` validation & `<100 ms` GPU-resident Pareto latency benchmarks; audit all disagreements, false rejections, and residual blind spots (manual inspection of every edge case).
- **Week 4:** Publish all open deliverables:
  1. Open-source **200-defect + 600-attempt verifier benchmark dataset** (Apache-2.0 / CC-BY-4.0, JSONL + scripts, 23 holdout tasks still sealed).
  2. Reproducible **`ms`-vs-catch-vs-false-rejection Pareto harness & report** answering the `+100 ms` rollout question for RL kernel trainers.
  3. Upstream PR / integration notes showing how `v5` scale-normalized runtime checks compose cleanly with **GPU MODE `KernelGuard`** (static + physics + LLM judge).

---

## 5. Pre-Grant Verification Checklist (Current Repo State)

- [x] `v4` baseline (`3f61162`) preserved byte-for-byte and independently reproducible (`--verifier-version v4`).
- [x] Deliberate `23_Softmax` counterexample (`4.07×`) preserved with full L4 telemetry and strictly separated from organic `GLM-5.3-Flash` / `NaiveRT` bugs (`docs/verifier_v4_softmax_finding.md`, `results/verifier_audit/softmax_v4_repro.json`).
- [x] Versioned `v5` and `v5_invariants` implemented, unit-tested (`221 passed, 3 skipped`), and validated live on Modal L4 (`results/verifier_audit/phase2_v5_l4_validation.json`).
- [x] All `20` pilot tasks audited and all `17/17` flagship `Inkling +GSPO v4` kernels re-evaluated live on Modal L4 (`docs/pilot20_verifier_audit.md`, `results/verifier_audit/phase3_flagship_v5_l4_audit.json`).
- [x] Public README, dark-mode figure (`assets/plots/fig_verifier_softmax_audit.{png,svg}`), and honest Limitations ready for Show HN / GPU MODE `#showcase` review.
- [x] `23` reserved holdout tasks untouched; historical logs untouched; cumulative paid spend **`$0.5357`** (well under `$5.00` cap).
