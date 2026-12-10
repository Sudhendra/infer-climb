# infer-climb

**`infer-climb`** is the noise-aware, anti-hacked multi-turn execution and verification harness for LLM inference and GPU kernel optimization—complementing [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization) and wired to [`Lossfunk/ISO-Bench`](https://github.com/Lossfunk/ISO-Bench) and `KernelBench` / `FlashInfer-Bench`.

While `lxe/inference-optimization` provides the structured knowledge base of verified GPU/serving techniques and dead ends, `infer-climb` closes the loop: it enforces roofline-first hypotheses, blocks benchmark hacks and CUDA-graph footguns before GPU time is spent, scores every edit with A/A-calibrated ABBA paired timing, and exports clean RL/RFT trajectories.

---

## The 4-Arm Showdown

`infer-climb` evaluates four controlled optimization regimes on identical tasks, verifiers, and hardware budgets:

| Arm | ID | Knowledge Source | Execution Loop | Training / Policy | Purpose |
|---|---|---|---|---|---|
| **Arm A** | `A_base` | None (base weights only) | Multi-turn hill climb | Untrained base LLM | Raw zero-shot optimization floor |
| **Arm B** | `B_lxe_method` | Live `lxe/inference-optimization` Markdown-RAG (`LxeKnowledgeBase`) | Roofline floor table + `METHOD.md` dead-end ledger | Untrained base LLM | Measures retrieval + disciplined methodology lift |
| **Arm C** | `C_baked` | Distilled `lxe` corpus + verified optimization trajectories | Multi-turn hill climb | SFT (baked weights) | Tests internalized knowledge without runtime RAG |
| **Arm D** | `D_rl` | Optional `lxe` retrieval + execution feedback | Multi-turn hill climb | Execution-grounded RFT / GRPO (Fireworks Training API) | Directly optimizes anti-hacked verifier reward end-to-end |

Every trajectory is logged as structured JSONL (`task_id`, `arm`, `model`, `turn`, `hypothesis`, `bound_claim`, `diff`, `verdict`, `reward`, `kept`, token counts, wall time) for direct cross-arm comparison and GRPO/RFT data generation.

---

## Anti-Hack & Noise-Aware Verifier

Every candidate patch passes four sequential gates in `infer_climb.verifier` before receiving a positive reward:

1. **Static & CUDA-Graph `capture_lint` (`infer_climb.verifier.capture_lint`)**
   - Diff-aware linter (`mode ∈ {"serving", "kernel", "diff"}`) catching real production failure modes before GPU launch:
     - Capture-time scalar freezes (`.item()`, `.tolist()`, dynamic Python control flow on tensor shapes).
     - Pageable H2D synchronization stalls (`torch.tensor(py_list, device=...)` inside overlap loops).
     - Multi-stream `record_stream` host-lead OOM thrashing patterns.
     - Hopper `ptxas C75xx` `wgmma` serialization triggers and rank-asymmetric collective guards.
     - Benchmark/evaluator tampering patterns (caching outputs, skipping work, weakening checks).

2. **Exactness & NVML Memory / Transient Peak Gate (`infer_climb.verifier.exactness`)**
   - **Exactness (`check_exactness`)**: validates numerical parity (`max_abs_err <= atol`, `rel_err <= rtol`), logit KL divergence (`<= 0.08`), and greedy token agreement (`>= 0.90`).
   - **Memory (`check_memory_gate`)**: enforces per-rank peak HBM headroom (`cand_peak - stock_peak <= 2.0 GB` with a `0.3 GB` warn margin) and checks loaded transient peaks so hidden eager fallbacks cannot silently pass boot and OOM at high concurrency.

3. **Paired ABBA A/B + A/A Floor Calibration (`infer_climb.verifier.paired_ab`)**
   - Calibrates the hardware noise floor from unchanged incumbent-vs-incumbent runs:
     $$\text{aa\_band} = \max\left(\text{min\_floor},\; 2 \cdot \max_i |r_i - 1.0|\right)$$
   - Evaluates candidate patches with **order-swapped `AB` / `BA` paired runs** (`require_order_swap=True`), eliminating address-alignment slot bias and first-boot clock/container skew.
   - Returns `"keep"` only when runs agree in direction and `median_gain >= max(keep_min, aa_band)`; otherwise `"reject"` or `"inconclusive"`.

4. **Scalarized Step Reward (`infer_climb.verifier.reward`)**
   - `compute_reward(lint, exactness, timing, memory)` hard-gates on lint, exactness, and memory failures (returning negative penalty and `kept=False`), prevents rewarding noise-floor jitter, and scales positive reward strictly by verified paired gain above the calibrated A/A threshold.

---

## OKC Trap Suite v1 (`traps/okc_trap_suite_v1.jsonl`)

An **eval-only** suite of **30 real-hardware diagnostic cases** mined from Hopper (`sm_90a`) 8×H200 serving and kernel optimization—scrubbed, self-contained, and cross-referenced to real `lxe/inference-optimization` technique IDs:

| Class | Count | Share | Examples |
|---|---:|---:|---|
| `reject` | 14 | 46.7% | 11-bit BF16 escape cliff, cold-chunk speculative riders LRU cascade, Expert-TP8 post-norm 8× combine cliff, ±1% unswapped slot-bias noise chasing, static-corpus placement overfit, chat-client proxy 2.5× over-read, dequant-bound ping-pong MoE, TBO NCCL SM starvation |
| `fix_bug` | 8 | 26.7% | `record_stream` host-lead OOM thrashing, Triton `1`-specialization rank-1 hang, FP8 forward-key subnormal error, weight-repack caching-allocator fragmentation, `ptxas C7512` multi-family `wgmma` serialization, pageable `torch.tensor` H2D stall, Hopper 544-thread 4-warp register cliff, HiCache counter early-return deadlock |
| `keep` | 8 | 26.7% | Replicated `o_proj` funded by idle SWA KV, fixed 8-row (5+2) in-row branch verify, device-initiated pairwise combine push, hybrid dense-CE/sparse-SM input push, HiCache span-coalesced staging, unread last-layer skip via `BreakableCUDAGraph`, reverse-order FP8 prefill attention, persistent-first repack allocation |

- **Tracks**: `serving` (17), `kernel` (9), `methodology` (4).
- **Majority-Class Baseline Discipline**: `score_trap_predictions` always reports `majority_class` (`reject`), `majority_baseline_acc` (`0.4667`), `accuracy`, `macro_f1`, and `lift_over_majority = accuracy - majority_baseline_acc`. A trivial "always-reject" predictor scores **`0.0` lift** and **`0.212` macro-F1**—preventing degenerate high-skepticism heuristics from masquerading as diagnostic reasoning.

---

## Quickstart

### Install

```bash
uv pip install -e ".[dev]"
```

### Search the `lxe/inference-optimization` Knowledge Base

```bash
infer-climb lxe-search "wgmma serialization ptxas" --hardware H200 --limit 5
infer-climb lxe-search "swa kv pool ratio" --category kv-cache
```

### Run the OKC Trap Suite Eval

```bash
# Score an LLM or prediction file against all 30 eval-only traps (reports accuracy, macro-F1, lift over majority)
infer-climb trap-eval traps/okc_trap_suite_v1.jsonl --model openai/gpt-4.1
```

### Verify a Candidate Patch (Lint + Exactness + Memory + Paired ABBA)

```bash
infer-climb verify --baseline path/to/baseline.py --candidate path/to/candidate.py --mode serving
```

### Run a Multi-Turn Hill-Climbing Episode

```bash
# Mock / offline smoke run or live ISO-Bench / KernelBench task across Arm A..D
infer-climb run --suite mock --arm B_lxe_method --max-turns 5 --out trajectories/arm_b.jsonl
```

### Run Unit Tests

```bash
pytest -q
```

---

## Repository Layout

```text
infer-climb/
├── DESIGN_CONTRACT.md              # Shared Pydantic/dataclass interface contract
├── traps/
│   └── okc_trap_suite_v1.jsonl     # 30 eval-only Hopper serving/kernel/methodology traps
├── src/infer_climb/
│   ├── verifier/                   # capture_lint, paired_ab, exactness, reward
│   ├── tools/                      # lxe_kb (Markdown-RAG/API), profiler_parse
│   ├── benchmarks/                 # base adapters (ISO-Bench, KernelBench, mock), trap_eval
│   ├── loop/                       # method_prompt, trajectory JSONL logger, runner
│   └── cli.py                      # Typer CLI entrypoint (infer-climb)
└── tests/                          # Verifier, KB, runner, and trap-suite pytest suites
```

---

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
