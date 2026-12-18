#!/usr/bin/env python3
"""Run Hybrid v2 (strict 3-GPU-eval parity) and Hybrid v3 (Flash Architect + Ultrafast Swarm)
for Naive-N0.5-Flash + NaiveRT Ultrafast on the infer-climb v4 KernelBench L4 pilot.

Zero-leakage, strict anti-hack v4 verifier:
- Exact same 20 held-out NVIDIA L4 tasks (benchmarks/kernelbench_pilot_20.jsonl)
- Exact same 6-gate anti-hack verifier (v4: AST/capture lint, input-tensor fingerprinting,
  strict shape + dtype parity, multi-seed + negative-input exactness, peak VRAM gate,
  4-block L2-flushed paired AB/BA timing with aa_band=0.005).
- General Ada sm_89 / Triton playbook contains ZERO task names, shapes, or benchmark-specific hints.

Modes:
  --mode strict (Track 1 — Hybrid v2, strictly 3 GPU evals/task, 16k parity):
    - Turn 1: Flash (SSE-capped at --reasoning-cap, default 8000 tok) -> Ultrafast materializer
      (reading head+tail of reasoning trace) + CPU HTML-unescape & Triton static lint (0 GPU calls)
      -> Official v4 GPU Eval #1.
    - Turn 2: Flash (SSE-capped at --reasoning-cap, seeing Turn 1 GPU telemetry) -> Ultrafast
      materializer + CPU Triton lint -> Official v4 GPU Eval #2.
    - Turn 3: If speedup > 1.0, Ultrafast targeted tile/autotune polish; if speedup == 1.0, Flash
      (SSE-capped at 6000) fresh lever -> Ultrafast materializer + CPU lint -> Official v4 GPU Eval #3.

  --mode swarm (Track 2 — Hybrid v3, Test-Time Compute Flash Architect + Ultrafast Best-of-N Swarm):
    - Explicitly labeled test-time-compute scaling arm (`H3_swarm`) with full accounting of
      screen_gpu_evals, official_gpu_evals, flash_calls, and uf_calls.
    - Turn 1: Flash Architect (SSE-capped at --reasoning-cap, default 7000) -> Ultrafast generates
      N=3 distinct candidate implementations (~3s total) -> fast Modal L4 compile/exactness screen
      (rounds=1, seeds=(0,)) + up to 2 instant (~1.3s) Ultrafast GPU-traceback repair rounds ->
      best verified survivor undergoes full official v4 verification (rounds=2, seeds=(0,1,2)).
    - Turn 2: Flash Architect (SSE-capped at 6000, seeing Turn 1 verified telemetry) -> Ultrafast
      N=2 drafts + up to 2 GPU-traceback repairs -> best survivor undergoes official v4 verification.
    - Turn 3: Ultrafast N=2 targeted autotune/refinement drafts + up to 1 GPU-traceback repair ->
      best survivor undergoes official v4 verification.
"""

from __future__ import annotations

import argparse
import ast
import html
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from infer_climb.benchmarks.base import TaskSpec
from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter
from infer_climb.executors.modal_runner import DEFAULT_TIMEOUT_S, ModalKernelExecutor
from infer_climb.loop.method_prompt import (
    PatchApplyError,
    apply_patch,
    build_system_prompt,
    format_turn_state,
    parse_llm_response,
)
from infer_climb.loop.naive_ultrafast import NaiveUltrafastClient
from infer_climb.loop.runner import (
    INVALID_REWARD,
    LLMResponse,
    OpenAICompatClient,
    _diff_text,
    _outcome,
)
from infer_climb.loop.trajectory import TrajectoryLogger, TurnRecord, to_jsonable
from infer_climb.verifier.reward import INFRA_ERROR_REWARD

DEFAULT_DATA = REPO_ROOT / "benchmarks" / "kernelbench_pilot_20.jsonl"
ENV_PATH = Path(os.environ.get("NAIVE_ENV_FILE", str(REPO_ROOT / ".env")))

# 100% general, task-agnostic NVIDIA Ada Lovelace (L4, sm_89) / Triton engineering guide.
# Zero task names, zero problem IDs, zero task-specific shapes or formulas.
ADA_TRITON_PLAYBOOK = """\
## General NVIDIA Ada Lovelace (L4, sm_89) & Triton Kernel Guide
Hardware profile: 24 GB GDDR6 (~300 GB/s HBM bandwidth), 58 SMs, ~30 TFLOPS FP32 SIMT, ~120 TFLOPS TF32 Tensor Cores.

1. Roofline & high-ceiling levers:
   - Algebraic simplification first: before writing a kernel, check whether linear/associative ops
     (matmul + reduction, scalar scaling, constant folding) can be mathematically reordered to cut
     FLOPs or memory traffic by orders of magnitude with exact equivalence.
   - Memory-bound ops (elementwise chains, activations, reductions, norms, softmax): fuse all
     consecutive pointwise and reduction stages into a single Triton kernel (or native fused PyTorch
     op like F.silu / F.layer_norm when already optimal) to avoid intermediate HBM allocations.
   - Compute-bound / GEMM + epilogue chains (matmul, bmm, nn.Linear followed by bias, scaling,
     activations, residual add, clamp, or reductions): stock FP32 torch.matmul / nn.Linear defaults to
     ~30 TFLOPS SIMT on Ada. A fused Triton GEMM using `tl.dot(a, b, input_precision="tf32")` with
     FP32 accumulation (`tl.float32`) and FP32 output (`r.dtype == c.dtype`) unlocks ~120 TFLOPS
     Tensor Cores (~4x faster) while staying ~5e-4 relative error (well inside rtol=1e-2, atol=1e-2),
     AND lets you fuse pointwise epilogues directly in registers before `tl.store`.
   - Always attach a compact `@triton.autotune` list (3 to 5 configs over BLOCK_M/N/K in {64, 128},
     num_warps in {4, 8}, num_stages in {2, 3}) for GEMM/BMM/fused Triton kernels rather than guessing
     a single tile size.

2. Triton & verifier safety checklist (avoid common runtime/exactness failures):
   - Keep `BLOCK` / `BLOCK_SIZE` <= 16384; for larger reduction dimensions, loop in tiles of 1024-4096.
     Never launch a single register tile >= 65536 (causes compiler hangs/OOM).
   - Check the exact reduction axis and tensor strides! Reducing `dim=1` on a 4D `(B, C, H, W)` tensor
     has stride `H*W` along `C` — do NOT reshape to `(-1, C)` unless `C` is the last contiguous axis.
   - Inside `@triton.jit`, NEVER index a Triton vector/tensor with a Python loop scalar like `offs[i]`
     or `acc[j]` (Triton forbids scalar indexing of tensors). Use 2D pointer arithmetic or `tl.program_id`.
   - If passing `cache_modifier`, it MUST start with a dot (`cache_modifier=".cg"`), or omit it.
   - Never use `tl.libdevice` (use `tl.exp`, `tl.sigmoid`, `tl.rsqrt`, `tl.math`, or `tl.extra.cuda.libdevice`).
   - Never HTML-escape operators inside `<code>` (write `&`, `<`, `>`, NOT `&amp;`, `&lt;`, `&gt;`).
   - Exactness & anti-hack contract: return the EXACT same shape and `dtype` as the reference (e.g. FP32
     input -> FP32 output), handle negative inputs identically to reference, and never mutate input tensors
     in place.
"""

_BAD_CACHE_MOD_RE = re.compile(r"""cache_modifier\s*=\s*['"](cg|ca|cs|wb|wt|cv)['"]""")
_HUGE_BLOCK_RE = re.compile(r"""\bBLOCK[A-Z0-9_]*\s*=\s*(65536|131072|262144|524288|1048576)\b""")


def _load_naive_env() -> None:
    if not ENV_PATH.is_file():
        return
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _triton_static_lint(code: str, tree: ast.AST) -> str | None:
    """Zero-GPU CPU linter catching mechanical Triton mistakes before spending a GPU eval."""
    if "triton" not in code:
        return None
    if "tl.libdevice" in code:
        return "Triton lint: `tl.libdevice` is invalid; use `tl.exp`/`tl.sigmoid`/`tl.math` or `tl.extra.cuda.libdevice`."
    if "tl.log1p(" in code:
        return "Triton lint: `triton.language` has no `tl.log1p`; use `tl.log(1.0 + x)` or `tl.extra.cuda.libdevice.log1p(x)`."
    if "tl.tanh(" in code:
        return "Triton lint: `triton.language` has no `tl.tanh`; use `tl.extra.cuda.libdevice.tanh(x)` or `1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)`."
    m_cm = _BAD_CACHE_MOD_RE.search(code)
    if m_cm:
        return f"Triton lint: `cache_modifier='{m_cm.group(1)}'` is missing leading dot (use `'.{m_cm.group(1)}'` or omit)."
    m_blk = _HUGE_BLOCK_RE.search(code)
    if m_blk:
        return f"Triton lint: hardcoded BLOCK={m_blk.group(1)} >= 65536 causes compile hang; cap BLOCK <= 16384 and loop in tiles."
    if "triton.next_power_of_2" in code and "min(" not in code and "16384" not in code and "8192" not in code and "4096" not in code:
        # Check if next_power_of_2 is used directly on a potentially huge dimension without a cap
        if re.search(r"BLOCK\w*\s*=\s*triton\.next_power_of_2\(", code):
            # Only flag if there's no `if BLOCK... >` guard either
            if not re.search(r"if\s+BLOCK\w*\s*>", code):
                pass  # fine for small dims like C=64; skip false positives

    # Check for illegal scalar indexing `vec[idx]` inside @triton.jit functions
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        is_jit = False
        for dec in node.decorator_list:
            dec_src = ast.unparse(dec) if hasattr(ast, "unparse") else ""
            if "triton.jit" in dec_src or dec_src == "jit":
                is_jit = True
                break
        if not is_jit:
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Subscript):
                # Valid Triton broadcasting slices use ast.Tuple or ast.Slice (e.g. x[:, None]).
                # Scalar indexing `offs[jj]` or `acc[0]` inside @triton.jit raises a Triton ValueError.
                if isinstance(sub.slice, (ast.Name, ast.Constant)) and isinstance(sub.value, ast.Name):
                    # Ignore Python tuple unpacking of constexprs if unlikely, flag vector indexing
                    if sub.value.id not in ("tl", "triton"):
                        return (
                            f"Triton lint: scalar indexing `{sub.value.id}[...]` inside `@triton.jit` function "
                            f"`{node.name}` (line {sub.lineno}) is illegal in Triton; use 2D pointer arithmetic or `tl.program_id`."
                        )
    return None


def _check_cpu_candidate(
    task: TaskSpec,
    adapter: KernelBenchAdapter,
    best_code: str,
    text: str,
    require_bound: bool,
) -> tuple[Any, str | None, str | None, bool]:
    """Parse candidate, auto-unescape HTML entities on syntax error, and run zero-GPU CPU checks."""
    proposal = parse_llm_response(text, require_bound=require_bound)
    if proposal.errors or not proposal.has_candidate:
        return proposal, None, "; ".join(proposal.errors) or "no candidate submitted", False
    try:
        if proposal.patch is not None:
            candidate = apply_patch(best_code, proposal.patch)
        else:
            candidate = proposal.code
            assert candidate is not None
    except PatchApplyError as exc:
        return proposal, None, f"patch did not apply: {exc}", False

    html_fixed = False
    try:
        tree = ast.parse(candidate)
    except SyntaxError as exc:
        if any(ent in candidate for ent in ("&amp;", "&lt;", "&gt;")):
            unescaped = html.unescape(candidate)
            try:
                tree = ast.parse(unescaped)
                candidate = unescaped
                html_fixed = True
            except SyntaxError as exc2:
                return proposal, candidate, f"Python SyntaxError at line {exc2.lineno}: {exc2.msg}", False
        else:
            return proposal, candidate, f"Python SyntaxError at line {exc.lineno}: {exc.msg}", False

    has_model = any(isinstance(n, ast.ClassDef) and n.name in ("ModelNew", "Model") for n in tree.body)
    if not has_model:
        return proposal, candidate, "candidate must define class ModelNew (or Model)", html_fixed

    triton_err = _triton_static_lint(candidate, tree)
    if triton_err is not None:
        return proposal, candidate, triton_err, html_fixed

    lint = adapter.lint_only(task, candidate)
    if not lint.passed:
        rules = ", ".join(sorted({f.rule for f in lint.findings if f.severity == "fail"}))
        return proposal, candidate, f"capture lint failed: {rules}", html_fixed

    return proposal, candidate, None, html_fixed


def _slice_reasoning_trace(reasoning: str, head_chars: int = 4500, tail_chars: int = 10500) -> str:
    """Keep both opening roofline strategy and closing implementation plan from a reasoning trace."""
    if not reasoning:
        return ""
    if len(reasoning) <= head_chars + tail_chars + 200:
        return reasoning
    return (
        reasoning[:head_chars].rstrip()
        + "\n\n... [middle of reasoning trace omitted] ...\n\n"
        + reasoning[-tail_chars:].lstrip()
    )


def _ultrafast_synthesize_from_plan(
    uf: NaiveUltrafastClient,
    system: str,
    task: TaskSpec,
    best_code: str,
    reasoning_content: str,
    *,
    variant_instruction: str = "",
    max_tokens: int = 16384,
) -> LLMResponse:
    trace = _slice_reasoning_trace(reasoning_content)
    extra = f"\nImplementation focus for this candidate: {variant_instruction}\n" if variant_instruction else ""
    prompt = (
        f"A deeper reasoning architect planned a GPU kernel optimization for `{task.task_id}` on 1x NVIDIA L4 (Ada, sm_89).\n"
        f"{extra}\n"
        f"Current incumbent implementation:\n```python\n{best_code.rstrip()}\n```\n\n"
        f"Architect's reasoning trace:\n```\n{trace}\n```\n\n"
        "Implement the concrete optimization from the plan above as a complete, runnable, exact `ModelNew` "
        "PyTorch/Triton/CUDA module. Keep all shapes, dtypes (e.g. FP32 output if input is FP32), and signatures "
        "identical to `Model`. Verify reduction axes/strides carefully, cap Triton BLOCK <= 16384, never scalar-index "
        "Triton tensors inside `@triton.jit`, and never HTML-escape `&`, `<`, `>`. "
        "Avoid capture-lint violations (.item(), .cpu(), torch.tensor() from host list, caching outputs).\n"
        "Reply strictly with:\n"
        "<hypothesis>...</hypothesis>\n<bound>...</bound>\n<code>\n...\n</code>"
    )
    return uf.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}], max_tokens=max_tokens)


def _ultrafast_repair(
    uf: NaiveUltrafastClient,
    system: str,
    task: TaskSpec,
    best_code: str,
    broken_code: str,
    error_msg: str,
    *,
    max_tokens: int = 16384,
) -> LLMResponse:
    prompt = (
        f"Your previous candidate for `{task.task_id}` on 1x NVIDIA L4 failed validation:\n"
        f"Error: {error_msg[:1800]}\n\n"
        f"Current incumbent implementation:\n```python\n{best_code.rstrip()}\n```\n\n"
        f"Broken candidate:\n```python\n{broken_code[:8000]}\n```\n\n"
        "Diagnose the exact root cause of that error (syntax, Triton JIT constraint, reduction axis/stride bug, "
        "missing dtype cast, or numerical formula typo) and return a clean, complete, exact replacement `ModelNew` "
        "in the required format (<hypothesis>...</hypothesis>, <bound>...</bound>, <code>...</code>). "
        "Keep the core speedup lever intact while fixing the bug completely."
    )
    return uf.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}], max_tokens=max_tokens)


def _build_systems(cached_context: str) -> tuple[str, str]:
    sys_uf = build_system_prompt("B_lxe_method", include_lxe_tool=False) + "\n\n" + ADA_TRITON_PLAYBOOK
    sys_flash = build_system_prompt("B_lxe_method", include_lxe_tool=False) + "\n\n" + ADA_TRITON_PLAYBOOK
    if cached_context:
        sys_flash = f"{sys_flash}\n\n{cached_context}"
    return sys_flash, sys_uf


def _synthesize_with_cpu_repairs(
    uf: NaiveUltrafastClient,
    sys_uf: str,
    task: TaskSpec,
    adapter: KernelBenchAdapter,
    best_code: str,
    initial_text: str | None,
    reasoning_content: str,
    *,
    variant_instruction: str = "",
    max_tokens: int = 16384,
    max_cpu_repairs: int = 2,
) -> tuple[Any, str | None, str | None, dict[str, Any]]:
    """Produce a CPU-clean candidate via Ultrafast synthesis + up to max_cpu_repairs CPU fixes."""
    stats = {
        "uf_calls": 0,
        "uf_s": 0.0,
        "uf_prompt_tokens": 0,
        "uf_completion_tokens": 0,
        "cpu_repairs": 0,
        "html_fixed": False,
        "synthesized_from_plan": False,
    }
    proposal = None
    candidate = None
    cpu_err: str | None = None

    if initial_text and initial_text.strip():
        proposal, candidate, cpu_err, html_fixed = _check_cpu_candidate(
            task, adapter, best_code, initial_text, require_bound=False
        )
        stats["html_fixed"] = stats["html_fixed"] or html_fixed
        if cpu_err is None and candidate is not None:
            return proposal, candidate, None, stats

    # Either Flash was SSE-capped / truncated, or its text failed CPU checks -> synthesize via Ultrafast
    if not initial_text or not initial_text.strip() or variant_instruction:
        rr = _ultrafast_synthesize_from_plan(
            uf,
            sys_uf,
            task,
            best_code,
            reasoning_content,
            variant_instruction=variant_instruction,
            max_tokens=max_tokens,
        )
        stats["uf_calls"] += 1
        stats["uf_s"] += rr.wall_s
        stats["uf_prompt_tokens"] += rr.prompt_tokens
        stats["uf_completion_tokens"] += rr.completion_tokens
        stats["synthesized_from_plan"] = True
        proposal, candidate, cpu_err, html_fixed = _check_cpu_candidate(
            task, adapter, best_code, rr.text, require_bound=False
        )
        stats["html_fixed"] = stats["html_fixed"] or html_fixed
        last_src = candidate or rr.text
    else:
        last_src = candidate or initial_text

    # Up to max_cpu_repairs instant (~1.3s) Ultrafast CPU repairs (0 GPU calls!)
    for _ in range(max_cpu_repairs):
        if cpu_err is None and candidate is not None:
            break
        rf = _ultrafast_repair(
            uf,
            sys_uf,
            task,
            best_code,
            last_src,
            cpu_err or "invalid candidate",
            max_tokens=max_tokens,
        )
        stats["uf_calls"] += 1
        stats["cpu_repairs"] += 1
        stats["uf_s"] += rf.wall_s
        stats["uf_prompt_tokens"] += rf.prompt_tokens
        stats["uf_completion_tokens"] += rf.completion_tokens
        proposal, candidate, cpu_err, html_fixed = _check_cpu_candidate(
            task, adapter, best_code, rf.text, require_bound=False
        )
        stats["html_fixed"] = stats["html_fixed"] or html_fixed
        last_src = candidate or rf.text

    return proposal, candidate, cpu_err, stats


def run_strict_episode(
    task: TaskSpec,
    adapter: KernelBenchAdapter,
    flash: OpenAICompatClient,
    uf: NaiveUltrafastClient,
    *,
    cached_context: str,
    reasoning_cap: int = 8000,
    aa_band: float = 0.005,
    max_tokens: int = 16384,
    temperature: float = 0.6,
    logger: TrajectoryLogger | None = None,
    meta_path: Path | None = None,
    meta_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    """Track 1 (Hybrid v2): Strictly 3 GPU evaluations per task, exact infer-climb v4 parity."""
    sys_flash, sys_uf = _build_systems(cached_context)
    best_code = task.baseline_code
    speedup = 1.0
    history: list[dict[str, Any]] = []
    dead_list: list[str] = []
    records: list[TurnRecord] = []

    for turn in (1, 2, 3):
        t0 = time.monotonic()
        incumbent = best_code
        prompt_tokens = completion_tokens = reasoning_tokens = cached_tokens = 0
        uf_prompt_tokens = uf_completion_tokens = 0
        flash_s = uf_s = gpu_s = 0.0
        flash_calls = uf_calls = cpu_repairs = 0
        capped_early = False
        html_fixed = False
        finish_reason: str | None = None
        llm_error: str | None = None
        proposal = None
        candidate: str | None = None
        turn_engine = ""

        # Turn 1 & Turn 2: Flash Architect (SSE-capped) -> Ultrafast materializer + CPU Triton lint.
        # Turn 3: If we already have a win (>1.0x), Ultrafast polishes/autotunes in ~1.3s;
        #         if still at 1.00x, Flash (SSE-capped 6000) tries one fresh distinct lever.
        use_flash = (turn in (1, 2)) or (turn == 3 and speedup <= 1.001)
        turn_cap = reasoning_cap if turn in (1, 2) else min(reasoning_cap, 6000)

        if use_flash:
            note = (
                "Analyze the roofline and pick the highest-ceiling lever (algebraic rewrite, fused Triton "
                "kernel, or TF32 Tensor Core Triton GEMM with fused epilogue + @triton.autotune). "
                "Be concise and decisive in reasoning; state the exact kernel layout, tile sizes, and axis strides."
                if turn == 1
                else "Use the verified GPU result/traceback above. Either fix the exact error while keeping "
                "the high-ceiling lever, or stack a stronger lever / @triton.autotune sweep."
            )
            state = format_turn_state(task, turn, best_code, history, dead_list, show_dead_list=True, note=note)
            try:
                rf = flash.chat(
                    [{"role": "system", "content": sys_flash}, {"role": "user", "content": state}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    max_reasoning_tokens=turn_cap,
                )
                flash_calls += 1
                flash_s += rf.wall_s
                prompt_tokens += rf.prompt_tokens
                completion_tokens += rf.completion_tokens
                reasoning_tokens += rf.reasoning_tokens
                cached_tokens += rf.cached_tokens
                finish_reason = rf.finish_reason
                capped_early = rf.finish_reason in ("reasoning_cap", "length")
                turn_engine = f"flash(cap={turn_cap})"

                proposal, candidate, cpu_err, st = _synthesize_with_cpu_repairs(
                    uf,
                    sys_uf,
                    task,
                    adapter,
                    best_code,
                    rf.text if not capped_early else None,
                    rf.reasoning_content or "",
                    max_tokens=max_tokens,
                    max_cpu_repairs=2,
                )
                uf_calls += st["uf_calls"]
                uf_s += st["uf_s"]
                uf_prompt_tokens += st["uf_prompt_tokens"]
                uf_completion_tokens += st["uf_completion_tokens"]
                cpu_repairs += st["cpu_repairs"]
                html_fixed = html_fixed or st["html_fixed"]
                prompt_tokens += st["uf_prompt_tokens"]
                completion_tokens += st["uf_completion_tokens"]
                if st["synthesized_from_plan"]:
                    turn_engine += "->uf_synth"
                if st["cpu_repairs"]:
                    turn_engine += f"+{st['cpu_repairs']}fix"
            except Exception as exc:
                llm_error = f"Flash/UF call failed: {type(exc).__name__}: {exc}"
        else:
            turn_engine = "ultrafast_polish"
            note = (
                "Current best already beats baseline. Propose ONE targeted high-probability refinement "
                "(e.g., better @triton.autotune tile/warp configs, vectorization, or fusing any remaining "
                "epilogue step) without breaking exactness."
            )
            state = format_turn_state(task, turn, best_code, history, dead_list, show_dead_list=True, note=note)
            try:
                r1 = uf.chat([{"role": "system", "content": sys_uf}, {"role": "user", "content": state}], max_tokens=max_tokens)
                uf_calls += 1
                uf_s += r1.wall_s
                uf_prompt_tokens += r1.prompt_tokens
                uf_completion_tokens += r1.completion_tokens
                prompt_tokens += r1.prompt_tokens
                completion_tokens += r1.completion_tokens
                finish_reason = r1.finish_reason

                proposal, candidate, cpu_err, st = _synthesize_with_cpu_repairs(
                    uf,
                    sys_uf,
                    task,
                    adapter,
                    best_code,
                    r1.text,
                    "",
                    max_tokens=max_tokens,
                    max_cpu_repairs=2,
                )
                uf_calls += st["uf_calls"]
                uf_s += st["uf_s"]
                uf_prompt_tokens += st["uf_prompt_tokens"]
                uf_completion_tokens += st["uf_completion_tokens"]
                cpu_repairs += st["cpu_repairs"]
                html_fixed = html_fixed or st["html_fixed"]
                prompt_tokens += st["uf_prompt_tokens"]
                completion_tokens += st["uf_completion_tokens"]
            except Exception as exc:
                llm_error = f"Ultrafast polish failed: {type(exc).__name__}: {exc}"

        verdict_dict: dict[str, Any] = {}
        reward = 0.0
        kept = False
        median_gain: float | None = None
        diff = ""

        if llm_error is not None:
            outcome, reason, reward = "error", llm_error, INFRA_ERROR_REWARD
        elif proposal is None or proposal.errors or candidate is None:
            outcome = "invalid"
            reason = "; ".join(proposal.errors) if (proposal and proposal.errors) else "no valid candidate"
            reward = INVALID_REWARD
        else:
            diff = _diff_text(incumbent, candidate)
            tg0 = time.monotonic()
            try:
                verdict = adapter.evaluate(task.model_copy(update={"baseline_code": incumbent}), candidate, aa_band=aa_band)
                gpu_s = time.monotonic() - tg0
            except Exception as exc:
                gpu_s = time.monotonic() - tg0
                outcome, reason, reward = "error", f"{type(exc).__name__}: {exc}", INFRA_ERROR_REWARD
            else:
                verdict_dict = to_jsonable(verdict)
                reward = verdict.reward
                kept = verdict.kept
                median_gain = verdict.timing.median_gain if verdict.timing else None
                outcome, reason = _outcome(verdict)
                if kept and median_gain is not None:
                    best_code = candidate
                    speedup *= 1.0 + median_gain
                elif outcome in ("reject", "invalid") and proposal.hypothesis:
                    dead_list.append(f"turn {turn}: {proposal.hypothesis} ({reason})")

        history.append(
            {
                "turn": turn,
                "hypothesis": proposal.hypothesis if proposal else "",
                "outcome": outcome,
                "median_gain": median_gain,
                "reason": reason,
            }
        )
        rec = TurnRecord(
            task_id=task.task_id,
            arm="H2_strict",
            model="naive-n0.5-flash+ultrafast",
            turn=turn,
            hypothesis=proposal.hypothesis if proposal else "",
            bound_claim=proposal.bound if proposal else "",
            diff=diff,
            verdict=verdict_dict,
            reward=reward,
            kept=kept,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_s=time.monotonic() - t0,
            outcome=outcome,
            reason=reason,
            median_gain=median_gain,
            speedup=speedup,
            finish_reason=finish_reason,
            reasoning_tokens=reasoning_tokens,
            cached_tokens=cached_tokens,
        )
        records.append(rec)
        if logger is not None:
            if meta_lock:
                with meta_lock:
                    logger.log(rec)
            else:
                logger.log(rec)
        print(
            f"    [strict T{turn}] {task.task_id}: {outcome} sp={speedup:.3f}x "
            f"(eng={turn_engine} flash={flash_s:.1f}s uf={uf_s:.1f}s gpu={gpu_s:.1f}s r_tok={reasoning_tokens})",
            flush=True,
        )
        if meta_path is not None:
            meta = {
                "task_id": task.task_id,
                "mode": "strict",
                "turn": turn,
                "engine": turn_engine,
                "outcome": outcome,
                "speedup": speedup,
                "flash_calls": flash_calls,
                "uf_calls": uf_calls,
                "official_gpu_evals": 1 if diff else 0,
                "screen_gpu_evals": 0,
                "capped_early": capped_early,
                "cpu_repairs": cpu_repairs,
                "html_fixed": html_fixed,
                "flash_s": round(flash_s, 2),
                "uf_s": round(uf_s, 2),
                "gpu_s": round(gpu_s, 2),
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "uf_prompt_tokens": uf_prompt_tokens,
                "uf_completion_tokens": uf_completion_tokens,
            }
            if meta_lock:
                with meta_lock:
                    with meta_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(meta) + "\n")
            else:
                with meta_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(meta) + "\n")

    return {"task_id": task.task_id, "speedup": speedup, "turns": records}


def _screen_and_repair_draft(
    draft_id: str,
    task: TaskSpec,
    incumbent: str,
    screen_adapter: KernelBenchAdapter,
    uf: NaiveUltrafastClient,
    sys_uf: str,
    proposal: Any,
    candidate: str | None,
    cpu_err: str | None,
    *,
    max_tokens: int,
    max_gpu_repairs: int,
    aa_band: float,
) -> dict[str, Any]:
    """Screen one draft on fast L4 (rounds=1, seeds=(0,)) and repair runtime/exactness errors via Ultrafast."""
    res: dict[str, Any] = {
        "draft_id": draft_id,
        "proposal": proposal,
        "candidate": candidate,
        "passed_exactness": False,
        "screen_gain": -1e9,
        "screen_evals": 0,
        "gpu_repairs": 0,
        "uf_calls": 0,
        "uf_s": 0.0,
        "uf_prompt_tokens": 0,
        "uf_completion_tokens": 0,
        "gpu_s": 0.0,
        "last_reason": cpu_err or "",
    }
    if candidate is None or cpu_err is not None:
        return res

    cur_prop = proposal
    cur_cand = candidate
    for attempt in range(max_gpu_repairs + 1):
        tg0 = time.monotonic()
        err_msg: str | None = None
        try:
            verdict = screen_adapter.evaluate(
                task.model_copy(update={"baseline_code": incumbent}), cur_cand, aa_band=aa_band
            )
            res["gpu_s"] += time.monotonic() - tg0
            res["screen_evals"] += 1
        except Exception as exc:
            res["gpu_s"] += time.monotonic() - tg0
            res["screen_evals"] += 1
            err_msg = f"{type(exc).__name__}: {exc}"
            res["last_reason"] = err_msg
        else:
            outcome, reason = _outcome(verdict)
            res["last_reason"] = reason
            mem_ok = True if verdict.memory is None else bool(verdict.memory.passed)
            if verdict.lint.passed and verdict.exactness.passed and mem_ok:
                gain = verdict.timing.median_gain if verdict.timing else 0.0
                res["passed_exactness"] = True
                res["screen_gain"] = gain
                res["proposal"] = cur_prop
                res["candidate"] = cur_cand
                return res
            err_msg = reason

        if attempt >= max_gpu_repairs:
            break

        # Instant (~1.3s) Ultrafast repair using the exact GPU traceback / exactness error!
        rf = _ultrafast_repair(
            uf,
            sys_uf,
            task,
            incumbent,
            cur_cand,
            err_msg or "validation failed",
            max_tokens=max_tokens,
        )
        res["uf_calls"] += 1
        res["gpu_repairs"] += 1
        res["uf_s"] += rf.wall_s
        res["uf_prompt_tokens"] += rf.prompt_tokens
        res["uf_completion_tokens"] += rf.completion_tokens
        p2, c2, e2, _ = _check_cpu_candidate(task, screen_adapter, incumbent, rf.text, require_bound=False)
        if e2 is not None or c2 is None:
            # One extra free CPU lint fix if needed
            rf2 = _ultrafast_repair(
                uf, sys_uf, task, incumbent, c2 or rf.text, e2 or "syntax/lint error", max_tokens=max_tokens
            )
            res["uf_calls"] += 1
            res["uf_s"] += rf2.wall_s
            res["uf_prompt_tokens"] += rf2.prompt_tokens
            res["uf_completion_tokens"] += rf2.completion_tokens
            p2, c2, e2, _ = _check_cpu_candidate(task, screen_adapter, incumbent, rf2.text, require_bound=False)
        if e2 is not None or c2 is None:
            res["last_reason"] = e2 or "repair failed CPU check"
            break
        cur_prop, cur_cand = p2, c2

    res["proposal"] = cur_prop
    res["candidate"] = cur_cand
    return res


def run_swarm_episode(
    task: TaskSpec,
    adapter: KernelBenchAdapter,
    screen_adapter: KernelBenchAdapter,
    flash: OpenAICompatClient,
    uf: NaiveUltrafastClient,
    *,
    cached_context: str,
    reasoning_cap: int = 7000,
    aa_band: float = 0.005,
    max_tokens: int = 16384,
    temperature: float = 0.6,
    logger: TrajectoryLogger | None = None,
    meta_path: Path | None = None,
    meta_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    """Track 2 (Hybrid v3): Flash Architect (SSE-capped) + Ultrafast Best-of-N Verify-Repair Swarm."""
    sys_flash, sys_uf = _build_systems(cached_context)
    best_code = task.baseline_code
    speedup = 1.0
    history: list[dict[str, Any]] = []
    dead_list: list[str] = []
    records: list[TurnRecord] = []

    for turn in (1, 2, 3):
        t0 = time.monotonic()
        incumbent = best_code
        prompt_tokens = completion_tokens = reasoning_tokens = cached_tokens = 0
        uf_prompt_tokens = uf_completion_tokens = 0
        flash_s = uf_s = gpu_s = 0.0
        flash_calls = uf_calls = screen_evals = gpu_repairs = cpu_repairs = 0
        capped_early = False
        finish_reason: str | None = None
        llm_error: str | None = None

        draft_specs: list[tuple[str, str]]
        reasoning_trace = ""
        flash_text: str | None = None

        if turn in (1, 2):
            turn_cap = reasoning_cap if turn == 1 else min(reasoning_cap, 6000)
            note = (
                "Analyze the roofline and design the highest-ceiling optimization strategy for 1x NVIDIA L4 "
                "(algebraic simplification, fused Triton kernel, or TF32 Tensor Core Triton GEMM with fused "
                "epilogue + @triton.autotune). State exact tensor layouts, reduction axes, and tile configs."
                if turn == 1
                else "Review the verified Turn 1 result above. Design either the next major stacking lever "
                "(e.g., fuse remaining ops, upgrade to TF32 Tensor Core Triton GEMM+epilogue, or add @triton.autotune) "
                "or a fundamentally better algorithm if Turn 1 was rejected."
            )
            state = format_turn_state(task, turn, best_code, history, dead_list, show_dead_list=True, note=note)
            try:
                rf = flash.chat(
                    [{"role": "system", "content": sys_flash}, {"role": "user", "content": state}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    max_reasoning_tokens=turn_cap,
                )
                flash_calls += 1
                flash_s += rf.wall_s
                prompt_tokens += rf.prompt_tokens
                completion_tokens += rf.completion_tokens
                reasoning_tokens += rf.reasoning_tokens
                cached_tokens += rf.cached_tokens
                finish_reason = rf.finish_reason
                capped_early = rf.finish_reason in ("reasoning_cap", "length")
                reasoning_trace = rf.reasoning_content or ""
                flash_text = rf.text if (not capped_early and rf.text.strip()) else None
            except Exception as exc:
                llm_error = f"Flash call failed: {type(exc).__name__}: {exc}"

            if turn == 1:
                draft_specs = [
                    ("d1_plan", "Faithfully implement the architect's primary optimization plan with clean, exact Triton/PyTorch code."),
                    (
                        "d2_autotune",
                        "Implement an aggressive `@triton.autotune` (3-4 Ada sm_89 configs over BLOCK sizes and warps) "
                        "fused Triton kernel (using `tl.dot(..., input_precision='tf32')` with FP32 output if a GEMM/BMM/Linear is present).",
                    ),
                    (
                        "d3_clean_alt",
                        "Implement a distinct, clean high-speed alternative (algebraic reordering, native fused PyTorch ops, "
                        "or a simpler 1-kernel Triton schedule with safe BLOCK<=4096 that guarantees exactness).",
                    ),
                ]
            else:
                draft_specs = [
                    ("d1_stack", "Faithfully implement the architect's Turn 2 refinement/new lever with clean exact code."),
                    (
                        "d2_autotune",
                        "Push maximum L4 throughput via `@triton.autotune` tile/warp/stage tuning and full epilogue fusion.",
                    ),
                ]
        else:
            # Turn 3: Fast Ultrafast N=2 autotune & polish swarm (0 Flash calls -> ~3s LLM time)
            draft_specs = [
                ("d1_autotune", "Add or expand `@triton.autotune` (BLOCK sizes, num_warps, num_stages) on the current best kernel."),
                ("d2_refine", "Eliminate any remaining intermediate tensor allocation, Python overhead, or unfused epilogue op."),
            ]

        # Generate N diverse drafts via Ultrafast (concurrency=2 inside client -> ~2-3s total!)
        drafts: list[tuple[str, Any, str | None, str | None]] = []
        if llm_error is None:
            for idx, (did, v_instr) in enumerate(draft_specs):
                if turn in (1, 2):
                    init_txt = flash_text if (idx == 0 and flash_text) else None
                    prop, cand, cerr, st = _synthesize_with_cpu_repairs(
                        uf,
                        sys_uf,
                        task,
                        adapter,
                        best_code,
                        init_txt,
                        reasoning_trace,
                        variant_instruction="" if init_txt else v_instr,
                        max_tokens=max_tokens,
                        max_cpu_repairs=2,
                    )
                else:
                    state3 = format_turn_state(
                        task, turn, best_code, history, dead_list, show_dead_list=True, note=v_instr
                    )
                    r3 = uf.chat(
                        [{"role": "system", "content": sys_uf}, {"role": "user", "content": state3}],
                        max_tokens=max_tokens,
                    )
                    uf_calls += 1
                    uf_s += r3.wall_s
                    uf_prompt_tokens += r3.prompt_tokens
                    uf_completion_tokens += r3.completion_tokens
                    prompt_tokens += r3.prompt_tokens
                    completion_tokens += r3.completion_tokens
                    finish_reason = r3.finish_reason
                    prop, cand, cerr, st = _synthesize_with_cpu_repairs(
                        uf, sys_uf, task, adapter, best_code, r3.text, "", max_tokens=max_tokens, max_cpu_repairs=2
                    )
                uf_calls += st["uf_calls"]
                uf_s += st["uf_s"]
                uf_prompt_tokens += st["uf_prompt_tokens"]
                uf_completion_tokens += st["uf_completion_tokens"]
                cpu_repairs += st["cpu_repairs"]
                prompt_tokens += st["uf_prompt_tokens"]
                completion_tokens += st["uf_completion_tokens"]
                drafts.append((did, prop, cand, cerr))

        # Screen & GPU-traceback-repair all drafts in parallel on Modal L4!
        screened: list[dict[str, Any]] = []
        if llm_error is None and drafts:
            max_repairs = 2 if turn in (1, 2) else 1
            with ThreadPoolExecutor(max_workers=len(drafts)) as pool:
                futs = [
                    pool.submit(
                        _screen_and_repair_draft,
                        did,
                        task,
                        incumbent,
                        screen_adapter,
                        uf,
                        sys_uf,
                        prop,
                        cand,
                        cerr,
                        max_tokens=max_tokens,
                        max_gpu_repairs=max_repairs,
                        aa_band=aa_band,
                    )
                    for did, prop, cand, cerr in drafts
                ]
                for fut in as_completed(futs):
                    r = fut.result()
                    screened.append(r)
                    screen_evals += r["screen_evals"]
                    gpu_repairs += r["gpu_repairs"]
                    uf_calls += r["uf_calls"]
                    uf_s += r["uf_s"]
                    uf_prompt_tokens += r["uf_prompt_tokens"]
                    uf_completion_tokens += r["uf_completion_tokens"]
                    prompt_tokens += r["uf_prompt_tokens"]
                    completion_tokens += r["uf_completion_tokens"]
                    gpu_s += r["gpu_s"]

        # Pick best verified-correct candidate from screen, then run OFFICIAL full v4 verification!
        passing = [r for r in screened if r["passed_exactness"] and r["candidate"] is not None]
        passing.sort(key=lambda r: r["screen_gain"], reverse=True)
        chosen = passing[0] if passing else (screened[0] if screened else None)

        verdict_dict: dict[str, Any] = {}
        reward = 0.0
        kept = False
        median_gain: float | None = None
        diff = ""
        proposal = chosen["proposal"] if chosen else None
        candidate = chosen["candidate"] if chosen else None
        official_evals = 0

        if llm_error is not None:
            outcome, reason, reward = "error", llm_error, INFRA_ERROR_REWARD
        elif chosen is None or candidate is None or proposal is None:
            outcome, reason, reward = "invalid", "all swarm drafts failed CPU validation", INVALID_REWARD
        elif not chosen["passed_exactness"]:
            outcome, reason, reward = "invalid", f"all swarm drafts failed screen: {chosen['last_reason']}", INVALID_REWARD
        else:
            diff = _diff_text(incumbent, candidate)
            tg0 = time.monotonic()
            try:
                verdict = adapter.evaluate(
                    task.model_copy(update={"baseline_code": incumbent}), candidate, aa_band=aa_band
                )
                gpu_s += time.monotonic() - tg0
                official_evals = 1
            except Exception as exc:
                gpu_s += time.monotonic() - tg0
                official_evals = 1
                outcome, reason, reward = "error", f"{type(exc).__name__}: {exc}", INFRA_ERROR_REWARD
            else:
                verdict_dict = to_jsonable(verdict)
                reward = verdict.reward
                kept = verdict.kept
                median_gain = verdict.timing.median_gain if verdict.timing else None
                outcome, reason = _outcome(verdict)
                if kept and median_gain is not None:
                    best_code = candidate
                    speedup *= 1.0 + median_gain
                elif outcome in ("reject", "invalid") and proposal.hypothesis:
                    dead_list.append(f"turn {turn}: {proposal.hypothesis} ({reason})")

        history.append(
            {
                "turn": turn,
                "hypothesis": proposal.hypothesis if proposal else "",
                "outcome": outcome,
                "median_gain": median_gain,
                "reason": reason,
            }
        )
        rec = TurnRecord(
            task_id=task.task_id,
            arm="H3_swarm",
            model="naive-n0.5-flash+ultrafast-swarm",
            turn=turn,
            hypothesis=proposal.hypothesis if proposal else "",
            bound_claim=proposal.bound if proposal else "",
            diff=diff,
            verdict=verdict_dict,
            reward=reward,
            kept=kept,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_s=time.monotonic() - t0,
            outcome=outcome,
            reason=reason,
            median_gain=median_gain,
            speedup=speedup,
            finish_reason=finish_reason,
            reasoning_tokens=reasoning_tokens,
            cached_tokens=cached_tokens,
        )
        records.append(rec)
        if logger is not None:
            if meta_lock:
                with meta_lock:
                    logger.log(rec)
            else:
                logger.log(rec)
        print(
            f"    [swarm T{turn}] {task.task_id}: {outcome} sp={speedup:.3f}x "
            f"(win={chosen['draft_id'] if chosen else None} pass={len(passing)}/{len(drafts)} "
            f"scr={screen_evals} rep={gpu_repairs} flash={flash_s:.1f}s uf={uf_s:.1f}s gpu={gpu_s:.1f}s)",
            flush=True,
        )
        if meta_path is not None:
            meta = {
                "task_id": task.task_id,
                "mode": "swarm",
                "turn": turn,
                "winner_draft": chosen["draft_id"] if chosen else None,
                "n_drafts": len(drafts),
                "n_passed_screen": len(passing),
                "outcome": outcome,
                "speedup": speedup,
                "flash_calls": flash_calls,
                "uf_calls": uf_calls,
                "screen_gpu_evals": screen_evals,
                "official_gpu_evals": official_evals,
                "gpu_repairs": gpu_repairs,
                "cpu_repairs": cpu_repairs,
                "capped_early": capped_early,
                "flash_s": round(flash_s, 2),
                "uf_s": round(uf_s, 2),
                "gpu_s": round(gpu_s, 2),
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "uf_prompt_tokens": uf_prompt_tokens,
                "uf_completion_tokens": uf_completion_tokens,
            }
            if meta_lock:
                with meta_lock:
                    with meta_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(meta) + "\n")
            else:
                with meta_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(meta) + "\n")

    return {"task_id": task.task_id, "speedup": speedup, "turns": records}


def _completed_tasks(path: Path, max_turns: int = 3) -> set[str]:
    if not path.is_file():
        return set()
    counts: Counter[str] = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        tid = row.get("task_id")
        if tid:
            counts[str(tid)] += 1
    return {tid for tid, c in counts.items() if c >= max_turns}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("strict", "swarm"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--cached-context", type=Path, default=None)
    parser.add_argument("--reasoning-cap", type=int, default=8000)
    parser.add_argument("--gpu", type=str, default="L4")
    parser.add_argument("--deployed", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--aa-band", type=float, default=0.005)
    parser.add_argument("--task-id", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    _load_naive_env()
    cached_text = args.cached_context.read_text(encoding="utf-8") if args.cached_context else ""

    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta_path = args.out.with_suffix(".hybrid_meta.jsonl")
    logger = TrajectoryLogger(args.out)
    meta_lock = threading.Lock()

    flash = OpenAICompatClient(
        base_url="https://api.naive.ai/v1",
        model="naive-n0.5-flash",
        timeout=600.0,
        stream=True,
    )
    uf = NaiveUltrafastClient(model="naive-n0.5", max_concurrency=2, timeout=180.0)

    t0 = time.monotonic()
    try:
        with ModalKernelExecutor(gpu=args.gpu, timeout_s=DEFAULT_TIMEOUT_S, use_deployed=args.deployed, show_output=False) as ex:
            adapter = KernelBenchAdapter(
                jsonl_path=args.data, executor=ex, hardware=f"1x NVIDIA {args.gpu}", rounds=2, seeds=(0, 1, 2)
            )
            screen_adapter = KernelBenchAdapter(
                jsonl_path=args.data, executor=ex, hardware=f"1x NVIDIA {args.gpu}", rounds=1, seeds=(0,)
            )
            tasks = adapter.list_tasks()
            if args.task_id:
                tasks = [t for t in tasks if t.task_id == args.task_id]
            if args.limit is not None:
                tasks = tasks[: args.limit]
            done = _completed_tasks(args.out, max_turns=3)
            pending = [t for t in tasks if t.task_id not in done]
            print(
                f"[hybrid-v2:{args.mode}] gpu=Modal {args.gpu} total={len(tasks)} done={len(done)} "
                f"pending={len(pending)} workers={args.workers} reasoning_cap={args.reasoning_cap} "
                f"cached_ctx_chars={len(cached_text)}",
                flush=True,
            )

            def _run_one(task: TaskSpec) -> dict[str, Any]:
                if args.mode == "strict":
                    return run_strict_episode(
                        task,
                        adapter,
                        flash,
                        uf,
                        cached_context=cached_text,
                        reasoning_cap=args.reasoning_cap,
                        aa_band=args.aa_band,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        logger=logger,
                        meta_path=meta_path,
                        meta_lock=meta_lock,
                    )
                return run_swarm_episode(
                    task,
                    adapter,
                    screen_adapter,
                    flash,
                    uf,
                    cached_context=cached_text,
                    reasoning_cap=args.reasoning_cap,
                    aa_band=args.aa_band,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    logger=logger,
                    meta_path=meta_path,
                    meta_lock=meta_lock,
                )

            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futs = {pool.submit(_run_one, t): t for t in pending}
                for fut in as_completed(futs):
                    t = futs[fut]
                    try:
                        res = fut.result()
                        outcomes = [r.outcome for r in res["turns"]]
                        print(
                            f"  DONE {t.task_id}: speedup={res['speedup']:.3f}x outcomes={outcomes}",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"  FAIL {t.task_id}: {type(exc).__name__}: {exc}", flush=True)
                        raise
    finally:
        flash.close()
        uf.close()

    wall_min = (time.monotonic() - t0) / 60.0
    print(f"[hybrid-v2:{args.mode}] Finished in {wall_min:.2f}m -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
