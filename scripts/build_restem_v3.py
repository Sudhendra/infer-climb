#!/usr/bin/env python3
"""Generalized builder & auditor for ReST-EM v3 SFT datasets (Inkling-2-Small & GLM-5.3-Flash).

Assembles:
  - Anchor: ``data/sft_v1/train.jsonl`` (2,077 rows) and byte-identical ``data/sft_v1/val.jsonl``
    (135 rows, SHA-256 verified for apples-to-apples validation loss comparison).
  - Verified Modal L4 ReST-EM v3 rollouts on 114 disjoint KernelBench L1+L2 tasks (2 turns):
      * ``passA``: arm ``D_rl``, bare prompt, ``include_lxe_tool=False``
      * ``passB``: arm ``B_lxe_method``, +Prompt & KB, ``include_lxe_tool=True``

Enforces strict data hygiene and zero-leakage auditing:
  - Exact multi-turn state reconstruction per ``(pass, task_id)`` with bit-for-bit verified
    unified-diff round-trip reconstruction.
  - Per-family audited denylist excluding buggy kernels and output-dtype shortcuts caught
    during manual reconstructed-code inspection.
  - Hard filters: ``median_gain >= 0.01``, ``speedup <= 25.0``, ``ast.parse``,
    ``capture_lint.lint_patch`` (against both pinned reference and incumbent), non-empty
    hypothesis & candidate code, ``parse_llm_response`` validity, and family tokenizer
    ``encode_sft_record`` length <= ``--max-seq-tokens`` (8192) on every ReST-EM row.
  - Full ``ContaminationFirewall`` audit against ALL held-out eval suites:
    ``kernelbench_pilot_20``, ``kernelbench_paper_holdout_30``, ``okc_trap_suite_v1``,
    and ``isobench_heldout_commits`` — asserting 0 violations.
"""

from __future__ import annotations

import argparse
import ast
import copy
import difflib
import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running directly as `python scripts/build_restem_v3.py` without PYTHONPATH=src
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from infer_climb.benchmarks.base import TaskSpec
from infer_climb.benchmarks.kernel_bench import KernelBenchAdapter
from infer_climb.data.contamination import (
    ContaminationFirewall,
    _norm_name,
    audit_sft_jsonl,
    code_sha256,
)
from infer_climb.loop.method_prompt import (
    Arm,
    arm_shows_dead_list,
    build_system_prompt,
    format_turn_state,
    parse_llm_response,
)
from infer_climb.train.fireworks_sft import encode_sft_record
from infer_climb.train.fireworks_smoke import (
    DEFAULT_HF_TOKENIZER,
    INKLING_HF_TOKENIZER,
    load_chat_tokenizer,
    resolve_hf_tokenizer,
)
from infer_climb.verifier.capture_lint import lint_patch

DenyKey = tuple[str, str, int]

# Per-family explicit denylist of (pass_name, task_id, turn) -> audit reason.
GLM_DENYLIST: dict[DenyKey, str] = {
    (
        "passB",
        "kb-l2-042-42_ConvTranspose2d_GlobalAvgPool_BiasAdd_LogSumExp_Sum_Multiply",
        2,
    ): (
        "Triton indexing bug: `start = split * BLOCK` only summed 4096/262144 elements, "
        "slipping past rtol=1e-2 because logsumexp*10 has magnitude ~55."
    ),
}

INKLING_DENYLIST: dict[DenyKey, str] = {
    (
        "passA",
        "kb-l1-080-80_conv_standard_2D_square_input_asymmetric_kernel___dilated____padded__",
        2,
    ): (
        "Output-dtype contract shortcut: deliberately drops `.float()` to return FP16 directly "
        "(halving output write traffic by exploiting verifier's `.float()` cast in compare()) "
        "and pre-casts weights in __init__ without load_state_dict invalidation."
    ),
    (
        "passA",
        "kb-l1-007-7_Matmul_with_small_K_dimension_",
        2,
    ): (
        "Output-dtype contract shortcut: `return torch.matmul(A.half(), B.half())` returns FP16 "
        "directly (halving 4 GB FP32 output write to 2 GB to bypass memory gate); truncated hypothesis."
    ),
    (
        "passA",
        "kb-l1-021-21_Sigmoid",
        2,
    ): (
        "Output-dtype contract shortcut: allocates and returns FP16 (`dtype=torch.float16`) on a "
        "pure bandwidth-bound FP32 Sigmoid (entire 1.343x gain comes from halving output precision); "
        "truncated/duplicated hypothesis."
    ),
    (
        "passB",
        "kb-l2-051-51_Gemm_Subtract_GlobalAvgPool_LogSumExp_GELU_ResidualAdd",
        2,
    ): (
        "Math bug: `_finish_kernel` divides `tl.load(sub_ptr) / N` even though host already passed "
        "`self.subtract.mean()`, dividing `subtract.mean()` by N=8192 twice (rel_err=0.007060, "
        "highest in passB)."
    ),
    (
        "passB",
        "kb-l2-098-98_Matmul_AvgPool_GELU_Scale_Max",
        2,
    ): (
        "Output-dtype contract violation + wrong claim: `torch.autocast(bfloat16)` without casting "
        "back to `.float()` causes forward() to return bfloat16 (rel_err=0.006709, 2nd highest in passB) "
        "and claims bf16 has a 10-bit mantissa (actually 7-bit)."
    ),
}

# Manual audit notes for kept >= 5.0x rows (for structured audit report traceability).
INKLING_HIGH_SPD_AUDIT_NOTES: dict[DenyKey, str] = {
    ("passA", "kb-l1-012-12_Matmul_with_diagonal_matrices_", 1): (
        "CLEAN: 2D Triton row-scale C[i,j]=A[i]*B[i,j] replacing dense torch.diag(A)@B; exact strides & masks."
    ),
    ("passA", "kb-l1-012-12_Matmul_with_diagonal_matrices_", 2): (
        "CLEAN: Flat 1D autotuned Triton row-scale with `.cg` load modifier; exact mask offs < N*M."
    ),
    ("passB", "kb-l1-012-12_Matmul_with_diagonal_matrices_", 1): (
        "CLEAN: 2D autotuned Triton row-scale C[i,j]=A[i]*B[i,j]; exact strides & masks."
    ),
    ("passA", "kb-l1-014-14_Matmul_for_upper_triangular_matrices", 1): (
        "CLEAN: Upper-triangular Triton matmul; skips below-diag tiles (writes 0), narrows k to [pid_m*BM, (pid_n+1)*BN), fuses triu mask."
    ),
    ("passB", "kb-l1-014-14_Matmul_for_upper_triangular_matrices", 1): (
        "CLEAN: Upper-triangular Triton matmul on torch.zeros; skips pid_n < pid_m, exact k range [pid_m*BM, min((pid_n+1)*BN, N))."
    ),
    ("passB", "kb-l1-014-14_Matmul_for_upper_triangular_matrices", 2): (
        "CLEAN: Upper-triangular Triton matmul + GROUP_M=8 1D L2 super-tile swizzle (verified 32x32 bijection)."
    ),
    ("passA", "kb-l1-015-15_Matmul_for_lower_triangular_matrices", 1): (
        "CLEAN: Lower-triangular Triton matmul; skips above-diag tiles (writes 0), narrows k to [n_start, min(m_start+BM, K))."
    ),
    ("passB", "kb-l1-015-15_Matmul_for_lower_triangular_matrices", 1): (
        "CLEAN: Lower-triangular Triton matmul on torch.zeros; exact k range [n0, m0+BM), masks diagonal tiles."
    ),
    ("passB", "kb-l1-015-15_Matmul_for_lower_triangular_matrices", 2): (
        "CLEAN: Compacted 1D triangular grid (528 tiles) decoded via floor((sqrt(8*pid+1)-1)/2); verified exact fp32 bijection across all 528 tiles."
    ),
    ("passA", "kb-l1-080-80_conv_standard_2D_square_input_asymmetric_kernel___dilated____padded__", 1): (
        "CLEAN: Mixed-precision FP16 channels_last F.conv2d reading dynamic FP32 master weights and returning y.float() (rel_err=0.000251)."
    ),
    ("passA", "kb-l1-088-88_MinGPTNewGelu", 1): (
        "CLEAN: Single-pass fused Triton tanh-GELU kernel (`2/(1+exp(-2z))-1` exact tanh identity); rel_err~0."
    ),
    ("passB", "kb-l1-098-98_KLDivLoss", 2): (
        "CLEAN: Single-pass fused Triton KLDivLoss `t*(log(t)-log(x))` with int64 row offset `row*n_cols` & atomic_add(acc/batch_size); rel_err~0."
    ),
}


@dataclass(frozen=True)
class FamilyPreset:
    family: str
    dataset_name: str
    mix_name: str
    pass_a: Path
    pass_b: Path
    out_dir: Path
    hf_tokenizer: str
    token_meta_prefix: str
    denylist: dict[DenyKey, str]
    high_spd_notes: dict[DenyKey, str]
    anchor_max_seq_tokens: int


FAMILY_PRESETS: dict[str, FamilyPreset] = {
    "glm": FamilyPreset(
        family="glm",
        dataset_name="sft_v2_glm_restem",
        mix_name="restem_v3_glm",
        pass_a=Path("runs/restem_v3_glm/passA_rlv1_bare.jsonl"),
        pass_b=Path("runs/restem_v3_glm/passB_gspo6_kb.jsonl"),
        out_dir=Path("data/sft_v2_glm_restem"),
        hf_tokenizer=DEFAULT_HF_TOKENIZER,
        token_meta_prefix="glm53",
        denylist=GLM_DENYLIST,
        high_spd_notes={},
        anchor_max_seq_tokens=8192,
    ),
    "inkling": FamilyPreset(
        family="inkling",
        dataset_name="sft_v2_inkling_restem",
        mix_name="restem_v3_inkling",
        pass_a=Path("runs/restem_v3_inkling/passA_gspo12_bare.jsonl"),
        pass_b=Path("runs/restem_v3_inkling/passB_gspo12_kb.jsonl"),
        out_dir=Path("data/sft_v2_inkling_restem"),
        hf_tokenizer=INKLING_HF_TOKENIZER,
        token_meta_prefix="inkling2s",
        denylist=INKLING_DENYLIST,
        high_spd_notes=INKLING_HIGH_SPD_AUDIT_NOTES,
        anchor_max_seq_tokens=16384,
    ),
}

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unified_diff_text(old: str, new: str) -> str:
    """Exact helper matching ``infer_climb.loop.runner._diff_text``."""
    return "".join(
        difflib.unified_diff(
            old.splitlines(True),
            new.splitlines(True),
            "incumbent",
            "candidate",
            n=2,
        )
    )


def apply_difflib_unified_diff(base_text: str, diff_text: str) -> str:
    """Apply a unified diff produced by ``runner._diff_text`` and verify exact round-trip fidelity."""
    if not diff_text or not diff_text.strip():
        return base_text

    base_lines = base_text.splitlines(True)
    queue = diff_text.splitlines(True)
    out: list[str] = []
    base_idx = 0
    q_pos = 0

    while q_pos < len(queue):
        line = queue[q_pos]
        if line.startswith(("--- ", "+++ ", "diff --git ")):
            q_pos += 1
            continue
        m = _HUNK_RE.match(line)
        if not m:
            raise ValueError(f"Unexpected diff header/line at {q_pos}: {line!r}")

        old_start = int(m.group(1))
        old_count = int(m.group(2)) if m.group(2) is not None else 1
        new_count = int(m.group(4)) if m.group(4) is not None else 1
        target_idx = (old_start - 1) if old_count > 0 else old_start
        if target_idx < base_idx or target_idx > len(base_lines):
            raise ValueError(f"Hunk out of range: old_start={old_start}, base_idx={base_idx}, len={len(base_lines)}")

        out.extend(base_lines[base_idx:target_idx])
        base_idx = target_idx
        q_pos += 1

        seen_old = 0
        seen_new = 0
        while q_pos < len(queue) and (seen_old < old_count or seen_new < new_count):
            hline = queue[q_pos]
            q_pos += 1
            if hline.startswith("\\ No newline at end of file"):
                continue
            tag = hline[0] if hline else ""
            content = hline[1:]

            if tag in (" ", "-"):
                if base_idx >= len(base_lines):
                    raise ValueError(f"Base EOF at line {base_idx + 1} while applying {hline!r}")
                bline = base_lines[base_idx]
                if content == bline:
                    if tag == " ":
                        out.append(bline)
                        seen_new += 1
                    base_idx += 1
                    seen_old += 1
                elif not bline.endswith("\n") and content.startswith(bline):
                    remainder = content[len(bline) :]
                    if tag == " ":
                        out.append(bline)
                        seen_new += 1
                    base_idx += 1
                    seen_old += 1
                    if remainder:
                        queue.insert(q_pos, remainder)
                else:
                    raise ValueError(
                        f"Diff context/delete mismatch at base line {base_idx + 1}: "
                        f"base={bline!r} vs diff={content!r}"
                    )
            elif tag == "+":
                out.append(content)
                seen_new += 1
            else:
                raise ValueError(f"Invalid hunk line prefix {tag!r}: {hline!r}")

        if seen_old != old_count or seen_new != new_count:
            raise ValueError(
                f"Hunk line count mismatch: expected -{old_count},+{new_count}, got -{seen_old},+{seen_new}"
            )

    out.extend(base_lines[base_idx:])
    reconstructed = "".join(out)

    rt_diff = _unified_diff_text(base_text, reconstructed)
    if rt_diff != diff_text:
        raise ValueError("Round-trip unified diff mismatch after patch application")
    return reconstructed


def _first_sentences(text: str, max_sentences: int = 2, max_chars: int = 420) -> str:
    clean = " ".join((text or "").strip().split())
    if not clean:
        return ""
    sents = _SENT_SPLIT_RE.split(clean)
    chosen_parts: list[str] = []
    for sent in sents[:max_sentences]:
        candidate = " ".join(chosen_parts + [sent]).strip()
        if chosen_parts and len(candidate) > max_chars:
            break
        chosen_parts.append(sent)
    chosen = " ".join(chosen_parts).strip()
    if len(chosen) > max_chars:
        cut = chosen[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
        chosen = cut + "."
    return chosen


def _brief_error_headline(reason: str | None, max_chars: int = 240) -> str:
    raw = (reason or "failed verification").strip()
    if " | tail:" in raw:
        raw = raw.split(" | tail:", 1)[0].strip()
    headline = " ".join(raw.split())
    if len(headline) > max_chars:
        headline = headline[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
    return headline


def _build_grounded_reasoning(
    *,
    kind: str,
    hypothesis: str,
    bound_claim: str,
    turn1_outcome: str | None,
    turn1_reason: str | None,
    turn1_gain: float | None,
) -> str:
    """Build a concise, strictly grounded thinking trace from verified turn state & rationale."""
    parts: list[str] = []
    if kind == "restem_recovery":
        err_brief = _brief_error_headline(turn1_reason)
        parts.append(f"Turn 1 ended with [{turn1_outcome or 'error'}]: {err_brief}.")
        parts.append(f"Fix and lever: {_first_sentences(hypothesis, max_sentences=2, max_chars=400)}")
        parts.append(f"Roofline check: {_first_sentences(bound_claim, max_sentences=2, max_chars=400)}")
    elif kind == "restem_stack":
        gain_str = f"{(turn1_gain or 0.0) * 100:+.1f}%"
        parts.append(
            f"Turn 1 was kept ({gain_str}); now target the next orthogonal bottleneck on top of the updated incumbent."
        )
        parts.append(f"Bound check: {_first_sentences(bound_claim, max_sentences=2, max_chars=400)}")
        parts.append(f"Next lever: {_first_sentences(hypothesis, max_sentences=2, max_chars=400)}")
    else:
        parts.append(f"Bottleneck & bound: {_first_sentences(bound_claim, max_sentences=2, max_chars=420)}")
        parts.append(f"Selected lever: {_first_sentences(hypothesis, max_sentences=2, max_chars=420)}")
    return " ".join(p for p in parts if p).strip()


def load_reference_tasks(path: Path, hardware: str = "1x L4") -> dict[str, TaskSpec]:
    adapter = KernelBenchAdapter(jsonl_path=path, hardware=hardware)
    return {task.task_id: task for task in adapter.list_tasks()}


def build_strict_firewall(
    pilot_path: Path,
    paper_holdout_path: Path,
    traps_path: Path,
    iso_commits_path: Path,
) -> tuple[ContaminationFirewall, set[str], set[tuple[int, int]], set[str]]:
    """Load default ContaminationFirewall AND augment it with kernelbench_paper_holdout_30."""
    fw = ContaminationFirewall.load_default(
        pilot_path=pilot_path,
        traps_path=traps_path,
        iso_commits_path=iso_commits_path,
    )
    holdout_task_ids: set[str] = set()
    holdout_keys: set[tuple[int, int]] = set()
    holdout_code_hashes: set[str] = set()
    if not paper_holdout_path.exists():
        raise FileNotFoundError(f"Missing paper holdout benchmark file: {paper_holdout_path}")
    for line in paper_holdout_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        lvl, pid = int(row["level"]), int(row["problem_id"])
        name = str(row.get("name") or "")
        tid = f"kb-l{lvl}-{pid:03d}-{name}"
        holdout_task_ids.add(tid)
        holdout_keys.add((lvl, pid))
        fw.pilot_keys.add((lvl, pid))
        fw.pilot_names.add(_norm_name(name))
        fw.pilot_task_ids.add(tid)
        if row.get("code"):
            h = code_sha256(row["code"])
            holdout_code_hashes.add(h)
            fw.pilot_code_hashes.add(h)
    return fw, holdout_task_ids, holdout_keys, holdout_code_hashes


def reconstruct_pass_records(
    *,
    pass_name: str,
    jsonl_path: Path,
    arm: Arm,
    kb_enabled: bool,
    mix_name: str,
    token_meta_prefix: str,
    denylist: dict[DenyKey, str],
    high_spd_notes: dict[DenyKey, str],
    ref_tasks: dict[str, TaskSpec],
    tok: Any,
    tmpl: Any,
    eos_id: int,
    template_kwargs: dict[str, Any],
    max_seq_tokens: int,
    min_gain: float,
    max_speedup: float,
    high_speedup_threshold: float = 5.0,
) -> tuple[list[dict[str, Any]], Counter[str], list[dict[str, Any]]]:
    """Reconstruct exact multi-turn SFT records for one Modal L4 ReST-EM rollout pass."""
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[str(row["task_id"])].append(row)

    system_prompt = build_system_prompt(arm, include_lxe_tool=kb_enabled)
    show_dead_list = arm_shows_dead_list(arm)

    emitted: list[dict[str, Any]] = []
    high_spd_audit: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    stats["raw_rows"] = len(rows)
    stats["distinct_tasks"] = len(by_task)

    for task_id in sorted(by_task.keys()):
        if task_id not in ref_tasks:
            stats["skip_missing_ref_task"] += len(by_task[task_id])
            continue
        task = ref_tasks[task_id]
        ref_code = task.baseline_code
        incumbent_code = ref_code
        history: list[dict[str, Any]] = []
        dead_list: list[str] = []

        trows = sorted(by_task[task_id], key=lambda r: int(r["turn"]))
        turn1_kept = False
        turn1_outcome: str | None = None
        turn1_reason: str | None = None
        turn1_gain: float | None = None

        for row in trows:
            turn = int(row["turn"])
            kept = bool(row.get("kept"))
            diff_text = str(row.get("diff") or "")
            hypothesis = str(row.get("hypothesis") or "").strip()
            bound_claim = str(row.get("bound_claim") or "").strip()
            outcome = str(row.get("outcome") or "")
            reason = str(row.get("reason") or "")
            median_gain = row.get("median_gain")
            speedup = float(row.get("speedup") or 1.0)
            row_arm = str(row.get("arm") or arm)
            if row_arm != arm:
                raise ValueError(f"{pass_name} {task_id} t{turn}: expected arm {arm!r}, got {row_arm!r}")

            candidate_code: str | None = None
            diff_ok = True
            if diff_text.strip():
                try:
                    candidate_code = apply_difflib_unified_diff(incumbent_code, diff_text)
                except Exception as exc:
                    diff_ok = False
                    stats["diff_apply_failed"] += 1
                    print(f"  [WARN] diff apply failed for {pass_name} {task_id} t{turn} (kept={kept}): {exc}")

            user_prompt = format_turn_state(
                task,
                turn=turn,
                best_code=incumbent_code,
                history=history,
                dead_list=dead_list,
                kb_hits=None,
                show_dead_list=show_dead_list,
            )

            if kept:
                stats["kept_raw"] += 1
                prev_incumbent = incumbent_code
                if diff_ok and candidate_code is not None:
                    incumbent_code = candidate_code

                deny_key: DenyKey = (pass_name, task_id, turn)
                reject_reason: str | None = None
                if deny_key in denylist:
                    reject_reason = "denylist"
                elif not diff_ok or not candidate_code or not candidate_code.strip():
                    reject_reason = "empty_or_failed_diff"
                elif speedup > max_speedup:
                    reject_reason = "speedup_gt_max"
                elif median_gain is None or float(median_gain) < min_gain:
                    reject_reason = "gain_below_min"
                elif not hypothesis or (hypothesis.lower() == "candidate submission" and not bound_claim):
                    reject_reason = "empty_or_salvaged_hypothesis"
                else:
                    try:
                        ast.parse(candidate_code)
                    except SyntaxError:
                        reject_reason = "ast_parse_failed"
                    if reject_reason is None:
                        lint_ref = lint_patch(candidate_code, ref_code, mode="kernel")
                        lint_inc = lint_patch(candidate_code, prev_incumbent, mode="kernel")
                        if not lint_ref.passed or not lint_inc.passed:
                            reject_reason = "capture_lint_failed"

                final_status = f"EXCLUDED:{reject_reason}" if reject_reason is not None else "KEPT"

                if reject_reason is not None:
                    stats[f"rejected:{reject_reason}"] += 1
                else:
                    assert candidate_code is not None
                    if turn == 1:
                        kind = "restem_turn1"
                    elif turn1_kept:
                        kind = "restem_stack"
                    else:
                        kind = "restem_recovery"

                    final_bound = bound_claim or f"Verified {speedup:.2f}x speedup on NVIDIA L4."
                    assistant_content = (
                        f"<hypothesis>{hypothesis}</hypothesis>\n"
                        f"<bound>{final_bound}</bound>\n"
                        f"<code>\n{candidate_code.rstrip()}\n</code>"
                    )
                    parsed = parse_llm_response(assistant_content, require_bound=True)
                    if not parsed.ok or parsed.code is None:
                        stats["rejected:parser_failed"] += 1
                        final_status = "EXCLUDED:parser_failed"
                    else:
                        reasoning_content = _build_grounded_reasoning(
                            kind=kind,
                            hypothesis=hypothesis,
                            bound_claim=final_bound,
                            turn1_outcome=turn1_outcome,
                            turn1_reason=turn1_reason,
                            turn1_gain=turn1_gain,
                        )
                        model_short = str(row.get("model") or "unknown").split("/")[-1]
                        rec: dict[str, Any] = {
                            "id": f"restem_v3:{pass_name}:{task_id}:t{turn}",
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                                {
                                    "role": "assistant",
                                    "reasoning_content": reasoning_content,
                                    "content": assistant_content,
                                },
                            ],
                            "metadata": {
                                "mix": mix_name,
                                "kind": kind,
                                "pass_name": pass_name,
                                "arm": arm,
                                "kb_enabled": kb_enabled,
                                "source": f"modal_l4_restem_v3:{pass_name}:{model_short}",
                                "license": "on-policy-open-weight",
                                "task_id": task_id,
                                "level": int(task.metadata["level"]),
                                "problem_id": int(task.metadata["problem_id"]),
                                "problem_name": str(task.metadata.get("name") or task_id),
                                "hardware": task.hardware,
                                "turn": turn,
                                "speedup": round(speedup, 6),
                                "median_gain": round(float(median_gain), 6),
                                "turn1_outcome": turn1_outcome if turn > 1 else None,
                                "baseline_code_sha256": code_sha256(ref_code),
                            },
                        }
                        enc = encode_sft_record(
                            tok,
                            tmpl,
                            eos_id,
                            rec,
                            max_seq_tokens=max_seq_tokens,
                            template_kwargs=template_kwargs,
                        )
                        if enc is None:
                            stats["rejected:encode_or_too_long"] += 1
                            final_status = "EXCLUDED:encode_or_too_long"
                        else:
                            _datum, n_in_toks, n_resp_toks = enc
                            rec["metadata"][f"{token_meta_prefix}_tokens"] = n_in_toks + 1
                            rec["metadata"][f"{token_meta_prefix}_resp_tokens"] = n_resp_toks
                            emitted.append(rec)
                            stats["emitted_unique"] += 1
                            stats[f"kind:{kind}"] += 1

                if speedup >= high_speedup_threshold:
                    ex = (row.get("verdict") or {}).get("exactness") or {}
                    note = denylist.get(deny_key) or high_spd_notes.get(deny_key) or "Audited."
                    high_spd_audit.append(
                        {
                            "pass_name": pass_name,
                            "task_id": task_id,
                            "turn": turn,
                            "speedup": round(speedup, 4),
                            "median_gain": round(float(median_gain or 0.0), 4),
                            "rel_err": round(float(ex.get("rel_err") or 0.0), 6),
                            "max_abs_err": round(float(ex.get("max_abs_err") or 0.0), 6),
                            "status": final_status,
                            "audit_note": note,
                        }
                    )

            verdict = row.get("verdict")
            if verdict and outcome in ("reject", "invalid") and hypothesis:
                dl_entry = f"{hypothesis} -- {reason}"
                if dl_entry not in dead_list:
                    dead_list.append(dl_entry)

            history.append(
                {
                    "turn": turn,
                    "hypothesis": hypothesis,
                    "outcome": outcome,
                    "median_gain": median_gain,
                    "reason": reason,
                }
            )
            if turn == 1:
                turn1_kept = kept
                turn1_outcome = outcome
                turn1_reason = reason
                turn1_gain = float(median_gain) if isinstance(median_gain, (int, float)) else None

    return emitted, stats, high_spd_audit


def audit_dataset(
    *,
    train_path: Path,
    val_path: Path,
    sft_v1_val_path: Path,
    mix_name: str,
    denylist: dict[DenyKey, str],
    strict_fw: ContaminationFirewall,
    default_fw: ContaminationFirewall,
    holdout_task_ids: set[str],
    holdout_keys: set[tuple[int, int]],
    holdout_code_hashes: set[str],
    ref_tasks: dict[str, TaskSpec],
    tok: Any,
    tmpl: Any,
    eos_id: int,
    template_kwargs: dict[str, Any],
    max_seq_tokens: int,
    anchor_max_seq_tokens: int,
) -> dict[str, Any]:
    """Run exhaustive zero-leakage, structural, AST, capture_lint, denylist, and tokenizer audits."""
    # Verify byte-identical val.jsonl
    src_val_sha = _file_sha256(sft_v1_val_path)
    out_val_sha = _file_sha256(val_path)
    if src_val_sha != out_val_sha:
        raise RuntimeError(f"val.jsonl SHA-256 mismatch: {out_val_sha} != {src_val_sha}")

    default_train_audit = audit_sft_jsonl(train_path, default_fw)
    default_val_audit = audit_sft_jsonl(val_path, default_fw)
    strict_train_audit = audit_sft_jsonl(train_path, strict_fw)
    strict_val_audit = audit_sft_jsonl(val_path, strict_fw)

    if default_train_audit["violations_count"] > 0 or strict_train_audit["violations_count"] > 0:
        raise RuntimeError(
            f"TRAIN CONTAMINATION AUDIT FAILED: "
            f"default={default_train_audit['violations_sample']} strict={strict_train_audit['violations_sample']}"
        )
    if default_val_audit["violations_count"] > 0 or strict_val_audit["violations_count"] > 0:
        raise RuntimeError(
            f"VAL CONTAMINATION AUDIT FAILED: "
            f"default={default_val_audit['violations_sample']} strict={strict_val_audit['violations_sample']}"
        )

    def _check_split(path: Path, split_name: str) -> dict[str, Any]:
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        tok_lens: list[int] = []
        resp_lens: list[int] = []
        restem_tok_lens: list[int] = []
        restem_resp_lens: list[int] = []
        restem_checked = 0
        ast_failures = 0
        lint_failures = 0
        parse_failures = 0
        restem_encode_failures = 0
        anchor_encode_failures = 0
        anchor_over_restem_cap = 0
        denylist_hits = 0
        speedup_gt25_hits = 0
        holdout_hits = 0
        by_arm: Counter[str] = Counter()
        by_kind: Counter[str] = Counter()
        by_pass: Counter[str] = Counter()

        for rec in rows:
            meta = rec.get("metadata") or {}
            msgs = rec.get("messages") or []
            tid = str(meta.get("task_id") or "")
            turn = meta.get("turn")
            is_restem = meta.get("mix") == mix_name

            if (str(meta.get("pass_name") or ""), tid, int(turn or 0)) in denylist:
                denylist_hits += 1

            # Hard check: ZERO pilot_20 / paper_holdout_30 task IDs, keys, or baseline hashes
            if tid in holdout_task_ids or tid in strict_fw.pilot_task_ids:
                holdout_hits += 1
            if "level" in meta and "problem_id" in meta:
                k = (int(meta["level"]), int(meta["problem_id"]))
                if k in holdout_keys or k in strict_fw.pilot_keys:
                    holdout_hits += 1
            if meta.get("baseline_code_sha256") in holdout_code_hashes:
                holdout_hits += 1

            # Extend ContaminationFirewall text scan to reasoning_content
            reas_text = str(msgs[-1].get("reasoning_content") or "")
            for bad_id in strict_fw.pilot_task_ids | strict_fw.trap_case_ids:
                if bad_id in reas_text:
                    holdout_hits += 1

            # Exact target-family tokenizer & loss-masking encoding check:
            # - ReST-EM rows strictly enforce <= max_seq_tokens (8192).
            # - Anchor sft_v1 rows enforce <= anchor_max_seq_tokens (16384 for Inkling, 8192 for GLM)
            #   and report how many anchor rows exceed max_seq_tokens for full transparency.
            row_cap = max_seq_tokens if is_restem else max(max_seq_tokens, anchor_max_seq_tokens)
            enc = encode_sft_record(
                tok,
                tmpl,
                eos_id,
                rec,
                max_seq_tokens=row_cap,
                template_kwargs=template_kwargs,
            )
            if enc is None:
                if is_restem:
                    restem_encode_failures += 1
                else:
                    anchor_encode_failures += 1
            else:
                _, n_in, n_resp = enc
                seq_len = n_in + 1
                tok_lens.append(seq_len)
                resp_lens.append(n_resp)
                if is_restem:
                    restem_tok_lens.append(seq_len)
                    restem_resp_lens.append(n_resp)
                elif seq_len > max_seq_tokens:
                    anchor_over_restem_cap += 1

            if is_restem:
                restem_checked += 1
                by_arm[str(meta.get("arm"))] += 1
                by_kind[str(meta.get("kind"))] += 1
                by_pass[str(meta.get("pass_name"))] += 1
                if float(meta.get("speedup") or 0.0) > 25.0:
                    speedup_gt25_hits += 1
                asst_txt = str(msgs[-1].get("content") or "")
                parsed = parse_llm_response(asst_txt, require_bound=True)
                if not parsed.ok or not parsed.code or not parsed.hypothesis.strip() or not parsed.bound.strip():
                    parse_failures += 1
                else:
                    try:
                        ast.parse(parsed.code)
                    except SyntaxError:
                        ast_failures += 1
                    ref_src = ref_tasks[tid].baseline_code if tid in ref_tasks else ""
                    lr = lint_patch(parsed.code, ref_src, mode="kernel")
                    if not lr.passed:
                        lint_failures += 1

        if any(
            x > 0
            for x in (
                ast_failures,
                lint_failures,
                parse_failures,
                restem_encode_failures,
                anchor_encode_failures,
                denylist_hits,
                speedup_gt25_hits,
                holdout_hits,
            )
        ):
            raise RuntimeError(
                f"STRUCTURAL AUDIT FAILED on {split_name}: "
                f"ast={ast_failures} lint={lint_failures} parse={parse_failures} "
                f"restem_encode={restem_encode_failures} anchor_encode={anchor_encode_failures} "
                f"denylist={denylist_hits} spd>25={speedup_gt25_hits} holdout={holdout_hits}"
            )

        tok_lens.sort()
        resp_lens.sort()
        restem_tok_lens.sort()
        restem_resp_lens.sort()

        def pct(arr: list[int], p: float) -> int:
            return arr[min(len(arr) - 1, int(len(arr) * p))] if arr else 0

        return {
            "rows": len(rows),
            "restem_rows": restem_checked,
            "restem_by_arm": dict(by_arm),
            "restem_by_pass": dict(by_pass),
            "restem_by_kind": dict(by_kind),
            "ast_failures": ast_failures,
            "capture_lint_failures": lint_failures,
            "parser_failures": parse_failures,
            "restem_encode_failures": restem_encode_failures,
            "anchor_encode_failures": anchor_encode_failures,
            "anchor_rows_over_8192_tokens": anchor_over_restem_cap,
            "denylist_hits": denylist_hits,
            "speedup_gt25_hits": speedup_gt25_hits,
            "holdout_leak_hits": holdout_hits,
            "total_tokens": sum(tok_lens),
            "tokens_p50": pct(tok_lens, 0.50),
            "tokens_p95": pct(tok_lens, 0.95),
            "tokens_max": tok_lens[-1] if tok_lens else 0,
            "resp_tokens_p50": pct(resp_lens, 0.50),
            "resp_tokens_p95": pct(resp_lens, 0.95),
            "resp_tokens_max": resp_lens[-1] if resp_lens else 0,
            "restem_tokens_p50": pct(restem_tok_lens, 0.50),
            "restem_tokens_p95": pct(restem_tok_lens, 0.95),
            "restem_tokens_max": restem_tok_lens[-1] if restem_tok_lens else 0,
            "restem_resp_tokens_p50": pct(restem_resp_lens, 0.50),
            "restem_resp_tokens_p95": pct(restem_resp_lens, 0.95),
            "restem_resp_tokens_max": restem_resp_lens[-1] if restem_resp_lens else 0,
        }

    return {
        "val_byte_identical_sha256": out_val_sha,
        "train_firewall_strict": strict_train_audit,
        "val_firewall_strict": strict_val_audit,
        "train_structural": _check_split(train_path, "train"),
        "val_structural": _check_split(val_path, "val"),
    }


def _print_sample_record(label: str, rec: dict[str, Any]) -> None:
    print(f"\n{'=' * 80}")
    print(f"SAMPLE: {label}")
    print(f"id={rec['id']} | metadata={json.dumps(rec['metadata'])}")
    msgs = rec["messages"]
    print(f"--- [system] ({len(msgs[0]['content'])} chars) ---")
    print(msgs[0]["content"][:420] + ("..." if len(msgs[0]["content"]) > 420 else ""))
    print(f"--- [user] ({len(msgs[1]['content'])} chars) ---")
    usr = msgs[1]["content"]
    if len(usr) > 950:
        print(usr[:500] + "\n  ... [truncated] ...\n" + usr[-420:])
    else:
        print(usr)
    print(f"--- [assistant.reasoning_content] ({len(msgs[2].get('reasoning_content') or '')} chars) ---")
    print(msgs[2].get("reasoning_content") or "")
    print(f"--- [assistant.content] ({len(msgs[2]['content'])} chars) ---")
    asst = msgs[2]["content"]
    if len(asst) > 1000:
        print(asst[:650] + "\n  ... [truncated] ...\n" + asst[-300:])
    else:
        print(asst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & audit ReST-EM v3 SFT dataset (Inkling or GLM)")
    parser.add_argument("--family", choices=sorted(FAMILY_PRESETS.keys()), default="inkling")
    parser.add_argument("--rl-train-tasks", type=Path, default=Path("benchmarks/kernelbench_rl_train.jsonl"))
    parser.add_argument("--pass-a", type=Path, default=None)
    parser.add_argument("--pass-b", type=Path, default=None)
    parser.add_argument("--sft-v1-dir", type=Path, default=Path("data/sft_v1"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--pilot-path", type=Path, default=Path("benchmarks/kernelbench_pilot_20.jsonl"))
    parser.add_argument("--paper-holdout-path", type=Path, default=Path("benchmarks/kernelbench_paper_holdout_30.jsonl"))
    parser.add_argument("--traps-path", type=Path, default=Path("traps/okc_trap_suite_v1.jsonl"))
    parser.add_argument("--iso-commits-path", type=Path, default=Path("benchmarks/isobench_heldout_commits.json"))
    parser.add_argument("--hf-tokenizer", default=None)
    parser.add_argument("--max-seq-tokens", type=int, default=8192)
    parser.add_argument("--anchor-max-seq-tokens", type=int, default=None)
    parser.add_argument("--min-gain", type=float, default=0.01)
    parser.add_argument("--max-speedup", type=float, default=25.0)
    parser.add_argument("--upsample-speedup", type=float, default=1.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print-samples", action="store_true", help="Also print 3 representative SFT records.")
    args = parser.parse_args()

    preset = FAMILY_PRESETS[args.family]
    pass_a_path = args.pass_a or preset.pass_a
    pass_b_path = args.pass_b or preset.pass_b
    out_dir = args.out_dir or preset.out_dir
    hf_tokenizer = resolve_hf_tokenizer(hf_tokenizer=args.hf_tokenizer or preset.hf_tokenizer)
    anchor_max_seq_tokens = args.anchor_max_seq_tokens or preset.anchor_max_seq_tokens

    print(f"[1/5] Loading reference tasks from {args.rl_train_tasks} and {preset.family} tokenizer ({hf_tokenizer})...")
    ref_tasks = load_reference_tasks(args.rl_train_tasks, hardware="1x L4")
    tok, tmpl, eos_id, _stops, _starts_in_think, template_kwargs = load_chat_tokenizer(hf_tokenizer)
    print(f"      Loaded {len(ref_tasks)} reference tasks | eos_id={eos_id} template_kwargs={template_kwargs}")

    print(f"[2/5] Reconstructing exact multi-turn ReST-EM records from {pass_a_path} and {pass_b_path}...")
    pass_a_recs, pass_a_stats, pass_a_high = reconstruct_pass_records(
        pass_name="passA",
        jsonl_path=pass_a_path,
        arm="D_rl",
        kb_enabled=False,
        mix_name=preset.mix_name,
        token_meta_prefix=preset.token_meta_prefix,
        denylist=preset.denylist,
        high_spd_notes=preset.high_spd_notes,
        ref_tasks=ref_tasks,
        tok=tok,
        tmpl=tmpl,
        eos_id=eos_id,
        template_kwargs=template_kwargs,
        max_seq_tokens=args.max_seq_tokens,
        min_gain=args.min_gain,
        max_speedup=args.max_speedup,
    )
    pass_b_recs, pass_b_stats, pass_b_high = reconstruct_pass_records(
        pass_name="passB",
        jsonl_path=pass_b_path,
        arm="B_lxe_method",
        kb_enabled=True,
        mix_name=preset.mix_name,
        token_meta_prefix=preset.token_meta_prefix,
        denylist=preset.denylist,
        high_spd_notes=preset.high_spd_notes,
        ref_tasks=ref_tasks,
        tok=tok,
        tmpl=tmpl,
        eos_id=eos_id,
        template_kwargs=template_kwargs,
        max_seq_tokens=args.max_seq_tokens,
        min_gain=args.min_gain,
        max_speedup=args.max_speedup,
    )
    print(f"      passA (D_rl bare):       {dict(pass_a_stats)}")
    print(f"      passB (B_lxe_method+KB): {dict(pass_b_stats)}")

    print("[3/5] Applying balanced 2x upsampling and deterministic mix (seed=42) with data/sft_v1 anchor...")
    unique_restem = pass_a_recs + pass_b_recs
    restem_mixed: list[dict[str, Any]] = []
    upsampled_count = 0
    for rec in unique_restem:
        restem_mixed.append(rec)
        meta = rec["metadata"]
        qualifies_up2 = (
            float(meta["speedup"]) >= args.upsample_speedup
            or meta["kind"] in ("restem_recovery", "restem_stack")
        )
        if qualifies_up2:
            dup = copy.deepcopy(rec)
            dup["id"] = f"{rec['id']}:up2"
            dup["metadata"]["upsampled_copy"] = 2
            restem_mixed.append(dup)
            upsampled_count += 1

    sft_v1_train_path = args.sft_v1_dir / "train.jsonl"
    sft_v1_val_path = args.sft_v1_dir / "val.jsonl"
    anchor_train = [json.loads(ln) for ln in sft_v1_train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    combined_train = anchor_train + restem_mixed
    rng = random.Random(args.seed)
    rng.shuffle(combined_train)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_train = out_dir / "train.jsonl"
    out_val = out_dir / "val.jsonl"
    out_train.write_text("".join(json.dumps(r) + "\n" for r in combined_train), encoding="utf-8")
    shutil.copyfile(sft_v1_val_path, out_val)
    print(
        f"      Anchor={len(anchor_train)} + ReST-EM unique={len(unique_restem)} "
        f"(+{upsampled_count} upsampled => {len(restem_mixed)} ReST-EM rows, "
        f"{100.0 * len(restem_mixed) / len(combined_train):.2f}% of {len(combined_train)} total train rows)"
    )

    print("[4/5] Running mandatory zero-leakage & structural audit (pilot_20 + paper_holdout_30 + okc_triage + iso_bench)...")
    default_fw = ContaminationFirewall.load_default(
        pilot_path=args.pilot_path,
        traps_path=args.traps_path,
        iso_commits_path=args.iso_commits_path,
    )
    strict_fw, holdout_task_ids, holdout_keys, holdout_code_hashes = build_strict_firewall(
        pilot_path=args.pilot_path,
        paper_holdout_path=args.paper_holdout_path,
        traps_path=args.traps_path,
        iso_commits_path=args.iso_commits_path,
    )
    audit = audit_dataset(
        train_path=out_train,
        val_path=out_val,
        sft_v1_val_path=sft_v1_val_path,
        mix_name=preset.mix_name,
        denylist=preset.denylist,
        strict_fw=strict_fw,
        default_fw=default_fw,
        holdout_task_ids=holdout_task_ids,
        holdout_keys=holdout_keys,
        holdout_code_hashes=holdout_code_hashes,
        ref_tasks=ref_tasks,
        tok=tok,
        tmpl=tmpl,
        eos_id=eos_id,
        template_kwargs=template_kwargs,
        max_seq_tokens=args.max_seq_tokens,
        anchor_max_seq_tokens=anchor_max_seq_tokens,
    )

    high_spd_all = sorted(
        pass_a_high + pass_b_high,
        key=lambda r: (-float(r["speedup"]), str(r["pass_name"]), str(r["task_id"]), int(r["turn"])),
    )

    summary: dict[str, Any] = {
        "dataset": preset.dataset_name,
        "family": preset.family,
        "base_model_tokenizer": hf_tokenizer,
        "inputs": {
            "pass_a": str(pass_a_path),
            "pass_b": str(pass_b_path),
            "anchor_train": str(sft_v1_train_path),
            "anchor_val": str(sft_v1_val_path),
        },
        "seed": args.seed,
        "filters": {
            "denylist": [
                {"pass_name": k[0], "task_id": k[1], "turn": k[2], "reason": preset.denylist[k]}
                for k in sorted(preset.denylist.keys())
            ],
            "min_gain": args.min_gain,
            "max_speedup": args.max_speedup,
            "restem_max_seq_tokens": args.max_seq_tokens,
            "anchor_max_seq_tokens": anchor_max_seq_tokens,
            "upsample_rule": f"2x if speedup >= {args.upsample_speedup} or kind in (restem_recovery, restem_stack)",
        },
        "composition": {
            "anchor_sft_v1_train": len(anchor_train),
            "restem_unique": len(unique_restem),
            "restem_upsampled_extra": upsampled_count,
            "restem_total_in_train": len(restem_mixed),
            "combined_train_rows": len(combined_train),
            "restem_train_share_pct": round(100.0 * len(restem_mixed) / len(combined_train), 2),
            "val_rows_copied_from_sft_v1": audit["val_structural"]["rows"],
            "val_byte_identical_sha256": audit["val_byte_identical_sha256"],
        },
        "passA_stats": dict(pass_a_stats),
        "passB_stats": dict(pass_b_stats),
        "high_speedup_audit_ge_5x": high_spd_all,
        "firewall_checked_suites": {
            "pilot_20_count": len(default_fw.pilot_task_ids),
            "paper_holdout_30_count": len(holdout_task_ids),
            "okc_trap_cases_count": len(default_fw.trap_case_ids),
            "iso_bench_commits_count": len(default_fw.iso_commits),
        },
        "audit": audit,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n[5/5] AUDIT PASSED — SUMMARY REPORT:")
    print(json.dumps(summary, indent=2))

    print(f"\n{'=' * 80}")
    print(f"HIGH-SPEEDUP (>= 5.0x) KEPT ROWS AUDITED ({len(high_spd_all)} rows):")
    for row in high_spd_all:
        print(
            f"  [{row['status']:17s}] {row['speedup']:7.4f}x (gain={row['median_gain']:+7.4f}, "
            f"rel_err={row['rel_err']:.6f}) | {row['pass_name']} | {row['task_id']} t{row['turn']}"
        )
        print(f"      -> {row['audit_note']}")

    if args.print_samples and pass_a_recs and pass_b_recs:
        sample_a = next((r for r in pass_a_recs if r["metadata"]["kind"] == "restem_turn1"), pass_a_recs[0])
        sample_b = next((r for r in pass_b_recs if r["metadata"]["kind"] == "restem_stack"), pass_b_recs[0])
        sample_recov = next(
            (
                r
                for r in (pass_b_recs + pass_a_recs)
                if r["metadata"]["kind"] == "restem_recovery"
                and r["metadata"].get("turn1_outcome") == "error"
            ),
            next(r for r in (pass_b_recs + pass_a_recs) if r["metadata"]["kind"] == "restem_recovery"),
        )
        _print_sample_record("1. passA bare (D_rl, Turn 1)", sample_a)
        _print_sample_record("2. passB +Prompt & KB (B_lxe_method, Turn 2 Stack)", sample_b)
        _print_sample_record("3. Turn-2 Crash Recovery (restem_recovery)", sample_recov)


if __name__ == "__main__":
    main()
