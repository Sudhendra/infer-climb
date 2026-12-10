"""Unified builder, grounded diff annotator, token-length filter, and auditor for infer-climb-sft-v1.

Assembles all 100% ToS-clean, leak-free data sources into Fireworks-ready SFT JSONL:
  - Mix 1 (``kernel_chains``): verified GPUMODE/kernelbot-data + capped muse-spark/kernels
    speedup transitions and bug->fix recovery pairs, annotated with grounded roofline
    ``<think>`` / ``<hypothesis>`` / ``<bound>`` and formatted in exact ``C_baked`` format.
  - Mix 2 (``star_l4``): on-policy Modal L4 verified wins + Turn-2/3 bug recoveries from
    disjoint KernelBench L1/L2/L3 ops (KB-stripped context distillation into ``C_baked``).
  - Mix 3A (``serving_diffs``): public Apache-2.0 SGLang serving unified diffs formatted in
    exact ISO-Bench-compatible ``candidate format: diff`` (``<patch>``).
  - Mix 3B (``lxe_decisions``): clean CC0 ``lxe/inference-optimization`` roofline-bound
    and wrong-regime dead-end-pruning pairs.

Enforces:
  - Hard ``ContaminationFirewall`` check (0 pilot ops, 0 trap refs, 0 Claude provenance).
  - Exact ``zai-org/GLM-5.3-Flash`` chat-template token count <= ``--max-seq-tokens`` (8192).
  - Grouped 95% / 5% train/val split by ``problem_name`` so val tests unseen problems.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import random
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from infer_climb.benchmarks.base import TaskSpec
from infer_climb.data.contamination import ContaminationFirewall, audit_sft_jsonl
from infer_climb.loop.method_prompt import build_system_prompt, format_turn_state, parse_llm_response
from infer_climb.loop.runner import OpenAICompatClient
from infer_climb.train.fireworks_smoke import load_glm_tokenizer

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
DEFAULT_MODEL = "accounts/fireworks/models/glm-5p3-flash"

ANNOTATE_SYSTEM = (
    "You are a GPU kernel and inference-systems engineer writing concise, strictly grounded "
    "optimization rationales for verified code diffs. Describe ONLY mechanisms actually present "
    "in the diff and ground your bound in the measured speedup or error. Return strict JSON only."
)

KERNEL_SPEEDUP_PROMPT = """\
Problem: {problem_name} ({hardware})
Description: {description}
Measured result: runtime improved from {before_score:.6g} to {after_score:.6g} ({speedup:.2f}x faster).

Unified diff from current best to verified faster candidate:
```diff
{diff_text}
```

Return strict JSON with keys:
- "reasoning": concise engineering analysis (90-220 words) identifying the bottleneck in the incumbent, the exact optimization lever implemented in the diff, and the arithmetic/roofline bound.
- "hypothesis": 1-2 sentences naming the single concrete optimization lever in the diff.
- "bound": 1-2 sentences giving the quantitative roofline/traffic/launch upper bound and decision rule.
"""

KERNEL_BUGFIX_PROMPT = """\
Problem: {problem_name} ({hardware})
Description: {description}
Previous attempt failed with: {error_msg}
The revised candidate passed all correctness and runtime checks (score={after_score:.6g}).

Unified diff from broken attempt to verified passing fix:
```diff
{diff_text}
```

Return strict JSON with keys:
- "reasoning": concise debugging analysis (70-180 words) pinpointing the exact root cause of the failure from the diff and explaining why the fix restores numerical/memory/compile correctness.
- "hypothesis": 1-2 sentences describing the bug fix.
- "bound": 1-2 sentences stating why fixing this failure unblocks safe benchmarking.
"""

SERVING_PATCH_PROMPT = """\
Engine: {engine} on {hardware}
Measured relative throughput score: {score:.3f}x
Launch flags:
{launch_flags}

Author engineering notes (excerpt):
{notes}

Unified diff patch:
```diff
{patch_preview}
```

Return strict JSON with keys:
- "task_description": 2-4 sentences describing the concrete serving bottleneck/goal this patch targets (do NOT copy the patch or reveal the exact answer).
- "reasoning": concise systems-engineering reasoning (90-220 words) connecting the serving bottleneck to the exact code change in the diff.
- "hypothesis": 1-2 sentences stating the optimization lever implemented in the diff.
- "bound": 1-2 sentences giving the quantitative throughput/latency bound and decision rule.
"""


def _parse_json_obj(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        if s.endswith("```"):
            s = s[:-3]
    s = s.strip()
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(s[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _make_diff(before: str, after: str, max_chars: int = 5500) -> str:
    d = "\n".join(
        difflib.unified_diff(
            before.splitlines(), after.splitlines(), fromfile="incumbent.py", tofile="candidate.py", n=2
        )
    )
    return d[:max_chars]


def _rec_key(row: dict[str, Any]) -> str:
    payload = json.dumps(
        [
            row.get("kind"),
            row.get("source"),
            row.get("problem_name"),
            hashlib.sha256((row.get("after_code") or row.get("patch") or "").encode()).hexdigest()[:16],
            hashlib.sha256((row.get("before_code") or "").encode()).hexdigest()[:16],
        ]
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def _annotate_one(
    row: dict[str, Any],
    key: str,
    client: OpenAICompatClient,
    c_baked_sys: str,
    lock: threading.Lock,
    cache_path: Path,
) -> bool:
    kind = row["kind"]
    if kind == "speedup":
        diff_text = _make_diff(row["before_code"], row["after_code"])
        if not diff_text.strip():
            return False
        prompt = KERNEL_SPEEDUP_PROMPT.format(
            problem_name=row["problem_name"],
            hardware=row.get("hardware", "NVIDIA GPU"),
            description=(row.get("description") or "")[:900],
            before_score=float(row["before_score"]),
            after_score=float(row["after_score"]),
            speedup=float(row["speedup"]),
            diff_text=diff_text,
        )
    elif kind == "bugfix":
        diff_text = _make_diff(row["before_code"], row["after_code"])
        if not diff_text.strip():
            return False
        prompt = KERNEL_BUGFIX_PROMPT.format(
            problem_name=row["problem_name"],
            hardware=row.get("hardware", "NVIDIA GPU"),
            description=(row.get("description") or "")[:900],
            error_msg=(row.get("error_msg") or "failed correctness/compile check")[:600],
            after_score=float(row.get("after_score") or 0.0),
            diff_text=diff_text,
        )
    elif kind == "serving_patch":
        prompt = SERVING_PATCH_PROMPT.format(
            engine=row.get("engine", "sglang"),
            hardware=row.get("hardware", "8xH200"),
            score=float(row.get("score") or 1.0),
            launch_flags=(row.get("launch_flags") or "")[:800],
            notes=(row.get("notes") or "")[:2000],
            patch_preview=row["patch"][:5500],
        )
    else:
        return False

    resp = client.chat(
        [{"role": "system", "content": ANNOTATE_SYSTEM}, {"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=2048,
    )
    obj = _parse_json_obj(resp.text)
    if not obj:
        return False
    reasoning = str(obj.get("reasoning") or "").strip()
    hyp = str(obj.get("hypothesis") or "").strip()
    bnd = str(obj.get("bound") or "").strip()
    if len(hyp) < 15 or len(bnd) < 15 or len(reasoning) < 30:
        return False

    if kind in ("speedup", "bugfix"):
        task = TaskSpec(
            task_id=f"kb-ext-{row['problem_name']}",
            suite="kernel_bench",
            engine="pytorch_triton_cuda",
            hardware=str(row.get("hardware") or "NVIDIA GPU"),
            description=str(row.get("description") or f"Optimize GPU kernel for {row['problem_name']}."),
            baseline_code=row["before_code"],
            higher_is_better=False,
        )
        history = (
            [
                {
                    "turn": 1,
                    "hypothesis": "previous kernel attempt",
                    "outcome": "invalid",
                    "median_gain": 0.0,
                    "reason": (row.get("error_msg") or "failed check")[:240],
                }
            ]
            if kind == "bugfix"
            else []
        )
        user_msg = format_turn_state(
            task,
            turn=2 if kind == "bugfix" else 1,
            best_code=row["before_code"],
            history=history,
            dead_list=[],
            kb_hits=None,
            show_dead_list=True,
        )
        assistant_msg = f"<hypothesis>{hyp}</hypothesis>\n<bound>{bnd}</bound>\n<code>\n{row['after_code'].rstrip()}\n</code>"
        mix = "kernel_chains"
    else:
        desc = str(obj.get("task_description") or f"Optimize {row.get('engine', 'sglang')} serving throughput.").strip()
        flags_ctx = f"Launch flags:\n{row.get('launch_flags', '')}" if row.get("launch_flags") else ""
        task = TaskSpec(
            task_id=f"serve-{row['problem_name']}",
            suite="iso_bench",
            engine=str(row.get("engine") or "sglang"),
            hardware=str(row.get("hardware") or "8xH200"),
            description=desc,
            baseline_code="",
            higher_is_better=True,
            metadata={"candidate_format": "diff", "context": flags_ctx},
        )
        user_msg = format_turn_state(
            task, turn=1, best_code="", history=[], dead_list=[], kb_hits=None, show_dead_list=True
        )
        assistant_msg = f"<hypothesis>{hyp}</hypothesis>\n<bound>{bnd}</bound>\n<patch>\n{row['patch'].rstrip()}\n</patch>"
        mix = "serving_diffs"

    sft_rec = {
        "id": f"{mix}:{key}",
        "messages": [
            {"role": "system", "content": c_baked_sys},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "reasoning_content": reasoning, "content": assistant_msg},
        ],
        "metadata": {
            "mix": mix,
            "kind": kind,
            "source": row["source"],
            "license": row["license"],
            "problem_name": row["problem_name"],
            "hardware": row.get("hardware"),
            "speedup": row.get("speedup") or row.get("score"),
        },
    }
    with lock:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a") as f:
            f.write(json.dumps(sft_rec) + "\n")
    return True


_AMD_HIP_RE = re.compile(r"__builtin_amdgcn|hipLaunchKernel|\bck::|amdgcn|\bgfx9|\bcdna|__HIP|\brocm\b", re.I)
_POPCORN_LINE_RE = re.compile(r"^[ \t]*#!POPCORN[^\n]*\n?", re.MULTILINE)
_KB_MENTION_RE = re.compile(r"knowledge\s+base|kb\s+hit|kb_query|\blxe\b", re.I)


def _strip_popcorn(text: str) -> str:
    return _POPCORN_LINE_RE.sub("", text)


def _extract_before_context_from_patch(patch: str, max_chars: int = 4500) -> str:
    """Reconstruct exact pre-patch source context lines from a unified diff (so the model never edits blind)."""
    out_lines: list[str] = []
    for ln in patch.splitlines():
        if ln.startswith("--- a/") or ln.startswith("--- "):
            out_lines.append(f"# File: {ln[4:].strip()}")
        elif ln.startswith("+++ ") or ln.startswith("diff --git "):
            continue
        elif ln.startswith("@@"):
            out_lines.append(ln)
        elif ln.startswith("+"):
            continue
        elif ln.startswith("-") or ln.startswith(" "):
            out_lines.append(ln[1:])
    return "\n".join(out_lines).strip()[:max_chars]


def _extract_patch_tag(text: str) -> str:
    m = re.search(r"<patch>\s*(.*?)\s*</patch>", text, re.DOTALL | re.I)
    return m.group(1) if m else ""


def _clean_mined_record(rec: dict[str, Any]) -> dict[str, Any] | None:
    """Post-process cached mined records: fix serving_diffs source context, drop AMD-HIP-only, strip #!POPCORN."""
    meta = rec.get("metadata") or {}
    mix = meta.get("mix")
    msgs = rec.get("messages") or []
    if len(msgs) < 3:
        return None
    if len(str(msgs[-1].get("reasoning_content") or "").strip()) < 30:
        return None

    if mix == "kernel_chains":
        asst = str(msgs[-1].get("content") or "")
        # Filter AMD/ROCm/HIP-specific C++ kernels (keep portable Triton/PyTorch kernels)
        if _AMD_HIP_RE.search(asst):
            return None
        # Strip #!POPCORN header boilerplate from both incumbent prompt and target code
        msgs[1]["content"] = _strip_popcorn(str(msgs[1]["content"]))
        msgs[-1]["content"] = _strip_popcorn(asst)
        return rec

    if mix == "serving_diffs":
        patch = _extract_patch_tag(str(msgs[-1].get("content") or ""))
        before_ctx = _extract_before_context_from_patch(patch)
        if len(before_ctx) < 80:
            # Pure new-file diff with no pre-patch context -> drop to prevent blind hallucination
            return None
        user_txt = str(msgs[1]["content"])
        if "# File:" not in user_txt:
            anchor = "## Current best patch"
            snippet = f"\n\n### Pre-patch source context (exact base lines to edit)\n```\n{before_ctx}\n```\n\n"
            if anchor in user_txt:
                user_txt = user_txt.replace(anchor, snippet.lstrip("\n") + anchor, 1)
            else:
                user_txt = user_txt + snippet
            msgs[1]["content"] = user_txt
        return rec

    return rec


COMPRESS_STAR_REASONING_PROMPT = """\
You are compressing a verbose GPU-optimization reasoning trace for standalone SFT distillation (NO external knowledge base is present in the prompt).
Task: {task_id} (Turn {turn}, verified {speedup:.2f}x speedup on NVIDIA L4).
Original hypothesis: {hypothesis}
Original bound: {bound}

Original verbose reasoning (excerpt):
{verbose_reasoning}

Rewrite this reasoning as a crisp, dense, self-contained engineering thought trace (120-240 words max) that:
1. Identifies the exact dominant bottleneck in the incumbent.
2. Shows the roofline/traffic arithmetic bound.
3. Explains why this exact kernel change achieves the speedup and preserves numerical exactness.
CRITICAL: Do NOT mention any "knowledge base", "KB hits", "lxe", or tool lookup — reason strictly from first principles and the code.
Return ONLY the compressed plain-text reasoning (no JSON, no XML tags, no filler).
"""


def _clean_star_reasoning_local(reas: str, max_chars: int = 3200) -> str:
    """Remove any phantom KB references and cleanly trim overly long reasoning without API calls."""
    # Drop sentences referencing KB hits / lxe when no KB is present in C_baked prompts
    sentences = re.split(r"(?<=[.!?])\s+", reas.strip())
    kept = [s for s in sentences if not _KB_MENTION_RE.search(s)]
    cleaned = " ".join(kept).strip()
    if len(cleaned) < 40:
        cleaned = _KB_MENTION_RE.sub("hardware analysis", reas).strip()
    if len(cleaned) > max_chars:
        cut = cleaned[:max_chars].rsplit(".", 1)[0]
        cleaned = (cut + ".") if len(cut) > 200 else cleaned[:max_chars]
    return cleaned


def _load_star_records(
    star_paths: list[Path],
    *,
    client: OpenAICompatClient | None = None,
    compressed_cache_path: Path = Path("data/star_compressed_cache.json"),
    compress_over_tokens: int = 1500,
    compress_over_chars: int = 3400,
    workers: int = 12,
) -> list[dict[str, Any]]:
    cached_reas: dict[str, str] = {}
    if compressed_cache_path.exists():
        try:
            cached_reas = json.loads(compressed_cache_path.read_text())
        except Exception:
            pass
    raw_kept: list[dict[str, Any]] = []
    seen_code: set[str] = set()
    for path in star_paths:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("kept"):
                continue
            turn = int(r.get("turn", 1))
            spd = float(r.get("turn_speedup", 1.0))
            recov = bool(r.get("recovered_from_error"))
            if turn == 1 and spd < 1.05:
                continue
            if turn > 1 and spd < 1.02 and not recov:
                continue
            reply = str(r.get("assistant_content") or "").strip()
            parsed = parse_llm_response(reply, require_bound=False)
            if not parsed.has_candidate:
                continue
            cand_key = hashlib.sha256((str(r["task_id"]) + ":" + (parsed.code or parsed.patch or "")).encode()).hexdigest()[:20]
            if cand_key in seen_code:
                continue
            seen_code.add(cand_key)
            raw_kept.append({"row": r, "parsed": parsed})

    def _star_id(r: dict[str, Any]) -> str:
        return f"star_l4:{r['task_id']}:s{r.get('seed',1)}:t{int(r.get('turn', 1))}"

    def _needs_compress(item: dict[str, Any]) -> bool:
        r = item["row"]
        sid = _star_id(r)
        reas = cached_reas.get(sid) or str(r.get("reasoning_content") or "").strip()
        return (
            (sid not in cached_reas and int(r.get("reasoning_tokens") or 0) > compress_over_tokens)
            or len(reas) > compress_over_chars
            or bool(_KB_MENTION_RE.search(reas))
        )

    def _compress(item: dict[str, Any]) -> str:
        r = item["row"]
        parsed = item["parsed"]
        sid = _star_id(r)
        reas = cached_reas.get(sid) or str(r.get("reasoning_content") or "").strip()
        if client is None:
            return _clean_star_reasoning_local(reas, max_chars=compress_over_chars)
        try:
            prompt = COMPRESS_STAR_REASONING_PROMPT.format(
                task_id=r["task_id"],
                turn=r.get("turn", 1),
                speedup=float(r.get("turn_speedup", 1.0)),
                hypothesis=(parsed.hypothesis or "")[:400],
                bound=(parsed.bound or "")[:400],
                verbose_reasoning=reas[:6000],
            )
            resp = client.chat([{"role": "user", "content": prompt}], temperature=0.2, max_tokens=1024)
            cleaned = (resp.text or "").strip()
            if 60 <= len(cleaned) <= 2600 and not _KB_MENTION_RE.search(cleaned):
                return cleaned
        except Exception:
            pass
        return _clean_star_reasoning_local(reas, max_chars=compress_over_chars)

    to_compress = [i for i, it in enumerate(raw_kept) if _needs_compress(it)]
    compressed_map: dict[int, str] = {}
    if to_compress:
        if client is not None:
            print(f"  Compressing {len(to_compress)} STaR reasoning traces via LLM...")
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(_compress, raw_kept[i]): i for i in to_compress}
                for fut in as_completed(futs):
                    compressed_map[futs[fut]] = fut.result()
        else:
            print(f"  Cleaning {len(to_compress)} STaR reasoning traces locally (no API calls)...")
            for i in to_compress:
                compressed_map[i] = _compress(raw_kept[i])

    out: list[dict[str, Any]] = []
    for i, item in enumerate(raw_kept):
        r = item["row"]
        parsed = item["parsed"]
        sid = _star_id(r)
        turn = int(r.get("turn", 1))
        spd = float(r.get("turn_speedup", 1.0))
        recov = bool(r.get("recovered_from_error"))
        reas = compressed_map.get(i) or cached_reas.get(sid) or str(r.get("reasoning_content") or "").strip()
        reas = _clean_star_reasoning_local(reas, max_chars=compress_over_chars)
        hyp = parsed.hypothesis or "Optimize GPU kernel"
        bnd = parsed.bound or f"Verified {spd:.2f}x speedup on NVIDIA L4."
        if parsed.code is not None:
            clean_reply = f"<hypothesis>{hyp}</hypothesis>\n<bound>{bnd}</bound>\n<code>\n{parsed.code.rstrip()}\n</code>"
        else:
            clean_reply = f"<hypothesis>{hyp}</hypothesis>\n<bound>{bnd}</bound>\n<patch>\n{(parsed.patch or '').rstrip()}\n</patch>"
        out.append(
            {
                "id": sid,
                "messages": [
                    {"role": "system", "content": r["system_prompt_c_baked"]},
                    {"role": "user", "content": r["user_prompt_c_baked"]},
                    {"role": "assistant", "reasoning_content": reas, "content": clean_reply},
                ],
                "metadata": {
                    "mix": "star_l4",
                    "kind": "star_recovery" if recov else f"star_turn{turn}",
                    "source": "modal_l4_star:glm-5p3-flash",
                    "license": "on-policy-open-weight",
                    "task_id": r["task_id"],
                    "level": r.get("level"),
                    "problem_id": r.get("problem_id"),
                    "problem_name": r.get("problem_name") or r["task_id"],
                    "hardware": "L4",
                    "speedup": spd,
                    "reasoning_tokens": r.get("reasoning_tokens"),
                    "reasoning_compressed": (i in compressed_map) or (sid in cached_reas),
                },
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate, assemble, filter, and audit infer-climb-sft-v1")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_mined"))
    parser.add_argument("--star", type=Path, nargs="*", default=[Path("data/star_l4_rollouts.jsonl")])
    parser.add_argument("--lxe", type=Path, default=Path("data/lxe_sft_pairs.jsonl"))
    parser.add_argument("--annotated-cache", type=Path, default=Path("data/annotated_mined.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/sft_v1"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-seq-tokens", type=int, default=8192)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-annotate", action="store_true")
    parser.add_argument("--annotate-only", action="store_true")
    parser.add_argument("--no-llm-compress", action="store_true")
    args = parser.parse_args()

    # Step 1: Grounded annotation of raw mined kernel transitions + serving patches
    if not args.skip_annotate:
        api_key = os.environ.get("FIREWORKS_API_KEY")
        if not api_key:
            raise RuntimeError("FIREWORKS_API_KEY must be set for annotation")
        raw_rows: list[dict[str, Any]] = []
        for fn in ("kernel_transitions.jsonl", "serving_patches.jsonl"):
            p = args.raw_dir / fn
            if p.exists():
                raw_rows.extend(json.loads(ln) for ln in p.read_text().splitlines() if ln.strip())

        done_ids: set[str] = set()
        if args.annotated_cache.exists():
            for ln in args.annotated_cache.read_text().splitlines():
                if ln.strip():
                    try:
                        done_ids.add(json.loads(ln)["id"].split(":", 1)[1])
                    except Exception:
                        pass

        pending = [(r, _rec_key(r)) for r in raw_rows if _rec_key(r) not in done_ids]
        print(f"[1/4] Annotating {len(pending)} raw mined rows ({len(done_ids)} cached) with {args.workers} workers...")
        if pending:
            client = OpenAICompatClient(
                FIREWORKS_BASE_URL,
                api_key=api_key,
                model=args.model,
                extra_body={"reasoning_effort": "low"},
            )
            c_baked_sys = build_system_prompt("C_baked", include_lxe_tool=False)
            lock = threading.Lock()
            ok = 0
            t0 = time.monotonic()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_annotate_one, r, k, client, c_baked_sys, lock, args.annotated_cache) for r, k in pending]
                for idx, fut in enumerate(as_completed(futs), 1):
                    try:
                        if fut.result():
                            ok += 1
                    except Exception as exc:
                        if idx <= 10:
                            print(f"  warn [{idx}]: {exc}")
                    if idx % 150 == 0 or idx == len(pending):
                        print(f"  annotate {idx}/{len(pending)} | ok={ok} | elapsed={time.monotonic()-t0:.0f}s")
    if args.annotate_only:
        print("Annotation-only mode complete.")
        return

    # Step 2: Gather all sources (apply mined cleaners + compress verbose/KB-referencing STaR reasoning)
    print("[2/4] Gathering and cleaning all SFT sources...")
    all_recs: list[dict[str, Any]] = []
    mined_dropped = 0
    if args.annotated_cache.exists():
        for ln in args.annotated_cache.read_text().splitlines():
            if not ln.strip():
                continue
            cleaned = _clean_mined_record(json.loads(ln))
            if cleaned is not None:
                all_recs.append(cleaned)
            else:
                mined_dropped += 1
    api_key_opt = None if args.no_llm_compress else os.environ.get("FIREWORKS_API_KEY")
    compress_client = (
        OpenAICompatClient(
            FIREWORKS_BASE_URL,
            api_key=api_key_opt,
            model=args.model,
            extra_body={"reasoning_effort": "low"},
        )
        if api_key_opt
        else None
    )
    star_recs = _load_star_records(args.star, client=compress_client, workers=args.workers)
    all_recs.extend(star_recs)
    lxe_dropped = 0
    if args.lxe.exists():
        for ln in args.lxe.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if len(str(r["messages"][-1].get("reasoning_content") or "").strip()) < 30:
                lxe_dropped += 1
                continue
            all_recs.append(r)
    print(f"  Cleaned combined rows: {len(all_recs)} (STaR L4={len(star_recs)}, mined_dropped={mined_dropped}, lxe_empty_dropped={lxe_dropped})")

    # Step 3: Firewall + Dedup + Exact GLM-5.3-Flash Token Length Filter
    print(f"[3/4] Running ContaminationFirewall + GLM-5.3-Flash tokenizer length filter (<= {args.max_seq_tokens} toks)...")
    fw = ContaminationFirewall.load_default()
    tok, tmpl, _eos_id = load_glm_tokenizer()

    kept: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    dropped_reasons: Counter[str] = Counter()
    tok_lens: list[int] = []

    for rec in all_recs:
        errs = fw.check_sft_record(rec)
        if errs:
            dropped_reasons[f"firewall:{errs[0].split(':')[0]}"] += 1
            continue
        msgs = rec["messages"]
        h = hashlib.sha256((msgs[-2]["content"] + "\n---\n" + msgs[-1]["content"]).encode()).hexdigest()
        if h in seen_hashes:
            dropped_reasons["duplicate"] += 1
            continue
        seen_hashes.add(h)

        # Render with exact GLM-5.3-Flash template and check token count
        try:
            full_str = tmpl.render(messages=msgs, add_generation_prompt=False, reasoning_effort="low")
            n_toks = len(tok.encode(full_str, add_special_tokens=False).ids) + 1
        except Exception:
            dropped_reasons["template_err"] += 1
            continue
        if n_toks > args.max_seq_tokens:
            dropped_reasons["too_long"] += 1
            continue
        rec["metadata"]["glm53_tokens"] = n_toks
        tok_lens.append(n_toks)
        kept.append(rec)

    print(f"  Kept {len(kept)} clean rows | dropped={dict(dropped_reasons)}")

    # Step 4: Stratified grouped train/val split by (mix, problem_name) so val covers all 4 mixes cleanly
    # and zero problem_name leaks between train and val.
    print("[4/4] Performing stratified grouped train/val split and final contamination audit...")
    rng = random.Random(args.seed)
    by_mix_group: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in kept:
        meta = rec.get("metadata") or {}
        mix = str(meta.get("mix") or "unknown")
        grp = str(meta.get("problem_name") or rec["id"])
        by_mix_group[mix][grp].append(rec)

    val_recs: list[dict[str, Any]] = []
    train_by_mix: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for mix, grp_map in sorted(by_mix_group.items()):
        mix_total = sum(len(v) for v in grp_map.values())
        target_mix_val = max(8, int(round(mix_total * args.val_fraction)))
        groups = list(grp_map.keys())
        rng.shuffle(groups)
        # Prefer moderate-sized groups for val so a single huge problem doesn't eat >50% of val
        groups.sort(key=lambda g: 0 if len(grp_map[g]) <= max(25, target_mix_val) else 1)
        mix_val: list[dict[str, Any]] = []
        for g in groups:
            if len(mix_val) < target_mix_val and (len(mix_val) + len(grp_map[g]) <= target_mix_val + 15 or not mix_val):
                mix_val.extend(grp_map[g])
            else:
                train_by_mix[mix].extend(grp_map[g])
        val_recs.extend(mix_val)

    # Balance lxe_decisions cleanly across all 3 modes so triage label prior never skews against 'keep'!
    # Match balanced triage ratio (~27% keep / ~27% fix_bug / ~46% reject) + bound_and_plan.
    lxe_rows = train_by_mix["lxe_decisions"]
    if lxe_rows:
        keep_rows, fix_rows, rej_rows, plan_rows = [], [], [], []
        for r in lxe_rows:
            src = str(r["metadata"].get("source", ""))
            txt = str(r["messages"][-1].get("content", "")).lower()
            if src == "lxe_cc0:bound_and_plan":
                plan_rows.append(r)
            elif "<label>keep</label>" in txt:
                keep_rows.append(r)
            elif "<label>fix_bug</label>" in txt:
                fix_rows.append(r)
            else:
                rej_rows.append(r)
        for lst in (keep_rows, fix_rows, rej_rows, plan_rows):
            rng.shuffle(lst)
        n_keep = len(keep_rows)
        if n_keep > 0:
            # Cap fix_bug ~1.0x keep and reject ~1.7x keep (matching ~27/27/46 triage balance!)
            fix_rows = fix_rows[: max(n_keep, 32)]
            rej_rows = rej_rows[: max(int(round(n_keep * 1.75)), 56)]
        plan_rows = plan_rows[:360]
        train_by_mix["lxe_decisions"] = plan_rows + keep_rows + fix_rows + rej_rows

    train_recs: list[dict[str, Any]] = []
    for mix, rows in train_by_mix.items():
        train_recs.extend(rows)
        if mix == "star_l4":
            for r in rows:
                dup = json.loads(json.dumps(r))
                dup["id"] = f"{r['id']}:up2"
                train_recs.append(dup)

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "train.jsonl"
    val_path = args.out_dir / "val.jsonl"
    train_path.write_text("".join(json.dumps(r) + "\n" for r in train_recs))
    val_path.write_text("".join(json.dumps(r) + "\n" for r in val_recs))

    train_audit = audit_sft_jsonl(train_path, fw)
    val_audit = audit_sft_jsonl(val_path, fw)
    if train_audit["violations_count"] > 0 or val_audit["violations_count"] > 0:
        raise RuntimeError(f"CONTAMINATION AUDIT FAILED: train={train_audit['violations_sample']} val={val_audit['violations_sample']}")

    tok_lens.sort()
    summary = {
        "train": train_audit,
        "val": val_audit,
        "dropped": dict(dropped_reasons),
        "total_tokens": sum(tok_lens),
        "tokens_p50": tok_lens[len(tok_lens) // 2] if tok_lens else 0,
        "tokens_p95": tok_lens[int(len(tok_lens) * 0.95)] if tok_lens else 0,
        "tokens_max": tok_lens[-1] if tok_lens else 0,
    }
    (args.out_dir / "audit_report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
