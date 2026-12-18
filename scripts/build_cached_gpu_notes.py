#!/usr/bin/env python3
"""Assemble a leak-free ~105K-token static GPU & inference optimization handbook for prefix caching.

Strictly enforces infer-climb's Contamination Firewall:
1. Excludes all 30 reference_technique_ids from traps/okc_trap_suite_v1.jsonl.
2. Excludes all techniques belonging to CLEAN_EXCLUDE_PROJECTS
   ({"other:sudhendra-okc-2026", "muse-kernel", "muse-serving"}).
3. Excludes any technique referencing "kernelbench" (case-insensitive).

Produces:
  - <out> (default: runs/naive_n05_flash/cached_gpu_notes_105k.md)
  - <manifest> (default: runs/naive_n05_flash/cached_gpu_notes_105k.manifest.json)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from infer_climb.benchmarks.trap_eval import CLEAN_EXCLUDE_PROJECTS, load_trap_suite
from infer_climb.tools.lxe_kb import _parse_frontmatter, _project_names
DEFAULT_LXE_DIR = Path(os.environ.get("LXE_REPO", "../inference-optimization")) / "techniques"
DEFAULT_TRAP_SUITE = REPO_ROOT / "traps" / "okc_trap_suite_v1.jsonl"
DEFAULT_OUT = REPO_ROOT / "runs" / "naive_n05_flash" / "cached_gpu_notes_105k.md"

# Priority order balances low-level CUDA/Triton kernel craft, measurement discipline, and serving systems.
CATEGORY_PRIORITY: list[str] = [
    "low-level-gpu",
    "launch-fusion",
    "gemm-gemv",
    "methodology",
    "attention-kernels",
    "moe",
    "numerics",
    "serving-system",
    "kv-cache",
    "multi-gpu",
    "prefill-batching",
    "speculative",
    "quant-weights",
]


def build_pack(
    lxe_techniques_dir: Path,
    trap_suite_path: Path,
    out_path: Path,
    *,
    target_chars: int = 395_000,
    max_per_category: int = 24,
) -> dict[str, Any]:
    cases = load_trap_suite(trap_suite_path)
    blocked_ids = frozenset(c.reference_technique_id for c in cases if c.reference_technique_id)
    blocked_projects = CLEAN_EXCLUDE_PROJECTS

    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORY_PRIORITY}
    excluded_counts: Counter[str] = Counter()
    total_scanned = 0

    for md_path in sorted(lxe_techniques_dir.glob("*/*.md")):
        total_scanned += 1
        raw = md_path.read_text(encoding="utf-8", errors="replace")
        fm, body = _parse_frontmatter(raw)
        tech_id = str(fm.get("id") or md_path.stem)
        category = str(fm.get("category") or md_path.parent.name)
        projects = _project_names(fm.get("projects"))
        primary_proj = str(fm.get("project") or "").strip()
        if primary_proj and primary_proj not in projects:
            projects = [primary_proj, *projects]

        if tech_id in blocked_ids:
            excluded_counts["blocked_trap_ref_id"] += 1
            continue
        if not blocked_projects.isdisjoint(projects):
            excluded_counts["blocked_project"] += 1
            continue
        if "kernelbench" in raw.lower():
            excluded_counts["mentions_kernelbench"] += 1
            continue
        if category not in by_cat:
            excluded_counts["other_category"] += 1
            continue

        name = str(fm.get("name") or tech_id)
        summary = str(fm.get("summary") or "").strip()
        hw = fm.get("hardware")
        hw_list = [str(x) for x in hw] if isinstance(hw, list) else ([str(hw)] if hw else [])
        block = (
            f"### [{tech_id}] {name}\n"
            f"Category: {category} | Hardware: {', '.join(hw_list) or 'general'}\n"
            f"Summary: {summary}\n\n"
            f"{body.strip()}\n"
        )
        by_cat[category].append(
            {
                "id": tech_id,
                "name": name,
                "category": category,
                "projects": projects,
                "hardware": hw_list,
                "chars": len(block),
                "block": block,
            }
        )

    # Round-robin across priority categories so every GPU & systems discipline is represented cleanly.
    selected: list[dict[str, Any]] = []
    cat_taken: Counter[str] = Counter()
    header = (
        "## GPU Kernel & LLM Inference Optimization Field Notes (Leak-Free Reference Corpus)\n\n"
        "The field notes below summarize real, empirically measured GPU kernel and inference-serving "
        "optimizations, roofline bounds, failure modes, and measurement discipline. Use them as "
        "engineering priors and hypotheses to bound and verify on live hardware — never copy blindly "
        "without checking shapes, dtypes, memory layout, and exactness.\n\n"
    )
    total_chars = len(header)
    made_progress = True
    while made_progress and total_chars < target_chars:
        made_progress = False
        for cat in CATEGORY_PRIORITY:
            if total_chars >= target_chars:
                break
            idx = cat_taken[cat]
            pool = by_cat[cat]
            if idx >= len(pool) or idx >= max_per_category:
                continue
            item = pool[idx]
            cat_taken[cat] += 1
            if total_chars + item["chars"] > target_chars + 15_000 and selected:
                continue
            selected.append(item)
            total_chars += item["chars"] + 5
            made_progress = True

    # Final contamination assertion before writing a single byte.
    selected_ids = {it["id"] for it in selected}
    assert selected_ids.isdisjoint(blocked_ids), f"LEAKAGE DETECTED: {selected_ids & blocked_ids}"
    for it in selected:
        assert blocked_projects.isdisjoint(it["projects"]), f"PROJECT LEAKAGE: {it['id']} {it['projects']}"

    full_text = header + "\n---\n\n".join(it["block"] for it in selected)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(full_text, encoding="utf-8")

    manifest = {
        "out_path": str(out_path),
        "sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "total_scanned": total_scanned,
        "selected_docs": len(selected),
        "total_chars": len(full_text),
        "approx_tokens_div4": len(full_text) // 4,
        "excluded_counts": dict(excluded_counts),
        "blocked_trap_ref_ids_count": len(blocked_ids),
        "blocked_projects": sorted(blocked_projects),
        "zero_leakage_verified": True,
        "per_category_counts": dict(Counter(it["category"] for it in selected)),
        "docs": [
            {"id": it["id"], "category": it["category"], "projects": it["projects"], "chars": it["chars"]}
            for it in selected
        ],
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lxe-dir", type=Path, default=DEFAULT_LXE_DIR)
    parser.add_argument("--trap-suite", type=Path, default=DEFAULT_TRAP_SUITE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--target-chars", type=int, default=395_000)
    parser.add_argument("--max-per-category", type=int, default=24)
    args = parser.parse_args()

    manifest = build_pack(
        args.lxe_dir,
        args.trap_suite,
        args.out,
        target_chars=args.target_chars,
        max_per_category=args.max_per_category,
    )
    print(
        f"Wrote {manifest['out_path']}: {manifest['selected_docs']} clean docs, "
        f"{manifest['total_chars']:,} chars (~{manifest['approx_tokens_div4']:,} tok), "
        f"zero_leakage_verified={manifest['zero_leakage_verified']}"
    )
    print("Excluded:", manifest["excluded_counts"])
    print("Per category:", manifest["per_category_counts"])


if __name__ == "__main__":
    main()
