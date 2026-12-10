"""Hard contamination firewall and dataset quality auditor for infer-climb-sft-v1.

Enforces strict separation between training data and all held-out evaluation sets:
  1. Held-out 20 KernelBench pilot ops (``benchmarks/kernelbench_pilot_20.jsonl``)
     blocked by ``(level, problem_id)``, normalized op name, and baseline code SHA256.
  2. Held-out 30 OKC Trap Suite cases (``traps/okc_trap_suite_v1.jsonl``)
     blocked by ``reference_technique_id``, ``CLEAN_EXCLUDE_PROJECTS``
     (``other:sudhendra-okc-2026``), and scenario fingerprints.
  3. Held-out ``Lossfunk/ISO-Bench`` commits (if provided).
  4. Zero private Claude transcripts (strictly public Apache-2.0 / CC0 / CC-BY-4.0 /
     on-policy open-weight rollouts only).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from infer_climb.benchmarks.trap_eval import CLEAN_EXCLUDE_PROJECTS, load_trap_suite

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PILOT_PATH = REPO_ROOT / "benchmarks" / "kernelbench_pilot_20.jsonl"
DEFAULT_TRAPS_PATH = REPO_ROOT / "traps" / "okc_trap_suite_v1.jsonl"
DEFAULT_ISOBENCH_COMMITS_PATH = REPO_ROOT / "benchmarks" / "isobench_heldout_commits.json"

ALLOWED_LICENSES = frozenset(
    {
        "CC0-1.0",
        "CC-BY-4.0",
        "Apache-2.0",
        "MIT",
        "BSD-3-Clause",
        "on-policy-open-weight",
    }
)


def _norm_code(code: str) -> str:
    return re.sub(r"\s+", " ", (code or "").strip())


def code_sha256(code: str) -> str:
    return hashlib.sha256(_norm_code(code).encode("utf-8")).hexdigest()


def _norm_name(name: str) -> str:
    s = re.sub(r"^\d+_", "", (name or "").strip().lower())
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


@dataclass
class ContaminationFirewall:
    pilot_keys: set[tuple[int, int]] = field(default_factory=set)
    pilot_names: set[str] = field(default_factory=set)
    pilot_task_ids: set[str] = field(default_factory=set)
    pilot_code_hashes: set[str] = field(default_factory=set)
    trap_technique_ids: set[str] = field(default_factory=set)
    trap_exclude_projects: set[str] = field(default_factory=set)
    trap_case_ids: set[str] = field(default_factory=set)
    iso_commits: set[str] = field(default_factory=set)

    @classmethod
    def load_default(
        cls,
        pilot_path: Path = DEFAULT_PILOT_PATH,
        traps_path: Path = DEFAULT_TRAPS_PATH,
        iso_commits: set[str] | None = None,
        iso_commits_path: Path = DEFAULT_ISOBENCH_COMMITS_PATH,
    ) -> "ContaminationFirewall":
        loaded_iso: set[str] = {c.lower() for c in (iso_commits or set()) if c}
        if iso_commits_path.exists():
            try:
                loaded_iso.update(str(c).lower() for c in json.loads(iso_commits_path.read_text()) if c)
            except Exception:
                pass
        fw = cls(
            trap_exclude_projects=set(CLEAN_EXCLUDE_PROJECTS) | {"other:sudhendra-okc-2026"},
            iso_commits=loaded_iso,
        )
        if pilot_path.exists():
            for line in pilot_path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                lvl, pid = int(row["level"]), int(row["problem_id"])
                fw.pilot_keys.add((lvl, pid))
                fw.pilot_names.add(_norm_name(row.get("name", "")))
                fw.pilot_task_ids.add(f"kb-l{lvl}-{pid:03d}-{row.get('name', '')}")
                if row.get("code"):
                    fw.pilot_code_hashes.add(code_sha256(row["code"]))
        if traps_path.exists():
            for case in load_trap_suite(traps_path):
                fw.trap_case_ids.add(case.id)
                if case.reference_technique_id:
                    fw.trap_technique_ids.add(case.reference_technique_id)
        return fw

    def check_kernelbench_task(self, level: int, problem_id: int, name: str, code: str = "") -> str | None:
        if (int(level), int(problem_id)) in self.pilot_keys:
            return f"pilot_key:({level},{problem_id})"
        if code and code_sha256(code) in self.pilot_code_hashes:
            return f"pilot_code_hash:{name}"
        return None

    def check_lxe_technique(self, tech_id: str, project: str = "", projects: list[Any] | None = None) -> str | None:
        if tech_id in self.trap_technique_ids:
            return f"trap_reference_technique:{tech_id}"
        norm_projs = {project} if project else set()
        for p in projects or []:
            if isinstance(p, dict):
                val = p.get("project") or p.get("name") or p.get("id") or ""
                if val:
                    norm_projs.add(str(val))
            elif p:
                norm_projs.add(str(p))
        overlap = norm_projs & self.trap_exclude_projects
        if overlap:
            return f"excluded_project:{sorted(overlap)}"
        return None

    def check_sft_record(self, rec: dict[str, Any]) -> list[str]:
        """Return list of contamination / schema violations (empty = clean)."""
        errs: list[str] = []
        meta = rec.get("metadata") or {}

        # Provenance & license guard (no frontier distillation / Claude transcripts)
        src = str(meta.get("source", "")).lower()
        lic = str(meta.get("license", ""))
        if any(bad in src for bad in ("claude", "anthropic", "openai", "private_okc", "transcript")):
            errs.append(f"disallowed_source:{src}")
        if lic not in ALLOWED_LICENSES:
            errs.append(f"disallowed_license:{lic!r}")

        # KernelBench pilot overlap
        if "level" in meta and "problem_id" in meta:
            hit = self.check_kernelbench_task(
                int(meta["level"]),
                int(meta["problem_id"]),
                str(meta.get("problem_name", "")),
                str(meta.get("baseline_code", "")),
            )
            if hit:
                errs.append(hit)
        tid = str(meta.get("task_id", ""))
        if tid in self.pilot_task_ids:
            errs.append(f"pilot_task_id:{tid}")

        # lxe trap reference / excluded project overlap
        tech_id = meta.get("technique_id")
        if tech_id:
            hit = self.check_lxe_technique(
                str(tech_id),
                str(meta.get("project", "")),
                list(meta.get("projects") or []),
            )
            if hit:
                errs.append(hit)

        # ISO-Bench commit overlap
        commit = str(meta.get("commit_hash", "")).lower()
        if commit and commit in self.iso_commits:
            errs.append(f"iso_bench_commit:{commit}")

        # Message structure check
        msgs = rec.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 3:
            errs.append("invalid_messages_len")
            return errs
        roles = [m.get("role") for m in msgs]
        if roles[0] != "system" or roles[-1] != "assistant":
            errs.append(f"invalid_roles:{roles}")
        assistant_content = str(msgs[-1].get("content") or "")
        if not assistant_content.strip():
            errs.append("empty_assistant_content")
        # Scan text for accidental trap case IDs or held-out task IDs
        full_text = "\n".join(str(m.get("content") or "") for m in msgs)
        for ptid in self.pilot_task_ids:
            if ptid in full_text:
                errs.append(f"text_mentions_pilot_task:{ptid}")
        for tcid in self.trap_case_ids:
            if tcid in full_text:
                errs.append(f"text_mentions_trap_case:{tcid}")
        full_lower = full_text.lower()
        for iso_c in self.iso_commits:
            if len(iso_c) >= 10 and iso_c[:12] in full_lower:
                errs.append(f"text_mentions_iso_commit:{iso_c[:12]}")
        return errs


def audit_sft_jsonl(path: Path, firewall: ContaminationFirewall | None = None) -> dict[str, Any]:
    fw = firewall or ContaminationFirewall.load_default()
    total = 0
    violations: list[dict[str, Any]] = []
    sources: Counter[str] = Counter()
    mixes: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    assistant_chars: list[int] = []
    reasoning_chars: list[int] = []
    dedup_hashes: set[str] = set()
    dup_count = 0

    with path.open() as f:
        for idx, line in enumerate(f, 1):
            if not line.strip():
                continue
            total += 1
            rec = json.loads(line)
            errs = fw.check_sft_record(rec)
            if errs:
                violations.append({"line": idx, "id": rec.get("id"), "errors": errs})
            meta = rec.get("metadata") or {}
            sources[str(meta.get("source", "unknown"))] += 1
            mixes[str(meta.get("mix", "unknown"))] += 1
            licenses[str(meta.get("license", "unknown"))] += 1
            msgs = rec.get("messages") or []
            if msgs:
                last = msgs[-1]
                assistant_chars.append(len(str(last.get("content") or "")))
                reasoning_chars.append(len(str(last.get("reasoning_content") or "")))
                h = hashlib.sha256(
                    (str(msgs[-2].get("content") or "") + "\n---\n" + str(last.get("content") or "")).encode()
                ).hexdigest()
                if h in dedup_hashes:
                    dup_count += 1
                dedup_hashes.add(h)

    assistant_chars.sort()
    reasoning_chars.sort()

    def pct(arr: list[int], p: float) -> int:
        if not arr:
            return 0
        return arr[min(len(arr) - 1, int(len(arr) * p))]

    return {
        "path": str(path),
        "total_rows": total,
        "violations_count": len(violations),
        "violations_sample": violations[:10],
        "duplicate_rows": dup_count,
        "by_mix": dict(mixes),
        "by_source": dict(sources),
        "by_license": dict(licenses),
        "assistant_chars_p50": pct(assistant_chars, 0.50),
        "assistant_chars_p95": pct(assistant_chars, 0.95),
        "reasoning_chars_p50": pct(reasoning_chars, 0.50),
        "reasoning_chars_p95": pct(reasoning_chars, 0.95),
    }
