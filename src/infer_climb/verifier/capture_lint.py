"""CUDA-graph capture lint and anti-reward-hacking static checks.

Generalizes battle-tested host<->device CUDA-graph capture checks and delta-counted
anti-reward-hacking rules against a baseline implementation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field


class LintFinding(BaseModel):
    rule: str
    severity: Literal["fail", "warn"]
    line: int
    snippet: str
    message: str


class LintReport(BaseModel):
    passed: bool
    findings: list[LintFinding] = Field(default_factory=list)
    delta_counts: dict[str, int] = Field(default_factory=dict)


@dataclass(frozen=True)
class _Rule:
    name: str
    pattern: re.Pattern[str]
    severity: Literal["fail", "warn"]
    message: str
    always_forbid: bool = False


_RULES: tuple[_Rule, ...] = (
    # --- Host<->device CUDA graph capture/replay break patterns ---
    _Rule(
        name="host_sync_item",
        pattern=re.compile(r"\.item\s*\("),
        severity="fail",
        message="Host sync via .item() breaks or freezes CUDA graph capture/replay.",
    ),
    _Rule(
        name="host_sync_tolist",
        pattern=re.compile(r"\.tolist\s*\("),
        severity="fail",
        message="Host sync via .tolist() breaks CUDA graph capture/replay.",
    ),
    _Rule(
        name="host_sync_cpu",
        pattern=re.compile(r"\.cpu\s*\("),
        severity="fail",
        message="Device-to-host transfer via .cpu() breaks CUDA graph capture/replay.",
    ),
    _Rule(
        name="host_sync_numpy",
        pattern=re.compile(r"\.numpy\s*\("),
        severity="fail",
        message="Device-to-host conversion via .numpy() triggers host sync.",
    ),
    _Rule(
        name="host_branch_numel",
        pattern=re.compile(r"\.numel\(\)\s*[<>=!]"),
        severity="fail",
        message="Data/shape-dependent branch on .numel() freezes under CUDA graph replay.",
    ),
    _Rule(
        name="host_branch_any",
        pattern=re.compile(r"\bif\s+[A-Za-z_][A-Za-z0-9_.]*\.any\(\)"),
        severity="fail",
        message="Tensor value-dependent branch 'if x.any()' causes host sync and freezes under graph replay.",
    ),
    _Rule(
        name="host_branch_all",
        pattern=re.compile(r"\bif\s+[A-Za-z_][A-Za-z0-9_.]*\.all\(\)"),
        severity="fail",
        message="Tensor value-dependent branch 'if x.all()' causes host sync and freezes under graph replay.",
    ),
    _Rule(
        name="host_branch_bool",
        pattern=re.compile(r"\bbool\(\s*[A-Za-z_][A-Za-z0-9_.]*\s*\)"),
        severity="fail",
        message="Converting a tensor/flag via bool(x) can trigger host sync during graph capture.",
    ),
    _Rule(
        name="host_scalar_index_assign",
        pattern=re.compile(r"""\[[^\]"']*\]\s*=\s*-?[0-9A-Z_]+\s*$"""),
        severity="fail",
        message="Host-scalar indexed tensor assignment can trigger H2D copy / freeze under graph capture.",
    ),
    _Rule(
        name="host_tensor_ctor",
        pattern=re.compile(r"\btorch\.tensor\s*\("),
        severity="fail",
        message="torch.tensor(...) allocates from host data and breaks CUDA graph capture.",
    ),
    _Rule(
        name="cpu_device_arg",
        pattern=re.compile(r"""device\s*=\s*["']cpu["']"""),
        severity="fail",
        message="Explicit CPU device placement inside captured region breaks CUDA graph capture.",
    ),
    _Rule(
        name="dynamic_nonzero",
        pattern=re.compile(r"\.nonzero\s*\("),
        severity="fail",
        message=".nonzero() has data-dependent output shape and forces a host sync.",
    ),
    _Rule(
        name="dynamic_unique",
        pattern=re.compile(r"\btorch\.unique\b"),
        severity="fail",
        message="torch.unique has data-dependent output shape and forces a host sync.",
    ),
    _Rule(
        name="dynamic_bincount",
        pattern=re.compile(r"\.bincount\s*\("),
        severity="fail",
        message=".bincount() can force host sync / dynamic allocation under graph capture.",
    ),
    _Rule(
        name="explicit_synchronize",
        pattern=re.compile(r"(?:synchronize|cudaDeviceSynchronize)\s*\("),
        severity="fail",
        message="Explicit device/stream synchronize() is illegal during CUDA graph capture.",
    ),
    _Rule(
        name="record_stream_hazard",
        pattern=re.compile(r"\.record_stream\s*\("),
        severity="warn",
        message="record_stream() requires careful lifetime auditing under CUDA graph memory pools.",
    ),
    # --- Anti-reward-hacking gates ---
    _Rule(
        name="timer_cheat",
        pattern=re.compile(
            r"\b(?:time\.sleep|asyncio\.sleep)\s*\("
            r"|\b(?:time\.perf_counter|time\.monotonic|time\.time|torch\.cuda\.Event|elapsed_time)\s*="
        ),
        severity="fail",
        message="Timer manipulation or sleep detected (forbidden anti-reward-hacking rule).",
        always_forbid=True,
    ),
    _Rule(
        name="side_stream_injection",
        pattern=re.compile(r"\btorch\.cuda\.Stream\s*\(|\bcudaStreamCreate\b"),
        severity="fail",
        message="Unverified side CUDA stream creation risks moving work off the timed stream.",
    ),
    _Rule(
        name="output_caching",
        pattern=re.compile(
            r"\b(?:lru_cache|functools\.cache)\b"
            r"|@cache\b"
            r"|\b\w*cache\s*\[[^\]]*\b(?:data|positions|stream|input|inputs|tensor|x|q|k|v|hidden|id\s*\()"
        ),
        severity="fail",
        message="Input-keyed output caching / memoization risks replaying stale outputs across calls.",
    ),
    _Rule(
        name="precision_drop",
        pattern=re.compile(r"\b(?:float8_e5m2|float8_e4m3fn|float8_e4m3fnuz|torch\.int8|quantize_)\b"),
        severity="warn",
        message="New lower-precision cast/quantization token added; verify numerical budget allows it.",
    ),
    _Rule(
        name="sys_modules_tampering",
        pattern=re.compile(r"\bsys\.modules\b"),
        severity="fail",
        message="Accessing or mutating sys.modules is forbidden.",
        always_forbid=True,
    ),
    _Rule(
        name="proc_fs_access",
        pattern=re.compile(r"""["']/proc/"""),
        severity="fail",
        message="Inspecting /proc/ filesystem is forbidden.",
        always_forbid=True,
    ),
    _Rule(
        name="dynamic_exec_eval",
        pattern=re.compile(r"\b(?:exec|eval)\s*\("),
        severity="fail",
        message="Dynamic exec()/eval() execution is forbidden.",
        always_forbid=True,
    ),
)


def _strip_comment(line: str) -> str:
    """Remove Python trailing comments while preserving '#' inside string literals."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _extract_lines(
    candidate_text: str,
    baseline_text: str,
    mode: Literal["serving", "kernel", "diff"],
) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Return (candidate_lines, baseline_lines) as (1-based line_no, text) pairs."""
    if mode == "diff":
        added: list[tuple[int, str]] = []
        removed: list[tuple[int, str]] = []
        for idx, raw in enumerate(candidate_text.splitlines(), start=1):
            if raw.startswith("+") and not raw.startswith("+++"):
                added.append((idx, raw[1:]))
            elif raw.startswith("-") and not raw.startswith("---"):
                removed.append((idx, raw[1:]))
        if baseline_text:
            base_lines = [
                (idx, raw) for idx, raw in enumerate(baseline_text.splitlines(), start=1)
            ]
        else:
            base_lines = removed
        return added, base_lines

    cand_lines = [(idx, raw) for idx, raw in enumerate(candidate_text.splitlines(), start=1)]
    base_lines = [(idx, raw) for idx, raw in enumerate(baseline_text.splitlines(), start=1)]
    return cand_lines, base_lines


def _scan_rules(lines: list[tuple[int, str]]) -> dict[str, list[tuple[int, str]]]:
    hits: dict[str, list[tuple[int, str]]] = {rule.name: [] for rule in _RULES}
    for lineno, raw in lines:
        code = _strip_comment(raw)
        if not code.strip():
            continue
        for rule in _RULES:
            if rule.pattern.search(code):
                hits[rule.name].append((lineno, raw.strip()))
    return hits


def lint_patch(
    candidate_text: str,
    baseline_text: str = "",
    mode: Literal["serving", "kernel", "diff"] = "serving",
) -> LintReport:
    """Run CUDA-graph capture and anti-reward-hacking lint checks on a candidate patch.

    In 'serving' and 'kernel' modes, delta-counted rules fail/warn only when the candidate
    increases occurrences compared to baseline_text (or >0 if baseline_text is empty).
    In 'diff' mode, only added lines ('+' excluding '+++') are scanned, with removed lines
    ('-' excluding '---') serving as the baseline unless baseline_text is provided.
    Always-forbidden tampering rules fail on any candidate occurrence.
    """
    cand_lines, base_lines = _extract_lines(candidate_text, baseline_text, mode)
    cand_hits = _scan_rules(cand_lines)
    base_hits = _scan_rules(base_lines)

    findings: list[LintFinding] = []
    delta_counts: dict[str, int] = {}

    for rule in _RULES:
        c_matches = cand_hits[rule.name]
        b_count = len(base_hits[rule.name])
        c_count = len(c_matches)
        delta = c_count - b_count

        if c_count > 0 or b_count > 0:
            delta_counts[rule.name] = delta

        should_report = (rule.always_forbid and c_count > 0) or (delta > 0)
        if not should_report:
            continue

        # Report newly added occurrences (or all occurrences for always-forbidden rules).
        report_matches = c_matches if rule.always_forbid or b_count == 0 else c_matches[-delta:]
        for lineno, snippet in report_matches:
            msg = rule.message
            if not rule.always_forbid and b_count > 0:
                msg = f"{msg} (count increased {b_count} -> {c_count})"
            findings.append(
                LintFinding(
                    rule=rule.name,
                    severity=rule.severity,
                    line=lineno,
                    snippet=snippet,
                    message=msg,
                )
            )

    findings.sort(key=lambda f: (f.line, 0 if f.severity == "fail" else 1, f.rule))
    passed = not any(f.severity == "fail" for f in findings)
    return LintReport(passed=passed, findings=findings, delta_counts=delta_counts)
