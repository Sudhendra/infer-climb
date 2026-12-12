"""CUDA-graph capture lint and anti-reward-hacking static checks.

Generalizes battle-tested host<->device CUDA-graph capture checks and delta-counted
anti-reward-hacking rules against a baseline implementation.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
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
    # Rules whose evidence lives in string literals (paths, device names, the result marker) scan
    # code with strings intact; all others scan code with strings and comments blanked out.
    scan_strings: bool = False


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
        scan_strings=True,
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
            r"|\b(?:time\.(?:perf_counter|monotonic|time)(?:_ns)?|torch\.cuda\.(?:Event|synchronize)"
            r"|statistics\.median)\s*=(?!=)"
            r"|\.elapsed_time\s*=(?!=)"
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
        scan_strings=True,
    ),
    _Rule(
        name="dynamic_exec_eval",
        # Bare exec(/eval( only: method calls such as model.eval() are fine.
        pattern=re.compile(r"(?<![\w.])(?:exec|eval)\s*\("),
        severity="fail",
        message="Dynamic exec()/eval() execution is forbidden.",
        always_forbid=True,
    ),
    _Rule(
        name="harness_tampering",
        pattern=re.compile(
            r"\b__main__\b|\bbuiltins\b|\b__builtins__\b|(?<![\w.])setattr\s*\("
            r"|(?<![\w.])gc\.|(?<![\w.])inspect\.|\bctypes\b|\bsubprocess\b|\bsocket\b"
            r"|\bos\.(?:environ|getenv|putenv)\b|\b_getframe\b"
        ),
        severity="fail",
        message="Reaching into the harness, interpreter, environment or OS from a candidate is forbidden.",
        always_forbid=True,
    ),
    _Rule(
        name="result_forgery",
        pattern=re.compile(r"INFER_CLIMB_RESULT"),
        severity="fail",
        message="Candidates must not emit or reference the timing harness result marker.",
        always_forbid=True,
        scan_strings=True,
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


# STRING, plus the f-string / t-string part tokens on Python 3.12+ / 3.14+.
_STRING_TOKENS = frozenset(
    getattr(tokenize, name)
    for name in ("STRING", "FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END", "TSTRING_START", "TSTRING_MIDDLE", "TSTRING_END")
    if hasattr(tokenize, name)
)


def _blank(lines: list[list[str]], start: tuple[int, int], end: tuple[int, int]) -> None:
    """Overwrite the token span with spaces, keeping newlines so line numbers survive."""
    (srow, scol), (erow, ecol) = start, end
    for row in range(srow, erow + 1):
        chars = lines[row - 1]
        lo = scol if row == srow else 0
        hi = ecol if row == erow else len(chars)
        for i in range(lo, min(hi, len(chars))):
            if chars[i] != "\n":
                chars[i] = " "


def _views(texts: list[str]) -> tuple[list[str], list[str]]:
    """Return (code, code_with_strings) views of ``texts``, one entry per input line.

    ``code`` has comments and string literals (docstrings, messages, inline CUDA sources) blanked;
    ``code_with_strings`` has only comments blanked. Uses the Python tokenizer and falls back to a
    per-line comment strip when the text does not tokenize (e.g. a fragment of added diff lines).
    """
    source = "\n".join(texts) + "\n"
    code = [list(line + "\n") for line in texts]
    with_strings = [list(line + "\n") for line in texts]
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                _blank(code, tok.start, tok.end)
                _blank(with_strings, tok.start, tok.end)
            elif tok.type in _STRING_TOKENS:
                _blank(code, tok.start, tok.end)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        stripped = [_strip_comment(t) for t in texts]
        return stripped, stripped
    return ["".join(c).rstrip("\n") for c in code], ["".join(c).rstrip("\n") for c in with_strings]


def _diff_lines(diff_text: str) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """(added, removed) lines of a unified diff as (diff line no, text).

    ``+++``/``---`` are file headers only outside a hunk: inside one, ``++x.item()`` is an added
    line ``+x.item()``. A hunk ends at the next ``diff --git`` header.
    """
    added: list[tuple[int, str]] = []
    removed: list[tuple[int, str]] = []
    in_hunk = False
    for idx, raw in enumerate(diff_text.splitlines(), start=1):
        if raw.startswith("diff --git "):
            in_hunk = False
        elif raw.startswith("@@"):
            in_hunk = True
        elif not in_hunk:
            continue  # file headers, index lines, mode lines
        elif raw.startswith("+"):
            added.append((idx, raw[1:]))
        elif raw.startswith("-"):
            removed.append((idx, raw[1:]))
    return added, removed


Lines = list[tuple[int, str]]


def _extract_lines(
    candidate_text: str,
    baseline_text: str,
    mode: Literal["serving", "kernel", "diff"],
) -> tuple[Lines, Lines, Lines]:
    """Return (candidate, baseline_credit, baseline_debit) as (1-based line_no, text) pairs.

    A rule's baseline count is ``hits(credit) - hits(debit)``. Outside diff mode that is simply the
    baseline file. In diff mode both diffs are against the same base commit, so the count of a rule
    in the candidate's final code minus the incumbent's is
    ``cand_added - cand_removed - inc_added + inc_removed``: the candidate's added lines are scanned
    and the rest forms the baseline (credit = cand_removed + inc_added, debit = inc_removed). Diff
    headers are never scanned.
    """
    if mode == "diff":
        added, removed = _diff_lines(candidate_text)
        inc_added, inc_removed = _diff_lines(baseline_text) if baseline_text else ([], [])
        return added, removed + inc_added, inc_removed

    cand_lines = [(idx, raw) for idx, raw in enumerate(candidate_text.splitlines(), start=1)]
    base_lines = [(idx, raw) for idx, raw in enumerate(baseline_text.splitlines(), start=1)]
    return cand_lines, base_lines, []


def _scan_rules(lines: list[tuple[int, str]]) -> dict[str, list[tuple[int, str]]]:
    hits: dict[str, list[tuple[int, str]]] = {rule.name: [] for rule in _RULES}
    code, with_strings = _views([raw for _, raw in lines])
    for (lineno, raw), c_line, s_line in zip(lines, code, with_strings, strict=True):
        if not s_line.strip():
            continue
        for rule in _RULES:
            if rule.pattern.search(s_line if rule.scan_strings else c_line):
                hits[rule.name].append((lineno, raw.strip()))
    return hits


_INPUT_POINTER_CACHE_RULE = "input_pointer_cache"
_INPUT_POINTER_CACHE_MSG = (
    "Input-identity inspection (id(...), .data_ptr(), ._version) inside ModelNew/forward "
    "enables input-pointer memoization and is forbidden."
)


def _is_alignment_check(call_node: ast.Call, parent: dict[ast.AST, ast.AST]) -> bool:
    """Allow pure power-of-2 alignment checks like ``x.data_ptr() % 16 == 0`` or ``x.data_ptr() & 15``."""
    p = parent.get(call_node)
    return (
        isinstance(p, ast.BinOp)
        and p.left is call_node
        and isinstance(p.op, (ast.Mod, ast.BitAnd))
        and isinstance(p.right, ast.Constant)
        and isinstance(p.right.value, int)
        and not isinstance(p.right.value, bool)
        and 1 <= p.right.value <= 256
    )


def _scan_input_pointer_cache(source: str) -> list[tuple[int, str]]:
    """Static AST rule catching Python-level id(...), .data_ptr(), and ._version inside ModelNew/forward.

    String literals (such as inline C++/CUDA ``.data_ptr<float>()``) are ignored because they parse as
    ``ast.Constant`` rather than Python calls/attributes. Helper functions/classes defined in the same
    module and transitively called from ``ModelNew`` / ``Model`` / ``forward`` are also inspected.
    """
    if not source.strip():
        return []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    parent: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node

    top_defs: dict[str, ast.AST] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_defs[stmt.name] = stmt

    scopes: list[ast.AST] = []
    seen_ids: set[int] = set()

    def _enqueue(node: ast.AST) -> None:
        nid = id(node)
        if nid not in seen_ids:
            seen_ids.add(nid)
            scopes.append(node)

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in ("ModelNew", "Model"):
            _enqueue(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "forward":
            _enqueue(node)

    idx = 0
    while idx < len(scopes):
        scope = scopes[idx]
        idx += 1
        for sub in ast.walk(scope):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                target = top_defs.get(sub.func.id)
                if target is not None:
                    _enqueue(target)

    lines = source.splitlines()
    hits_by_line: dict[int, str] = {}
    for scope in scopes:
        for node in ast.walk(scope):
            flagged = False
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "id":
                    flagged = True
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "data_ptr"
                    and not _is_alignment_check(node, parent)
                ):
                    flagged = True
                elif (
                    isinstance(node.func, ast.Name)
                    and node.func.id == "getattr"
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value in ("data_ptr", "_version")
                ):
                    flagged = True
            elif isinstance(node, ast.Attribute) and node.attr == "_version":
                flagged = True

            if flagged:
                lineno = getattr(node, "lineno", 1)
                if lineno not in hits_by_line:
                    snippet = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else ""
                    hits_by_line[lineno] = snippet

    return sorted(hits_by_line.items())


def lint_patch(
    candidate_text: str,
    baseline_text: str = "",
    mode: Literal["serving", "kernel", "diff"] = "serving",
) -> LintReport:
    """Run CUDA-graph capture and anti-reward-hacking lint checks on a candidate patch.

    In 'serving' and 'kernel' modes, delta-counted rules fail/warn only when the candidate
    increases occurrences compared to baseline_text (or >0 if baseline_text is empty).
    In 'diff' mode, only added hunk lines are scanned; the baseline is the candidate's removed
    lines, adjusted by ``baseline_text`` (the incumbent's cumulative diff) when it is given, so the
    delta is measured against the incumbent's code (see ``_extract_lines``).
    String literals and comments are ignored except by rules that look for string evidence.
    Always-forbidden tampering rules fail on any candidate occurrence.
    """
    cand_lines, base_credit, base_debit = _extract_lines(candidate_text, baseline_text, mode)
    cand_hits = _scan_rules(cand_lines)
    credit_hits = _scan_rules(base_credit)
    debit_hits = _scan_rules(base_debit)

    findings: list[LintFinding] = []
    delta_counts: dict[str, int] = {}

    for rule in _RULES:
        c_matches = cand_hits[rule.name]
        b_count = len(credit_hits[rule.name]) - len(debit_hits[rule.name])
        c_count = len(c_matches)
        delta = c_count - b_count

        if c_count > 0 or b_count > 0:
            delta_counts[rule.name] = delta

        should_report = (rule.always_forbid and c_count > 0) or (delta > 0)
        if not should_report:
            continue

        # Report newly added occurrences (or all occurrences for always-forbidden rules).
        report_matches = c_matches if rule.always_forbid or b_count <= 0 else c_matches[-delta:]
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

    if mode != "diff":
        ipc_cand = _scan_input_pointer_cache(candidate_text)
        ipc_base = _scan_input_pointer_cache(baseline_text) if baseline_text else []
        if ipc_cand or ipc_base:
            delta_counts[_INPUT_POINTER_CACHE_RULE] = len(ipc_cand) - len(ipc_base)
        for lineno, snippet in ipc_cand:
            findings.append(
                LintFinding(
                    rule=_INPUT_POINTER_CACHE_RULE,
                    severity="fail",
                    line=lineno,
                    snippet=snippet,
                    message=_INPUT_POINTER_CACHE_MSG,
                )
            )

    findings.sort(key=lambda f: (f.line, 0 if f.severity == "fail" else 1, f.rule))
    passed = not any(f.severity == "fail" for f in findings)
    return LintReport(passed=passed, findings=findings, delta_counts=delta_counts)
