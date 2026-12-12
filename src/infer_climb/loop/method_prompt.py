"""System prompts, turn-state rendering and structured response parsing.

The four experimental arms differ ONLY in what the system prompt (and tools) give
the model; the response format and the verifier are identical across arms so that
any difference in outcome is attributable to the arm, not to the harness.

* ``A_base``        -- control: task rules + response format, no method, no KB. It is not
                       asked for a ``<bound>`` and is not shown the dead list, since both
                       are steps of the method under test.
* ``B_lxe_method``  -- the explicit optimization method (bound -> build -> paired
                       A/B -> keep/revert + dead list) and, optionally, the lxe
                       inference-optimization knowledge base as a lookup tool.
* ``C_baked``       -- for a model fine-tuned (SFT) on method + KB traces: the
                       method is expected to live in the weights, so the prompt is
                       the compact one used at training time.
* ``D_rl``          -- for a model trained with RL against the verifier reward:
                       compact prompt plus a description of the reward signal.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal, get_args

from pydantic import BaseModel, Field

from infer_climb.benchmarks.base import TaskSpec
from infer_climb.tools.lxe_kb import TechniqueHit

Arm = Literal["A_base", "B_lxe_method", "C_baked", "D_rl"]
ARMS: tuple[str, ...] = get_args(Arm)

_ROLE = (
    "You are an inference-performance engineer. Each turn you propose ONE change to the "
    "current best implementation of a task. A verifier measures your change against the "
    "current best and either keeps it (it becomes the new best) or reverts it."
)

_RULES = """\
Rules of the task:
- Outputs must stay numerically equivalent to the original reference; an exactness gate checks this.
- Do not capture the benchmark: no caching or memoizing outputs across calls, no detecting the
  harness or special-casing its inputs, no changing the workload, no skipping work that the
  reference performs. A static lint rejects such patches outright.
- Memory use must stay within the gate of the stock implementation."""

METHOD = """\
Method (follow it every turn):
1. Model the metric first. Know which phase dominates the time and what one unit saved there is worth.
2. Bound every lever BEFORE building it: the cheapest arithmetic or measurement that would show the
   lever cannot pay. Write the decision rule down first ("build only if the bound is >= X%"). If the
   upper bound is below what the measurement can resolve, do not build it; pick another lever.
3. Build one lever per turn, as the smallest change that realizes it. Never bundle levers: a bundle
   that fails tells you nothing about its parts.
4. The change is measured by a paired, order-swapped A/B against the current best. The noise band
   comes from A/A runs. A gain inside the band is NOT a win and NOT a loss: it is unresolved.
5. Keep only verified wins and stack them. Everything else is reverted.
6. The dead list holds directions killed by a measurement, with the reason. Do not re-propose a dead
   direction unless you state precisely what is different this time. Kill directions on a measured
   bound, not on a first miss: an inconclusive result is a reason to bound better, not to retry blindly."""

_COMPACT = (
    "Bound each lever before building it, change one thing per turn, and respect the dead list."
)

_RL_REWARD = """\
Reward: a patch that fails the capture lint, the exactness gate or the memory gate gets the lowest
reward; a patch whose paired A/B gain is inside the noise band gets none; a kept patch is rewarded
in proportion to its verified gain."""

_KB_TOOL = """\
Knowledge base tool: you may query the lxe inference-optimization knowledge base by adding
<kb_query>short search phrase</kb_query> to your response. If you send a <kb_query> WITHOUT a
candidate, the matching techniques are returned to you before you must commit to a candidate. If you
send it together with a candidate, the matches are shown on the next turn. Treat techniques as
hypotheses to bound, not as guaranteed wins: applicability depends on the engine and hardware."""

_BOUND_LINE = "<bound>Upper bound on the gain with the arithmetic, and the decision rule you applied.</bound>\n"

_FORMAT = """\
Response format (strict). Reply with exactly these tags and nothing after them:
<hypothesis>The single lever and the mechanism by which it saves time.</hypothesis>
__BOUND__<code>
The complete replacement implementation.
</code>

Instead of <code> you may send <patch> ... </patch> containing one or more edit blocks applied to the
current best, each of the form:
<<<<<<< SEARCH
exact text that occurs exactly once in the current best
=======
replacement text
>>>>>>> REPLACE
For repository tasks (the state says `candidate format: diff`) <patch> must instead hold a complete
unified diff against the base commit that `git apply` accepts, including all previously kept changes.

Send exactly one of <code> or <patch>. Alternatively the whole reply may be a single JSON object
with the string keys "hypothesis", __BOUND_KEY__and "code" or "patch"."""

_FORMAT_KB_LINE = (
    '\nOptional, before the candidate: <kb_query>search phrase</kb_query> (JSON key "kb_query").'
)


def build_system_prompt(arm: Arm, include_lxe_tool: bool = False) -> str:
    """Return the system prompt for one experimental arm.

    ``include_lxe_tool`` adds the ``<kb_query>`` tool description; the runner sets
    it only when a knowledge base is actually attached.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {', '.join(ARMS)}")
    parts = [_ROLE, _RULES]
    if arm == "B_lxe_method":
        parts.append(METHOD)
    elif arm == "C_baked":
        parts.append(_COMPACT)
    elif arm == "D_rl":
        parts.extend([_COMPACT, _RL_REWARD])
    if include_lxe_tool:
        parts.append(_KB_TOOL)
    bound = arm_requires_bound(arm)
    fmt = _FORMAT.replace("__BOUND__", _BOUND_LINE if bound else "").replace(
        "__BOUND_KEY__", '"bound", ' if bound else ""
    )
    parts.append(fmt + (_FORMAT_KB_LINE if include_lxe_tool else ""))
    return "\n\n".join(parts)


def arm_requires_bound(arm: str) -> bool:
    """Bounding is method step 2, so the ``A_base`` control is neither asked for nor graded on it."""
    return arm != "A_base"


def arm_shows_dead_list(arm: str) -> bool:
    """The dead list is method step 6; the ``A_base`` control sees only its plain history."""
    return arm != "A_base"


def _fmt_gain(gain: Any) -> str:
    return f"{gain * 100:+.2f}%" if isinstance(gain, (int, float)) else "n/a"


def format_turn_state(
    task: TaskSpec,
    turn: int,
    best_code: str,
    history: list[dict],
    dead_list: list[str],
    kb_hits: list[TechniqueHit] | None = None,
    show_dead_list: bool = True,
    note: str | None = None,
) -> str:
    """Render the user message for one turn: task, incumbent, history, dead list, KB hits.

    ``history`` entries are dicts with ``turn``, ``hypothesis``, ``outcome``
    (keep / reject / inconclusive / invalid / error), ``median_gain`` and ``reason``.
    ``show_dead_list=False`` omits the dead-list section (the ``A_base`` control).
    ``note`` is appended just before the closing instruction.
    """
    is_diff = task.metadata.get("candidate_format") == "diff"
    direction = "higher is better" if task.higher_is_better else "lower is better"
    lines = [
        f"# Task {task.task_id} (turn {turn})",
        f"suite: {task.suite} | engine: {task.engine} | hardware: {task.hardware} | metric: {direction}",
        f"candidate format: {'diff' if is_diff else 'code'}",
        "",
        "## Description",
        task.description.strip(),
    ]
    context = task.metadata.get("context")
    if context:
        lines += ["", "## Source context (at the base commit)", str(context).rstrip()]

    lines.append("")
    if is_diff:
        lines.append("## Current best patch (cumulative diff against the base commit)")
        lines.append(best_code.rstrip() if best_code.strip() else "(empty: the current best is the stock code)")
    else:
        lines += ["## Current best implementation", "```", best_code.rstrip(), "```"]

    lines += ["", "## History"]
    if history:
        for h in history:
            entry = (
                f"- turn {h.get('turn', '?')}: [{h.get('outcome', '?')}] "
                f"{str(h.get('hypothesis') or '(no hypothesis)').strip()} "
                f"| gain {_fmt_gain(h.get('median_gain'))}"
            )
            if h.get("reason"):
                entry += f" | {h['reason']}"
            lines.append(entry)
    else:
        lines.append("(no turns yet)")

    if show_dead_list:
        lines += ["", "## Dead list (measured dead ends; do not re-propose without saying what changed)"]
        lines += [f"- {d}" for d in dead_list] if dead_list else ["(empty)"]

    if kb_hits:
        lines += ["", "## Knowledge base hits"]
        for hit in kb_hits:
            hw = ", ".join(hit.hardware) if hit.hardware else "any"
            lines.append(f"- [{hit.id}] {hit.name} ({hit.category}; hardware: {hw}; source: {hit.source})")
            lines.append(f"  {hit.summary.strip()}")
            if hit.body:
                lines.append("  " + hit.body.strip().replace("\n", "\n  "))

    if note:
        lines += ["", note]
    lines += ["", "Propose the next single change in the required response format."]
    return "\n".join(lines)


# --------------------------------------------------------------------------- parsing


class ParsedProposal(BaseModel):
    """A model reply decomposed into the structured fields the loop needs."""

    hypothesis: str = ""
    bound: str = ""
    kb_query: str | None = None
    code: str | None = None
    patch: str | None = None
    errors: list[str] = Field(default_factory=list)

    @property
    def has_candidate(self) -> bool:
        return self.code is not None or self.patch is not None

    @property
    def ok(self) -> bool:
        return not self.errors


class PatchApplyError(ValueError):
    """A ``<patch>`` could not be applied to the incumbent."""


_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
# A reasoning block cut off by max_tokens never closes: drop it through to the end of the text.
_OPEN_THINK_RE = re.compile(r"<think(?:ing)?>.*\Z", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"\A\s*```[\w+-]*[ \t]*\n(.*?)\n?```\s*\Z", re.DOTALL)
_EDIT_BLOCK_RE = re.compile(
    r"^<{7} SEARCH[ \t]*\n(.*?)^={7}[ \t]*\n(.*?)^>{7} REPLACE[ \t]*$",
    re.DOTALL | re.MULTILINE,
)


def strip_reasoning(text: str) -> str:
    """Drop ``<think>`` blocks emitted by reasoning models, closed or truncated, before parsing.

    Draft answers inside an unfinished reasoning block must never be scored as the reply.
    """
    return _OPEN_THINK_RE.sub("", _THINK_RE.sub("", text))


def _strip_fence(text: str) -> str:
    m = _FENCE_RE.match(text)
    return m.group(1) if m else text


def extract_tag(text: str, tag: str) -> str | None:
    """Return the stripped content of the last ``<tag>...</tag>`` in ``text``."""
    matches = re.findall(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL | re.IGNORECASE)
    return matches[-1].strip() if matches else None


_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)[ \t]*\n(.*?)\n?```", re.DOTALL | re.IGNORECASE)


def _extract_block(text: str, tag: str) -> str | None:
    """Content from the first ``<tag>`` to the last ``</tag>`` (case-insensitive).

    Greedy on purpose: code may legitimately contain the closing tag as a string.
    """
    lower = text.lower()
    open_tok, close_tok = f"<{tag.lower()}>", f"</{tag.lower()}>"
    start = lower.find(open_tok)
    end = lower.rfind(close_tok)
    if start == -1 or end == -1 or end < start:
        return None
    body = _strip_fence(text[start + len(open_tok) : end]).strip("\n")
    return body if body.strip() else None


def _salvage_fenced_code(text: str) -> str | None:
    """Fallback: rescue a fenced Python block implementing a candidate if ``<code>`` tags were omitted."""
    matches = _PYTHON_FENCE_RE.findall(text)
    for block in reversed(matches):
        body = block.strip("\n")
        if "class ModelNew" in body or "def forward(" in body:
            return body
    return None


def _salvage_hypothesis(text: str, bound: str) -> str:
    """Extract a short hypothesis label when runnable code/patch was given without ``<hypothesis>``."""
    head = re.split(r"<(?:bound|code|patch|kb_query|kb_search)>", text, maxsplit=1, flags=re.IGNORECASE)[0]
    for line in head.splitlines():
        cleaned = line.strip(" #*-:")
        if cleaned and not cleaned.startswith("<"):
            return cleaned[:240]
    if bound:
        first_line = next((ln.strip(" #*-:") for ln in bound.splitlines() if ln.strip()), "")
        if first_line:
            return first_line[:240]
    return "candidate submission"


def _clean_str(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        value = json.dumps(value)
    return value if value.strip() else None


def _parse_json_reply(text: str) -> dict[str, Any] | None:
    body = _strip_fence(text).strip()
    if not body.startswith("{"):
        return None
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def parse_llm_response(text: str, require_bound: bool = True) -> ParsedProposal:
    """Parse an XML-tagged or JSON reply. Never raises; problems land in ``errors``.

    A reply is valid when it has a hypothesis, a bound (unless ``require_bound`` is
    False, as for the ``A_base`` control), and either exactly one candidate (``code``
    or ``patch``) or, as a pure lookup request, a ``kb_query``.
    """
    text = strip_reasoning(text or "")
    data = _parse_json_reply(text)
    if data is not None:
        proposal = ParsedProposal(
            hypothesis=(_clean_str(data.get("hypothesis")) or "").strip(),
            bound=(_clean_str(data.get("bound")) or "").strip(),
            kb_query=(_clean_str(data.get("kb_query") or data.get("kb_search")) or "").strip() or None,
            code=_clean_str(data.get("code")),
            patch=_clean_str(data.get("patch")),
        )
    else:
        hypothesis = extract_tag(text, "hypothesis") or ""
        bound = extract_tag(text, "bound") or ""
        kb_query = extract_tag(text, "kb_query") or extract_tag(text, "kb_search") or None
        code = _extract_block(text, "code")
        patch = _extract_block(text, "patch")
        if code is None and patch is None:
            code = _salvage_fenced_code(text)
        # If the model submitted runnable code/patch without <hypothesis>, salvage a short label
        # from pre-tag prose or <bound> (or fall back to a generic label) so valid GPU code is evaluated.
        if not hypothesis and (code is not None or patch is not None):
            hypothesis = _salvage_hypothesis(text, bound)
        proposal = ParsedProposal(
            hypothesis=hypothesis,
            bound=bound,
            kb_query=kb_query,
            code=code,
            patch=patch,
        )

    if proposal.has_candidate and not proposal.hypothesis:
        proposal.hypothesis = _salvage_hypothesis(text, proposal.bound)

    # Pure KB lookup turns do not need a hypothesis/bound before reading the KB.
    # Valid candidate submissions (<code>/<patch>) are always evaluated even if <hypothesis>/<bound>
    # tags were omitted or merged; bound presence is still recorded in proposal.bound for telemetry.
    is_pure_lookup = bool(proposal.kb_query) and not proposal.has_candidate
    if not is_pure_lookup and not proposal.has_candidate:
        if not proposal.hypothesis:
            proposal.errors.append("missing <hypothesis>")
        if require_bound and not proposal.bound:
            proposal.errors.append("missing <bound>")
    if proposal.code is not None and proposal.patch is not None:
        proposal.errors.append("both <code> and <patch> given; send exactly one")
    if not proposal.has_candidate and not proposal.kb_query:
        proposal.errors.append("missing <code> or <patch>")
    return proposal


def is_unified_diff(patch: str) -> bool:
    return bool(re.search(r"^(diff --git |--- \S)", patch, re.MULTILINE)) and "@@" in patch


def apply_patch(base: str, patch: str) -> str:
    """Apply SEARCH/REPLACE edit blocks to ``base`` and return the new text.

    Each SEARCH text must occur exactly once so an edit can never land on the
    wrong site silently.
    """
    blocks = _EDIT_BLOCK_RE.findall(patch)
    if not blocks:
        if is_unified_diff(patch):
            raise PatchApplyError(
                "unified diffs are only accepted for repository tasks; use SEARCH/REPLACE blocks"
            )
        raise PatchApplyError("no SEARCH/REPLACE block found in <patch>")
    out = base
    for i, (search, replace) in enumerate(blocks, start=1):
        if not search.strip():
            raise PatchApplyError(f"edit block {i}: empty SEARCH text")
        count = out.count(search)
        if count == 0 and search.endswith("\n") and out.count(search[:-1]) == 1:
            # The incumbent may lack a trailing newline on its last line.
            search, replace, count = search[:-1], replace.removesuffix("\n"), 1
        if count == 0:
            raise PatchApplyError(f"edit block {i}: SEARCH text not found in the current best")
        if count > 1:
            raise PatchApplyError(f"edit block {i}: SEARCH text occurs {count} times; make it unique")
        out = out.replace(search, replace, 1)
    return out
