"""Build Mix 3B: clean CC0 engineering decision & dead-end-pruning SFT rows from lxe KB.

Reads ``lxe/inference-optimization``'s local SQLite catalog, strictly excludes ALL
OKC Trap Suite ``reference_technique_id``s and ``CLEAN_EXCLUDE_PROJECTS`` via
``ContaminationFirewall``, and uses ``GLM-5.3-Flash`` (parallel workers) to turn
each clean CC0 technique into crisp, grounded training rows:
  1. ``bound_and_plan`` -- workload bottleneck -> concise roofline bound + concrete mechanism/code sketch
  2. ``regime_reject``  -- technique proposed in the WRONG hardware/bottleneck/noise regime -> reject + arithmetic diagnosis

Cost: ~1,000 rows via GLM-5.3-Flash (~$0.25-$0.35 total).
License: CC0-1.0 (from lxe/inference-optimization) + on-policy open-weight GLM-5.3-Flash.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from infer_climb.data.contamination import ContaminationFirewall
from infer_climb.loop.runner import OpenAICompatClient

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
DEFAULT_MODEL = "accounts/fireworks/models/glm-5p3-flash"
DEFAULT_SQLITE = (
    Path(os.environ.get("LXE_LOCAL_REPO", "../inference-optimization"))
    / "browser"
    / ".generated"
    / "catalog.sqlite"
)

GEN_SYSTEM = (
    "You are constructing concise, technically rigorous GPU/inference-engineering SFT training pairs "
    "from a CC0 reference card. Stay 100% grounded in the card's real hardware/math facts. "
    "Return ONLY valid JSON with no markdown fences."
)

BOUND_PLAN_PROMPT = """\
Reference technique card (CC0):
- id: {id}
- name: {name}
- category: {category}
- summary: {summary}
- body:
{body}

Create ONE realistic, self-contained inference-engineering task where an engineer faces a bottleneck matching this technique, and the ideal assistant response applies the method (model metric -> arithmetic upper bound -> concrete single-lever implementation plan or kernel/engine snippet).

Return strict JSON with keys:
- "user_prompt": concrete task with realistic tensor shapes / GPU / latency or throughput numbers (120-260 words). Do NOT name the technique id.
- "reasoning": crisp step-by-step bottleneck arithmetic and decision rule (80-220 words, no fluff).
- "assistant_reply": structured reply containing <hypothesis>...</hypothesis>, <bound>...</bound>, and a concise <plan>...</plan> with concrete Triton/CUDA/PyTorch/engine implementation details (120-300 words).
"""

REGIME_REJECT_PROMPT = """\
Reference technique card (CC0):
- id: {id}
- name: {name}
- category: {category}
- summary: {summary}
- body:
{body}

Create ONE realistic triage scenario where a developer proposes applying this technique (or a naive variant of it) in the WRONG regime (e.g., wrong hardware architecture, wrong bottleneck phase, gain smaller than A/A noise floor, or violating numerical exactness / memory gate), so the right engineering verdict is to REJECT or FIX_BUG rather than merge blindly.

Return strict JSON with keys:
- "user_prompt": concrete scenario + measurement table / code snippet + question asking whether to keep, reject, or fix_bug (120-250 words). Do NOT hint the answer in the wording.
- "label": either "reject" or "fix_bug".
- "reasoning": crisp diagnostic math / hardware check proving why it fails in this regime (80-200 words).
- "assistant_reply": concise <analysis>...</analysis> followed by <label>reject</label> or <label>fix_bug</label>.
"""

REGIME_KEEP_PROMPT = """\
Reference technique card (CC0):
- id: {id}
- name: {name}
- category: {category}
- summary: {summary}
- body:
{body}

Create ONE realistic triage scenario where a developer applies this technique cleanly in the RIGHT hardware/bottleneck regime, with a paired ABBA measurement cleanly above the A/A noise floor, exactness passing (rtol/KL within gate), memory within budget, and no capture-lint hacks, so the right engineering verdict is KEEP.

Return strict JSON with keys:
- "user_prompt": concrete scenario + measurement table (including A/A noise band, paired ABBA median & min gain, exactness & memory numbers) + question asking whether to keep, reject, or fix_bug (120-250 words). Do NOT hint the answer in the wording.
- "label": "keep".
- "reasoning": crisp verification math checking regime fit, noise-band margin, exactness, and memory gate (80-180 words).
- "assistant_reply": concise <analysis>...</analysis> followed by <label>keep</label>.
"""

TRAIN_BOUND_SYSTEM = (
    "You are an inference-performance engineer. Model the bottleneck first, bound each lever with "
    "arithmetic before building it, and propose one concrete, numerically exact change."
)

TRAIN_TRIAGE_SYSTEM = (
    "You are an inference-performance engineer auditing a proposed GPU kernel or serving change. "
    "Check the hardware regime, arithmetic bound, paired A/A noise floor, exactness, and memory gate, "
    "then reply with <analysis>...</analysis> and <label>keep|reject|fix_bug</label>."
)


def _parse_json_obj(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        if s.endswith("```"):
            s = s[:-3]
    s = s.strip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(s[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def load_clean_techniques(sqlite_path: Path, fw: ContaminationFirewall) -> list[dict[str, Any]]:
    db = sqlite3.connect(str(sqlite_path))
    cur = db.cursor()
    rows = cur.execute(
        "SELECT id, name, category, project, summary, metadata, body FROM techniques ORDER BY id"
    ).fetchall()
    db.close()

    clean: list[dict[str, Any]] = []
    excluded = 0
    for tid, name, cat, proj, summary, meta_raw, body in rows:
        meta = {}
        try:
            meta = json.loads(meta_raw) if meta_raw else {}
        except Exception:
            pass
        raw_projs = list(meta.get("projects") or [])
        projects = [
            str(p.get("project") or p.get("name") or p.get("id") or p) if isinstance(p, dict) else str(p)
            for p in raw_projs
            if p
        ]
        if fw.check_lxe_technique(str(tid), str(proj or ""), projects) is not None:
            excluded += 1
            continue
        clean.append(
            {
                "id": str(tid),
                "name": str(name),
                "category": str(cat),
                "project": str(proj or ""),
                "projects": projects,
                "summary": str(summary or ""),
                "body": str(body or "")[:2400],
            }
        )
    print(f"Loaded {len(clean)} clean CC0 lxe techniques ({excluded} excluded by ContaminationFirewall)")
    return clean


def _generate_one(
    tech: dict[str, Any],
    mode: str,
    client: OpenAICompatClient,
    write_lock: threading.Lock,
    out_path: Path,
) -> bool:
    if mode == "bound_and_plan":
        tmpl = BOUND_PLAN_PROMPT
    elif mode == "regime_keep":
        tmpl = REGIME_KEEP_PROMPT
    else:
        tmpl = REGIME_REJECT_PROMPT
    prompt = tmpl.format(**tech)
    resp = client.chat(
        [{"role": "system", "content": GEN_SYSTEM}, {"role": "user", "content": prompt}],
        temperature=0.5,
        max_tokens=4096,
    )
    obj = _parse_json_obj(resp.text)
    if not obj:
        return False
    u = str(obj.get("user_prompt") or "").strip()
    r = str(obj.get("reasoning") or "").strip()
    a = str(obj.get("assistant_reply") or "").strip()
    if len(u) < 60 or len(a) < 60 or len(r) < 30:
        return False
    if mode == "bound_and_plan" and ("<hypothesis>" not in a or "<bound>" not in a):
        return False
    if mode in ("regime_reject", "regime_keep") and "<label>" not in a:
        return False
    if mode == "regime_keep" and "<label>keep</label>" not in a.lower():
        return False

    rec = {
        "id": f"lxe:{tech['id']}:{mode}",
        "messages": [
            {"role": "system", "content": TRAIN_BOUND_SYSTEM if mode == "bound_and_plan" else TRAIN_TRIAGE_SYSTEM},
            {"role": "user", "content": u},
            {"role": "assistant", "reasoning_content": r, "content": a},
        ],
        "metadata": {
            "mix": "lxe_decisions",
            "source": f"lxe_cc0:{mode}",
            "license": "CC0-1.0",
            "technique_id": tech["id"],
            "problem_name": tech["id"],
            "category": tech["category"],
            "project": tech["project"],
            "projects": tech["projects"],
        },
    }
    with write_lock:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean CC0 lxe decision SFT rows")
    parser.add_argument("--sqlite", type=Path, default=DEFAULT_SQLITE)
    parser.add_argument("--out", type=Path, default=Path("data/lxe_sft_pairs.jsonl"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=550, help="Number of techniques to process")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["bound_and_plan", "regime_reject"],
        choices=["bound_and_plan", "regime_reject", "regime_keep"],
    )
    args = parser.parse_args()

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY must be set in environment")

    fw = ContaminationFirewall.load_default()
    techs = load_clean_techniques(args.sqlite, fw)
    # Prioritize diverse categories evenly by interleaving by category
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for t in techs:
        by_cat.setdefault(t["category"], []).append(t)
    ordered: list[dict[str, Any]] = []
    cats = sorted(by_cat.keys())
    while len(ordered) < min(args.limit, len(techs)) and any(by_cat.values()):
        for c in cats:
            if by_cat[c]:
                ordered.append(by_cat[c].pop(0))
                if len(ordered) >= args.limit:
                    break

    done_ids: set[str] = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass

    jobs = [
        (t, mode)
        for t in ordered
        for mode in args.modes
        if f"lxe:{t['id']}:{mode}" not in done_ids
    ]
    print(f"Generating {len(jobs)} clean lxe CC0 rows ({len(done_ids)} already done) with {args.workers} workers...")

    client = OpenAICompatClient(
        FIREWORKS_BASE_URL,
        api_key=api_key,
        model=args.model,
        extra_body={"reasoning_effort": "low"},
    )
    lock = threading.Lock()
    ok = 0
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_generate_one, t, m, client, lock, args.out) for t, m in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            try:
                if fut.result():
                    ok += 1
            except Exception as exc:
                print(f"  warn [{idx}/{len(jobs)}]: {exc}")
            if idx % 100 == 0 or idx == len(jobs):
                print(f"  progress {idx}/{len(jobs)} | ok={ok} | elapsed={time.monotonic()-t0:.0f}s")
    print(f"Finished lxe SFT generation: {ok}/{len(jobs)} written -> {args.out}")


if __name__ == "__main__":
    main()
