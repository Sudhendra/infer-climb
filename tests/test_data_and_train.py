"""Unit tests for the contamination firewall, disjoint train split, and Fireworks SFT/sampler helpers."""

from __future__ import annotations

import json
from pathlib import Path

from infer_climb.data.contamination import ContaminationFirewall, REPO_ROOT, audit_sft_jsonl
from infer_climb.train.fireworks_sft import cosine_lr
from infer_climb.train.sampler_client import _split_think_prefix


def test_disjoint_kernelbench_train_has_zero_pilot_overlap() -> None:
    fw = ContaminationFirewall.load_default()
    assert len(fw.pilot_keys) == 20
    assert len(fw.trap_technique_ids) >= 15

    disjoint_path = REPO_ROOT / "benchmarks" / "kernelbench_train_disjoint.jsonl"
    fast_path = REPO_ROOT / "benchmarks" / "kernelbench_train_fast_100.jsonl"
    assert disjoint_path.exists() and fast_path.exists()

    for p in (disjoint_path, fast_path):
        rows = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
        assert len(rows) >= 100
        for r in rows:
            assert fw.check_kernelbench_task(r["level"], r["problem_id"], r["name"], r["code"]) is None


def test_contamination_firewall_blocks_pilot_traps_and_claude(tmp_path: Path) -> None:
    fw = ContaminationFirewall.load_default()
    clean_rec = {
        "id": "ok-1",
        "messages": [
            {"role": "system", "content": "You are an engineer."},
            {"role": "user", "content": "Optimize fused matmul + gelu."},
            {"role": "assistant", "reasoning_content": "Fuse epilogue.", "content": "<hypothesis>Fuse</hypothesis><code>pass</code>"},
        ],
        "metadata": {"mix": "kernel_chains", "source": "gpumode_kernelbot:pmpp_v2", "license": "CC-BY-4.0"},
    }
    assert fw.check_sft_record(clean_rec) == []

    # Blocks pilot task
    bad_pilot = json.loads(json.dumps(clean_rec))
    bad_pilot["metadata"].update({"level": 1, "problem_id": 36})
    assert any("pilot_key" in e for e in fw.check_sft_record(bad_pilot))

    # Blocks Claude transcript provenance / unknown license
    bad_claude = json.loads(json.dumps(clean_rec))
    bad_claude["metadata"].update({"source": "claude_chat_transcript", "license": "proprietary"})
    errs = fw.check_sft_record(bad_claude)
    assert any("disallowed_source" in e for e in errs)
    assert any("disallowed_license" in e for e in errs)

    # Blocks excluded lxe project (even inside list of dicts)
    assert fw.check_lxe_technique("some-id", "other:sudhendra-okc-2026") is not None
    assert fw.check_lxe_technique("some-id", "dsx", [{"project": "muse-serving"}]) is not None
    assert fw.check_lxe_technique("some-clean-id", "dsx", [{"project": "volta"}]) is None

    # Audit helper catches violations
    p = tmp_path / "sample.jsonl"
    p.write_text(json.dumps(clean_rec) + "\n" + json.dumps(bad_pilot) + "\n")
    rep = audit_sft_jsonl(p, fw)
    assert rep["total_rows"] == 2 and rep["violations_count"] == 1


def test_sampler_think_split_and_cosine_lr() -> None:
    r, c = _split_think_prefix("step 1\nstep 2</think><hypothesis>h</hypothesis><code>x</code>")
    assert r == "step 1\nstep 2" and c == "<hypothesis>h</hypothesis><code>x</code>"
    r2, c2 = _split_think_prefix("unfinished reasoning draft <code>bad</code>")
    assert c2.startswith("<think>") and "unfinished" in r2

    assert cosine_lr(1, 100, 1e-4, 1e-5, warmup_steps=5) == 2e-5
    assert cosine_lr(5, 100, 1e-4, 1e-5, warmup_steps=5) == 1e-4
    assert abs(cosine_lr(100, 100, 1e-4, 1e-5, warmup_steps=5) - 1e-5) < 1e-12
