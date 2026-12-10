"""Unit tests for the contamination firewall, disjoint train split, and Fireworks SFT/sampler helpers."""

from __future__ import annotations

import json
from pathlib import Path

from infer_climb.data.contamination import ContaminationFirewall, REPO_ROOT, audit_sft_jsonl
from infer_climb.loop.method_prompt import strip_reasoning
from infer_climb.train.fireworks_sft import cosine_lr, encode_sft_record
from infer_climb.train.fireworks_smoke import (
    DEFAULT_BASE_MODEL,
    DEFAULT_HF_TOKENIZER,
    INKLING_BASE_MODEL,
    INKLING_HF_TOKENIZER,
    SMOKE_EXAMPLES,
    build_sft_datum,
    compile_chat_template,
    detect_model_family,
    load_chat_tokenizer,
    normalize_reasoning_effort,
    resolve_hf_tokenizer,
)
from infer_climb.train.sampler_client import (
    _split_think_prefix,
    _strip_trailing_stops,
    parse_sampler_uri,
    split_reasoning_and_content,
)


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
    assert strip_reasoning(c2).strip() == ""

    assert cosine_lr(1, 100, 1e-4, 1e-5, warmup_steps=5) == 2e-5
    assert cosine_lr(5, 100, 1e-4, 1e-5, warmup_steps=5) == 1e-4
    assert abs(cosine_lr(100, 100, 1e-4, 1e-5, warmup_steps=5) - 1e-5) < 1e-12


def test_model_family_detection_and_sampler_uri_parsing() -> None:
    assert detect_model_family(DEFAULT_BASE_MODEL) == "glm"
    assert detect_model_family(DEFAULT_HF_TOKENIZER) == "glm"
    assert detect_model_family(INKLING_BASE_MODEL) == "inkling"
    assert detect_model_family(INKLING_HF_TOKENIZER) == "inkling"

    assert resolve_hf_tokenizer(base_model=DEFAULT_BASE_MODEL) == DEFAULT_HF_TOKENIZER
    assert resolve_hf_tokenizer(base_model=INKLING_BASE_MODEL) == INKLING_HF_TOKENIZER
    assert resolve_hf_tokenizer(hf_tokenizer="inkling") == INKLING_HF_TOKENIZER
    assert resolve_hf_tokenizer(hf_tokenizer="glm") == DEFAULT_HF_TOKENIZER

    assert normalize_reasoning_effort("glm", "medium") == "low"
    assert normalize_reasoning_effort("glm", "high") == "high"
    assert normalize_reasoning_effort("inkling", "medium") == "medium"
    assert normalize_reasoning_effort("inkling", "none") == "none"

    # Sampler URI parsing
    assert parse_sampler_uri("fw-sampler://train-wreck/run-1/smoke-step-5") == (
        "train-wreck/run-1/smoke-step-5",
        DEFAULT_HF_TOKENIZER,
    )
    assert parse_sampler_uri("fw-sampler://inkling::train-wreck/run-1/ckpt-2") == (
        "train-wreck/run-1/ckpt-2",
        INKLING_HF_TOKENIZER,
    )
    assert parse_sampler_uri("fw-sampler://glm::train-wreck/run-1/ckpt-2") == (
        "train-wreck/run-1/ckpt-2",
        DEFAULT_HF_TOKENIZER,
    )
    assert parse_sampler_uri("fw-sampler://train-wreck/run-1/inkling-smoke-2") == (
        "train-wreck/run-1/inkling-smoke-2",
        INKLING_HF_TOKENIZER,
    )
    assert parse_sampler_uri("fw-sampler://train-wreck/run-1/ckpt-2", hf_tokenizer="inkling") == (
        "train-wreck/run-1/ckpt-2",
        INKLING_HF_TOKENIZER,
    )


def test_inkling_and_generic_reasoning_split() -> None:
    # Standard Inkling-2-Small thinking + text response with trailing EOS stop token
    raw_ink = (
        "<|message_model|><|content_thinking|>Bound HBM traffic first.<|end_message|>"
        "<|message_model|><|content_text|><hypothesis>Fuse pass</hypothesis><code>pass</code><|end_message|>"
        "<|content_model_end_sampling|>"
    )
    cleaned = _strip_trailing_stops(raw_ink, ["<|content_model_end_sampling|>", "<|endoftext|>", "<|message_user|>"])
    reas, content = split_reasoning_and_content(cleaned, starts_in_think=False)
    assert reas == "Bound HBM traffic first."
    assert content == "<hypothesis>Fuse pass</hypothesis><code>pass</code>"

    # Inkling text-only response (reasoning_effort=none)
    raw_text_only = "<|message_model|><|content_text|>Reject: within noise band.<|end_message|>"
    reas_only, content_only = split_reasoning_and_content(raw_text_only, starts_in_think=False)
    assert reas_only == ""
    assert content_only == "Reject: within noise band."

    # Inkling truncated inside thinking (must mask draft code from strip_reasoning)
    raw_trunc = "<|message_model|><|content_thinking|>Draft reasoning <code>incomplete()</code>"
    reas_tr, content_tr = split_reasoning_and_content(raw_trunc, starts_in_think=False)
    assert "Draft reasoning" in reas_tr
    assert content_tr.startswith("<think>")
    assert strip_reasoning(content_tr).strip() == ""

    # Generic <think>...</think> when prompt does not pre-open <think>
    r_gen, c_gen = split_reasoning_and_content("<think>check bound</think>final reply", starts_in_think=False)
    assert r_gen == "check bound" and c_gen == "final reply"


def test_offline_template_compilation_and_datum_prefix_alignment() -> None:
    """Verify both GLM-style and Inkling-style templates compile and preserve strict prefix & EOS alignment offline."""
    from types import SimpleNamespace

    class _DummyTokenizer:
        """Deterministic word/special-token tokenizer for offline tests."""

        SPECIALS = [
            "<|message_system|>",
            "<|message_user|>",
            "<|message_model|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<think>",
            "</think>",
            "<|endoftext|>",
        ]

        def __init__(self) -> None:
            self.vocab: dict[str, int] = {tok: 1000 + i for i, tok in enumerate(self.SPECIALS)}

        def encode(self, text: str, add_special_tokens: bool = False) -> SimpleNamespace:
            ids: list[int] = []
            i = 0
            while i < len(text):
                matched = None
                for sp in self.SPECIALS:
                    if text.startswith(sp, i):
                        matched = sp
                        break
                if matched is not None:
                    ids.append(self.vocab[matched])
                    i += len(matched)
                else:
                    ch = text[i]
                    ids.append(ord(ch))
                    i += 1
            return SimpleNamespace(ids=ids)

    tok = _DummyTokenizer()
    inkling_eos_id = tok.vocab["<|content_model_end_sampling|>"]
    glm_eos_id = tok.vocab["<|endoftext|>"]

    # Inkling-style template using {% generation %} tags and explicit <|content_model_end_sampling|>
    inkling_tmpl = compile_chat_template(
        "{%- for m in messages -%}"
        "{%- if m.role == 'system' -%}<|message_system|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- elif m.role == 'user' -%}<|message_user|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- elif m.role == 'assistant' -%}"
        "{%- generation -%}"
        "{%- if m.reasoning_content -%}<|message_model|><|content_thinking|>{{ m.reasoning_content }}<|end_message|>{%- endif -%}"
        "<|message_model|><|content_text|>{{ m.content }}<|end_message|><|content_model_end_sampling|>"
        "{%- endgeneration -%}"
        "{%- endif -%}"
        "{%- endfor -%}"
    )
    glm_tmpl = compile_chat_template(
        "{%- for m in messages -%}"
        "{%- if m.role == 'system' -%}<|system|>{{ m.content }}"
        "{%- elif m.role == 'user' -%}<|user|>{{ m.content }}"
        "{%- elif m.role == 'assistant' -%}<|assistant|><think>{{ m.reasoning_content }}</think>{{ m.content }}"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|assistant|><think>{%- endif -%}"
    )

    ex = SMOKE_EXAMPLES[0]
    rec = {
        "messages": [
            {"role": "system", "content": ex["system"]},
            {"role": "user", "content": ex["user"]},
            {"role": "assistant", "reasoning_content": ex["reasoning"], "content": ex["assistant"]},
        ]
    }

    for tmpl, eos_id in ((inkling_tmpl, inkling_eos_id), (glm_tmpl, glm_eos_id)):
        d = build_sft_datum(tok, tmpl, eos_id, ex)
        targets = d.loss_fn_inputs["target_tokens"].to_numpy()
        weights = d.loss_fn_inputs["weights"].to_numpy()
        assert int(targets[-1]) == eos_id
        # Never duplicate EOS token
        assert int(targets[-2]) != eos_id
        assert float(weights[0]) == 0.0
        assert float(weights[-1]) == 1.0

        enc = encode_sft_record(tok, tmpl, eos_id, rec)
        assert enc is not None
        datum, n_in, n_resp = enc
        assert n_in > 0 and n_resp > 0
        assert int(datum.loss_fn_inputs["target_tokens"].to_numpy()[-1]) == eos_id


def test_cached_glm_and_inkling_tokenizers_if_present() -> None:
    """When HF tokenizers are already cached locally, verify exact config & prefix alignment for both families."""
    from huggingface_hub import hf_hub_download

    for repo, expected_starts_in_think, expected_eos_tok in (
        (DEFAULT_HF_TOKENIZER, True, "<|endoftext|>"),
        (INKLING_HF_TOKENIZER, False, "<|content_model_end_sampling|>"),
    ):
        try:
            hf_hub_download(repo, "tokenizer.json", local_files_only=True)
            hf_hub_download(repo, "chat_template.jinja", local_files_only=True)
            hf_hub_download(repo, "generation_config.json", local_files_only=True)
            hf_hub_download(repo, "tokenizer_config.json", local_files_only=True)
        except Exception:
            continue

        tok, tmpl, eos_id, stop_strings, starts_in_think, template_kwargs = load_chat_tokenizer(repo)
        assert starts_in_think is expected_starts_in_think
        assert expected_eos_tok in stop_strings
        assert tok.decode([eos_id], skip_special_tokens=False) == expected_eos_tok

        d = build_sft_datum(tok, tmpl, eos_id, SMOKE_EXAMPLES[0], template_kwargs=template_kwargs)
        targets = d.loss_fn_inputs["target_tokens"].to_numpy()
        weights = d.loss_fn_inputs["weights"].to_numpy()
        assert int(targets[-1]) == eos_id
        assert int(targets[-2]) != eos_id
        assert float(weights[0]) == 0.0 and float(weights[-1]) == 1.0
