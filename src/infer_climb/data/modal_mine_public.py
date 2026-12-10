"""Remote Modal CPU miner for public GPU kernel & serving optimization datasets.

Streams and filters large Hugging Face Parquet files strictly INSIDE a cheap Modal
CPU container (4 vCPU, 12 GiB RAM — ZERO local Mac RAM/disk touched) and returns
compact, deduplicated, verified optimization transitions:
  1. ``GPUMODE/kernelbot-data`` (CC-BY-4.0):
     - verified speedup chains (``passed=True``, >=1.05x faster on same problem/user/GPU)
     - real bug->fix recovery pairs (failed with ``job_error`` -> passing fix within 60m)
  2. ``paradigmxyz/muse-spark-open-kernel-challenge`` (Apache-2.0):
     - ``serving`` unified diff patches + notes + throughput improvements (capped <=450)
     - ``kernels`` verified speedup chains (capped <=400 to prevent Hopper overfitting)

Usage::

    .venv/bin/modal run src/infer_climb/data/modal_mine_public.py --out-dir data/raw_mined
"""

from __future__ import annotations

import difflib
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import modal

app = modal.App("infer-climb-data-miner")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "pyarrow>=17.0.0",
    "huggingface_hub>=0.26.0",
    "hf-transfer>=0.1.8",
)


def _decode_code(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    s = str(raw)
    if s.startswith("\\x") and len(s) > 4:
        try:
            return bytes.fromhex(s[2:]).decode("utf-8", errors="replace")
        except ValueError:
            pass
    return s


def _parse_ts(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, datetime):
        return val.timestamp()
    s = str(val).strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _changed_lines(a: str, b: str) -> int:
    diff = list(difflib.unified_diff(a.splitlines(), b.splitlines(), n=0))
    return sum(1 for ln in diff if (ln.startswith("+") or ln.startswith("-")) and not ln.startswith(("+++", "---")))


def _code_hash(s: str) -> str:
    return hashlib.sha256(" ".join(s.split()).encode("utf-8")).hexdigest()[:16]


@app.function(
    image=image,
    cpu=4.0,
    memory=12288,
    timeout=1800,
    env={"HF_HUB_ENABLE_HF_TRANSFER": "1"},
)
def mine_kernelbot_config(
    filename: str,
    config_label: str,
    max_speedups: int = 600,
    max_bugfixes: int = 250,
    max_per_user_problem: int = 8,
    min_speedup: float = 1.05,
    max_code_chars: int = 18000,
) -> dict[str, Any]:
    """Stream one GPUMODE/kernelbot-data parquet file on Modal CPU and mine pairs."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    lb_path = hf_hub_download("GPUMODE/kernelbot-data", "leaderboards.parquet", repo_type="dataset")
    lb_tbl = pq.read_table(lb_path)
    lb_desc: dict[str, str] = {}
    for row in lb_tbl.to_pylist():
        if row.get("name"):
            lb_desc[str(row["name"])] = str(row.get("description") or "")[:1500]

    p = hf_hub_download("GPUMODE/kernelbot-data", filename, repo_type="dataset")
    pf = pq.ParquetFile(p)
    avail = set(pf.schema_arrow.names)
    want = [
        c
        for c in (
            "submission_id",
            "problem_name",
            "user_id",
            "submission_time",
            "status",
            "job_error",
            "score",
            "passed",
            "runner",
            "gpu_types",
            "code",
            "file_name",
        )
        if c in avail
    ]

    # Collect lightweight metadata + code grouped by (problem_name, user_id, runner)
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    total_rows = 0
    for batch in pf.iter_batches(batch_size=8192, columns=want):
        cols = batch.to_pydict()
        n = len(cols[want[0]])
        total_rows += n
        for i in range(n):
            code = _decode_code(cols["code"][i]) if "code" in cols else ""
            if not (200 <= len(code) <= max_code_chars):
                continue
            prob = str(cols["problem_name"][i] or "unknown") if "problem_name" in cols else "unknown"
            uid = str(cols["user_id"][i] or "anon") if "user_id" in cols else "anon"
            runner = str(cols["runner"][i] or "") if "runner" in cols else ""
            if not runner and "gpu_types" in cols and cols["gpu_types"][i]:
                gt = cols["gpu_types"][i]
                runner = ",".join(gt) if isinstance(gt, list) else str(gt)
            ts = _parse_ts(cols["submission_time"][i]) if "submission_time" in cols else None
            if ts is None:
                continue
            score = cols["score"][i] if "score" in cols else None
            try:
                score_f = float(score) if score is not None and float(score) > 0 else None
            except (TypeError, ValueError):
                score_f = None
            passed = bool(cols["passed"][i]) if "passed" in cols and cols["passed"][i] is not None else (
                str(cols.get("status", [""])[i]).lower() == "succeeded" and score_f is not None
            )
            err = str(cols["job_error"][i] or "").strip() if "job_error" in cols else ""
            status_s = str(cols["status"][i] or "").strip().lower() if "status" in cols else ""
            if not err and (not passed) and status_s in ("failed", "error", "timeout", "wrong_answer"):
                err = f"submission {status_s} (failed correctness or compile/runtime check)"
            gpu_key = runner.split("_")[0] if runner else "GPU"
            groups[(prob, uid, gpu_key)].append(
                {
                    "ts": ts,
                    "score": score_f,
                    "passed": passed,
                    "err": err[:1200],
                    "has_real_err": bool(cols.get("job_error", [None])[i]) if "job_error" in cols else False,
                    "code": code,
                    "hash": _code_hash(code),
                    "sid": cols["submission_id"][i] if "submission_id" in cols else i,
                }
            )

    speedups: list[dict[str, Any]] = []
    bugfixes: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    up_speed_counts: dict[tuple[str, str], int] = defaultdict(int)
    up_bug_counts: dict[tuple[str, str], int] = defaultdict(int)

    for (prob, uid, runner), items in groups.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda r: r["ts"])
        # 1. Speedup chain: track best passing incumbent so far (score = runtime in seconds, lower is better)
        best: dict[str, Any] | None = None
        last_fail: dict[str, Any] | None = None
        for cur in items:
            if cur["passed"] and cur["score"] is not None:
                # Check bug->fix against immediately preceding failure within 60 minutes
                if (
                    last_fail is not None
                    and last_fail["err"]
                    and (cur["ts"] - last_fail["ts"]) <= 3600
                    and last_fail["hash"] != cur["hash"]
                    and up_bug_counts[(prob, uid)] < max_per_user_problem
                ):
                    pair_key = (last_fail["hash"], cur["hash"])
                    chg = _changed_lines(last_fail["code"], cur["code"])
                    if pair_key not in seen_pairs and 1 <= chg <= 200:
                        seen_pairs.add(pair_key)
                        up_bug_counts[(prob, uid)] += 1
                        bugfixes.append(
                            {
                                "kind": "bugfix",
                                "source": f"gpumode_kernelbot:{config_label}",
                                "license": "CC-BY-4.0",
                                "problem_name": prob,
                                "description": lb_desc.get(prob, f"Optimize GPU kernel for {prob}."),
                                "hardware": runner or "NVIDIA GPU",
                                "before_code": last_fail["code"],
                                "after_code": cur["code"],
                                "error_msg": last_fail["err"],
                                "has_real_err": last_fail.get("has_real_err", False),
                                "after_score": cur["score"],
                                "changed_lines": chg,
                            }
                        )
                last_fail = None

                # Check speedup against best incumbent
                if best is not None and cur["score"] < best["score"]:
                    ratio = best["score"] / cur["score"]
                    if (
                        min_speedup <= ratio <= 50.0
                        and best["hash"] != cur["hash"]
                        and up_speed_counts[(prob, uid)] < max_per_user_problem
                    ):
                        pair_key = (best["hash"], cur["hash"])
                        chg = _changed_lines(best["code"], cur["code"])
                        if pair_key not in seen_pairs and 3 <= chg <= 250:
                            seen_pairs.add(pair_key)
                            up_speed_counts[(prob, uid)] += 1
                            speedups.append(
                                {
                                    "kind": "speedup",
                                    "source": f"gpumode_kernelbot:{config_label}",
                                    "license": "CC-BY-4.0",
                                    "problem_name": prob,
                                    "description": lb_desc.get(prob, f"Optimize GPU kernel for {prob}."),
                                    "hardware": runner or "NVIDIA GPU",
                                    "before_code": best["code"],
                                    "after_code": cur["code"],
                                    "before_score": best["score"],
                                    "after_score": cur["score"],
                                    "speedup": round(ratio, 4),
                                    "changed_lines": chg,
                                }
                            )
                    best = cur
                elif best is None:
                    best = cur
            else:
                if cur["err"]:
                    last_fail = cur

    # Balance across problems by sorting by speedup desc within each problem, round-robin sampling
    def _round_robin(rows: list[dict[str, Any]], cap: int, sort_key: Any) -> list[dict[str, Any]]:
        by_p: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_p[r["problem_name"]].append(r)
        for p_rows in by_p.values():
            p_rows.sort(key=sort_key, reverse=True)
        out: list[dict[str, Any]] = []
        keys = sorted(by_p.keys())
        idx = 0
        while len(out) < cap and any(by_p.values()):
            k = keys[idx % len(keys)]
            if by_p[k]:
                out.append(by_p[k].pop(0))
            idx += 1
            if idx > cap * (len(keys) + 2):
                break
        return out

    sel_speed = _round_robin(speedups, max_speedups, lambda r: r["speedup"])
    sel_bug = _round_robin(bugfixes, max_bugfixes, lambda r: (1 if r.get("has_real_err") else 0, len(r["error_msg"])))
    return {
        "config": config_label,
        "total_rows_scanned": total_rows,
        "raw_speedups": len(speedups),
        "raw_bugfixes": len(bugfixes),
        "selected_speedups": len(sel_speed),
        "selected_bugfixes": len(sel_bug),
        "records": sel_speed + sel_bug,
    }


@app.function(
    image=image,
    cpu=4.0,
    memory=12288,
    timeout=1800,
    env={"HF_HUB_ENABLE_HF_TRANSFER": "1"},
)
def mine_muse_spark(
    max_serving: int = 420,
    max_kernels: int = 380,
) -> dict[str, Any]:
    """Mine serving diffs + capped kernel speedups from paradigmxyz/muse-spark-open-kernel-challenge."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo = "paradigmxyz/muse-spark-open-kernel-challenge"
    # 1. Serving patches (99.9 MB)
    s_path = hf_hub_download(repo, "serving/train-00000.parquet", repo_type="dataset")
    s_tbl = pq.read_table(s_path)
    serving_rows: list[dict[str, Any]] = []
    seen_patches: set[str] = set()
    by_user: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in s_tbl.to_pylist():
        patch = str(row.get("patch") or "").strip()
        notes = str(row.get("notes") or "").strip()
        flags = str(row.get("launch_flags") or "").strip()
        score = row.get("score")
        try:
            score_f = float(score) if score is not None else 0.0
        except (TypeError, ValueError):
            score_f = 0.0
        if score_f < 1.05 or not patch or "@@" not in patch:
            continue
        login = str(row.get("github_login") or "anon")
        # Split multi-file patches into focused per-file unified diffs so large serving PRs yield clean hunks
        if len(patch) <= 12000:
            chunks = [patch]
        else:
            parts = patch.split("\n--- a/")
            chunks = []
            for idx_p, part in enumerate(parts):
                p_txt = part if idx_p == 0 else ("--- a/" + part)
                if "@@" in p_txt and 200 <= len(p_txt) <= 10000:
                    chunks.append(p_txt.strip())
            chunks = chunks[:4]
        for chunk in chunks:
            ph = _code_hash(chunk)
            if ph in seen_patches:
                continue
            seen_patches.add(ph)
            by_user[login].append(
                {
                    "kind": "serving_patch",
                    "source": "muse_spark:serving",
                    "license": "Apache-2.0",
                    "problem_name": f"sglang_serving_{login}",
                    "hardware": "8xH200",
                    "engine": "sglang",
                    "score": round(score_f, 4),
                    "relative_throughput": row.get("relative_throughput"),
                    "launch_flags": flags[:1500],
                    "notes": notes[:4000],
                    "patch": chunk,
                    "ts": _parse_ts(row.get("submitted_at")) or 0.0,
                }
            )

    # Round-robin across github_logins (highest score first) for diversity
    for rows in by_user.values():
        rows.sort(key=lambda r: r["score"], reverse=True)
    users = sorted(by_user.keys())
    idx = 0
    while len(serving_rows) < max_serving and any(by_user.values()):
        u = users[idx % len(users)]
        if by_user[u]:
            serving_rows.append(by_user[u].pop(0))
        idx += 1
        if idx > max_serving * (len(users) + 2):
            break

    # 2. Kernels (only first 2 shards, capped <= max_kernels to avoid Hopper overfitting)
    kernel_records: list[dict[str, Any]] = []
    k_cols_seen: list[str] = []
    for shard in ("kernels/train-00000.parquet", "kernels/train-00001.parquet"):
        k_path = hf_hub_download(repo, shard, repo_type="dataset")
        pf = pq.ParquetFile(k_path)
        k_cols_seen = list(pf.schema_arrow.names)
        # Inspect schema dynamically
        cols_set = set(k_cols_seen)
        code_col = next((c for c in ("code", "source", "kernel_code", "submission_code") if c in cols_set), None)
        score_col = next((c for c in ("score", "speedup", "runtime_us", "latency_us", "time_us") if c in cols_set), None)
        user_col = next((c for c in ("github_login", "user_id", "author", "username") if c in cols_set), None)
        prob_col = next((c for c in ("problem", "problem_name", "kernel_name", "task", "op_name", "benchmark") if c in cols_set), None)
        ts_col = next((c for c in ("submitted_at", "created_at", "timestamp", "submission_time") if c in cols_set), None)
        if not (code_col and score_col):
            continue
        want = [c for c in (code_col, score_col, user_col, prob_col, ts_col, "passed", "status", "notes") if c and c in cols_set]
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for batch in pf.iter_batches(batch_size=4096, columns=want):
            d = batch.to_pydict()
            n = len(d[code_col])
            for i in range(n):
                code = _decode_code(d[code_col][i])
                if not (250 <= len(code) <= 12000):
                    continue
                if "passed" in d and d["passed"][i] is False:
                    continue
                try:
                    sc = float(d[score_col][i])
                except (TypeError, ValueError):
                    continue
                if sc <= 0:
                    continue
                prob = str(d[prob_col][i]) if prob_col and d[prob_col][i] else "muse_kernel"
                uid = str(d[user_col][i]) if user_col and d[user_col][i] else "anon"
                ts = _parse_ts(d[ts_col][i]) if ts_col else float(i)
                groups[(prob, uid)].append({"ts": ts or 0.0, "score": sc, "code": code, "hash": _code_hash(code)})
        higher_better = score_col in ("score", "speedup")
        seen_k: set[tuple[str, str]] = set()
        for (prob, uid), items in groups.items():
            if len(items) < 2:
                continue
            items.sort(key=lambda r: r["ts"])
            best = items[0]
            taken = 0
            for cur in items[1:]:
                ratio = (cur["score"] / best["score"]) if higher_better else (best["score"] / cur["score"])
                if 1.05 <= ratio <= 20.0 and cur["hash"] != best["hash"] and taken < 3:
                    pk = (best["hash"], cur["hash"])
                    chg = _changed_lines(best["code"], cur["code"])
                    if pk not in seen_k and 3 <= chg <= 250:
                        seen_k.add(pk)
                        taken += 1
                        kernel_records.append(
                            {
                                "kind": "speedup",
                                "source": "muse_spark:kernels",
                                "license": "Apache-2.0",
                                "problem_name": prob,
                                "description": f"Optimize GPU kernel '{prob}' (Muse Spark OKC Hopper track).",
                                "hardware": "H200",
                                "before_code": best["code"],
                                "after_code": cur["code"],
                                "before_score": best["score"],
                                "after_score": cur["score"],
                                "speedup": round(ratio, 4),
                                "changed_lines": chg,
                            }
                        )
                    best = cur
        if len(kernel_records) >= max_kernels:
            break

    kernel_records.sort(key=lambda r: r["speedup"], reverse=True)
    kernel_records = kernel_records[:max_kernels]
    return {
        "serving_selected": len(serving_rows),
        "kernels_selected": len(kernel_records),
        "kernel_schema_cols": k_cols_seen,
        "serving_records": serving_rows,
        "kernel_records": kernel_records,
    }


@app.local_entrypoint()
def main(out_dir: str = "data/raw_mined") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    kb_configs = [
        ("pmpp_v2_submissions.parquet", "pmpp_v2", 550, 220),
        ("trimul_submissions.parquet", "trimul", 350, 180),
        ("helion_b200_nebius_submissions.parquet", "helion_b200", 200, 80),
        ("nvidia_nvfp4_submissions.parquet", "nvidia_nvfp4", 600, 260),
        ("linalg_submissions.parquet", "linalg", 500, 220),
        ("amd_1_1m_competition_submissions.parquet", "amd_1_1m", 450, 180),
    ]

    # Fan out all 5 kernelbot miners + 1 muse-spark miner in parallel on Modal CPU!
    kb_handles = [
        mine_kernelbot_config.spawn(fn, lbl, max_speedups=ms, max_bugfixes=mb)
        for fn, lbl, ms, mb in kb_configs
    ]
    muse_handle = mine_muse_spark.spawn(max_serving=420, max_kernels=380)

    all_kernel_pairs: list[dict[str, Any]] = []
    stats: list[dict[str, Any]] = []
    for h in kb_handles:
        res = h.get()
        recs = res.pop("records")
        stats.append(res)
        all_kernel_pairs.extend(recs)
        print(f"kernelbot[{res['config']}]: scanned={res['total_rows_scanned']} speedups={res['selected_speedups']}/{res['raw_speedups']} bugfixes={res['selected_bugfixes']}/{res['raw_bugfixes']}")

    muse = muse_handle.get()
    serving_recs = muse.pop("serving_records")
    muse_k_recs = muse.pop("kernel_records")
    all_kernel_pairs.extend(muse_k_recs)
    print(f"muse_spark: serving={muse['serving_selected']} kernels={muse['kernels_selected']} cols={muse['kernel_schema_cols']}")

    (out / "kernel_transitions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in all_kernel_pairs))
    (out / "serving_patches.jsonl").write_text("".join(json.dumps(r) + "\n" for r in serving_recs))
    (out / "mining_stats.json").write_text(json.dumps({"kernelbot": stats, "muse_spark": muse}, indent=2))
    print(f"Wrote {len(all_kernel_pairs)} kernel transitions and {len(serving_recs)} serving patches to {out}")
