"""Unit tests for paired A/B gating, memory/exactness gates, and GRPO reward computation."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from infer_climb.verifier import (
    MIB_TO_GB,
    LintReport,
    PairedRun,
    calibrate_aa_band,
    check_exactness,
    check_memory_gate,
    compute_reward,
    evaluate_paired_ab,
)


class TestPairedAB:
    def test_rel_gain_higher_and_lower_is_better(self) -> None:
        throughput_run = PairedRun(
            order="AB", base_metric=100.0, cand_metric=110.0, higher_is_better=True
        )
        assert throughput_run.rel_gain == pytest.approx(0.10)

        latency_run = PairedRun(
            order="BA", base_metric=100.0, cand_metric=80.0, higher_is_better=False
        )
        assert latency_run.rel_gain == pytest.approx(0.25)

    def test_paired_run_rejects_non_positive_metrics(self) -> None:
        with pytest.raises(ValidationError):
            PairedRun(order="AB", base_metric=0.0, cand_metric=10.0)
        with pytest.raises(ValidationError):
            PairedRun(order="AB", base_metric=10.0, cand_metric=-1.0)

    @pytest.mark.parametrize("bad", [math.inf, math.nan])
    def test_paired_run_rejects_non_finite_metrics(self, bad: float) -> None:
        # A crashed timing that reports inf must not become a capped +2.0 reward.
        with pytest.raises(ValidationError):
            PairedRun(order="AB", base_metric=bad, cand_metric=1.0, higher_is_better=False)
        with pytest.raises(ValidationError):
            PairedRun(order="AB", base_metric=1.0, cand_metric=bad)

    def test_calibrate_aa_band(self) -> None:
        assert calibrate_aa_band([], min_floor=0.003) == pytest.approx(0.003)
        # Small noise clamped to min_floor
        assert calibrate_aa_band([1.0005, 0.9992], min_floor=0.003) == pytest.approx(0.003)
        # Larger noise: 2 * max(|r - 1.0|) = 2 * 0.004 = 0.008
        assert calibrate_aa_band([1.002, 0.996, 1.001], min_floor=0.003) == pytest.approx(0.008)
        with pytest.raises(ValueError):
            calibrate_aa_band([1.0], min_floor=-0.01)

    def test_keep_when_both_orders_clear_threshold(self) -> None:
        runs = [
            PairedRun(order="AB", base_metric=100.0, cand_metric=103.0),
            PairedRun(order="BA", base_metric=100.0, cand_metric=102.0),
        ]
        dec = evaluate_paired_ab(runs, aa_band=0.005, keep_min=0.005, require_order_swap=True)
        assert dec.verdict == "keep"
        assert dec.threshold == pytest.approx(0.005)
        assert dec.median_gain == pytest.approx(0.025)
        assert len(dec.run_gains) == 2

    def test_threshold_uses_max_of_keep_min_and_aa_band(self) -> None:
        runs = [
            PairedRun(order="AB", base_metric=100.0, cand_metric=100.8),
            PairedRun(order="BA", base_metric=100.0, cand_metric=100.9),
        ]
        # aa_band=0.002 < keep_min=0.01 -> threshold=0.01 -> reject
        dec = evaluate_paired_ab(runs, aa_band=0.002, keep_min=0.01)
        assert dec.threshold == pytest.approx(0.01)
        assert dec.verdict == "reject"

        # aa_band=0.012 > keep_min=0.005 -> threshold=0.012 -> reject
        dec2 = evaluate_paired_ab(runs, aa_band=0.012, keep_min=0.005)
        assert dec2.threshold == pytest.approx(0.012)
        assert dec2.verdict == "reject"

        # aa_band=0.006 is NOT doubled again: threshold=0.006 < median 0.0085 -> keep
        dec3 = evaluate_paired_ab(runs, aa_band=0.006, keep_min=0.005)
        assert dec3.threshold == pytest.approx(0.006)
        assert dec3.verdict == "keep"

    def test_calibrated_band_is_doubled_exactly_once(self) -> None:
        band = calibrate_aa_band([1.004, 0.998])  # 2 * 0.004
        runs = [
            PairedRun(order="AB", base_metric=100.0, cand_metric=100.9),
            PairedRun(order="BA", base_metric=100.0, cand_metric=100.9),
        ]
        dec = evaluate_paired_ab(runs, aa_band=band, keep_min=0.0)
        assert dec.threshold == pytest.approx(0.008)
        assert dec.verdict == "keep"
        assert "2*aa_band" not in dec.reason

    def test_reject_on_noise_floor_and_stage1_early_reject(self) -> None:
        # Stage 1 single AB run failing threshold -> immediate reject
        runs = [PairedRun(order="AB", base_metric=100.0, cand_metric=100.2)]
        dec = evaluate_paired_ab(runs, aa_band=0.005, keep_min=0.005, require_order_swap=True)
        assert dec.verdict == "reject"

    def test_inconclusive_when_order_swap_missing_on_passing_gain(self) -> None:
        runs = [PairedRun(order="AB", base_metric=100.0, cand_metric=105.0)]
        dec = evaluate_paired_ab(runs, aa_band=0.005, keep_min=0.005, require_order_swap=True)
        assert dec.verdict == "inconclusive"
        assert "BA" in dec.reason

        # Allowed when require_order_swap=False
        dec_no_swap = evaluate_paired_ab(
            runs, aa_band=0.005, keep_min=0.005, require_order_swap=False
        )
        assert dec_no_swap.verdict == "keep"

    def test_inconclusive_when_order_counts_are_unbalanced(self) -> None:
        runs = [PairedRun(order="AB", base_metric=100.0, cand_metric=105.0) for _ in range(3)]
        runs.append(PairedRun(order="BA", base_metric=100.0, cand_metric=105.0))
        dec = evaluate_paired_ab(runs, aa_band=0.005, keep_min=0.005, require_order_swap=True)
        assert dec.verdict == "inconclusive"
        assert "unbalanced" in dec.reason and "AB=3, BA=1" in dec.reason

        balanced = runs[:1] + runs[3:] + runs[1:2] + [runs[3]]  # AB, BA, AB, BA
        assert evaluate_paired_ab(balanced, aa_band=0.005).verdict == "keep"
        # Without the order-swap requirement balance is not enforced.
        assert evaluate_paired_ab(runs, aa_band=0.005, require_order_swap=False).verdict == "keep"

    def test_inconclusive_when_median_clears_but_one_run_flips(self) -> None:
        runs = [
            PairedRun(order="AB", base_metric=100.0, cand_metric=106.0),
            PairedRun(order="BA", base_metric=100.0, cand_metric=104.0),
            PairedRun(order="BA", base_metric=100.0, cand_metric=99.5),
        ]
        dec = evaluate_paired_ab(runs, aa_band=0.005, keep_min=0.005, require_order_swap=True)
        assert dec.median_gain == pytest.approx(0.04)
        assert dec.verdict == "inconclusive"
        assert "flipped" in dec.reason.lower()

    def test_empty_runs_inconclusive(self) -> None:
        dec = evaluate_paired_ab([], aa_band=0.005)
        assert dec.verdict == "inconclusive"
        assert dec.run_gains == []


class TestMemoryAndExactness:
    def test_memory_gate_pass_warn_fail_and_per_gpu_vs_node(self) -> None:
        # Stock GPU0=60000, GPU1=65000 MiB. Candidate GPU0=61000 (+1.048576 GB), GPU1=65000 (0 GB)
        # per-GPU delta = +1.048576 GB, node delta = 0 GB -> reading = +1.048576 GB -> PASS (<= 1.7)
        res_pass = check_memory_gate(
            {"0": 60000.0, "1": 65000.0},
            {"0": 61000.0, "1": 65000.0},
            limit_gb=2.0,
            margin_gb=0.3,
        )
        assert res_pass.passed is True
        assert res_pass.status == "pass"
        assert res_pass.max_over_stock_gb == pytest.approx(1000.0 * MIB_TO_GB)

        # +1750 MiB -> +1.835 GB -> between 1.7 and 2.0 -> WARN (passed=True)
        res_warn = check_memory_gate({"0": 60000.0}, {"0": 61750.0}, limit_gb=2.0, margin_gb=0.3)
        assert res_warn.passed is True
        assert res_warn.status == "warn"

        # +2000 MiB -> +2.097 GB -> > 2.0 -> FAIL (passed=False)
        res_fail = check_memory_gate({"0": 60000.0}, {"0": 62000.0}, limit_gb=2.0, margin_gb=0.3)
        assert res_fail.passed is False
        assert res_fail.status == "fail"

    def test_memory_gate_loaded_transient_warning(self) -> None:
        res = check_memory_gate(
            {"0": 60000.0},
            {"0": 60100.0},
            loaded_transient_mib=1200.0,  # ~1.258 GB > 1.0 GB
        )
        assert res.passed is True
        assert res.status == "warn"
        assert res.loaded_transient_gb == pytest.approx(1200.0 * MIB_TO_GB)
        assert "WARN" in res.message

    def test_memory_gate_no_common_gpus_fails(self) -> None:
        res = check_memory_gate({"0": 60000.0}, {"1": 60000.0})
        assert res.passed is False
        assert res.status == "fail"

    def test_check_exactness(self) -> None:
        assert check_exactness(max_abs_err=1e-4, rel_err=5e-4, kl_div=0.01, agreement=0.98).passed
        assert not check_exactness(max_abs_err=0.05, atol=1e-2).passed
        assert not check_exactness(rel_err=0.05, rtol=1e-2).passed
        assert not check_exactness(kl_div=0.12, max_kl=0.08).passed
        assert not check_exactness(agreement=0.85, min_agreement=0.90).passed
        assert not check_exactness(max_abs_err=math.nan).passed
        assert not check_exactness().passed


class TestReward:
    def _ok_lint(self) -> LintReport:
        return LintReport(passed=True, findings=[], delta_counts={})

    def _fail_lint(self) -> LintReport:
        return LintReport(passed=False, findings=[], delta_counts={"host_sync_item": 1})

    def test_penalties_and_zero_on_noise_reject(self) -> None:
        ok_exact = check_exactness(max_abs_err=1e-4)
        bad_exact = check_exactness(max_abs_err=1.0)
        ok_mem = check_memory_gate({"0": 1000.0}, {"0": 1000.0})
        bad_mem = check_memory_gate({"0": 1000.0}, {"0": 4000.0})
        kept_timing = evaluate_paired_ab(
            [
                PairedRun(order="AB", base_metric=100.0, cand_metric=120.0),
                PairedRun(order="BA", base_metric=100.0, cand_metric=120.0),
            ],
            aa_band=0.005,
        )
        rejected_timing = evaluate_paired_ab(
            [
                PairedRun(order="AB", base_metric=100.0, cand_metric=100.1),
                PairedRun(order="BA", base_metric=100.0, cand_metric=100.1),
            ],
            aa_band=0.005,
        )

        # Lint fail overrides strong speedup
        v_lint = compute_reward(self._fail_lint(), ok_exact, kept_timing, ok_mem)
        assert v_lint.kept is False and v_lint.reward < 0.0

        # Exactness fail overrides strong speedup
        v_exact = compute_reward(self._ok_lint(), bad_exact, kept_timing, ok_mem)
        assert v_exact.kept is False and v_exact.reward < 0.0

        # Memory fail overrides strong speedup
        v_mem = compute_reward(self._ok_lint(), ok_exact, kept_timing, bad_mem)
        assert v_mem.kept is False and v_mem.reward < 0.0

        # Noise-floor rejection gives exactly 0.0 (no partial credit for noise chasing)
        v_rej = compute_reward(self._ok_lint(), ok_exact, rejected_timing, ok_mem)
        assert v_rej.kept is False and v_rej.reward == 0.0

        # Missing timing gives 0.0
        v_none = compute_reward(self._ok_lint(), ok_exact, None, ok_mem)
        assert v_none.kept is False and v_none.reward == 0.0

    def test_smooth_capped_log_reward_on_keep(self) -> None:
        ok_exact = check_exactness(max_abs_err=1e-4)

        def _kept(cand: float) -> float:
            timing = evaluate_paired_ab(
                [
                    PairedRun(order="AB", base_metric=100.0, cand_metric=cand),
                    PairedRun(order="BA", base_metric=100.0, cand_metric=cand),
                ],
                aa_band=0.003,
            )
            verdict = compute_reward(self._ok_lint(), ok_exact, timing)
            assert verdict.kept is True
            return verdict.reward

        r_10pct = _kept(110.0)
        r_2x = _kept(200.0)
        r_4x = _kept(400.0)
        r_100x = _kept(10000.0)

        assert 0.0 < r_10pct < r_2x
        assert r_2x == pytest.approx(1.0)
        assert r_4x == pytest.approx(2.0)
        assert r_100x == pytest.approx(2.0)
