"""Comprehensive tests for Stage 2 / Module 1 background estimation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from xrd_toolkit import (
    BackgroundConfig,
    GateHalt,
    GateRegistry,
    MetadataConfig,
    PreprocessingConfig,
    apply_optional_roi_and_unit_conversion,
    background_sensitivity_table,
    compute_background,
    compute_snip_variance,
    dispersion_test_from_result,
    estimate_background,
    estimate_g,
    ingest_scan,
    lls_forward,
    lls_inverse,
    make_pass2_mask,
    verify_raw_integrity,
)


def _make_synthetic_scan(
    *,
    seed: int = 42,
    n_pts: int = 1200,
    x_min: float = 20.0,
    x_max: float = 80.0,
    peak_centers: tuple[float, ...] = (35.0, 52.0, 68.0),
    peak_heights: tuple[float, ...] = (800.0, 1200.0, 600.0),
    peak_gammas: tuple[float, ...] = (0.35, 0.45, 0.30),
    bg_fn=None,
    g_true: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.linspace(x_min, x_max, n_pts)
    if bg_fn is None:
        t = (2.0 * x - x_min - x_max) / (x_max - x_min)
        bg = 120.0 + 30.0 * t + 18.0 * (2.0 * t * t - 1.0)
    else:
        bg = bg_fn(x)

    peaks = np.zeros_like(x)
    for c, h, gm in zip(peak_centers, peak_heights, peak_gammas):
        z = (x - c) / gm
        peaks += h * (0.5 / (1.0 + 4.0 * z * z) + 0.5 * np.exp(-4.0 * math.log(2.0) * z * z))

    mean_y = np.maximum(bg + peaks, 1.0)
    sigma = np.sqrt(g_true * mean_y)
    y = np.maximum(rng.normal(mean_y, sigma), 0.0)
    return x, y, bg


class TestCoreMathAndDispersion:
    def test_lls_round_trip_exact_and_differs_from_plain_loglog(self) -> None:
        y = np.array([0.0, 1.0, 10.0, 100.0, 5000.0])
        u = lls_forward(y)
        y_back = lls_inverse(u)
        np.testing.assert_allclose(y_back, y, atol=1e-10, rtol=1e-10)

        plain_loglog = np.log(np.log(y + 1.0) + 1.0)
        assert not np.allclose(u, plain_loglog)

    def test_estimate_g_recovers_poisson_and_overdispersed_scale(self) -> None:
        x, y_pois, _ = _make_synthetic_scan(seed=7, n_pts=2000, g_true=1.0, peak_centers=())
        _, y_over, _ = _make_synthetic_scan(seed=8, n_pts=2000, g_true=4.0, peak_centers=())

        g_pois = estimate_g(x, y_pois)
        g_over = estimate_g(x, y_over)
        assert 0.8 <= g_pois <= 1.25
        assert 3.2 <= g_over <= 4.9

    def test_background_config_validation(self) -> None:
        with pytest.raises(ValueError, match="method"):
            BackgroundConfig(method="median")
        with pytest.raises(ValueError, match="bg_order"):
            BackgroundConfig(bg_order=-1)
        with pytest.raises(ValueError, match="snip_max_M_fraction"):
            BackgroundConfig(snip_max_M_fraction=0.9)
        with pytest.raises(ValueError, match="lambda_primary_A"):
            BackgroundConfig(lambda_primary_A=-1.54)
        with pytest.raises(ValueError, match="g_rel_uncertainty"):
            BackgroundConfig(g_rel_uncertainty=-0.01)


class TestRefactorGeneralizationRequirements:
    def test_handles_zero_peak_blank_scan_without_s2_cand_halt(self) -> None:
        x, y, true_bg = _make_synthetic_scan(
            seed=11,
            n_pts=800,
            peak_centers=(),
            peak_heights=(),
            peak_gammas=(),
        )
        cfg = BackgroundConfig(snip_bias_trials=10)
        res = compute_background(x, y, config=cfg)

        assert res.diagnostics["peak_detection"]["count"] == 0
        assert res.diagnostics["mask"]["source"] == "pass1_only"
        assert res.q1["status"] == "NOT_APPLICABLE"
        assert res.sigma_validated is False
        assert res.q2["passed"] is True
        rms_err = float(np.sqrt(np.mean((res.background - true_bg) ** 2)))
        assert rms_err < 5.0

    def test_handles_non_uniform_step_by_disabling_sg_smoothing(self) -> None:
        x_base, y, _ = _make_synthetic_scan(seed=13, n_pts=600)
        # Introduce noticeable step non-uniformity (> 5% relative deviation).
        rng = np.random.default_rng(13)
        dx = np.full(len(x_base) - 1, 0.05)
        dx[100:200] *= 1.8
        x_nonuni = np.concatenate([[20.0], 20.0 + np.cumsum(dx)])

        cfg = BackgroundConfig(snip_bias_trials=8)
        res = compute_background(x_nonuni, y, config=cfg)

        assert res.diagnostics["step_uniform"] is False
        assert res.diagnostics["first_pass"]["sg_applied"] is False
        assert res.diagnostics["peak_detection"]["sg_applied"] is False
        assert res.diagnostics["snip_sg_applied"] is False
        assert res.snip_sg_window is None if hasattr(res, "snip_sg_window") else res.diagnostics["snip_sg_window"] is None

    def test_dynamic_chebyshev_order_restriction(self) -> None:
        # 180 points: max order satisfying n_mask >= 50*(p+1) is p <= 2.
        x, y, _ = _make_synthetic_scan(
            seed=21,
            n_pts=180,
            peak_centers=(),
            peak_heights=(),
            peak_gammas=(),
        )
        cfg = BackgroundConfig(
            candidate_orders=(1, 2, 3, 4, 5),
            points_per_parameter=50,
            snip_bias_trials=5,
        )
        res = compute_background(x, y, config=cfg)
        n_mask = int(res.mask.sum())
        for order in res.diagnostics["eligible_orders"]:
            assert n_mask >= 50 * (order + 1)
        assert 5 not in res.diagnostics["eligible_orders"]

        with pytest.raises(ValueError, match="not eligible"):
            compute_background(x, y, config=BackgroundConfig(bg_order=5, snip_bias_trials=0))

    def test_short_scan_falls_back_to_snip_when_no_poly_order_eligible(self) -> None:
        x = np.linspace(20.0, 30.0, 40)
        y = np.full(40, 100.0)
        res = compute_background(x, y, config=BackgroundConfig(snip_bias_trials=4))
        assert res.selected_method == "snip"
        assert res.selected_order is None
        assert res.poly_background is None

    def test_snip_variance_exact_formula_and_synthetic_bias_metadata(self) -> None:
        x, y, _ = _make_synthetic_scan(seed=31, n_pts=900)
        cfg = BackgroundConfig(method="snip", snip_bias_trials=12, snip_seed=1729)
        res1 = compute_background(x, y, config=cfg)
        res2 = compute_background(x, y, config=cfg)

        bias_info = res1.diagnostics["snip_bias_by_M"][res1.snip_M]
        assert bias_info["peak_models"] == ("gaussian", "lorentzian")
        assert bias_info["calibration_type"] == "synthetic_gaussian_lorentzian_tail"
        assert bias_info["trials"] == 12
        # Deterministic with fixed seed.
        assert bias_info["bias"] == pytest.approx(
            res2.diagnostics["snip_bias_by_M"][res2.snip_M]["bias"]
        )

        expected_var = compute_snip_variance(y, res1.snip_background, res1.g, bias_info["bias_sd"])
        np.testing.assert_allclose(res1.snip_var_background, expected_var, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res1.var_background, expected_var, rtol=1e-12, atol=1e-12)
        # Ensure SNIP variance is NOT borrowed from Chebyshev variance.
        assert res1.poly_var_background is not None
        assert not np.allclose(res1.snip_var_background, res1.poly_var_background)


    def test_estimate_g_and_lag_g_unbiased_at_low_counts(self) -> None:
        from xrd_toolkit import estimate_lag_dispersion_g

        rng = np.random.default_rng(42)
        x = np.linspace(20.0, 80.0, 2000)
        y_low = rng.poisson(1.0, size=2000).astype(float)

        g_pt = estimate_g(x, y_low)
        g_lag = estimate_lag_dispersion_g(y_low, np.ones(len(y_low), dtype=bool), 3)
        assert 0.8 <= g_pt <= 1.2
        assert g_lag is not None and 0.8 <= g_lag <= 1.2

        # With peaks on a 1 count/pt background, estimate_g stays unbiased.
        peaks = np.zeros_like(x)
        for c, h, gm in ((35.0, 800.0, 0.35), (52.0, 1200.0, 0.45), (68.0, 600.0, 0.30)):
            z = (x - c) / gm
            peaks += h * (0.5 / (1.0 + 4.0 * z * z) + 0.5 * np.exp(-4.0 * math.log(2.0) * z * z))
        y_low_peaks = rng.poisson(1.0 + peaks).astype(float)
        g_with_peaks = estimate_g(x, y_low_peaks)
        assert 0.8 <= g_with_peaks <= 1.25

    def test_estimate_g_protects_against_outliers_on_short_scans_and_sparse_masks(self) -> None:
        rng = np.random.default_rng(7)
        y39 = rng.poisson(100.0, size=39).astype(float)
        y39_spike = y39.copy()
        y39_spike[19] += 10_000.0
        g_short_spike = estimate_g(np.arange(39, dtype=float), y39_spike)
        assert 0.5 <= g_short_spike <= 1.5

        y1200 = np.random.default_rng(7).poisson(100.0, size=1200).astype(float)
        y1200_spike = y1200.copy()
        y1200_spike[601] += 10_000.0
        mask4 = np.zeros(1200, dtype=bool)
        mask4[::4] = True
        g_mask_clean = estimate_g(np.arange(1200, dtype=float), y1200, mask=mask4)
        g_mask_spike = estimate_g(np.arange(1200, dtype=float), y1200_spike, mask=mask4)
        assert g_mask_spike == pytest.approx(g_mask_clean)
        assert 0.8 <= g_mask_spike <= 1.5

        mask_tiny = np.zeros(1200, dtype=bool)
        mask_tiny[10:16] = True
        g_tiny = estimate_g(np.arange(1200, dtype=float), y1200_spike, mask=mask_tiny)
        assert g_tiny < 5.0

    def test_lag_dispersion_and_background_on_smoothed_decaying_vs_flat_baseline(self) -> None:
        from xrd_toolkit import estimate_lag_dispersion_g

        rng = np.random.default_rng(11)
        x = np.linspace(20.0, 80.0, 1200)
        mean_decay = 800.0 * np.exp(-0.07 * (x - 20.0)) + 50.0
        mean_flat = np.full_like(x, float(np.mean(mean_decay)))
        y_dec = np.convolve(
            np.pad(rng.poisson(mean_decay).astype(float), 1, mode="edge"),
            np.ones(3) / 3.0,
            mode="valid",
        )
        y_flt = np.convolve(
            np.pad(rng.poisson(mean_flat).astype(float), 1, mode="edge"),
            np.ones(3) / 3.0,
            mode="valid",
        )
        mask = np.ones(len(x), dtype=bool)

        g_lag_dec = estimate_lag_dispersion_g(y_dec, mask, 15, background=mean_decay)
        g_lag_flt = estimate_lag_dispersion_g(y_flt, mask, 15, background=mean_flat)
        assert g_lag_dec is not None and g_lag_flt is not None
        assert 0.25 <= g_lag_dec <= 0.45
        assert abs(g_lag_dec - g_lag_flt) < 0.08

        res_dec = compute_background(
            x,
            y_dec,
            config=BackgroundConfig(method="chebyshev", snip_bias_trials=0),
            metadata={"scan_processing_status": "smoothed"},
        )
        res_flt = compute_background(
            x,
            y_flt,
            config=BackgroundConfig(method="chebyshev", snip_bias_trials=0),
            metadata={"scan_processing_status": "smoothed"},
        )
        assert 0.25 <= res_dec.g <= 0.45
        assert abs(res_dec.g - res_flt.g) < 0.08

    def test_q1_propagates_finite_sample_g_uncertainty_with_scan_length(self) -> None:
        rng = np.random.default_rng(10)
        x_short = np.linspace(20.0, 80.0, 200)
        y_short = rng.poisson(100.0, size=200).astype(float)
        res_short = compute_background(
            x_short,
            y_short,
            config=BackgroundConfig(method="chebyshev", snip_bias_trials=0),
            metadata={"scan_processing_status": "raw"},
        )

        x_long = np.linspace(20.0, 80.0, 3000)
        y_long = rng.poisson(100.0, size=3000).astype(float)
        res_long = compute_background(
            x_long,
            y_long,
            config=BackgroundConfig(method="chebyshev", snip_bias_trials=0),
            metadata={"scan_processing_status": "raw"},
        )

        assert res_short.q1["deviation_g_rel"] > 2.0 * res_long.q1["deviation_g_rel"]
        assert res_short.q1["deviation_g_rel"] >= 0.08
        assert res_short.q1["passed"] is True
        assert res_long.q1["passed"] is True

    def test_compute_background_feeds_lag_dispersion_back_on_smoothed_scan(self) -> None:
        rng = np.random.default_rng(7)
        x = np.linspace(20.0, 80.0, 1200)
        y_raw = rng.poisson(100.0, size=1200).astype(float)
        y_sm = np.convolve(np.pad(y_raw, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")

        res_auto = compute_background(
            x,
            y_sm,
            config=BackgroundConfig(snip_bias_trials=4),
            metadata={"scan_processing_status": "raw"},
        )
        assert 0.25 <= res_auto.g <= 0.45
        assert res_auto.correlation.g_point < 0.15
        assert res_auto.correlation.g_bias_ratio is not None
        assert res_auto.correlation.g_bias_ratio < 0.70
        assert res_auto.diagnostics["g_smoothing_corrected"] is True

        res_cheb = compute_background(
            x,
            y_sm,
            config=BackgroundConfig(method="chebyshev", snip_bias_trials=0),
            metadata={"scan_processing_status": "raw"},
        )
        assert 0.25 <= res_cheb.g <= 0.45
        assert "NOISE_SCALE_SMOOTHING_BIASED" in res_cheb.correlation.warnings
        assert res_cheb.diagnostics["g_smoothing_corrected"] is True
        assert 0.7 <= res_cheb.q1["chi2_red"] <= 1.3

    def test_compute_background_does_not_inflate_g_on_missed_broad_hump(self) -> None:
        rng = np.random.default_rng(19)
        x = np.linspace(20.0, 80.0, 1200)
        bg = 200.0 + 40.0 * np.sin(2.0 * np.pi * x / 30.0)
        y = rng.poisson(bg).astype(float)

        res = compute_background(
            x,
            y,
            config=BackgroundConfig(
                method="chebyshev", bg_order=0, candidate_orders=(0,), snip_bias_trials=0
            ),
            metadata={"scan_processing_status": "raw"},
        )

        assert 0.8 <= res.g <= 1.25
        assert res.correlation.l_corr_steps > 15
        assert res.diagnostics["g_smoothing_corrected"] is False

    @pytest.mark.parametrize(
        ("units", "scale", "warn"),
        [("counts", 1.0, False), ("unknown", 1.0, False), ("unknown", 0.99, False), ("cps", 1.0, True)],
    )
    def test_low_count_dispersion_warning_uses_scale_evidence(
        self, units: str, scale: float, warn: bool
    ) -> None:
        x = np.linspace(20.0, 80.0, 1200)
        y = np.random.default_rng(0).poisson(1.0, size=len(x))
        res = compute_background(
            x,
            y * scale,
            config=BackgroundConfig(method="chebyshev", candidate_orders=(0,), snip_bias_trials=0),
            metadata={"intensity_units": units},
        )

        assert np.median(y) == 1.0
        assert res.diagnostics["intensity_floor"] < 1.0
        assert ("NON_COUNT_INTENSITY_SCALE_DETECTED" in res.diagnostics["warnings"]) == warn

    def test_scaled_intensities_estimate_g_snip_zero_constant_and_warning(self) -> None:
        from xrd_toolkit.constants import poisson_variance_floor, resolve_intensity_floor

        x, y_counts, _ = _make_synthetic_scan(seed=61, n_pts=1200)
        factor = 1.0 / float(np.max(y_counts))
        y_norm = y_counts * factor
        y_tiny = y_counts * 1e-6

        # 1. Scaling invariance of estimate_g (with and without peaks, matching PR #9).
        g_raw = estimate_g(x, y_counts)
        g_norm = estimate_g(x, y_norm)
        g_tiny = estimate_g(x, y_tiny)
        assert g_norm == pytest.approx(g_raw * factor, rel=1e-4)
        assert g_tiny == pytest.approx(g_raw * 1e-6, rel=1e-4)

        # 2. Boundary scales (y_max = 1.0 and 1e-6): Q2 passes, 3 peaks preserved, warning emitted.
        res_raw = compute_background(x, y_counts, config=BackgroundConfig(snip_bias_trials=4))
        for fac, y_scaled in ((factor, y_norm), (1e-6, y_tiny)):
            res_s = compute_background(x, y_scaled, config=BackgroundConfig(snip_bias_trials=4))
            assert res_s.q2["passed"] is True
            assert res_s.diagnostics["peak_detection"]["accepted_count"] == res_raw.diagnostics["peak_detection"]["accepted_count"] == 3
            assert "NON_COUNT_INTENSITY_SCALE_DETECTED" in res_s.diagnostics["warnings"]
            assert res_s.diagnostics["intensity_floor"] < 1.0
            np.testing.assert_allclose(res_s.background / fac, res_raw.background, rtol=1e-4)

        # 3. SNIP scale-equivariance: LLS operates at count scale when sub-count-scaled.
        res_snip_raw = compute_background(x, y_counts, config=BackgroundConfig(method="snip", snip_bias_trials=4))
        res_snip_tiny = compute_background(x, y_tiny, config=BackgroundConfig(method="snip", snip_bias_trials=4))
        assert res_snip_tiny.diagnostics["snip_scale"] == pytest.approx(res_snip_tiny.diagnostics["intensity_floor"])
        assert res_snip_tiny.q2["passed"] == res_snip_raw.q2["passed"]
        np.testing.assert_allclose(res_snip_tiny.snip_background / 1e-6, res_snip_raw.snip_background, rtol=1e-2)
        np.testing.assert_allclose(res_snip_tiny.snip_var_background / 1e-12, res_snip_raw.snip_var_background, rtol=1e-2)

        # 4. All-zeros and constant sub-unit arrays produce finite positive variance (no NaN / ZeroDivisionError).
        for const_val in (0.0, 0.5, 1e-6):
            res_const = compute_background(
                np.linspace(20.0, 30.0, 40),
                np.full(40, const_val),
                config=BackgroundConfig(snip_bias_trials=2),
            )
            assert np.all(np.isfinite(res_const.background))
            assert np.all(np.isfinite(res_const.var_background))
            assert np.all(res_const.var_background > 0.0)
            assert resolve_intensity_floor(np.full(40, const_val), 0.0) > 0.0

        # 5. Exact c^2 variance floor at y = 0.5*c and y = c.
        c = 1e-3
        f = resolve_intensity_floor(np.array([0.5 * c, c, 1.0]), c)
        assert f == pytest.approx(c)
        np.testing.assert_allclose(
            poisson_variance_floor(np.array([0.0, 0.5 * c, c, 100.0 * c]), c, floor=f),
            np.array([c * c, c * c, c * c, 100.0 * c * c]),
        )


class TestMetadataGatedKBetaMasking:
    def test_sensitivity_table_clamps_snip_variant_to_maximum_window(self) -> None:
        x, y, _ = _make_synthetic_scan(seed=40, n_pts=500)
        result = compute_background(
            x,
            y,
            config=BackgroundConfig(
                method="snip", snip_half_window=10_000, snip_bias_trials=2
            ),
        )

        row = next(
            item
            for item in background_sensitivity_table(result)
            if item["variant"] == "SNIP_M_1.25"
        )
        max_M = result.diagnostics["snip_max_M"]
        assert row["snip_M"] == max_M
        assert row["snip_bias"] == result.diagnostics["snip_bias_by_M"][max_M]["bias"]

    @pytest.mark.parametrize(
        ("kb_filtered", "lam_prim", "lam_kb", "expect_applied"),
        [
            (None, 1.54056, 1.39222, False),
            (True, 1.54056, 1.39222, False),
            (False, None, 1.39222, False),
            (False, 1.54056, None, False),
            (False, 1.54056, 1.39222, True),
        ],
    )
    def test_kbeta_masking_requires_explicit_unfiltered_and_wavelengths(
        self,
        kb_filtered: bool | None,
        lam_prim: float | None,
        lam_kb: float | None,
        expect_applied: bool,
    ) -> None:
        x, y, _ = _make_synthetic_scan(
            seed=41,
            n_pts=900,
            peak_centers=(45.0,),
            peak_heights=(1500.0,),
            peak_gammas=(0.35,),
        )
        cfg = BackgroundConfig(
            kbeta_filtered=kb_filtered,
            lambda_primary_A=lam_prim,
            kbeta_wavelength_A=lam_kb,
            snip_bias_trials=4,
        )
        res = compute_background(x, y, config=cfg)
        kb_info = res.diagnostics["mask"]
        assert kb_info["kbeta_masking_applied"] is expect_applied
        if expect_applied:
            # Expected Kβ position for 45° Cu Kα -> ~40.4°
            assert len(kb_info["kbeta_positions"]) == 1
            assert 40.0 < kb_info["kbeta_positions"][0] < 41.0
        else:
            assert kb_info["kbeta_positions"] == []

    def test_pass2_never_restores_points_rejected_by_pass1(self) -> None:
        x = np.linspace(0.0, 10.0, 1001)
        background = np.full_like(x, 200.0)
        first_mask = np.ones(len(x), dtype=bool)
        first_mask[(x >= 4.0) & (x <= 4.2)] = False
        fitted_peak = {
            "center": 7.0,
            "gamma": 0.15,
            "eta": 0.5,
            "height": 1000.0,
        }

        mask, info = make_pass2_mask(
            x,
            first_mask,
            background,
            1.0,
            [fitted_peak],
            BackgroundConfig(),
        )

        assert not np.any(mask[~first_mask])
        assert info["source"] == "pass1_and_fitted_peaks"
        assert np.all(~mask[(x >= 4.0) & (x <= 4.2)])

    def test_fitted_tails_are_excluded_without_masking_broad_hump(self) -> None:
        x = np.linspace(0.0, 10.0, 1001)
        broad_hump = 200.0 + 100.0 * np.exp(-((x - 8.0) / 1.2) ** 2)
        first_mask = np.ones(len(x), dtype=bool)
        fitted_peak = {
            "center": 5.0,
            "gamma": 0.2,
            "eta": 0.5,
            "height": 1000.0,
        }

        mask, info = make_pass2_mask(
            x,
            first_mask,
            broad_hump,
            1.0,
            [fitted_peak],
            BackgroundConfig(),
        )

        half_width = info["peak_exclusions"][0]["half_width"]
        assert half_width >= 3.5 * fitted_peak["gamma"]
        assert not np.any(mask[(x >= 5.0 - half_width) & (x <= 5.0 + half_width)])
        assert np.all(mask[(x >= 7.5) & (x <= 8.5)])
        assert info["warning"] is None

    def test_overmasking_falls_back_with_explicit_warning(self) -> None:
        x = np.linspace(0.0, 10.0, 1001)
        first_mask = np.ones(len(x), dtype=bool)
        peaks = [
            {"center": 2.0, "gamma": 2.0, "eta": 0.5, "height": 1000.0},
            {"center": 8.0, "gamma": 2.0, "eta": 0.5, "height": 1000.0},
        ]

        mask, info = make_pass2_mask(
            x,
            first_mask,
            np.full_like(x, 200.0),
            1.0,
            peaks,
            BackgroundConfig(),
        )

        assert np.array_equal(mask, first_mask)
        assert info["source"] == "pass1_fallback_overmasked"
        assert "fewer than 5 points" in info["warning"]
        assert info["peak_exclusions"] == []
        assert len(info["rolled_back_peak_exclusions"]) == len(peaks)

    def test_metadata_kbeta_mask_applies_without_fitted_peaks(self) -> None:
        x = np.linspace(0.0, 10.0, 1001)
        first_mask = np.ones(len(x), dtype=bool)
        cfg = BackgroundConfig(kbeta_positions=(5.0,))

        mask, info = make_pass2_mask(
            x,
            first_mask,
            np.full_like(x, 200.0),
            1.0,
            [],
            cfg,
            metadata={
                "kbeta_filtered": False,
                "wavelength_angstrom": 1.54056,
                "kbeta_wavelength_angstrom": 1.39222,
            },
        )

        assert info["kbeta_masking_applied"] is True
        assert info["source"] == "pass1_and_kbeta"
        assert np.all(~mask[(x >= 4.8) & (x <= 5.2)])
        assert mask[0]

    def test_kbeta_masking_default_tube_fallback_and_opt_out(self, tmp_path: Path) -> None:
        from xrd_toolkit import ToolkitConfig, run_pipeline
        from xrd_toolkit.constants import CU_KALPHA1_WAVELENGTH_ANGSTROM, CU_KBETA1_WAVELENGTH_ANGSTROM

        assert ToolkitConfig().default_tube == "cu"
        x, y, _ = _make_synthetic_scan(
            seed=43, n_pts=900, peak_centers=(45.0,), peak_heights=(1500.0,), peak_gammas=(0.35,),
        )
        cfg = BackgroundConfig(kbeta_filtered=False, snip_bias_trials=4)

        # 1. Headerless / radiation="unknown" uses Cu default.
        res_unk = compute_background(x, y, config=cfg, metadata={"radiation": "unknown"})
        assert res_unk.diagnostics["mask"]["kbeta_masking_applied"] is True
        assert res_unk.diagnostics["mask"]["lambda_primary_A"] == pytest.approx(CU_KALPHA1_WAVELENGTH_ANGSTROM)
        assert res_unk.diagnostics["mask"]["kbeta_wavelength_A"] == pytest.approx(CU_KBETA1_WAVELENGTH_ANGSTROM)

        # 2. Motivating .asc case and legacy lambda_kalpha1/2 doublet: Kalpha1 + Kalpha2 without Kbeta.
        for meta_doublet, expected_lam1 in (
            (
                {
                    "radiation": "Cu",
                    "wavelength_angstrom": 1.54059,
                    "k_alpha1_angstrom": 1.54059,
                    "k_alpha2_angstrom": 1.54441,
                },
                1.54059,
            ),
            (
                {
                    "lambda_kalpha1": 1.540593,
                    "lambda_kalpha2": 1.544427,
                },
                1.540593,
            ),
        ):
            res_asc_meta = compute_background(x, y, config=cfg, metadata=meta_doublet)
            assert res_asc_meta.diagnostics["mask"]["kbeta_masking_applied"] is True
            assert res_asc_meta.diagnostics["mask"]["lambda_primary_A"] == pytest.approx(expected_lam1)
            assert res_asc_meta.diagnostics["mask"]["kbeta_wavelength_A"] == pytest.approx(CU_KBETA1_WAVELENGTH_ANGSTROM)

        # 3. Non-Cu radiation, lone Kalpha2, default_tube=None, and unknown default_tube="ag" do not fall back.
        for meta, dt in (
            ({"radiation": "Co"}, "cu"),
            ({"k_alpha2_angstrom": 1.79285}, "cu"),
            ({"lambda_kalpha2": 1.79285}, "cu"),
            ({"lambda_kalpha1": 1.78897, "lambda_kalpha2": 1.79285}, "cu"),
            ({"radiation": "unknown"}, None),
            ({"radiation": "unknown"}, "ag"),
        ):
            res_skip = compute_background(x, y, config=cfg, metadata=meta, default_tube=dt)
            assert res_skip.diagnostics["mask"]["kbeta_masking_applied"] is False

        # 4. Header # K-beta filtered: false enables masking with default_tube="cu";
        #    default_tube=None opts out and explicit kbeta_filtered=True overrides the header.
        scan_path = tmp_path / "hdr_kb.xy"
        lines = ["# Intensity units: counts", "# K-beta filtered: false"] + [
            f"{xi:.4f}\t{yi:.3f}" for xi, yi in zip(x, y)
        ]
        scan_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        res_pipe_hdr = run_pipeline(
            scan_path,
            config=ToolkitConfig(
                background=BackgroundConfig(snip_bias_trials=4),
                verbose_gates=False,
            ),
        )
        assert res_pipe_hdr.bg_result.diagnostics["mask"]["kbeta_masking_applied"] is True

        res_pipe_optout = run_pipeline(
            scan_path,
            config=ToolkitConfig(
                default_tube=None,
                background=BackgroundConfig(snip_bias_trials=4),
                verbose_gates=False,
            ),
        )
        assert res_pipe_optout.bg_result.diagnostics["mask"]["kbeta_masking_applied"] is False

        res_pipe_override = run_pipeline(
            scan_path,
            config=ToolkitConfig(
                background=BackgroundConfig(kbeta_filtered=True, snip_bias_trials=4),
                verbose_gates=False,
            ),
        )
        assert res_pipe_override.bg_result.diagnostics["mask"]["kbeta_masking_applied"] is False


class TestStage1ToStage2Integration:
    def test_pipeline_preserves_raw_hash_and_records_q1_q2_gates(self, tmp_path: Path) -> None:
        x, y, _ = _make_synthetic_scan(seed=55, n_pts=1000)
        scan_path = tmp_path / "synth.xy"
        lines = ["# Intensity units: counts", "# Time per step: 1.0 s"] + [
            f"{xi:.4f}\t{yi:.3f}" for xi, yi in zip(x, y)
        ]
        scan_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        reg = GateRegistry(verbose=False)
        scan = ingest_scan(scan_path, metadata_config=MetadataConfig(), registry=reg)
        prep = apply_optional_roi_and_unit_conversion(
            scan, PreprocessingConfig(sample_roi_deg=(22.0, 78.0))
        )

        res = estimate_background(
            prep,
            config=BackgroundConfig(method="auto", snip_bias_trials=8),
            metadata=scan.metadata,
            provenance=scan.provenance,
            registry=reg,
        )

        assert res.raw_sha256 == scan.raw_sha256
        assert [r.id for r in reg.records] == ["Q1", "Q2"]
        assert res.selected_method == "chebyshev"
        assert res.q1["status"] == "NOT_APPLICABLE"
        assert res.sigma_validated is False
        assert res.q2["passed"] is True
        assert dispersion_test_from_result(res)["status"] == "NOT_APPLICABLE"
        sens = background_sensitivity_table(res)
        assert any(row["variant"] == "SNIP_M_nominal" for row in sens)

        # Raw Stage 1 arrays remain untouched.
        verify_raw_integrity(scan)

    def test_halt_on_gate_failure_raises_gate_halt(self) -> None:
        # Strong unmodeled sinusoidal background violates Q2 flatness for order 0.
        x = np.linspace(10.0, 80.0, 600)
        y = 200.0 + 100.0 * np.sin(2.0 * np.pi * x / 12.0)
        cfg = BackgroundConfig(
            method="chebyshev",
            bg_order=0,
            candidate_orders=(0,),
            snip_bias_trials=0,
            halt_on_gate_failure=True,
        )
        with pytest.raises(GateHalt, match="Q[12]"):
            compute_background(x, y, config=cfg)
