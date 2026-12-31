from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from xrd_toolkit import (
    DetectionConfig,
    GateRegistry,
    MetadataConfig,
    RadiationConfig,
    ToolkitConfig,
    calibrate_false_alarm,
    compute_detection_noise_scale,
    derive_sg_window,
    detect_peaks,
    resolve_w_min_deg,
    strip_kalpha2,
)


def _make_bg_result(
    n: int,
    *,
    g: float = 1.0,
    g_lag: float | None = 1.0,
    is_correlated: bool = False,
    acf_values: tuple[float, ...] = (),
    acf_lags: tuple[int, ...] = (),
    diagnosis_cause: str = "NONE",
    scan_processing_status: str = "raw",
    background_level: float = 100.0,
):
    corr = SimpleNamespace(
        g_point=g,
        g_lag=g_lag,
        g_bias_ratio=(g / g_lag) if (g_lag is not None and g_lag > 0) else None,
        is_correlated=is_correlated,
        acf_values=np.asarray(acf_values, dtype=float),
        acf_lags=np.asarray(acf_lags, dtype=int) if acf_lags else None,
        diagnosis_cause=diagnosis_cause,
    )
    bg = np.full(n, background_level, dtype=float)
    var_bg = np.full(n, 4.0, dtype=float)
    return SimpleNamespace(
        g=g,
        background=bg,
        var_background=var_bg,
        correlation=corr,
        diagnostics={
            "g": g,
            "scan_processing_status": scan_processing_status,
            "correlation_diagnostics": corr,
        },
    )


def test_detect_peaks_zero_peak_scan_and_all_invalid_mask() -> None:
    x = np.arange(20.0, 40.0, 0.02)
    I1 = np.zeros_like(x)
    V1 = np.full_like(x, 25.0)
    bg_result = _make_bg_result(len(x))
    registry = GateRegistry(verbose=False)

    res_flat = detect_peaks(
        x,
        I1,
        V1,
        np.ones(len(x), dtype=bool),
        bg_result,
        config=DetectionConfig(snr_threshold=3.0),
        registry=registry,
    )
    assert res_flat.n_peaks == 0
    assert res_flat.candidates == ()
    assert "NO_PEAKS_DETECTED" in res_flat.warnings
    assert registry.records[-1].id == "Q4_DETECTION"
    assert registry.records[-1].passed is True

    res_invalid = detect_peaks(
        x, I1, V1, np.zeros(len(x), dtype=bool), bg_result
    )
    assert res_invalid.n_peaks == 0
    assert res_invalid.candidates == ()
    assert res_invalid.calibration is None
    assert "NO_PEAKS_DETECTED" in res_invalid.warnings


def test_w_min_resolution_without_lab6_and_sg_window_derivation() -> None:
    assert resolve_w_min_deg(None, 0.02) == pytest.approx(0.10)
    assert resolve_w_min_deg(None, 0.005) == pytest.approx(0.05)
    assert resolve_w_min_deg(DetectionConfig(w_min_deg=0.14), 0.02) == pytest.approx(0.14)
    assert resolve_w_min_deg(None, 0.02, lab6_w_min=0.08) == pytest.approx(0.08)

    w, warn = derive_sg_window(DetectionConfig(), w_min_deg=0.20, dx_median=0.02, n_pts=500, is_uniform=True)
    assert warn is None
    assert w is not None and w % 2 == 1 and w >= 5

    w_nonuni, warn_nonuni = derive_sg_window(DetectionConfig(), 0.20, 0.02, 500, is_uniform=False)
    assert w_nonuni is None
    assert warn_nonuni == "BLOCKED_NON_UNIFORM_STEP"

    w_short, warn_short = derive_sg_window(DetectionConfig(), 0.20, 0.02, 3, is_uniform=True)
    assert w_short is None
    assert warn_short == "SG_WINDOW_TOO_SHORT"


def test_nonuniform_scan_falls_back_without_sg_smoothing() -> None:
    x = np.arange(20.0, 30.0, 0.02)
    x[250:] += 0.05
    I1 = np.zeros_like(x)
    V1 = np.full_like(x, 16.0)
    bg_result = _make_bg_result(len(x))

    res = detect_peaks(
        x,
        I1,
        V1,
        np.ones(len(x), dtype=bool),
        bg_result,
        config=DetectionConfig(snr_threshold=3.0),
    )
    assert res.sg_window_used is None
    assert "BLOCKED_NON_UNIFORM_STEP" in res.warnings
    assert res.n_peaks == 0


def test_detection_smoothing_guard() -> None:
    x = np.arange(20.0, 40.0, 0.02)
    I1 = np.zeros_like(x)
    V1 = np.full_like(x, 10.0)
    V1_orig = V1.copy()
    valid = np.ones(len(x), dtype=bool)

    fixed_cfg = ToolkitConfig(detection=DetectionConfig(snr_threshold=3.0))
    bg_raw = _make_bg_result(len(x), g=1.0, g_lag=1.0, scan_processing_status="raw")
    res_raw = detect_peaks(x, I1, V1, valid, bg_raw, config=fixed_cfg)
    assert res_raw.noise_guard_active is False
    assert res_raw.g_det_used == pytest.approx(1.0)
    assert "DETECTION_NOISE_SCALE_BIAS_GUARDED" not in res_raw.warnings

    # Trigger 1: g_point / g_lag < 0.70
    bg_ratio = _make_bg_result(len(x), g=0.4, g_lag=2.0, scan_processing_status="raw")
    g_det, active = compute_detection_noise_scale(bg_ratio, fixed_cfg)
    assert active is True
    assert g_det == pytest.approx(2.0)

    res_guarded = detect_peaks(x, I1, V1, valid, bg_ratio, config=fixed_cfg)
    assert res_guarded.noise_guard_active is True
    assert res_guarded.g_det_used == pytest.approx(2.0)
    assert "DETECTION_NOISE_SCALE_BIAS_GUARDED" in res_guarded.warnings
    # Input variance and Stage 2 g must remain untouched
    np.testing.assert_array_equal(V1, V1_orig)
    assert bg_ratio.g == pytest.approx(0.4)
    # sigma_sm should be scaled by sqrt(2.0 / 0.4) relative to unguarded V1
    ratio_sigma = np.median(res_guarded.sigma_sm[20:-20] / res_raw.sigma_sm[20:-20])
    assert ratio_sigma == pytest.approx(np.sqrt(2.0 / 0.4), rel=1e-6)

    # Trigger 2: metadata scan_processing_status == "smoothed"
    cfg_smoothed = ToolkitConfig(metadata=MetadataConfig(scan_processing_status="smoothed"))
    g_det_meta, active_meta = compute_detection_noise_scale(bg_raw, cfg_smoothed)
    assert active_meta is True
    assert g_det_meta == pytest.approx(1.0)

    # Trigger 3: diagnosis_cause == "LIKELY_PRE_SMOOTHED_OR_REBINNED"
    bg_diag = _make_bg_result(
        len(x), g=1.0, g_lag=1.5, diagnosis_cause="LIKELY_PRE_SMOOTHED_OR_REBINNED"
    )
    g_det_diag, active_diag = compute_detection_noise_scale(bg_diag, ToolkitConfig())
    assert active_diag is True
    assert g_det_diag == pytest.approx(1.5)


def test_acf_adjusted_sigma_sm_and_white_noise_floor_clamp() -> None:
    x = np.arange(20.0, 40.0, 0.02)
    I1 = np.zeros_like(x)
    V1 = np.full_like(x, 16.0)
    valid = np.ones(len(x), dtype=bool)

    fixed_cfg = DetectionConfig(snr_threshold=3.0)
    bg_white = _make_bg_result(len(x), is_correlated=False)
    res_white = detect_peaks(x, I1, V1, valid, bg_white, config=fixed_cfg)

    bg_pos_acf = _make_bg_result(
        len(x),
        is_correlated=True,
        acf_lags=(1, 2, 3),
        acf_values=(0.6, 0.3, 0.1),
    )
    res_pos_acf = detect_peaks(x, I1, V1, valid, bg_pos_acf, config=fixed_cfg)
    assert np.all(res_pos_acf.sigma_sm[20:-20] > res_white.sigma_sm[20:-20])

    # Strongly negative ACF must not shrink sigma_sm below white-noise variance
    bg_neg_acf = _make_bg_result(
        len(x),
        is_correlated=True,
        acf_lags=(1, 2, 3),
        acf_values=(-0.5, -0.5, -0.5),
    )
    res_neg_acf = detect_peaks(x, I1, V1, valid, bg_neg_acf, config=fixed_cfg)
    np.testing.assert_allclose(res_neg_acf.sigma_sm[20:-20], res_white.sigma_sm[20:-20])


def test_detect_peaks_finds_gaussian_peak() -> None:
    x = np.arange(30.0, 60.0, 0.02)
    peak = 400.0 * np.exp(-0.5 * ((x - 45.0) / 0.10) ** 2)
    V1 = np.full_like(x, 25.0)
    bg_result = _make_bg_result(len(x))

    res = detect_peaks(
        x,
        peak,
        V1,
        np.ones(len(x), dtype=bool),
        bg_result,
        config=DetectionConfig(snr_threshold=5.0, w_min_deg=0.15),
    )
    assert res.n_peaks == 1
    assert res.candidates[0].two_theta_deg == pytest.approx(45.0, abs=0.04)
    assert res.candidates[0].snr > 5.0


def test_calibrate_false_alarm_end_to_end() -> None:
    x = np.arange(30.0, 50.0, 0.02)
    bg_result = _make_bg_result(len(x), g=1.0, background_level=50.0)
    raw = np.full_like(x, 50.0)
    net = np.zeros_like(x)
    var = np.full_like(x, 50.0)

    strip_off = strip_kalpha2(
        x, net, var, config=RadiationConfig(kalpha2_mode="off")
    )
    cal = calibrate_false_alarm(
        x,
        bg_result,
        strip_off,
        raw,
        config=ToolkitConfig(
            detection=DetectionConfig(
                n_sim=8,
                seed=7,
                k_min=2.0,
                k_max=8.0,
                k_step=0.5,
                false_alarm_rate=0.25,
            )
        ),
    )
    assert cal.n_sim == 8
    assert 2.0 <= cal.k <= 8.0
    assert cal.false_alarm_rate <= 0.25

    cfg_smoothed_no_params = ToolkitConfig(
        metadata=MetadataConfig(scan_processing_status="smoothed"),
        detection=DetectionConfig(
            n_sim=5,
            seed=7,
            k_min=2.0,
            k_max=8.0,
            k_step=0.5,
            false_alarm_rate=0.5,
        ),
    )
    cal_warn = calibrate_false_alarm(
        x, bg_result, strip_off, raw, config=cfg_smoothed_no_params
    )
    assert "NULL_ASSUMES_WHITE_OR_CONFIGURED_NOISE" in cal_warn.warnings


def test_detect_peaks_auto_calibrates_by_default() -> None:
    assert DetectionConfig().snr_threshold is None
    with pytest.raises(ValueError, match="snr_threshold"):
        DetectionConfig(snr_threshold=-1.0)

    x = np.arange(30.0, 50.0, 0.02)
    peak = 400.0 * np.exp(-0.5 * ((x - 40.0) / 0.10) ** 2)
    bg_result = _make_bg_result(len(x), g=1.0, background_level=50.0)
    raw = 50.0 + peak
    var = np.full_like(x, 50.0)
    strip_off = strip_kalpha2(x, peak, var, config=RadiationConfig(kalpha2_mode="off"))
    auto_cfg = ToolkitConfig(
        detection=DetectionConfig(
            snr_threshold=None,
            n_sim=8,
            seed=11,
            k_min=2.0,
            k_max=10.0,
            k_step=0.5,
            false_alarm_rate=0.25,
        )
    )

    registry = GateRegistry(verbose=False)
    res_with_strip = detect_peaks(
        x,
        strip_off.I1,
        strip_off.V1,
        strip_off.valid,
        bg_result,
        config=auto_cfg,
        registry=registry,
        strip_result=strip_off,
        raw_counts=raw,
    )
    assert res_with_strip.calibration is not None
    assert res_with_strip.threshold_used == pytest.approx(res_with_strip.calibration.k)
    assert "AUTO_CALIBRATION_ASSUMED_NO_KALPHA2_STRIP" not in res_with_strip.warnings
    assert res_with_strip.n_peaks == 1
    assert [r.id for r in registry.records] == ["Q4_NULL_CALIBRATION", "Q4_DETECTION"]

    # Standalone call without strip_result/raw_counts still works and warns explicitly.
    res_fallback = detect_peaks(
        x,
        strip_off.I1,
        strip_off.V1,
        strip_off.valid,
        bg_result,
        config=auto_cfg,
    )
    assert res_fallback.calibration is not None
    assert "AUTO_CALIBRATION_ASSUMED_NO_KALPHA2_STRIP" in res_fallback.warnings


@pytest.mark.parametrize(
    ("kalpha2_mode", "g", "bg_level", "step", "nonuniform", "is_corr", "acf", "status", "smooth_params"),
    [
        ("strip", 1.2, 80.0, 0.02, False, True, (0.35, 0.15, 0.05), "raw", None),
        ("off", 1.0, 80.0, 0.02, False, False, (), "raw", None),
        ("strip", 1.0, 2.0, 0.02, False, False, (), "raw", None),          # low counts
        ("strip", 0.5, 50.0, 0.02, False, False, (), "raw", None),         # g < 1
        ("strip", 2.0, 50.0, 0.02, False, False, (), "raw", None),         # g > 1
        ("strip", 1.0, 50.0, 1.0, False, False, (), "raw", None),          # coarse step (Kα2 skipped)
        ("strip", 1.0, 50.0, 0.02, True, False, (), "raw", None),          # non-uniform step
        ("off", 1.0, 50.0, 0.02, False, False, (), "smoothed", None),      # smoothed, no params
        ("off", 1.0, 50.0, 0.02, False, False, (), "smoothed", (("window", "5"), ("poly_order", "2"))),
    ],
)
def test_calibrate_false_alarm_fast_path_matches_reference_across_regimes(
    kalpha2_mode: str,
    g: float,
    bg_level: float,
    step: float,
    nonuniform: bool,
    is_corr: bool,
    acf: tuple[float, ...],
    status: str,
    smooth_params: tuple[tuple[str, str], ...] | None,
) -> None:
    """PR 2 equivalence: shared fast path matches strip_kalpha2 + detect_peaks across regimes."""
    from xrd_toolkit.detection import _filter_signal_and_variance, _metadata_smoothing_kernel
    from xrd_toolkit.radiation_treatment import stage2_net_variance

    x = np.arange(35.0, 60.0, step)
    if nonuniform:
        x[len(x) // 2 :] += 0.015
    bg_result = _make_bg_result(
        len(x),
        g=g,
        g_lag=g,
        is_correlated=is_corr,
        acf_lags=tuple(range(1, len(acf) + 1)),
        acf_values=acf,
        scan_processing_status=status,
        background_level=bg_level,
    )
    raw = np.full_like(x, bg_level)
    net = np.zeros_like(x)
    var = np.full_like(x, max(g * bg_level, 1.0))
    rad_cfg = RadiationConfig(
        kalpha2_mode=kalpha2_mode,
        lambda_kalpha1=1.540593,
        lambda_kalpha2=1.544427,
    )
    strip_res = strip_kalpha2(x, net, var, config=rad_cfg)
    cfg = ToolkitConfig(
        metadata=MetadataConfig(
            scan_processing_status=status,
            smoothing_method="Savitzky-Golay" if smooth_params else None,
            smoothing_params=smooth_params,
        ),
        radiation=rad_cfg,
        detection=DetectionConfig(
            n_sim=2,
            seed=123,
            k_min=0.0,
            k_max=10.0,
            k_step=0.25,
            false_alarm_rate=0.5,
        ),
    )

    cal = calibrate_false_alarm(
        x, bg_result, strip_res, raw, config=cfg, radiation_config=rad_cfg
    )

    # Exact reference replay over n_sim=2 draws.
    rng = np.random.default_rng(123)
    mean_counts = np.maximum(bg_result.background, 0.0)
    smooth_kernel, _ = _metadata_smoothing_kernel(cfg)
    ref_detections = np.zeros_like(cal.k_grid)
    for _ in range(2):
        if g > 1.0:
            size = np.divide(mean_counts, g - 1.0, out=np.zeros_like(mean_counts), where=mean_counts > 0)
            sim = np.zeros_like(mean_counts)
            sim[size > 0.0] = rng.negative_binomial(size[size > 0.0], 1.0 / g)
        elif g < 1.0:
            sim = g * rng.poisson(mean_counts / g)
        else:
            sim = rng.poisson(mean_counts).astype(float)
        sim_net = sim - mean_counts
        sim_var = stage2_net_variance(sim, bg_result)
        if smooth_kernel is not None:
            sim_net, sim_var = _filter_signal_and_variance(sim_net, sim_var, smooth_kernel)
        if strip_res.applied:
            ref_strip = strip_kalpha2(
                x,
                sim_net,
                sim_var,
                rho=strip_res.rho_used,
                r=strip_res.wavelength_ratio_used,
                x_first_usable=strip_res.x_first_usable,
                config=RadiationConfig(
                    kalpha2_mode="strip",
                    lambda_kalpha1=1.540593,
                    lambda_kalpha2=1.544427,
                ),
            )
            i1, v1, valid = ref_strip.I1, ref_strip.V1, ref_strip.valid
        else:
            i1, v1, valid = sim_net, sim_var, np.ones(len(x), dtype=bool)
        ref_det = detect_peaks(x, i1, v1, valid, bg_result, config=cfg, threshold_k=0.0)
        snrs = np.sort([c.snr for c in ref_det.candidates])
        ref_detections += len(snrs) - np.searchsorted(snrs, cal.k_grid, side="left")

    np.testing.assert_array_equal(cal.detections_by_k, ref_detections)



def test_detection_smoothing_guard_preserves_bias_check_after_stage2_g_correction() -> None:
    x = np.arange(20.0, 40.0, 0.02)
    I1 = np.zeros_like(x)
    V1 = np.full_like(x, 33.0)
    valid = np.ones(len(x), dtype=bool)
    corr = SimpleNamespace(
        g_point=0.07,
        g_lag=0.33,
        g_bias_ratio=0.07 / 0.33,
        is_correlated=False,
        acf_values=np.array([]),
        acf_lags=None,
        diagnosis_cause="INDETERMINATE",
    )
    bg_corrected = SimpleNamespace(
        g=0.33,
        background=np.full(len(x), 100.0),
        var_background=np.full(len(x), 4.0),
        correlation=corr,
        diagnostics={"g": 0.33, "scan_processing_status": "unknown", "correlation_diagnostics": corr},
    )
    bg_unbiased = _make_bg_result(len(x), g=0.33, g_lag=0.33, scan_processing_status="raw")
    cfg = ToolkitConfig(detection=DetectionConfig(snr_threshold=3.0))

    g_det, active = compute_detection_noise_scale(bg_corrected, cfg)
    assert active is True
    assert g_det == pytest.approx(0.33)

    res_corr = detect_peaks(x, I1, V1, valid, bg_corrected, config=cfg)
    res_ref = detect_peaks(x, I1, V1, valid, bg_unbiased, config=cfg)
    assert res_corr.noise_guard_active is True
    assert res_corr.g_det_used == pytest.approx(0.33)
    assert "DETECTION_NOISE_SCALE_BIAS_GUARDED" in res_corr.warnings
    # No double-scaling: sigma_sm matches unguarded V1 already scaled at g=0.33.
    np.testing.assert_allclose(res_corr.sigma_sm[20:-20], res_ref.sigma_sm[20:-20])
