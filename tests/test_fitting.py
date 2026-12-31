from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from xrd_toolkit import (
    BackgroundConfig,
    FittingConfig,
    GateRegistry,
    MetadataConfig,
    PeakCandidate,
    ToolkitConfig,
    build_group_whitener,
    compute_conditional_covariance,
    fit_profile_groups,
    resolve_effective_g,
)
from xrd_toolkit.fitting import _pv_analytic_area, _pv_single


def _make_bg_result(
    g: float = 1.0,
    g_lag: float | None = 1.0,
    is_correlated: bool = False,
    rho1: float = 0.0,
    l_corr_steps: int = 0,
    acf_values: tuple[float, ...] = (),
    acf_lags: tuple[int, ...] = (),
    diagnosis_cause: str = "NONE",
    scan_processing_status: str = "raw",
):
    corr = SimpleNamespace(
        g_point=g,
        g_lag=g_lag,
        g_bias_ratio=(g / g_lag) if (g_lag is not None and g_lag > 0) else None,
        is_correlated=is_correlated,
        rho1=rho1,
        l_corr_steps=l_corr_steps,
        acf_values=np.asarray(acf_values, dtype=float),
        acf_lags=np.asarray(acf_lags, dtype=int) if acf_lags else None,
        diagnosis_cause=diagnosis_cause,
    )
    return SimpleNamespace(
        g=g,
        correlation=corr,
        diagnostics={"g": g, "scan_processing_status": scan_processing_status},
    )


def _make_strip_res(unmodeled: bool = False):
    return SimpleNamespace(stripping_correlation_unmodeled=unmodeled)


def _make_registry_with_q1(status: str = "PASS") -> GateRegistry:
    reg = GateRegistry(verbose=False)
    passed = None if status == "NOT_APPLICABLE" else (status == "PASS")
    reg.gate("Q1", "Noise dispersion consistency", 1.0, "test", passed, halt_on_fail=False)
    return reg


def test_empty_candidates_returns_not_applicable() -> None:
    x = np.arange(30.0, 40.0, 0.02)
    y = np.zeros_like(x)
    v = np.ones_like(x)
    reg = _make_registry_with_q1("PASS")

    res = fit_profile_groups(
        x, y, v, np.ones(len(x), dtype=bool), (), _make_bg_result(), _make_strip_res(),
        config=ToolkitConfig(), registry=reg,
    )
    assert res.peaks == ()
    assert res.groups == ()
    assert res.sigma_validated is False
    assert "NO_CANDIDATES" in res.warnings
    assert reg.records[-1].id == "Q5_FITTING"
    assert reg.records[-1].status == "NOT_APPLICABLE"


def test_conditional_covariance_drops_bound_pegged_parameters() -> None:
    rng = np.random.default_rng(0)
    J = rng.normal(size=(40, 4))
    # Duplicate the pegged column so full J^T J would be singular if not masked.
    J[:, 3] = 0.0
    r = rng.normal(size=40)
    params = np.array([45.0, 100.0, 0.25, 0.0])
    lb = np.array([44.0, 0.0, 0.02, 0.0])
    ub = np.array([46.0, 1000.0, 1.0, 1.0])

    cov_u, cov_s, birge, chi2_red, pegged = compute_conditional_covariance(
        J, r, params, lb, ub
    )
    assert bool(pegged[3]) is True
    assert not np.any(pegged[:3])
    assert cov_u is not None and cov_s is not None
    assert np.all(np.isfinite(cov_u[:3, :3]))
    assert np.all(np.isnan(cov_u[3, :]))
    assert np.all(np.isnan(cov_u[:, 3]))
    assert birge == pytest.approx(np.sqrt(max(1.0, chi2_red)))


def test_pure_gaussian_fit_pegs_eta_without_singular_covariance() -> None:
    x = np.arange(43.0, 47.0, 0.01)
    y = _pv_single(x, x0=45.0, height=500.0, fwhm=0.25, eta=0.0)
    v = np.full_like(x, 4.0)
    cand = PeakCandidate(
        index=200, two_theta_deg=45.0, height_net=500.0, snr=250.0,
        fwhm_est_deg=0.25, left_ip_idx=188, right_ip_idx=212, width_resolved=True,
    )
    cfg = ToolkitConfig(
        metadata=MetadataConfig(scan_processing_status="raw"),
        fitting=FittingConfig(fit_local_background=False),
    )
    reg = _make_registry_with_q1("PASS")
    res = fit_profile_groups(
        x, y, v, np.ones(len(x), dtype=bool), [cand],
        _make_bg_result(), _make_strip_res(unmodeled=False),
        config=cfg, registry=reg,
    )
    assert len(res.peaks) == 1
    pk = res.peaks[0]
    assert pk.eta == pytest.approx(0.0, abs=1e-4)
    assert "eta" in pk.bound_pegged_params
    assert pk.sigma_eta is None
    assert pk.sigma_eta_unscaled is None
    assert pk.sigma_two_theta is not None and np.isfinite(pk.sigma_two_theta)
    assert pk.sigma_area is not None and np.isfinite(pk.sigma_area)
    assert pk.area == pytest.approx(_pv_analytic_area(500.0, 0.25, 0.0), rel=1e-3)


def test_small_peak_keeps_height_uncertainty() -> None:
    x = np.arange(43.0, 47.0, 0.01)
    height = 1e-7
    y = _pv_single(x, x0=45.0, height=height, fwhm=0.25, eta=0.4)
    v = np.full_like(x, (height / 20.0) ** 2)
    cand = PeakCandidate(
        index=200, two_theta_deg=45.0, height_net=height, snr=20.0,
        fwhm_est_deg=0.25, left_ip_idx=188, right_ip_idx=212, width_resolved=True,
    )

    res = fit_profile_groups(
        x, y, v, np.ones(len(x), dtype=bool), [cand],
        _make_bg_result(), _make_strip_res(),
        config=ToolkitConfig(fitting=FittingConfig(fit_local_background=False)),
    )

    (peak,) = res.peaks
    assert peak.height == pytest.approx(height, rel=1e-3)
    assert "height" not in peak.bound_pegged_params
    assert peak.sigma_height is not None and 0.0 < peak.sigma_height < height


def test_underdetermined_group_is_skipped_gracefully() -> None:
    x = np.arange(44.95, 45.05, 0.02)
    y = np.zeros_like(x)
    v = np.ones_like(x)
    valid = np.zeros(len(x), dtype=bool)
    valid[:4] = True  # m = 4 <= p + 1
    cand = PeakCandidate(
        index=2, two_theta_deg=45.0, height_net=50.0, snr=10.0,
        fwhm_est_deg=0.05, left_ip_idx=1, right_ip_idx=3, width_resolved=True,
    )
    res = fit_profile_groups(
        x, y, v, valid, [cand], _make_bg_result(), _make_strip_res(),
        config=ToolkitConfig(),
    )
    assert res.peaks == ()
    assert len(res.skipped_groups) == 1
    assert res.skipped_groups[0]["reason"] == "UNDERDETERMINED_GROUP_SKIPPED"


def test_build_group_whitener_routing_and_pd_cholesky() -> None:
    sub_cfg = BackgroundConfig(gls_max_dense_group_pts=500, gls_toeplitz_shrinkage=0.10)

    # m = 120 with a masked gap and L_corr > 2 -> TAPERED_TOEPLITZ
    idx_gap = np.r_[0:60, 65:125]
    x_gap = idx_gap * 0.01
    corr_dense = SimpleNamespace(
        rho1=0.6, l_corr_steps=5,
        acf_lags=np.array([1, 2, 3, 4, 5]),
        acf_values=np.array([0.6, 0.36, 0.22, 0.13, 0.08]),
    )
    whiten, mode, lam = build_group_whitener(
        idx_gap, x_gap, corr_dense, is_uniform=True, config_or_sub_cfg=sub_cfg, gls_active=True
    )
    assert mode == "TAPERED_TOEPLITZ"
    assert lam is not None and 0.10 <= lam <= 0.50
    vec = np.linspace(-1.0, 1.0, len(idx_gap))
    jac = np.column_stack((vec, vec ** 2))
    assert whiten(vec).shape == (len(idx_gap),)
    assert whiten(jac).shape == (len(idx_gap), 2)
    assert np.all(np.isfinite(whiten(jac)))

    # L_corr <= 2 -> AR1_PRECISION
    corr_short = SimpleNamespace(
        rho1=0.4, l_corr_steps=2,
        acf_lags=np.array([1, 2]),
        acf_values=np.array([0.4, 0.16]),
    )
    w_ar1, mode_ar1, lam_ar1 = build_group_whitener(
        idx_gap, x_gap, corr_short, is_uniform=True, config_or_sub_cfg=sub_cfg, gls_active=True
    )
    assert mode_ar1 == "AR1_PRECISION"
    assert lam_ar1 is None
    assert w_ar1(jac).shape == (len(idx_gap), 2)

    # m = 600 > 500 -> AR1_PRECISION
    idx_big = np.arange(600)
    x_big = idx_big * 0.01
    _, mode_big, lam_big = build_group_whitener(
        idx_big, x_big, corr_dense, is_uniform=True, config_or_sub_cfg=sub_cfg, gls_active=True
    )
    assert mode_big == "AR1_PRECISION"
    assert lam_big is None

    # Non-uniform -> AR1_PRECISION
    _, mode_nonuni, _ = build_group_whitener(
        idx_gap, x_gap, corr_dense, is_uniform=False, config_or_sub_cfg=sub_cfg, gls_active=True
    )
    assert mode_nonuni == "AR1_PRECISION"

    # gls_active = False -> NONE
    w_off, mode_off, lam_off = build_group_whitener(
        idx_gap, x_gap, corr_dense, is_uniform=True, config_or_sub_cfg=sub_cfg, gls_active=False
    )
    assert mode_off == "NONE"
    assert lam_off is None
    np.testing.assert_array_equal(w_off(vec), vec)


@pytest.mark.parametrize(
    "status,q1_status,unmodeled,g,g_lag,expected_valid",
    [
        ("raw", "PASS", False, 1.0, 1.0, True),
        ("smoothed", "PASS", False, 1.0, 1.0, False),
        ("unknown", "PASS", False, 1.0, 1.0, False),
        ("raw", "NOT_APPLICABLE", False, 1.0, 1.0, False),
        ("raw", "FAIL", False, 1.0, 1.0, False),
        ("raw", "PASS", True, 1.0, 1.0, False),
        ("raw", "PASS", False, 0.5, 1.0, False),
    ],
)
def test_sigma_validated_and_p_value_suppression(
    status, q1_status, unmodeled, g, g_lag, expected_valid
) -> None:
    x = np.arange(43.0, 47.0, 0.02)
    y = _pv_single(x, x0=45.0, height=300.0, fwhm=0.30, eta=0.4)
    v = np.full_like(x, 9.0)
    cand = PeakCandidate(
        index=100, two_theta_deg=45.0, height_net=300.0, snr=100.0,
        fwhm_est_deg=0.30, left_ip_idx=92, right_ip_idx=108, width_resolved=True,
    )
    cfg = ToolkitConfig(
        metadata=MetadataConfig(scan_processing_status=status),
    )
    reg = _make_registry_with_q1(q1_status)
    res = fit_profile_groups(
        x, y, v, np.ones(len(x), dtype=bool), [cand],
        _make_bg_result(g=g, g_lag=g_lag), _make_strip_res(unmodeled=unmodeled),
        config=cfg, registry=reg,
    )
    assert res.sigma_validated is expected_valid
    pk = res.peaks[0]
    assert pk.descriptive_only is (not expected_valid)
    if expected_valid:
        assert pk.p_value is not None and 0.0 <= pk.p_value <= 1.0
        assert res.groups[0].fit_uncertainty_regime == "VALIDATED_WLS"
    else:
        assert pk.p_value is None
        assert res.groups[0].gof["p_value"] is None
    assert not hasattr(pk, "d_spacing_angstrom")


def test_recovers_overlapping_pseudo_voigt_pair_with_gls() -> None:
    x = np.arange(40.0, 46.0, 0.01)
    y = (
        _pv_single(x, x0=42.80, height=600.0, fwhm=0.25, eta=0.35)
        + _pv_single(x, x0=43.25, height=400.0, fwhm=0.30, eta=0.65)
    )
    v = np.full_like(x, 16.0)
    cands = [
        PeakCandidate(
            index=280, two_theta_deg=42.80, height_net=600.0, snr=150.0,
            fwhm_est_deg=0.25, left_ip_idx=268, right_ip_idx=292, width_resolved=True,
        ),
        PeakCandidate(
            index=325, two_theta_deg=43.25, height_net=400.0, snr=100.0,
            fwhm_est_deg=0.30, left_ip_idx=310, right_ip_idx=340, width_resolved=True,
        ),
    ]
    bg = _make_bg_result(
        g=1.0, g_lag=1.0, is_correlated=True, rho1=0.25, l_corr_steps=3,
        acf_lags=(1, 2, 3), acf_values=(0.25, 0.10, 0.05),
    )
    res = fit_profile_groups(
        x, y, v, np.ones(len(x), dtype=bool), cands, bg, _make_strip_res(),
        config=ToolkitConfig(metadata=MetadataConfig(scan_processing_status="raw")),
        registry=_make_registry_with_q1("PASS"),
    )
    assert len(res.groups) == 1
    assert len(res.peaks) == 2
    assert res.groups[0].gls_mode_used == "TAPERED_TOEPLITZ"
    assert res.groups[0].fit_uncertainty_regime == "GLS_COVARIANCE_MODELED"
    assert res.peaks[0].two_theta_deg == pytest.approx(42.80, abs=0.01)
    assert res.peaks[1].two_theta_deg == pytest.approx(43.25, abs=0.01)
    assert res.peaks[0].height == pytest.approx(600.0, rel=0.02)
    assert res.peaks[1].height == pytest.approx(400.0, rel=0.02)


def test_fitting_keeps_sigma_validated_false_when_stage2_corrected_smoothed_g() -> None:
    x = np.arange(43.0, 47.0, 0.02)
    y = _pv_single(x, x0=45.0, height=300.0, fwhm=0.30, eta=0.4)
    v = np.full_like(x, 9.0)
    cand = PeakCandidate(
        index=100, two_theta_deg=45.0, height_net=300.0, snr=100.0,
        fwhm_est_deg=0.30, left_ip_idx=92, right_ip_idx=108, width_resolved=True,
    )
    corr = SimpleNamespace(
        g_point=0.07, g_lag=0.33, g_bias_ratio=0.07 / 0.33,
        is_correlated=True, rho1=0.3, l_corr_steps=2,
        acf_values=np.array([0.3, 0.1]), acf_lags=np.array([1, 2]),
        diagnosis_cause="LIKELY_PRE_SMOOTHED_OR_REBINNED",
    )
    bg_corrected = SimpleNamespace(
        g=0.33, correlation=corr, diagnostics={"g": 0.33, "scan_processing_status": "raw"}
    )
    cfg = ToolkitConfig(metadata=MetadataConfig(scan_processing_status="raw"))
    g_eff, g_stage2, g_ratio = resolve_effective_g(bg_corrected, cfg)
    assert g_eff == pytest.approx(0.33)
    assert g_stage2 == pytest.approx(0.33)
    assert g_ratio == pytest.approx(0.07 / 0.33)

    res = fit_profile_groups(
        x, y, v, np.ones(len(x), dtype=bool), [cand],
        bg_corrected, _make_strip_res(unmodeled=False),
        config=cfg, registry=_make_registry_with_q1("PASS"),
    )
    assert res.sigma_validated is False
    assert res.peaks[0].p_value is None
