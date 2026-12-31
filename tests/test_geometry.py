from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from xrd_toolkit import (
    GateRegistry,
    GeometryConfig,
    RadiationConfig,
    ToolkitConfig,
    compute_d_spacing_and_sigma,
    compute_geometry,
    compute_scherrer_or_wh,
    resolve_goniometer_radius_mm,
    resolve_wavelength_angstrom,
)


def _mock_fit_result():
    peaks = (
        SimpleNamespace(
            group_id=1,
            two_theta_deg=64.9506,
            sigma_two_theta=0.0006,
            sigma_two_theta_unscaled=0.0005,
        ),
        SimpleNamespace(
            group_id=2,
            two_theta_deg=44.5697,
            sigma_two_theta=None,
            sigma_two_theta_unscaled=None,
        ),
    )
    return SimpleNamespace(peaks=peaks)


def test_missing_wavelength_skips_d_spacing_and_uncalibrated_is_none() -> None:
    fit_res = _mock_fit_result()
    reg = GateRegistry(verbose=False)
    res = compute_geometry(
        fit_res, config=ToolkitConfig(default_tube=None), registry=reg
    )

    assert res.d_computed is False
    assert res.wavelength_angstrom is None
    assert res.wavelength_source == "none"
    assert res.zero_shift_deg is None
    assert res.sigma_zero_deg is None
    assert res.goniometer_radius_mm == pytest.approx(240.0)
    assert res.radius_source == "assumed_fallback"
    assert "WAVELENGTH_MISSING_D_SKIPPED" in res.warnings
    assert "GONIOMETER_RADIUS_ASSUMED_FALLBACK" in res.warnings
    assert "UNCALIBRATED_ZERO_SHIFT_NONE" in res.warnings
    assert all(p.d_spacing_angstrom is None for p in res.peaks)
    assert all(p.sigma_d_angstrom is None for p in res.peaks)
    assert all(p.two_theta_corr_deg == p.two_theta_obs_deg for p in res.peaks)
    assert reg.records[-1].id == "Q6_GEOMETRY"
    assert reg.records[-1].status == "NOT_APPLICABLE"


def test_wavelength_resolution_priority() -> None:
    parsed_dict = {"wavelength_angstrom": 1.78897}
    parsed_obj = SimpleNamespace(wavelength_angstrom=1.78897)

    no_default_cfg = ToolkitConfig(default_tube=None)
    assert resolve_wavelength_angstrom(no_default_cfg, None) == (None, "none")
    assert resolve_wavelength_angstrom(ToolkitConfig(), None) == (
        pytest.approx(1.540593),
        "assumed_cu_default",
    )
    assert resolve_wavelength_angstrom(ToolkitConfig(), parsed_dict) == (1.78897, "parsed")
    assert resolve_wavelength_angstrom(ToolkitConfig(), parsed_obj) == (1.78897, "parsed")

    rad_cfg = ToolkitConfig(
        radiation=RadiationConfig(lambda_kalpha1=1.540593, lambda_kalpha2=1.544427)
    )
    assert resolve_wavelength_angstrom(rad_cfg, parsed_dict) == (1.540593, "explicit")

    explicit_cfg = ToolkitConfig(
        geometry=GeometryConfig(wavelength_angstrom=0.70930),
        radiation=RadiationConfig(lambda_kalpha1=1.540593, lambda_kalpha2=1.544427),
    )
    assert resolve_wavelength_angstrom(explicit_cfg, parsed_dict) == (0.70930, "explicit")


def test_goniometer_radius_precedence() -> None:
    assert resolve_goniometer_radius_mm(ToolkitConfig(), None) == (240.0, "assumed_fallback")
    assert resolve_goniometer_radius_mm(
        ToolkitConfig(geometry=GeometryConfig(assumed_R_mm=None)), None
    ) == (None, "none")
    assert resolve_goniometer_radius_mm(
        ToolkitConfig(), {"goniometer_radius_mm": 217.5}
    ) == (217.5, "explicit_or_parsed")
    assert resolve_goniometer_radius_mm(
        ToolkitConfig(geometry=GeometryConfig(goniometer_radius_mm=300.0)),
        {"goniometer_radius_mm": 217.5},
    ) == (300.0, "explicit_or_parsed")


def test_bragg_d_spacing_and_sigma_d_match_stage5_formula() -> None:
    lam = 1.540593
    tt_obs = 64.9506
    sig_s = 0.0006
    sig_u = 0.0005

    tt_corr, d_ang, sig_d, sig_d_u = compute_d_spacing_and_sigma(
        tt_obs, sig_s, sig_u, lam
    )
    theta = np.deg2rad(tt_obs / 2.0)
    expected_d = lam / (2.0 * np.sin(theta))
    expected_sd = abs(expected_d / np.tan(theta) * np.pi / 360.0 * sig_s)
    expected_sdu = abs(expected_d / np.tan(theta) * np.pi / 360.0 * sig_u)

    assert tt_corr == pytest.approx(tt_obs)
    assert d_ang == pytest.approx(expected_d, rel=1e-12)
    assert sig_d == pytest.approx(expected_sd, rel=1e-12)
    assert sig_d_u == pytest.approx(expected_sdu, rel=1e-12)

    # Calibrated zero-shift & quadrature uncertainty
    zero = 0.05
    sig_zero = 0.0008
    tt_c, d_c, sig_dc, _ = compute_d_spacing_and_sigma(
        tt_obs, sig_s, sig_u, lam, zero_shift_deg=zero, sigma_zero_deg=sig_zero
    )
    assert tt_c == pytest.approx(tt_obs - zero)
    theta_c = np.deg2rad((tt_obs - zero) / 2.0)
    expected_dc = lam / (2.0 * np.sin(theta_c))
    expected_sdc = abs(
        expected_dc / np.tan(theta_c) * np.pi / 360.0 * math.hypot(sig_s, sig_zero)
    )
    assert d_c == pytest.approx(expected_dc, rel=1e-12)
    assert sig_dc == pytest.approx(expected_sdc, rel=1e-12)

    # Non-physical angles return None
    assert compute_d_spacing_and_sigma(0.0, 0.01, 0.01, lam) == (0.0, None, None, None)
    assert compute_d_spacing_and_sigma(180.0, 0.01, 0.01, lam) == (180.0, None, None, None)


def test_compute_geometry_with_calibration_and_missing_sigma() -> None:
    fit_res = _mock_fit_result()
    cal = SimpleNamespace(calibrated=True, zero_shift_deg=0.02, sigma_zero_deg=0.001)
    cfg = ToolkitConfig(
        geometry=GeometryConfig(wavelength_angstrom=1.540593, goniometer_radius_mm=280.0)
    )
    reg = GateRegistry(verbose=False)
    res = compute_geometry(fit_res, config=cfg, calibration_result=cal, registry=reg)

    assert res.d_computed is True
    assert res.zero_shift_deg == pytest.approx(0.02)
    assert res.sigma_zero_deg == pytest.approx(0.001)
    assert res.radius_source == "explicit_or_parsed"
    assert "GONIOMETER_RADIUS_ASSUMED_FALLBACK" not in res.warnings
    assert "UNCALIBRATED_ZERO_SHIFT_NONE" not in res.warnings
    assert res.peaks[0].d_spacing_angstrom == pytest.approx(1.4346, abs=1e-3)
    assert res.peaks[0].sigma_d_angstrom is not None
    assert res.peaks[1].d_spacing_angstrom is not None
    assert res.peaks[1].sigma_d_angstrom is None
    assert reg.records[-1].id == "Q6_GEOMETRY"
    assert reg.records[-1].status == "PASS"


def _microstructure_inputs(fwhms=(0.30, 0.34, 0.40)):
    fit = SimpleNamespace(peaks=tuple(SimpleNamespace(fwhm_deg=w) for w in fwhms))
    geometry = SimpleNamespace(
        wavelength_angstrom=1.540593,
        peaks=tuple(
            SimpleNamespace(two_theta_corr_deg=30.0 + i * 12.0)
            for i in range(len(fwhms))
        ),
    )
    calibration = SimpleNamespace(
        calibrated=True,
        caglioti_model="3_param_UVW",
        predict_H_inst=lambda angle: 0.10,
    )
    return fit, geometry, calibration


def test_compute_scherrer_or_wh_returns_microstructure() -> None:
    fit, geometry, calibration = _microstructure_inputs()
    result = compute_scherrer_or_wh(fit, geometry, calibration)

    assert result.computed is True
    assert len(result.peaks) == 3
    assert result.n_broadened_peaks == 3
    assert all(peak.d_scherrer_nm is not None for peak in result.peaks)
    assert result.wh_computed is True
    assert result.wh_microstrain is not None


def test_compute_scherrer_or_wh_skips_with_none_caglioti() -> None:
    fit, geometry, calibration = _microstructure_inputs()
    calibration.caglioti_model = "NONE"
    result = compute_scherrer_or_wh(fit, geometry, calibration)
    assert result.computed is False
    assert result.warnings == ("MICROSTRUCTURE_SKIPPED_NO_CAGLIOTI_CALIBRATION",)


def test_compute_scherrer_or_wh_excludes_instrument_limited_peaks() -> None:
    fit, geometry, calibration = _microstructure_inputs((0.05, 0.30, 0.35))
    result = compute_scherrer_or_wh(fit, geometry, calibration)
    assert result.peaks[0].excluded_from_wh is True
    assert result.peaks[0].d_scherrer_nm is None
    assert result.n_broadened_peaks == 2
    assert "INSTRUMENT_LIMITED_PEAKS_EXCLUDED" in result.warnings


def test_compute_scherrer_or_wh_wh_edge_cases() -> None:
    fit, geometry, calibration = _microstructure_inputs((0.3, 0.34))
    exact = compute_scherrer_or_wh(fit, geometry, calibration)
    assert exact.n_broadened_peaks == 2
    assert exact.wh_r_squared is None
    assert "WH_EXACT_2_POINT_FIT" in exact.warnings

    # Equal beta_sample * cos(theta) values give a zero total sum of squares.
    beta_cos_const = 0.004
    fwhms_flat_y = tuple(
        math.sqrt(
            math.degrees(beta_cos_const / math.cos(math.radians((30.0 + i * 12.0) / 2.0))) ** 2
            + 0.10 ** 2
        )
        for i in range(3)
    )
    fit, geometry, calibration = _microstructure_inputs(fwhms_flat_y)
    flat = compute_scherrer_or_wh(fit, geometry, calibration)
    assert flat.wh_r_squared is None

    # NaN/Inf observations and instrumental values are excluded rather than propagated.
    fit, geometry, calibration = _microstructure_inputs((0.30, float("nan"), 0.40))
    nonfinite = compute_scherrer_or_wh(fit, geometry, calibration)
    assert nonfinite.peaks[1].excluded_from_wh is True
    assert nonfinite.n_broadened_peaks == 2
    assert all(math.isfinite(pk.beta_sample_deg) for pk in nonfinite.peaks)


@pytest.mark.parametrize("label", ["Cu", "CuKa", "Cu-Ka", "Cu_Ka", "CuKα", "Copper"])
def test_cu_radiation_spellings_receive_cu_default_wavelength(label: str) -> None:
    lam, src = resolve_wavelength_angstrom(ToolkitConfig(), {"radiation": label})
    assert lam == pytest.approx(1.540593)
    assert src == "assumed_cu_default"


@pytest.mark.parametrize("label", ["Co", "Cobalt", "Mo", "Molybdenum", "Cr", "Fe", "Ag", "Synchrotron"])
def test_non_cu_radiation_labels_never_receive_cu_default_wavelength(label: str) -> None:
    fit_res = _mock_fit_result()
    reg = GateRegistry(verbose=False)
    res = compute_geometry(
        fit_res,
        config=ToolkitConfig(),
        parsed_metadata={"radiation": label},
        registry=reg,
    )
    assert res.d_computed is False
    assert res.wavelength_angstrom is None
    assert res.wavelength_source == "none"
    assert "WAVELENGTH_MISSING_D_SKIPPED" in res.warnings
    assert all(p.d_spacing_angstrom is None for p in res.peaks)


def test_q6_gate_criterion_states_assumed_cu_when_default_used() -> None:
    fit_res = _mock_fit_result()
    reg = GateRegistry(verbose=False)
    res = compute_geometry(fit_res, config=ToolkitConfig(), registry=reg)

    assert res.wavelength_source == "assumed_cu_default"
    assert reg.records[-1].id == "Q6_GEOMETRY"
    assert reg.records[-1].criterion == "assumed Cu default wavelength"


@pytest.mark.parametrize("radiation", ["Cu", "Copper", "Cu Kα"])
def test_cu_labels_still_allow_wavelength_fallback(radiation: str) -> None:
    assert resolve_wavelength_angstrom(ToolkitConfig(), {"radiation": radiation}) == (
        pytest.approx(1.540593),
        "assumed_cu_default",
    )
