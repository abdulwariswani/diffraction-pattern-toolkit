from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from xrd_toolkit import (
    CalibrationConfig,
    GateRegistry,
    GeometryConfig,
    StandardSpec,
    ToolkitConfig,
    calibrate_instrument,
    compute_geometry,
    match_standard_peaks,
    resolve_reference_two_theta,
)


def _mock_fit_from_lines(
    ref_tt: list[float],
    *,
    zero_shift: float = 0.0,
    U: float = 0.02,
    V: float = -0.01,
    W: float = 0.008,
    sigma_tt: float = 0.001,
    sigma_fwhm: float = 0.001,
    sigma_validated: bool = True,
):
    peaks = []
    for gid, rtt in enumerate(ref_tt, start=1):
        tan_t = math.tan(math.radians(rtt / 2.0))
        h2 = U * (tan_t ** 2) + V * tan_t + W
        fwhm = math.sqrt(max(h2, 1e-6))
        peaks.append(
            SimpleNamespace(
                group_id=gid,
                two_theta_deg=rtt + zero_shift,
                sigma_two_theta=sigma_tt,
                sigma_two_theta_unscaled=sigma_tt,
                fwhm_deg=fwhm,
                sigma_fwhm=sigma_fwhm,
            )
        )
    return SimpleNamespace(peaks=tuple(peaks), sigma_validated=sigma_validated)


def _lab6_spec(n: int = 5, *, wavelength: float = 1.54056) -> StandardSpec:
    # First 5 NIST SRM 660c LaB6 reflections (a = 4.15689 A)
    a = 4.15689
    hkls = ("100", "110", "111", "200", "210", "211")[:n]
    d_vals = tuple(
        a / math.sqrt(sum(int(c) ** 2 for c in hkl)) for hkl in hkls
    )
    return StandardSpec(
        name="LaB6_SRM_660c",
        reference_d_angstrom=d_vals,
        hkl_labels=hkls,
        wavelength_angstrom=wavelength,
    )


def test_standard_spec_validation() -> None:
    with pytest.raises(ValueError, match="name"):
        StandardSpec(name="  ", reference_two_theta_deg=(21.3,))
    with pytest.raises(ValueError, match="requires either"):
        StandardSpec(name="bad")
    with pytest.raises(ValueError, match="hkl_labels"):
        StandardSpec(
            name="bad",
            reference_two_theta_deg=(21.3, 30.4),
            hkl_labels=("100",),
        )
    with pytest.raises(ValueError, match="positive"):
        StandardSpec(name="bad", reference_d_angstrom=(-1.0,))
    with pytest.raises(ValueError, match=r"\(0, 180\)"):
        StandardSpec(name="bad", reference_two_theta_deg=(185.0,))


def test_skipped_when_standard_path_or_spec_absent() -> None:
    spec = _lab6_spec(4)
    cases = [
        CalibrationConfig(),
        CalibrationConfig(standard_path="lab6.asc"),
        CalibrationConfig(standard_spec=spec),
    ]
    for cal_cfg in cases:
        assert cal_cfg.is_enabled is False
        reg = GateRegistry(verbose=False)
        res = calibrate_instrument(
            None, ToolkitConfig(calibration=cal_cfg), registry=reg
        )
        assert res.calibrated is False
        assert res.zero_shift_deg is None
        assert res.sigma_zero_deg is None
        assert res.caglioti_model == "NONE"
        assert res.caglioti_U is None and res.caglioti_V is None and res.caglioti_W is None
        assert "CALIBRATION_SKIPPED_NO_STANDARD_OR_SPEC" in res.warnings
        assert reg.records[-1].id == "Q7_CALIBRATION"
        assert reg.records[-1].status == "NOT_APPLICABLE"


def test_greedy_one_to_one_matching() -> None:
    spec = StandardSpec(name="test", reference_two_theta_deg=(30.0, 40.0), hkl_labels=("1", "2"))
    # Two observed peaks near 30.0°: only the closer one (30.02°) should match.
    fit = SimpleNamespace(
        peaks=(
            SimpleNamespace(two_theta_deg=30.02, sigma_two_theta=0.001, fwhm_deg=0.1, sigma_fwhm=0.001),
            SimpleNamespace(two_theta_deg=30.08, sigma_two_theta=0.001, fwhm_deg=0.1, sigma_fwhm=0.001),
            SimpleNamespace(two_theta_deg=45.00, sigma_two_theta=0.001, fwhm_deg=0.1, sigma_fwhm=0.001),
        )
    )
    matched = match_standard_peaks(fit, (30.0, 40.0), None, ("1", "2"), match_tol_deg=0.35)
    assert len(matched) == 1
    assert matched[0].two_theta_obs_deg == pytest.approx(30.02)
    assert matched[0].two_theta_ref_deg == pytest.approx(30.0)
    assert matched[0].hkl == "1"


def test_four_plus_line_3param_caglioti_recovery_and_predict_h_inst() -> None:
    spec = _lab6_spec(6)
    ref_2t, _, _ = resolve_reference_two_theta(spec, 1.54056)
    true_zero, true_U, true_V, true_W = 0.045, 0.025, -0.008, 0.006
    std_fit = _mock_fit_from_lines(
        list(ref_2t), zero_shift=true_zero, U=true_U, V=true_V, W=true_W
    )
    cfg = ToolkitConfig(
        geometry=GeometryConfig(wavelength_angstrom=1.54056),
        calibration=CalibrationConfig(standard_path="lab6.asc", standard_spec=spec),
    )
    reg = GateRegistry(verbose=False)
    cal = calibrate_instrument(std_fit, cfg, registry=reg)

    assert cal.calibrated is True
    assert cal.caglioti_model == "3_param_UVW"
    assert cal.caglioti_subset_rule is None
    assert cal.caglioti_cov is not None and cal.caglioti_cov.shape == (3, 3)
    assert cal.zero_shift_deg == pytest.approx(true_zero, abs=1e-6)
    assert cal.caglioti_U == pytest.approx(true_U, rel=1e-4)
    assert cal.caglioti_V == pytest.approx(true_V, rel=1e-4)
    assert cal.caglioti_W == pytest.approx(true_W, rel=1e-4)
    assert reg.records[-1].id == "Q7_CALIBRATION"
    assert reg.records[-1].status == "PASS"

    # Scalar & array predict_H_inst
    tan_t = math.tan(math.radians(40.0 / 2.0))
    expected_h = math.sqrt(true_U * tan_t ** 2 + true_V * tan_t + true_W)
    assert cal.predict_H_inst(40.0) == pytest.approx(expected_h, rel=1e-4)
    arr_h = cal.predict_H_inst(np.array([30.0, 40.0, 60.0]))
    assert isinstance(arr_h, np.ndarray) and arr_h.shape == (3,)
    assert arr_h[1] == pytest.approx(expected_h, rel=1e-4)

    # Confirm geometry.py integration applies zero_shift_deg and sigma_zero_deg
    sample_fit = SimpleNamespace(
        peaks=(
            SimpleNamespace(
                group_id=1,
                two_theta_deg=64.9506,
                sigma_two_theta=0.0006,
                sigma_two_theta_unscaled=0.0005,
            ),
        )
    )
    geom = compute_geometry(sample_fit, config=cfg, calibration_result=cal)
    assert geom.zero_shift_deg == pytest.approx(true_zero, abs=1e-6)
    assert geom.sigma_zero_deg == pytest.approx(cal.sigma_zero_deg)
    assert geom.peaks[0].two_theta_corr_deg == pytest.approx(64.9506 - true_zero, abs=1e-6)


def test_three_line_2param_caglioti_fallback() -> None:
    spec = _lab6_spec(3)
    ref_2t, _, _ = resolve_reference_two_theta(spec, 1.54056)
    true_U, true_W = 0.03, 0.005
    std_fit = _mock_fit_from_lines(list(ref_2t), zero_shift=-0.02, U=true_U, V=0.0, W=true_W)
    cfg = ToolkitConfig(
        calibration=CalibrationConfig(standard_path="lab6.asc", standard_spec=spec),
    )
    cal = calibrate_instrument(std_fit, cfg)

    assert cal.calibrated is True
    assert cal.caglioti_model == "2_param_UW_V0"
    assert cal.caglioti_subset_rule == "3_lines_V_fixed_0"
    assert cal.caglioti_V == 0.0
    assert cal.caglioti_U == pytest.approx(true_U, rel=1e-4)
    assert cal.caglioti_W == pytest.approx(true_W, rel=1e-4)
    assert cal.caglioti_cov is not None and cal.caglioti_cov.shape == (2, 2)
    assert "CAGLIOTI_2PARAM_FALLBACK_V_FIXED_0" in cal.warnings


def test_two_line_skips_caglioti_and_one_line_fails_calibration() -> None:
    spec2 = _lab6_spec(2)
    ref2, _, _ = resolve_reference_two_theta(spec2, 1.54056)
    cfg2 = ToolkitConfig(
        calibration=CalibrationConfig(standard_path="lab6.asc", standard_spec=spec2),
    )
    cal2 = calibrate_instrument(_mock_fit_from_lines(list(ref2), zero_shift=0.01), cfg2)
    assert cal2.calibrated is True
    assert cal2.zero_shift_deg == pytest.approx(0.01, abs=1e-6)
    assert cal2.caglioti_model == "NONE"
    assert cal2.caglioti_U is None and cal2.caglioti_V is None and cal2.caglioti_W is None
    assert "CAGLIOTI_SKIPPED_INSUFFICIENT_PEAKS" in cal2.warnings
    with pytest.raises(ValueError, match="Caglioti parameters"):
        cal2.predict_H_inst(40.0)

    # Only 1 matched peak -> fails Q7_CALIBRATION
    reg = GateRegistry(verbose=False)
    cal1 = calibrate_instrument(_mock_fit_from_lines([float(ref2[0])]), cfg2, registry=reg)
    assert cal1.calibrated is False
    assert cal1.zero_shift_deg is None
    assert "INSUFFICIENT_MATCHED_PEAKS" in cal1.warnings
    assert reg.records[-1].id == "Q7_CALIBRATION"
    assert reg.records[-1].status == "FAIL"


def test_resolve_reference_two_theta_requires_wavelength_for_d() -> None:
    spec = StandardSpec(name="d_only", reference_d_angstrom=(4.15689, 2.93936))
    with pytest.raises(ValueError, match="wavelength_angstrom"):
        resolve_reference_two_theta(spec, None)
