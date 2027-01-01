from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from xrd_toolkit import (
    CalibrationConfig,
    CalibrationResult,
    GateRegistry,
    GeometryConfig,
    StandardSpec,
    ToolkitConfig,
    calibrate_instrument,
    compute_geometry,
    match_standard_peaks,
    resolve_reference_two_theta,
)
from xrd_toolkit.project import (
    ProjectConfig,
    calibration_from_dict,
    calibration_metadata_from_dict,
    calibration_to_dict,
    load_project,
    recalibrate_project,
    save_project,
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


def _lab6_spec(n: int = 5, *, wavelength: float = 1.540593) -> StandardSpec:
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
    ref_2t, _, _ = resolve_reference_two_theta(spec, 1.540593)
    true_zero, true_U, true_V, true_W = 0.045, 0.025, -0.008, 0.006
    std_fit = _mock_fit_from_lines(
        list(ref_2t), zero_shift=true_zero, U=true_U, V=true_V, W=true_W
    )
    cfg = ToolkitConfig(
        geometry=GeometryConfig(wavelength_angstrom=1.540593),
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
    ref_2t, _, _ = resolve_reference_two_theta(spec, 1.540593)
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
    ref2, _, _ = resolve_reference_two_theta(spec2, 1.540593)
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


def _calibration_for_persistence() -> CalibrationResult:
    spec = _lab6_spec(5)
    angles, ds, labels = resolve_reference_two_theta(spec, 1.540593)
    fit = _mock_fit_from_lines(list(angles), zero_shift=0.025)
    cal = calibrate_instrument(fit, ToolkitConfig(calibration=CalibrationConfig(
        standard_path="std.xy", standard_spec=spec
    )))
    assert cal.calibrated and cal.caglioti_cov is not None
    return cal


def test_project_roundtrip(tmp_path) -> None:
    from pathlib import Path

    standard = tmp_path / "standard.xy"
    standard.write_text("standard data\n", encoding="utf-8")
    config = ProjectConfig(tube="cu", lambda_kalpha1_A=1.540593,
                           lambda_kalpha2_A=1.544427, default_wavelength_A=1.540593)
    cal = _calibration_for_persistence()
    target = tmp_path / "project"
    save_project(target, config=config, calibration=cal,
                 standard_path=standard, standard_a_angstrom=4.15689)
    loaded_config, loaded = load_project(target)
    assert loaded_config == config
    for name in ("calibrated", "standard_name", "zero_shift_deg", "sigma_zero_deg",
                 "caglioti_U", "caglioti_V", "caglioti_W", "caglioti_model",
                 "caglioti_subset_rule", "sigma_validated", "warnings"):
        assert getattr(loaded, name) == getattr(cal, name)
    np.testing.assert_allclose(loaded.caglioti_cov, cal.caglioti_cov)
    assert len(loaded.matched_peaks) == len(cal.matched_peaks)
    for got, expected in zip(loaded.matched_peaks, cal.matched_peaks):
        assert got == expected
    assert (target / "standard" / standard.name).read_bytes() == standard.read_bytes()


def test_calibration_metadata_from_dict_roundtrip(tmp_path) -> None:
    cal = _calibration_for_persistence()
    payload = calibration_to_dict(cal, standard_sha256="abc123",
                                  standard_a_angstrom=4.15689,
                                  wavelength_angstrom=1.540593,
                                  created_utc="2026-01-01T00:00:00Z")
    reconstructed = calibration_from_dict(payload)
    assert reconstructed.calibrated is True
    assert reconstructed.matched_peaks == cal.matched_peaks
    metadata = calibration_metadata_from_dict(payload)
    assert metadata["created_utc"] == "2026-01-01T00:00:00Z"
    assert metadata["standard_sha256"] == "abc123"
    assert metadata["wavelength_angstrom"] == pytest.approx(1.540593)
    assert metadata["standard_a_angstrom"] == pytest.approx(4.15689)


def test_recalibrate_project_preserves_config(tmp_path, monkeypatch) -> None:
    import json
    import xrd_toolkit.pipeline as pipeline
    import xrd_toolkit.project as project_module

    standard = tmp_path / "standard.xy"
    standard.write_text("updated data\n", encoding="utf-8")
    project = tmp_path / "project"
    cfg = ProjectConfig(tube="cu", lambda_kalpha1_A=1.540593,
                        lambda_kalpha2_A=1.544427, default_wavelength_A=1.540593)
    config_path = project / "config.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    before = config_path.read_bytes()
    cal = _calibration_for_persistence()
    monkeypatch.setattr(pipeline, "_run_stages_1_to_3c", lambda *a, **k: (None, a[1], None, None, None, None, None, object()))
    monkeypatch.setattr(project_module, "calibrate_instrument", lambda *a, **k: cal)
    spec = StandardSpec(name="explicit", reference_two_theta_deg=(21.3, 30.4),
                        hkl_labels=("100", "110"), wavelength_angstrom=None)
    result = recalibrate_project(project, standard_path=standard, standard_spec=spec)
    assert result.is_file()
    assert config_path.read_bytes() == before
    assert (project / "standard" / standard.name).is_file()


def test_recalibrate_project_allows_spec_without_wavelength(tmp_path, monkeypatch) -> None:
    # Regression coverage: explicit reference angles need no wavelength in StandardSpec.
    import json
    import xrd_toolkit.pipeline as pipeline
    import xrd_toolkit.project as project_module

    standard = tmp_path / "standard.xy"
    standard.write_text("data\n", encoding="utf-8")
    project = tmp_path / "project"
    config = ProjectConfig(tube="cu", lambda_kalpha1_A=1.540593,
                           lambda_kalpha2_A=1.544427, default_wavelength_A=1.540593)
    project.mkdir()
    (project / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    cal = _calibration_for_persistence()
    monkeypatch.setattr(pipeline, "_run_stages_1_to_3c", lambda *a, **k: (None, a[1], None, None, None, None, None, object()))
    monkeypatch.setattr(project_module, "calibrate_instrument", lambda *a, **k: cal)
    spec = StandardSpec(name="angles", reference_two_theta_deg=(22.0, 32.0),
                        wavelength_angstrom=None)
    assert recalibrate_project(project, standard_path=standard, standard_spec=spec).is_file()


def test_recalibrate_project_uses_to_toolkit_config(tmp_path, monkeypatch) -> None:
    import json
    import xrd_toolkit.pipeline as pipeline
    import xrd_toolkit.project as project_module

    standard = tmp_path / "standard.xy"
    standard.write_text("data\n", encoding="utf-8")
    project = tmp_path / "project"
    config = ProjectConfig(
        tube="cu", lambda_kalpha1_A=1.540593, lambda_kalpha2_A=1.544427,
        default_wavelength_A=1.540593, kbeta_filtered=False,
        kbeta_wavelength_A=1.392246, snip_bias_trials=12,
        scan_processing_status="raw",
    )
    project.mkdir()
    (project / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    seen_cfgs = []
    cal = _calibration_for_persistence()

    def _spy_run(path, std_cfg, reg):
        seen_cfgs.append(std_cfg)
        return (None, std_cfg, None, None, None, None, None, object())

    monkeypatch.setattr(pipeline, "_run_stages_1_to_3c", _spy_run)
    monkeypatch.setattr(project_module, "calibrate_instrument", lambda *a, **k: cal)
    spec = StandardSpec(name="angles", reference_two_theta_deg=(22.0, 32.0), wavelength_angstrom=None)
    assert recalibrate_project(project, standard_path=standard, standard_spec=spec).is_file()
    assert seen_cfgs[-1].background.kbeta_filtered is False
    assert seen_cfgs[-1].background.kbeta_wavelength_A == pytest.approx(1.392246)
    assert seen_cfgs[-1].background.snip_bias_trials == 12
