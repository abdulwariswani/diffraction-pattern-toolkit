"""End-to-end tests for the scan-independent XRD pipeline orchestrator."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from xrd_toolkit import (
    BackgroundConfig,
    CalibrationConfig,
    DetectionConfig,
    GateRegistry,
    GeometryConfig,
    MetadataConfig,
    PipelineResult,
    PreprocessingConfig,
    RadiationConfig,
    StandardSpec,
    ToolkitConfig,
    run_pipeline,
    run_xrd_analysis,
    verify_raw_integrity,
)


def _write_synthetic_xy(
    path: Path,
    *,
    seed: int = 101,
    x_min: float = 20.0,
    x_max: float = 70.0,
    step: float = 0.02,
    peak_centers: tuple[float, ...] = (35.0, 52.0),
    peak_heights: tuple[float, ...] = (900.0, 1200.0),
    peak_fwhms: tuple[float, ...] = (0.25, 0.30),
    peak_etas: tuple[float, ...] = (0.4, 0.6),
    bg_level: float = 120.0,
    header_lines: list[str] | None = None,
    kalpha2_ratio: float = 0.0,
    lambda_ka1: float = 1.540593,
    lambda_ka2: float = 1.544427,
) -> Path:
    rng = np.random.default_rng(seed)
    x = np.arange(x_min, x_max + 0.5 * step, step)
    t = (2.0 * x - x_min - x_max) / max(x_max - x_min, 1e-6)
    bg = bg_level + 15.0 * t + 8.0 * (2.0 * t * t - 1.0)
    signal = np.zeros_like(x)

    for c, h, w, eta in zip(peak_centers, peak_heights, peak_fwhms, peak_etas):
        u1 = (x - c) / w
        signal += h * (
            eta / (1.0 + 4.0 * u1 * u1)
            + (1.0 - eta) * np.exp(-4.0 * math.log(2.0) * u1 * u1)
        )
        if kalpha2_ratio > 0.0:
            arg = (lambda_ka2 / lambda_ka1) * math.sin(math.radians(c / 2.0))
            if 0.0 < arg < 1.0:
                c2 = math.degrees(2.0 * math.asin(arg))
                u2 = (x - c2) / w
                signal += (
                    kalpha2_ratio
                    * h
                    * (
                        eta / (1.0 + 4.0 * u2 * u2)
                        + (1.0 - eta) * np.exp(-4.0 * math.log(2.0) * u2 * u2)
                    )
                )

    mean_y = np.maximum(bg + signal, 1.0)
    y = np.maximum(rng.normal(mean_y, np.sqrt(mean_y)), 0.0)

    lines = list(header_lines or [])
    lines.extend(f"{xi:.4f}\t{yi:.3f}" for xi, yi in zip(x, y))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _lab6_standard_spec(n_lines: int = 5, wavelength: float = 1.540593) -> StandardSpec:
    a = 4.15689
    hkls = ("100", "110", "111", "200", "210")[:n_lines]
    d_vals = tuple(a / math.sqrt(sum(int(c) ** 2 for c in hkl)) for hkl in hkls)
    return StandardSpec(
        name="LaB6_SRM_660c",
        reference_d_angstrom=d_vals,
        hkl_labels=hkls,
        wavelength_angstrom=wavelength,
    )


def test_run_pipeline_in_memory_without_calibration_or_export(tmp_path: Path) -> None:
    scan_path = _write_synthetic_xy(
        tmp_path / "sample.xy",
        header_lines=[
            "# Scan: raw",
            "# Wavelength: 1.540593",
            "# Intensity units: counts",
        ],
    )
    cfg = ToolkitConfig(
        background=BackgroundConfig(snip_bias_trials=4),
        default_tube=None,
        detection=DetectionConfig(
            snr_threshold=None,
            n_sim=30,
            k_min=2.0,
            k_max=15.0,
            k_step=0.5,
            false_alarm_rate=0.05,
        ),
        verbose_gates=False,
    )
    res = run_pipeline(scan_path, config=cfg, output_dir=None)

    assert isinstance(res, PipelineResult)
    assert res.export_result is None
    assert res.standard_registry is None
    assert res.calibration_result.calibrated is False
    assert res.calibration_result.zero_shift_deg is None
    assert res.registry.get("Q7_CALIBRATION") is not None
    assert res.registry.get("Q7_CALIBRATION").status == "NOT_APPLICABLE"
    assert res.registry.get("Q1").status == "PASS"
    assert res.registry.get("Q2").status == "PASS"
    assert res.registry.get("Q3_KALPHA2").status == "NOT_APPLICABLE"
    assert res.registry.get("Q4_DETECTION").status == "PASS"
    assert res.registry.get("Q5_FITTING").status == "PASS"
    assert res.registry.get("Q6_GEOMETRY").status == "PASS"

    assert res.geometry_result.d_computed is True
    assert res.geometry_result.wavelength_angstrom == pytest.approx(1.540593)
    assert res.geometry_result.zero_shift_deg is None
    assert len(res.fit_result.peaks) == 2
    assert res.fit_result.sigma_validated is True
    assert res.diagnostics_result.sigma_validated is True
    assert all(p is not None for p in res.diagnostics_result.group_p_values.values())
    verify_raw_integrity(res.scan_data)


def test_run_pipeline_registry_isolation_across_runs(tmp_path: Path) -> None:
    p1 = _write_synthetic_xy(
        tmp_path / "scan1.xy",
        seed=1,
        header_lines=["# Scan: raw", "# Intensity units: counts"],
    )
    p2 = _write_synthetic_xy(
        tmp_path / "scan2.xy",
        seed=2,
        peak_centers=(),
        peak_heights=(),
        peak_fwhms=(),
        peak_etas=(),
        header_lines=["# Scan: raw", "# Intensity units: counts"],
    )
    cfg = ToolkitConfig(
        background=BackgroundConfig(snip_bias_trials=4),
        detection=DetectionConfig(
            snr_threshold=None,
            n_sim=30,
            k_min=2.0,
            k_max=15.0,
            k_step=0.5,
            false_alarm_rate=0.05,
        ),
        verbose_gates=False,
    )

    res1 = run_pipeline(p1, config=cfg)
    snapshot1 = res1.registry.records
    res2 = run_pipeline(p2, config=cfg)

    assert isinstance(res1.registry, GateRegistry)
    assert res1.registry is not res2.registry
    assert res1.registry.records == snapshot1
    assert res1.registry.get("Q5_FITTING").status == "PASS"
    assert res2.registry.get("Q5_FITTING").status == "NOT_APPLICABLE"


def test_external_standard_calibration_isolates_registries_and_updates_m4(
    tmp_path: Path,
) -> None:
    spec = _lab6_standard_spec(5, wavelength=1.540593)
    ref_angles = tuple(
        math.degrees(2.0 * math.asin(1.540593 / (2.0 * d)))
        for d in spec.reference_d_angstrom  # type: ignore[union-attr]
    )
    true_zero = 0.04
    true_U, true_V, true_W = 0.02, -0.005, 0.015
    std_fwhms = tuple(
        math.sqrt(
            true_U * math.tan(math.radians(t / 2.0)) ** 2
            + true_V * math.tan(math.radians(t / 2.0))
            + true_W
        )
        for t in ref_angles
    )
    std_path = _write_synthetic_xy(
        tmp_path / "lab6_std.xy",
        seed=202,
        x_min=20.0,
        x_max=55.0,
        step=0.02,
        peak_centers=tuple(t + true_zero for t in ref_angles),
        peak_heights=(1500.0, 2200.0, 1800.0, 1400.0, 1600.0),
        peak_fwhms=std_fwhms,
        peak_etas=(0.5, 0.5, 0.5, 0.5, 0.5),
        header_lines=["# Scan: raw", "# Wavelength: 1.540593", "# Intensity units: counts"],
    )
    # Sample has ROI (32, 60) which would chop off LaB6 (100) at ~21.3 deg if leaked.
    sample_path = _write_synthetic_xy(
        tmp_path / "sample.xy",
        seed=203,
        x_min=20.0,
        x_max=70.0,
        step=0.02,
        peak_centers=(40.0, 50.0),
        peak_heights=(1000.0, 800.0),
        peak_fwhms=(0.25, 0.28),
        peak_etas=(0.4, 0.5),
        header_lines=["# Scan: raw", "# Wavelength: 1.540593", "# Intensity units: counts"],
    )

    cfg = ToolkitConfig(
        preprocessing=PreprocessingConfig(sample_roi_deg=(32.0, 60.0)),
        background=BackgroundConfig(snip_bias_trials=4),
        default_tube=None,
        detection=DetectionConfig(snr_threshold=4.5),
        geometry=GeometryConfig(wavelength_angstrom=1.540593),
        calibration=CalibrationConfig(standard_path=str(std_path), standard_spec=spec),
        verbose_gates=False,
    )
    out_dir = tmp_path / "exported"
    res = run_xrd_analysis(sample_path, config=cfg, output_dir=out_dir)

    assert res.standard_registry is not None
    assert res.standard_registry is not res.registry
    assert res.standard_registry.get("Q7_CALIBRATION") is None
    assert res.standard_registry.get("Q6_GEOMETRY") is None
    assert res.standard_registry.get("Q5_FITTING") is not None

    q7 = res.registry.get("Q7_CALIBRATION")
    assert q7 is not None and q7.status == "PASS"
    assert res.calibration_result.calibrated is True
    assert res.calibration_result.caglioti_model == "3_param_UVW"
    assert len(res.calibration_result.matched_peaks) == 5
    assert res.calibration_result.zero_shift_deg == pytest.approx(true_zero, abs=0.01)
    assert res.geometry_result.zero_shift_deg == pytest.approx(res.calibration_result.zero_shift_deg)
    assert res.geometry_result.sigma_zero_deg == pytest.approx(res.calibration_result.sigma_zero_deg)
    assert res.geometry_result.peaks[0].two_theta_corr_deg == pytest.approx(
        res.geometry_result.peaks[0].two_theta_obs_deg - res.calibration_result.zero_shift_deg
    )

    assert res.export_result is not None
    assert res.export_result.roundtrip_verified is True
    assert res.export_result.peaks_csv.exists()
    assert res.export_result.parameters_csv.exists()
    with res.export_result.peaks_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(res.fit_result.peaks)


def test_sample_processing_status_override_does_not_leak_to_standard_scan(
    tmp_path: Path,
) -> None:
    spec = _lab6_standard_spec(3, wavelength=1.540593)
    ref_angles = tuple(
        math.degrees(2.0 * math.asin(1.540593 / (2.0 * d)))
        for d in spec.reference_d_angstrom  # type: ignore[union-attr]
    )
    std_path = _write_synthetic_xy(
        tmp_path / "std_raw.xy",
        seed=301,
        x_min=18.0,
        x_max=45.0,
        step=0.02,
        peak_centers=ref_angles,
        peak_heights=(1500.0, 2000.0, 1400.0),
        peak_fwhms=(0.20, 0.22, 0.24),
        peak_etas=(0.4, 0.4, 0.4),
        header_lines=["# Scan: raw", "# Intensity units: counts"],
    )
    sample_path = _write_synthetic_xy(
        tmp_path / "sample_smoothed.xy",
        seed=302,
        header_lines=["# Wavelength: 1.540593"],
    )

    cfg = ToolkitConfig(
        metadata=MetadataConfig(scan_processing_status="smoothed"),
        background=BackgroundConfig(snip_bias_trials=4),
        detection=DetectionConfig(snr_threshold=4.5),
        calibration=CalibrationConfig(standard_path=str(std_path), standard_spec=spec),
        verbose_gates=False,
    )
    res = run_pipeline(sample_path, config=cfg)

    assert res.standard_registry is not None
    assert res.standard_registry.get("Q1").status != "NOT_APPLICABLE"
    assert res.registry.get("Q1").status == "NOT_APPLICABLE"
    assert res.fit_result.sigma_validated is False
    assert all(p.p_value is None and p.descriptive_only is True for p in res.fit_result.peaks)
    assert "Re-export the raw unsmoothed scan" in res.diagnostics_result.corr_report.recommended_action


def test_auto_detection_calibration_mirrors_kalpha2_stripping(tmp_path: Path) -> None:
    scan_path = _write_synthetic_xy(
        tmp_path / "doublet.xy",
        seed=404,
        x_min=40.0,
        x_max=70.0,
        step=0.02,
        peak_centers=(55.0,),
        peak_heights=(1200.0,),
        peak_fwhms=(0.22,),
        peak_etas=(0.4,),
        kalpha2_ratio=0.5,
        header_lines=[
            "# Scan: raw",
            "# K-alpha1: 1.540593",
            "# K-alpha2: 1.544427",
            "# Intensity units: counts",
        ],
    )
    cfg = ToolkitConfig(
        background=BackgroundConfig(snip_bias_trials=4),
        radiation=RadiationConfig(kalpha2_mode="auto"),
        detection=DetectionConfig(
            snr_threshold=None,
            n_sim=6,
            seed=11,
            k_min=2.0,
            k_max=10.0,
            k_step=0.5,
            false_alarm_rate=0.5,
        ),
        verbose_gates=False,
    )
    res = run_pipeline(scan_path, config=cfg, output_dir=tmp_path / "out")

    assert res.strip_result.applied is True
    assert res.registry.get("Q3_KALPHA2").status == "PASS"
    assert res.detection_result.calibration is not None
    assert "AUTO_CALIBRATION_ASSUMED_NO_KALPHA2_STRIP" not in res.detection_result.warnings
    assert res.registry.get("Q4_NULL_CALIBRATION") is not None
    assert res.fit_result.sigma_validated is False
    assert res.export_result is not None and res.export_result.roundtrip_verified is True


def test_run_pipeline_with_injected_calibration(tmp_path: Path) -> None:
    from types import SimpleNamespace

    scan = _write_synthetic_xy(
        tmp_path / "cached-cal.xy",
        header_lines=["# Scan: raw", "# Wavelength: 1.540593", "# Intensity units: counts"],
    )
    cached = SimpleNamespace(
        calibrated=True,
        standard_name="cached standard",
        zero_shift_deg=0.037,
        sigma_zero_deg=0.001,
        caglioti_model="3_param_UVW",
        matched_peaks=(object(), object()),
        warnings=(),
        caglioti_U=0.01,
        caglioti_V=0.0,
        caglioti_W=0.01,
        predict_H_inst=lambda angle: 0.2,
    )
    result = run_pipeline(scan, config=ToolkitConfig(
        background=BackgroundConfig(snip_bias_trials=2),
        detection=DetectionConfig(snr_threshold=4.5),
        geometry=GeometryConfig(wavelength_angstrom=1.540593),
        verbose_gates=False,
    ), calibration_result=cached)
    assert result.standard_registry is None
    assert result.registry.get("Q7_CALIBRATION").status == "PASS"
    assert result.geometry_result.zero_shift_deg == pytest.approx(0.037)


def test_run_pipeline_rejects_both_injected_and_enabled(tmp_path: Path) -> None:
    from types import SimpleNamespace

    scan = _write_synthetic_xy(tmp_path / "conflict.xy")
    cfg = ToolkitConfig(calibration=CalibrationConfig(
        standard_path=str(scan), standard_spec=_lab6_standard_spec(3)
    ))
    injected = SimpleNamespace(calibrated=False, warnings=(), matched_peaks=())
    with pytest.raises(ValueError, match="Cannot pass both calibration_result"):
        run_pipeline(scan, config=cfg, calibration_result=injected)

def test_headerless_scan_defaults_to_cu_and_strips_kalpha2(tmp_path: Path) -> None:
    """Headerless 6-line Cu Kα1/Kα2 scan with bare ToolkitConfig() must strip Kα2 and compute d."""
    from xrd_toolkit import Provenance

    scan_path = _write_synthetic_xy(
        tmp_path / "headerless_6lines.xy",
        seed=505,
        x_min=20.0,
        x_max=105.0,
        step=0.02,
        peak_centers=(25.0, 35.0, 50.0, 65.0, 80.0, 95.0),
        peak_heights=(1500.0, 1800.0, 2000.0, 1800.0, 1600.0, 1400.0),
        peak_fwhms=(0.12, 0.12, 0.12, 0.12, 0.12, 0.12),
        peak_etas=(0.4, 0.4, 0.4, 0.4, 0.4, 0.4),
        kalpha2_ratio=0.5,
        lambda_ka1=1.540593,
        lambda_ka2=1.544427,
        header_lines=None,
    )

    res = run_pipeline(scan_path, config=ToolkitConfig(verbose_gates=False))

    assert res.strip_result.applied is True
    assert "KALPHA2_ASSUMED_CU_DOUBLET" in res.strip_result.warnings
    assert "WAVELENGTH_ASSUMED_CU_FALLBACK" in res.geometry_result.warnings
    assert res.geometry_result.d_computed is True
    assert res.geometry_result.wavelength_angstrom == pytest.approx(1.540593)
    assert res.provenance["wavelength_angstrom"].provenance == Provenance.USER_ASSUMED
    assert len(res.fit_result.peaks) == 6
    assert all(p.d_spacing_angstrom is not None for p in res.geometry_result.peaks)


def test_explicit_non_cu_geometry_wavelength_prevents_cu_kalpha2_stripping(tmp_path: Path) -> None:
    """GeometryConfig(wavelength_angstrom=Co) on a headerless Co scan must not trigger Cu stripping."""
    co_ka1, co_ka2 = 1.78897, 1.79285
    co_scan = _write_synthetic_xy(
        tmp_path / "co_headerless.xy",
        seed=701,
        x_min=35.0,
        x_max=100.0,
        step=0.02,
        peak_centers=(45.0, 60.0, 75.0, 90.0),
        peak_heights=(1500.0, 1800.0, 1600.0, 1400.0),
        peak_fwhms=(0.20, 0.20, 0.20, 0.20),
        peak_etas=(0.4, 0.4, 0.4, 0.4),
        kalpha2_ratio=0.5,
        lambda_ka1=co_ka1,
        lambda_ka2=co_ka2,
        header_lines=None,
    )
    cfg = ToolkitConfig(
        geometry=GeometryConfig(wavelength_angstrom=co_ka1),
        verbose_gates=False,
    )
    res = run_pipeline(co_scan, config=cfg)

    assert res.geometry_result.wavelength_angstrom == pytest.approx(co_ka1)
    assert res.geometry_result.wavelength_source == "explicit"
    assert res.strip_result.applied is False
    assert "KALPHA2_STATUS_UNKNOWN" in res.strip_result.warnings
    assert res.registry.get("Q6_GEOMETRY").criterion == "explicit or parsed wavelength"


def test_single_default_tube_none_opts_out_of_both_stripping_and_geometry(tmp_path: Path) -> None:
    """A single ToolkitConfig(default_tube=None) disables both Cu Kα2 and Cu d-spacing fallback."""
    bare_scan = _write_synthetic_xy(
        tmp_path / "bare_optout.xy",
        seed=702,
        x_min=35.0,
        x_max=80.0,
        step=0.02,
        peak_centers=(45.0, 65.0),
        peak_heights=(1200.0, 1000.0),
        peak_fwhms=(0.20, 0.20),
        peak_etas=(0.4, 0.4),
        header_lines=None,
    )
    res = run_pipeline(bare_scan, config=ToolkitConfig(default_tube=None, verbose_gates=False))

    assert res.strip_result.applied is False
    assert res.geometry_result.d_computed is False
    assert res.geometry_result.wavelength_angstrom is None
    assert res.registry.get("Q6_GEOMETRY").criterion == "explicit or parsed wavelength"


@pytest.mark.parametrize(
    ("header", "explicit_wavelength", "wavelength_source"),
    [
        ("# Radiation: Cu Kβ", None, "none"),
        ("# Radiation: CuKb", None, "none"),
        ("# K-alpha2: 1.79285", None, "assumed_cu_default"),
        ("# Wavelength: 1.540593", None, "parsed"),
        (None, 1.540593, "explicit"),
    ],
)
def test_auto_stripping_skips_when_scan_does_not_support_default_doublet(
    tmp_path: Path, header: str | None, explicit_wavelength: float | None, wavelength_source: str
) -> None:
    scan = _write_synthetic_xy(tmp_path / "scan.xy", header_lines=[header] if header else None)
    cfg = ToolkitConfig(
        geometry=GeometryConfig(wavelength_angstrom=explicit_wavelength),
        detection=DetectionConfig(snr_threshold=4.5),
        verbose_gates=False,
    )

    res = run_pipeline(scan, config=cfg)

    assert res.geometry_result.wavelength_source == wavelength_source
    assert res.geometry_result.d_computed is (wavelength_source != "none")
    assert not res.strip_result.applied
    assert res.strip_result.warnings == ("KALPHA2_STATUS_UNKNOWN",)


def test_headerless_standard_wavelength_is_used_only_for_standard(tmp_path: Path) -> None:
    standard = _write_synthetic_xy(tmp_path / "standard.xy")
    sample = _write_synthetic_xy(tmp_path / "sample.xy", kalpha2_ratio=0.5)
    cfg = ToolkitConfig(
        calibration=CalibrationConfig(
            standard_path=str(standard),
            standard_spec=StandardSpec(
                name="Co standard",
                reference_two_theta_deg=(35.0, 52.0),
                wavelength_angstrom=1.78897,
            ),
        ),
        detection=DetectionConfig(snr_threshold=4.5),
        verbose_gates=False,
    )

    res = run_pipeline(sample, config=cfg)

    assert res.calibration_result.calibrated
    assert res.standard_registry.get("Q3_KALPHA2").status == "NOT_APPLICABLE"
    assert "KALPHA2_ASSUMED_CU_DOUBLET" in res.strip_result.warnings
    assert res.geometry_result.wavelength_source == "assumed_cu_default"
