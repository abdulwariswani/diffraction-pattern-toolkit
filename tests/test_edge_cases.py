"""Edge-case tests for the end-to-end XRD pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from xrd_toolkit import (
    BackgroundConfig,
    DetectionConfig,
    GeometryConfig,
    PreprocessingConfig,
    RadiationConfig,
    ToolkitConfig,
    run_pipeline,
    verify_raw_integrity,
)


def test_short_scan_falls_back_to_snip_and_exports_cleanly(tmp_path: Path) -> None:
    x = np.linspace(20.0, 28.0, 40)
    y = np.full(40, 100.0)
    scan_path = tmp_path / "short.xy"
    scan_path.write_text(
        "\n".join(f"{xi:.4f}\t{yi:.2f}" for xi, yi in zip(x, y)) + "\n",
        encoding="utf-8",
    )
    cfg = ToolkitConfig(
        background=BackgroundConfig(snip_bias_trials=2),
        detection=DetectionConfig(snr_threshold=4.0),
        verbose_gates=False,
    )
    res = run_pipeline(scan_path, config=cfg, output_dir=tmp_path / "out")

    assert res.bg_result.selected_method == "snip"
    assert res.bg_result.selected_order is None
    assert res.detection_result.n_peaks == 0
    assert res.fit_result.peaks == ()
    assert res.export_result is not None and res.export_result.roundtrip_verified is True
    assert res.export_result.n_peaks == 0


def test_zero_peak_blank_scan_pipeline_handles_v3_and_q5_cleanly(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    x = np.linspace(20.0, 60.0, 500)
    y = np.maximum(rng.normal(120.0, np.sqrt(120.0), size=len(x)), 0.0)
    scan_path = tmp_path / "blank.xy"
    lines = ["# Scan: raw", "# Intensity units: counts"] + [
        f"{xi:.4f}\t{yi:.3f}" for xi, yi in zip(x, y)
    ]
    scan_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = ToolkitConfig(
        background=BackgroundConfig(snip_bias_trials=4),
        detection=DetectionConfig(snr_threshold=5.0),
        verbose_gates=False,
    )
    res = run_pipeline(scan_path, config=cfg, output_dir=tmp_path / "out")

    assert res.detection_result.n_peaks == 0
    assert "NO_PEAKS_DETECTED" in res.detection_result.warnings
    assert res.registry.get("Q5_FITTING").status == "NOT_APPLICABLE"
    v3 = next(
        c for c in res.diagnostics_result.validation_checks if c.check_id == "V3_GOF_PVALUE"
    )
    assert v3.status == "NOT_APPLICABLE"
    assert res.export_result is not None and res.export_result.roundtrip_verified is True


def test_non_uniform_step_scan_disables_sg_and_skips_kalpha2(tmp_path: Path) -> None:
    rng = np.random.default_rng(88)
    dx = np.full(599, 0.04)
    dx[200:300] *= 1.8
    x = np.concatenate([[20.0], 20.0 + np.cumsum(dx)])
    peak = 800.0 * np.exp(-0.5 * ((x - 36.0) / 0.15) ** 2)
    y = np.maximum(rng.normal(100.0 + peak, np.sqrt(100.0 + peak)), 0.0)

    scan_path = tmp_path / "nonuniform.xy"
    lines = ["# Scan: raw", "# Intensity units: counts"] + [
        f"{xi:.5f}\t{yi:.3f}" for xi, yi in zip(x, y)
    ]
    scan_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = ToolkitConfig(
        background=BackgroundConfig(snip_bias_trials=4),
        radiation=RadiationConfig(kalpha2_mode="strip"),
        detection=DetectionConfig(snr_threshold=4.0),
        verbose_gates=False,
    )
    res = run_pipeline(scan_path, config=cfg)

    assert res.bg_result.diagnostics["step_uniform"] is False
    assert res.bg_result.diagnostics["first_pass"]["sg_applied"] is False
    assert res.strip_result.applied is False
    assert "KALPHA2_SKIPPED_NON_UNIFORM_STEP" in res.strip_result.warnings
    assert res.registry.get("Q3_KALPHA2").status == "NOT_APPLICABLE"
    assert res.detection_result.sg_window_used is None
    assert "BLOCKED_NON_UNIFORM_STEP" in res.detection_result.warnings


def test_fragmented_mask_scan_completes_without_acf_crash(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    x = np.arange(20.0, 40.0, 0.02)
    signal = np.full_like(x, 100.0)
    for center in np.arange(22.0, 38.0, 0.8):
        signal += 600.0 * np.exp(-0.5 * ((x - center) / 0.12) ** 2)
    y = np.maximum(rng.normal(signal, np.sqrt(signal)), 0.0)

    scan_path = tmp_path / "fragmented.xy"
    lines = ["# Scan: raw", "# Intensity units: counts"] + [
        f"{xi:.4f}\t{yi:.3f}" for xi, yi in zip(x, y)
    ]
    scan_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = ToolkitConfig(
        background=BackgroundConfig(snip_bias_trials=4),
        detection=DetectionConfig(snr_threshold=4.5),
        verbose_gates=False,
    )
    res = run_pipeline(scan_path, config=cfg, output_dir=tmp_path / "out")

    assert res.detection_result.n_peaks >= 5
    assert res.export_result is not None and res.export_result.roundtrip_verified is True


def test_unknown_metadata_never_assumes_wavelength_or_raw_status(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    x = np.arange(25.0, 55.0, 0.02)
    peak = 700.0 * np.exp(-0.5 * ((x - 40.0) / 0.12) ** 2)
    y = np.maximum(rng.normal(80.0 + peak, np.sqrt(80.0 + peak)), 0.0)

    scan_path = tmp_path / "bare.xy"
    scan_path.write_text(
        "\n".join(f"{xi:.4f} {yi:.3f}" for xi, yi in zip(x, y)) + "\n",
        encoding="utf-8",
    )

    cfg = ToolkitConfig(
        background=BackgroundConfig(snip_bias_trials=4),
        detection=DetectionConfig(snr_threshold=4.5),
        default_tube=None,
        verbose_gates=False,
    )
    res = run_pipeline(scan_path, config=cfg)

    assert res.geometry_result.d_computed is False
    assert res.geometry_result.wavelength_angstrom is None
    assert "WAVELENGTH_MISSING_D_SKIPPED" in res.geometry_result.warnings
    assert res.fit_result.sigma_validated is False
    assert all(p is None for p in res.diagnostics_result.group_p_values.values())
    assert "SIGMA_NOT_VALIDATED_P_VALUES_SUPPRESSED" in res.diagnostics_result.warnings


def test_roi_and_cps_to_counts_conversion_preserves_raw_integrity(tmp_path: Path) -> None:
    rng = np.random.default_rng(456)
    x = np.arange(20.0, 60.0, 0.02)
    counts = 100.0 + 900.0 * np.exp(-0.5 * ((x - 40.0) / 0.14) ** 2)
    y_counts = np.maximum(rng.normal(counts, 0.9 * np.sqrt(counts)), 0.0)
    y_cps = y_counts / 0.5

    scan_path = tmp_path / "cps.asc"
    lines = [
        "# Scan: raw",
        "# Intensity units: cps",
        "# Time per step: 0.5 s",
    ] + [f"{xi:.4f}\t{yi:.17g}" for xi, yi in zip(x, y_cps)]
    scan_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = ToolkitConfig(
        preprocessing=PreprocessingConfig(
            sample_roi_deg=(30.0, 50.0),
            target_intensity_units="counts",
        ),
        background=BackgroundConfig(snip_bias_trials=4),
        detection=DetectionConfig(snr_threshold=4.5),
        verbose_gates=False,
    )
    res = run_pipeline(scan_path, config=cfg)

    assert res.preproc_result.roi_applied is True
    assert res.preproc_result.unit_conversion_applied is True
    assert res.preproc_result.intensity_units == "counts"
    assert res.scan_data.metadata["intensity_units"] == "cps"
    assert res.provenance["intensity_units"].value == "cps"
    assert res.bg_result.diagnostics["intensity_floor"] < 1.0
    assert "NON_COUNT_INTENSITY_SCALE_DETECTED" not in res.bg_result.diagnostics["warnings"]
    assert res.scan_data.raw_x.shape == x.shape
    np.testing.assert_allclose(res.scan_data.raw_y, y_cps)
    verify_raw_integrity(res.scan_data)
