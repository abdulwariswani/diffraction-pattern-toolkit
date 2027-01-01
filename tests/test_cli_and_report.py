from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import xrd_toolkit.cli as cli_mod

from xrd_toolkit.cli import main
from xrd_toolkit.report import write_report


PEAK_COLUMNS = (
    "peak_index", "group_id", "two_theta_obs_deg", "two_theta_corr_deg",
    "sigma_two_theta", "sigma_d_angstrom", "d_spacing_angstrom", "height",
    "fwhm_deg", "eta", "area", "p_value", "sigma_validated",
    "descriptive_only", "bound_pegged_params", "fit_uncertainty_regime", "gls_mode_used",
)
PARAM_COLUMNS = ("section", "key", "value", "value_type", "schema_version")


def _write_results(path: Path, *, sample: str = "sample.xy", summary: bool = True,
                   validated: bool = False, calibrated: bool = False) -> None:
    path.mkdir(parents=True, exist_ok=True)
    with (path / "peaks_table.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PEAK_COLUMNS)
        writer.writeheader()
        writer.writerow({
            "peak_index": "0", "group_id": "1", "two_theta_obs_deg": "30.12345",
            "two_theta_corr_deg": "30.10000", "sigma_two_theta": "0.0002",
            "sigma_d_angstrom": "0.0001", "d_spacing_angstrom": "2.96",
            "height": "100", "fwhm_deg": "0.25", "eta": "0.4", "area": "25",
            "p_value": "0.02", "sigma_validated": str(validated),
            "descriptive_only": str(not validated), "bound_pegged_params": "",
            "fit_uncertainty_regime": "GLS", "gls_mode_used": "dense",
        })
    with (path / "parameters_table.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PARAM_COLUMNS)
        writer.writeheader()
        for section, key, value in (
            ("calibration", "calibrated", str(calibrated)),
            ("calibration", "standard_name", "LaB6"),
            ("calibration", "caglioti_model", "3_param_UVW"),
            ("geometry", "wavelength_angstrom", "1.54056"),
            ("geometry", "zero_shift_deg", "0.02"),
            ("geometry", "sigma_zero_deg", "0.001"),
            ("provenance", "raw_sha256", "abcdef"),
            ("gates", "Q2.status", "FAIL"),
            ("correlation_diagnosis", "diagnosis_cause", "rough background"),
            ("correlation_diagnosis", "recommended_action", "inspect baseline"),
        ):
            writer.writerow(dict(section=section, key=key, value=value,
                                 value_type="str", schema_version="1.1.0"))
    (path / "plots").mkdir(exist_ok=True)
    (path / "plots" / "combined.png").write_bytes(b"fake-png")
    if summary:
        (path / "summary.json").write_text(json.dumps({
            "sample_filename": sample, "generated_utc": "2026-12-23T00:00:00Z",
            "project_name": "test", "tube": "cu", "sigma_validated": validated,
            "gates": [{"id": "Q2", "status": "FAIL", "description": "flatness",
                       "observed": "fail", "criterion": "pass", "diagnostics": "test"}],
        }), encoding="utf-8")


def test_report_tier1_contains_peaks_and_combined(tmp_path: Path) -> None:
    _write_results(tmp_path, validated=True)
    report = write_report(tmp_path)
    text = report.read_text(encoding="utf-8")
    assert "Tier 1 — Results (1 peaks)" in text
    assert "30.1235" in text
    assert "data:image/png;base64," in text
    assert "Tier 2 — Diagnostics" in text


def test_report_tier2_collapsed_by_default_and_unfolded_with_flag(tmp_path: Path) -> None:
    _write_results(tmp_path)
    folded = write_report(tmp_path).read_text(encoding="utf-8")
    assert '<details class="tier-fold">' in folded
    unfolded = write_report(tmp_path, unfold_diagnostics=True).read_text(encoding="utf-8")
    assert '<details class="tier-fold" open>' in unfolded


def test_report_sigma_suppressed_and_escapes_html_special_chars(tmp_path: Path) -> None:
    _write_results(tmp_path, sample='<scan & "sample">.xy', validated=False)
    text = write_report(tmp_path).read_text(encoding="utf-8")
    assert "σ suppressed" in text
    assert "&lt;scan &amp; &quot;sample&quot;&gt;.xy" in text
    assert "Formal goodness-of-fit p-values are suppressed" in text


def test_report_reads_disk_only_and_without_summary_json(tmp_path: Path) -> None:
    _write_results(tmp_path, summary=False)
    report = write_report(tmp_path, res=object())
    text = report.read_text(encoding="utf-8")
    assert "sample" in text
    assert "Tier 1 — Results" in text


def test_cli_inspect_prints_qc_and_missing_project_has_calibration_exit_code(tmp_path: Path, capsys) -> None:
    scan = tmp_path / "scan.xy"
    scan.write_text("\n".join(f"{i * .1:.2f}\t{100 + i}" for i in range(20)) + "\n", encoding="utf-8")
    assert main(["inspect", str(scan)]) == 0
    output = capsys.readouterr().out
    assert "Range:" in output and "N_pts=20" in output
    assert main(["analyze", str(scan), "--project", str(tmp_path / "missing"), "--out", str(tmp_path / "out")]) == 4


def test_compare_skips_k_sigma_when_unvalidated_and_warns_mixed_calibration(tmp_path: Path, capsys) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _write_results(a, validated=False, calibrated=True)
    _write_results(b, validated=True, calibrated=False)
    assert main(["compare", str(a), str(b)]) == 0
    output = capsys.readouterr().out
    assert "Mixed calibration status" in output
    assert "RAW_DIFF_ONLY" in output
    assert "k·σ test skipped" in output


def test_cli_inspect_and_batch_include_miniflex_ras_and_asc(tmp_path: Path, capsys, monkeypatch) -> None:
    from tests.test_ingestion import TestRigakuMiniFlexIngestion

    scan_dir = tmp_path / "scans"
    scan_dir.mkdir()
    ras_path = scan_dir / "sample_a.ras"
    asc_path = scan_dir / "sample_b.asc"
    ras_path.write_bytes(TestRigakuMiniFlexIngestion._build_miniflex_ras_bytes())
    asc_path.write_text(TestRigakuMiniFlexIngestion._build_miniflex_asc_text(), encoding="utf-8")

    assert main(["inspect", str(ras_path)]) == 0
    out_ras = capsys.readouterr().out
    assert "N_pts=21" in out_ras and "units=counts" in out_ras

    assert main(["inspect", str(asc_path)]) == 0
    out_asc = capsys.readouterr().out
    assert "N_pts=21" in out_asc and "units=counts" in out_asc

    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    (proj_dir / "config.json").write_text('{"schema_version":"2","instrument":{"tube":"cu","lambda_kalpha1_A":1.54056,"lambda_kalpha2_A":1.54439,"default_wavelength_A":1.54056}}', encoding="utf-8")
    (proj_dir / "calibration.json").write_text('{"schema_version":"1","calibrated":false,"caglioti_model":"NONE","wavelength_angstrom":1.54056,"matched_peaks":[]}', encoding="utf-8")

    seen: list[str] = []
    def _fake_run_analyze(scan: Path, out: Path, **kwargs) -> int:
        seen.append(scan.name)
        return 0

    monkeypatch.setattr(cli_mod, "_run_analyze", _fake_run_analyze)
    assert main(["batch", str(scan_dir), "--project", str(proj_dir), "--out", str(tmp_path / "batch_out")]) == 0
    assert seen == ["sample_a.ras", "sample_b.asc"]


def test_summary_records_assumed_cu_wavelength_source(tmp_path: Path) -> None:
    from xrd_toolkit.cli import _summary

    dummy_res = SimpleNamespace(
        scan_data=SimpleNamespace(raw_sha256="abc", metadata={"scan_processing_status": "unknown"}),
        geometry_result=SimpleNamespace(wavelength_angstrom=1.540593, wavelength_source="assumed_cu_default"),
        fit_result=SimpleNamespace(sigma_validated=False, peaks=()),
        registry=SimpleNamespace(to_dicts=lambda: []),
        standard_registry=None,
    )
    summary = _summary(
        dummy_res,
        tmp_path / "bare.xy",
        None,
        None,
        {"mode": "none"},
        None,
    )
    assert summary["wavelength_source"] == "assumed_cu_default"
    assert summary["wavelength_assumed"] is True


def test_cli_micro_requires_phase_or_all_peaks_and_batch_fails_fast(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    scan = tmp_path / "scan.xy"
    scan.write_text("30.0\t100\n31.0\t110\n", encoding="utf-8")

    def fail_if_analysis_starts(*args, **kwargs):
        pytest.fail("Phase options must be validated before analysis starts")

    monkeypatch.setattr(cli_mod, "_run_analyze", fail_if_analysis_starts)
    cases = [
        ([], "--micro requires --phase <2theta_deg,...> or --all-peaks."),
        (["--phase", "30.0", "--all-peaks"], "Cannot pass both --phase and --all-peaks."),
        (["--phase", "abc"], "Invalid --phase angle 'abc': expected a finite float"),
        (["--phase", "30.0", "--phase-tol", "0"], "--phase-tol must be finite and positive"),
    ]
    for flags, error in cases:
        assert main(["analyze", str(scan), "--micro", *flags, "--out", str(tmp_path / "out")]) == 3
        assert f"ERROR: {error}" in capsys.readouterr().err

    # Batch validates up-front: fails fast even with a missing/corrupt project.
    proj = tmp_path / "proj"
    proj.mkdir()
    assert main(["batch", str(tmp_path), "--project", str(proj), "--micro",
                 "--out", str(tmp_path / "batch_out")]) == 3


@pytest.mark.parametrize(
    ("zero_shift", "target", "outside"),
    [(0.1, 19.95, False), (0.1, 59.95, True), (None, 19.95, True)],
)
def test_cli_phase_warning_uses_corrected_scan_bounds(
    tmp_path: Path, monkeypatch, zero_shift, target, outside
) -> None:
    import matplotlib.pyplot as plt

    scan = tmp_path / "scan.xy"
    scan.touch()
    out = tmp_path / "out"
    result = SimpleNamespace(
        preproc_result=SimpleNamespace(x_smp=np.linspace(20.0, 60.0, 21)),
        fit_result=SimpleNamespace(peaks=(), sigma_validated=False),
        geometry_result=SimpleNamespace(
            peaks=(), zero_shift_deg=zero_shift, wavelength_angstrom=1.54,
            wavelength_source="test",
        ),
        calibration_result=SimpleNamespace(calibrated=True, caglioti_model="3_param_UVW"),
        scan_data=SimpleNamespace(raw_sha256="abc", metadata={}),
        registry=SimpleNamespace(to_dicts=lambda: []),
        standard_registry=None,
    )
    monkeypatch.setattr(cli_mod, "run_xrd_analysis", lambda *args, **kwargs: result)
    monkeypatch.setattr(cli_mod, "plot_all", lambda result, dest: dest.mkdir())
    monkeypatch.setattr(cli_mod, "plot_combined", lambda result: plt.figure())
    monkeypatch.setattr(cli_mod, "write_report", lambda *args, **kwargs: None)

    assert main(["analyze", str(scan), "--micro", "--phase", str(target), "--out", str(out)]) == 0
    micro = json.loads((out / "summary.json").read_text(encoding="utf-8"))["microstructure"]
    assert micro["computed"] is True
    assert ("PHASE_TARGETS_OUTSIDE_SCAN_RANGE" in micro["warnings"]) == outside


@pytest.mark.parametrize("computed", [False, True])
def test_report_distinguishes_skipped_phase_matching_from_zero_counts(
    tmp_path: Path, computed: bool
) -> None:
    _write_results(tmp_path)
    summary_path = tmp_path / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["microstructure"] = {
        "computed": computed, "phase_targets_deg": [19.95], "phase_tol_deg": 0.25,
        "n_phase_matched": 0, "n_phase_excluded": 0,
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    text = write_report(tmp_path).read_text(encoding="utf-8")
    assert "Phase targets (2θ°):</strong> 19.950 (±0.25°)" in text
    assert ("Phase matching not evaluated" in text) == (not computed)
    assert ("Matched:</strong> 0" in text) == computed
    assert ("Excluded:</strong> 0" in text) == computed


def test_cli_analyze_no_kbeta_filtered_uses_cu_default_without_tube_or_project(
    tmp_path: Path, monkeypatch
) -> None:
    import math
    from xrd_toolkit.constants import CU_KALPHA1_WAVELENGTH_ANGSTROM, CU_KBETA1_WAVELENGTH_ANGSTROM

    rng = np.random.default_rng(7)
    x = np.arange(20.0, 75.0, 0.02)
    y_mean = np.full_like(x, 100.0) + 1500.0 * np.exp(-4.0 * math.log(2.0) * ((x - 45.0) / 0.25) ** 2)
    y = rng.poisson(y_mean)
    scan_path = tmp_path / "bare_cu.xy"
    scan_path.write_text(
        "\n".join(["# Intensity units: counts", *(f"{t:.4f}\t{v}" for t, v in zip(x, y))]) + "\n",
        encoding="utf-8",
    )

    captured: list[Any] = []
    real_run = cli_mod.run_xrd_analysis

    def _spy_run(path, *, config=None, output_dir=None, calibration_result=None):
        res = real_run(path, config=config, output_dir=output_dir, calibration_result=calibration_result)
        captured.append(res)
        return res

    monkeypatch.setattr(cli_mod, "run_xrd_analysis", _spy_run)
    assert main(["analyze", str(scan_path), "--no-kbeta-filtered", "--out", str(tmp_path / "out")]) == 0
    mask_info = captured[-1].bg_result.diagnostics["mask"]
    assert mask_info["kbeta_masking_applied"] is True
    assert mask_info["lambda_primary_A"] == pytest.approx(CU_KALPHA1_WAVELENGTH_ANGSTROM)
    assert mask_info["kbeta_wavelength_A"] == pytest.approx(CU_KBETA1_WAVELENGTH_ANGSTROM)


def test_cli_phase_without_micro_warns_and_report_displays_phase_metadata(
    tmp_path: Path, capsys
) -> None:
    scan = tmp_path / "scan.xy"
    scan.write_text("30.0\t100\n31.0\t110\n", encoding="utf-8")
    main(["analyze", str(scan), "--phase", "30.0", "--out", str(tmp_path / "out")])
    assert "--phase has no effect without --micro" in capsys.readouterr().err

    results = tmp_path / "results"
    _write_results(results)
    (results / "microstructure.csv").write_text(
        "peak_id,two_theta_corr_deg,FWHM_obs_deg,FWHM_inst_deg,beta_sample_deg,D_scherrer_nm\n"
        "0,30.1000,0.30,0.10,0.0200,12.5\n"
        "1,44.7000,0.30,0.10,0.0200,\n",
        encoding="utf-8",
    )
    summary_path = results / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["microstructure"] = {
        "computed": True, "k_scherrer": 0.9, "all_peaks": False,
        "phase_targets_deg": [30.1, 44.7], "phase_tol_deg": 0.25,
        "n_phase_matched": 1, "n_phase_excluded": 1,
        "unmatched_targets_deg": [99.9],
        "n_peaks_total": 2, "n_broadened_peaks": 1, "wh_computed": False,
        "wh_d_nm": None, "wh_microstrain": None, "wh_intercept": None,
        "wh_r_squared": None, "warnings": ["PHASE_TARGET_NOT_FOUND"],
        "peaks": [
            {"peak_id": 0, "two_theta_corr_deg": 30.1, "in_phase": True,
             "phase_target_deg": 30.1, "phase_residual_deg": 0.0,
             "excluded_from_wh": False},
            {"peak_id": 1, "two_theta_corr_deg": 44.7, "in_phase": False,
             "phase_target_deg": None, "phase_residual_deg": None,
             "excluded_from_wh": True},
        ],
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    text = write_report(results).read_text(encoding="utf-8")
    assert "Phase targets (2θ°):" in text
    assert "30.100, 44.700" in text
    assert "Matched:</strong> 1" in text
    assert "Excluded:</strong> 1" in text
    assert "Unmatched targets (2θ°): 99.900" in text

    # --all-peaks mode renders the alternate label instead.
    summary["microstructure"]["phase_targets_deg"] = None
    summary["microstructure"]["all_peaks"] = True
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    text = write_report(results).read_text(encoding="utf-8")
    assert "all peaks (--all-peaks)" in text


def test_cli_and_project_wire_kbeta_wavelength_for_masking(tmp_path: Path, monkeypatch) -> None:
    import math
    from xrd_toolkit.constants import LAB6_SRM_660C_A_ANGSTROM, TUBE_WAVELENGTHS_ANGSTROM
    from xrd_toolkit.project import ProjectConfig

    cu_ka1, cu_ka2, cu_kb1 = TUBE_WAVELENGTHS_ANGSTROM["cu"]
    # 1. ProjectConfig roundtrips explicit kbeta_wavelength_A and falls back for legacy configs.
    proj_cfg = ProjectConfig(
        tube="cu", lambda_kalpha1_A=cu_ka1, lambda_kalpha2_A=cu_ka2,
        default_wavelength_A=cu_ka1, kbeta_filtered=False, kbeta_wavelength_A=cu_kb1,
    )
    rehydrated = ProjectConfig.from_dict(proj_cfg.to_dict())
    assert rehydrated == proj_cfg
    assert rehydrated.to_toolkit_config().background.kbeta_wavelength_A == pytest.approx(cu_kb1)

    legacy_proj = ProjectConfig.from_dict({
        "instrument": {
            "tube": "cu", "lambda_kalpha1_A": cu_ka1,
            "lambda_kalpha2_A": cu_ka2, "kbeta_filtered": False,
        }
    })
    assert legacy_proj.to_toolkit_config().background.kbeta_wavelength_A == pytest.approx(cu_kb1)

    # 2. init --no-kbeta-filtered -> analyze --project applies Kbeta masking end-to-end.
    x = np.arange(20.0, 75.0, 0.02)
    std_y = np.full_like(x, 100.0)
    for n in (1, 2, 3, 4, 5, 6):
        d = LAB6_SRM_660C_A_ANGSTROM / math.sqrt(n)
        c1 = math.degrees(2.0 * math.asin(cu_ka1 / (2.0 * d)))
        std_y += 2000.0 * np.exp(-4.0 * math.log(2.0) * ((x - c1) / 0.12) ** 2)
    rng = np.random.default_rng(0)
    std_y = rng.poisson(std_y).astype(float)
    std_path = tmp_path / "std.xy"
    std_path.write_text(
        "\n".join(["# Intensity units: counts", *(f"{t:.4f}\t{v:.3f}" for t, v in zip(x, std_y))]) + "\n",
        encoding="utf-8",
    )

    sample_y = np.full_like(x, 100.0) + 1500.0 * np.exp(-4.0 * math.log(2.0) * ((x - 45.0) / 0.25) ** 2)
    sample_y = rng.poisson(sample_y).astype(float)
    sample_path = tmp_path / "sample.xy"
    sample_path.write_text(
        "\n".join(["# Intensity units: counts", *(f"{t:.4f}\t{v:.3f}" for t, v in zip(x, sample_y))]) + "\n",
        encoding="utf-8",
    )

    proj_dir = tmp_path / "proj"
    assert main(["init", str(proj_dir), "--standard", str(std_path), "--spec", "lab6", "--no-kbeta-filtered"]) == 0
    saved_cfg = json.loads((proj_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["instrument"]["kbeta_filtered"] is False
    assert saved_cfg["instrument"]["kbeta_wavelength_A"] == pytest.approx(cu_kb1)

    captured: list[Any] = []
    real_run = cli_mod.run_xrd_analysis

    def _spy_run(scan_path, *, config=None, output_dir=None, calibration_result=None):
        res = real_run(scan_path, config=config, output_dir=output_dir, calibration_result=calibration_result)
        captured.append((config, res))
        return res

    monkeypatch.setattr(cli_mod, "run_xrd_analysis", _spy_run)
    assert main(["analyze", str(sample_path), "--project", str(proj_dir), "--out", str(tmp_path / "out_proj")]) == 0
    cfg_proj, res_proj = captured[-1]
    assert cfg_proj.background.kbeta_wavelength_A == pytest.approx(cu_kb1)
    assert res_proj.bg_result.diagnostics["mask"]["kbeta_masking_applied"] is True
    assert any(40.0 < pos < 41.0 for pos in res_proj.bg_result.diagnostics["mask"]["kbeta_positions"])

    # 3. analyze --tube cu --no-kbeta-filtered (no --project) populates Kbeta and masks it.
    assert main(["analyze", str(sample_path), "--tube", "cu", "--no-kbeta-filtered", "--out", str(tmp_path / "out_tube")]) == 0
    cfg_tube, res_tube = captured[-1]
    assert cfg_tube.background.kbeta_filtered is False
    assert cfg_tube.background.lambda_primary_A == pytest.approx(cu_ka1)
    assert cfg_tube.background.kbeta_wavelength_A == pytest.approx(cu_kb1)
    assert res_tube.bg_result.diagnostics["mask"]["kbeta_masking_applied"] is True

    # 4. batch --tube cu --kbeta-filtered / --no-kbeta-filtered wires tube Kbeta and override flag.
    scan_dir = tmp_path / "batch_scans"
    scan_dir.mkdir()
    (scan_dir / "s1.xy").write_text(sample_path.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["batch", str(scan_dir), "--project", str(proj_dir), "--tube", "cu", "--kbeta-filtered", "--out", str(tmp_path / "out_batch_off")]) == 0
    cfg_batch_off, res_batch_off = captured[-1]
    assert cfg_batch_off.background.kbeta_filtered is True
    assert cfg_batch_off.background.kbeta_wavelength_A == pytest.approx(cu_kb1)
    assert res_batch_off.bg_result.diagnostics["mask"]["kbeta_masking_applied"] is False

    assert main(["batch", str(scan_dir), "--project", str(proj_dir), "--tube", "cu", "--no-kbeta-filtered", "--out", str(tmp_path / "out_batch_on")]) == 0
    cfg_batch_on, res_batch_on = captured[-1]
    assert cfg_batch_on.background.kbeta_filtered is False
    assert cfg_batch_on.background.kbeta_wavelength_A == pytest.approx(cu_kb1)
    assert res_batch_on.bg_result.diagnostics["mask"]["kbeta_masking_applied"] is True
