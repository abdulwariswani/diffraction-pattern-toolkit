from __future__ import annotations

import csv
import json
from pathlib import Path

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
    import xrd_toolkit.cli as cli_mod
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
    from types import SimpleNamespace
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


def test_cli_micro_requires_phase_or_all_peaks_and_batch_fails_fast(tmp_path: Path) -> None:
    scan = tmp_path / "scan.xy"
    scan.write_text("30.0\t100\n31.0\t110\n", encoding="utf-8")

    # --micro without --phase/--all-peaks -> exit 3 before any analysis runs.
    assert main(["analyze", str(scan), "--micro", "--out", str(tmp_path / "o1")]) == 3
    # Mutually exclusive flags.
    assert main(["analyze", str(scan), "--micro", "--phase", "30.0", "--all-peaks",
                 "--out", str(tmp_path / "o2")]) == 3
    # Invalid --phase / --phase-tol values.
    assert main(["analyze", str(scan), "--micro", "--phase", "abc",
                 "--out", str(tmp_path / "o3")]) == 3
    assert main(["analyze", str(scan), "--micro", "--phase", "30.0", "--phase-tol", "0",
                 "--out", str(tmp_path / "o4")]) == 3

    # Batch validates up-front: fails fast even with a missing/corrupt project.
    proj = tmp_path / "proj"
    proj.mkdir()
    assert main(["batch", str(tmp_path), "--project", str(proj), "--micro",
                 "--out", str(tmp_path / "batch_out")]) == 3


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
