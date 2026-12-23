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
