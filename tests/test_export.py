"""Tests for Stage 4c / Module 6 diagnostics, CorrelationDiagnosisReport, AICc guard, and CSV export."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
from scipy.stats import chi2

from xrd_toolkit import (
    GateRegistry,
    MetadataConfig,
    ExportConfig,
    SCHEMA_VERSION,
    ToolkitConfig,
    build_correlation_diagnosis_report,
    build_peak_rows,
    check_aicc_comparability,
    compute_gated_group_gof,
    export_csv_tables_and_roundtrip_assert,
    run_diagnostics,
)
from xrd_toolkit.export import NONE_MARKER, PARAMETERS_COLUMNS, PEAKS_COLUMNS, assert_csv_roundtrip


_EXPECTED_SMOOTHED_ACTION = (
    "Re-export the raw unsmoothed scan with original counting statistics "
    "(or supply vendor smoothing_method and smoothing_params) before trusting "
    "p-values or dispersion claims."
)


def _make_fixtures(
    *,
    scan_processing_status: str = "unknown",
    diagnosis_cause: str = "LIKELY_MISSED_BASELINE_OR_HUMP",
    is_correlated: bool = True,
    sigma_validated: bool = False,
    gls_mode_used: str = "TAPERED_TOEPLITZ",
    q1_passed=None,
    q2_passed: bool = False,
):
    scan_data = SimpleNamespace(
        raw_sha256="f686d2b19027960054672ca597699dd80578947cca66b28392b8b2b65a1d4d18",
        metadata={"smoothing_method": None, "smoothing_params": None},
    )
    corr_diag = SimpleNamespace(
        rho1=0.1605,
        z_runs=0.7457,
        l_corr_steps=50,
        l_corr_deg=0.5,
        g_point=4.375,
        g_lag=2.400,
        g_bias_ratio=1.8228,
        is_correlated=is_correlated,
        diagnosis_cause=diagnosis_cause,
        evidence_summary="rho1=0.1605, z_runs=0.7457, L_corr=50 steps",
    )
    bg_result = SimpleNamespace(correlation=corr_diag)
    peak = SimpleNamespace(
        peak_index=0,
        group_id=1,
        two_theta_obs_deg=64.9506,
        sigma_two_theta=0.0006,
        sigma_two_theta_unscaled=0.0006,
        height=41335.7,
        sigma_height=120.5,
        sigma_height_unscaled=120.5,
        fwhm_deg=0.3265,
        sigma_fwhm=0.0012,
        sigma_fwhm_unscaled=0.0012,
        eta=0.72,
        sigma_eta=0.02,
        sigma_eta_unscaled=0.02,
        area=18234.56789012345,
        sigma_area=55.1234567890123,
        sigma_area_unscaled=55.1234567890123,
        bound_pegged_params=(),
        fit_uncertainty_regime="GLS_COVARIANCE_MODELED",
        gls_mode_used=gls_mode_used,
    )
    group = SimpleNamespace(
        group_id=1,
        n_valid_pts=255,
        n_params=6,
        chi2_red_whitened=0.897,
        gls_mode_used=gls_mode_used,
        fit_uncertainty_regime="GLS_COVARIANCE_MODELED",
        peaks=(peak,),
    )
    fit_result = SimpleNamespace(
        groups=(group,),
        peaks=(peak,),
        sigma_validated=sigma_validated,
    )
    geom_result = SimpleNamespace(
        wavelength_angstrom=1.54056,
        wavelength_source="user_configured",
        zero_shift_deg=None,
        sigma_zero_deg=None,
        goniometer_radius_mm=None,
        radius_source="unknown_skipped",
        peaks=(
            SimpleNamespace(
                peak_index=0,
                two_theta_corr_deg=64.9506,
                d_spacing_angstrom=1.43458,
                sigma_d_angstrom=0.0000123456789,
                sigma_d_unscaled_angstrom=0.0000123456789,
            ),
        ),
    )
    cal_result = SimpleNamespace(
        calibrated=False,
        standard_name=None,
        caglioti_U=None,
        caglioti_V=None,
        caglioti_W=None,
        caglioti_model=None,
        caglioti_subset_rule=None,
    )
    config = ToolkitConfig(
        metadata=MetadataConfig(scan_processing_status=scan_processing_status),
        verbose_gates=False,
    )
    reg = GateRegistry(verbose=False)
    reg.gate("Q1", "Noise dispersion consistency", 4.375, "requires raw scan", q1_passed, halt_on_fail=False)
    reg.gate("Q2", "Background flatness", "rho1=0.160", "|rho1|<0.031", q2_passed, halt_on_fail=False)
    return scan_data, bg_result, fit_result, geom_result, cal_result, config, reg


class TestCorrelationDiagnosisAndRemediation:
    @pytest.mark.parametrize(
        ("cause", "status"),
        [
            ("LIKELY_PRE_SMOOTHED_OR_REBINNED", "unknown"),
            ("INDETERMINATE", "unknown"),
            ("NONE_WHITE_NOISE", "smoothed"),
            ("NONE_WHITE_NOISE", "rebinned"),
        ],
    )
    def test_emits_exact_remediation_action_for_smoothing_or_indeterminate(
        self, cause: str, status: str
    ) -> None:
        _, bg, fit, _, _, cfg, reg = _make_fixtures(
            scan_processing_status=status,
            diagnosis_cause=cause,
        )
        report = build_correlation_diagnosis_report(bg, fit, cfg, reg)
        assert report.recommended_action == _EXPECTED_SMOOTHED_ACTION
        assert report.gls_mode_used == "TAPERED_TOEPLITZ"
        assert report.fit_uncertainty_regimes == ("GLS_COVARIANCE_MODELED",)

    def test_missed_baseline_action_and_mixed_gls_modes(self) -> None:
        _, bg, fit, _, _, cfg, reg = _make_fixtures(
            diagnosis_cause="LIKELY_MISSED_BASELINE_OR_HUMP",
            gls_mode_used="TAPERED_TOEPLITZ",
        )
        g2 = SimpleNamespace(
            group_id=2,
            n_valid_pts=400,
            n_params=6,
            chi2_red_whitened=1.05,
            gls_mode_used="AR1_PRECISION",
            fit_uncertainty_regime="GLS_COVARIANCE_MODELED",
            peaks=(),
        )
        fit.groups = (fit.groups[0], g2)
        report = build_correlation_diagnosis_report(bg, fit, cfg, reg)
        assert report.residuals_correlated is True
        assert report.gls_mode_used == "MIXED"
        assert "Inspect background mask" in report.recommended_action


class TestGatedPValuesAndAICcGuard:
    def test_p_value_suppressed_when_sigma_not_validated(self) -> None:
        scan, bg, fit, geom, cal, cfg, reg = _make_fixtures(sigma_validated=False)
        p_val, descriptive_only = compute_gated_group_gof(fit.groups[0], False)
        assert p_val is None
        assert descriptive_only is True
        assert compute_gated_group_gof(SimpleNamespace(), False) == (None, True)

        diag = run_diagnostics(scan, bg, None, fit, geom, cal, cfg, reg)
        assert diag.group_p_values == {1: None}
        assert "SIGMA_NOT_VALIDATED_P_VALUES_SUPPRESSED" in diag.warnings
        v3 = next(c for c in diag.validation_checks if c.check_id == "V3_GOF_PVALUE")
        assert v3.status == "NOT_APPLICABLE"

    def test_p_value_computed_when_sigma_validated(self) -> None:
        scan, bg, fit, geom, cal, cfg, reg = _make_fixtures(
            scan_processing_status="raw",
            diagnosis_cause="NONE_WHITE_NOISE",
            is_correlated=False,
            sigma_validated=True,
            q1_passed=True,
            q2_passed=True,
        )
        diag = run_diagnostics(scan, bg, None, fit, geom, cal, cfg, reg)
        p_val = diag.group_p_values[1]
        assert p_val is not None
        assert 0.0 <= p_val <= 1.0

    def test_check_aicc_comparability_flags_mismatches(self) -> None:
        base = {
            "n_pts": 500,
            "mask_hash": "abc123",
            "weight_mode": "poisson",
            "gls_mode_used": "AR1_PRECISION",
        }
        assert check_aicc_comparability(base, dict(base)).status == "PASS"

        for field_name, bad_val in (
            ("mask_hash", "def456"),
            ("weight_mode", "unweighted"),
            ("gls_mode_used", "TAPERED_TOEPLITZ"),
        ):
            other = dict(base)
            other[field_name] = bad_val
            res = check_aicc_comparability(base, other)
            assert res.status == "FAIL"
            assert "AICc_INCOMPARABLE" in res.detail
            assert field_name in res.diagnostics["mismatches"]

        incomplete = dict(base)
        del incomplete["mask_hash"]
        result = check_aicc_comparability(incomplete, incomplete)
        assert result.status == "FAIL"
        assert "mask_hash" in result.diagnostics["mismatches"]

    def test_gof_uses_fitter_dof_and_chi_square(self) -> None:
        group = SimpleNamespace(
            group_id=1,
            n_valid_pts=100,
            n_params=20,
            chi2_red_whitened=1.0,
            gof={"dof": 90, "chi2": 130.0},
        )
        p_value, descriptive_only = compute_gated_group_gof(group, True)
        assert descriptive_only is False
        assert p_value == pytest.approx(chi2.sf(130.0, 90))


class TestCSVExportRoundtrip:
    def test_export_and_roundtrip_assert_with_suppressed_p_value(self, tmp_path: Path) -> None:
        scan, bg, fit, geom, cal, cfg, reg = _make_fixtures(sigma_validated=False)
        diag = run_diagnostics(scan, bg, None, fit, geom, cal, cfg, reg)
        result = export_csv_tables_and_roundtrip_assert(
            tmp_path, scan, fit, geom, cal, diag, cfg, rel_tol=1e-12
        )

        assert result.roundtrip_verified is True
        assert result.schema_version == SCHEMA_VERSION
        assert result.n_peaks == 1
        assert result.peaks_csv.exists()
        assert result.parameters_csv.exists()

        with result.peaks_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            assert tuple(reader.fieldnames or ()) == PEAKS_COLUMNS
            rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["p_value"] == NONE_MARKER
        assert rows[0]["sigma_validated"] == "False"
        assert rows[0]["descriptive_only"] == "True"
        assert rows[0]["fit_uncertainty_regime"] == "GLS_COVARIANCE_MODELED"
        assert rows[0]["schema_version"] == SCHEMA_VERSION

        with result.parameters_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            assert tuple(reader.fieldnames or ()) == PARAMETERS_COLUMNS
            p_rows = list(reader)
        assert any(r["section"] == "correlation_diagnosis" and r["key"] == "recommended_action" for r in p_rows)
        assert any(r["section"] == "provenance" and r["key"] == "raw_sha256" for r in p_rows)

        # Verify tampering with a float beyond 1e-12 fails round-trip assertion.
        tampered = tmp_path / "tampered.csv"
        lines = result.peaks_csv.read_text(encoding="utf-8").splitlines()
        lines[1] = lines[1].replace("64.9506", "64.9507")
        tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with pytest.raises(AssertionError, match="Float mismatch"):
            assert_csv_roundtrip(
                tampered,
                PEAKS_COLUMNS,
                [{"peak_index": 0, "two_theta_obs_deg": 64.9506}],
                rel_tol=1e-12,
            )

    def test_exports_real_fitted_peak_angle_and_export_config_marker(self, tmp_path: Path) -> None:
        scan, bg, fit, geom, cal, cfg, reg = _make_fixtures(sigma_validated=False)
        diag = run_diagnostics(scan, bg, None, fit, geom, cal, cfg, reg)
        fit.peaks = (
            SimpleNamespace(
                peak_index=0,
                group_id=1,
                two_theta_deg=64.9506,
                fwhm_deg=0.3265,
                bound_pegged_params=(),
            ),
        )
        cfg.export = ExportConfig(none_marker="NULL", roundtrip_rel_tol=1e-9)

        rows = build_peak_rows(fit, geom, diag, cfg, scan_data=scan)
        assert rows[0]["two_theta_obs_deg"] == 64.9506

        result = export_csv_tables_and_roundtrip_assert(
            tmp_path, scan, fit, geom, cal, diag, cfg
        )
        with result.peaks_csv.open("r", encoding="utf-8", newline="") as fh:
            rows_on_disk = list(csv.DictReader(fh))
        assert rows_on_disk[0]["two_theta_obs_deg"] == "64.9506"
        assert rows_on_disk[0]["p_value"] == "NULL"