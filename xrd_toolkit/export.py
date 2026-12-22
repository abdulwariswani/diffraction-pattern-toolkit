"""Stage 4c / Module 6b: Schema-versioned CSV export with round-trip integrity assertions."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple, Union

from .config import SCHEMA_VERSION
from .diagnostics import DiagnosticsResult, _get_scan_processing_status, _get_schema_version

NONE_MARKER = ""

PEAKS_COLUMNS: Tuple[str, ...] = (
    "peak_index",
    "group_id",
    "two_theta_obs_deg",
    "two_theta_corr_deg",
    "sigma_two_theta",
    "sigma_two_theta_unscaled",
    "d_spacing_angstrom",
    "sigma_d_angstrom",
    "sigma_d_unscaled_angstrom",
    "height",
    "sigma_height",
    "sigma_height_unscaled",
    "fwhm_deg",
    "sigma_fwhm",
    "sigma_fwhm_unscaled",
    "eta",
    "sigma_eta",
    "sigma_eta_unscaled",
    "area",
    "sigma_area",
    "sigma_area_unscaled",
    "bound_pegged_params",
    "fit_uncertainty_regime",
    "gls_mode_used",
    "sigma_validated",
    "descriptive_only",
    "p_value",
    "scan_processing_status",
    "smoothing_method",
    "schema_version",
)

PARAMETERS_COLUMNS: Tuple[str, ...] = (
    "section",
    "key",
    "value",
    "value_type",
    "schema_version",
)


@dataclass(frozen=True)
class ExportResult:
    """Paths and verification status returned by CSV export."""

    peaks_csv: Path
    parameters_csv: Path
    roundtrip_verified: bool
    schema_version: str
    n_peaks: int
    n_parameters: int


def _serialize_cell(val: Any, none_marker: str = NONE_MARKER) -> str:
    if val is None:
        return none_marker
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, float):
        return repr(float(val))
    if isinstance(val, (tuple, list)):
        return ";".join(str(x) for x in val)
    return str(val)


def _infer_value_type(val: Any) -> str:
    if val is None:
        return "none"
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, (tuple, list)):
        return "list"
    return "str"


def _get_smoothing_method(scan_data: Any, config: Any) -> Any:
    meta = getattr(config, "metadata", None)
    if meta is not None and getattr(meta, "smoothing_method", None) is not None:
        return meta.smoothing_method
    if hasattr(config, "smoothing_method") and config.smoothing_method is not None:
        return config.smoothing_method
    scan_meta = getattr(scan_data, "metadata", None)
    if isinstance(scan_meta, Mapping):
        return scan_meta.get("smoothing_method")
    return None


def _get_smoothing_params(scan_data: Any, config: Any) -> Any:
    meta = getattr(config, "metadata", None)
    if meta is not None and getattr(meta, "smoothing_params", None) is not None:
        return meta.smoothing_params
    if hasattr(config, "smoothing_params") and config.smoothing_params is not None:
        return config.smoothing_params
    scan_meta = getattr(scan_data, "metadata", None)
    if isinstance(scan_meta, Mapping):
        return scan_meta.get("smoothing_params")
    return None


def _extract_peaks(fit_result: Any) -> list[Any]:
    peaks = getattr(fit_result, "peaks", None)
    if peaks is not None:
        return list(peaks)
    collected: list[Any] = []
    for g in getattr(fit_result, "groups", ()) or ():
        for p in getattr(g, "peaks", ()) or ():
            collected.append(p)
    return collected


def _build_group_lookup(fit_result: Any) -> dict[int, Any]:
    return {
        int(getattr(g, "group_id")): g
        for g in (getattr(fit_result, "groups", ()) or ())
        if hasattr(g, "group_id")
    }


def _build_geometry_lookup(geom_result: Any) -> dict[int, Any]:
    if geom_result is None:
        return {}
    geom_peaks = getattr(geom_result, "peaks", None)
    if geom_peaks is None:
        return {}
    return {
        int(getattr(gp, "peak_index", idx)): gp
        for idx, gp in enumerate(geom_peaks)
    }


def build_peak_rows(
    fit_result: Any,
    geom_result: Any,
    diag_result: DiagnosticsResult,
    config: Any,
    *,
    scan_data: Any = None,
) -> list[dict[str, Any]]:
    """Build typed in-memory row dicts matching ``PEAKS_COLUMNS``."""
    schema_version = diag_result.schema_version or _get_schema_version(config)
    status = _get_scan_processing_status(config)
    smoothing_method = _get_smoothing_method(scan_data, config)
    group_map = _build_group_lookup(fit_result)
    geom_map = _build_geometry_lookup(geom_result)
    sigma_validated = bool(diag_result.sigma_validated)
    descriptive_only = not sigma_validated

    rows: list[dict[str, Any]] = []
    for idx, peak in enumerate(_extract_peaks(fit_result)):
        peak_index = int(getattr(peak, "peak_index", idx))
        group_id = int(getattr(peak, "group_id", -1))
        group = group_map.get(group_id)
        geom = geom_map.get(peak_index)

        p_value: Any = None
        if sigma_validated:
            p_value = diag_result.group_p_values.get(group_id)

        pegged = getattr(peak, "bound_pegged_params", getattr(peak, "pegged", ()))
        if isinstance(pegged, str):
            pegged_val: Any = tuple(x for x in pegged.split(";") if x)
        else:
            pegged_val = tuple(str(x) for x in (pegged or ()))

        row: dict[str, Any] = {
            "peak_index": peak_index,
            "group_id": group_id,
            "two_theta_obs_deg": getattr(
                peak,
                "two_theta_obs_deg",
                getattr(peak, "two_theta_deg", getattr(peak, "center", None)),
            ),
            "two_theta_corr_deg": getattr(
                geom,
                "two_theta_corr_deg",
                getattr(peak, "two_theta_corr_deg", None),
            ),
            "sigma_two_theta": getattr(peak, "sigma_two_theta", None),
            "sigma_two_theta_unscaled": getattr(peak, "sigma_two_theta_unscaled", None),
            "d_spacing_angstrom": getattr(
                geom,
                "d_spacing_angstrom",
                getattr(peak, "d_spacing_angstrom", None),
            ),
            "sigma_d_angstrom": getattr(
                geom, "sigma_d_angstrom", getattr(peak, "sigma_d_angstrom", None)
            ),
            "sigma_d_unscaled_angstrom": getattr(
                geom,
                "sigma_d_unscaled_angstrom",
                getattr(peak, "sigma_d_unscaled_angstrom", None),
            ),
            "height": getattr(peak, "height", None),
            "sigma_height": getattr(peak, "sigma_height", None),
            "sigma_height_unscaled": getattr(peak, "sigma_height_unscaled", None),
            "fwhm_deg": getattr(peak, "fwhm_deg", getattr(peak, "fwhm", None)),
            "sigma_fwhm": getattr(peak, "sigma_fwhm", None),
            "sigma_fwhm_unscaled": getattr(peak, "sigma_fwhm_unscaled", None),
            "eta": getattr(peak, "eta", None),
            "sigma_eta": getattr(peak, "sigma_eta", None),
            "sigma_eta_unscaled": getattr(peak, "sigma_eta_unscaled", None),
            "area": getattr(peak, "area", None),
            "sigma_area": getattr(peak, "sigma_area", None),
            "sigma_area_unscaled": getattr(peak, "sigma_area_unscaled", None),
            "bound_pegged_params": pegged_val,
            "fit_uncertainty_regime": getattr(
                peak,
                "fit_uncertainty_regime",
                getattr(group, "fit_uncertainty_regime", None),
            ),
            "gls_mode_used": getattr(
                peak,
                "gls_mode_used",
                getattr(group, "gls_mode_used", "NONE"),
            ),
            "sigma_validated": sigma_validated,
            "descriptive_only": descriptive_only,
            "p_value": p_value,
            "scan_processing_status": status,
            "smoothing_method": smoothing_method,
            "schema_version": schema_version,
        }
        rows.append(row)

    return rows


def build_parameter_rows(
    scan_data: Any,
    geom_result: Any,
    cal_result: Any,
    diag_result: DiagnosticsResult,
    config: Any,
) -> list[dict[str, Any]]:
    """Build structured key-value rows matching ``PARAMETERS_COLUMNS``."""
    schema_version = diag_result.schema_version or _get_schema_version(config)
    status = _get_scan_processing_status(config)
    rows: list[dict[str, Any]] = []

    def _add(section: str, key: str, value: Any) -> None:
        rows.append(
            {
                "section": section,
                "key": key,
                "value": value,
                "value_type": _infer_value_type(value),
                "schema_version": schema_version,
            }
        )

    # 1. provenance
    _add("provenance", "raw_sha256", getattr(scan_data, "raw_sha256", None))
    _add("provenance", "scan_processing_status", status)
    _add("provenance", "smoothing_method", _get_smoothing_method(scan_data, config))
    _add("provenance", "smoothing_params", _get_smoothing_params(scan_data, config))
    _add("provenance", "schema_version", schema_version)

    # 2. geometry
    _add("geometry", "wavelength_angstrom", getattr(geom_result, "wavelength_angstrom", None))
    _add("geometry", "wavelength_source", getattr(geom_result, "wavelength_source", None))
    _add("geometry", "zero_shift_deg", getattr(geom_result, "zero_shift_deg", None))
    _add("geometry", "sigma_zero_deg", getattr(geom_result, "sigma_zero_deg", None))
    _add("geometry", "goniometer_radius_mm", getattr(geom_result, "goniometer_radius_mm", None))
    _add("geometry", "radius_source", getattr(geom_result, "radius_source", None))

    # 3. calibration
    _add("calibration", "calibrated", bool(getattr(cal_result, "calibrated", False)))
    _add("calibration", "standard_name", getattr(cal_result, "standard_name", None))
    _add("calibration", "caglioti_U", getattr(cal_result, "caglioti_U", None))
    _add("calibration", "caglioti_V", getattr(cal_result, "caglioti_V", None))
    _add("calibration", "caglioti_W", getattr(cal_result, "caglioti_W", None))
    _add("calibration", "caglioti_model", getattr(cal_result, "caglioti_model", None))
    _add("calibration", "caglioti_subset_rule", getattr(cal_result, "caglioti_subset_rule", None))

    # 4. correlation_diagnosis
    corr = diag_result.corr_report
    _add("correlation_diagnosis", "residuals_correlated", corr.residuals_correlated)
    _add("correlation_diagnosis", "rho1", corr.rho1)
    _add("correlation_diagnosis", "z_runs", corr.z_runs)
    _add("correlation_diagnosis", "l_corr_steps", corr.l_corr_steps)
    _add("correlation_diagnosis", "l_corr_deg", corr.l_corr_deg)
    _add("correlation_diagnosis", "g_point", corr.g_point)
    _add("correlation_diagnosis", "g_lag", corr.g_lag)
    _add("correlation_diagnosis", "g_bias_ratio", corr.g_bias_ratio)
    _add("correlation_diagnosis", "diagnosis_cause", corr.diagnosis_cause)
    _add("correlation_diagnosis", "gls_mode_used", corr.gls_mode_used)
    _add("correlation_diagnosis", "fit_uncertainty_regimes", corr.fit_uncertainty_regimes)
    _add("correlation_diagnosis", "evidence_summary", corr.evidence_summary)
    _add("correlation_diagnosis", "recommended_action", corr.recommended_action)

    # 5. gates
    for rec in diag_result.gate_records:
        gate_id = str(getattr(rec, "id"))
        _add("gates", f"{gate_id}.status", getattr(rec, "status", None))
        _add("gates", f"{gate_id}.observed", getattr(rec, "observed", None))

    # 6. validation
    for check in diag_result.validation_checks:
        _add("validation", f"{check.check_id}.status", check.status)
        _add("validation", f"{check.check_id}.detail", check.detail)

    return rows


def write_csv(
    path: Union[str, Path],
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    *,
    none_marker: str = NONE_MARKER,
) -> None:
    """Write rows to UTF-8 CSV with exact serialized cells and newline=''."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(
                [_serialize_cell(row.get(col), none_marker) for col in columns]
            )


def assert_csv_roundtrip(
    path: Union[str, Path],
    columns: Sequence[str],
    expected_rows: Sequence[Mapping[str, Any]],
    *,
    rel_tol: float = 1e-12,
    none_marker: str = NONE_MARKER,
) -> None:
    """
    Re-read a CSV and assert exact schema, row count, strings/booleans/None markers,
    and relative float equality within ``rel_tol``.
    """
    if not math.isfinite(rel_tol) or rel_tol <= 0.0:
        raise ValueError("rel_tol must be finite and > 0.")
    csv_path = Path(path)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or tuple(header) != tuple(columns):
            raise AssertionError(
                f"CSV header mismatch in '{csv_path}': expected {tuple(columns)}, got {header}."
            )
        disk_rows = list(reader)

    if len(disk_rows) != len(expected_rows):
        raise AssertionError(
            f"CSV row count mismatch in '{csv_path}': "
            f"expected {len(expected_rows)}, got {len(disk_rows)}."
        )

    for row_idx, (expected, actual_cells) in enumerate(zip(expected_rows, disk_rows)):
        if len(actual_cells) != len(columns):
            raise AssertionError(
                f"CSV column count mismatch at row {row_idx} in '{csv_path}'."
            )
        for col_name, actual_str in zip(columns, actual_cells):
            if col_name not in expected:
                continue
            exp_val = expected.get(col_name)
            if exp_val is None:
                if actual_str != none_marker:
                    raise AssertionError(
                        f"None marker mismatch at ({row_idx}, {col_name}): "
                        f"expected {none_marker!r}, got {actual_str!r}."
                    )
            elif isinstance(exp_val, bool):
                exp_str = "True" if exp_val else "False"
                if actual_str != exp_str:
                    raise AssertionError(
                        f"Boolean mismatch at ({row_idx}, {col_name}): "
                        f"expected {exp_str!r}, got {actual_str!r}."
                    )
            elif isinstance(exp_val, float):
                parsed = float(actual_str)
                if math.isnan(exp_val):
                    if not math.isnan(parsed):
                        raise AssertionError(
                            f"NaN mismatch at ({row_idx}, {col_name}): got {actual_str!r}."
                        )
                elif math.isinf(exp_val):
                    if parsed != exp_val:
                        raise AssertionError(
                            f"Inf mismatch at ({row_idx}, {col_name}): "
                            f"expected {exp_val!r}, got {actual_str!r}."
                        )
                elif not math.isclose(parsed, exp_val, rel_tol=rel_tol, abs_tol=0.0):
                    raise AssertionError(
                        f"Float mismatch at ({row_idx}, {col_name}): "
                        f"expected {exp_val!r}, got {parsed!r} (rel_tol={rel_tol})."
                    )
            elif isinstance(exp_val, (tuple, list)):
                exp_str = ";".join(str(x) for x in exp_val)
                if actual_str != exp_str:
                    raise AssertionError(
                        f"List/tuple mismatch at ({row_idx}, {col_name}): "
                        f"expected {exp_str!r}, got {actual_str!r}."
                    )
            else:
                exp_str = str(exp_val)
                if actual_str != exp_str:
                    raise AssertionError(
                        f"String/scalar mismatch at ({row_idx}, {col_name}): "
                        f"expected {exp_str!r}, got {actual_str!r}."
                    )


def export_csv_tables_and_roundtrip_assert(
    out_dir: Union[str, Path],
    scan_data: Any,
    fit_result: Any,
    geom_result: Any,
    cal_result: Any,
    diag_result: DiagnosticsResult,
    config: Any,
    *,
    rel_tol: float | None = None,
) -> ExportResult:
    """
    Export ``peaks_table.csv`` and ``parameters_table.csv`` and verify round-trip fidelity.
    """
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    peaks_path = target_dir / "peaks_table.csv"
    params_path = target_dir / "parameters_table.csv"
    export_config = getattr(config, "export", None)
    if export_config is not None and hasattr(export_config, "validate"):
        export_config.validate()
    none_marker = getattr(export_config, "none_marker", NONE_MARKER)
    if not isinstance(none_marker, str):
        raise ValueError("ExportConfig.none_marker must be a string.")
    effective_rel_tol = (
        float(rel_tol)
        if rel_tol is not None
        else float(getattr(export_config, "roundtrip_rel_tol", 1e-12))
    )
    if not math.isfinite(effective_rel_tol) or effective_rel_tol <= 0.0:
        raise ValueError("rel_tol must be finite and > 0.")

    peak_rows = build_peak_rows(
        fit_result, geom_result, diag_result, config, scan_data=scan_data
    )
    param_rows = build_parameter_rows(
        scan_data, geom_result, cal_result, diag_result, config
    )

    write_csv(peaks_path, PEAKS_COLUMNS, peak_rows, none_marker=none_marker)
    write_csv(params_path, PARAMETERS_COLUMNS, param_rows, none_marker=none_marker)

    assert_csv_roundtrip(
        peaks_path,
        PEAKS_COLUMNS,
        peak_rows,
        rel_tol=effective_rel_tol,
        none_marker=none_marker,
    )
    assert_csv_roundtrip(
        params_path,
        PARAMETERS_COLUMNS,
        param_rows,
        rel_tol=effective_rel_tol,
        none_marker=none_marker,
    )

    return ExportResult(
        peaks_csv=peaks_path,
        parameters_csv=params_path,
        roundtrip_verified=True,
        schema_version=diag_result.schema_version or _get_schema_version(config),
        n_peaks=len(peak_rows),
        n_parameters=len(param_rows),
    )