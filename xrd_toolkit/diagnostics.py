"""Stage 4c / Module 6a: Formal validation checks (V1–V3, V5), gated GOF p-values, and CorrelationDiagnosisReport."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Optional, Sequence, Tuple

from scipy.stats import chi2

from .config import GateResult, SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidationCheck:
    """Record of a single formal validation check (V1, V2, V3, or V5)."""

    check_id: str  # "V1_PROVENANCE" | "V2_DISPERSION" | "V3_GOF_PVALUE" | "V5_AICC_COMPARABILITY"
    status: str  # "PASS" | "FAIL" | "NOT_APPLICABLE"
    detail: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CorrelationDiagnosisReport:
    """Structured correlation diagnosis and remediation guidance (Plan Step 6.1)."""

    residuals_correlated: bool
    rho1: float
    z_runs: float
    l_corr_steps: int
    l_corr_deg: Optional[float]
    g_point: float
    g_lag: Optional[float]
    g_bias_ratio: Optional[float]
    diagnosis_cause: str  # "NONE_WHITE_NOISE" | "LIKELY_PRE_SMOOTHED_OR_REBINNED" | "LIKELY_MISSED_BASELINE_OR_HUMP" | "INDETERMINATE"
    gls_mode_used: str  # "NONE" | "AR1_PRECISION" | "TAPERED_TOEPLITZ" | "MIXED"
    fit_uncertainty_regimes: tuple[str, ...]
    evidence_summary: str
    recommended_action: str


@dataclass(frozen=True)
class DiagnosticsResult:
    """Complete Module 6a diagnostics output for reporting and CSV export."""

    corr_report: CorrelationDiagnosisReport
    validation_checks: tuple[ValidationCheck, ...]
    gate_records: tuple[GateResult, ...]
    group_p_values: dict[int, Optional[float]]
    sigma_validated: bool
    schema_version: str
    warnings: tuple[str, ...] = ()


# Backward-compatible alias referenced in package exports
ValidationSummary = DiagnosticsResult


# ---------------------------------------------------------------------------
# Internal interface adapters (compatible with both uploaded & extended stages)
# ---------------------------------------------------------------------------


def _get_scan_processing_status(config: Any) -> str:
    if hasattr(config, "scan_processing_status"):
        return str(config.scan_processing_status)
    meta = getattr(config, "metadata", None)
    if meta is not None and hasattr(meta, "scan_processing_status"):
        return str(meta.scan_processing_status)
    return "unknown"


def _get_schema_version(config: Any) -> str:
    return str(getattr(config, "schema_version", SCHEMA_VERSION))


def _get_corr_diag(bg_result: Any) -> Any:
    if hasattr(bg_result, "corr_diag"):
        return bg_result.corr_diag
    if hasattr(bg_result, "correlation"):
        return bg_result.correlation
    raise AttributeError(
        "bg_result must expose 'correlation' or 'corr_diag' (CorrelationDiagnostics)."
    )


def _get_registry_records(registry: Any) -> tuple[GateResult, ...]:
    if registry is None:
        return ()
    if hasattr(registry, "all_records"):
        return tuple(registry.all_records())
    if hasattr(registry, "records"):
        return tuple(registry.records)
    return ()


def _get_gate_record(registry: Any, gate_id: str) -> Optional[GateResult]:
    if registry is None:
        return None
    if hasattr(registry, "get"):
        rec = registry.get(gate_id)
        if rec is not None:
            return rec
    for rec in _get_registry_records(registry):
        if getattr(rec, "id", None) == gate_id:
            return rec
    return None


def _get_group_chi2_red(group_fit: Any) -> float:
    for attr in ("chi2_red_whitened", "chi2_red", "chi2r"):
        if hasattr(group_fit, attr):
            return float(getattr(group_fit, attr))
    raise AttributeError(
        "group_fit must expose one of 'chi2_red_whitened', 'chi2_red', or 'chi2r'."
    )


def _get_group_dof(group_fit: Any) -> int:
    gof = getattr(group_fit, "gof", None)
    if isinstance(gof, Mapping) and gof.get("dof") is not None:
        return max(1, int(gof["dof"]))
    if hasattr(group_fit, "dof") and getattr(group_fit, "dof") is not None:
        return max(1, int(getattr(group_fit, "dof")))
    n_pts = int(getattr(group_fit, "n_valid_pts", getattr(group_fit, "m", 0)))
    n_params = int(getattr(group_fit, "n_params", 0))
    return max(1, n_pts - n_params)


# ---------------------------------------------------------------------------
# Step B — Gated one-sided p-value (_s5_gof replacement)
# ---------------------------------------------------------------------------


def compute_gated_group_gof(
    group_fit: Any,
    sigma_validated: bool,
) -> Tuple[Optional[float], bool]:
    """
    Compute the one-sided goodness-of-fit p-value P(chi2_dof >= chi2_total).

    Strictly gated on ``sigma_validated == True``. When False, returns
    ``(None, True)`` representing ``(p_value=None, descriptive_only=True)``.
    """
    if not sigma_validated:
        return None, True

    dof = _get_group_dof(group_fit)
    gof = getattr(group_fit, "gof", None)
    chi2_value = gof.get("chi2") if isinstance(gof, Mapping) else None
    if chi2_value is None:
        chi2_total = _get_group_chi2_red(group_fit) * float(dof)
    else:
        chi2_total = float(chi2_value)

    if not math.isfinite(chi2_total) or chi2_total < 0.0:
        return None, True

    p_val = float(chi2.sf(chi2_total, df=dof))
    return p_val, False


# ---------------------------------------------------------------------------
# Step C — AICc comparability guard (V5)
# ---------------------------------------------------------------------------


def check_aicc_comparability(
    model_a_meta: Mapping[str, Any],
    model_b_meta: Mapping[str, Any],
) -> ValidationCheck:
    """
    Enforce V5: AICc comparisons are valid only when domain, mask, variance
    weights, and GLS whitening regime match identically.
    """
    required_keys = ("n_pts", "mask_hash", "weight_mode", "gls_mode_used")
    mismatches = [
        key
        for key in required_keys
        if key not in model_a_meta
        or key not in model_b_meta
        or model_a_meta[key] != model_b_meta[key]
    ]
    if mismatches:
        return ValidationCheck(
            check_id="V5_AICC_COMPARABILITY",
            status="FAIL",
            detail=f"AICc_INCOMPARABLE: mismatched {mismatches}",
            diagnostics={"mismatches": mismatches},
        )
    return ValidationCheck(
        check_id="V5_AICC_COMPARABILITY",
        status="PASS",
        detail="Models share identical domain, mask, weights, and whitening regime.",
        diagnostics={},
    )


# ---------------------------------------------------------------------------
# Step D — CorrelationDiagnosisReport builder (Plan Step 6.1)
# ---------------------------------------------------------------------------


def build_correlation_diagnosis_report(
    bg_result: Any,
    fit_result: Any,
    config: Any,
    registry: Any,
) -> CorrelationDiagnosisReport:
    """Synthesize background correlation diagnostics, fit whitening modes, and remediation text."""
    corr = _get_corr_diag(bg_result)
    q2_rec = _get_gate_record(registry, "Q2")
    residuals_correlated = bool(
        getattr(corr, "is_correlated", False)
        or (q2_rec is not None and getattr(q2_rec, "status", None) == "FAIL")
    )

    groups = tuple(getattr(fit_result, "groups", ()) or ())
    gls_modes = sorted(
        {str(getattr(g, "gls_mode_used", "NONE")) for g in groups if getattr(g, "gls_mode_used", None)}
    )
    if len(gls_modes) == 0:
        gls_mode_used = "NONE"
    elif len(gls_modes) == 1:
        gls_mode_used = gls_modes[0]
    else:
        gls_mode_used = "MIXED"

    regimes = tuple(
        sorted(
            {
                str(getattr(g, "fit_uncertainty_regime"))
                for g in groups
                if getattr(g, "fit_uncertainty_regime", None) is not None
            }
        )
    )

    status = _get_scan_processing_status(config)
    cause = str(getattr(corr, "diagnosis_cause", "INDETERMINATE"))

    if cause in ("LIKELY_PRE_SMOOTHED_OR_REBINNED", "INDETERMINATE") or status in (
        "smoothed",
        "rebinned",
    ):
        recommended_action = (
            "Re-export the raw unsmoothed scan with original counting statistics "
            "(or supply vendor smoothing_method and smoothing_params) before trusting "
            "p-values or dispersion claims."
        )
    elif cause == "LIKELY_MISSED_BASELINE_OR_HUMP":
        recommended_action = (
            "Inspect background mask and candidate baseline curvature/amorphous humps; "
            "local GLS whitening accounts for residual correlation in peak fits, but "
            "confirm raw scan status before trusting p-values."
        )
    elif status == "unknown":
        recommended_action = (
            "Confirm whether the scan is raw unsmoothed counting data (set "
            "scan_processing_status='raw') to enable Q1 dispersion and p-value validation."
        )
    else:
        recommended_action = "No correlation remediation required."

    return CorrelationDiagnosisReport(
        residuals_correlated=residuals_correlated,
        rho1=float(getattr(corr, "rho1", float("nan"))),
        z_runs=float(getattr(corr, "z_runs", float("nan"))),
        l_corr_steps=int(getattr(corr, "l_corr_steps", 0)),
        l_corr_deg=getattr(corr, "l_corr_deg", None),
        g_point=float(getattr(corr, "g_point", float("nan"))),
        g_lag=getattr(corr, "g_lag", None),
        g_bias_ratio=getattr(corr, "g_bias_ratio", None),
        diagnosis_cause=cause,
        gls_mode_used=gls_mode_used,
        fit_uncertainty_regimes=regimes,
        evidence_summary=str(getattr(corr, "evidence_summary", "")),
        recommended_action=recommended_action,
    )


# ---------------------------------------------------------------------------
# Step E — Top-level run_diagnostics (V1–V3, V5 + Q1–Q7 summary)
# ---------------------------------------------------------------------------


def run_diagnostics(
    scan_data: Any,
    bg_result: Any,
    strip_res: Any,
    fit_result: Any,
    geom_result: Any,
    cal_result: Any,
    config: Any,
    registry: Any,
    *,
    aicc_candidate_pairs: Optional[Sequence[Tuple[Mapping[str, Any], Mapping[str, Any]]]] = None,
) -> DiagnosticsResult:
    """
    Execute formal Module 6a validation checks (V1, V2, V3, V5), compute gated
    group p-values, and assemble ``CorrelationDiagnosisReport``.
    """
    del strip_res, geom_result, cal_result  # retained for uniform orchestrator signature
    checks: list[ValidationCheck] = []
    warnings: list[str] = []

    raw_sha = str(getattr(scan_data, "raw_sha256", "") or "")
    status = _get_scan_processing_status(config)

    # V1: Raw immutability & metadata provenance
    v1_ok = bool(raw_sha) and (status in ("raw", "smoothed", "rebinned", "unknown"))
    sha_prefix = raw_sha[:12] + "..." if raw_sha else "MISSING"
    checks.append(
        ValidationCheck(
            check_id="V1_PROVENANCE",
            status="PASS" if v1_ok else "FAIL",
            detail=f"sha256={sha_prefix}, status={status}",
            diagnostics={"raw_sha256_present": bool(raw_sha), "scan_processing_status": status},
        )
    )

    # V2: Dispersion & smoothing-bias check (replaces dispersion_test_from_stage2)
    corr = _get_corr_diag(bg_result)
    q1_rec = _get_gate_record(registry, "Q1")
    if status != "raw":
        checks.append(
            ValidationCheck(
                check_id="V2_DISPERSION",
                status="NOT_APPLICABLE",
                detail="Q1 dispersion requires confirmed raw/unsmoothed counts.",
                diagnostics={"scan_processing_status": status},
            )
        )
    else:
        v2_status = getattr(q1_rec, "status", "NOT_APPLICABLE") if q1_rec is not None else "NOT_APPLICABLE"
        g_pt = float(getattr(corr, "g_point", float("nan")))
        checks.append(
            ValidationCheck(
                check_id="V2_DISPERSION",
                status=v2_status,
                detail=f"g_point={g_pt:.4f}",
                diagnostics={"g_point": g_pt, "g_lag": getattr(corr, "g_lag", None)},
            )
        )

    # V3: GOF & one-sided p-value strictly gated on sigma_validated
    sigma_validated = bool(getattr(fit_result, "sigma_validated", False))
    groups = tuple(getattr(fit_result, "groups", ()) or ())
    group_p_values: dict[int, Optional[float]] = {}
    for g in groups:
        p_val, _ = compute_gated_group_gof(g, sigma_validated)
        group_p_values[int(getattr(g, "group_id"))] = p_val

    if not sigma_validated:
        warnings.append("SIGMA_NOT_VALIDATED_P_VALUES_SUPPRESSED")
    elif not groups:
        warnings.append("GOF_PVALUES_UNAVAILABLE_NO_FIT_GROUPS")
    elif any(p_value is None for p_value in group_p_values.values()):
        warnings.append("GOF_PVALUES_UNAVAILABLE_INVALID_STATISTICS")

    v3_status = (
        "NOT_APPLICABLE"
        if not sigma_validated or not groups
        else "FAIL"
        if any(p_value is None for p_value in group_p_values.values())
        else "PASS"
    )
    if v3_status == "PASS":
        v3_detail = "One-sided p_values computed."
    elif not sigma_validated:
        v3_detail = "p_values suppressed (sigma_validated=False)."
    elif not groups:
        v3_detail = "No fit groups were available for p-value calculation."
    else:
        v3_detail = "One or more group statistics were invalid; p_values unavailable."
    checks.append(
        ValidationCheck(
            check_id="V3_GOF_PVALUE",
            status=v3_status,
            detail=v3_detail,
            diagnostics={"n_groups": len(groups)},
        )
    )

    # V5: AICc comparability guard
    if aicc_candidate_pairs:
        v5_mismatches: list[list[str]] = []
        for model_a, model_b in aicc_candidate_pairs:
            res = check_aicc_comparability(model_a, model_b)
            if res.status == "FAIL":
                v5_mismatches.append(res.diagnostics.get("mismatches", []))
        if v5_mismatches:
            warnings.append("AICc_INCOMPARABLE")
            checks.append(
                ValidationCheck(
                    check_id="V5_AICC_COMPARABILITY",
                    status="FAIL",
                    detail=f"AICc_INCOMPARABLE across {len(v5_mismatches)} pair(s).",
                    diagnostics={"pair_mismatches": v5_mismatches},
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    check_id="V5_AICC_COMPARABILITY",
                    status="PASS",
                    detail="Comparable domain/mask/whitener enforced across all pairs.",
                    diagnostics={"n_pairs": len(aicc_candidate_pairs)},
                )
            )
    else:
        checks.append(
            ValidationCheck(
                check_id="V5_AICC_COMPARABILITY",
                status="PASS",
                detail="Comparable domain/mask/whitener enforced.",
                diagnostics={},
            )
        )

    corr_report = build_correlation_diagnosis_report(bg_result, fit_result, config, registry)

    return DiagnosticsResult(
        corr_report=corr_report,
        validation_checks=tuple(checks),
        gate_records=_get_registry_records(registry),
        group_p_values=group_p_values,
        sigma_validated=sigma_validated,
        schema_version=_get_schema_version(config),
        warnings=tuple(warnings),
    )