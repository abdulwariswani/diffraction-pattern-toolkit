"""End-to-end scan-independent XRD pipeline orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Optional, Union

from .background import BackgroundResult, estimate_background
from .calibration import CalibrationResult, calibrate_instrument
from .config import (
    GateRegistry,
    IngestionConfig,
    MetadataConfig,
    Provenance,
    ProvenanceEntry,
    ToolkitConfig,
)
from .detection import DetectionResult, detect_peaks
from .diagnostics import DiagnosticsResult, run_diagnostics
from .export import ExportResult, export_csv_tables_and_roundtrip_assert
from .fitting import FitResult, fit_profile_groups
from .geometry import GeometryResult, compute_geometry, resolve_wavelength_angstrom
from .ingestion import ScanData, ingest_scan, verify_raw_integrity
from .preprocessing import PreprocessedScan, apply_optional_roi_and_unit_conversion
from .radiation_treatment import StripResult, stage2_net_variance, strip_kalpha2


@dataclass(frozen=True)
class PipelineResult:
    """Complete immutable outputs from a single end-to-end XRD pipeline run."""

    scan_data: ScanData
    provenance: Mapping[str, ProvenanceEntry]
    preproc_result: PreprocessedScan
    bg_result: BackgroundResult
    strip_result: StripResult
    detection_result: DetectionResult
    fit_result: FitResult
    calibration_result: CalibrationResult
    geometry_result: GeometryResult
    diagnostics_result: DiagnosticsResult
    export_result: Optional[ExportResult]
    registry: GateRegistry
    standard_registry: Optional[GateRegistry]


def _resolve_effective_config(
    base_cfg: ToolkitConfig,
    scan_data: ScanData,
) -> ToolkitConfig:
    """Propagate header-resolved processing metadata onto a per-run config copy."""
    resolved_status = str(scan_data.metadata.get("scan_processing_status", "unknown"))
    resolved_method = scan_data.metadata.get("smoothing_method")
    resolved_params = scan_data.metadata.get("smoothing_params")
    eff_metadata = replace(
        base_cfg.metadata,
        scan_processing_status=resolved_status,
        smoothing_method=resolved_method,
        smoothing_params=resolved_params,
    )
    return replace(base_cfg, metadata=eff_metadata)


def _build_standard_config(base_cfg: ToolkitConfig) -> ToolkitConfig:
    """Build an isolated config for the optional external standard scan.

    Uses safe header parsing and fresh ingestion auto-detection so sample-specific
    processing overrides, expected scan specs, or ROI bounds are never forced
    onto the calibration standard scan.
    """
    spec = base_cfg.calibration.standard_spec
    geometry = base_cfg.geometry
    if spec is not None and spec.wavelength_angstrom is not None:
        geometry = replace(geometry, wavelength_angstrom=float(spec.wavelength_angstrom))
    return replace(
        base_cfg,
        ingestion=IngestionConfig(),
        metadata=MetadataConfig(),
        geometry=geometry,
        preprocessing=replace(base_cfg.preprocessing, sample_roi_deg=None),
    )


def _run_stages_1_to_3c(
    scan_path: Union[str, Path],
    config: ToolkitConfig,
    registry: GateRegistry,
) -> tuple[
    ScanData,
    ToolkitConfig,
    Mapping[str, ProvenanceEntry],
    PreprocessedScan,
    BackgroundResult,
    StripResult,
    DetectionResult,
    FitResult,
]:
    """Execute Stages 1 through 3c for either a sample scan or a standard scan."""
    scan_data = ingest_scan(
        scan_path,
        ingestion_config=config.ingestion,
        metadata_config=config.metadata,
        registry=registry,
    )
    eff_cfg = _resolve_effective_config(config, scan_data)

    preproc_result = apply_optional_roi_and_unit_conversion(
        scan_data,
        config=eff_cfg.preprocessing,
    )

    bg_result = estimate_background(
        preproc_result,
        config=eff_cfg.background,
        metadata=scan_data.metadata,
        provenance=scan_data.provenance,
        registry=registry,
        default_tube=eff_cfg.default_tube,
    )

    # Stage 3 can infer a doublet only when the primary wavelength was not supplied.
    primary_wavelength, wavelength_source = resolve_wavelength_angstrom(
        eff_cfg,
        scan_data.metadata,
        default_tube=eff_cfg.default_tube,
    )
    net_var = stage2_net_variance(preproc_result.y_smp, bg_result)
    strip_result = strip_kalpha2(
        preproc_result.x_smp,
        bg_result.net,
        net_var,
        config=eff_cfg.radiation,
        metadata=dict(scan_data.metadata),
        registry=registry,
        default_tube=eff_cfg.default_tube,
        primary_wavelength=primary_wavelength,
        wavelength_source=wavelength_source,
    )

    detection_result = detect_peaks(
        preproc_result.x_smp,
        strip_result.I1,
        strip_result.V1,
        strip_result.strip_valid,
        bg_result,
        config=eff_cfg,
        registry=registry,
        strip_result=strip_result,
        raw_counts=preproc_result.y_smp,
        radiation_config=eff_cfg.radiation,
        metadata=dict(scan_data.metadata),
    )

    fit_result = fit_profile_groups(
        preproc_result.x_smp,
        strip_result.I1,
        strip_result.V1,
        strip_result.strip_valid,
        detection_result.candidates,
        bg_result,
        strip_result,
        config=eff_cfg,
        registry=registry,
    )

    verify_raw_integrity(scan_data)

    return (
        scan_data,
        eff_cfg,
        scan_data.provenance,
        preproc_result,
        bg_result,
        strip_result,
        detection_result,
        fit_result,
    )


def run_pipeline(
    scan_path: Union[str, Path],
    config: Optional[ToolkitConfig] = None,
    output_dir: Optional[Union[str, Path]] = None,
    *,
    calibration_result: Optional[CalibrationResult] = None,
) -> PipelineResult:
    """Run the complete scan-independent XRD pipeline on ``scan_path``."""
    base_cfg = config if config is not None else ToolkitConfig()
    base_cfg.validate()

    if calibration_result is not None and base_cfg.calibration.is_enabled:
        raise ValueError(
            "Cannot pass both calibration_result and enabled config.calibration "
            "(standard_path + standard_spec)."
        )

    # Instance-scoped GateRegistry for the sample scan (strictly isolated per call).
    registry = GateRegistry(verbose=base_cfg.verbose_gates)

    # --- Optional Module 5: External Standard Calibration ---
    std_registry: Optional[GateRegistry] = None
    if calibration_result is not None:
        cal_result = calibration_result
        if cal_result.calibrated:
            zero_str = (
                f"{cal_result.zero_shift_deg:.6f}"
                if cal_result.zero_shift_deg is not None
                else "None"
            )
            sz_str = (
                f"{cal_result.sigma_zero_deg:.6f}"
                if cal_result.sigma_zero_deg is not None
                else "None"
            )
            n_matched = len(cal_result.matched_peaks)
            min_matched = base_cfg.calibration.min_matched_peaks_zero
            injected_valid = n_matched >= min_matched
            registry.gate(
                "Q7_CALIBRATION",
                "External standard calibration",
                f"n_matched={n_matched}",
                f">= {min_matched} matched peaks (cached)",
                injected_valid,
                (
                    f"standard={cal_result.standard_name}, zero_shift_deg={zero_str}, "
                    f"sigma_zero_deg={sz_str}, caglioti_model={cal_result.caglioti_model}"
                ),
                halt_on_fail=False,
            )
        elif (
            "CALIBRATION_SKIPPED_NO_STANDARD_OR_SPEC" in cal_result.warnings
            or (cal_result.standard_name is None and not cal_result.matched_peaks)
        ):
            registry.gate(
                "Q7_CALIBRATION",
                "External standard calibration",
                "skipped",
                "both standard_path and standard_spec supplied",
                None,
                "STANDARD_OR_SPEC_NOT_SUPPLIED",
                halt_on_fail=False,
            )
        else:
            registry.gate(
                "Q7_CALIBRATION",
                "External standard calibration",
                len(cal_result.matched_peaks),
                ">= 2 matched peaks (cached)",
                False,
                ", ".join(cal_result.warnings) or "INSUFFICIENT_MATCHED_PEAKS",
                halt_on_fail=False,
            )
    elif base_cfg.calibration.is_enabled:
        assert base_cfg.calibration.standard_path is not None
        std_registry = GateRegistry(verbose=base_cfg.verbose_gates)
        std_cfg = _build_standard_config(base_cfg)
        std_scan_data, std_eff_cfg, _, _, _, _, _, std_fit_res = _run_stages_1_to_3c(
            base_cfg.calibration.standard_path,
            std_cfg,
            std_registry,
        )
        std_cal_cfg = std_eff_cfg
        if (
            std_cal_cfg.calibration.standard_spec is not None
            and std_cal_cfg.calibration.standard_spec.wavelength_angstrom is None
            and std_cal_cfg.geometry.wavelength_angstrom is None
            and std_cal_cfg.radiation.lambda_kalpha1 is None
        ):
            std_header_lam = (
                std_scan_data.metadata.get("wavelength_angstrom")
                or std_scan_data.metadata.get("k_alpha1_angstrom")
            )
            if std_header_lam is not None:
                std_cal_cfg = replace(
                    std_cal_cfg,
                    geometry=replace(
                        std_cal_cfg.geometry,
                        wavelength_angstrom=float(std_header_lam),
                    ),
                )
        cal_result = calibrate_instrument(std_fit_res, std_cal_cfg, registry=registry)
    else:
        cal_result = calibrate_instrument(None, base_cfg, registry=registry)

    # --- Sample Scan: Stages 1-3c ---
    (
        scan_data,
        eff_cfg,
        provenance,
        preproc_result,
        bg_result,
        strip_result,
        detection_result,
        fit_result,
    ) = _run_stages_1_to_3c(scan_path, base_cfg, registry)

    # --- Module 4: Bragg Geometry (Q6_GEOMETRY) ---
    geom_result = compute_geometry(
        fit_result=fit_result,
        config=eff_cfg,
        calibration_result=cal_result,
        parsed_metadata=scan_data.metadata,
        registry=registry,
        default_tube=eff_cfg.default_tube,
    )

    # Record USER_ASSUMED provenance when geometry fell back to the default-tube
    # wavelength (scan_data.provenance itself stays frozen/untouched).
    effective_provenance = dict(provenance)
    lam_src = geom_result.wavelength_source
    if lam_src.startswith("assumed_") and lam_src.endswith("_default"):
        tube_tag = lam_src[len("assumed_") : -len("_default")].upper()
        effective_provenance["wavelength_angstrom"] = ProvenanceEntry(
            field_name="wavelength_angstrom",
            value=geom_result.wavelength_angstrom,
            provenance=Provenance.USER_ASSUMED,
            source_detail=(
                f"Assumed {tube_tag} K-alpha-1 wavelength fallback "
                "(no explicit, header, or parsed wavelength available)"
            ),
        )

    # --- Module 6a: Formal Validation (V1-V3, V5) & CorrelationDiagnosisReport ---
    diagnostics_result = run_diagnostics(
        scan_data=scan_data,
        bg_result=bg_result,
        strip_res=strip_result,
        fit_result=fit_result,
        geom_result=geom_result,
        cal_result=cal_result,
        config=eff_cfg,
        registry=registry,
    )

    # --- Module 6b: Schema-Versioned CSV Export & Round-Trip Verification ---
    export_result: Optional[ExportResult] = None
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        export_result = export_csv_tables_and_roundtrip_assert(
            out_dir=out_path,
            scan_data=scan_data,
            fit_result=fit_result,
            geom_result=geom_result,
            cal_result=cal_result,
            diag_result=diagnostics_result,
            config=eff_cfg,
        )

    verify_raw_integrity(scan_data)

    return PipelineResult(
        scan_data=scan_data,
        provenance=MappingProxyType(effective_provenance),
        preproc_result=preproc_result,
        bg_result=bg_result,
        strip_result=strip_result,
        detection_result=detection_result,
        fit_result=fit_result,
        calibration_result=cal_result,
        geometry_result=geom_result,
        diagnostics_result=diagnostics_result,
        export_result=export_result,
        registry=registry,
        standard_registry=std_registry,
    )


def run_xrd_analysis(
    scan_path: Union[str, Path],
    config: Optional[ToolkitConfig] = None,
    output_dir: Optional[Union[str, Path]] = None,
    *,
    calibration_result: Optional[CalibrationResult] = None,
) -> PipelineResult:
    """Public convenience alias for :func:`run_pipeline`."""
    return run_pipeline(
        scan_path=scan_path,
        config=config,
        output_dir=output_dir,
        calibration_result=calibration_result,
    )