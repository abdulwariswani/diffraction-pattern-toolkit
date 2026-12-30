"""Configuration, provenance tracking, and thread-safe QC gate registry."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum
import threading
from typing import Any, Mapping, Optional, Tuple

from .constants import DEFAULT_KALPHA2_INTENSITY_RATIO, TUBE_WAVELENGTHS_ANGSTROM

SCHEMA_VERSION: str = "1.1.0"

# Canonical statistical defaults shared by the library configs and the CLI
# project layer so both entry points produce identical analyses.
DEFAULT_SNIP_BIAS_TRIALS: int = 40
DEFAULT_N_SIM: int = 500
DEFAULT_FALSE_ALARM_RATE: float = 0.01


class GateHalt(Exception):
    """Deliberate exception used to stop the pipeline after a failed gate."""


class Provenance(str, Enum):
    """Origin category for resolved acquisition metadata fields."""

    PARSED_HEADER = "parsed_header"
    USER_CONFIGURED = "user_configured"
    USER_ASSUMED = "user_assumed"
    UNKNOWN_SKIPPED = "unknown_skipped"


@dataclass(frozen=True)
class ProvenanceEntry:
    """Resolved value together with its provenance origin and detail."""

    field_name: str
    value: Any
    provenance: Provenance
    source_detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_name": self.field_name,
            "value": self.value,
            "provenance": self.provenance.value,
            "source_detail": self.source_detail,
        }


@dataclass
class SubConfig:
    """Base class for modular toolkit stage configurations."""

    def validate(self) -> None:
        """Validate configuration invariants. Override in subclasses."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExpectedScanSpec(SubConfig):
    """Declared scan geometry used by Stage 1 gates S1-G1..S1-G3."""

    x_min_exp: float
    x_max_exp: float
    delta_exp: float
    tolerance: float = 1e-4

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not (self.x_max_exp > self.x_min_exp):
            raise ValueError(
                f"ExpectedScanSpec requires x_max_exp > x_min_exp; "
                f"got [{self.x_min_exp}, {self.x_max_exp}]."
            )
        if self.delta_exp <= 0:
            raise ValueError(
                f"ExpectedScanSpec requires delta_exp > 0; got {self.delta_exp}."
            )
        if self.tolerance <= 0:
            raise ValueError(
                f"ExpectedScanSpec requires tolerance > 0; got {self.tolerance}."
            )


@dataclass
class IngestionConfig(SubConfig):
    """Configuration for delimited-text scan ingestion and strict QC."""

    delimiter: Optional[str] = None
    header_rows: Optional[int] = None
    x_col: Optional[int] = None
    y_col: Optional[int] = None
    expected_scan_spec: Optional[ExpectedScanSpec] = None
    encoding: Optional[str] = None
    decimal_separator: Optional[str] = None
    min_points: int = 10
    comment_prefixes: Tuple[str, ...] = ("#", "!", "//", "*", ";")

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.delimiter is not None and self.delimiter == "":
            raise ValueError("delimiter must be a non-empty string or None.")
        if self.decimal_separator not in {None, ".", ","}:
            raise ValueError(
                f"decimal_separator must be '.', ',', or None; got {self.decimal_separator!r}."
            )
        if self.encoding is not None and self.encoding == "":
            raise ValueError("encoding must be a non-empty string or None.")
        if self.header_rows is not None and self.header_rows < 0:
            raise ValueError(
                f"header_rows must be >= 0 or None; got {self.header_rows}."
            )
        if self.x_col is not None and self.x_col < 0:
            raise ValueError(f"x_col must be >= 0 or None; got {self.x_col}.")
        if self.y_col is not None and self.y_col < 0:
            raise ValueError(f"y_col must be >= 0 or None; got {self.y_col}.")
        if (
            self.x_col is not None
            and self.y_col is not None
            and self.x_col == self.y_col
        ):
            raise ValueError(
                f"x_col and y_col must be distinct; both are {self.x_col}."
            )
        if self.min_points < 10:
            raise ValueError(
                f"Strict QC requires min_points >= 10; got {self.min_points}."
            )
        if self.expected_scan_spec is not None:
            self.expected_scan_spec.validate()


@dataclass
class MetadataConfig(SubConfig):
    """Decoupled acquisition metadata overrides and explicit assumptions."""

    configured: dict[str, Any] = field(default_factory=dict)
    assumed: dict[str, Any] = field(default_factory=dict)
    scan_processing_status: str = "unknown"
    smoothing_method: Optional[str] = None
    smoothing_params: Optional[Tuple[Tuple[str, str], ...]] = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.configured, Mapping):
            raise ValueError("MetadataConfig.configured must be a mapping.")
        if not isinstance(self.assumed, Mapping):
            raise ValueError("MetadataConfig.assumed must be a mapping.")
        if self.scan_processing_status not in {"raw", "smoothed", "rebinned", "unknown"}:
            raise ValueError(
                "scan_processing_status must be 'raw', 'smoothed', 'rebinned', or 'unknown'."
            )
        if self.smoothing_params is not None:
            self.smoothing_params = tuple(
                (str(key), str(value)) for key, value in self.smoothing_params
            )

    @property
    def is_rebinned_or_smoothed(self) -> Optional[bool]:
        """Backward-compatible derived view of the processing status."""
        if self.scan_processing_status in {"smoothed", "rebinned"}:
            return True
        if self.scan_processing_status == "raw":
            return False
        return None


@dataclass
class PreprocessingConfig(SubConfig):
    """Configuration for optional ROI truncation and unit conversion."""

    sample_roi_deg: Optional[Tuple[float, float]] = None
    target_intensity_units: Optional[str] = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.sample_roi_deg is not None:
            if len(self.sample_roi_deg) != 2:
                raise ValueError(
                    "sample_roi_deg must be a 2-tuple (min_deg, max_deg)."
                )
            lo, hi = self.sample_roi_deg
            lo_f, hi_f = float(lo), float(hi)
            if not (math.isfinite(lo_f) and math.isfinite(hi_f)) or not (hi_f > lo_f):
                raise ValueError(
                    f"sample_roi_deg requires finite max_deg > min_deg; got ({lo}, {hi})."
                )


@dataclass
class BackgroundConfig(SubConfig):
    """Configuration for Stage 2 / Module 1 background estimation (SNIP & Chebyshev)."""

    method: str = "auto"  # "auto", "snip", or "chebyshev"
    bg_order: Optional[int] = None
    candidate_orders: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    aic_tie_delta: float = 2.0
    points_per_parameter: int = 50
    pass1_cheb_order: int = 4
    max_mask_iter: int = 30
    k_hi: float = 3.0
    k_lo: float = 4.0
    sg_window: int = 21
    sg_order: int = 3
    smooth_residual_window: int = 31
    smooth_residual_order: int = 2
    smooth_residual_threshold: float = 2.0
    dilation_deg: float = 0.05
    uniform_step_rtol: float = 0.05
    min_width_deg: float = 0.05
    min_peak_separation_deg: float = 0.25
    candidate_prominence_sigma: float = 5.0
    min_height_snr: float = 5.0
    kbeta_filtered: Optional[bool] = None
    lambda_primary_A: Optional[float] = None
    kbeta_wavelength_A: Optional[float] = None
    kbeta_positions: Tuple[float, ...] = ()
    snip_half_window: Optional[int] = None
    snip_width_factor: float = 2.0
    snip_width_fractions: Tuple[float, ...] = (0.75, 1.0, 1.25)
    snip_smooth_window: int = 21
    snip_smooth_order: int = 3
    snip_filter_order: int = 2
    snip_bias_trials: int = DEFAULT_SNIP_BIAS_TRIALS
    snip_seed: int = 1729
    snip_min_M: int = 3
    snip_max_M_fraction: float = 0.25
    g_rel_uncertainty: float = 0.03
    q1_sigma_multiplier: float = 3.0
    q2_runs_z_limit: float = 2.0
    acf_max_lag: int = 50
    acf_min_pairs: int = 20
    block_sizes: Tuple[int, ...] = (5, 10, 25, 50)
    g_bias_ratio_threshold: float = 0.70
    gls_mode: str = "auto"
    gls_max_dense_group_pts: int = 500
    gls_toeplitz_shrinkage: float = 0.10
    halt_on_gate_failure: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.method not in {"auto", "snip", "chebyshev"}:
            raise ValueError(
                f"BackgroundConfig.method must be 'auto', 'snip', or 'chebyshev'; "
                f"got {self.method!r}."
            )
        if not self.candidate_orders:
            raise ValueError("candidate_orders must be non-empty.")
        if any(p < 0 for p in self.candidate_orders):
            raise ValueError(
                f"candidate_orders must contain non-negative integers; "
                f"got {self.candidate_orders}."
            )
        if self.bg_order is not None and self.bg_order < 0:
            raise ValueError(f"bg_order must be >= 0 or None; got {self.bg_order}.")
        if self.aic_tie_delta < 0:
            raise ValueError(f"aic_tie_delta must be >= 0; got {self.aic_tie_delta}.")
        if self.points_per_parameter < 1:
            raise ValueError(
                f"points_per_parameter must be >= 1; got {self.points_per_parameter}."
            )
        if self.pass1_cheb_order < 0:
            raise ValueError(
                f"pass1_cheb_order must be >= 0; got {self.pass1_cheb_order}."
            )
        if self.max_mask_iter < 1:
            raise ValueError(f"max_mask_iter must be >= 1; got {self.max_mask_iter}.")
        if self.k_hi <= 0 or self.k_lo <= 0:
            raise ValueError("k_hi and k_lo must be > 0.")
        if self.sg_order < 0 or self.smooth_residual_order < 0 or self.snip_smooth_order < 0:
            raise ValueError("Savitzky-Golay polynomial orders must be >= 0.")
        if self.snip_half_window is not None and self.snip_half_window < 1:
            raise ValueError(
                f"snip_half_window must be >= 1 or None; got {self.snip_half_window}."
            )
        if self.snip_width_factor <= 0:
            raise ValueError(
                f"snip_width_factor must be > 0; got {self.snip_width_factor}."
            )
        if not (0.0 < self.snip_max_M_fraction <= 0.5):
            raise ValueError(
                f"snip_max_M_fraction must be in (0, 0.5]; got {self.snip_max_M_fraction}."
            )
        if self.snip_bias_trials < 0:
            raise ValueError(
                f"snip_bias_trials must be >= 0; got {self.snip_bias_trials}."
            )
        if self.uniform_step_rtol < 0:
            raise ValueError(
                f"uniform_step_rtol must be >= 0; got {self.uniform_step_rtol}."
            )
        if self.acf_max_lag < 1:
            raise ValueError("acf_max_lag must be >= 1.")
        if self.acf_min_pairs < 2:
            raise ValueError("acf_min_pairs must be >= 2.")
        if any(int(size) < 2 for size in self.block_sizes):
            raise ValueError("block_sizes must contain integers >= 2.")
        if not (0.0 < self.g_bias_ratio_threshold <= 1.0):
            raise ValueError("g_bias_ratio_threshold must be in (0, 1].")
        if self.gls_mode not in {"auto", "always", "off"}:
            raise ValueError("gls_mode must be 'auto', 'always', or 'off'.")
        if self.gls_max_dense_group_pts < 1:
            raise ValueError("gls_max_dense_group_pts must be >= 1.")
        if not (0.05 <= self.gls_toeplitz_shrinkage <= 0.50):
            raise ValueError("gls_toeplitz_shrinkage must be in [0.05, 0.50].")
        if self.lambda_primary_A is not None and self.lambda_primary_A <= 0:
            raise ValueError("lambda_primary_A must be > 0 when provided.")
        if self.kbeta_wavelength_A is not None and self.kbeta_wavelength_A <= 0:
            raise ValueError("kbeta_wavelength_A must be > 0 when provided.")


@dataclass
class RadiationConfig(SubConfig):
    """Stage 3 radiation processing controls for Cu K-alpha doublet stripping."""

    kalpha2_mode: str = "auto"  # auto | strip | off | explicit_doublet
    lambda_kalpha1: Optional[float] = None
    lambda_kalpha2: Optional[float] = None
    kalpha2_ratio: float = DEFAULT_KALPHA2_INTENSITY_RATIO
    uniform_step_rtol: float = 0.05
    min_shift_steps: float = 2.0
    default_tube: Optional[str] = "cu"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.kalpha2_mode not in {"auto", "strip", "off", "explicit_doublet"}:
            raise ValueError(
                "kalpha2_mode must be 'auto', 'strip', 'off', or 'explicit_doublet'."
            )
        for name in ("lambda_kalpha1", "lambda_kalpha2"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(float(value)) or float(value) <= 0):
                raise ValueError(f"{name} must be finite and > 0 when provided.")
        if (self.lambda_kalpha1 is None) != (self.lambda_kalpha2 is None):
            raise ValueError("lambda_kalpha1 and lambda_kalpha2 must be provided together.")
        if not math.isfinite(self.kalpha2_ratio) or self.kalpha2_ratio < 0:
            raise ValueError("kalpha2_ratio must be finite and nonnegative.")
        if self.uniform_step_rtol < 0:
            raise ValueError("uniform_step_rtol must be >= 0.")
        if self.min_shift_steps <= 0:
            raise ValueError("min_shift_steps must be > 0.")
        if self.default_tube is not None and self.default_tube.lower() not in TUBE_WAVELENGTHS_ANGSTROM:
            raise ValueError(
                f"default_tube must be one of {sorted(TUBE_WAVELENGTHS_ANGSTROM)} or None; "
                f"got {self.default_tube!r}."
            )


@dataclass
class DetectionConfig(SubConfig):
    """Stage 4 detection-only smoothing and peak-search controls."""

    w_min_deg: Optional[float] = None
    default_w_min_deg: float = 0.05
    sg_window: Optional[int] = None
    sg_polyorder: int = 3
    snr_threshold: Optional[float] = None
    prominence_snr_threshold: float = 0.0
    prominence_window_deg: float = 2.5
    false_alarm_rate: float = DEFAULT_FALSE_ALARM_RATE
    n_sim: int = DEFAULT_N_SIM
    seed: int = 42
    k_min: float = 2.0
    k_max: float = 15.0
    k_step: float = 0.05
    uniform_step_rtol: float = 0.05

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.w_min_deg is not None and self.w_min_deg <= 0:
            raise ValueError("w_min_deg must be > 0 when provided.")
        if self.default_w_min_deg <= 0:
            raise ValueError("default_w_min_deg must be > 0.")
        if self.sg_window is not None and self.sg_window < 1:
            raise ValueError("sg_window must be >= 1 or None.")
        if self.sg_polyorder < 0:
            raise ValueError("sg_polyorder must be >= 0.")
        if self.snr_threshold is not None and (
            not math.isfinite(self.snr_threshold) or self.snr_threshold < 0
        ):
            raise ValueError("snr_threshold must be finite and >= 0 or None.")
        if self.prominence_snr_threshold < 0:
            raise ValueError("Detection SNR thresholds must be nonnegative.")
        if self.prominence_window_deg <= 0:
            raise ValueError("prominence_window_deg must be > 0.")
        if not (0.0 < self.false_alarm_rate < 1.0):
            raise ValueError("false_alarm_rate must be between 0 and 1.")
        if self.n_sim < 1:
            raise ValueError("n_sim must be >= 1.")
        if not (self.k_min >= 0 and self.k_max > self.k_min and self.k_step > 0):
            raise ValueError("Require 0 <= k_min < k_max and k_step > 0.")
        if self.uniform_step_rtol < 0:
            raise ValueError("uniform_step_rtol must be >= 0.")


@dataclass
class FittingConfig(SubConfig):
    """Stage 5 joint symmetric pseudo-Voigt fitting and GLS whitening controls."""

    half_width_factor: float = 4.0
    gamma_upper_factor: float = 3.0
    background_aic_delta: float = 2.0
    fit_local_background: bool = True
    bound_tol: float = 1e-6
    resolution_floor_deg: Optional[float] = None
    fit_unresolved: bool = True
    uniform_step_rtol: float = 0.05

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not math.isfinite(self.half_width_factor) or self.half_width_factor <= 0:
            raise ValueError("half_width_factor must be finite and > 0.")
        if not math.isfinite(self.gamma_upper_factor) or self.gamma_upper_factor <= 1:
            raise ValueError("gamma_upper_factor must be finite and > 1.")
        if not math.isfinite(self.background_aic_delta) or self.background_aic_delta < 0:
            raise ValueError("background_aic_delta must be finite and >= 0.")
        if not math.isfinite(self.bound_tol) or self.bound_tol < 0:
            raise ValueError("bound_tol must be finite and >= 0.")
        if self.resolution_floor_deg is not None and (
            not math.isfinite(self.resolution_floor_deg) or self.resolution_floor_deg <= 0
        ):
            raise ValueError("resolution_floor_deg must be finite and > 0 when provided.")
        if not math.isfinite(self.uniform_step_rtol) or self.uniform_step_rtol < 0:
            raise ValueError("uniform_step_rtol must be finite and >= 0.")


@dataclass
class GeometryConfig(SubConfig):
    """Stage 4a / Module 4 Bragg geometry controls.

    Scherrer / Williamson-Hall broadening parameters are intentionally postponed.
    """

    wavelength_angstrom: Optional[float] = None
    goniometer_radius_mm: Optional[float] = None
    assumed_R_mm: Optional[float] = 240.0
    default_tube: Optional[str] = "cu"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.wavelength_angstrom is not None and (
            not math.isfinite(self.wavelength_angstrom) or self.wavelength_angstrom <= 0
        ):
            raise ValueError("wavelength_angstrom must be finite and > 0 when provided.")
        if self.goniometer_radius_mm is not None and (
            not math.isfinite(self.goniometer_radius_mm) or self.goniometer_radius_mm <= 0
        ):
            raise ValueError("goniometer_radius_mm must be finite and > 0 when provided.")
        if self.assumed_R_mm is not None and (
            not math.isfinite(self.assumed_R_mm) or self.assumed_R_mm <= 0
        ):
            raise ValueError("assumed_R_mm must be finite and > 0 when provided.")
        if self.default_tube is not None and self.default_tube.lower() not in TUBE_WAVELENGTHS_ANGSTROM:
            raise ValueError(
                f"default_tube must be one of {sorted(TUBE_WAVELENGTHS_ANGSTROM)} or None; "
                f"got {self.default_tube!r}."
            )


@dataclass
class StandardSpec(SubConfig):
    """Reference line specification for an external calibration standard (e.g., LaB6)."""

    name: str
    reference_d_angstrom: Optional[Tuple[float, ...]] = None
    reference_two_theta_deg: Optional[Tuple[float, ...]] = None
    hkl_labels: Optional[Tuple[str, ...]] = None
    wavelength_angstrom: Optional[float] = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("StandardSpec.name must be a non-empty string.")
        has_d = self.reference_d_angstrom is not None
        has_tt = self.reference_two_theta_deg is not None
        if not has_d and not has_tt:
            raise ValueError(
                "StandardSpec requires either reference_d_angstrom or reference_two_theta_deg."
            )
        if has_d:
            d_vals = tuple(self.reference_d_angstrom)  # type: ignore[arg-type]
            if len(d_vals) == 0:
                raise ValueError("reference_d_angstrom must be non-empty.")
            if any(not math.isfinite(float(v)) or float(v) <= 0.0 for v in d_vals):
                raise ValueError("reference_d_angstrom must contain finite positive values.")
        if has_tt:
            tt_vals = tuple(self.reference_two_theta_deg)  # type: ignore[arg-type]
            if len(tt_vals) == 0:
                raise ValueError("reference_two_theta_deg must be non-empty.")
            if any(
                not math.isfinite(float(v)) or not (0.0 < float(v) < 180.0)
                for v in tt_vals
            ):
                raise ValueError(
                    "reference_two_theta_deg must contain finite angles in (0, 180)."
                )
        if has_d and has_tt:
            if len(self.reference_d_angstrom) != len(self.reference_two_theta_deg):  # type: ignore[arg-type]
                raise ValueError(
                    "reference_d_angstrom and reference_two_theta_deg must have equal length."
                )
        if self.hkl_labels is not None:
            ref_len = (
                len(self.reference_two_theta_deg)  # type: ignore[arg-type]
                if has_tt
                else len(self.reference_d_angstrom)  # type: ignore[arg-type]
            )
            if len(self.hkl_labels) != ref_len:
                raise ValueError(
                    "hkl_labels length must match reference line list length."
                )
        if self.wavelength_angstrom is not None and (
            not math.isfinite(self.wavelength_angstrom) or self.wavelength_angstrom <= 0.0
        ):
            raise ValueError("wavelength_angstrom must be finite and > 0 when provided.")


@dataclass
class CalibrationConfig(SubConfig):
    """Stage 4b / Optional Module 5 external standard calibration controls."""

    standard_path: Optional[str] = None
    standard_spec: Optional[StandardSpec] = None
    match_tol_deg: float = 0.35
    min_matched_peaks_zero: int = 2
    min_matched_peaks_caglioti_3param: int = 4
    min_matched_peaks_caglioti_2param: int = 3
    use_weighted_fit: bool = True

    def __post_init__(self) -> None:
        self.validate()

    @property
    def is_enabled(self) -> bool:
        """Calibration runs only when both a standard scan path and spec are supplied."""
        return (self.standard_path is not None) and (self.standard_spec is not None)

    def validate(self) -> None:
        if self.standard_path is not None and not str(self.standard_path).strip():
            raise ValueError("standard_path must be non-empty when provided.")
        if self.standard_spec is not None:
            self.standard_spec.validate()
        if not math.isfinite(self.match_tol_deg) or self.match_tol_deg <= 0.0:
            raise ValueError("match_tol_deg must be finite and > 0.")
        if self.min_matched_peaks_zero < 1:
            raise ValueError("min_matched_peaks_zero must be >= 1.")
        if self.min_matched_peaks_caglioti_2param < 2:
            raise ValueError("min_matched_peaks_caglioti_2param must be >= 2.")
        if self.min_matched_peaks_caglioti_3param < max(
            3, self.min_matched_peaks_caglioti_2param
        ):
            raise ValueError(
                "min_matched_peaks_caglioti_3param must be >= max(3, min_matched_peaks_caglioti_2param)."
            )


@dataclass
class DiagnosticsConfig(SubConfig):
    """Configuration for Stage 4c / Module 6a diagnostics and validation."""

    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not self.schema_version or not isinstance(self.schema_version, str):
            raise ValueError("schema_version must be a non-empty string.")


@dataclass
class ExportConfig(SubConfig):
    """Configuration for Stage 4c / Module 6b CSV export and round-trip checks."""

    schema_version: str = SCHEMA_VERSION
    none_marker: str = ""
    roundtrip_rel_tol: float = 1e-12

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not self.schema_version or not isinstance(self.schema_version, str):
            raise ValueError("schema_version must be a non-empty string.")
        if not (0.0 < self.roundtrip_rel_tol <= 1e-6):
            raise ValueError("roundtrip_rel_tol must be in (0, 1e-6].")


@dataclass
class ToolkitConfig:
    """Top-level configuration container for the XRD toolkit pipeline."""

    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    metadata: MetadataConfig = field(default_factory=MetadataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    radiation: RadiationConfig = field(default_factory=RadiationConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    fitting: FittingConfig = field(default_factory=FittingConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    schema_version: str = SCHEMA_VERSION
    verbose_gates: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        self.ingestion.validate()
        self.metadata.validate()
        self.preprocessing.validate()
        self.background.validate()
        self.radiation.validate()
        self.detection.validate()
        self.fitting.validate()
        self.geometry.validate()
        self.calibration.validate()
        self.diagnostics.validate()
        self.export.validate()
        if not self.schema_version or not isinstance(self.schema_version, str):
            raise ValueError("ToolkitConfig.schema_version must be a non-empty string.")

    @property
    def is_rebinned_or_smoothed(self) -> Optional[bool]:
        """Backward-compatible derived processing flag from metadata status."""
        return self.metadata.is_rebinned_or_smoothed

    @property
    def scan_processing_status(self) -> str:
        """Convenience read-only view of ``metadata.scan_processing_status``."""
        return self.metadata.scan_processing_status


@dataclass(frozen=True)
class GateResult:
    """Immutable record of a single quality-control gate evaluation."""

    id: str
    description: str
    observed: Any
    criterion: str
    passed: Optional[bool]
    diagnostics: str = ""
    status: str = "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "observed": self.observed,
            "criterion": self.criterion,
            "passed": self.passed,
            "diagnostics": self.diagnostics,
            "status": self.status,
        }


class GateRegistry:
    """Thread-safe, per-run registry of quality-control gate evaluations."""

    def __init__(self, *, verbose: bool = True) -> None:
        self._lock = threading.RLock()
        self._records: list[GateResult] = []
        self.verbose = verbose

    @property
    def records(self) -> tuple[GateResult, ...]:
        """Return an immutable snapshot of all recorded gate results."""
        with self._lock:
            return tuple(self._records)

    def all_records(self) -> tuple[GateResult, ...]:
        """Return an immutable snapshot of all recorded gate results."""
        return self.records

    def get(self, gate_id: str) -> Optional[GateResult]:
        """Return the most recently recorded gate result matching ``gate_id``, or None."""
        with self._lock:
            for rec in reversed(self._records):
                if rec.id == gate_id:
                    return rec
        return None

    @property
    def all_passed(self) -> bool:
        """Return True when no recorded gate failed; N/A gates are excluded."""
        with self._lock:
            return all(r.status != "FAIL" for r in self._records)

    @property
    def failed_gates(self) -> tuple[GateResult, ...]:
        """Return an immutable snapshot of all failed gate results."""
        with self._lock:
            return tuple(r for r in self._records if r.status == "FAIL")

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    def to_dicts(self) -> list[dict[str, Any]]:
        """Return a thread-safe snapshot serialized as plain dictionaries."""
        with self._lock:
            return [r.to_dict() for r in self._records]

    def clear(self) -> None:
        """Remove all recorded gates from this registry instance."""
        with self._lock:
            self._records.clear()

    def gate(
        self,
        gate_id: str,
        description: str,
        observed: Any,
        criterion_text: str,
        passed: Optional[bool],
        diagnostics: str = "",
        *,
        halt_on_fail: bool = True,
    ) -> GateResult:
        """
        Record a gate result, optionally print a status line, and halt on failure.

        Raises:
            GateHalt: When ``passed`` is False and ``halt_on_fail`` is True.
        """
        passed_bool = None if passed is None else bool(passed)
        status = "NOT_APPLICABLE" if passed_bool is None else ("PASS" if passed_bool else "FAIL")
        result = GateResult(
            id=gate_id,
            description=description,
            observed=observed,
            criterion=criterion_text,
            passed=passed_bool,
            diagnostics=diagnostics,
            status=status,
        )

        with self._lock:
            self._records.append(result)

        if self.verbose:
            print(
                f"{gate_id:6s} | {description:35s} | "
                f"{str(observed):15s} | {criterion_text:15s} | {status}"
            )
            if status == "FAIL" and diagnostics:
                print(f"\n--- DIAGNOSTICS FOR {gate_id} ---")
                print(diagnostics)
                print("---------------------------------\n")

        if status == "FAIL" and halt_on_fail:
            raise GateHalt(f"Pipeline halted at gate {gate_id}: {description}")

        return result
