"""Stage 4a / Module 4: Metadata-gated Bragg geometry and error propagation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .config import GateRegistry, GeometryConfig, ToolkitConfig
from .constants import TUBE_WAVELENGTHS_ANGSTROM, radiation_matches_tube


@dataclass(frozen=True)
class GeometryPeak:
    """Bragg geometry outputs for a single fitted peak."""

    group_id: int
    two_theta_obs_deg: float
    two_theta_corr_deg: float
    sigma_two_theta_deg: Optional[float]
    d_spacing_angstrom: Optional[float]
    sigma_d_angstrom: Optional[float]
    sigma_d_unscaled_angstrom: Optional[float]


@dataclass(frozen=True)
class GeometryResult:
    """Top-level geometry outputs with explicit wavelength, zero-shift, and radius provenance."""

    peaks: tuple[GeometryPeak, ...]
    wavelength_angstrom: Optional[float]
    wavelength_source: str
    zero_shift_deg: Optional[float]
    sigma_zero_deg: Optional[float]
    goniometer_radius_mm: Optional[float]
    radius_source: str
    d_computed: bool
    warnings: tuple[str, ...]


def _geometry_config(config: Optional[Any]) -> GeometryConfig:
    if config is None:
        return GeometryConfig()
    if isinstance(config, ToolkitConfig):
        return config.geometry
    if isinstance(config, GeometryConfig):
        config.validate()
        return config
    candidate = getattr(config, "geometry", None)
    if isinstance(candidate, GeometryConfig):
        candidate.validate()
        return candidate
    raise TypeError("config must be GeometryConfig, ToolkitConfig, or None.")


def _meta_value(parsed_metadata: Optional[Any], key: str) -> Optional[float]:
    if parsed_metadata is None:
        return None
    if isinstance(parsed_metadata, Mapping):
        value = parsed_metadata.get(key)
    else:
        value = getattr(parsed_metadata, key, None)
    if value is None:
        return None
    val = float(value)
    if not math.isfinite(val):
        return None
    return val


def _meta_str(parsed_metadata: Optional[Any], key: str) -> Optional[str]:
    if parsed_metadata is None:
        return None
    if isinstance(parsed_metadata, Mapping):
        value = parsed_metadata.get(key)
    else:
        value = getattr(parsed_metadata, key, None)
    if value is None:
        return None
    return str(value)


_UNSET_TUBE: Any = object()


def _resolve_default_tube(config: Optional[Any], default_tube: Any) -> Optional[str]:
    tube = default_tube if default_tube is not _UNSET_TUBE else getattr(config, "default_tube", "cu")
    if tube is None:
        return None
    key = str(tube).strip().lower()
    if key not in TUBE_WAVELENGTHS_ANGSTROM:
        raise ValueError(
            f"default_tube must be one of {sorted(TUBE_WAVELENGTHS_ANGSTROM)} or None; got {tube!r}."
        )
    return key


def resolve_wavelength_angstrom(
    config: Optional[Any],
    parsed_metadata: Optional[Any] = None,
    *,
    default_tube: Any = _UNSET_TUBE,
) -> tuple[Optional[float], str]:
    """Resolve wavelength with priority: explicit config > radiation config > parsed metadata
    > default_tube fallback > None."""
    geom_cfg = _geometry_config(config)
    if geom_cfg.wavelength_angstrom is not None:
        lam = float(geom_cfg.wavelength_angstrom)
        if not math.isfinite(lam) or lam <= 0.0:
            raise ValueError("wavelength_angstrom must be finite and positive.")
        return lam, "explicit"

    rad_cfg = getattr(config, "radiation", None)
    if rad_cfg is not None:
        for attr in ("lambda_kalpha1", "k_alpha1_angstrom"):
            val = getattr(rad_cfg, attr, None)
            if val is not None:
                lam = float(val)
                if not math.isfinite(lam) or lam <= 0.0:
                    raise ValueError(f"radiation.{attr} must be finite and positive.")
                return lam, "explicit"

    for key in ("wavelength_angstrom", "k_alpha1_angstrom", "lambda_kalpha1"):
        val = _meta_value(parsed_metadata, key)
        if val is not None and val > 0.0:
            return val, "parsed"

    # A lone secondary-line wavelength (e.g. only K-alpha2) contradicts the
    # tube default; leave the primary wavelength unresolved rather than assume.
    for key in ("k_alpha2_angstrom", "lambda_kalpha2"):
        if _meta_value(parsed_metadata, key) is not None:
            return None, "none"

    tube_key = _resolve_default_tube(config, default_tube)
    if tube_key is not None:
        rad_meta = _meta_str(parsed_metadata, "radiation")
        if radiation_matches_tube(rad_meta, tube_key):
            return float(TUBE_WAVELENGTHS_ANGSTROM[tube_key][0]), f"assumed_{tube_key}_default"

    return None, "none"


def resolve_goniometer_radius_mm(
    config: Optional[Any], parsed_metadata: Optional[Any] = None
) -> tuple[Optional[float], str]:
    """Prefer explicit/parsed ``goniometer_radius_mm`` over ``assumed_R_mm``."""
    geom_cfg = _geometry_config(config)
    if geom_cfg.goniometer_radius_mm is not None:
        val = float(geom_cfg.goniometer_radius_mm)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("goniometer_radius_mm must be finite and positive.")
        return val, "explicit_or_parsed"

    parsed_r = _meta_value(parsed_metadata, "goniometer_radius_mm")
    if parsed_r is not None and parsed_r > 0.0:
        return parsed_r, "explicit_or_parsed"

    if geom_cfg.assumed_R_mm is not None:
        val = float(geom_cfg.assumed_R_mm)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("assumed_R_mm must be finite and positive.")
        return val, "assumed_fallback"

    return None, "none"


def compute_d_spacing_and_sigma(
    two_theta_obs_deg: float,
    sigma_two_theta_deg: Optional[float],
    sigma_two_theta_unscaled_deg: Optional[float],
    wavelength_angstrom: Optional[float],
    zero_shift_deg: Optional[float] = None,
    sigma_zero_deg: Optional[float] = None,
) -> tuple[float, Optional[float], Optional[float], Optional[float]]:
    """Compute Bragg d-spacing and propagated ``sigma_d`` (Birge-scaled and unscaled).

    Retains the exact Stage 5 convention:
        two_theta_corr = two_theta_obs - zero_shift_deg   (if calibrated)
        d = lambda / (2 * sin(theta))
        sigma_d = |d * cot(theta) * (pi / 360) * sqrt(sigma_2theta^2 + sigma_zero^2)|
    """
    obs = float(two_theta_obs_deg)
    two_theta_corr_deg = obs - float(zero_shift_deg) if zero_shift_deg is not None else obs

    if wavelength_angstrom is None:
        return two_theta_corr_deg, None, None, None

    lam = float(wavelength_angstrom)
    if not math.isfinite(lam) or lam <= 0.0:
        raise ValueError("wavelength_angstrom must be finite and positive.")

    if not (0.0 < two_theta_corr_deg < 180.0):
        return two_theta_corr_deg, None, None, None

    theta_rad = math.radians(two_theta_corr_deg / 2.0)
    sin_t = math.sin(theta_rad)
    cos_t = math.cos(theta_rad)
    if sin_t <= 0.0:
        return two_theta_corr_deg, None, None, None

    d_ang = lam / (2.0 * sin_t)
    sig_zero = (
        float(sigma_zero_deg)
        if sigma_zero_deg is not None and math.isfinite(float(sigma_zero_deg))
        else 0.0
    )

    def _prop_sigma_d(sig_2t_deg: Optional[float]) -> Optional[float]:
        if sig_2t_deg is None:
            return None
        s2t = float(sig_2t_deg)
        if not math.isfinite(s2t) or s2t < 0.0:
            return None
        sig_2t_tot_deg = math.hypot(s2t, sig_zero)
        sig_theta_rad = 0.5 * math.radians(sig_2t_tot_deg)
        return float(abs(d_ang * (cos_t / sin_t) * sig_theta_rad))

    sigma_d = _prop_sigma_d(sigma_two_theta_deg)
    sigma_d_unscaled = _prop_sigma_d(sigma_two_theta_unscaled_deg)
    return two_theta_corr_deg, float(d_ang), sigma_d, sigma_d_unscaled


def compute_geometry(
    fit_result: Any,
    config: Optional[Any] = None,
    calibration_result: Optional[Any] = None,
    parsed_metadata: Optional[Any] = None,
    registry: Optional[GateRegistry] = None,
    *,
    default_tube: Any = _UNSET_TUBE,
) -> GeometryResult:
    """Compute Bragg d-spacings and propagated uncertainties from a ``FitResult``."""
    warnings: list[str] = []
    lam, lam_src = resolve_wavelength_angstrom(
        config, parsed_metadata, default_tube=default_tube
    )
    radius_mm, radius_src = resolve_goniometer_radius_mm(config, parsed_metadata)

    if lam is None:
        warnings.append("WAVELENGTH_MISSING_D_SKIPPED")
    elif lam_src.startswith("assumed_") and lam_src.endswith("_default"):
        tube_tag = lam_src[len("assumed_") : -len("_default")].upper()
        warnings.append(f"WAVELENGTH_ASSUMED_{tube_tag}_FALLBACK")
    if radius_src == "assumed_fallback":
        warnings.append("GONIOMETER_RADIUS_ASSUMED_FALLBACK")

    if calibration_result is not None and bool(getattr(calibration_result, "calibrated", False)):
        zero_shift_deg: Optional[float] = float(calibration_result.zero_shift_deg)
        sz_raw = getattr(calibration_result, "sigma_zero_deg", None)
        sigma_zero_deg: Optional[float] = float(sz_raw) if sz_raw is not None else None
    else:
        zero_shift_deg = None
        sigma_zero_deg = None
        warnings.append("UNCALIBRATED_ZERO_SHIFT_NONE")

    if lam_src.startswith("assumed_") and lam_src.endswith("_default"):
        tube_tag = lam_src[len("assumed_") : -len("_default")].capitalize()
        q6_criterion = f"assumed {tube_tag} default wavelength"
    else:
        q6_criterion = "explicit or parsed wavelength"

    geom_peaks: list[GeometryPeak] = []
    for pk in fit_result.peaks:
        tt_corr, d_ang, sig_d, sig_d_unsc = compute_d_spacing_and_sigma(
            two_theta_obs_deg=pk.two_theta_deg,
            sigma_two_theta_deg=pk.sigma_two_theta,
            sigma_two_theta_unscaled_deg=pk.sigma_two_theta_unscaled,
            wavelength_angstrom=lam,
            zero_shift_deg=zero_shift_deg,
            sigma_zero_deg=sigma_zero_deg,
        )
        geom_peaks.append(
            GeometryPeak(
                group_id=pk.group_id,
                two_theta_obs_deg=float(pk.two_theta_deg),
                two_theta_corr_deg=tt_corr,
                sigma_two_theta_deg=pk.sigma_two_theta,
                d_spacing_angstrom=d_ang,
                sigma_d_angstrom=sig_d,
                sigma_d_unscaled_angstrom=sig_d_unsc,
            )
        )

    if registry is not None:
        registry.gate(
            "Q6_GEOMETRY",
            "Bragg geometry & d-spacing",
            f"d_computed={lam is not None}",
            q6_criterion,
            True if lam is not None else None,
            (
                f"wavelength_angstrom={lam}, wavelength_source={lam_src}, "
                f"zero_shift_deg={zero_shift_deg}, goniometer_radius_mm={radius_mm}, "
                f"radius_source={radius_src}, n_peaks={len(geom_peaks)}"
            ),
            halt_on_fail=False,
        )

    return GeometryResult(
        peaks=tuple(geom_peaks),
        wavelength_angstrom=lam,
        wavelength_source=lam_src,
        zero_shift_deg=zero_shift_deg,
        sigma_zero_deg=sigma_zero_deg,
        goniometer_radius_mm=radius_mm,
        radius_source=radius_src,
        d_computed=(lam is not None),
        warnings=tuple(warnings),
    )


@dataclass(frozen=True)
class MicrostructurePeak:
    """Per-peak Scherrer crystallite-size estimate using Gaussian instrumental subtraction."""

    peak_id: int
    two_theta_corr_deg: float
    fwhm_obs_deg: float
    fwhm_inst_deg: float
    beta_sample_deg: float
    d_scherrer_nm: Optional[float]
    # True when the peak is excluded from the Williamson-Hall regression.
    # Overloaded: also True for peaks excluded by phase filtering (in_phase=False),
    # not only instrument-limited peaks — see in_phase to distinguish.
    excluded_from_wh: bool
    in_phase: bool = True
    phase_target_deg: Optional[float] = None
    phase_residual_deg: Optional[float] = None


@dataclass(frozen=True)
class MicrostructureResult:
    """Scherrer and Williamson-Hall microstructure outputs (Gaussian quadrature v1)."""

    computed: bool
    k_scherrer: float
    wavelength_angstrom: Optional[float]
    peaks: tuple[MicrostructurePeak, ...]
    n_broadened_peaks: int
    wh_computed: bool
    wh_d_nm: Optional[float]
    wh_microstrain: Optional[float]
    wh_intercept: Optional[float]
    wh_r_squared: Optional[float]
    warnings: tuple[str, ...]
    phase_targets_deg: Optional[tuple[float, ...]] = None
    phase_tol_deg: Optional[float] = None
    all_peaks: bool = False
    n_phase_matched: int = 0
    n_phase_excluded: int = 0
    unmatched_targets_deg: tuple[float, ...] = ()


def _validate_phase_targets(
    phase_targets_deg: Sequence[float],
    phase_tol_deg: float,
) -> tuple[tuple[float, ...], float]:
    """Validate and sort user-supplied phase target 2theta angles (deg) and tolerance."""
    if isinstance(phase_tol_deg, bool):
        raise ValueError("phase_tol_deg must be finite and positive.")
    tol = float(phase_tol_deg)
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError("phase_tol_deg must be finite and positive.")

    if isinstance(phase_targets_deg, (str, bytes)):
        raise ValueError(
            "phase_targets_deg must be a sequence of finite 2theta angles in (0, 180) deg."
        )
    try:
        raw_items = list(phase_targets_deg)
    except TypeError as exc:
        raise ValueError(
            "phase_targets_deg must be a sequence of finite 2theta angles in (0, 180) deg."
        ) from exc
    if not raw_items:
        raise ValueError("phase_targets_deg must be non-empty.")

    parsed: list[float] = []
    for item in raw_items:
        if isinstance(item, bool):
            raise ValueError(f"phase_targets_deg contains non-numeric value {item!r}.")
        try:
            val = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"phase_targets_deg contains non-numeric value {item!r}."
            ) from exc
        if not math.isfinite(val) or not (0.0 < val < 180.0):
            raise ValueError(
                f"phase_targets_deg entries must be finite angles in (0, 180) deg; got {item!r}."
            )
        parsed.append(val)

    parsed.sort()
    for i in range(1, len(parsed)):
        if abs(parsed[i] - parsed[i - 1]) <= 1e-9:
            raise ValueError(
                f"phase_targets_deg contains duplicate angle {parsed[i]:g} deg."
            )
    return tuple(parsed), tol


def _match_peaks_to_targets(
    geom_peaks: Sequence[Any],
    targets_deg: tuple[float, ...],
    tol_deg: float,
) -> tuple[dict[int, tuple[float, float]], tuple[float, ...], list[int]]:
    """Greedily match zero-shift-corrected peak angles to target 2theta lines (1-to-1)."""
    candidates: list[tuple[float, int, int]] = []
    valid_obs: list[tuple[int, float]] = []
    for obs_idx, gpk in enumerate(geom_peaks):
        tt_corr = float(gpk.two_theta_corr_deg)
        if not math.isfinite(tt_corr) or not (0.0 < tt_corr < 180.0):
            continue
        valid_obs.append((obs_idx, tt_corr))
        for tgt_idx, tgt in enumerate(targets_deg):
            dist = abs(tt_corr - tgt)
            if dist <= tol_deg:
                candidates.append((dist, obs_idx, tgt_idx))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    used_obs: set[int] = set()
    used_tgt: set[int] = set()
    matched: dict[int, tuple[float, float]] = {}

    for _, obs_idx, tgt_idx in candidates:
        if obs_idx in used_obs or tgt_idx in used_tgt:
            continue
        used_obs.add(obs_idx)
        used_tgt.add(tgt_idx)
        tgt = targets_deg[tgt_idx]
        tt_corr = float(geom_peaks[obs_idx].two_theta_corr_deg)
        matched[obs_idx] = (tgt, tt_corr - tgt)

    unmatched_targets = tuple(
        tgt for idx, tgt in enumerate(targets_deg) if idx not in used_tgt
    )
    near_miss_limit = 2.0 * tol_deg
    near_misses = [
        obs_idx
        for obs_idx, tt_corr in valid_obs
        if obs_idx not in used_obs
        and any(abs(tt_corr - tgt) <= near_miss_limit for tgt in targets_deg)
    ]
    return matched, unmatched_targets, near_misses


def compute_scherrer_or_wh(
    fit_result: Any,
    geom_result: Any,
    cal_result: Any,
    *,
    k_scherrer: float = 0.9,
    phase_targets_deg: Optional[Sequence[float]] = None,
    phase_tol_deg: float = 0.25,
    all_peaks: bool = False,
    scan_range_deg: Optional[tuple[float, float]] = None,
) -> MicrostructureResult:
    """Compute Scherrer crystallite size and Williamson-Hall strain/size (Gaussian quadrature).

    When ``phase_targets_deg`` is ``None``, ``all_peaks=True`` is required;
    omitting both raises ``ValueError``.
    """
    k_val = float(k_scherrer)
    if not math.isfinite(k_val) or k_val <= 0.0:
        raise ValueError("k_scherrer must be finite and positive.")

    if phase_targets_deg is not None and all_peaks:
        raise ValueError("Cannot specify both phase_targets_deg and all_peaks=True.")
    if phase_targets_deg is None and not all_peaks:
        raise ValueError(
            "compute_scherrer_or_wh requires phase_targets_deg=[...] or all_peaks=True; "
            "see CLI --phase / --all-peaks"
        )

    targets: Optional[tuple[float, ...]] = None
    tol_used: Optional[float] = None
    if phase_targets_deg is not None:
        targets, tol_used = _validate_phase_targets(phase_targets_deg, phase_tol_deg)

    scan_bounds: Optional[tuple[float, float]] = None
    if scan_range_deg is not None:
        if len(scan_range_deg) != 2:
            raise ValueError("scan_range_deg must be a 2-tuple (min_deg, max_deg).")
        lo, hi = float(scan_range_deg[0]), float(scan_range_deg[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or not (hi > lo):
            raise ValueError(
                f"scan_range_deg requires finite max_deg > min_deg; got ({lo}, {hi})."
            )
        scan_bounds = (lo, hi)

    lam_a = getattr(geom_result, "wavelength_angstrom", None)
    if (
        cal_result is None
        or not bool(getattr(cal_result, "calibrated", False))
        or str(getattr(cal_result, "caglioti_model", "NONE")) == "NONE"
    ):
        return MicrostructureResult(
            computed=False,
            k_scherrer=k_val,
            wavelength_angstrom=lam_a,
            peaks=(),
            n_broadened_peaks=0,
            wh_computed=False,
            wh_d_nm=None,
            wh_microstrain=None,
            wh_intercept=None,
            wh_r_squared=None,
            warnings=("MICROSTRUCTURE_SKIPPED_NO_CAGLIOTI_CALIBRATION",),
            phase_targets_deg=targets,
            phase_tol_deg=tol_used,
            all_peaks=bool(all_peaks),
        )

    if lam_a is None or not math.isfinite(float(lam_a)) or float(lam_a) <= 0.0:
        return MicrostructureResult(
            computed=False,
            k_scherrer=k_val,
            wavelength_angstrom=None,
            peaks=(),
            n_broadened_peaks=0,
            wh_computed=False,
            wh_d_nm=None,
            wh_microstrain=None,
            wh_intercept=None,
            wh_r_squared=None,
            warnings=("MICROSTRUCTURE_SKIPPED_NO_WAVELENGTH",),
            phase_targets_deg=targets,
            phase_tol_deg=tol_used,
            all_peaks=bool(all_peaks),
        )

    fit_peaks = tuple(getattr(fit_result, "peaks", ()) or ())
    geom_peaks = tuple(getattr(geom_result, "peaks", ()) or ())
    if len(fit_peaks) != len(geom_peaks):
        raise ValueError(
            f"fit_result.peaks ({len(fit_peaks)}) and geom_result.peaks ({len(geom_peaks)}) "
            "must have matching lengths."
        )

    warnings: list[str] = []
    matched_by_idx: Optional[dict[int, tuple[float, float]]] = None
    unmatched_targets: tuple[float, ...] = ()
    if targets is not None:
        assert tol_used is not None
        if scan_bounds is not None and any(
            tgt < scan_bounds[0] or tgt > scan_bounds[1] for tgt in targets
        ):
            warnings.append("PHASE_TARGETS_OUTSIDE_SCAN_RANGE")
        matched_by_idx, unmatched_targets, near_misses = _match_peaks_to_targets(
            geom_peaks, targets, tol_used
        )
        if not matched_by_idx:
            warnings.append("PHASE_WAVELENGTH_OR_ASSIGNMENT_MISMATCH")
        if unmatched_targets:
            warnings.append("PHASE_TARGET_NOT_FOUND")
        if near_misses:
            warnings.append("PHASE_NEAR_MISS_PEAK_EXCLUDED")
        n_phase_matched = len(matched_by_idx)
        n_phase_excluded = len(fit_peaks) - n_phase_matched
    else:
        n_phase_matched = len(fit_peaks)
        n_phase_excluded = 0

    lam_nm = float(lam_a) / 10.0
    micro_peaks: list[MicrostructurePeak] = []
    wh_x: list[float] = []
    wh_y: list[float] = []
    any_inst_limited = False

    for idx, (fpk, gpk) in enumerate(zip(fit_peaks, geom_peaks)):
        tt_corr = float(gpk.two_theta_corr_deg)
        fwhm_obs_deg = float(fpk.fwhm_deg)
        if matched_by_idx is not None:
            match_info = matched_by_idx.get(idx)
            if match_info is None:
                micro_peaks.append(
                    MicrostructurePeak(
                        peak_id=idx,
                        two_theta_corr_deg=tt_corr,
                        fwhm_obs_deg=fwhm_obs_deg,
                        fwhm_inst_deg=0.0,
                        beta_sample_deg=0.0,
                        d_scherrer_nm=None,
                        excluded_from_wh=True,
                        in_phase=False,
                        phase_target_deg=None,
                        phase_residual_deg=None,
                    )
                )
                continue
            target_deg, resid_deg = match_info
        else:
            target_deg, resid_deg = None, None

        if not math.isfinite(tt_corr) or not math.isfinite(fwhm_obs_deg) or not (0.0 < tt_corr < 180.0):
            any_inst_limited = True
            micro_peaks.append(
                MicrostructurePeak(
                    peak_id=idx,
                    two_theta_corr_deg=tt_corr,
                    fwhm_obs_deg=fwhm_obs_deg,
                    fwhm_inst_deg=0.0,
                    beta_sample_deg=0.0,
                    d_scherrer_nm=None,
                    excluded_from_wh=True,
                    in_phase=True,
                    phase_target_deg=target_deg,
                    phase_residual_deg=resid_deg,
                )
            )
            continue
        fwhm_inst_deg = float(cal_result.predict_H_inst(tt_corr))
        fwhm_obs_rad = math.radians(fwhm_obs_deg)
        fwhm_inst_rad = math.radians(fwhm_inst_deg)
        diff_sq = fwhm_obs_rad * fwhm_obs_rad - fwhm_inst_rad * fwhm_inst_rad

        if (
            not math.isfinite(tt_corr)
            or not math.isfinite(fwhm_obs_deg)
            or not math.isfinite(fwhm_inst_deg)
            or not math.isfinite(diff_sq)
            or diff_sq <= 0.0
            or not (0.0 < tt_corr < 180.0)
        ):
            any_inst_limited = True
            micro_peaks.append(
                MicrostructurePeak(
                    peak_id=idx,
                    two_theta_corr_deg=tt_corr,
                    fwhm_obs_deg=fwhm_obs_deg,
                    fwhm_inst_deg=0.0,
                    beta_sample_deg=0.0,
                    d_scherrer_nm=None,
                    excluded_from_wh=True,
                    in_phase=True,
                    phase_target_deg=target_deg,
                    phase_residual_deg=resid_deg,
                )
            )
            continue

        beta_rad = math.sqrt(diff_sq)
        beta_deg = math.degrees(beta_rad)
        theta_rad = math.radians(tt_corr / 2.0)
        cos_t = math.cos(theta_rad)
        sin_t = math.sin(theta_rad)
        d_nm = float(k_val * lam_nm / (beta_rad * cos_t)) if cos_t > 0.0 else None
        micro_peaks.append(
            MicrostructurePeak(
                peak_id=idx,
                two_theta_corr_deg=tt_corr,
                fwhm_obs_deg=fwhm_obs_deg,
                fwhm_inst_deg=fwhm_inst_deg,
                beta_sample_deg=beta_deg,
                d_scherrer_nm=d_nm,
                excluded_from_wh=False,
                in_phase=True,
                phase_target_deg=target_deg,
                phase_residual_deg=resid_deg,
            )
        )
        wh_x.append(4.0 * sin_t)
        wh_y.append(beta_rad * cos_t)

    if any_inst_limited:
        warnings.append("INSTRUMENT_LIMITED_PEAKS_EXCLUDED")

    n_broad = len(wh_x)
    if n_broad < 2:
        warnings.append("WH_SKIPPED_FEWER_THAN_2_BROADENED_PEAKS")
        return MicrostructureResult(
            computed=True,
            k_scherrer=k_val,
            wavelength_angstrom=float(lam_a),
            peaks=tuple(micro_peaks),
            n_broadened_peaks=n_broad,
            wh_computed=False,
            wh_d_nm=None,
            wh_microstrain=None,
            wh_intercept=None,
            wh_r_squared=None,
            warnings=tuple(warnings),
            phase_targets_deg=targets,
            phase_tol_deg=tol_used,
            all_peaks=bool(all_peaks),
            n_phase_matched=n_phase_matched,
            n_phase_excluded=n_phase_excluded,
            unmatched_targets_deg=unmatched_targets,
        )

    x_arr = np.asarray(wh_x, dtype=float)
    y_arr = np.asarray(wh_y, dtype=float)
    if float(np.ptp(x_arr)) <= 0.0:
        warnings.append("WH_SKIPPED_DEGENERATE_ANGLES")
        return MicrostructureResult(
            computed=True,
            k_scherrer=k_val,
            wavelength_angstrom=float(lam_a),
            peaks=tuple(micro_peaks),
            n_broadened_peaks=n_broad,
            wh_computed=False,
            wh_d_nm=None,
            wh_microstrain=None,
            wh_intercept=None,
            wh_r_squared=None,
            warnings=tuple(warnings),
            phase_targets_deg=targets,
            phase_tol_deg=tol_used,
            all_peaks=bool(all_peaks),
            n_phase_matched=n_phase_matched,
            n_phase_excluded=n_phase_excluded,
            unmatched_targets_deg=unmatched_targets,
        )

    slope, intercept = (float(v) for v in np.polyfit(x_arr, y_arr, 1))
    if slope < 0.0:
        warnings.append("WH_NEGATIVE_MICROSTRAIN")
    if intercept > 0.0:
        wh_d_nm: Optional[float] = float(k_val * lam_nm / intercept)
    else:
        wh_d_nm = None
        warnings.append("WH_NONPOSITIVE_INTERCEPT")

    if n_broad == 2:
        warnings.append("WH_EXACT_2_POINT_FIT")
        wh_r2: Optional[float] = None
    else:
        ss_tot = float(np.sum((y_arr - float(np.mean(y_arr))) ** 2))
        y_scale = max(float(np.max(np.abs(y_arr))), 1e-12)
        if (
            not math.isfinite(ss_tot)
            or ss_tot <= 0.0
            or float(np.ptp(y_arr)) <= 1e-12 * y_scale
        ):
            wh_r2 = None
        else:
            ss_res = float(np.sum((y_arr - (slope * x_arr + intercept)) ** 2))
            wh_r2 = float(1.0 - ss_res / ss_tot)

    return MicrostructureResult(
        computed=True,
        k_scherrer=k_val,
        wavelength_angstrom=float(lam_a),
        peaks=tuple(micro_peaks),
        n_broadened_peaks=n_broad,
        wh_computed=True,
        wh_d_nm=wh_d_nm,
        wh_microstrain=slope,
        wh_intercept=intercept,
        wh_r_squared=wh_r2,
        warnings=tuple(warnings),
        phase_targets_deg=targets,
        phase_tol_deg=tol_used,
        all_peaks=bool(all_peaks),
        n_phase_matched=n_phase_matched,
        n_phase_excluded=n_phase_excluded,
        unmatched_targets_deg=unmatched_targets,
    )
