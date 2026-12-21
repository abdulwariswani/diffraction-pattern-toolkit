"""Stage 4b / Optional Module 5: Zero-shift and Caglioti instrument calibration."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np

from .config import CalibrationConfig, GateRegistry, StandardSpec, ToolkitConfig


@dataclass(frozen=True)
class MatchedCalibrationPeak:
    """One strictly 1-to-1 matched standard reflection."""

    hkl: Optional[str]
    two_theta_obs_deg: float
    sigma_two_theta_deg: Optional[float]
    fwhm_deg: float
    sigma_fwhm_deg: Optional[float]
    two_theta_ref_deg: float
    d_ref_angstrom: Optional[float]
    residual_deg: float


@dataclass(frozen=True)
class CalibrationResult:
    """External standard calibration output with Caglioti instrumental FWHM prediction."""

    calibrated: bool
    standard_name: Optional[str]
    zero_shift_deg: Optional[float]
    sigma_zero_deg: Optional[float]
    caglioti_U: Optional[float]
    caglioti_V: Optional[float]
    caglioti_W: Optional[float]
    caglioti_model: str
    caglioti_subset_rule: Optional[str]
    caglioti_cov: Optional[np.ndarray]
    matched_peaks: tuple[MatchedCalibrationPeak, ...]
    sigma_validated: bool
    warnings: tuple[str, ...]

    def predict_H_inst(
        self, two_theta_deg: float | Sequence[float] | np.ndarray
    ) -> float | np.ndarray:
        """Evaluate instrumental FWHM ``sqrt(U tan^2(theta) + V tan(theta) + W)``."""
        if self.caglioti_U is None or self.caglioti_W is None:
            raise ValueError(
                "Caglioti parameters are not available (calibration skipped or < 3 peaks)."
            )
        V = float(self.caglioti_V) if self.caglioti_V is not None else 0.0
        arr = np.asarray(two_theta_deg, dtype=float)
        is_scalar = arr.ndim == 0
        theta_rad = np.deg2rad(arr / 2.0)
        tan_t = np.tan(theta_rad)
        h2 = float(self.caglioti_U) * (tan_t ** 2) + V * tan_t + float(self.caglioti_W)
        # Guard against unphysical negative variance at extreme extrapolated angles.
        h2 = np.maximum(h2, 1e-12)
        result = np.sqrt(h2)
        return float(result) if is_scalar else result


def _calibration_config(config: Optional[Any]) -> CalibrationConfig:
    if config is None:
        return CalibrationConfig()
    if isinstance(config, ToolkitConfig):
        return config.calibration
    if isinstance(config, CalibrationConfig):
        config.validate()
        return config
    candidate = getattr(config, "calibration", None)
    if isinstance(candidate, CalibrationConfig):
        candidate.validate()
        return candidate
    raise TypeError("config must be CalibrationConfig, ToolkitConfig, or None.")


def resolve_reference_two_theta(
    spec: StandardSpec, wavelength_angstrom: Optional[float]
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[tuple[str, ...]]]:
    """Return reference ``2theta`` angles (deg), optional ``d`` values, and optional HKL labels."""
    if spec.reference_two_theta_deg is not None:
        ref_2t = np.asarray(spec.reference_two_theta_deg, dtype=float)
        ref_d = (
            np.asarray(spec.reference_d_angstrom, dtype=float)
            if spec.reference_d_angstrom is not None
            else None
        )
        return ref_2t, ref_d, spec.hkl_labels

    lam = spec.wavelength_angstrom if spec.wavelength_angstrom is not None else wavelength_angstrom
    if lam is None:
        raise ValueError(
            "Explicit wavelength_angstrom is required to convert reference_d_angstrom to 2theta."
        )
    lam_f = float(lam)
    if not math.isfinite(lam_f) or lam_f <= 0.0:
        raise ValueError("wavelength_angstrom must be finite and positive.")

    d = np.asarray(spec.reference_d_angstrom, dtype=float)
    arg = lam_f / (2.0 * d)
    valid = (arg > 0.0) & (arg < 1.0)
    ref_2t = np.rad2deg(2.0 * np.arcsin(arg[valid]))
    ref_d = d[valid]
    labels = (
        tuple(lbl for lbl, ok in zip(spec.hkl_labels, valid) if bool(ok))
        if spec.hkl_labels is not None
        else None
    )
    return ref_2t, ref_d, labels


def match_standard_peaks(
    fit_result: Any,
    ref_two_theta: Sequence[float] | np.ndarray,
    ref_d: Optional[Sequence[float] | np.ndarray],
    hkl_labels: Optional[Sequence[str]],
    match_tol_deg: float,
) -> tuple[MatchedCalibrationPeak, ...]:
    """Greedily match fitted peaks to reference reflections strictly 1-to-1."""
    obs_peaks = tuple(fit_result.peaks) if fit_result is not None else ()
    ref_2t = np.asarray(ref_two_theta, dtype=float)
    ref_d_arr = np.asarray(ref_d, dtype=float) if ref_d is not None else None

    if len(obs_peaks) == 0 or len(ref_2t) == 0:
        return ()

    candidates: list[tuple[float, int, int]] = []
    for obs_idx, pk in enumerate(obs_peaks):
        obs_tt = float(pk.two_theta_deg)
        for ref_idx, r_tt in enumerate(ref_2t):
            dist = abs(obs_tt - float(r_tt))
            if dist <= float(match_tol_deg):
                candidates.append((dist, obs_idx, ref_idx))

    candidates.sort(key=lambda item: item[0])
    used_obs: set[int] = set()
    used_ref: set[int] = set()
    matched: list[MatchedCalibrationPeak] = []

    for _, obs_idx, ref_idx in candidates:
        if obs_idx in used_obs or ref_idx in used_ref:
            continue
        used_obs.add(obs_idx)
        used_ref.add(ref_idx)
        pk = obs_peaks[obs_idx]
        obs_tt = float(pk.two_theta_deg)
        r_tt = float(ref_2t[ref_idx])
        hkl = str(hkl_labels[ref_idx]) if hkl_labels is not None else None
        d_val = float(ref_d_arr[ref_idx]) if ref_d_arr is not None else None
        matched.append(
            MatchedCalibrationPeak(
                hkl=hkl,
                two_theta_obs_deg=obs_tt,
                sigma_two_theta_deg=(
                    float(pk.sigma_two_theta)
                    if pk.sigma_two_theta is not None and math.isfinite(float(pk.sigma_two_theta))
                    else None
                ),
                fwhm_deg=float(pk.fwhm_deg),
                sigma_fwhm_deg=(
                    float(pk.sigma_fwhm)
                    if pk.sigma_fwhm is not None and math.isfinite(float(pk.sigma_fwhm))
                    else None
                ),
                two_theta_ref_deg=r_tt,
                d_ref_angstrom=d_val,
                residual_deg=obs_tt - r_tt,
            )
        )

    matched.sort(key=lambda item: item.two_theta_ref_deg)
    return tuple(matched)


def fit_zero_shift(
    matched_peaks: Sequence[MatchedCalibrationPeak], use_weighted: bool = True
) -> tuple[float, float, bool]:
    """Fit global 2theta zero-shift with Birge-scaled uncertainty."""
    deltas = np.asarray([p.residual_deg for p in matched_peaks], dtype=float)
    if len(deltas) == 0:
        raise ValueError("Cannot fit zero shift without matched peaks.")
    sigmas = [p.sigma_two_theta_deg for p in matched_peaks]
    has_weights = use_weighted and all(
        s is not None and math.isfinite(float(s)) and float(s) > 0.0 for s in sigmas
    )

    if has_weights:
        w = 1.0 / (np.asarray(sigmas, dtype=float) ** 2)
    else:
        w = np.ones(len(deltas), dtype=float)

    w_sum = float(np.sum(w))
    zero_shift = float(np.sum(w * deltas) / w_sum)
    if len(deltas) > 1:
        chi2_red = float(np.sum(w * (deltas - zero_shift) ** 2) / float(len(deltas) - 1))
        birge = float(math.sqrt(max(1.0, chi2_red)))
    else:
        birge = 1.0

    if has_weights:
        sigma_zero = float(birge / math.sqrt(w_sum))
    elif len(deltas) > 1:
        sigma_zero = float(np.std(deltas, ddof=1) / math.sqrt(len(deltas)))
    else:
        sigma_zero = 0.0

    return zero_shift, sigma_zero, (not has_weights)


def fit_caglioti_with_fallback(
    matched_peaks: Sequence[MatchedCalibrationPeak],
    zero_shift_deg: float,
    cal_cfg: CalibrationConfig,
) -> tuple[
    Optional[float],
    Optional[float],
    Optional[float],
    str,
    Optional[str],
    Optional[np.ndarray],
    tuple[str, ...],
]:
    """Fit Caglioti ``H^2 = U tan^2(theta) + V tan(theta) + W`` with 3-line 2-param fallback."""
    n = len(matched_peaks)
    if n < cal_cfg.min_matched_peaks_caglioti_2param:
        return None, None, None, "NONE", None, None, ("CAGLIOTI_SKIPPED_INSUFFICIENT_PEAKS",)

    tt_corr = np.asarray(
        [p.two_theta_obs_deg - zero_shift_deg for p in matched_peaks], dtype=float
    )
    tan_t = np.tan(np.deg2rad(tt_corr / 2.0))
    fwhm = np.asarray([p.fwhm_deg for p in matched_peaks], dtype=float)
    y = fwhm ** 2

    sig_fwhm = [p.sigma_fwhm_deg for p in matched_peaks]
    has_weights = cal_cfg.use_weighted_fit and all(
        s is not None and math.isfinite(float(s)) and float(s) > 0.0 for s in sig_fwhm
    )
    if has_weights:
        sig_y = 2.0 * np.maximum(fwhm, 1e-12) * np.asarray(sig_fwhm, dtype=float)
        w = 1.0 / (sig_y ** 2)
    else:
        w = np.ones(n, dtype=float)

    if n >= cal_cfg.min_matched_peaks_caglioti_3param:
        X = np.column_stack((tan_t ** 2, tan_t, np.ones(n, dtype=float)))
        model_name = "3_param_UVW"
        subset_rule: Optional[str] = None
    else:
        X = np.column_stack((tan_t ** 2, np.ones(n, dtype=float)))
        model_name = "2_param_UW_V0"
        subset_rule = "3_lines_V_fixed_0"

    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    beta, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
    dof = n - X.shape[1]
    resid = yw - Xw @ beta
    chi2_red = float(np.sum(resid * resid) / float(max(1, dof)))
    birge = float(math.sqrt(max(1.0, chi2_red)))
    cov = np.linalg.pinv(Xw.T @ Xw) * (birge * birge)

    if model_name == "3_param_UVW":
        U, V, W = float(beta[0]), float(beta[1]), float(beta[2])
        warns: tuple[str, ...] = ()
    else:
        U, V, W = float(beta[0]), 0.0, float(beta[1])
        warns = ("CAGLIOTI_2PARAM_FALLBACK_V_FIXED_0",)

    if not has_weights:
        warns = (*warns, "UNWEIGHTED_CAGLIOTI_FALLBACK")

    return U, V, W, model_name, subset_rule, cov, warns


def calibrate_instrument(
    standard_fit_result: Optional[Any],
    config: Optional[Any],
    registry: Optional[GateRegistry] = None,
) -> CalibrationResult:
    """Run optional external-standard zero-shift and Caglioti calibration."""
    cal_cfg = _calibration_config(config)
    if not cal_cfg.is_enabled:
        if registry is not None:
            registry.gate(
                "Q7_CALIBRATION",
                "External standard calibration",
                "skipped",
                "both standard_path and standard_spec supplied",
                None,
                "STANDARD_OR_SPEC_NOT_SUPPLIED",
                halt_on_fail=False,
            )
        return CalibrationResult(
            calibrated=False,
            standard_name=None,
            zero_shift_deg=None,
            sigma_zero_deg=None,
            caglioti_U=None,
            caglioti_V=None,
            caglioti_W=None,
            caglioti_model="NONE",
            caglioti_subset_rule=None,
            caglioti_cov=None,
            matched_peaks=(),
            sigma_validated=False,
            warnings=("CALIBRATION_SKIPPED_NO_STANDARD_OR_SPEC",),
        )

    assert cal_cfg.standard_spec is not None
    spec = cal_cfg.standard_spec
    geom_cfg = getattr(config, "geometry", None)
    rad_cfg = getattr(config, "radiation", None)
    lam = spec.wavelength_angstrom
    if lam is None and geom_cfg is not None:
        lam = getattr(geom_cfg, "wavelength_angstrom", None)
    if lam is None and rad_cfg is not None:
        lam = getattr(rad_cfg, "lambda_kalpha1", None)

    ref_2t, ref_d, labels = resolve_reference_two_theta(spec, lam)
    matched = match_standard_peaks(
        standard_fit_result, ref_2t, ref_d, labels, cal_cfg.match_tol_deg
    )

    if len(matched) < cal_cfg.min_matched_peaks_zero:
        if registry is not None:
            registry.gate(
                "Q7_CALIBRATION",
                "External standard calibration",
                len(matched),
                f">= {cal_cfg.min_matched_peaks_zero} matched peaks",
                False,
                "INSUFFICIENT_MATCHED_PEAKS",
                halt_on_fail=False,
            )
        return CalibrationResult(
            calibrated=False,
            standard_name=spec.name,
            zero_shift_deg=None,
            sigma_zero_deg=None,
            caglioti_U=None,
            caglioti_V=None,
            caglioti_W=None,
            caglioti_model="NONE",
            caglioti_subset_rule=None,
            caglioti_cov=None,
            matched_peaks=matched,
            sigma_validated=False,
            warnings=("INSUFFICIENT_MATCHED_PEAKS",),
        )

    zero_shift, sig_zero, unweighted_zero = fit_zero_shift(
        matched, use_weighted=cal_cfg.use_weighted_fit
    )
    U, V, W, model_name, subset_rule, cov, cag_warns = fit_caglioti_with_fallback(
        matched, zero_shift, cal_cfg
    )

    warnings = list(cag_warns)
    if unweighted_zero:
        warnings.append("UNWEIGHTED_ZERO_SHIFT_FALLBACK")

    if registry is not None:
        registry.gate(
            "Q7_CALIBRATION",
            "External standard calibration",
            f"n_matched={len(matched)}",
            f">= {cal_cfg.min_matched_peaks_zero} matched peaks",
            True,
            (
                f"standard={spec.name}, zero_shift_deg={zero_shift:.6f}, "
                f"sigma_zero_deg={sig_zero:.6f}, caglioti_model={model_name}"
            ),
            halt_on_fail=False,
        )

    sigma_validated = bool(getattr(standard_fit_result, "sigma_validated", False))
    return CalibrationResult(
        calibrated=True,
        standard_name=spec.name,
        zero_shift_deg=zero_shift,
        sigma_zero_deg=sig_zero,
        caglioti_U=U,
        caglioti_V=V,
        caglioti_W=W,
        caglioti_model=model_name,
        caglioti_subset_rule=subset_rule,
        caglioti_cov=cov,
        matched_peaks=matched,
        sigma_validated=sigma_validated,
        warnings=tuple(warnings),
    )
