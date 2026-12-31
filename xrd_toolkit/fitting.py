"""Stage 5 / Module 3b: Joint symmetric pseudo-Voigt profile fitting with GLS whitening."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist

from .config import FittingConfig, GateRegistry, ToolkitConfig

_GAUSS_AREA = float(np.sqrt(np.pi / (4.0 * np.log(2.0))))
_LORENTZ_AREA = float(np.pi / 2.0)


@dataclass(frozen=True)
class FittedPeak:
    """Fitted parameters and unscaled/Birge-scaled uncertainties for one peak."""

    group_id: int
    two_theta_deg: float
    sigma_two_theta_unscaled: Optional[float]
    sigma_two_theta: Optional[float]
    height: float
    sigma_height_unscaled: Optional[float]
    sigma_height: Optional[float]
    fwhm_deg: float
    sigma_fwhm_unscaled: Optional[float]
    sigma_fwhm: Optional[float]
    eta: float
    sigma_eta_unscaled: Optional[float]
    sigma_eta: Optional[float]
    area: float
    sigma_area_unscaled: Optional[float]
    sigma_area: Optional[float]
    bound_pegged_params: tuple[str, ...]
    p_value: Optional[float]
    descriptive_only: bool
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class GroupFitResult:
    """Joint fit diagnostics and fitted peaks for one overlapping peak group."""

    group_id: int
    n_valid_pts: int
    n_params: int
    peaks: tuple[FittedPeak, ...]
    chi2_red_whitened: float
    birge_factor: float
    gls_mode_used: str
    fit_uncertainty_regime: str
    shrinkage_applied: Optional[float]
    g_eff_used: float
    effective_dof_factor: Optional[float]
    sigma_validated: bool
    warnings: tuple[str, ...]
    background_order: int = 0
    gof: dict[str, Any] = field(default_factory=dict)
    x_win: Optional[np.ndarray] = None
    y_win: Optional[np.ndarray] = None
    model_win: Optional[np.ndarray] = None
    background_win: Optional[np.ndarray] = None
    whitened_residuals: Optional[np.ndarray] = None
    sigma_win: Optional[np.ndarray] = None
    success: bool = True


@dataclass(frozen=True)
class FitResult:
    """Top-level output of Stage 5 joint profile fitting across all groups."""

    peaks: tuple[FittedPeak, ...]
    groups: tuple[GroupFitResult, ...]
    skipped_groups: tuple[dict[str, Any], ...]
    sigma_validated: bool
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class _CandidateGroup:
    group_id: int
    candidates: tuple[Any, ...]
    idx_win: np.ndarray
    x_win: np.ndarray
    y_win: np.ndarray
    V1_win: np.ndarray
    left: float
    right: float
    radii: tuple[float, ...]


# ---------------------------------------------------------------------------
# Config & diagnostics helpers
# ---------------------------------------------------------------------------


def _fitting_config(config: Optional[Any]) -> FittingConfig:
    if config is None:
        return FittingConfig()
    if isinstance(config, ToolkitConfig):
        return config.fitting
    if isinstance(config, FittingConfig):
        config.validate()
        return config
    candidate = getattr(config, "fitting", None)
    if isinstance(candidate, FittingConfig):
        candidate.validate()
        return candidate
    raise TypeError("config must be FittingConfig, ToolkitConfig, or None.")


def _correlation_result(bg_result: Any) -> Any:
    corr = getattr(bg_result, "correlation", None)
    if corr is None:
        corr = getattr(bg_result, "corr_diag", None)
    if corr is None:
        corr = getattr(bg_result, "diagnostics", {}).get("correlation_diagnostics")
    return corr


def _corr_value(corr: Any, key: str, default: Any = None) -> Any:
    if corr is None:
        return default
    if isinstance(corr, Mapping):
        return corr.get(key, default)
    return getattr(corr, key, default)


def _processing_status(bg_result: Any, config: Optional[Any]) -> str:
    if isinstance(config, ToolkitConfig):
        return config.metadata.scan_processing_status
    status = getattr(config, "scan_processing_status", None)
    if status is not None:
        return str(status)
    diagnostics = getattr(bg_result, "diagnostics", {})
    return str(diagnostics.get("scan_processing_status", "unknown"))


def _sub_setting(config: Optional[Any], name: str, default: Any) -> Any:
    bg_cfg = getattr(config, "background", None)
    if bg_cfg is not None and hasattr(bg_cfg, name):
        return getattr(bg_cfg, name)
    sub_cfg = getattr(config, "sub_cfg", None)
    if sub_cfg is not None and hasattr(sub_cfg, name):
        return getattr(sub_cfg, name)
    return default


def _grid_uniform(x: np.ndarray, rtol: float) -> tuple[bool, float]:
    steps = np.diff(x)
    dx = float(np.median(steps))
    if dx <= 0.0:
        return False, dx
    return bool(np.max(np.abs(steps - dx)) <= rtol * dx), dx


def _cand_pos(candidate: Any) -> float:
    if isinstance(candidate, Mapping):
        return float(candidate["pos"])
    return float(candidate.two_theta_deg)


def _cand_fwhm(candidate: Any) -> float:
    if isinstance(candidate, Mapping):
        return float(candidate["fwhm"])
    return float(candidate.fwhm_est_deg)


def _cand_width_resolved(candidate: Any) -> Optional[bool]:
    if isinstance(candidate, Mapping):
        value = candidate.get("resolvable", candidate.get("width_resolved"))
        return None if value is None else bool(value)
    return getattr(candidate, "width_resolved", None)


# ---------------------------------------------------------------------------
# Unified symmetric pseudo-Voigt model & analytic area
# ---------------------------------------------------------------------------


def _pv_single(
    x: np.ndarray, x0: float, height: float, fwhm: float, eta: float
) -> np.ndarray:
    """Unit-height symmetric pseudo-Voigt profile with FWHM = ``fwhm``."""
    u = (x - x0) / max(float(fwhm), 1e-9)
    lorentz = 1.0 / (1.0 + 4.0 * u * u)
    gaussian = np.exp(-4.0 * np.log(2.0) * u * u)
    return height * (eta * lorentz + (1.0 - eta) * gaussian)


def _pv_analytic_area(height: float, fwhm: float, eta: float) -> float:
    """Exact integral of a unit-height symmetric pseudo-Voigt peak."""
    unit = eta * _LORENTZ_AREA + (1.0 - eta) * _GAUSS_AREA
    return float(height * fwhm * unit)


def _pv_group_model(
    x_win: np.ndarray,
    params: np.ndarray,
    n_peaks: int,
    *,
    x_ref: float = 0.0,
    bg_order: int = 0,
    span: float = 1.0,
) -> np.ndarray:
    y_model = np.zeros_like(x_win, dtype=float)
    for k in range(n_peaks):
        x0, height, fwhm, eta = params[4 * k : 4 * k + 4]
        y_model += _pv_single(x_win, x0, height, fwhm, eta)
    if bg_order > 0:
        bg = params[4 * n_peaks : 4 * n_peaks + bg_order + 1]
        u = (x_win - x_ref) / max(span, 1e-12)
        y_model += bg[0] + bg[1] * u
        if bg_order >= 2:
            y_model += bg[2] * u * u
    return y_model


# ---------------------------------------------------------------------------
# Grouping & window extraction
# ---------------------------------------------------------------------------


def group_overlapping_candidates(
    x_deg: Sequence[float],
    candidates: Sequence[Any],
    strip_valid: Sequence[bool],
    half_width_factor: float = 4.0,
    *,
    y_signal: Optional[Sequence[float]] = None,
    variance: Optional[Sequence[float]] = None,
) -> list[_CandidateGroup]:
    """Merge candidates with overlapping support windows while keeping original indices."""
    x = np.asarray(x_deg, dtype=float)
    valid = np.asarray(strip_valid, dtype=bool)
    y = np.zeros_like(x) if y_signal is None else np.asarray(y_signal, dtype=float)
    v = np.ones_like(x) if variance is None else np.asarray(variance, dtype=float)
    dx = float(np.median(np.diff(x))) if len(x) > 1 else 1.0

    ordered = sorted(candidates, key=_cand_pos)
    raw_groups: list[tuple[list[Any], list[float], float, float]] = []
    cur_cands: list[Any] = []
    cur_radii: list[float] = []
    cur_left = np.inf
    cur_right = -np.inf

    for cand in ordered:
        pos = _cand_pos(cand)
        radius = float(half_width_factor) * max(_cand_fwhm(cand), 2.0 * dx)
        left, right = pos - radius, pos + radius
        if cur_cands and left > cur_right:
            raw_groups.append((cur_cands, cur_radii, cur_left, cur_right))
            cur_cands, cur_radii = [], []
            cur_left, cur_right = np.inf, -np.inf
        cur_cands.append(cand)
        cur_radii.append(radius)
        cur_left = min(cur_left, left)
        cur_right = max(cur_right, right)
    if cur_cands:
        raw_groups.append((cur_cands, cur_radii, cur_left, cur_right))

    groups: list[_CandidateGroup] = []
    for gid, (cands, radii, left, right) in enumerate(raw_groups, start=1):
        mask = valid & (x >= left) & (x <= right)
        idx_win = np.flatnonzero(mask)
        groups.append(
            _CandidateGroup(
                group_id=gid,
                candidates=tuple(cands),
                idx_win=idx_win,
                x_win=x[idx_win],
                y_win=y[idx_win],
                V1_win=v[idx_win],
                left=float(left),
                right=float(right),
                radii=tuple(radii),
            )
        )
    return groups


# ---------------------------------------------------------------------------
# Noise scaling & scoped local-window GLS whitener
# ---------------------------------------------------------------------------


def resolve_effective_g(
    bg_result: Any, config: Optional[Any] = None
) -> tuple[float, float, Optional[float]]:
    """Return ``(g_eff, g_stage2, g_ratio)`` guarding against pre-smoothing bias."""
    g_stage2 = max(float(getattr(bg_result, "g", 1.0)), 1e-30)
    corr = _correlation_result(bg_result)
    g_point_val = _corr_value(corr, "g_point")
    g_point = (
        float(g_point_val)
        if g_point_val is not None and math.isfinite(float(g_point_val))
        else g_stage2
    )
    g_lag_val = _corr_value(corr, "g_lag")
    g_lag = (
        float(g_lag_val)
        if g_lag_val is not None and math.isfinite(float(g_lag_val))
        else None
    )
    g_ratio = g_point / g_lag if g_lag is not None and g_lag > 0.0 else None
    cause = str(_corr_value(corr, "diagnosis_cause", ""))
    status = _processing_status(bg_result, config)
    ratio_thresh = float(_sub_setting(config, "g_bias_ratio_threshold", 0.70))
    smoothing_biased = (
        status in {"smoothed", "rebinned"}
        or cause == "LIKELY_PRE_SMOOTHED_OR_REBINNED"
        or (g_ratio is not None and g_ratio < ratio_thresh)
    )
    g_eff = max(g_stage2, g_lag or 0.0) if smoothing_biased else g_stage2
    return g_eff, g_stage2, g_ratio


def compute_group_sigma_w(
    V1_win: np.ndarray, g_eff: float, g_point: float
) -> np.ndarray:
    scale = g_eff / max(g_point, 1e-30)
    return np.sqrt(np.maximum(np.asarray(V1_win, dtype=float) * scale, 1e-30))


def _lookup_acf_matrix(delta_ab: np.ndarray, corr_diag: Any) -> tuple[np.ndarray, int]:
    values = _corr_value(corr_diag, "acf_values", ())
    lags = _corr_value(corr_diag, "acf_lags", None)
    arr = np.asarray(values, dtype=float) if values is not None else np.array([], dtype=float)
    R = np.zeros_like(delta_ab, dtype=float)
    np.fill_diagonal(R, 1.0)
    if arr.size == 0:
        return R, 0

    lag_map: dict[int, float] = {}
    if lags is not None:
        lag_arr = np.asarray(lags, dtype=int)
        for lag, val in zip(lag_arr, arr):
            if lag > 0 and math.isfinite(float(val)):
                lag_map[int(lag)] = float(val)
    else:
        for i, val in enumerate(arr, start=1):
            if math.isfinite(float(val)):
                lag_map[i] = float(val)

    if not lag_map:
        return R, 0
    max_lag = max(lag_map)
    for lag, rho in lag_map.items():
        R[delta_ab == lag] = rho
    return R, max_lag


def build_group_whitener(
    idx_win: np.ndarray,
    x_win: np.ndarray,
    corr_diag: Any,
    is_uniform: bool,
    config_or_sub_cfg: Optional[Any],
    gls_active: bool,
) -> tuple[Callable[[np.ndarray], np.ndarray], str, Optional[float]]:
    """Build a scoped local-window GLS whitener (``TAPERED_TOEPLITZ`` or ``AR1_PRECISION``)."""
    idx = np.asarray(idx_win, dtype=int)
    x = np.asarray(x_win, dtype=float)
    m = len(idx)
    if not gls_active or m <= 1:
        return (lambda arr: arr), "NONE", None

    def _setting(name: str, default: Any) -> Any:
        if config_or_sub_cfg is None:
            return default
        if hasattr(config_or_sub_cfg, name):
            return getattr(config_or_sub_cfg, name)
        return _sub_setting(config_or_sub_cfg, name, default)

    max_dense = int(_setting("gls_max_dense_group_pts", 500))
    base_shrinkage = float(_setting("gls_toeplitz_shrinkage", 0.10))
    l_corr_raw = _corr_value(corr_diag, "l_corr_steps", 0)
    l_corr_steps = int(l_corr_raw) if l_corr_raw is not None else 0
    dx_med = float(np.median(np.diff(x))) if m > 1 else 1.0

    use_ar1 = m > max_dense or (not is_uniform) or l_corr_steps <= 2

    if not use_ar1:
        delta_ab = np.abs(idx[:, None] - idx[None, :])
        R_raw, max_acf_lag = _lookup_acf_matrix(delta_ab, corr_diag)
        if max_acf_lag >= 1:
            K_taper = max(1, min(l_corr_steps, max_acf_lag))
            taper = np.maximum(0.0, 1.0 - delta_ab / float(K_taper + 1))
            shrink_grid = []
            for cand in (base_shrinkage, 0.25, 0.50):
                val = float(cand)
                if val >= base_shrinkage - 1e-12 and val not in shrink_grid:
                    shrink_grid.append(val)
            eye = np.eye(m, dtype=float)
            for lam in shrink_grid:
                R_w = (1.0 - lam) * taper * R_raw + lam * eye
                try:
                    L_w = np.linalg.cholesky(R_w)
                    if float(np.min(np.diag(L_w))) >= 1e-2:
                        def _toeplitz_whiten(arr: np.ndarray, _L: np.ndarray = L_w) -> np.ndarray:
                            return solve_triangular(_L, arr, lower=True, check_finite=False)
                        return _toeplitz_whiten, "TAPERED_TOEPLITZ", lam
                except np.linalg.LinAlgError:
                    continue

    # Path A: Gap-aware AR(1) precision whitener — O(m), strictly PD for |phi| < 1.
    rho1_raw = _corr_value(corr_diag, "rho1", 0.0)
    rho1 = float(rho1_raw) if rho1_raw is not None and math.isfinite(float(rho1_raw)) else 0.0
    phi = float(np.clip(rho1, -0.95, 0.95))
    if is_uniform:
        deltas = np.maximum(1.0, np.diff(idx).astype(float))
    else:
        deltas = np.maximum(1.0, np.diff(x) / max(dx_med, 1e-12))
        phi = max(phi, 0.0)
    phi_d = phi ** deltas
    denom = np.sqrt(np.maximum(1.0 - phi_d * phi_d, 1e-12))

    def _ar1_whiten(arr: np.ndarray) -> np.ndarray:
        out = np.array(arr, dtype=float, copy=True)
        if out.ndim == 2:
            out[1:] = (out[1:] - phi_d[:, None] * out[:-1]) / denom[:, None]
        else:
            out[1:] = (out[1:] - phi_d * out[:-1]) / denom
        return out

    return _ar1_whiten, "AR1_PRECISION", None


# ---------------------------------------------------------------------------
# Diagnostics, conditional covariance & peak extraction
# ---------------------------------------------------------------------------


def _gof_metrics(residuals: np.ndarray, n: int, dof: int) -> dict[str, Any]:
    chi2_value = float(np.sum(residuals * residuals))
    chi2_red = chi2_value / dof if dof > 0 else float("nan")
    p_value = float(chi2_dist.sf(chi2_value, dof)) if dof > 0 else float("nan")

    if n > 2 and np.std(residuals[:-1]) > 0.0 and np.std(residuals[1:]) > 0.0:
        lag1 = float(np.corrcoef(residuals[:-1], residuals[1:])[0, 1])
    else:
        lag1 = 0.0

    signs = residuals[residuals != 0.0] >= 0.0
    n_pos = int(np.sum(signs))
    n_neg = int(len(signs) - n_pos)
    if n_pos and n_neg and len(signs) > 1:
        runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
        n_signs = n_pos + n_neg
        mean_runs = 1.0 + 2.0 * n_pos * n_neg / n_signs
        var_runs = (
            2.0
            * n_pos
            * n_neg
            * (2.0 * n_pos * n_neg - n_signs)
            / (n_signs * n_signs * (n_signs - 1.0))
        )
        runs_z = float((runs - mean_runs) / np.sqrt(var_runs)) if var_runs > 0.0 else 0.0
    else:
        runs_z = 0.0

    flags: list[str] = []
    if math.isfinite(chi2_red) and (chi2_red > 1.5 or p_value < 0.01):
        flags.append("POOR_GOODNESS_OF_FIT")
    if n > 0 and abs(lag1) > 3.0 / math.sqrt(n):
        flags.append(f"LAG1_RESIDUALS={lag1:.2f}")
    if abs(runs_z) > 3.0:
        flags.append(f"RUNS_TEST_Z={runs_z:.2f}")
    return {
        "chi2": chi2_value,
        "dof": dof,
        "chi2_red": chi2_red,
        "p_value": p_value,
        "lag1": lag1,
        "runs_z": runs_z,
        "flags": flags,
    }


def compute_conditional_covariance(
    J_tilde: np.ndarray,
    r_tilde: np.ndarray,
    params_opt: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    bound_tol: float | np.ndarray = 1e-6,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], float, float, np.ndarray]:
    """Compute conditional covariance excluding bound-pegged columns, with Birge scaling.

    The absolute bound tolerance can be a scalar or one value per parameter.
    """
    m, p = J_tilde.shape
    near_lb = np.isfinite(lb) & (np.abs(params_opt - lb) <= bound_tol)
    near_ub = np.isfinite(ub) & (np.abs(ub - params_opt) <= bound_tol)
    pegged_mask = near_lb | near_ub
    free_idx = np.flatnonzero(~pegged_mask)

    dof = m - len(free_idx)
    if dof <= 0 or len(free_idx) == 0:
        return None, None, 1.0, float("inf"), pegged_mask

    chi2_red = float(np.sum(r_tilde * r_tilde) / float(dof))
    birge = float(np.sqrt(max(1.0, chi2_red)))

    J_free = J_tilde[:, free_idx]
    normal = J_free.T @ J_free
    try:
        cov_free_unscaled = np.linalg.inv(normal)
    except np.linalg.LinAlgError:
        cov_free_unscaled = np.linalg.pinv(normal)

    cov_unscaled = np.full((p, p), np.nan, dtype=float)
    cov_unscaled[np.ix_(free_idx, free_idx)] = cov_free_unscaled
    cov_scaled = cov_unscaled * (birge * birge)
    return cov_unscaled, cov_scaled, birge, chi2_red, pegged_mask


def _safe_esd(cov: Optional[np.ndarray], idx: int, pegged: bool) -> Optional[float]:
    if pegged or cov is None:
        return None
    val = float(cov[idx, idx])
    if not math.isfinite(val) or val < 0.0:
        return None
    return float(math.sqrt(val))


def _area_sigma(
    height: float,
    fwhm: float,
    eta: float,
    cov: Optional[np.ndarray],
    indices: tuple[int, int, int],
    pegged_mask: np.ndarray,
) -> Optional[float]:
    if cov is None:
        return None
    unit = eta * _LORENTZ_AREA + (1.0 - eta) * _GAUSS_AREA
    grad = np.array(
        [
            fwhm * unit,
            height * unit,
            height * fwhm * (_LORENTZ_AREA - _GAUSS_AREA),
        ],
        dtype=float,
    )
    free_local = [k for k, p_idx in enumerate(indices) if not bool(pegged_mask[p_idx])]
    if not free_local:
        return None
    free_global = [indices[k] for k in free_local]
    sub_cov = cov[np.ix_(free_global, free_global)]
    if not np.all(np.isfinite(sub_cov)):
        return None
    g_sub = grad[free_local]
    var_area = float(g_sub @ sub_cov @ g_sub)
    if not math.isfinite(var_area) or var_area < 0.0:
        return None
    return float(math.sqrt(var_area))


def _extract_fitted_peaks(
    group: _CandidateGroup,
    params: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    cov_unscaled: Optional[np.ndarray],
    cov_scaled: Optional[np.ndarray],
    pegged_mask: np.ndarray,
    *,
    sigma_validated: bool,
    gof_p_value: float,
    group_flags: Sequence[str],
    resolution_floor: float,
) -> list[FittedPeak]:
    names = ("two_theta_deg", "height", "fwhm_deg", "eta")
    peaks: list[FittedPeak] = []
    p_value_out = (
        float(gof_p_value)
        if sigma_validated and math.isfinite(gof_p_value)
        else None
    )
    descriptive_only = not sigma_validated

    for i, cand in enumerate(group.candidates):
        base = 4 * i
        x0, height, fwhm, eta = (float(v) for v in params[base : base + 4])
        pegged_names = tuple(
            names[k] for k in range(4) if bool(pegged_mask[base + k])
        )
        sx0_u = _safe_esd(cov_unscaled, base + 0, bool(pegged_mask[base + 0]))
        sx0_s = _safe_esd(cov_scaled, base + 0, bool(pegged_mask[base + 0]))
        sh_u = _safe_esd(cov_unscaled, base + 1, bool(pegged_mask[base + 1]))
        sh_s = _safe_esd(cov_scaled, base + 1, bool(pegged_mask[base + 1]))
        sf_u = _safe_esd(cov_unscaled, base + 2, bool(pegged_mask[base + 2]))
        sf_s = _safe_esd(cov_scaled, base + 2, bool(pegged_mask[base + 2]))
        se_u = _safe_esd(cov_unscaled, base + 3, bool(pegged_mask[base + 3]))
        se_s = _safe_esd(cov_scaled, base + 3, bool(pegged_mask[base + 3]))

        area = _pv_analytic_area(height, fwhm, eta)
        sa_u = _area_sigma(
            height, fwhm, eta, cov_unscaled, (base + 1, base + 2, base + 3), pegged_mask
        )
        sa_s = _area_sigma(
            height, fwhm, eta, cov_scaled, (base + 1, base + 2, base + 3), pegged_mask
        )

        cflags = list(group_flags)
        if pegged_names:
            cflags.append("BOUND_PEGGED:" + ",".join(pegged_names))
        if eta <= 0.01 or eta >= 0.99:
            cflags.append("ETA_AT_BOUNDARY")
        if fwhm <= lb[base + 2] * 1.05:
            cflags.append("GAMMA_AT_LOWER_BOUND")
        if fwhm >= ub[base + 2] * 0.99:
            cflags.append("GAMMA_AT_UPPER_BOUND")
        if _cand_width_resolved(cand) is False:
            cflags.append("STAGE4_WIDTH_UNRESOLVED")
        if sf_s is not None and fwhm + 2.0 * sf_s < resolution_floor:
            cflags.append("BELOW_INSTRUMENT_WIDTH")

        peaks.append(
            FittedPeak(
                group_id=group.group_id,
                two_theta_deg=x0,
                sigma_two_theta_unscaled=sx0_u,
                sigma_two_theta=sx0_s,
                height=height,
                sigma_height_unscaled=sh_u,
                sigma_height=sh_s,
                fwhm_deg=fwhm,
                sigma_fwhm_unscaled=sf_u,
                sigma_fwhm=sf_s,
                eta=eta,
                sigma_eta_unscaled=se_u,
                sigma_eta=se_s,
                area=area,
                sigma_area_unscaled=sa_u,
                sigma_area=sa_s,
                bound_pegged_params=pegged_names,
                p_value=p_value_out,
                descriptive_only=descriptive_only,
                flags=tuple(sorted(set(cflags))),
            )
        )
    return peaks


# ---------------------------------------------------------------------------
# Single-group fitter & top-level engine
# ---------------------------------------------------------------------------


def _build_initial_and_bounds(
    group: _CandidateGroup,
    dx: float,
    gamma_upper_factor: float,
    fit_local_background: bool,
    x_ref: float,
    span: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xw, yw = group.x_win, group.y_win
    n_peaks = len(group.candidates)
    scale = max(float(np.max(np.abs(yw))), 1e-12)
    positions = np.array([_cand_pos(c) for c in group.candidates], dtype=float)
    local_floor = max(2.0 * dx, float(np.finfo(float).eps))

    if fit_local_background and len(xw) >= 4:
        n_outer = max(2, int(round(0.10 * len(xw))))
        n_outer = min(n_outer, len(xw) // 2)
        edge_idx = np.r_[0:n_outer, len(xw) - n_outer : len(xw)]
        slope, icpt = np.polyfit(xw[edge_idx] - x_ref, yw[edge_idx], deg=1)
        base_icpt = float(icpt)
        base_slope_scaled = float(slope * span)
    else:
        base_icpt = 0.0
        base_slope_scaled = 0.0

    initial: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    for i, cand in enumerate(group.candidates):
        pos = float(positions[i])
        fwhm_prior = max(_cand_fwhm(cand), 2.0 * dx)
        radius = group.radii[i]
        c_lo = group.left if i == 0 else 0.5 * (positions[i - 1] + positions[i])
        c_hi = group.right if i == n_peaks - 1 else 0.5 * (positions[i] + positions[i + 1])
        c_lo = max(float(c_lo), pos - radius)
        c_hi = min(float(c_hi), pos + radius)
        if c_hi <= c_lo:
            c_lo, c_hi = pos - dx, pos + dx
        gamma_hi = max(gamma_upper_factor * fwhm_prior, local_floor * 1.01)

        near = np.abs(xw - pos) <= max(_cand_fwhm(cand), 2.0 * dx)
        top = float(np.max(yw[near])) if np.any(near) else float(np.max(yw))
        height0 = max(top - base_icpt, 1e-6 * scale)
        h_upper = max(20.0 * scale, 1e-6)

        initial.extend(
            [
                float(np.clip(pos, c_lo + 1e-10, c_hi - 1e-10)),
                float(np.clip(height0, 0.0, h_upper * 0.999)),
                float(np.clip(fwhm_prior, local_floor * 1.001, gamma_hi * 0.999)),
                0.5,
            ]
        )
        lower.extend([c_lo, 0.0, local_floor, 0.0])
        upper.extend([c_hi, h_upper, gamma_hi, 1.0])

    if fit_local_background:
        initial.extend([base_icpt, base_slope_scaled, 0.0])
        lower.extend([-np.inf, -np.inf, -np.inf])
        upper.extend([np.inf, np.inf, np.inf])

    return (
        np.asarray(initial, dtype=float),
        np.asarray(lower, dtype=float),
        np.asarray(upper, dtype=float),
    )


def _s5_fit_group(
    group: _CandidateGroup,
    bg_result: Any,
    strip_res: Any,
    config: Optional[Any],
    is_uniform: bool,
    dx: float,
    g_eff: float,
    g_point: float,
    gls_active: bool,
    sigma_validated: bool,
    resolution_floor: float,
) -> tuple[Optional[GroupFitResult], Optional[dict[str, Any]]]:
    del strip_res  # Reserved for provenance; sigma_validated already accounts for it.
    fit_cfg = _fitting_config(config)
    idx_win, x_win, y_win, V1_win = (
        group.idx_win,
        group.x_win,
        group.y_win,
        group.V1_win,
    )
    m = len(x_win)
    n_peaks = len(group.candidates)
    p_min = 4 * n_peaks + (2 if fit_cfg.fit_local_background else 0)

    if m <= p_min + 1:
        return None, {
            "group_id": group.group_id,
            "positions": [_cand_pos(c) for c in group.candidates],
            "reason": "UNDERDETERMINED_GROUP_SKIPPED",
            "m": m,
            "p": p_min,
        }

    sigma_w = compute_group_sigma_w(V1_win, g_eff, g_point)
    corr_diag = _correlation_result(bg_result)
    whitener, gls_mode_used, shrinkage = build_group_whitener(
        idx_win, x_win, corr_diag, is_uniform, config, gls_active
    )

    x_ref = float(np.mean(x_win))
    span = max(float(np.ptp(x_win)), dx)
    initial, lower, upper = _build_initial_and_bounds(
        group, dx, fit_cfg.gamma_upper_factor, fit_cfg.fit_local_background, x_ref, span
    )

    def _fit_bg_order(bg_order: int):
        n_par = 4 * n_peaks + (bg_order + 1 if bg_order > 0 else 0)

        def _whitened_res(theta: np.ndarray) -> np.ndarray:
            model = _pv_group_model(
                x_win, theta, n_peaks, x_ref=x_ref, bg_order=bg_order, span=span
            )
            u = (y_win - model) / sigma_w
            return whitener(u)

        best = None
        for eta0 in (0.3, 0.8):
            p0 = initial[:n_par].copy()
            p0[3 : 4 * n_peaks : 4] = eta0
            res = least_squares(
                _whitened_res,
                p0,
                bounds=(lower[:n_par], upper[:n_par]),
                method="trf",
                x_scale="jac",
                max_nfev=5000,
            )
            if best is None or res.cost < best.cost:
                best = res
        assert best is not None
        aic = float(np.sum(best.fun * best.fun)) + 2.0 * n_par
        return best, aic, n_par

    if fit_cfg.fit_local_background:
        lin_res, lin_aic, lin_n_par = _fit_bg_order(1)
        can_quad = m > (4 * n_peaks + 3 + 1)
        if can_quad:
            quad_res, quad_aic, quad_n_par = _fit_bg_order(2)
        else:
            quad_res, quad_aic, quad_n_par = None, float("inf"), 0

        if quad_res is not None and (lin_aic - quad_aic) >= fit_cfg.background_aic_delta:
            opt, bg_order, n_par = quad_res, 2, quad_n_par
            flags = ["CURVED_LOCAL_BACKGROUND"]
        else:
            opt, bg_order, n_par = lin_res, 1, lin_n_par
            flags = []
    else:
        opt, _, n_par = _fit_bg_order(0)
        bg_order = 0
        flags = []

    if not opt.success:
        flags.append("OPTIMIZER_DID_NOT_CONVERGE")

    r_tilde = np.asarray(opt.fun, dtype=float)
    J_tilde = np.asarray(opt.jac, dtype=float)
    lb_use = lower[:n_par]
    ub_use = upper[:n_par]

    # For sub-unit heights, cap the tolerance at a fraction of the bound span.
    height_cols = slice(1, 4 * n_peaks, 4)
    bound_tol = np.full(n_par, fit_cfg.bound_tol, dtype=float)
    bound_tol[height_cols] *= np.minimum(ub_use[height_cols] - lb_use[height_cols], 1.0)

    cov_unscaled, cov_scaled, birge, chi2_red, pegged_mask = (
        compute_conditional_covariance(
            J_tilde, r_tilde, opt.x, lb_use, ub_use, bound_tol=bound_tol
        )
    )
    free_count = int(np.sum(~pegged_mask))
    dof = m - free_count
    gof = _gof_metrics(r_tilde, m, dof)
    if not sigma_validated:
        gof["p_value"] = None
    flags.extend(gof["flags"])

    if free_count > 0:
        J_free = J_tilde[:, ~pegged_mask]
        cond = float(np.linalg.cond(J_free.T @ J_free))
        if not math.isfinite(cond) or cond > 1e12:
            flags.append("ILL_CONDITIONED_COVARIANCE")
    if gls_mode_used != "NONE":
        flags.append(f"GLS_{gls_mode_used}")
    if not sigma_validated:
        flags.append("DESCRIPTIVE_ONLY_UNCERTAINTIES")

    if sigma_validated:
        regime = "VALIDATED_WLS" if gls_mode_used == "NONE" else "GLS_COVARIANCE_MODELED"
    else:
        regime = "GLS_COVARIANCE_MODELED" if gls_mode_used != "NONE" else "DESCRIPTIVE_ONLY_WLS"

    fitted_peaks = _extract_fitted_peaks(
        group,
        opt.x,
        lb_use,
        ub_use,
        cov_unscaled,
        cov_scaled,
        pegged_mask,
        sigma_validated=sigma_validated,
        gof_p_value=float("nan") if gof["p_value"] is None else float(gof["p_value"]),
        group_flags=flags,
        resolution_floor=resolution_floor,
    )

    model_win = _pv_group_model(
        x_win, opt.x, n_peaks, x_ref=x_ref, bg_order=bg_order, span=span
    )
    peaks_only = _pv_group_model(x_win, opt.x[: 4 * n_peaks], n_peaks, bg_order=0)
    bg_win = model_win - peaks_only

    return (
        GroupFitResult(
            group_id=group.group_id,
            n_valid_pts=m,
            n_params=n_par,
            peaks=tuple(fitted_peaks),
            chi2_red_whitened=chi2_red,
            birge_factor=birge,
            gls_mode_used=gls_mode_used,
            fit_uncertainty_regime=regime,
            shrinkage_applied=shrinkage,
            g_eff_used=g_eff,
            effective_dof_factor=None,
            sigma_validated=sigma_validated,
            warnings=tuple(sorted(set(flags))),
            background_order=bg_order,
            gof=gof,
            x_win=x_win.copy(),
            y_win=y_win.copy(),
            model_win=model_win,
            background_win=bg_win,
            whitened_residuals=r_tilde.copy(),
            sigma_win=sigma_w.copy(),
            success=bool(opt.success),
        ),
        None,
    )


def fit_profile_groups(
    x_deg: Sequence[float],
    I1: Sequence[float],
    V1: Sequence[float],
    strip_valid: Sequence[bool],
    candidates: Sequence[Any],
    bg_result: Any,
    strip_res: Any,
    config: Optional[Any] = None,
    registry: Optional[GateRegistry] = None,
) -> FitResult:
    """Fit overlapping peak groups jointly with scoped local-window GLS whitening."""
    active_registry = registry if registry is not None else GateRegistry(verbose=False)
    if len(candidates) == 0:
        active_registry.gate(
            "Q5_FITTING",
            "Joint profile fitting",
            0,
            "candidates present",
            None,
            "NO_CANDIDATES",
            halt_on_fail=False,
        )
        return FitResult(
            peaks=(),
            groups=(),
            skipped_groups=(),
            sigma_validated=False,
            warnings=("NO_CANDIDATES",),
        )

    x = np.asarray(x_deg, dtype=float)
    y = np.asarray(I1, dtype=float)
    var = np.asarray(V1, dtype=float)
    valid = np.asarray(strip_valid, dtype=bool)
    if not (x.ndim == 1 and y.shape == x.shape and var.shape == x.shape and valid.shape == x.shape):
        raise ValueError("x_deg, I1, V1, and strip_valid must be matching 1-D arrays.")
    if len(x) < 2 or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0.0):
        raise ValueError("x_deg must be finite, strictly increasing, and contain >= 2 points.")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(var)) or np.any(var < 0.0):
        raise ValueError("I1 and V1 must be finite and V1 must be nonnegative.")

    fit_cfg = _fitting_config(config)
    is_uniform, dx = _grid_uniform(x, fit_cfg.uniform_step_rtol)
    g_eff, g_point, g_ratio = resolve_effective_g(bg_result, config)
    ratio_thresh = float(_sub_setting(config, "g_bias_ratio_threshold", 0.70))
    g_ratio_ok = (g_ratio is None) or (g_ratio >= ratio_thresh)

    q1_rec = next((r for r in reversed(active_registry.records) if r.id == "Q1"), None)
    q1_passed = q1_rec is not None and q1_rec.status == "PASS"
    stripping_unmodeled = bool(
        getattr(strip_res, "stripping_correlation_unmodeled", False)
    )
    status = _processing_status(bg_result, config)
    sigma_validated = (
        status == "raw"
        and q1_passed
        and (not stripping_unmodeled)
        and g_ratio_ok
    )

    corr_diag = _correlation_result(bg_result)
    gls_mode_cfg = str(_sub_setting(config, "gls_mode", "auto"))
    gls_active = gls_mode_cfg == "always" or (
        gls_mode_cfg == "auto"
        and (
            bool(_corr_value(corr_diag, "is_correlated", False))
            or status in {"smoothed", "rebinned"}
        )
    )

    resolution_floor = (
        float(fit_cfg.resolution_floor_deg)
        if fit_cfg.resolution_floor_deg is not None
        else dx
    )

    to_fit = []
    skipped: list[dict[str, Any]] = []
    for cand in sorted(candidates, key=_cand_pos):
        resolved = _cand_width_resolved(cand)
        if resolved is False and not fit_cfg.fit_unresolved:
            skipped.append(
                {
                    "positions": [_cand_pos(cand)],
                    "reason": "UNRESOLVED_SKIPPED",
                }
            )
        else:
            to_fit.append(cand)

    groups = group_overlapping_candidates(
        x,
        to_fit,
        valid,
        half_width_factor=fit_cfg.half_width_factor,
        y_signal=y,
        variance=var,
    )

    group_results: list[GroupFitResult] = []
    all_peaks: list[FittedPeak] = []
    for grp in groups:
        gres, skip_info = _s5_fit_group(
            grp,
            bg_result,
            strip_res,
            config,
            is_uniform,
            dx,
            g_eff,
            g_point,
            gls_active,
            sigma_validated,
            resolution_floor,
        )
        if skip_info is not None:
            skipped.append(skip_info)
        elif gres is not None:
            group_results.append(gres)
            all_peaks.extend(gres.peaks)

    global_warnings: list[str] = []
    if skipped:
        global_warnings.append(f"SKIPPED_GROUPS={len(skipped)}")
    if not sigma_validated:
        global_warnings.append("SIGMA_NOT_VALIDATED_P_VALUES_SUPPRESSED")

    gls_modes = sorted({g.gls_mode_used for g in group_results})
    regimes = sorted({g.fit_uncertainty_regime for g in group_results})
    active_registry.gate(
        "Q5_FITTING",
        "Joint profile fitting",
        len(all_peaks),
        "at least one fitted group" if group_results else "no fittable groups",
        True if group_results else None,
        (
            f"n_groups={len(group_results)}, n_skipped={len(skipped)}, "
            f"gls_modes={gls_modes}, regimes={regimes}, sigma_validated={sigma_validated}"
        ),
        halt_on_fail=False,
    )

    return FitResult(
        peaks=tuple(all_peaks),
        groups=tuple(group_results),
        skipped_groups=tuple(skipped),
        sigma_validated=sigma_validated,
        warnings=tuple(global_warnings),
    )
