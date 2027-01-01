"""Stage 2 / Module 1: Background estimation (SNIP in LLS domain & AIC Chebyshev)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pybaselines
from pybaselines import Baseline
from scipy.ndimage import binary_dilation, median_filter, uniform_filter1d
from scipy.signal import find_peaks, peak_widths, savgol_coeffs, savgol_filter

from .config import BackgroundConfig, GateRegistry, Provenance, ProvenanceEntry
from .constants import (
    TUBE_WAVELENGTHS_ANGSTROM,
    poisson_variance_floor,
    radiation_matches_tube,
    resolve_intensity_floor,
)
from .ingestion import ScanData, _normalize_intensity_units
from .preprocessing import PreprocessedScan

_CONFIRMED_PROVENANCES: frozenset[Provenance] = frozenset(
    {
        Provenance.PARSED_HEADER,
        Provenance.USER_CONFIGURED,
        Provenance.USER_ASSUMED,
    }
)


@dataclass
class BackgroundResult:
    """Output of Stage 2 / Module 1 background estimation and QC gates."""

    background: np.ndarray
    net: np.ndarray
    mask: np.ndarray
    var_background: np.ndarray
    g: float
    snip_M: int
    selected_method: str
    selected_order: Optional[int]
    delta_step_deg: float
    aic_table: list[dict[str, Any]]
    snip_background: np.ndarray
    snip_var_background: np.ndarray
    poly_background: Optional[np.ndarray]
    poly_var_background: Optional[np.ndarray]
    q1: dict[str, Any]
    q2: dict[str, Any]
    sigma_validated: bool
    diagnostics: dict[str, Any]
    correlation: CorrelationDiagnostics
    variants: dict[str, np.ndarray] = field(default_factory=dict)
    raw_sha256: Optional[str] = None
    gate_records: tuple[dict[str, Any], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CorrelationDiagnostics:
    """Gap-aware residual correlation and dispersion diagnostics for a scan."""

    rho1: float
    z_runs: float
    n_retained: int
    n1_pairs: int
    acf_lags: np.ndarray
    acf_values: np.ndarray
    acf_pair_counts: np.ndarray
    l_corr_steps: int
    l_corr_deg: Optional[float]
    tau_int: float
    block_sizes_used: tuple[int, ...]
    block_var_ratios: dict[int, float]
    g_point: float
    g_lag: Optional[float]
    g_bias_ratio: Optional[float]
    is_correlated: bool
    diagnosis_cause: str
    evidence_summary: str
    warnings: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# LLS domain transforms & Savitzky-Golay helpers
# ---------------------------------------------------------------------------


def lls_forward(y: np.ndarray) -> np.ndarray:
    """
    Forward Log-Log-Square-Root (LLS) variance-stabilizing transform:

        u_i = ln(ln(sqrt(max(y_i, 0) + 1) + 1) + 1)
    """
    y_pos = np.maximum(np.asarray(y, dtype=np.float64), 0.0)
    return np.log(np.log(np.sqrt(y_pos + 1.0) + 1.0) + 1.0)


def lls_inverse(u: np.ndarray) -> np.ndarray:
    """
    Exact inverse of ``lls_forward``:

        T^{-1}(u_i) = max([exp(exp(u_i) - 1) - 1]^2 - 1, 0)
    """
    u_arr = np.asarray(u, dtype=np.float64)
    reverted = (np.exp(np.exp(u_arr) - 1.0) - 1.0) ** 2 - 1.0
    return np.maximum(reverted, 0.0)


def _sg_noise_factor(window: int, polyorder: int) -> float:
    """Exact interior white-noise SD gain for a Savitzky-Golay kernel."""
    coeff = savgol_coeffs(int(window), int(polyorder), use="conv")
    return float(np.sqrt(np.sum(coeff * coeff)))


def _valid_odd_window(requested: int, n_pts: int, polyorder: int) -> Optional[int]:
    """Return a valid odd SG window <= n_pts and > polyorder, or None if impossible."""
    w = min(int(requested), n_pts if n_pts % 2 else n_pts - 1)
    if w % 2 == 0:
        w -= 1
    if w < 3 or w <= int(polyorder):
        return None
    return w


def _is_step_uniform(x: np.ndarray, rtol: float) -> Tuple[bool, float, float]:
    """Check whether 2θ spacing is uniform within relative tolerance ``rtol``."""
    deltas = np.diff(x)
    dx_med = float(np.median(deltas))
    if dx_med <= 0.0:
        return False, dx_med, float("inf")
    rel_dev = float(np.max(np.abs(deltas - dx_med)) / dx_med)
    return rel_dev <= rtol, dx_med, rel_dev


# ---------------------------------------------------------------------------
# Robust noise dispersion estimator
# ---------------------------------------------------------------------------


def _estimate_g_with_uncertainty(
    x: np.ndarray,
    y: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Estimate point-level dispersion ``g`` and its finite-sample relative SD.

    Uses the unbiased second-difference moment ratio
    ``sum(d2^2) / sum(y_{i+1} + 4 y_i + y_{i-1})`` (which remains exact at
    very low discrete Poisson counts where MAD/1.4826 breaks down), guarded
    against Bragg peak outliers when ``mask`` is None (including short scans),
    never discards an explicit mask to include excluded outliers, and computes a
    gap-aware MA(2) sandwich estimate of finite-sample relative uncertainty.
    """
    del x  # signature retained for API compatibility
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(y_arr)
    if n < 3:
        return 1.0, 1.0

    use = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)

    if mask is None and n >= 5:
        d2_all = y_arr[2:] - 2.0 * y_arr[1:-1] + y_arr[:-2]
        den_all = y_arr[2:] + 4.0 * y_arr[1:-1] + y_arr[:-2]
        finite_all = np.isfinite(d2_all) & np.isfinite(den_all)
        if n >= 40:
            n_blocks = min(25, max(5, (n - 2) // 20))
            block_size = (n - 2) // n_blocks
            block_gs: list[float] = []
            for b in range(n_blocks):
                s = b * block_size
                e = s + block_size
                ok = finite_all[s:e]
                if np.any(ok):
                    ds = float(np.sum(den_all[s:e][ok]))
                    if ds > 0.0:
                        block_gs.append(float(np.sum(d2_all[s:e][ok] ** 2)) / ds)
            g_init = float(np.percentile(block_gs, 40)) if block_gs else 1.0
        elif np.any(finite_all):
            den_fin = den_all[finite_all]
            tiny_den = max(1e-30, 1e-18 * float(np.max(den_fin)))
            z_all = np.where(den_fin > tiny_den, d2_all[finite_all] / np.sqrt(np.maximum(den_fin, tiny_den)), 0.0)
            mad_init = 1.4826 * float(np.median(np.abs(z_all - np.median(z_all))))
            g_init = mad_init * mad_init
        else:
            g_init = 1.0
        y_safe = np.where(np.isfinite(y_arr), y_arr, 0.0)
        y_max_safe = float(np.max(y_safe)) if y_safe.size else 0.0
        is_int_counts = y_max_safe >= 1.0 and bool(np.allclose(y_safe, np.rint(y_safe), atol=1e-9, rtol=0.0))
        g_floor = 1.0 if is_int_counts else resolve_intensity_floor(y_safe, g_init)
        g_init = max(g_init, g_floor)  # preliminary mask floor only — final g_hat is uncapped; bypassed once mask_fixed is built

        win = max(5, min(101, (n // 3) | 1)) if n < 40 else max(15, min(101, (n // 10) | 1))
        bg_med = median_filter(y_safe, size=win, mode="nearest")
        bg_mean = uniform_filter1d(y_safe, size=win, mode="nearest")
        bg_base = np.maximum(bg_med, np.minimum(bg_mean, bg_med + 2.0 * math.sqrt(g_init * max(float(np.median(bg_med)), g_floor))))
        bg_scale = np.maximum(bg_base, g_floor)

        y_sm3 = uniform_filter1d(y_safe, size=3, mode="nearest")
        sig_pt = np.sqrt(g_init * bg_scale)
        sig_sm3 = np.sqrt(g_init * bg_scale / 3.0)
        peak_pt = ((y_sm3 - bg_base) > 6.5 * np.maximum(sig_sm3, g_floor)) & (
            (y_safe - bg_base) > 5.0 * sig_pt
        )
        peak_pt[1:-1] |= np.abs(np.where(finite_all, d2_all, 0.0)) > (
            6.5 * np.sqrt(g_init * np.maximum(6.0 * bg_scale[1:-1], g_floor * g_floor))
        )
        peak_pt = binary_dilation(peak_pt, structure=np.ones(5, dtype=bool))
        min_keep = min(20, max(5, n // 2))
        if int(np.sum(use & ~peak_pt)) >= min_keep:
            use = use & ~peak_pt

    finite_pts = np.isfinite(y_arr)
    finite_triples = finite_pts[:-2] & finite_pts[1:-1] & finite_pts[2:]
    triples = use[:-2] & use[1:-1] & use[2:] & finite_triples
    idx = np.flatnonzero(triples)

    if len(idx) >= 10:
        d2 = y_arr[idx + 2] - 2.0 * y_arr[idx + 1] + y_arr[idx]
        denom = y_arr[idx + 2] + 4.0 * y_arr[idx + 1] + y_arr[idx]
        pos_map = np.full(n - 2, -1, dtype=int)
        pos_map[idx] = np.arange(len(idx))
        has_lag_offsets = True
    else:
        # Insufficient contiguous retained triples (e.g. fragmented mask or short scan).
        # Never silently discard an explicit mask to include excluded outliers.
        kept_idx = np.flatnonzero(use & finite_pts)
        if mask is None and len(kept_idx) < 10:
            kept_idx = np.flatnonzero(finite_pts)
        if len(kept_idx) < 3:
            return 1.0, 1.0
        y_k = y_arr[kept_idx]
        d2 = y_k[2:] - 2.0 * y_k[1:-1] + y_k[:-2]
        denom = y_k[2:] + 4.0 * y_k[1:-1] + y_k[:-2]
        gaps = np.diff(kept_idx)
        med_gap = max(int(np.median(gaps)), 1)
        even = (gaps[:-1] <= 2 * med_gap) & (gaps[1:] <= 2 * med_gap)
        if int(np.sum(even)) >= 10:
            d2 = d2[even]
            denom = denom[even]
        if len(d2) < 10:
            tiny_k = max(1e-30, 1e-18 * float(np.max(denom))) if denom.size else 1e-30
            z_k = np.where(denom > tiny_k, d2 / np.sqrt(np.maximum(denom, tiny_k)), 0.0)
            mad_k = 1.4826 * float(np.median(np.abs(z_k - np.median(z_k))))
            return max(mad_k * mad_k, 1e-30), float(math.sqrt(35.0 / (9.0 * max(len(d2), 1))))
        idx = np.arange(len(d2))
        pos_map = np.arange(len(d2))
        has_lag_offsets = False

    n_t = len(d2)
    den_sum = float(np.sum(denom))
    analytic_rel_var = 35.0 / (9.0 * max(n_t, 1))
    if den_sum <= 0.0:
        return 1e-30, float(math.sqrt(analytic_rel_var))

    g_hat = max(float(np.sum(d2 * d2)) / den_sum, 1e-30)
    r = d2 * d2 - g_hat * denom
    v_sum = float(np.sum(r * r))
    if has_lag_offsets:
        for lag in (1, 2):
            has_next = idx + lag < (n - 2)
            if np.any(has_next):
                other = pos_map[idx[has_next] + lag]
                ok = other >= 0
                if np.any(ok):
                    src = np.flatnonzero(has_next)[ok]
                    dst = other[ok]
                    v_sum += 2.0 * float(np.sum(r[src] * r[dst]))
    else:
        for lag in (1, 2):
            if n_t > lag:
                v_sum += 2.0 * float(np.sum(r[:-lag] * r[lag:]))

    emp_rel_var = (
        v_sum / (den_sum * den_sum * g_hat * g_hat)
        if g_hat > 0.0
        else analytic_rel_var
    )
    rel_sd = float(math.sqrt(max(emp_rel_var, 0.5 * analytic_rel_var)))
    return g_hat, rel_sd


def estimate_g(
    x: np.ndarray,
    y: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> float:
    """
    Estimate the robust dispersion factor ``g`` for ``Var(y_i) = g * B_i``.

    Uses the unbiased second-difference moment ratio over valid triples
    (with peak-outlier guarding when ``mask`` is None), avoiding the discrete
    low-count breakdown of Gaussian MAD scaling.
    """
    return _estimate_g_with_uncertainty(x, y, mask=mask)[0]


# ---------------------------------------------------------------------------
# Weighted Chebyshev polynomial fitting via lmfit (no dynamic exec)
# ---------------------------------------------------------------------------


def fit_chebyshev_lmfit(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    order: int,
    g: float,
    model_weights: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """
    Weighted Chebyshev polynomial fit on normalized 2θ using ``lmfit.Minimizer``.

    ``mask=True`` points participate in the fit. Performs two iteratively
    reweighted passes updating ``sigma = sqrt(max(g * background, 1))`` and
    propagates full parameter covariance into ``variance``.
    """
    from lmfit import Minimizer, Parameters

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mask_arr = np.asarray(mask, dtype=bool)

    n_fit = int(np.sum(mask_arr))
    if n_fit <= order + 1:
        raise ValueError(
            f"Too few retained points ({n_fit}) for Chebyshev order {order}."
        )

    xmin = float(x_arr.min())
    xmax = float(x_arr.max())
    span = xmax - xmin
    if span <= 0.0:
        raise ValueError("x must span a positive 2θ range for Chebyshev fitting.")

    t = (2.0 * x_arr - xmin - xmax) / span
    basis = np.polynomial.chebyshev.chebvander(t, order)
    basis_fit = basis[mask_arr]
    y_fit = y_arr[mask_arr]

    init_coeffs = np.polynomial.chebyshev.chebfit(t[mask_arr], y_fit, order)
    params = Parameters()
    for k, val in enumerate(init_coeffs):
        params.add(f"c{k}", value=float(val))

    floor = resolve_intensity_floor(y_arr, g)
    current = np.maximum(
        np.asarray(model_weights if model_weights is not None else y_arr, dtype=np.float64),
        floor,
    )

    coeff_names = [f"c{k}" for k in range(order + 1)]
    result = None

    for _ in range(2):
        sigma_fit = np.sqrt(poisson_variance_floor(current[mask_arr], g, floor=floor))
        weights_fit = 1.0 / sigma_fit

        def _residual(p: Any) -> np.ndarray:
            coeffs = np.array([p[name].value for name in coeff_names], dtype=np.float64)
            return (y_fit - basis_fit @ coeffs) * weights_fit

        minimizer = Minimizer(_residual, params, nan_policy="raise", scale_covar=False)
        result = minimizer.minimize(method="least_squares")
        params = result.params
        fitted_coeffs = np.array(
            [params[name].value for name in coeff_names], dtype=np.float64
        )
        current = np.maximum(basis @ fitted_coeffs, floor)

    assert result is not None
    final_coeffs = np.array(
        [result.params[name].value for name in coeff_names], dtype=np.float64
    )
    background = basis @ final_coeffs
    covariance = result.covar

    if covariance is None or not np.all(np.isfinite(covariance)):
        raise np.linalg.LinAlgError(
            f"lmfit did not estimate finite covariance for Chebyshev order {order}."
        )

    variance = np.maximum(
        np.einsum("ij,jk,ik->i", basis, covariance, basis),
        0.0,
    )
    sigma_bg = np.sqrt(poisson_variance_floor(background[mask_arr], g, floor=floor))
    residual = (y_fit - background[mask_arr]) / sigma_bg
    chi2 = float(residual @ residual)

    return {
        "background": background,
        "variance": variance,
        "residuals": residual,
        "chi2": chi2,
        "result": result,
        "coeffs": final_coeffs,
        "n_fit": n_fit,
        "order": order,
    }


# ---------------------------------------------------------------------------
# Residual independence diagnostics (Q2)
# ---------------------------------------------------------------------------


def lag1_and_runs(
    mask: np.ndarray, residual: np.ndarray
) -> Tuple[float, float, int]:
    """Return lag-1 autocorrelation ``rho1``, runs-test ``z``, and adjacent-pair count."""
    indices = np.flatnonzero(mask)
    if len(indices) < 2:
        return float("nan"), float("nan"), 0

    adjacent = np.diff(indices) == 1
    left = residual[:-1][adjacent]
    right = residual[1:][adjacent]

    rho = (
        float(np.corrcoef(left, right)[0, 1])
        if len(left) > 1 and np.std(left) > 0.0 and np.std(right) > 0.0
        else float("nan")
    )

    breaks = np.flatnonzero(np.diff(indices) != 1) + 1
    segments = np.split(residual, breaks)

    runs = 0
    expected = 0.0
    variance = 0.0

    for segment in segments:
        signs = np.sign(segment)
        signs = signs[signs != 0]
        n_seg = len(signs)
        if n_seg < 2:
            continue
        positive = int(np.sum(signs > 0))
        negative = n_seg - positive
        runs += 1 + int(np.sum(signs[1:] != signs[:-1]))
        if positive and negative:
            expected += 1.0 + 2.0 * positive * negative / n_seg
            variance += (
                2.0
                * positive
                * negative
                * (2.0 * positive * negative - n_seg)
                / (n_seg * n_seg * (n_seg - 1))
            )
        else:
            expected += 1.0

    z = (runs - expected) / math.sqrt(variance) if variance > 0.0 else float("nan")
    return rho, float(z), int(np.sum(adjacent))


def compute_gapped_acf(
    residuals: np.ndarray, mask: np.ndarray, max_lag: int, min_pairs: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ACF only from pairs retained at both ends; masked gaps are never bridged."""
    r = np.asarray(residuals, dtype=np.float64)
    use = np.asarray(mask, dtype=bool)
    if r.ndim != 1 or use.shape != r.shape:
        raise ValueError("residuals and mask must be matching 1-D arrays.")
    n_retained = int(np.sum(use))
    k_max = min(max(int(max_lag), 0), n_retained // 4)
    if n_retained < 20 or k_max < 1:
        return np.array([], dtype=int), np.array([], dtype=float), np.array([], dtype=int)

    values = r[use]
    mean = float(np.mean(values))
    var = float(np.var(values))
    lags = np.arange(1, k_max + 1, dtype=int)
    pair_counts = np.zeros(k_max, dtype=int)
    acf = np.full(k_max, np.nan, dtype=np.float64)
    if var <= 0.0 or not math.isfinite(var):
        return lags, acf, pair_counts

    for index, lag in enumerate(lags):
        valid = use[:-lag] & use[lag:]
        count = int(np.sum(valid))
        pair_counts[index] = count
        if count >= min_pairs:
            left = r[:-lag][valid] - mean
            right = r[lag:][valid] - mean
            acf[index] = float(np.sum(left * right) / (count * var))
    return lags, acf, pair_counts


def compute_block_variance_ratios(
    residuals: np.ndarray, mask: np.ndarray, block_sizes: Tuple[int, ...]
) -> dict[int, float]:
    """Measure variance inflation of block means within contiguous retained runs."""
    r = np.asarray(residuals, dtype=np.float64)
    use = np.asarray(mask, dtype=bool)
    if r.ndim != 1 or use.shape != r.shape:
        raise ValueError("residuals and mask must be matching 1-D arrays.")
    retained = r[use]
    var = float(np.var(retained)) if retained.size else 0.0
    if not math.isfinite(var) or var <= 0.0:
        return {}

    padded = np.concatenate(([False], use, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    segments = [r[start:end] for start, end in zip(starts, ends)]
    ratios: dict[int, float] = {}
    for block_size in sorted(set(int(b) for b in block_sizes if int(b) >= 2)):
        means = [
            segment[: (len(segment) // block_size) * block_size]
            .reshape(-1, block_size)
            .mean(axis=1)
            for segment in segments
            if len(segment) >= 2 * block_size
        ]
        if means:
            block_means = np.concatenate(means)
            if len(block_means) >= 2:
                ratios[block_size] = float(
                    block_size * np.var(block_means, ddof=1) / var
                )
    return ratios


def _estimate_lag_dispersion_with_uncertainty(
    y: np.ndarray,
    mask: np.ndarray,
    lag_k: int,
    *,
    min_pairs: int = 20,
    background: Optional[np.ndarray] = None,
) -> Tuple[Optional[float], float]:
    """Estimate lag-k dispersion ``g_lag`` and its finite-sample relative SD.

    When ``background`` is supplied, differences are taken on baseline-subtracted
    counts ``y - background`` while keeping raw counts ``y`` in the denominator
    so sloped/decaying baselines do not inflate ``g_lag``.
    """
    values = np.asarray(y, dtype=np.float64)
    use = np.asarray(mask, dtype=bool)
    n = len(values)
    if values.ndim != 1 or use.shape != values.shape or lag_k < 1 or lag_k >= n:
        return None, 0.0
    if background is not None:
        bg_arr = np.asarray(background, dtype=np.float64)
        if bg_arr.shape != values.shape:
            raise ValueError("background and y must have matching 1-D shapes.")
        net = values - bg_arr
        finite = np.isfinite(values) & np.isfinite(net)
    else:
        net = values
        finite = np.isfinite(values)
    valid = use[:-lag_k] & use[lag_k:] & finite[:-lag_k] & finite[lag_k:]
    idx = np.flatnonzero(valid)
    n_p = len(idx)
    if n_p < min_pairs:
        return None, 0.0
    d1 = net[idx + lag_k] - net[idx]
    denom = values[idx + lag_k] + values[idx]
    den_sum = float(np.sum(denom))
    analytic_rel_var = 3.0 / max(n_p, 1)
    if den_sum <= 0.0:
        return 1e-30, float(math.sqrt(analytic_rel_var))

    g_lag = max(float(np.sum(d1 * d1)) / den_sum, 1e-30)
    r = d1 * d1 - g_lag * denom
    pos_map = np.full(n - lag_k, -1, dtype=int)
    pos_map[idx] = np.arange(n_p)
    v_sum = float(np.sum(r * r))
    max_m = min(2 * lag_k, 20, n - lag_k - 1)
    for m in range(1, max_m + 1):
        weight = 1.0 - m / float(max_m + 1)
        has_next = idx + m < (n - lag_k)
        if np.any(has_next):
            other = pos_map[idx[has_next] + m]
            ok = other >= 0
            if np.any(ok):
                src = np.flatnonzero(has_next)[ok]
                dst = other[ok]
                v_sum += 2.0 * weight * float(np.sum(r[src] * r[dst]))

    emp_rel_var = (
        v_sum / (den_sum * den_sum * g_lag * g_lag)
        if g_lag > 0.0
        else analytic_rel_var
    )
    rel_sd = float(math.sqrt(max(emp_rel_var, 0.5 * analytic_rel_var)))
    return g_lag, rel_sd


def estimate_lag_dispersion_g(
    y: np.ndarray,
    mask: np.ndarray,
    lag_k: int,
    *,
    min_pairs: int = 20,
    background: Optional[np.ndarray] = None,
) -> Optional[float]:
    """Estimate count dispersion from differences separated beyond residual correlation."""
    return _estimate_lag_dispersion_with_uncertainty(
        y, mask, lag_k, min_pairs=min_pairs, background=background
    )[0]


def _correlation_summary(
    residuals: np.ndarray,
    mask: np.ndarray,
    y: np.ndarray,
    g_point: float,
    *,
    x: np.ndarray,
    cfg: BackgroundConfig,
    is_uniform: bool,
    dx: float,
    background: Optional[np.ndarray] = None,
) -> CorrelationDiagnostics:
    rho1, z_runs, n_adj = lag1_and_runs(mask, residuals[mask])
    n_retained = int(np.sum(mask))
    acf_lags, acf_values, pair_counts = compute_gapped_acf(
        residuals, mask, cfg.acf_max_lag, cfg.acf_min_pairs
    )
    l_corr_steps = 0
    acf_limit = 2.0 / math.sqrt(max(n_retained, 1))
    qualifying = [
        i for i, value in enumerate(acf_values)
        if math.isfinite(float(value)) and abs(float(value)) < acf_limit
    ]
    last_valid_index = next(
        (i for i in range(len(acf_values) - 1, -1, -1) if math.isfinite(float(acf_values[i]))),
        None,
    )
    for index in qualifying:
        if (
            index + 1 < len(acf_values)
            and math.isfinite(float(acf_values[index + 1]))
            and index + 1 in qualifying
        ):
            l_corr_steps = int(acf_lags[index]) - 1
            break
        if index == last_valid_index:
            l_corr_steps = int(acf_lags[index]) - 1
            break
    else:
        if len(acf_lags):
            l_corr_steps = int(acf_lags[-1])

    rho_limit = 2.0 / math.sqrt(max(n_adj, 1))
    is_correlated = not (
        math.isfinite(rho1)
        and math.isfinite(z_runs)
        and abs(rho1) < rho_limit
        and abs(z_runs) < cfg.q2_runs_z_limit
    )
    warnings: list[str] = []
    l_corr_deg: Optional[float] = None
    if is_uniform and math.isfinite(dx):
        l_corr_deg = l_corr_steps * dx
    else:
        warnings.append("NON_UNIFORM_INDEX_LAG_APPROX")
    positive_acf: list[float] = []
    for value in acf_values:
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            break
        positive_acf.append(float(value))
    tau_int = (
        float(1.0 + 2.0 * sum(positive_acf))
        if acf_values.size and math.isfinite(float(acf_values[0]))
        else float("nan")
    )
    block_ratios = compute_block_variance_ratios(residuals, mask, cfg.block_sizes)
    g_lag = (
        estimate_lag_dispersion_g(
            y,
            mask,
            max(l_corr_steps + 1, 2),
            min_pairs=cfg.acf_min_pairs,
            background=background,
        )
        if is_correlated
        else None
    )
    g_ratio = g_point / g_lag if g_lag is not None and g_lag > 0 else None
    if g_ratio is not None and g_ratio < cfg.g_bias_ratio_threshold:
        warnings.append("NOISE_SCALE_SMOOTHING_BIASED")
    if n_retained >= 20 and not np.any(pair_counts >= cfg.acf_min_pairs):
        warnings.append("FRAGMENTED_MASK_SHORT_SEGMENTS")

    evidence = (
        f"rho1={rho1:.4g}, z_runs={z_runs:.4g}, L_corr={l_corr_steps} steps, "
        f"g_point={g_point:.4g}, g_lag={g_lag if g_lag is not None else 'N/A'}, "
        f"block_ratios={block_ratios}"
    )
    return CorrelationDiagnostics(
        rho1=rho1,
        z_runs=z_runs,
        n_retained=n_retained,
        n1_pairs=n_adj,
        acf_lags=acf_lags,
        acf_values=acf_values,
        acf_pair_counts=pair_counts,
        l_corr_steps=l_corr_steps,
        l_corr_deg=l_corr_deg,
        tau_int=tau_int,
        block_sizes_used=tuple(block_ratios),
        block_var_ratios=block_ratios,
        g_point=float(g_point),
        g_lag=g_lag,
        g_bias_ratio=g_ratio,
        is_correlated=is_correlated,
        diagnosis_cause="INDETERMINATE",
        evidence_summary=evidence,
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# Pass-1 masking, local peak fitting, and metadata-gated Kβ masking
# ---------------------------------------------------------------------------


def first_pass_mask(
    x: np.ndarray,
    y: np.ndarray,
    g: float,
    cfg: BackgroundConfig,
    *,
    is_uniform: bool,
) -> Tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """
    Build the initial peak-free mask using an iterative low-order Chebyshev fit.

    Disables Savitzky-Golay smoothing when step spacing is non-uniform or when
    the scan is too short for the configured SG window/order.
    """
    n = len(x)
    dx = float(np.median(np.diff(x)))

    max_order_by_len = max(0, n - 3)
    pass1_order = min(cfg.pass1_cheb_order, max_order_by_len)
    # Keep pass-1 conservative on very short scans.
    if n < cfg.points_per_parameter * (pass1_order + 1):
        pass1_order = min(pass1_order, max(1 if n >= 6 else 0, (n // max(cfg.points_per_parameter, 1)) - 1))

    w = _valid_odd_window(cfg.sg_window, n, cfg.sg_order) if is_uniform else None
    sw = (
        _valid_odd_window(cfg.smooth_residual_window, n, cfg.smooth_residual_order)
        if is_uniform
        else None
    )

    if w is not None:
        ys = savgol_filter(y, w, cfg.sg_order, mode="interp")
    else:
        ys = np.array(y, dtype=np.float64, copy=True)

    noise_gain = (
        _sg_noise_factor(sw, cfg.smooth_residual_order) if sw is not None else 1.0
    )

    dilation = max(1, int(math.ceil(cfg.dilation_deg / max(dx, 1e-12))))
    structure = np.ones(2 * dilation + 1, dtype=bool)

    floor = resolve_intensity_floor(y, g)
    mask = np.ones(n, dtype=bool)
    previous = np.maximum(ys, floor)
    last_fit: Optional[dict[str, Any]] = None
    converged = False
    iters_done = 0
    warning: Optional[str] = None

    min_keep = max(pass1_order + 2, 5)

    for iteration in range(1, cfg.max_mask_iter + 1):
        iters_done = iteration
        fit = fit_chebyshev_lmfit(x, y, mask, pass1_order, g, model_weights=previous)
        last_fit = fit

        previous = np.maximum(fit["background"], floor)
        sigma = np.sqrt(poisson_variance_floor(previous, g, floor=floor))
        raw = (y - previous) / sigma

        if sw is not None:
            smooth = savgol_filter(raw, sw, cfg.smooth_residual_order, mode="interp")
            reject = (
                (smooth > cfg.smooth_residual_threshold)
                | (smooth < -cfg.k_lo)
                | (raw >= cfg.k_hi)
            )
        else:
            reject = (raw >= cfg.k_hi) | (raw <= -cfg.k_lo)

        expanded = binary_dilation(reject, structure=structure)
        new_mask = ~expanded

        if int(np.sum(new_mask)) < min_keep:
            warning = (
                f"Pass-1 clipping stopped at iteration {iteration}: "
                f"next mask retained only {int(np.sum(new_mask))} points (< {min_keep})."
            )
            break

        if np.array_equal(new_mask, mask):
            converged = True
            break

        mask = new_mask

    if last_fit is None:
        last_fit = fit_chebyshev_lmfit(x, y, mask, pass1_order, g, model_weights=previous)

    if not converged and warning is None:
        warning = (
            f"Pass-1 mask reached max_mask_iter={cfg.max_mask_iter} without exact convergence; "
            "retaining last valid mask."
        )

    info: dict[str, Any] = {
        "pass1_order": pass1_order,
        "iterations": iters_done,
        "converged": converged,
        "retained_fraction": float(mask.mean()),
        "n_retained": int(mask.sum()),
        "dilation_points": dilation,
        "sg_applied": w is not None,
        "smooth_window": w,
        "smooth_residual_applied": sw is not None,
        "smooth_residual_window": sw,
        "smooth_residual_order": cfg.smooth_residual_order,
        "sg_noise_gain": noise_gain,
        "k_hi": cfg.k_hi,
        "k_lo": cfg.k_lo,
        "smoothed_high_cut": cfg.smooth_residual_threshold,
        "warning": warning,
    }
    return mask, last_fit, info


def _pvoigt_linear(
    x: np.ndarray,
    center: float,
    height: float,
    gamma: float,
    eta: float,
    intercept: float,
    slope: float,
) -> np.ndarray:
    """Pseudo-Voigt peak profile plus a local linear background term."""
    z = (x - center) / gamma
    shape = (
        eta / (1.0 + 4.0 * z * z)
        + (1.0 - eta) * np.exp(-4.0 * np.log(2.0) * z * z)
    )
    return intercept + slope * (x - center) + height * shape


def _fit_local_pseudovoigt(
    x: np.ndarray,
    y: np.ndarray,
    background: np.ndarray,
    g: float,
    candidate: dict[str, Any],
) -> Optional[dict[str, float]]:
    """Weighted local pseudo-Voigt + linear background fit for a peak candidate."""
    from lmfit import Model

    pvoigt_model = Model(
        _pvoigt_linear,
        independent_vars=["x"],
        name="pseudo_voigt_plus_linear",
    )

    dx = float(np.median(np.diff(x)))
    center = float(candidate["center"])
    width = max(float(candidate["width"]), 0.05)
    half = max(1.5, 2.0 * width)
    use = np.abs(x - center) <= half

    if int(np.sum(use)) < 10:
        return None

    xx = x[use]
    yy = y[use]
    floor = resolve_intensity_floor(y, g)
    sigma = np.sqrt(poisson_variance_floor(background[use], g, floor=floor))

    edge = np.abs(xx - center) > 0.7 * half
    intercept = float(np.median(yy[edge])) if np.any(edge) else float(np.median(yy))
    height0 = max(
        float(np.max(yy - background[use])),
        float(candidate["prominence"]),
        floor,
    )

    params = pvoigt_model.make_params(
        center=center,
        height=height0,
        gamma=min(max(width, 0.05), 2.5),
        eta=0.5,
        intercept=intercept,
        slope=0.0,
    )
    params["center"].set(
        min=center - max(0.15, 2.0 * dx),
        max=center + max(0.15, 2.0 * dx),
    )
    params["height"].set(
        min=0.0,
        max=max(10.0 * height0, 10.0 * float(np.max(yy)), floor),
    )
    params["gamma"].set(
        min=max(dx, 0.02),
        max=min(3.5, max(0.25, 5.0 * width)),
    )
    params["eta"].set(min=0.0, max=1.0)
    params["intercept"].set(
        min=float(np.min(yy) - 3.0 * np.max(sigma)),
        max=float(np.max(yy) + 3.0 * np.max(sigma)),
    )

    try:
        result = pvoigt_model.fit(
            yy,
            params=params,
            x=xx,
            weights=1.0 / sigma,
            method="least_squares",
            scale_covar=False,
            nan_policy="raise",
        )
    except Exception:
        return None

    height = float(result.params["height"].value)
    height_se = result.params["height"].stderr
    if height_se is None or not math.isfinite(height_se) or height_se <= 0.0:
        return None

    return {
        "center": float(result.params["center"].value),
        "height": height,
        "gamma": float(result.params["gamma"].value),
        "eta": float(result.params["eta"].value),
        "height_se": float(height_se),
        "height_snr": height / float(height_se),
        "local_chi2_red": float(result.redchi),
    }


def detect_and_fit_peaks(
    x: np.ndarray,
    y: np.ndarray,
    first_background: np.ndarray,
    g: float,
    cfg: BackgroundConfig,
    *,
    is_uniform: bool,
) -> Tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Detect peak candidates with SciPy and fit local pseudo-Voigt profiles.

    Never halts on arbitrary candidate counts (handles 0 peaks for blanks or
    amorphous scans cleanly).
    """
    dx = float(np.median(np.diff(x)))
    n = len(x)
    w = _valid_odd_window(cfg.sg_window, n, cfg.sg_order) if is_uniform else None

    net = y - first_background
    if w is not None:
        smooth = savgol_filter(net, w, cfg.sg_order, mode="interp")
        sg_gain = _sg_noise_factor(w, cfg.sg_order)
    else:
        smooth = net
        sg_gain = 1.0

    floor = resolve_intensity_floor(y, g)
    sigma_pt = np.sqrt(poisson_variance_floor(first_background, g, floor=floor))
    sigma_sm = float(np.median(sigma_pt) * sg_gain)
    prom_thresh = cfg.candidate_prominence_sigma * sigma_sm

    distance = max(1, int(round(cfg.min_peak_separation_deg / max(dx, 1e-12))))
    peak_idx, props = find_peaks(smooth, prominence=prom_thresh, distance=distance)

    if len(peak_idx):
        widths = peak_widths(smooth, peak_idx, rel_height=0.5)[0] * dx
        keep = widths >= cfg.min_width_deg
        peak_idx = peak_idx[keep]
        widths = widths[keep]
        prominences = props.get("prominences", np.zeros(len(keep)))[keep]
    else:
        widths = np.array([], dtype=np.float64)
        prominences = np.array([], dtype=np.float64)

    # Check candidate prominence on a small ringing-free moving average (3-pt boxcar has
    # strictly positive weights, so unlike wide cubic SG it cannot create Gibbs sidelobes).
    ringfree = (
        np.convolve(np.pad(net, 1, mode="edge"), np.full(3, 1.0 / 3.0), mode="valid")
        if n >= 3
        else net
    )
    rf_peaks, rf_props = find_peaks(ringfree, prominence=0.0)
    rf_prom_by_idx: dict[int, float] = {
        int(p_i): float(p_val)
        for p_i, p_val in zip(rf_peaks, rf_props.get("prominences", ()))
    }

    candidates = []
    for j, width, prom in zip(peak_idx, widths, prominences):
        ji = int(j)
        # Reject sharp-peak SG Gibbs sidelobes: a genuine peak must show positive
        # prominence in the ringing-free signal within +/-2 samples of the SG crest.
        lo_j = max(0, ji - 2)
        hi_j = min(n, ji + 3)
        local_rf_prom = max(
            (rf_prom_by_idx.get(k, 0.0) for k in range(lo_j, hi_j)),
            default=0.0,
        )
        # Also verify the crest rises above both immediate local troughs in ringfree.
        if local_rf_prom < 2.5 * float(sigma_pt[ji]):
            continue
        candidates.append(
            {
                "index": ji,
                "center": float(x[ji]),
                "width": float(width),
                "prominence": float(prom),
                "raw_local_max": float(np.max(net[lo_j:hi_j])),
            }
        )

    fitted: list[dict[str, Any]] = []
    for cand in candidates:
        fit = _fit_local_pseudovoigt(x, y, first_background, g, cand)
        if fit is None or fit["height_snr"] < cfg.min_height_snr:
            continue
        # Guard against a weak candidate swallowing a much taller neighboring peak.
        local_ref = max(float(cand["prominence"]), float(cand["raw_local_max"]), floor)
        if fit["height"] > 3.0 * local_ref:
            continue
        fitted.append({**cand, **fit})

    det: dict[str, Any] = {
        "count": len(candidates),
        "accepted_count": len(fitted),
        "sg_applied": w is not None,
        "sg_window": w,
        "sg_noise_gain": sg_gain,
        "sigma_point_median": float(np.median(sigma_pt)),
        "sigma_sm": sigma_sm,
        "prominence_threshold": prom_thresh,
        "min_width_deg": cfg.min_width_deg,
    }
    return fitted, det


def _resolve_kbeta_params(
    cfg: BackgroundConfig,
    metadata: Optional[Mapping[str, Any]],
    provenance: Optional[Mapping[str, ProvenanceEntry]],
    *,
    default_tube: Optional[str] = "cu",
) -> Tuple[Optional[bool], Optional[float], Optional[float], str]:
    """
    Resolve metadata-gated Kβ masking inputs.

    Kβ masking is enabled when ``kbeta_filtered is False`` AND both
    ``lambda_primary_A`` and ``kbeta_wavelength_A`` are resolved (explicitly, from
    confirmed metadata, or via ``default_tube`` fallback when radiation permits).
    """
    meta = metadata or {}
    prov = provenance or {}

    def _confirmed_value(key: str) -> Any:
        if key not in meta or meta[key] is None:
            return None
        if key in prov and prov[key].provenance not in _CONFIRMED_PROVENANCES:
            return None
        return meta[key]

    kbeta_filtered = cfg.kbeta_filtered
    if kbeta_filtered is None:
        meta_kb = _confirmed_value("kbeta_filtered")
        if isinstance(meta_kb, bool):
            kbeta_filtered = meta_kb

    lambda_primary = cfg.lambda_primary_A
    if lambda_primary is None:
        for key in ("k_alpha1_angstrom", "wavelength_angstrom", "lambda_kalpha1"):
            val = _confirmed_value(key)
            if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0:
                lambda_primary = float(val)
                break

    kbeta_wavelength = cfg.kbeta_wavelength_A
    if kbeta_wavelength is None:
        val = _confirmed_value("kbeta_wavelength_angstrom")
        if isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0:
            kbeta_wavelength = float(val)

    if kbeta_filtered is not False:
        reason = (
            "skipped: kbeta_filtered is True"
            if kbeta_filtered is True
            else "skipped: kbeta_filtered is unknown/None"
        )
        return kbeta_filtered, lambda_primary, kbeta_wavelength, reason

    tube_key = default_tube.strip().lower() if default_tube is not None else None
    if (
        cfg.lambda_primary_A is None
        and cfg.kbeta_wavelength_A is None
        and kbeta_wavelength is None
        and tube_key is not None
        and tube_key in TUBE_WAVELENGTHS_ANGSTROM
        and radiation_matches_tube(meta.get("radiation"), tube_key)
    ):
        tube_ka1, _, tube_kb1 = TUBE_WAVELENGTHS_ANGSTROM[tube_key]
        if lambda_primary is None:
            if (
                _confirmed_value("k_alpha2_angstrom") is None
                and _confirmed_value("lambda_kalpha2") is None
            ):
                lambda_primary = tube_ka1
                kbeta_wavelength = tube_kb1
        elif abs(lambda_primary - tube_ka1) / tube_ka1 < 0.005:
            kbeta_wavelength = tube_kb1

    if lambda_primary is None or kbeta_wavelength is None:
        missing = []
        if lambda_primary is None:
            missing.append("lambda_primary_A")
        if kbeta_wavelength is None:
            missing.append("kbeta_wavelength_A")
        return (
            kbeta_filtered,
            lambda_primary,
            kbeta_wavelength,
            f"skipped: missing required wavelength(s): {', '.join(missing)}",
        )

    return kbeta_filtered, lambda_primary, kbeta_wavelength, "enabled"


def _kbeta_from_primary(
    center_deg: float, lambda_primary_A: float, kbeta_wavelength_A: float
) -> Optional[float]:
    q = (kbeta_wavelength_A / lambda_primary_A) * math.sin(math.radians(center_deg / 2.0))
    return math.degrees(2.0 * math.asin(q)) if 0.0 < q < 1.0 else None


def make_pass2_mask(
    x: np.ndarray,
    first_mask: np.ndarray,
    first_background: np.ndarray,
    g: float,
    peaks: Sequence[dict[str, Any]],
    cfg: BackgroundConfig,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    provenance: Optional[Mapping[str, ProvenanceEntry]] = None,
    default_tube: Optional[str] = "cu",
) -> Tuple[np.ndarray, dict[str, Any]]:
    """
    Build the refined fixed background mask (``mask_fixed``).

    Pass 2 is cumulative: it starts from ``first_mask`` and can only remove more
    points. Fitted-peak tails and configured/metadata-gated Kβ positions are then
    excluded from that mask.
    """
    dx = float(np.median(np.diff(x)))
    floor = resolve_intensity_floor(first_background, g)
    sigma_pt = np.sqrt(poisson_variance_floor(first_background, g, floor=floor))
    tau = 0.25 * float(np.median(sigma_pt))

    mask = np.array(first_mask, dtype=bool, copy=True)
    exclusions: list[dict[str, float]] = []
    rolled_back_exclusions: list[dict[str, float]] = []
    source = "pass1_only"
    warning: Optional[str] = None
    if peaks:
        source = "pass1_and_fitted_peaks"
        for p in peaks:
            gamma = float(p["gamma"])
            dt = (gamma / 2.0) * math.sqrt(
                max(float(p["eta"]) * float(p["height"]) / max(tau, 1e-12), 0.0)
            )
            h = min(max(3.5 * gamma, dt), 8.0 * gamma)
            mask &= ~((x >= p["center"] - h) & (x <= p["center"] + h + dx))
            exclusions.append(
                {
                    "center": float(p["center"]),
                    "gamma": gamma,
                    "d_tau": dt,
                    "half_width": h,
                }
            )
        if int(np.sum(mask)) < 5:
            warning = (
                "Pass-2 fitted-peak exclusions would retain fewer than 5 points; "
                "stopped those exclusions and kept the cumulative Pass-1 mask."
            )
            mask = np.array(first_mask, dtype=bool, copy=True)
            rolled_back_exclusions = exclusions
            exclusions = []
            source = "pass1_fallback_overmasked"

    kb_filtered, lam_prim, lam_kb, kb_reason = _resolve_kbeta_params(
        cfg, metadata, provenance, default_tube=default_tube
    )
    beta_positions: list[float] = []
    kb_applied = False

    if kb_reason == "enabled" and lam_prim is not None and lam_kb is not None:
        kb_applied = True
        for p in peaks:
            pos = _kbeta_from_primary(float(p["center"]), lam_prim, lam_kb)
            if pos is not None and float(x.min()) <= pos <= float(x.max()):
                beta_positions.append(pos)

    if kb_filtered is not True and cfg.kbeta_positions:
        for z in cfg.kbeta_positions:
            zf = float(z)
            if float(x.min()) <= zf <= float(x.max()):
                beta_positions.append(zf)
                kb_applied = True

    beta_positions = sorted(set(round(z, 5) for z in beta_positions))
    for center in beta_positions:
        if peaks:
            nearest = min(peaks, key=lambda p: abs(float(p["center"]) - center))
            h = max(3.5 * float(nearest["gamma"]), dx)
        else:
            h = max(0.20, 3.0 * dx)
        mask &= ~((x >= center - h) & (x <= center + h + dx))
    if beta_positions:
        if source == "pass1_only":
            source = "pass1_and_kbeta"
        else:
            source += "_and_kbeta"
    if int(np.sum(mask)) < 5:
        warning = (
            (warning + " " if warning else "")
            + "Pass-2 Kβ exclusions leave fewer than 5 background points; "
            "the exclusions were retained and downstream fitting may be unavailable."
        )

    info: dict[str, Any] = {
        "source": source,
        "n_peaks": len(peaks),
        "peak_exclusions": exclusions,
        "rolled_back_peak_exclusions": rolled_back_exclusions,
        "kbeta_masking_applied": kb_applied,
        "kbeta_masking_reason": kb_reason,
        "kbeta_filtered": kb_filtered,
        "lambda_primary_A": lam_prim,
        "kbeta_wavelength_A": lam_kb,
        "kbeta_positions": beta_positions,
        "retained_fraction": float(mask.mean()),
        "n_points": int(mask.sum()),
        "warning": warning,
    }
    return mask, info


# ---------------------------------------------------------------------------
# SNIP baseline estimation in the exact LLS domain + synthetic tail bias
# ---------------------------------------------------------------------------


def snip_baseline(
    y: np.ndarray,
    M: int,
    cfg: BackgroundConfig,
    *,
    is_uniform: bool = True,
    baseline: Optional[Baseline] = None,
    scale: float = 1.0,
) -> Tuple[np.ndarray, bool, Optional[int]]:
    """
    Pre-smooth (when step is uniform), LLS-transform, clip with ``pybaselines``
    SNIP, and apply the exact inverse LLS transform.

    Returns ``(baseline_array, sg_applied, sg_window_used)``.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(y_arr)
    window = (
        _valid_odd_window(cfg.snip_smooth_window, n, cfg.snip_smooth_order)
        if is_uniform
        else None
    )

    if window is not None:
        y_work = np.maximum(
            savgol_filter(y_arr, window, cfg.snip_smooth_order, mode="interp"),
            0.0,
        )
        sg_applied = True
    else:
        y_work = np.maximum(y_arr, 0.0)
        sg_applied = False

    s = float(scale)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError("scale must be finite and positive.")
    u = lls_forward(y_work / s)
    algorithm = baseline if baseline is not None else Baseline()
    u_clipped, _ = algorithm.snip(
        u,
        max_half_window=int(M),
        decreasing=True,
        smooth_half_window=None,
        filter_order=cfg.snip_filter_order,
    )
    reverted = lls_inverse(u_clipped) * s
    return reverted, sg_applied, window


def calibrate_snip_tail_bias(
    level: float,
    g: float,
    M: int,
    n_points: int,
    cfg: BackgroundConfig,
    *,
    is_uniform: bool,
    dx: float,
    peak_gamma_deg: float,
    peak_height: float,
    scale: float = 1.0,
) -> dict[str, Any]:
    """
    Per-``M`` synthetic Gaussian + Lorentzian tail-bias calibration for SNIP.

    Simulates a flat baseline plus alternating Gaussian and Lorentzian peaks
    with heteroscedastic noise scaled by ``g``, runs ``snip_baseline``, and
    measures the mean downward clipping bias and scatter under peak tails.
    """
    n_trials = int(cfg.snip_bias_trials)
    if n_trials <= 0:
        return {
            "bias": 0.0,
            "bias_sd": 0.0,
            "trials": 0,
            "peak_models": ("gaussian", "lorentzian"),
            "calibration_type": "disabled",
        }

    rng = np.random.default_rng(cfg.snip_seed + int(M))
    estimator = Baseline()

    # Build a synthetic coordinate grid matching the real scan spacing and length.
    x_sim = np.arange(n_points, dtype=np.float64) * max(dx, 1e-6)
    span = float(x_sim[-1] - x_sim[0]) if n_points > 1 else 1.0
    gamma = max(float(peak_gamma_deg), 2.0 * max(dx, 1e-6))
    floor = float(scale)
    amp = max(float(peak_height), 3.0 * math.sqrt(max(g * level, floor * floor)))

    # Place up to 2 synthetic peaks well inside the interior (Gaussian & Lorentzian).
    if span > 8.0 * gamma and n_points >= 40:
        centers = [x_sim[0] + 0.33 * span, x_sim[0] + 0.67 * span]
        z0 = (x_sim - centers[0]) / gamma
        z1 = (x_sim - centers[1]) / gamma
        gaussian_peak = amp * np.exp(-4.0 * math.log(2.0) * z0 * z0)
        lorentzian_peak = amp / (1.0 + 4.0 * z1 * z1)
        synth_peaks = gaussian_peak + lorentzian_peak
        # Measure bias specifically in the peak-tail neighborhoods (1..4 FWHM from centers).
        tail_mask = ((np.abs(z0) >= 0.5) & (np.abs(z0) <= 4.0)) | (
            (np.abs(z1) >= 0.5) & (np.abs(z1) <= 4.0)
        )
    else:
        synth_peaks = np.zeros(n_points, dtype=np.float64)
        tail_mask = np.ones(n_points, dtype=bool)

    edge = min(max(int(M), 1), max((n_points - 1) // 4, 1))
    interior = np.zeros(n_points, dtype=bool)
    if n_points > 2 * edge:
        interior[edge : n_points - edge] = True
    else:
        interior[:] = True

    eval_mask = interior & tail_mask
    if int(np.sum(eval_mask)) < 5:
        eval_mask = interior

    true_bg = np.full(n_points, float(level), dtype=np.float64)
    mean_profile = true_bg + synth_peaks
    sigma = np.sqrt(poisson_variance_floor(mean_profile, g, floor=floor))

    offsets: list[float] = []
    for _ in range(n_trials):
        sim = np.maximum(rng.normal(mean_profile, sigma), 0.0)
        b_sim, _, _ = snip_baseline(
            sim, M, cfg, is_uniform=is_uniform, baseline=estimator, scale=floor
        )
        offsets.append(float(np.mean(b_sim[eval_mask] - true_bg[eval_mask])))

    bias = float(np.mean(offsets))
    bias_sd = float(np.std(offsets, ddof=1)) if len(offsets) > 1 else 0.0
    return {
        "bias": bias,
        "bias_sd": bias_sd,
        "trials": n_trials,
        "peak_models": ("gaussian", "lorentzian"),
        "calibration_type": "synthetic_gaussian_lorentzian_tail",
        "eval_points": int(np.sum(eval_mask)),
    }


def compute_snip_variance(
    y: np.ndarray,
    snip_bg: np.ndarray,
    g: float,
    bias_sd: float,
) -> np.ndarray:
    """
    Explicit SNIP background variance (never borrowed from Chebyshev):

        Var(B_snip) = g * max(y - B_snip, 0) + bias_sd^2
    """
    y_arr = np.asarray(y, dtype=np.float64)
    b_arr = np.asarray(snip_bg, dtype=np.float64)
    return g * np.maximum(y_arr - b_arr, 0.0) + float(bias_sd) ** 2


# ---------------------------------------------------------------------------
# Public Stage 2 / Module 1 entry points
# ---------------------------------------------------------------------------


def compute_background(
    x: np.ndarray,
    y: np.ndarray,
    *,
    config: Optional[BackgroundConfig] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    provenance: Optional[Mapping[str, ProvenanceEntry]] = None,
    registry: Optional[GateRegistry] = None,
    raw_sha256: Optional[str] = None,
    default_tube: Optional[str] = "cu",
) -> BackgroundResult:
    """
    Execute the complete Stage 2 / Module 1 background estimation workflow.

    Steps:
      1. Pass-1 rough Chebyshev background, peak masking, metadata-gated Kβ
         masking, and refined second-difference MAD dispersion ``g``.
      2. Dynamic-order Chebyshev candidate fits (``n_mask >= 50 * (p + 1)``)
         with lowest-AIC selection (``ΔAIC < 2.0`` tie-breaking window).
      3. SNIP baseline in the exact LLS domain (SG disabled on non-uniform steps)
         with per-``M`` synthetic Gaussian+Lorentzian tail-bias calibration and
         explicit ``Var(B_snip) = g * max(y - B_snip, 0) + bias_sd^2``.
      4. Method resolution (``auto`` / ``snip`` / ``chebyshev``) and diagnostic
         gates Q1 (dispersion consistency) and Q2 (flatness & autocorrelation).
    """
    cfg = config if config is not None else BackgroundConfig()
    cfg.validate()

    x_arr = np.array(x, dtype=np.float64, copy=True)
    y_arr = np.array(y, dtype=np.float64, copy=True)

    if (
        x_arr.ndim != 1
        or y_arr.shape != x_arr.shape
        or len(x_arr) < 10
        or np.any(~np.isfinite(x_arr))
        or np.any(~np.isfinite(y_arr))
        or np.any(np.diff(x_arr) <= 0.0)
        or np.any(y_arr < 0.0)
    ):
        raise ValueError(
            "x/y must be finite matching 1-D arrays (>= 10 pts), x strictly increasing, y >= 0."
        )

    active_registry = registry if registry is not None else GateRegistry(verbose=False)
    is_uniform, dx, step_rel_dev = _is_step_uniform(x_arr, cfg.uniform_step_rtol)
    scan_status = str((metadata or {}).get("scan_processing_status", "unknown"))
    if scan_status not in {"raw", "smoothed", "rebinned", "unknown"}:
        raise ValueError(f"Invalid scan_processing_status={scan_status!r}.")

    # ------------------------------------------------------------------
    # Step 1: Pass-1 rough background, peak mask, Kβ gate, refined g
    # ------------------------------------------------------------------
    g_prelim_point, _ = _estimate_g_with_uncertainty(x_arr, y_arr)
    first_mask, first_fit, first_info = first_pass_mask(
        x_arr, y_arr, g_prelim_point, cfg, is_uniform=is_uniform
    )
    floor_prelim = resolve_intensity_floor(y_arr, g_prelim_point)
    sigma_first = np.sqrt(
        poisson_variance_floor(first_fit["background"][first_mask], g_prelim_point, floor=floor_prelim)
    )
    first_resid_full = np.zeros(len(y_arr), dtype=np.float64)
    first_resid_full[first_mask] = (
        y_arr[first_mask] - first_fit["background"][first_mask]
    ) / sigma_first
    first_corr = _correlation_summary(
        first_resid_full,
        first_mask,
        y_arr,
        g_prelim_point,
        x=x_arr,
        cfg=cfg,
        is_uniform=is_uniform,
        dx=dx,
        background=first_fit["background"],
    )
    first_smoothing_biased = (
        first_corr.is_correlated
        and first_corr.l_corr_steps <= 15
        and first_corr.g_lag is not None
        and first_corr.g_lag > g_prelim_point
        and (
            (
                first_corr.g_bias_ratio is not None
                and first_corr.g_bias_ratio < cfg.g_bias_ratio_threshold
            )
            or scan_status in {"smoothed", "rebinned"}
        )
    )
    if first_smoothing_biased:
        assert first_corr.g_lag is not None
        g_prelim = float(first_corr.g_lag)
        first_mask, first_fit, first_info = first_pass_mask(
            x_arr, y_arr, g_prelim, cfg, is_uniform=is_uniform
        )
    else:
        g_prelim = g_prelim_point

    peaks, peak_info = detect_and_fit_peaks(
        x_arr, y_arr, first_fit["background"], g_prelim, cfg, is_uniform=is_uniform
    )
    mask_fixed, mask_info = make_pass2_mask(
        x_arr,
        first_mask,
        first_fit["background"],
        g_prelim,
        peaks,
        cfg,
        metadata=metadata,
        provenance=provenance,
        default_tube=default_tube,
    )
    g_point, g_rel_sample_pt = _estimate_g_with_uncertainty(
        x_arr, y_arr, mask=mask_fixed
    )
    n_mask = int(np.sum(mask_fixed))

    floor_pt = resolve_intensity_floor(y_arr, g_point)
    sigma_mask0 = np.sqrt(
        poisson_variance_floor(first_fit["background"][mask_fixed], g_point, floor=floor_pt)
    )
    resid_mask0 = np.zeros(len(y_arr), dtype=np.float64)
    resid_mask0[mask_fixed] = (
        y_arr[mask_fixed] - first_fit["background"][mask_fixed]
    ) / sigma_mask0
    mask_corr0 = _correlation_summary(
        resid_mask0,
        mask_fixed,
        y_arr,
        g_point,
        x=x_arr,
        cfg=cfg,
        is_uniform=is_uniform,
        dx=dx,
        background=first_fit["background"],
    )
    g = g_point
    g_rel_sample = g_rel_sample_pt
    g_smoothing_corrected = False
    if (
        mask_corr0.is_correlated
        and mask_corr0.l_corr_steps <= 15
        and mask_corr0.g_lag is not None
        and mask_corr0.g_lag > g_point
        and (
            (
                mask_corr0.g_bias_ratio is not None
                and mask_corr0.g_bias_ratio < cfg.g_bias_ratio_threshold
            )
            or scan_status in {"smoothed", "rebinned"}
        )
    ):
        lag_k0 = max(mask_corr0.l_corr_steps + 1, 2)
        g_lag0, g_lag_rsd0 = _estimate_lag_dispersion_with_uncertainty(
            y_arr,
            mask_fixed,
            lag_k0,
            min_pairs=cfg.acf_min_pairs,
            background=first_fit["background"],
        )
        if g_lag0 is not None and g_lag0 > g_point:
            g = float(g_lag0)
            g_rel_sample = g_lag_rsd0
            g_smoothing_corrected = True

    # ------------------------------------------------------------------
    # Steps 2-4 helper (runs once in the common case; at most twice if a
    # higher-order fit exposes short-range smoothing after mask_corr0 had l_corr_steps > 15)
    # ------------------------------------------------------------------
    eligible_orders = [
        int(p)
        for p in sorted(set(cfg.candidate_orders))
        if n_mask >= cfg.points_per_parameter * (int(p) + 1)
    ]

    max_M = max(cfg.snip_min_M, int(cfg.snip_max_M_fraction * len(x_arr)))
    if cfg.snip_half_window is not None:
        M = int(cfg.snip_half_window)
    elif peaks:
        widest_gamma = max(float(p["gamma"]) for p in peaks)
        M = int(round(cfg.snip_width_factor * widest_gamma / max(dx, 1e-12)))
    else:
        M = int(round(0.5 / max(dx, 1e-12)))
    M = max(cfg.snip_min_M, min(M, max_M))

    med_mask_raw = float(np.median(y_arr[mask_fixed]))
    peak_gamma_ref = max(
        (float(p["gamma"]) for p in peaks), default=max(M * dx / 2.0, 2.0 * dx)
    )
    peak_height_ref = max(
        (float(p["height"]) for p in peaks),
        default=max(float(np.max(y_arr) - med_mask_raw), 0.0),
    )
    Ms = sorted(
        {
            max(1, min(int(round(M * frac)), max_M))
            for frac in cfg.snip_width_fractions
        }
        | {M}
    )
    baseline_obj = Baseline(x_data=x_arr)
    def _fit_models_and_diagnose(g_active: float) -> dict[str, Any]:
        floor_active = resolve_intensity_floor(y_arr, g_active)
        # Only rescale SNIP into count-scale LLS when intensities are genuinely
        # sub-count-scale (median < 10 or g * median < 1); unscaled smoothed scans
        # with y ~ 100 keep snip_scale = 1.0.
        snip_scale = (
            floor_active
            if (floor_active < 1.0 and (med_mask_raw < 10.0 or g_active * med_mask_raw < 1.0))
            else 1.0
        )
        level_active = max(med_mask_raw, floor_active)
        fits: dict[int, dict[str, Any]] = {}
        aic_table: list[dict[str, Any]] = []
        for order in eligible_orders:
            try:
                fit = fit_chebyshev_lmfit(x_arr, y_arr, mask_fixed, order, g_active)
            except (ValueError, np.linalg.LinAlgError):
                continue
            rho, z_runs, n_adj = lag1_and_runs(mask_fixed, fit["residuals"])
            dof_c = max(n_mask - order - 1, 1)
            aic_table.append(
                {
                    "order": order,
                    "chi2": fit["chi2"],
                    "chi2_red": fit["chi2"] / dof_c,
                    "aic": fit["chi2"] + 2.0 * (order + 1),
                    "rho1": rho,
                    "z_runs": z_runs,
                    "n_adj": n_adj,
                    "n_points": n_mask,
                }
            )
            fits[order] = fit

        selected_order: Optional[int] = None
        poly_fit: Optional[dict[str, Any]] = None
        poly_in_range = False
        poly_flatness_passed = False
        poly_range_limits: Optional[Tuple[float, float]] = None

        if cfg.bg_order is not None:
            if cfg.bg_order not in fits:
                req = cfg.points_per_parameter * (cfg.bg_order + 1)
                raise ValueError(
                    f"Requested bg_order={cfg.bg_order} is not eligible for n_mask={n_mask} "
                    f"(requires n_mask >= {req})."
                )
            selected_order = cfg.bg_order
            poly_fit = fits[selected_order]
        elif aic_table:
            best_aic = min(row["aic"] for row in aic_table)
            selected_order = min(
                int(row["order"])
                for row in aic_table
                if (row["aic"] - best_aic) < cfg.aic_tie_delta
            )
            poly_fit = fits[selected_order]

        if poly_fit is not None and selected_order is not None:
            row = next(r for r in aic_table if r["order"] == selected_order)
            rho_limit_c = 2.0 / math.sqrt(max(int(row["n_adj"]), 1))
            rho_ok = math.isfinite(row["rho1"]) and abs(row["rho1"]) < rho_limit_c
            runs_ok = math.isfinite(row["z_runs"]) and abs(row["z_runs"]) < cfg.q2_runs_z_limit
            poly_flatness_passed = bool(rho_ok and runs_ok)

            sigma_poly = np.sqrt(poisson_variance_floor(poly_fit["background"], g_active, floor=floor_active))
            lo = float(np.min(y_arr) - 3.0 * np.median(sigma_poly))
            hi = float(np.max(y_arr))
            poly_range_limits = (lo, hi)
            poly_in_range = bool(
                np.all((poly_fit["background"] >= lo) & (poly_fit["background"] <= hi))
            )

        snip_variants: dict[int, np.ndarray] = {}
        snip_bias_by_M: dict[int, dict[str, Any]] = {}
        snip_sg_applied = False
        snip_sg_window: Optional[int] = None

        for mv in Ms:
            bias_info = calibrate_snip_tail_bias(
                level_active,
                g_active,
                mv,
                len(y_arr),
                cfg,
                is_uniform=is_uniform,
                dx=dx,
                peak_gamma_deg=peak_gamma_ref,
                peak_height=peak_height_ref,
                scale=snip_scale,
            )
            raw_snip, sg_flag, sg_win = snip_baseline(
                y_arr, mv, cfg, is_uniform=is_uniform, baseline=baseline_obj, scale=snip_scale
            )
            if mv == M:
                snip_sg_applied = sg_flag
                snip_sg_window = sg_win
            snip_variants[mv] = np.maximum(raw_snip - bias_info["bias"], 0.0)
            snip_bias_by_M[mv] = bias_info

        snip_bg = snip_variants[M]
        snip_bias_sd = float(snip_bias_by_M[M]["bias_sd"])
        snip_var = compute_snip_variance(y_arr, snip_bg, g_active, snip_bias_sd)

        if cfg.method == "snip":
            selected_method = "snip"
        elif cfg.method == "chebyshev":
            if poly_fit is None:
                raise ValueError(
                    f"Chebyshev background requested, but no candidate order in "
                    f"{cfg.candidate_orders} satisfies n_mask ({n_mask}) >= "
                    f"{cfg.points_per_parameter} * (p + 1)."
                )
            selected_method = "chebyshev"
        else:
            if poly_fit is not None and (
                cfg.bg_order is not None or (poly_in_range and poly_flatness_passed)
            ):
                selected_method = "chebyshev"
            else:
                selected_method = "snip"

        if selected_method == "chebyshev":
            assert poly_fit is not None
            primary_bg = poly_fit["background"]
            primary_var = poly_fit["variance"]
            p_used = int(selected_order) if selected_order is not None else 0
            dof = max(n_mask - p_used - 1, 1)
            residuals_active = poly_fit["residuals"]
            chi2_active = float(poly_fit["chi2"])
        else:
            primary_bg = snip_bg
            primary_var = snip_var
            dof = max(n_mask - 1, 1)
            sigma_active = np.sqrt(poisson_variance_floor(primary_bg[mask_fixed], g_active, floor=floor_active))
            residuals_active = (y_arr[mask_fixed] - primary_bg[mask_fixed]) / sigma_active
            chi2_active = float(residuals_active @ residuals_active)

        residuals_full = np.zeros(len(y_arr), dtype=np.float64)
        residuals_full[mask_fixed] = residuals_active
        primary_corr = _correlation_summary(
            residuals_full,
            mask_fixed,
            y_arr,
            g_point,
            x=x_arr,
            cfg=cfg,
            is_uniform=is_uniform,
            dx=dx,
            background=primary_bg,
        )
        alternative_corrs: list[CorrelationDiagnostics] = []
        candidate_pairs: list[tuple[np.ndarray, np.ndarray]] = [
            (
                (y_arr[mask_fixed] - snip_bg[mask_fixed])
                / np.sqrt(poisson_variance_floor(snip_bg[mask_fixed], g_active, floor=floor_active)),
                snip_bg,
            )
        ]
        for candidate_fit in fits.values():
            candidate_pairs.append(
                (
                    np.asarray(candidate_fit["residuals"], dtype=np.float64),
                    candidate_fit["background"],
                )
            )
        for candidate, candidate_bg in candidate_pairs:
            candidate_full = np.zeros(len(y_arr), dtype=np.float64)
            candidate_full[mask_fixed] = candidate
            alternative_corrs.append(
                _correlation_summary(
                    candidate_full,
                    mask_fixed,
                    y_arr,
                    g_point,
                    x=x_arr,
                    cfg=cfg,
                    is_uniform=is_uniform,
                    dx=dx,
                    background=candidate_bg,
                )
            )
        model_improves_flatness = any(
            primary_corr.l_corr_steps - alt.l_corr_steps >= 5
            or abs(primary_corr.z_runs) - abs(alt.z_runs) >= 2.0
            for alt in alternative_corrs
        )
        max_block_ratio = max(primary_corr.block_var_ratios.values(), default=None)
        likely_smoothing = (
            primary_corr.is_correlated
            and primary_corr.l_corr_steps <= 15
            and primary_corr.g_bias_ratio is not None
            and primary_corr.g_bias_ratio < cfg.g_bias_ratio_threshold
            and not model_improves_flatness
        )
        likely_baseline = (
            primary_corr.is_correlated
            and (primary_corr.l_corr_steps > 15 or model_improves_flatness)
            and max_block_ratio is not None
            and max_block_ratio > 2.5
            and (
                primary_corr.g_bias_ratio is None
                or primary_corr.g_bias_ratio >= cfg.g_bias_ratio_threshold
            )
        )
        if not primary_corr.is_correlated:
            diagnosis_cause = "NONE_WHITE_NOISE"
        elif likely_smoothing:
            diagnosis_cause = "LIKELY_PRE_SMOOTHED_OR_REBINNED"
        elif likely_baseline:
            diagnosis_cause = "LIKELY_MISSED_BASELINE_OR_HUMP"
        else:
            diagnosis_cause = "INDETERMINATE"
        primary_corr = CorrelationDiagnostics(
            **{
                **primary_corr.__dict__,
                "diagnosis_cause": diagnosis_cause,
                "evidence_summary": primary_corr.evidence_summary
                + f", model_improves_flatness={model_improves_flatness}, max_Rb={max_block_ratio}",
            }
        )
        return {
            "fits": fits,
            "aic_table": aic_table,
            "selected_order": selected_order,
            "poly_fit": poly_fit,
            "poly_in_range": poly_in_range,
            "poly_flatness_passed": poly_flatness_passed,
            "poly_range_limits": poly_range_limits,
            "snip_variants": snip_variants,
            "snip_bias_by_M": snip_bias_by_M,
            "snip_sg_applied": snip_sg_applied,
            "snip_sg_window": snip_sg_window,
            "snip_bg": snip_bg,
            "snip_var": snip_var,
            "selected_method": selected_method,
            "primary_bg": primary_bg,
            "primary_var": primary_var,
            "dof": dof,
            "residuals_active": residuals_active,
            "chi2_active": chi2_active,
            "primary_corr": primary_corr,
            "alternative_corrs": alternative_corrs,
            "diagnosis_cause": diagnosis_cause,
            "likely_smoothing": likely_smoothing,
            "intensity_floor": floor_active,
            "snip_scale": snip_scale,
        }

    bundle = _fit_models_and_diagnose(g)
    primary_corr = bundle["primary_corr"]
    # Fallback: runs a second pass only if a higher-order Chebyshev fit exposes
    # short-range smoothing after pass-1 (order 4) left l_corr_steps > 15 in mask_corr0.
    if not g_smoothing_corrected and (
        bundle["likely_smoothing"]
        or (
            scan_status in {"smoothed", "rebinned"}
            and primary_corr.is_correlated
            and primary_corr.l_corr_steps <= 15
            and primary_corr.g_lag is not None
            and primary_corr.g_lag > g
        )
    ):
        lag_k_fin = max(primary_corr.l_corr_steps + 1, 2)
        g_lag_fin, g_lag_rsd_fin = _estimate_lag_dispersion_with_uncertainty(
            y_arr,
            mask_fixed,
            lag_k_fin,
            min_pairs=cfg.acf_min_pairs,
            background=bundle["primary_bg"],
        )
        if g_lag_fin is not None and g_lag_fin > g:
            g = float(g_lag_fin)
            g_rel_sample = g_lag_rsd_fin
            g_smoothing_corrected = True
            bundle = _fit_models_and_diagnose(g)
            primary_corr = bundle["primary_corr"]

    fits = bundle["fits"]
    aic_table = bundle["aic_table"]
    selected_order = bundle["selected_order"]
    poly_fit = bundle["poly_fit"]
    poly_in_range = bundle["poly_in_range"]
    poly_flatness_passed = bundle["poly_flatness_passed"]
    poly_range_limits = bundle["poly_range_limits"]
    snip_variants = bundle["snip_variants"]
    snip_bias_by_M = bundle["snip_bias_by_M"]
    snip_sg_applied = bundle["snip_sg_applied"]
    snip_sg_window = bundle["snip_sg_window"]
    snip_bg = bundle["snip_bg"]
    snip_var = bundle["snip_var"]
    selected_method = bundle["selected_method"]
    primary_bg = bundle["primary_bg"]
    primary_var = bundle["primary_var"]
    dof = bundle["dof"]
    residuals_active = bundle["residuals_active"]
    chi2_active = bundle["chi2_active"]
    alternative_corrs = bundle["alternative_corrs"]
    diagnosis_cause = bundle["diagnosis_cause"]
    intensity_floor = float(bundle["intensity_floor"])
    snip_scale = float(bundle["snip_scale"])
    units = _normalize_intensity_units((metadata or {}).get("intensity_units", "unknown"))
    g_rel_eff = math.hypot(g_rel_sample, cfg.g_rel_uncertainty)
    bg_warnings: list[str] = []
    if intensity_floor < 1.0 and units not in {"counts", "net_counts"}:
        # Without explicit scale units, require fractional data and rule out
        # unit dispersion within the estimated uncertainty.
        if units in {"cps", "arbitrary"} or (
            g * (1.0 + cfg.q1_sigma_multiplier * g_rel_eff) < 1.0
            and not np.allclose(y_arr, np.rint(y_arr), atol=1e-9, rtol=0.0)
        ):
            bg_warnings.append("NON_COUNT_INTENSITY_SCALE_DETECTED")

    y_net = y_arr - primary_bg

    # Gate Q1: only validate the dispersion model for explicitly raw scans.
    chi2_red = chi2_active / dof
    stat_dev = math.sqrt(2.0 / dof)
    combined_dev = math.sqrt(stat_dev * stat_dev + g_rel_eff * g_rel_eff)
    q1_limits = (
        1.0 - cfg.q1_sigma_multiplier * combined_dev,
        1.0 + cfg.q1_sigma_multiplier * combined_dev,
    )
    q1_math_passed = bool(q1_limits[0] <= chi2_red <= q1_limits[1])
    q1_passed: Optional[bool] = q1_math_passed if scan_status == "raw" else None
    sigma_validated = bool(scan_status == "raw" and q1_math_passed)
    q1 = {
        "chi2_red": chi2_red,
        "expected_range": q1_limits,
        "deviation_stat": stat_dev,
        "deviation_g_rel": g_rel_eff,
        "deviation_g_rel_sample": g_rel_sample,
        "deviation_combined": combined_dev,
        "n_points": n_mask,
        "dof": dof,
        "order": selected_order if selected_method == "chebyshev" else None,
        "method": selected_method,
        "passed": q1_passed,
        "status": "NOT_APPLICABLE" if q1_passed is None else ("PASS" if q1_passed else "FAIL"),
        "sigma_validated": sigma_validated,
        "scan_processing_status": scan_status,
    }
    active_registry.gate(
        "Q1",
        "Noise dispersion consistency",
        f"{chi2_red:.3f}",
        f"[{q1_limits[0]:.3f}, {q1_limits[1]:.3f}]" if q1_passed is not None else "requires raw scan",
        q1_passed,
        f"method={selected_method}, n_mask={n_mask}, dof={dof}, g={g:.4g}, "
        f"g_rel_uncertainty={g_rel_eff:.4g}, scan_processing_status={scan_status}",
        halt_on_fail=cfg.halt_on_gate_failure,
    )

    # Gate Q2: Background flatness & Lag-1 autocorrelation
    rho1, z_runs, n_adj = lag1_and_runs(mask_fixed, residuals_active)
    rho_limit = 2.0 / math.sqrt(max(n_adj, 1))
    q2_rho_ok = math.isfinite(rho1) and abs(rho1) < rho_limit
    q2_runs_ok = math.isfinite(z_runs) and abs(z_runs) < cfg.q2_runs_z_limit
    q2_passed = bool(q2_rho_ok and q2_runs_ok)

    q2 = {
        "rho1": rho1,
        "rho_limit": rho_limit,
        "z_runs": z_runs,
        "z_limit": cfg.q2_runs_z_limit,
        "n_adj": n_adj,
        "method": selected_method,
        "passed": q2_passed,
        "l_corr_steps": primary_corr.l_corr_steps,
        "l_corr_deg": primary_corr.l_corr_deg,
        "g_point": primary_corr.g_point,
        "g_lag": primary_corr.g_lag,
        "g_bias_ratio": primary_corr.g_bias_ratio,
        "diagnosis_cause": diagnosis_cause,
    }
    active_registry.gate(
        "Q2",
        "Background flatness & autocorrelation",
        f"ρ1={rho1:.3f}, z={z_runs:.2f}" if math.isfinite(rho1) and math.isfinite(z_runs) else "N/A",
        f"|ρ1|<{rho_limit:.3f}, |z|<{cfg.q2_runs_z_limit:g}",
        q2_passed,
        f"method={selected_method}, n_adj={n_adj}, L_corr={primary_corr.l_corr_steps}, "
        f"cause={diagnosis_cause}, g_bias_ratio={primary_corr.g_bias_ratio}",
        halt_on_fail=cfg.halt_on_gate_failure,
    )

    # Collect comparison variants
    variants: dict[str, np.ndarray] = {"SNIP_M_nominal": snip_bg}
    for frac in cfg.snip_width_fractions:
        mv = max(1, min(int(round(M * frac)), max_M))
        variants[f"SNIP_M_{frac:.2f}"] = snip_variants[mv]
    for order, fit in fits.items():
        variants[f"chebyshev_order_{order}"] = fit["background"]

    # Peak neighborhoods for sensitivity summaries
    neighborhoods = np.zeros(len(x_arr), dtype=bool)
    for p in peaks:
        neighborhoods |= np.abs(x_arr - float(p["center"])) <= 8.0 * float(p["gamma"])

    diagnostics: dict[str, Any] = {
        "selected_method": selected_method,
        "requested_method": cfg.method,
        "g_prelim": g_prelim,
        "g_prelim_point": g_prelim_point,
        "g_point": g_point,
        "g_lag": primary_corr.g_lag,
        "g": g,
        "g_rel_uncertainty": g_rel_eff,
        "g_rel_sample_uncertainty": g_rel_sample,
        "g_smoothing_corrected": g_smoothing_corrected,
        "intensity_floor": intensity_floor,
        "snip_scale": snip_scale,
        "warnings": tuple(bg_warnings),
        "step_uniform": is_uniform,
        "step_rel_dev": step_rel_dev,
        "first_pass": first_info,
        "peak_detection": peak_info,
        "accepted_peaks": peaks,
        "mask": mask_info,
        "retained_fraction": float(mask_fixed.mean()),
        "eligible_orders": eligible_orders,
        "selected_order": selected_order,
        "poly_in_range": poly_in_range,
        "poly_range_limits": poly_range_limits,
        "poly_flatness_passed": poly_flatness_passed,
        "snip_M": M,
        "snip_max_M": max_M,
        "snip_sg_applied": snip_sg_applied,
        "snip_sg_window": snip_sg_window,
        "snip_bias_by_M": snip_bias_by_M,
        "snip_variance_formula": "g * max(y - B_snip, 0) + bias_sd^2",
        "snip_edge_points_without_M_neighbours": min(M, len(x_arr) // 2),
        "aic_same_mask": True,
        "scan_processing_status": scan_status,
        "sigma_validated": sigma_validated,
        "correlation_diagnostics": primary_corr,
        "correlation_candidates": alternative_corrs,
        "aic_tie_delta": cfg.aic_tie_delta,
        "peak_neighborhood": neighborhoods,
        "library_versions": {"pybaselines": pybaselines.__version__},
    }

    return BackgroundResult(
        background=primary_bg,
        net=y_net,
        mask=mask_fixed,
        var_background=primary_var,
        g=g,
        snip_M=M,
        selected_method=selected_method,
        selected_order=selected_order,
        delta_step_deg=dx,
        aic_table=aic_table,
        snip_background=snip_bg,
        snip_var_background=snip_var,
        poly_background=poly_fit["background"] if poly_fit is not None else None,
        poly_var_background=poly_fit["variance"] if poly_fit is not None else None,
        q1=q1,
        q2=q2,
        sigma_validated=sigma_validated,
        diagnostics=diagnostics,
        correlation=primary_corr,
        variants=variants,
        raw_sha256=raw_sha256,
        gate_records=tuple(active_registry.to_dicts()),
    )


def estimate_background(
    scan: Union[ScanData, PreprocessedScan],
    config: Optional[BackgroundConfig] = None,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    provenance: Optional[Mapping[str, ProvenanceEntry]] = None,
    registry: Optional[GateRegistry] = None,
    default_tube: Optional[str] = "cu",
) -> BackgroundResult:
    """
    Convenience wrapper accepting Stage 1 ``ScanData`` or ``PreprocessedScan``.

    For preprocessed arrays, use their effective units and retain the source
    metadata and provenance on the scan unchanged. Never mutates the raw arrays.
    """
    if isinstance(scan, PreprocessedScan):
        x_in, y_in = scan.x_smp, scan.y_smp
        source_meta = metadata if metadata is not None else scan.metadata
        meta = {**(source_meta or {}), "intensity_units": scan.intensity_units}
        prov = provenance if provenance is not None else scan.provenance
        raw_sha = scan.raw_sha256
    elif isinstance(scan, ScanData):
        x_in, y_in = scan.raw_x, scan.raw_y
        meta = metadata if metadata is not None else scan.metadata
        prov = provenance if provenance is not None else scan.provenance
        raw_sha = scan.raw_sha256
    else:
        raise TypeError(
            "scan must be a ScanData or PreprocessedScan instance; "
            f"got {type(scan).__name__}."
        )

    return compute_background(
        x_in,
        y_in,
        config=config,
        metadata=meta,
        provenance=prov,
        registry=registry,
        raw_sha256=raw_sha,
        default_tube=default_tube,
    )


def background_sensitivity_table(result: BackgroundResult) -> list[dict[str, Any]]:
    """Compare alternative background estimates within peak neighborhoods (or full scan)."""
    region = result.diagnostics["peak_neighborhood"]
    if not np.any(region):
        region = np.ones(len(result.background), dtype=bool)

    rows: list[dict[str, Any]] = []
    for name, b in result.variants.items():
        if name == "SNIP_M_nominal":
            mv: Optional[int] = result.snip_M
        elif name.startswith("SNIP_M_"):
            max_M = int(
                result.diagnostics.get(
                    "snip_max_M",
                    max(result.diagnostics["snip_bias_by_M"], default=result.snip_M),
                )
            )
            mv = min(
                max(1, int(round(result.snip_M * float(name.rsplit("_", 1)[1])))),
                max_M,
            )
        else:
            mv = None
        rows.append(
            {
                "variant": name,
                "neighborhood_rms_shift": float(
                    np.sqrt(np.mean((b[region] - result.background[region]) ** 2))
                ),
                "snip_M": mv,
                "snip_bias": (
                    result.diagnostics["snip_bias_by_M"].get(mv, {}).get("bias")
                    if mv is not None
                    else None
                ),
            }
        )
    return rows


def dispersion_test_from_result(result: BackgroundResult) -> dict[str, Any]:
    """Return the recorded Gate Q1 dispersion-consistency dictionary."""
    return dict(result.q1)
