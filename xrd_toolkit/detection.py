"""Stage 4 peak detection with detection-only smoothing and false-alarm control."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.signal import find_peaks, peak_prominences, peak_widths, savgol_coeffs

from .config import DetectionConfig, GateRegistry, RadiationConfig, ToolkitConfig
from .radiation_treatment import (
    R_KA,
    RHO_KA,
    StripResult,
    _apply_kalpha2_4pt_stencils,
    _prepare_kalpha2_4pt_stencils,
    stage2_net_variance,
)


@dataclass(frozen=True)
class PeakCandidate:
    """One local maximum surviving the configured/calibrated significance rule."""

    index: int
    two_theta_deg: float
    height_net: float
    snr: float
    fwhm_est_deg: float
    left_ip_idx: int
    right_ip_idx: int
    prominence: float = 0.0
    width_resolved: bool = False


@dataclass(frozen=True)
class DetectionResult:
    """Detection outputs; smoothed arrays are for search only, not fitting."""

    candidates: tuple[PeakCandidate, ...]
    n_peaks: int
    y_smooth: np.ndarray
    sigma_sm: np.ndarray
    sg_window_used: Optional[int]
    w_min_deg_used: float
    g_det_used: float
    noise_guard_active: bool
    warnings: tuple[str, ...]
    rejected: tuple[PeakCandidate, ...] = ()
    threshold_used: Optional[float] = None
    calibration: Optional[FalseAlarmCalibration] = None


@dataclass(frozen=True)
class FalseAlarmCalibration:
    """Monte Carlo false-alarm threshold and tested rate curve."""

    k: float
    false_alarm_rate: float
    k_grid: np.ndarray
    fa_by_k: np.ndarray
    detections_by_k: np.ndarray
    n_sim: int
    seed: int
    warnings: tuple[str, ...] = ()


def _detection_config(config: Optional[Any]) -> DetectionConfig:
    if config is None:
        return DetectionConfig()
    if isinstance(config, ToolkitConfig):
        return config.detection
    if isinstance(config, DetectionConfig):
        config.validate()
        return config
    candidate = getattr(config, "detection", None)
    if isinstance(candidate, DetectionConfig):
        candidate.validate()
        return candidate
    raise TypeError("config must be DetectionConfig, ToolkitConfig, or None.")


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


def compute_detection_noise_scale(
    bg_result: Any, config: Optional[Any] = None
) -> tuple[float, bool]:
    """Return a guarded detection-only g scale without changing Stage 2 values."""
    g_stage2 = max(float(getattr(bg_result, "g", 1.0)), 1e-30)
    corr = _correlation_result(bg_result)
    g_point_value = _corr_value(corr, "g_point")
    g_point = (
        float(g_point_value)
        if g_point_value is not None and math.isfinite(float(g_point_value))
        else g_stage2
    )
    g_lag_value = _corr_value(corr, "g_lag")
    g_lag = (
        float(g_lag_value)
        if g_lag_value is not None and math.isfinite(float(g_lag_value))
        else None
    )
    g_ratio = g_point / g_lag if g_lag is not None and g_lag > 0.0 else None
    cause = str(_corr_value(corr, "diagnosis_cause", ""))
    status = _processing_status(bg_result, config)
    det_cfg = _detection_config(config)
    background_cfg = getattr(config, "background", None)
    ratio_threshold = float(
        getattr(background_cfg, "g_bias_ratio_threshold", 0.70)
    )
    guard = (
        status in {"smoothed", "rebinned"}
        or cause == "LIKELY_PRE_SMOOTHED_OR_REBINNED"
        or (g_ratio is not None and g_ratio < ratio_threshold)
    )
    del det_cfg  # Configuration is validated here for all supported config forms.
    return (max(g_stage2, g_lag or 0.0), True) if guard else (g_stage2, False)


def resolve_w_min_deg(
    config: Optional[Any], dx_median: float, lab6_w_min: Optional[float] = None
) -> float:
    """Resolve peak width floor without requiring a LaB6 reference scan."""
    cfg = _detection_config(config)
    if cfg.w_min_deg is not None:
        return float(cfg.w_min_deg)
    if lab6_w_min is not None:
        if not math.isfinite(float(lab6_w_min)) or float(lab6_w_min) <= 0.0:
            raise ValueError("lab6_w_min must be finite and > 0 when provided.")
        return float(lab6_w_min)
    return max(5.0 * float(dx_median), cfg.default_w_min_deg)


def _grid_uniform(x: np.ndarray, rtol: float) -> tuple[bool, float]:
    steps = np.diff(x)
    dx = float(np.median(steps))
    if dx <= 0.0:
        return False, dx
    return bool(np.max(np.abs(steps - dx)) <= rtol * dx), dx


def derive_sg_window(
    config: Optional[Any],
    w_min_deg: float,
    dx_median: float,
    n_pts: int,
    is_uniform: bool,
) -> tuple[Optional[int], Optional[str]]:
    """Choose a valid odd SG window or return a precise no-smoothing warning."""
    cfg = _detection_config(config)
    if not is_uniform:
        return None, "BLOCKED_NON_UNIFORM_STEP"
    if n_pts < 3 or dx_median <= 0.0:
        return None, "SG_WINDOW_TOO_SHORT"

    minimum = cfg.sg_polyorder + 2
    if minimum % 2 == 0:
        minimum += 1
    if cfg.sg_window is None:
        window = int(round(0.6 * w_min_deg / max(dx_median, 1e-9)))
        if window % 2 == 0:
            window += 1
        window = max(window, minimum)
    else:
        window = int(cfg.sg_window)
        if window % 2 == 0:
            window += 1

    max_odd = n_pts if n_pts % 2 == 1 else n_pts - 1
    window = min(window, max_odd)
    if window < minimum or window <= cfg.sg_polyorder:
        return None, "SG_WINDOW_TOO_SHORT"
    return window, None


def _acf_lag(corr: Any, lag: int) -> float:
    values = _corr_value(corr, "acf_values", ())
    lags = _corr_value(corr, "acf_lags", None)
    if values is None:
        return 0.0
    arr = np.asarray(values, dtype=float)
    if lags is not None:
        lag_arr = np.asarray(lags, dtype=int)
        indices = np.flatnonzero(lag_arr == lag)
        if not len(indices):
            return 0.0
        value = float(arr[int(indices[0])])
    elif lag - 1 < len(arr):
        value = float(arr[lag - 1])
    else:
        return 0.0
    return value if math.isfinite(value) else 0.0


@dataclass(frozen=True)
class _PreparedSGKernel:
    use_sg: bool
    window: Optional[int]
    coeff: np.ndarray
    coeff_sq: np.ndarray
    valid_windows: np.ndarray
    centres_valid: np.ndarray
    smooth_valid: np.ndarray
    acf_terms: tuple[tuple[int, float, np.ndarray], ...]


def _prepare_sg_kernel(
    n_pts: int,
    strip_valid: np.ndarray,
    window: Optional[int],
    polyorder: int,
    corr: Any,
) -> _PreparedSGKernel:
    if window is not None and n_pts >= window:
        half = window // 2
        coeff = savgol_coeffs(window, polyorder, use="dot")
        coeff_sq = coeff * coeff
        mask_windows = np.lib.stride_tricks.sliding_window_view(strip_valid, window)
        valid_windows = np.all(mask_windows, axis=1)
        centres_valid = np.arange(half, n_pts - half)[valid_windows]
        smooth_valid = np.zeros(n_pts, dtype=bool)
        smooth_valid[centres_valid] = True
        acf_terms: list[tuple[int, float, np.ndarray]] = []
        if bool(_corr_value(corr, "is_correlated", False)):
            for lag in range(1, window):
                rho_lag = _acf_lag(corr, lag)
                if rho_lag != 0.0:
                    acf_terms.append((lag, rho_lag, coeff[:-lag] * coeff[lag:]))
        return _PreparedSGKernel(
            use_sg=True,
            window=window,
            coeff=coeff,
            coeff_sq=coeff_sq,
            valid_windows=valid_windows,
            centres_valid=centres_valid,
            smooth_valid=smooth_valid,
            acf_terms=tuple(acf_terms),
        )
    smooth_valid = np.zeros(n_pts, dtype=bool) if window is not None else strip_valid.copy()
    empty_f = np.empty(0, dtype=float)
    return _PreparedSGKernel(
        use_sg=False,
        window=window,
        coeff=empty_f,
        coeff_sq=empty_f,
        valid_windows=np.empty(0, dtype=bool),
        centres_valid=np.empty(0, dtype=int),
        smooth_valid=smooth_valid,
        acf_terms=(),
    )


def _apply_prepared_sg(
    signal: np.ndarray,
    variance: np.ndarray,
    sg_plan: _PreparedSGKernel,
) -> tuple[np.ndarray, np.ndarray]:
    if not sg_plan.use_sg:
        return signal.copy(), np.sqrt(np.maximum(variance, 1e-30))
    assert sg_plan.window is not None
    signal_windows = np.lib.stride_tricks.sliding_window_view(signal, sg_plan.window)
    variance_windows = np.lib.stride_tricks.sliding_window_view(variance, sg_plan.window)
    y_smooth = signal.copy()
    var_white = variance.copy()
    y_values = signal_windows @ sg_plan.coeff
    white_values = variance_windows @ sg_plan.coeff_sq
    if sg_plan.acf_terms:
        acf_values = white_values.copy()
        for lag, rho_lag, weights in sg_plan.acf_terms:
            pair_var = np.sqrt(
                np.maximum(variance_windows[:, :-lag] * variance_windows[:, lag:], 0.0)
            )
            acf_values += 2.0 * rho_lag * (pair_var @ weights)
        var_valid = np.maximum(
            acf_values[sg_plan.valid_windows], white_values[sg_plan.valid_windows]
        )
    else:
        var_valid = white_values[sg_plan.valid_windows]
    y_smooth[sg_plan.centres_valid] = y_values[sg_plan.valid_windows]
    var_white[sg_plan.centres_valid] = var_valid
    return y_smooth, np.sqrt(np.maximum(var_white, 1e-30))


def _masked_sg(
    signal: np.ndarray,
    variance: np.ndarray,
    strip_valid: np.ndarray,
    window: int,
    polyorder: int,
    corr: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    plan = _prepare_sg_kernel(len(signal), strip_valid, window, polyorder, corr)
    y_smooth, sigma_sm = _apply_prepared_sg(signal, variance, plan)
    return y_smooth, sigma_sm, plan.smooth_valid


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], np.asarray(mask, bool), [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def _segment_peak_search(
    segment: np.ndarray, *, min_distance: int, wlen: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Local-maximum search shared by detection and false-alarm simulation.

    Returns ``(peaks, prominences, left_bases, right_bases, n_local_maxima)``
    where ``peaks`` are segment-local indices sorted ascending.
    """
    peak_indices, _ = find_peaks(segment)
    n_raw = int(len(peak_indices))
    empty_i = np.empty(0, dtype=int)
    empty_f = np.empty(0, dtype=float)
    if n_raw == 0:
        return empty_i, empty_f, empty_f, empty_f, 0
    # Preserve the strongest maximum per resolution element.
    selected: list[int] = []
    for local_idx in peak_indices[np.argsort(segment[peak_indices])[::-1]]:
        idx = int(local_idx)
        if all(abs(idx - kept) >= min_distance for kept in selected):
            selected.append(idx)
    peaks = np.asarray(sorted(selected), dtype=int)
    if not len(peaks):
        return peaks, empty_f, empty_f, empty_f, n_raw
    prominences, left_bases, right_bases = peak_prominences(
        segment, peaks, wlen=max(int(wlen), 3)
    )
    return peaks, prominences, left_bases, right_bases, n_raw


def _raw_candidates(
    x: np.ndarray,
    y_smooth: np.ndarray,
    sigma_sm: np.ndarray,
    valid: np.ndarray,
    dx: float,
    w_min: float,
    prominence_window_deg: float,
) -> tuple[tuple[PeakCandidate, ...], int]:
    candidates: list[PeakCandidate] = []
    raw_count = 0
    min_distance = max(1, int(round(w_min / dx)))
    wlen = max(3, 2 * int(round(prominence_window_deg / dx)) + 1)

    for start, end in _contiguous_runs(valid):
        if end - start < 3:
            continue
        segment = y_smooth[start:end]
        local_wlen = min(wlen, end - start if (end - start) % 2 else end - start - 1)
        peaks, prominences, left_bases, right_bases, n_raw = _segment_peak_search(
            segment, min_distance=min_distance, wlen=local_wlen
        )
        raw_count += n_raw
        if local_wlen < 3 or not len(peaks):
            continue
        widths, _, left_ips, right_ips = peak_widths(
            segment,
            peaks,
            rel_height=0.5,
            prominence_data=(prominences, left_bases, right_bases),
        )
        for local_idx, prominence, width, left_ip, right_ip in zip(
            peaks, prominences, widths, left_ips, right_ips
        ):
            idx = start + int(local_idx)
            sigma = float(sigma_sm[idx])
            z = float(prominence / sigma) if sigma > 0.0 else float("inf")
            candidates.append(
                PeakCandidate(
                    index=idx,
                    two_theta_deg=float(x[idx]),
                    height_net=float(y_smooth[idx]),
                    snr=z,
                    fwhm_est_deg=float(max(0.0, width * dx)),
                    left_ip_idx=int(round(start + float(left_ip))),
                    right_ip_idx=int(round(start + float(right_ip))),
                    prominence=float(prominence),
                    width_resolved=bool(width * dx >= w_min),
                )
            )
    return tuple(sorted(candidates, key=lambda item: item.index)), raw_count


def _greedy_spaced_keep(
    scores: np.ndarray, angles: np.ndarray, min_sep: float
) -> np.ndarray:
    """Indices accepted by score-descending greedy angular spacing.

    Stable for tied scores, matching ``sorted(..., reverse=True)`` semantics.
    """
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    accepted: list[int] = []
    for pos in order:
        angle = float(angles[int(pos)])
        if all(abs(angle - float(angles[j])) >= min_sep for j in accepted):
            accepted.append(int(pos))
    return np.asarray(accepted, dtype=int)


def _apply_significance_and_spacing(
    candidates: Sequence[PeakCandidate], threshold: float, w_min_deg: float
) -> tuple[tuple[PeakCandidate, ...], tuple[PeakCandidate, ...]]:
    passing = [candidate for candidate in candidates if candidate.snr >= threshold]
    rejected = [candidate for candidate in candidates if candidate.snr < threshold]
    if passing:
        scores = np.fromiter((c.snr for c in passing), float, len(passing))
        angles = np.fromiter((c.two_theta_deg for c in passing), float, len(passing))
        keep = _greedy_spaced_keep(scores, angles, w_min_deg)
        keep_mask = np.zeros(len(passing), dtype=bool)
        keep_mask[keep] = True
        accepted = [passing[i] for i in np.flatnonzero(keep_mask)]
        rejected.extend(passing[i] for i in np.flatnonzero(~keep_mask))
    else:
        accepted = []
    return (
        tuple(sorted(accepted, key=lambda item: item.two_theta_deg)),
        tuple(sorted(rejected, key=lambda item: item.two_theta_deg)),
    )


def _prepare_detection(
    x_deg: Sequence[float],
    I1: Sequence[float],
    V1: Sequence[float],
    strip_valid: Sequence[bool],
    bg_result: Any,
    config: Optional[Any],
    w_min_deg: Optional[float] = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[int],
    float,
    float,
    bool,
    tuple[str, ...],
    np.ndarray,
]:
    x = np.asarray(x_deg, dtype=float)
    signal = np.asarray(I1, dtype=float)
    variance = np.asarray(V1, dtype=float)
    valid = np.asarray(strip_valid, dtype=bool)
    if x.ndim != 1 or signal.shape != x.shape or variance.shape != x.shape or valid.shape != x.shape:
        raise ValueError("x_deg, I1, V1, and strip_valid must be matching 1-D arrays.")
    if len(x) < 3 or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0.0):
        raise ValueError("x_deg must be finite, strictly increasing, and contain >= 3 points.")
    if not np.all(np.isfinite(signal)) or not np.all(np.isfinite(variance)) or np.any(variance < 0.0):
        raise ValueError("I1 and V1 must be finite and V1 must be nonnegative.")
    if not np.any(valid):
        # This remains a well-formed zero-candidate result rather than a crash.
        pass

    cfg = _detection_config(config)
    uniform, dx = _grid_uniform(x, cfg.uniform_step_rtol)
    if dx <= 0.0:
        raise ValueError("x_deg must have positive median step spacing.")
    w_min = (
        float(w_min_deg)
        if w_min_deg is not None
        else resolve_w_min_deg(config, dx)
    )
    if not math.isfinite(w_min) or w_min <= 0.0:
        raise ValueError("w_min_deg must be finite and > 0.")
    window, window_warning = derive_sg_window(config, w_min, dx, len(x), uniform)
    g_det, guard_active = compute_detection_noise_scale(bg_result, config)
    warnings: list[str] = []
    if window_warning:
        warnings.append(window_warning)
    if guard_active:
        warnings.append("DETECTION_NOISE_SCALE_BIAS_GUARDED")
    g_point = max(float(getattr(bg_result, "g", 1.0)), 1e-30)
    v_det = variance * (g_det / g_point) if guard_active else variance.copy()
    corr = _correlation_result(bg_result)

    if window is None:
        y_smooth = signal.copy()
        sigma_sm = np.sqrt(np.maximum(v_det, 1e-30))
        smooth_valid = valid.copy()
    else:
        y_smooth, sigma_sm, smooth_valid = _masked_sg(
            signal, v_det, valid, window, cfg.sg_polyorder, corr
        )
    return x, y_smooth, sigma_sm, window, w_min, g_det, guard_active, tuple(warnings), smooth_valid


def detect_peaks(
    x_deg: Sequence[float],
    I1: Sequence[float],
    V1: Sequence[float],
    strip_valid: Sequence[bool],
    bg_result: Any,
    config: Optional[Any] = None,
    registry: Optional[GateRegistry] = None,
    w_min_deg: Optional[float] = None,
    rng_seed: Optional[int] = None,
    *,
    threshold_k: Optional[float] = None,
    strip_result: Optional[StripResult] = None,
    raw_counts: Optional[Sequence[float]] = None,
    radiation_config: Optional[RadiationConfig] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> DetectionResult:
    """Smooth only for candidate search and return peak candidates with local SNR.

    When ``threshold_k`` and ``config.snr_threshold`` are both ``None``,
    automatically calibrates the significance threshold via
    :func:`calibrate_false_alarm`. Pass ``strip_result`` and ``raw_counts``
    so the null calibration mirrors the exact Stage 3 K-alpha-2 stripping step.
    """
    cfg = _detection_config(config)
    prepared = _prepare_detection(
        x_deg, I1, V1, strip_valid, bg_result, config, w_min_deg
    )
    x, y_smooth, sigma_sm, window, w_min, g_det, guard_active, warnings, smooth_valid = prepared
    dx = float(np.median(np.diff(x)))
    candidates, raw_count = _raw_candidates(
        x, y_smooth, sigma_sm, smooth_valid, dx, w_min, cfg.prominence_window_deg
    )
    active_registry = registry if registry is not None else GateRegistry(verbose=False)
    all_warnings = list(warnings)
    calibration: Optional[FalseAlarmCalibration] = None
    if threshold_k is not None:
        threshold = float(threshold_k)
    elif cfg.snr_threshold is not None:
        threshold = float(cfg.snr_threshold)
    elif not np.any(smooth_valid):
        threshold = float(cfg.k_min)
    else:
        signal_arr = np.asarray(I1, dtype=float)
        var_arr = np.asarray(V1, dtype=float)
        valid_arr = np.asarray(strip_valid, dtype=bool)
        if strip_result is None:
            all_warnings.append("AUTO_CALIBRATION_ASSUMED_NO_KALPHA2_STRIP")
            active_strip = StripResult(
                I1=signal_arr,
                V1=var_arr,
                valid=valid_arr,
                I1_literal=signal_arr,
                V1_literal=var_arr,
                I1_linear=signal_arr,
                V1_linear=var_arr,
                applied=False,
                kalpha2_mode_used="auto_assumed_off",
                shift_is_integer=True,
                stripping_correlation_unmodeled=False,
                residual_kalpha2_score=None,
                warnings=(),
                x_first_usable=float(x[0]),
                first_strippable_angle=float("nan"),
            )
        else:
            active_strip = strip_result
        active_raw = (
            raw_counts
            if raw_counts is not None
            else np.maximum(np.asarray(bg_result.background, dtype=float), 0.0)
        )
        calibration = calibrate_false_alarm(
            x,
            bg_result,
            active_strip,
            active_raw,
            config=config,
            seed=rng_seed,
            radiation_config=radiation_config,
            metadata=metadata,
            registry=active_registry,
        )
        threshold = float(calibration.k)
        all_warnings.extend(calibration.warnings)

    prominence_floor = float(cfg.prominence_snr_threshold)
    accepted, rejected = _apply_significance_and_spacing(
        tuple(c for c in candidates if c.snr >= prominence_floor), threshold, w_min
    )
    all_rejected = tuple(
        sorted(
            (*rejected, *(c for c in candidates if c.snr < prominence_floor)),
            key=lambda item: item.two_theta_deg,
        )
    )
    if not accepted:
        all_warnings.append("NO_PEAKS_DETECTED")
    threshold_source = "auto_calibrated" if calibration is not None else "configured"
    active_registry.gate(
        "Q4_DETECTION",
        "Peak detection",
        len(accepted),
        f"candidate SNR >= {threshold:g} ({threshold_source})",
        True,
        f"raw_local_maxima={raw_count}, noise_guard_active={guard_active}",
        halt_on_fail=False,
    )
    return DetectionResult(
        candidates=accepted,
        n_peaks=len(accepted),
        y_smooth=y_smooth,
        sigma_sm=sigma_sm,
        sg_window_used=window,
        w_min_deg_used=w_min,
        g_det_used=g_det,
        noise_guard_active=guard_active,
        warnings=tuple(all_warnings),
        rejected=all_rejected,
        threshold_used=threshold,
        calibration=calibration,
    )


def _metadata_smoothing_kernel(config: Optional[Any]) -> tuple[Optional[np.ndarray], Optional[str]]:
    metadata = getattr(config, "metadata", None)
    if metadata is None:
        return None, None
    method = getattr(metadata, "smoothing_method", None)
    params = getattr(metadata, "smoothing_params", None)
    if not method or not params:
        return None, "NULL_ASSUMES_WHITE_OR_CONFIGURED_NOISE"
    if isinstance(params, Mapping):
        values = {str(k).lower().replace(" ", "_"): v for k, v in params.items()}
    else:
        values = {str(k).lower().replace(" ", "_"): v for k, v in params}
    window_value = values.get("window")
    if window_value is None:
        return None, "NULL_ASSUMES_WHITE_OR_CONFIGURED_NOISE"
    window = int(float(window_value))
    if window < 3:
        return None, "NULL_ASSUMES_WHITE_OR_CONFIGURED_NOISE"
    if window % 2 == 0:
        window += 1
    method_lower = str(method).lower()
    if "box" in method_lower or "moving" in method_lower:
        return np.full(window, 1.0 / window), None
    if "savitzky" in method_lower:
        order = int(float(values.get("poly_order", values.get("polynomial_order", 3))))
        if order >= window:
            return None, "NULL_ASSUMES_WHITE_OR_CONFIGURED_NOISE"
        return savgol_coeffs(window, order, use="dot"), None
    return None, "NULL_ASSUMES_WHITE_OR_CONFIGURED_NOISE"


def _filter_signal_and_variance(
    signal: np.ndarray, variance: np.ndarray, coeff: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    half = len(coeff) // 2
    if half == 0:
        return signal.copy(), variance.copy()
    signal_pad = np.pad(signal, half, mode="reflect")
    variance_pad = np.pad(variance, half, mode="reflect")
    smoothed = np.convolve(signal_pad, coeff[::-1], mode="valid")
    propagated = np.convolve(variance_pad, (coeff * coeff)[::-1], mode="valid")
    return smoothed, np.maximum(propagated, 0.0)


def calibrate_false_alarm(
    x_deg: Sequence[float],
    stage2_result: Any,
    strip_result: StripResult,
    raw_counts: Sequence[float],
    config: Optional[Any] = None,
    *,
    n_sim: Optional[int] = None,
    seed: Optional[int] = None,
    k_grid: Optional[Sequence[float]] = None,
    radiation_config: Optional[RadiationConfig] = None,
    metadata: Optional[dict[str, Any]] = None,
    registry: Optional[GateRegistry] = None,
) -> FalseAlarmCalibration:
    """Calibrate a per-pattern false-alarm threshold with Stage 2 noise nulls."""
    cfg = _detection_config(config)
    x = np.asarray(x_deg, dtype=float)
    raw = np.asarray(raw_counts, dtype=float)
    background = np.asarray(stage2_result.background, dtype=float)
    if x.ndim != 1 or raw.shape != x.shape or background.shape != x.shape:
        raise ValueError("x_deg, raw_counts, and Stage 2 background must have matching shape.")
    if len(x) < 3 or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0.0):
        raise ValueError("x_deg must be finite, strictly increasing, and contain >= 3 points.")
    if not np.all(np.isfinite(raw)) or np.any(raw < 0.0):
        raise ValueError("raw_counts must be finite and nonnegative.")
    count = cfg.n_sim if n_sim is None else int(n_sim)
    if count < 1:
        raise ValueError("n_sim must be >= 1.")
    rng_seed = cfg.seed if seed is None else int(seed)
    rng = np.random.default_rng(rng_seed)
    thresholds = (
        np.arange(cfg.k_min, cfg.k_max + cfg.k_step * 0.5, cfg.k_step)
        if k_grid is None
        else np.asarray(k_grid, dtype=float)
    )
    if (
        thresholds.ndim != 1
        or len(thresholds) == 0
        or np.any(~np.isfinite(thresholds))
        or np.any(np.diff(thresholds) <= 0.0)
    ):
        raise ValueError("k_grid must be finite, nonempty, and strictly increasing.")

    g = max(float(stage2_result.diagnostics["g"]), 1e-12)
    var_background = np.asarray(stage2_result.var_background, dtype=float)
    if var_background.shape != x.shape:
        raise ValueError("Stage 2 background variance must match x_deg.")
    mean_counts = np.maximum(background, 0.0)
    smooth_kernel, smooth_warning = _metadata_smoothing_kernel(config)
    status = _processing_status(stage2_result, config)
    warnings: list[str] = []
    if status in {"smoothed", "rebinned"} and smooth_kernel is None:
        warnings.append(smooth_warning or "NULL_ASSUMES_WHITE_OR_CONFIGURED_NOISE")

    # Precompute K-alpha-2 stripping operator (invariant across Monte Carlo draws).
    if strip_result.applied:
        if len(x) < 5:
            raise ValueError("x, net, and variance must have equal length (at least 5).")
        used_radiation_config = (
            replace(radiation_config, kalpha2_mode="strip")
            if radiation_config is not None
            else RadiationConfig(kalpha2_mode="strip")
        )
        prep = _prepare_kalpha2_4pt_stencils(
            x,
            rho=getattr(strip_result, "rho_used", RHO_KA),
            r=getattr(strip_result, "wavelength_ratio_used", R_KA),
            x_first_usable=strip_result.x_first_usable,
            config=used_radiation_config,
            metadata=metadata,
        )
        strip_active = prep.applied
        strip_intensity_ratio = prep.intensity_ratio
        strip_valid_mask = prep.valid
        strip_out_idx = prep.out_indices
        strip_j4 = prep.j4_arr
        strip_w4 = prep.w4_arr
        strip_w4_sq = prep.w4_sq_arr
    else:
        strip_active = False
        strip_intensity_ratio = 0.0
        strip_valid_mask = np.ones(len(x), dtype=bool)
        strip_out_idx = np.empty(0, dtype=int)
        strip_j4 = np.empty(0, dtype=int)
        strip_w4 = np.empty((0, 4), dtype=float)
        strip_w4_sq = np.empty((0, 4), dtype=float)

    # Precompute detection SG kernel, noise scaling, and search spans once.
    uniform, dx = _grid_uniform(x, cfg.uniform_step_rtol)
    if dx <= 0.0:
        raise ValueError("x_deg must have positive median step spacing.")
    w_min = resolve_w_min_deg(config, dx)
    window, _ = derive_sg_window(config, w_min, dx, len(x), uniform)
    g_det, guard_active = compute_detection_noise_scale(stage2_result, config)
    g_point = max(float(getattr(stage2_result, "g", 1.0)), 1e-30)
    g_scale = g_det / g_point
    corr = _correlation_result(stage2_result)
    prominence_floor = float(cfg.prominence_snr_threshold)
    min_distance = max(1, int(round(w_min / dx)))
    wlen = max(3, 2 * int(round(cfg.prominence_window_deg / dx)) + 1)
    sg_plan = _prepare_sg_kernel(
        len(x), strip_valid_mask, window, cfg.sg_polyorder, corr
    )
    smooth_valid = sg_plan.smooth_valid

    valid_runs: list[tuple[int, int, int]] = []
    for start, end in _contiguous_runs(smooth_valid):
        seg_len = end - start
        if seg_len < 3:
            continue
        local_wlen = min(wlen, seg_len if seg_len % 2 else seg_len - 1)
        if local_wlen >= 3:
            valid_runs.append((start, end, local_wlen))

    nb_size = (
        np.divide(mean_counts, g - 1.0, out=np.zeros_like(mean_counts), where=mean_counts > 0)
        if g > 1.0
        else None
    )
    nb_prob = (1.0 / g) if g > 1.0 else None

    detections = np.zeros(len(thresholds), dtype=float)
    for _ in range(count):
        if g > 1.0:
            assert nb_size is not None and nb_prob is not None
            simulated = np.zeros_like(mean_counts)
            pos_mask = nb_size > 0.0
            simulated[pos_mask] = rng.negative_binomial(nb_size[pos_mask], nb_prob)
        elif g < 1.0:
            simulated = g * rng.poisson(mean_counts / g)
        else:
            simulated = rng.poisson(mean_counts).astype(float)

        simulated_net = simulated - mean_counts
        simulated_var = stage2_net_variance(simulated, stage2_result)
        if smooth_kernel is not None:
            simulated_net, simulated_var = _filter_signal_and_variance(
                simulated_net, simulated_var, smooth_kernel
            )

        if strip_active:
            i1, v1 = _apply_kalpha2_4pt_stencils(
                simulated_net,
                simulated_var,
                strip_intensity_ratio,
                strip_out_idx,
                strip_j4,
                strip_w4,
                strip_w4_sq,
            )
        else:
            i1, v1 = simulated_net, simulated_var

        v_det = v1 * g_scale if guard_active else v1
        y_smooth, sigma_sm = _apply_prepared_sg(i1, v_det, sg_plan)

        raw_passing: list[tuple[float, float]] = []
        for start, end, local_wlen in valid_runs:
            segment = y_smooth[start:end]
            peaks, prominences, _, _, _ = _segment_peak_search(
                segment, min_distance=min_distance, wlen=local_wlen
            )
            for local_idx, prominence in zip(peaks, prominences):
                idx_global = start + int(local_idx)
                sigma = float(sigma_sm[idx_global])
                z = float(prominence / sigma) if sigma > 0.0 else float("inf")
                if z >= prominence_floor and z >= 0.0:
                    raw_passing.append((z, float(x[idx_global])))

        if raw_passing:
            zs = np.fromiter((p[0] for p in raw_passing), float, len(raw_passing))
            ang = np.fromiter((p[1] for p in raw_passing), float, len(raw_passing))
            accepted_snrs = zs[_greedy_spaced_keep(zs, ang, w_min)]
        else:
            accepted_snrs = np.empty(0, dtype=float)

        snrs_sorted = np.sort(accepted_snrs)
        detections += len(snrs_sorted) - np.searchsorted(
            snrs_sorted, thresholds, side="left"
        )

    fa_by_k = detections / count
    target = cfg.false_alarm_rate
    eligible = np.flatnonzero(fa_by_k <= target)
    if not len(eligible):
        raise RuntimeError(
            f"No tested k met false-alarm rate <= {target:g}; "
            f"largest k={thresholds[-1]:.3g} gave {fa_by_k[-1]:.4g} detections/pattern."
        )
    index = int(eligible[0])
    calibration = FalseAlarmCalibration(
        k=float(thresholds[index]),
        false_alarm_rate=float(fa_by_k[index]),
        k_grid=thresholds.copy(),
        fa_by_k=fa_by_k,
        detections_by_k=detections,
        n_sim=count,
        seed=rng_seed,
        warnings=tuple(warnings),
    )
    active_registry = registry if registry is not None else GateRegistry(verbose=False)
    active_registry.gate(
        "Q4_NULL_CALIBRATION",
        "Detection false-alarm calibration",
        calibration.false_alarm_rate,
        f"<= {target:g}",
        calibration.false_alarm_rate <= target,
        f"N_sim={count}, k={calibration.k:.4g}, warnings={warnings}",
        halt_on_fail=False,
    )
    return calibration
