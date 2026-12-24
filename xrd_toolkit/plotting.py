"""Read-only matplotlib visualization layer for xrd_toolkit PipelineResult."""

from __future__ import annotations

import math
from pathlib import Path
import textwrap
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

import numpy as np

from .background import background_sensitivity_table, dispersion_test_from_result
from .ingestion import verify_raw_integrity

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_PLOT_RCPARAMS: dict[str, Any] = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}

_MASK_SOURCE_COLORS: dict[str, str] = {
    "pass1_only": "#9ecae1",
    "pass1_and_fitted_peaks": "#fdae6b",
    "pass1_and_kbeta": "#bcbddc",
    "pass1_and_fitted_peaks_and_kbeta": "#fc9272",
    "pass1_fallback_overmasked": "#ef3b2c",
}

_GATE_STATUS_COLORS: dict[str, str] = {
    "PASS": "#2ca02c",
    "FAIL": "#d62728",
    "NOT_APPLICABLE": "#7f7f7f",
}


def _import_mpl(*, force_agg: bool = False):
    import matplotlib

    if force_agg:
        try:
            matplotlib.use("Agg")
        except Exception:
            pass
    import matplotlib.pyplot as plt

    return matplotlib, plt


def _verify_integrity(res: Any) -> None:
    scan_data = getattr(res, "scan_data", None)
    if scan_data is not None:
        verify_raw_integrity(scan_data)


def _get_xy(res: Any) -> tuple[np.ndarray, np.ndarray]:
    preproc = getattr(res, "preproc_result", None)
    if preproc is not None and hasattr(preproc, "x_smp") and hasattr(preproc, "y_smp"):
        return np.asarray(preproc.x_smp, dtype=float), np.asarray(preproc.y_smp, dtype=float)
    scan_data = res.scan_data
    return np.asarray(scan_data.raw_x, dtype=float), np.asarray(scan_data.raw_y, dtype=float)


def _get_intensity_label(res: Any) -> str:
    scan_data = getattr(res, "scan_data", None)
    meta = getattr(scan_data, "metadata", None)
    if meta is not None:
        units = meta.get("intensity_units")
        if units and str(units) != "unknown":
            return f"intensity ({units})"
    preproc = getattr(res, "preproc_result", None)
    units_p = getattr(preproc, "intensity_units", None)
    if units_p and str(units_p) != "unknown":
        return f"intensity ({units_p})"
    return "intensity"


def _contiguous_false_spans(x: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    excluded = ~np.asarray(mask, dtype=bool)
    if len(x) == 0 or not np.any(excluded):
        return []
    dx = float(np.median(np.diff(x))) if len(x) > 1 else 0.01
    padded = np.concatenate(([False], excluded, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    return [(float(x[s]) - 0.5 * dx, float(x[e - 1]) + 0.5 * dx) for s, e in zip(starts, ends)]


def _prepare_single_ax(ax: Optional[Axes], figsize: tuple[float, float] = (9.5, 4.8)):
    _, plt = _import_mpl()
    if ax is None:
        fig, target_ax = plt.subplots(figsize=figsize)
        return fig, target_ax
    return ax.figure, ax


def plot_overview(res: Any, ax: Optional[Axes] = None) -> Figure:
    """Plot preprocessed/raw scan, fitted background, SNIP baseline, and masked regions."""
    _verify_integrity(res)
    mpl, _ = _import_mpl()
    with mpl.rc_context(_PLOT_RCPARAMS):
        fig, target_ax = _prepare_single_ax(ax, figsize=(10.5, 4.8))
        x, y = _get_xy(res)
        bg_res = res.bg_result

        target_ax.plot(x, y, color="#222222", lw=0.8, label="scan", zorder=2)
        target_ax.plot(
            x,
            np.asarray(bg_res.background, dtype=float),
            color="#d62728",
            lw=1.4,
            label=f"background ({bg_res.selected_method})",
            zorder=4,
        )
        snip_bg = getattr(bg_res, "snip_background", None)
        if snip_bg is not None:
            target_ax.plot(
                x,
                np.asarray(snip_bg, dtype=float),
                color="#1f77b4",
                lw=1.0,
                ls="--",
                alpha=0.85,
                label="snip_background",
                zorder=3,
            )

        mask = np.asarray(bg_res.mask, dtype=bool)
        mask_info = bg_res.diagnostics.get("mask", {})
        mask_source = str(mask_info.get("source", "pass1_only"))
        shade_color = _MASK_SOURCE_COLORS.get(mask_source, "#fdae6b")
        for idx, (lo, hi) in enumerate(_contiguous_false_spans(x, mask)):
            target_ax.axvspan(
                lo,
                hi,
                color=shade_color,
                alpha=0.28,
                label=f"masked ({mask_source})" if idx == 0 else None,
                zorder=1,
            )

        scan_status = bg_res.diagnostics.get(
            "scan_processing_status",
            getattr(res.scan_data, "metadata", {}).get("scan_processing_status", "unknown"),
        )
        step_uniform = bg_res.diagnostics.get("step_uniform", "N/A")
        fit_res = getattr(res, "fit_result", None)
        sigma_val = (
            fit_res.sigma_validated
            if fit_res is not None
            else getattr(bg_res, "sigma_validated", False)
        )
        info_text = "\n".join(
            [
                f"method: {bg_res.selected_method} (order={bg_res.selected_order})",
                f"step_uniform: {step_uniform} | g = {bg_res.g:.4g}",
                f"status: {scan_status} | sigma_validated: {sigma_val}",
            ]
        )
        target_ax.text(
            0.015,
            0.97,
            info_text,
            transform=target_ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
        )
        target_ax.set_xlabel("2θ (deg)")
        target_ax.set_ylabel(_get_intensity_label(res))
        target_ax.set_title("Scan & Background Overview")
        target_ax.legend(loc="upper right", framealpha=0.88)

    _verify_integrity(res)
    return fig


def plot_combined(res: Any) -> Figure:
    """Plot scan, active background, masks, and fitted envelopes in one panel."""
    _verify_integrity(res)
    mpl, plt = _import_mpl()
    from .fitting import _pv_single

    with mpl.rc_context(_PLOT_RCPARAMS):
        fig, target_ax = plt.subplots(figsize=(10.5, 4.8))
        x, y = _get_xy(res)
        bg_res = res.bg_result
        bg_arr = np.asarray(bg_res.background, dtype=float)
        strip_res = getattr(res, "strip_result", None)
        strip_applied = bool(getattr(strip_res, "applied", False))

        if strip_applied:
            valid_mask = np.asarray(strip_res.valid, dtype=bool)
            y_primary = bg_arr + np.asarray(strip_res.I1, dtype=float)
            target_ax.plot(x, y, color="#888888", lw=0.7, alpha=0.25,
                           label="raw (unstripped)", zorder=1)
            target_ax.plot(x[valid_mask], y_primary[valid_mask], color="#222222",
                           lw=0.9, label="scan (Kα2 stripped)", zorder=2)
        else:
            target_ax.plot(x, y, color="#222222", lw=0.9, label="scan", zorder=2)

        target_ax.plot(x, bg_arr, color="#1f77b4", lw=1.3, ls="--",
                       label=f"background ({bg_res.selected_method})", zorder=3)
        mask = np.asarray(bg_res.mask, dtype=bool)
        mask_info = bg_res.diagnostics.get("mask", {})
        mask_source = str(mask_info.get("source", "pass1_only"))
        shade_color = _MASK_SOURCE_COLORS.get(mask_source, "#fdae6b")
        for idx, (lo, hi) in enumerate(_contiguous_false_spans(x, mask)):
            target_ax.axvspan(lo, hi, color=shade_color, alpha=0.22,
                              label=f"masked ({mask_source})" if idx == 0 else None,
                              zorder=0)

        fit_res = getattr(res, "fit_result", None)
        groups = tuple(getattr(fit_res, "groups", ()) or ()) if fit_res is not None else ()
        total_peaks = len(getattr(fit_res, "peaks", ()) or ()) if fit_res is not None else 0
        labeled_env = labeled_comp = False
        for grp in groups:
            if grp.x_win is None or grp.model_win is None:
                continue
            xw = np.asarray(grp.x_win, dtype=float)
            if xw.size == 0:
                continue
            model = np.asarray(grp.model_win, dtype=float)
            bg_interp = np.interp(xw, x, bg_arr)
            envelope = bg_interp + model
            target_ax.plot(xw, envelope, color="#d62728", lw=1.5,
                           label=f"fitted peaks (n={total_peaks})" if not labeled_env else None,
                           zorder=5)
            labeled_env = True
            if grp.background_win is not None:
                local_base = bg_interp + np.asarray(grp.background_win, dtype=float)
                for pk in grp.peaks:
                    component = local_base + _pv_single(
                        xw, float(pk.two_theta_deg), float(pk.height),
                        float(pk.fwhm_deg), float(pk.eta),
                    )
                    target_ax.plot(xw, component, color="#ff7f0e", lw=0.85,
                                   ls=":", alpha=0.75,
                                   label="peak components" if not labeled_comp else None,
                                   zorder=4)
                    labeled_comp = True
                    nearest = int(np.argmin(np.abs(xw - float(pk.two_theta_deg))))
                    target_ax.scatter([float(pk.two_theta_deg)], [float(envelope[nearest])],
                                      color="#d62728", s=22, zorder=6)

        target_ax.set_xlabel("2θ (deg)")
        target_ax.set_ylabel(_get_intensity_label(res))
        title = f"Diffraction Pattern & Fitted Profile ({total_peaks} peaks)"
        if strip_applied:
            title += "\nKα2 stripped (fitted peaks show Kα1 component)"
        target_ax.set_title(title)
        target_ax.legend(loc="upper right", framealpha=0.88)

    _verify_integrity(res)
    return fig


def plot_background_diagnostics(res: Any, ax: Optional[Axes] = None) -> Figure:
    """Compare active, SNIP, and Chebyshev backgrounds together with their variances."""
    _verify_integrity(res)
    mpl, _ = _import_mpl()
    with mpl.rc_context(_PLOT_RCPARAMS):
        fig, target_ax = _prepare_single_ax(ax, figsize=(10.5, 4.8))
        x, _ = _get_xy(res)
        bg_res = res.bg_result
        diag = bg_res.diagnostics

        target_ax.plot(
            x,
            np.asarray(bg_res.background, dtype=float),
            color="#d62728",
            lw=1.5,
            label=f"selected ({bg_res.selected_method})",
        )
        if getattr(bg_res, "snip_background", None) is not None:
            target_ax.plot(
                x,
                np.asarray(bg_res.snip_background, dtype=float),
                color="#1f77b4",
                lw=1.1,
                ls="--",
                label="snip_background",
            )
        if getattr(bg_res, "poly_background", None) is not None:
            target_ax.plot(
                x,
                np.asarray(bg_res.poly_background, dtype=float),
                color="#2ca02c",
                lw=1.1,
                ls=":",
                label=f"poly_background (order={bg_res.selected_order})",
            )

        var_bg = getattr(bg_res, "var_background", None)
        snip_var = getattr(bg_res, "snip_var_background", None)
        if var_bg is not None or snip_var is not None:
            var_ax = target_ax.twinx()
            var_ax.grid(False)
            if var_bg is not None:
                var_ax.plot(
                    x,
                    np.asarray(var_bg, dtype=float),
                    color="#9467bd",
                    lw=0.9,
                    alpha=0.75,
                    label="var_background",
                )
            if snip_var is not None:
                var_ax.plot(
                    x,
                    np.asarray(snip_var, dtype=float),
                    color="#8c564b",
                    lw=0.9,
                    ls="-.",
                    alpha=0.75,
                    label="snip_var_background",
                )
            var_ax.set_ylabel("variance")
            var_ax.legend(loc="lower right", framealpha=0.85)

        bias_map = diag.get("snip_bias_by_M", {})
        bias_entry = bias_map.get(bg_res.snip_M, {})
        bias_val = bias_entry.get("bias", float("nan"))
        bias_sd = bias_entry.get("bias_sd", float("nan"))
        first_pass_sg = diag.get("first_pass", {}).get("sg_applied")
        lines = [
            f"snip_M = {bg_res.snip_M}",
            f"bias = {bias_val:.4g}, bias_sd = {bias_sd:.4g}",
            f"eligible_orders = {diag.get('eligible_orders', [])}",
            f"first_pass.sg_applied = {first_pass_sg} | snip_sg_applied = {diag.get('snip_sg_applied')}",
        ]
        if "snip_half_window_used" in diag:
            lines.append(f"snip_half_window_used = {diag['snip_half_window_used']}")

        target_ax.text(
            0.015,
            0.97,
            "\n".join(lines),
            transform=target_ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
        )
        target_ax.set_xlabel("2θ (deg)")
        target_ax.set_ylabel(_get_intensity_label(res))
        target_ax.set_title("Background Model & Variance Diagnostics")
        target_ax.legend(loc="upper right", framealpha=0.88)

    _verify_integrity(res)
    return fig


def plot_correlation_diagnostics(res: Any, ax: Optional[Axes] = None) -> Figure:
    """Plot Q2 block-variance inflation ratios, rho_limit, and correlation diagnosis."""
    _verify_integrity(res)
    mpl, _ = _import_mpl()
    with mpl.rc_context(_PLOT_RCPARAMS):
        fig, target_ax = _prepare_single_ax(ax, figsize=(9.5, 4.8))
        bg_res = res.bg_result
        q2 = bg_res.q2
        corr = bg_res.correlation

        raw_ratios = getattr(corr, "block_var_ratios", None)
        if raw_ratios is None:
            raw_ratios = getattr(corr, "block_ratios", None)
        ratios_map = dict(raw_ratios) if raw_ratios else {}
        sorted_items = sorted(ratios_map.items(), key=lambda kv: int(kv[0]))

        rho1 = float(q2.get("rho1", getattr(corr, "rho1", float("nan"))))
        rho_limit = float(q2.get("rho_limit", float("nan")))
        z_runs = float(q2.get("z_runs", getattr(corr, "z_runs", float("nan"))))
        z_limit = float(q2.get("z_limit", 2.0))
        diag_cause = str(q2.get("diagnosis_cause", getattr(corr, "diagnosis_cause", "INDETERMINATE")))
        l_corr_steps = getattr(corr, "l_corr_steps", q2.get("l_corr_steps", "N/A"))
        l_corr_deg = getattr(corr, "l_corr_deg", q2.get("g_point", float("nan")))
        g_point = getattr(corr, "g_point", q2.get("g_point", float("nan")))
        g_lag = getattr(corr, "g_lag", q2.get("g_lag", None))
        g_bias_ratio = getattr(corr, "g_bias_ratio", q2.get("g_bias_ratio", None))
        method = q2.get("method", getattr(bg_res, "selected_method", "N/A"))

        if sorted_items:
            block_sizes = [int(k) for k, _ in sorted_items]
            ratio_vals = [float(v) for _, v in sorted_items]
            target_ax.plot(
                block_sizes,
                ratio_vals,
                marker="o",
                color="#1f77b4",
                lw=1.6,
                label="block_var_ratios",
            )
            if math.isfinite(rho_limit):
                target_ax.axhline(
                    rho_limit,
                    color="#d62728",
                    ls="--",
                    lw=1.2,
                    label=f"rho_limit = {rho_limit:.4f}",
                )
            target_ax.axhline(1.0, color="#2ca02c", ls=":", lw=1.2, label="white-noise ref (1.0)")
            y_top = max([v for v in ratio_vals if math.isfinite(v)] + [1.0]) * 1.1
            target_ax.set_ylim(0.0, max(y_top, 0.1))
            target_ax.set_xlabel("block size (steps)")
            target_ax.set_ylabel("block variance ratio / rho scale")
            target_ax.legend(loc="upper left", framealpha=0.88)
        else:
            target_ax.set_xlabel("correlation diagnostics")
            target_ax.set_ylabel("rho scale")
            target_ax.set_xticks([])
            target_ax.set_yticks([])

        z_ok = math.isfinite(z_runs) and math.isfinite(z_limit) and abs(z_runs) < z_limit
        z_status = "PASS" if z_ok else "FAIL"
        z_box = f"z_runs = {z_runs:.3f}  (limit {z_limit:.2f})  {z_status}"
        l_deg_str = (
            f"{float(l_corr_deg):.4g}"
            if isinstance(l_corr_deg, (int, float)) and math.isfinite(float(l_corr_deg))
            else "N/A"
        )
        g_lag_str = (
            f"{float(g_lag):.4g}"
            if isinstance(g_lag, (int, float)) and math.isfinite(float(g_lag))
            else "N/A"
        )
        g_rat_str = (
            f"{float(g_bias_ratio):.4g}"
            if isinstance(g_bias_ratio, (int, float)) and math.isfinite(float(g_bias_ratio))
            else "N/A"
        )
        rho_lim_str = f"{rho_limit:.4f}" if math.isfinite(rho_limit) else "N/A"

        ann_lines = [
            z_box,
            f"rho1 = {rho1:.4f} (limit {rho_lim_str})",
            f"L_corr = {l_corr_steps} steps ({l_deg_str} deg)",
            f"g_point = {g_point:.4g}, g_lag = {g_lag_str}, ratio = {g_rat_str}",
            f"diagnosis_cause = {diag_cause}",
            f"method = {method}",
        ]
        target_ax.text(
            0.985 if sorted_items else 0.5,
            0.97 if sorted_items else 0.5,
            "\n".join(ann_lines),
            transform=target_ax.transAxes,
            va="top" if sorted_items else "center",
            ha="right" if sorted_items else "center",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f9f9f9", "alpha": 0.92, "edgecolor": "#bbbbbb"},
        )
        target_ax.set_title(f"Q2 {q2['passed']}  rho1={rho1:.4f}  diag={diag_cause}")

    _verify_integrity(res)
    return fig


def plot_detection(res: Any, ax: Optional[Axes] = None) -> Figure:
    """Plot detection-smoothed net signal, sigma_sm band, candidates, and threshold."""
    _verify_integrity(res)
    mpl, _ = _import_mpl()
    with mpl.rc_context(_PLOT_RCPARAMS):
        fig, target_ax = _prepare_single_ax(ax, figsize=(10.5, 4.8))
        x, _ = _get_xy(res)
        det = res.detection_result

        y_sm = np.asarray(det.y_smooth, dtype=float)
        sig_sm = np.asarray(det.sigma_sm, dtype=float) if getattr(det, "sigma_sm", None) is not None else None
        target_ax.plot(x, y_sm, color="#1f77b4", lw=1.0, label="y_smooth (search only)")
        if sig_sm is not None and sig_sm.shape == y_sm.shape:
            target_ax.fill_between(
                x,
                y_sm - sig_sm,
                y_sm + sig_sm,
                color="#9ecae1",
                alpha=0.45,
                label="± sigma_sm",
            )

        snr_ax = target_ax.twinx()
        snr_ax.grid(False)
        thresh = getattr(det, "threshold_used", None)
        cal = getattr(det, "calibration", None)
        if thresh is not None:
            snr_ax.axhline(
                float(thresh),
                color="#d62728",
                ls="--",
                lw=1.2,
                label=f"threshold = {float(thresh):.3g}",
            )
        elif cal is not None:
            snr_ax.axhline(
                float(cal.k),
                color="#d62728",
                ls="--",
                lw=1.2,
                label=f"auto k = {float(cal.k):.3g}",
            )
        if det.candidates:
            cand_x = [float(c.two_theta_deg) for c in det.candidates]
            cand_snr = [float(c.snr) for c in det.candidates]
            snr_ax.scatter(
                cand_x,
                cand_snr,
                color="#ff7f0e",
                edgecolors="#222222",
                s=36,
                zorder=5,
                label=f"candidates (n={len(det.candidates)})",
            )
        snr_ax.set_ylabel("SNR")
        if snr_ax.get_legend_handles_labels()[0]:
            snr_ax.legend(loc="upper right", framealpha=0.88)

        cal_note = ""
        if thresh is None and cal is not None:
            cal_note = f"\nauto k = {cal.k:.3g} (FA <= {cal.false_alarm_rate:.3g})"
        warn_str = textwrap.fill(", ".join(det.warnings) if det.warnings else "none", width=52)
        info = (
            f"sg_window_used = {det.sg_window_used} | n_peaks = {det.n_peaks}\n"
            f"noise_guard_active = {det.noise_guard_active} | g_det_used = {det.g_det_used:.4g}"
            f"{cal_note}\nwarnings: {warn_str}"
        )
        target_ax.text(
            0.015,
            0.97,
            info,
            transform=target_ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
        )
        target_ax.set_xlabel("2θ (deg)")
        target_ax.set_ylabel("net intensity (search)")
        target_ax.set_title("Stage 4 Peak Detection")
        target_ax.legend(loc="upper left" if not det.candidates else "lower left", framealpha=0.88)

    _verify_integrity(res)
    return fig


def plot_peak_fits(res: Any) -> Figure:
    """Plot joint pseudo-Voigt group fits, whitened residuals, and gated uncertainties."""
    _verify_integrity(res)
    mpl, plt = _import_mpl()
    with mpl.rc_context(_PLOT_RCPARAMS):
        fit_res = res.fit_result
        groups = tuple(getattr(fit_res, "groups", ()) or ())
        if not groups:
            fig, ax = plt.subplots(figsize=(8.5, 4.0))
            det = getattr(res, "detection_result", None)
            det_warns = getattr(det, "warnings", ()) if det is not None else ()
            fit_warns = getattr(fit_res, "warnings", ())
            msg = "NO_PEAKS_DETECTED\n" + textwrap.fill(
                f"detection_warnings={list(det_warns)} | fit_warnings={list(fit_warns)}",
                width=70,
            )
            ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title("Stage 5 Peak Fits (No Fittable Groups)")
            _verify_integrity(res)
            return fig

        n_groups = len(groups)
        n_cols = min(2, n_groups)
        n_rows = math.ceil(n_groups / n_cols)
        fig, axes_arr = plt.subplots(
            n_rows,
            n_cols,
            figsize=(6.2 * n_cols, 4.0 * n_rows),
            squeeze=False,
        )
        flat_axes = list(axes_arr.ravel())

        for idx, grp in enumerate(groups):
            ax = flat_axes[idx]
            xw = np.asarray(grp.x_win, dtype=float) if grp.x_win is not None else np.array([], dtype=float)
            yw = np.asarray(grp.y_win, dtype=float) if grp.y_win is not None else np.array([], dtype=float)
            mw = np.asarray(grp.model_win, dtype=float) if grp.model_win is not None else np.array([], dtype=float)
            rw = np.asarray(grp.whitened_residuals, dtype=float) if grp.whitened_residuals is not None else None

            if xw.size and yw.size:
                ax.scatter(xw, yw, s=10, color="#333333", alpha=0.7, label="data")
            if xw.size and mw.size:
                ax.plot(xw, mw, color="#d62728", lw=1.4, label="model")
            if rw is not None and xw.size == rw.size:
                rax = ax.twinx()
                rax.grid(False)
                rax.plot(xw, rw, color="#7f7f7f", lw=0.8, alpha=0.65, label="whitened resid")
                rax.axhline(0.0, color="#7f7f7f", lw=0.6, ls=":")
                rax.set_ylabel("whitened residual")

            peak_lines: list[str] = []
            for pk in grp.peaks:
                eta_pegged = "eta" in getattr(pk, "bound_pegged_params", ())
                marker_edge = "#e31a1c" if eta_pegged else "#1f77b4"
                marker_face = "#ffff99" if eta_pegged else "#a6cee3"
                if xw.size and mw.size:
                    nearest_i = int(np.argmin(np.abs(xw - float(pk.two_theta_deg))))
                    y_mk = float(mw[nearest_i])
                else:
                    y_mk = float(pk.height)
                ax.scatter(
                    [float(pk.two_theta_deg)],
                    [y_mk],
                    s=55,
                    facecolor=marker_face,
                    edgecolor=marker_edge,
                    linewidth=1.5,
                    hatch="///" if eta_pegged else None,
                    zorder=6,
                )
                if pk.descriptive_only or not fit_res.sigma_validated or pk.sigma_two_theta is None:
                    pos_str = f"{pk.two_theta_deg:.4f}° (σ suppressed)"
                    p_str = "p=suppressed"
                else:
                    pos_str = f"{pk.two_theta_deg:.4f}±{pk.sigma_two_theta:.4f}°"
                    p_str = f"p={pk.p_value:.3g}" if pk.p_value is not None else "p=suppressed"
                peg_note = " [eta pegged]" if eta_pegged else ""
                peak_lines.append(
                    f"{pos_str} | FWHM={pk.fwhm_deg:.4f}° | η={pk.eta:.2f} | {p_str}{peg_note}"
                )

            if peak_lines:
                ax.text(
                    0.02,
                    0.97,
                    "\n".join(peak_lines),
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=7,
                    bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
                )
            ax.set_xlabel("2θ (deg)")
            ax.set_ylabel("net intensity")
            ax.set_title(
                f"G{grp.group_id}: m={grp.n_valid_pts}, p={grp.n_params}, "
                f"χ²r={grp.chi2_red_whitened:.3f}, {grp.gls_mode_used}, {grp.fit_uncertainty_regime}",
                fontsize=8,
            )

        for extra_ax in flat_axes[n_groups:]:
            extra_ax.set_visible(False)
        fig.tight_layout()

    _verify_integrity(res)
    return fig


def plot_calibration(res: Any) -> Figure:
    """Plot external-standard calibration residuals and Caglioti instrumental curve."""
    _verify_integrity(res)
    mpl, plt = _import_mpl()
    with mpl.rc_context(_PLOT_RCPARAMS):
        cal = getattr(res, "calibration_result", None)
        if cal is None:
            fig, ax = plt.subplots(figsize=(8.0, 4.0))
            ax.text(0.5, 0.5, "CALIBRATION NOT APPLICABLE", transform=ax.transAxes, ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title("External Standard Calibration")
            _verify_integrity(res)
            return fig

        if not cal.calibrated:
            fig, ax = plt.subplots(figsize=(8.0, 4.0))
            warn_txt = textwrap.fill(", ".join(cal.warnings) if cal.warnings else "CALIBRATION NOT APPLICABLE", width=65)
            ax.text(0.5, 0.5, f"Not calibrated\n{warn_txt}", transform=ax.transAxes, ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title("External Standard Calibration (Skipped / Uncalibrated)")
            _verify_integrity(res)
            return fig

        has_caglioti = cal.caglioti_model != "NONE"
        n_panels = 3 if has_caglioti else 2
        fig, axes_arr = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.2))
        axes = list(np.atleast_1d(axes_arr).ravel())

        matched = cal.matched_peaks
        ref_tt = np.array([float(m.two_theta_ref_deg) for m in matched], dtype=float)
        obs_tt = np.array([float(m.two_theta_obs_deg) for m in matched], dtype=float)
        res_tt = np.array([float(m.residual_deg) for m in matched], dtype=float)

        axes[0].scatter(ref_tt, obs_tt, color="#1f77b4", s=30, label="matched peaks")
        lo, hi = float(np.min(ref_tt)), float(np.max(ref_tt))
        axes[0].plot([lo, hi], [lo, hi], color="#7f7f7f", ls="--", lw=1.0, label="1:1 ref")
        axes[0].set_xlabel("2θ_ref (deg)")
        axes[0].set_ylabel("2θ_obs (deg)")
        axes[0].set_title(f"{cal.standard_name or 'Standard'} ({len(matched)} lines)")
        axes[0].legend(loc="upper left")

        axes[1].scatter(ref_tt, res_tt, color="#ff7f0e", s=30, label="obs - ref")
        if cal.zero_shift_deg is not None:
            axes[1].axhline(float(cal.zero_shift_deg), color="#d62728", ls="-", lw=1.3, label="zero_shift")
            if cal.sigma_zero_deg is not None:
                axes[1].axhspan(
                    float(cal.zero_shift_deg) - float(cal.sigma_zero_deg),
                    float(cal.zero_shift_deg) + float(cal.sigma_zero_deg),
                    color="#d62728",
                    alpha=0.18,
                )
        sz_str = f"±{cal.sigma_zero_deg:.5f}" if cal.sigma_zero_deg is not None else ""
        axes[1].set_xlabel("2θ_ref (deg)")
        axes[1].set_ylabel("2θ_obs - 2θ_ref (deg)")
        axes[1].set_title(f"zero_shift = {cal.zero_shift_deg:.5f}{sz_str}°")
        axes[1].legend(loc="best")

        if has_caglioti:
            fwhms = np.array([float(m.fwhm_deg) for m in matched], dtype=float)
            grid = np.linspace(max(1.0, lo - 2.0), min(179.0, hi + 2.0), 200)
            h_curve = cal.predict_H_inst(grid)
            axes[2].scatter(obs_tt, fwhms, color="#2ca02c", s=30, label="std FWHM")
            axes[2].plot(grid, h_curve, color="#9467bd", lw=1.5, label=cal.caglioti_model)
            axes[2].set_xlabel("2θ (deg)")
            axes[2].set_ylabel("FWHM (deg)")
            axes[2].set_title(f"Caglioti ({cal.caglioti_model})")
            axes[2].text(
                0.03,
                0.96,
                f"U={cal.caglioti_U:.4g}\nV={cal.caglioti_V:.4g}\nW={cal.caglioti_W:.4g}",
                transform=axes[2].transAxes,
                va="top",
                ha="left",
                fontsize=8,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
            )
            axes[2].legend(loc="lower right")

        fig.tight_layout()

    _verify_integrity(res)
    return fig


def plot_gate_dashboard(res: Any, ax: Optional[Axes] = None) -> Figure:
    """Render a summary dashboard of sample and optional standard QC gate records."""
    _verify_integrity(res)
    mpl, _ = _import_mpl()
    with mpl.rc_context(_PLOT_RCPARAMS):
        rows: list[tuple[str, str, str, str]] = []
        bg_q2 = getattr(getattr(res, "bg_result", None), "q2", {})
        q2_cause = bg_q2.get("diagnosis_cause", "")

        for rec in getattr(res.registry, "records", ()):
            detail = str(rec.diagnostics)
            if rec.id == "Q2" and rec.status == "FAIL" and q2_cause:
                detail = f"cause={q2_cause}; {detail}"
            if len(detail) > 62:
                detail = detail[:59] + "..."
            rows.append((rec.id, rec.status, str(rec.observed), detail))

        std_reg = getattr(res, "standard_registry", None)
        if std_reg is not None:
            for rec in getattr(std_reg, "records", ()):
                detail = str(rec.diagnostics)
                if len(detail) > 62:
                    detail = detail[:59] + "..."
                rows.append((f"STD:{rec.id}", rec.status, str(rec.observed), detail))

        fig_h = max(3.5, 0.38 * max(len(rows), 1) + 1.2)
        fig, target_ax = _prepare_single_ax(ax, figsize=(10.5, fig_h))
        target_ax.grid(False)
        target_ax.set_xlim(0.0, 1.0)
        target_ax.set_ylim(-0.5, max(len(rows) - 0.5, 0.5))
        target_ax.invert_yaxis()
        target_ax.set_xticks([])
        target_ax.set_yticks([])

        if not rows:
            target_ax.text(0.5, 0.5, "No gate records", transform=target_ax.transAxes, ha="center", va="center")
        else:
            from matplotlib.patches import Rectangle

            for idx, (gid, status, observed, detail) in enumerate(rows):
                color = _GATE_STATUS_COLORS.get(status, "#7f7f7f")
                target_ax.add_patch(
                    Rectangle((0.01, idx - 0.36), 0.14, 0.72, facecolor=color, alpha=0.22, edgecolor=color)
                )
                target_ax.text(0.08, idx, status, va="center", ha="center", fontsize=8, fontweight="bold", color=color)
                target_ax.text(0.17, idx, gid, va="center", ha="left", fontsize=8, fontweight="bold")
                target_ax.text(0.36, idx, observed[:20], va="center", ha="left", fontsize=8)
                target_ax.text(0.53, idx, detail, va="center", ha="left", fontsize=7.5, color="#333333")

        target_ax.set_title("Quality Gate Dashboard")

    _verify_integrity(res)
    return fig


def plot_sensitivity(res: Any, ax: Optional[Axes] = None) -> Figure:
    """Plot background sensitivity shifts, Q1 dispersion status, and recommended action."""
    _verify_integrity(res)
    mpl, _ = _import_mpl()
    with mpl.rc_context(_PLOT_RCPARAMS):
        fig, target_ax = _prepare_single_ax(ax, figsize=(10.5, 5.2))
        bg_res = res.bg_result
        rows = background_sensitivity_table(bg_res)
        disp = dispersion_test_from_result(bg_res)

        variants = [str(r["variant"]) for r in rows]
        shifts = [float(r["neighborhood_rms_shift"]) for r in rows]
        y_pos = np.arange(len(variants), dtype=float)
        colors = ["#d62728" if v == "SNIP_M_nominal" else "#1f77b4" for v in variants]

        if variants:
            target_ax.barh(y_pos, shifts, color=colors, alpha=0.8)
            target_ax.set_yticks(y_pos)
            target_ax.set_yticklabels(variants)
            target_ax.invert_yaxis()
            x_pad = max(shifts) * 0.02 if shifts and max(shifts) > 0 else 0.05
            for yi, r in zip(y_pos, rows):
                m_str = f"M={r['snip_M']}" if r["snip_M"] is not None else "Cheb"
                bias_str = f", bias={r['snip_bias']:.3g}" if r["snip_bias"] is not None else ""
                target_ax.text(float(r["neighborhood_rms_shift"]) + x_pad, yi, f"{m_str}{bias_str}", va="center", fontsize=7.5)

        max_m = bg_res.diagnostics.get("snip_max_M", bg_res.snip_M)
        chi2_r = disp.get("chi2_red", float("nan"))
        chi2_str = f"{float(chi2_r):.3f}" if isinstance(chi2_r, (int, float)) and math.isfinite(float(chi2_r)) else "N/A"
        disp_txt = (
            f"Q1 dispersion: {disp.get('status')} | chi2_red={chi2_str} | "
            f"nominal snip_M={bg_res.snip_M}, max_M={max_m}"
        )
        diag_res = getattr(res, "diagnostics_result", None)
        action = ""
        if diag_res is not None and getattr(diag_res, "corr_report", None) is not None:
            action = str(diag_res.corr_report.recommended_action)
        footer = textwrap.fill(f"{disp_txt} | Action: {action}", width=105)
        target_ax.text(
            0.0,
            -0.18,
            footer,
            transform=target_ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.5,
            color="#333333",
        )
        target_ax.set_xlabel("neighborhood RMS shift vs selected background")
        target_ax.set_title("Background Sensitivity & Dispersion Summary")
        if ax is None:
            fig.subplots_adjust(bottom=0.22)

    _verify_integrity(res)
    return fig


def plot_all(
    res: Any,
    outdir: Union[str, Path],
    formats: Tuple[str, ...] = ("png",),
    dpi: int = 150,
) -> list[Path]:
    """Generate and save all 8 standard diagnostic figures to ``outdir``."""
    _verify_integrity(res)
    _, plt = _import_mpl(force_agg=True)
    target_dir = Path(outdir)
    target_dir.mkdir(parents=True, exist_ok=True)

    builders = (
        ("overview", plot_overview),
        ("background", plot_background_diagnostics),
        ("correlation", plot_correlation_diagnostics),
        ("detection", plot_detection),
        ("peak_fits", plot_peak_fits),
        ("calibration", plot_calibration),
        ("gates", plot_gate_dashboard),
        ("sensitivity", plot_sensitivity),
    )

    written: list[Path] = []
    for name, fn in builders:
        fig = fn(res)
        try:
            for fmt in formats:
                out_path = target_dir / f"{name}.{fmt}"
                fig.savefig(out_path, format=fmt, dpi=dpi, bbox_inches="tight")
                written.append(out_path)
        finally:
            plt.close(fig)

    _verify_integrity(res)
    return written