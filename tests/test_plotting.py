"""Tests for the read-only matplotlib plotting layer (xrd_toolkit.plotting)."""

from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pytest

import xrd_toolkit
from xrd_toolkit import (
    BackgroundConfig,
    DetectionConfig,
    MetadataConfig,
    ToolkitConfig,
    run_pipeline,
    verify_raw_integrity,
)
from xrd_toolkit.plotting import (
    plot_all,
    plot_background_diagnostics,
    plot_calibration,
    plot_combined,
    plot_correlation_diagnostics,
    plot_detection,
    plot_gate_dashboard,
    plot_overview,
    plot_peak_fits,
    plot_sensitivity,
)

SINGLE_PANEL_FUNCS = (
    plot_overview,
    plot_background_diagnostics,
    plot_correlation_diagnostics,
    plot_detection,
    plot_gate_dashboard,
    plot_sensitivity,
)
MULTI_PANEL_FUNCS = (plot_peak_fits, plot_calibration)
ALL_PLOT_FUNCS = SINGLE_PANEL_FUNCS + MULTI_PANEL_FUNCS


def _write_synthetic_xy(
    path: Path,
    *,
    seed: int = 101,
    x_min: float = 30.0,
    x_max: float = 55.0,
    step: float = 0.05,
    peak_centers: tuple[float, ...] = (38.0, 48.0),
    peak_heights: tuple[float, ...] = (900.0, 1100.0),
    peak_fwhms: tuple[float, ...] = (0.35, 0.40),
    peak_etas: tuple[float, ...] = (0.4, 0.6),
    bg_level: float = 120.0,
    header_lines: list[str] | None = None,
    non_uniform: bool = False,
    sin_amp: float = 0.0,
) -> Path:
    rng = np.random.default_rng(seed)
    if non_uniform:
        dx = np.full(499, step)
        dx[150:220] *= 1.8
        x = np.concatenate([[x_min], x_min + np.cumsum(dx)])
    else:
        x = np.arange(x_min, x_max + 0.5 * step, step)
    t = (2.0 * x - x[0] - x[-1]) / max(x[-1] - x[0], 1e-6)
    bg = bg_level + 15.0 * t + 8.0 * (2.0 * t * t - 1.0)
    if sin_amp != 0.0:
        bg = bg + sin_amp * np.sin(2.0 * np.pi * x / 5.0)

    signal = np.zeros_like(x)
    for c, h, w, eta in zip(peak_centers, peak_heights, peak_fwhms, peak_etas):
        u = (x - c) / w
        signal += h * (
            eta / (1.0 + 4.0 * u * u)
            + (1.0 - eta) * np.exp(-4.0 * math.log(2.0) * u * u)
        )

    mean_y = np.maximum(bg + signal, 1.0)
    y = np.maximum(rng.normal(mean_y, np.sqrt(mean_y)), 0.0)
    lines = list(header_lines or [])
    lines.extend(f"{xi:.5f}\t{yi:.3f}" for xi, yi in zip(x, y))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _fast_cfg(
    *,
    status: str = "raw",
    bg_order: int | None = None,
    cand_orders: tuple[int, ...] = (1, 2, 3, 4),
) -> ToolkitConfig:
    return ToolkitConfig(
        metadata=MetadataConfig(scan_processing_status=status),
        background=BackgroundConfig(
            method="chebyshev" if bg_order is not None else "auto",
            bg_order=bg_order,
            candidate_orders=cand_orders,
            snip_bias_trials=2,
        ),
        detection=DetectionConfig(snr_threshold=4.5),
        verbose_gates=False,
    )


def test_all_plot_functions_on_raw_blank_and_nonuniform_scans(tmp_path: Path) -> None:
    p_raw = _write_synthetic_xy(
        tmp_path / "raw2.xy",
        seed=1,
        header_lines=["# Scan: raw", "# Intensity units: counts"],
    )
    p_blank = _write_synthetic_xy(
        tmp_path / "blank.xy",
        seed=2,
        peak_centers=(),
        peak_heights=(),
        peak_fwhms=(),
        peak_etas=(),
        header_lines=["# Scan: raw", "# Intensity units: counts"],
    )
    p_nonuni = _write_synthetic_xy(
        tmp_path / "nonuni.xy",
        seed=3,
        non_uniform=True,
        header_lines=["# Scan: raw", "# Intensity units: counts"],
    )

    for path in (p_raw, p_blank, p_nonuni):
        res = run_pipeline(path, config=_fast_cfg())
        for fn in ALL_PLOT_FUNCS:
            verify_raw_integrity(res.scan_data)
            fig = fn(res)
            try:
                assert isinstance(fig, Figure)
                assert len(fig.axes) >= 1
            finally:
                plt.close(fig)
            verify_raw_integrity(res.scan_data)


def test_single_panel_ax_contract_and_multipanel_rejects_ax(tmp_path: Path) -> None:
    p = _write_synthetic_xy(
        tmp_path / "two_peaks.xy",
        seed=4,
        header_lines=["# Scan: raw", "# Intensity units: counts"],
    )
    res = run_pipeline(p, config=_fast_cfg())

    for fn in SINGLE_PANEL_FUNCS:
        fig_own = fn(res)
        assert isinstance(fig_own, Figure)
        assert len(fig_own.axes) >= 1
        plt.close(fig_own)

        fig_ext, ax_ext = plt.subplots()
        out = fn(res, ax=ax_ext)
        assert out is fig_ext
        assert out is ax_ext.figure
        plt.close(fig_ext)

    for fn in MULTI_PANEL_FUNCS:
        fig_ext, ax_ext = plt.subplots()
        with pytest.raises(TypeError):
            fn(res, ax=ax_ext)  # type: ignore[call-arg]
        plt.close(fig_ext)


def test_plot_all_writes_eight_nonempty_files(tmp_path: Path) -> None:
    p = _write_synthetic_xy(
        tmp_path / "scan.xy",
        seed=5,
        header_lines=["# Scan: raw", "# Intensity units: counts"],
    )
    res = run_pipeline(p, config=_fast_cfg())
    out_dir = tmp_path / "plots"

    verify_raw_integrity(res.scan_data)
    written = plot_all(res, out_dir)
    verify_raw_integrity(res.scan_data)

    assert len(written) == 8
    expected_names = {
        "overview.png",
        "background.png",
        "correlation.png",
        "detection.png",
        "peak_fits.png",
        "calibration.png",
        "gates.png",
        "sensitivity.png",
    }
    assert {path.name for path in written} == expected_names
    for path in written:
        assert path.exists()
        assert path.stat().st_size > 2048


def test_suppressed_sigma_and_q2_fail_annotations(tmp_path: Path) -> None:
    p = _write_synthetic_xy(
        tmp_path / "q2_fail.xy",
        seed=6,
        sin_amp=80.0,
    )
    res = run_pipeline(p, config=_fast_cfg(status="unknown", bg_order=0, cand_orders=(0,)))
    assert res.fit_result.sigma_validated is False
    assert len(res.fit_result.peaks) >= 1
    assert all(pk.descriptive_only is True for pk in res.fit_result.peaks)

    fig_pf = plot_peak_fits(res)
    try:
        all_txt = " ".join(t.get_text() for ax in fig_pf.axes for t in ax.texts)
        assert "suppressed" in all_txt
        assert not re.search(r"p=[0-9]", all_txt)
    finally:
        plt.close(fig_pf)

    assert res.registry.get("Q2").status == "FAIL"
    fig_gd = plot_gate_dashboard(res)
    try:
        gd_txt = " ".join(t.get_text() for ax in fig_gd.axes for t in ax.texts)
        assert "FAIL" in gd_txt
        assert str(res.bg_result.q2["diagnosis_cause"]) in gd_txt
    finally:
        plt.close(fig_gd)


def test_correlation_diagnostics_plots_exact_block_ratios(tmp_path: Path) -> None:
    p = _write_synthetic_xy(
        tmp_path / "corr.xy",
        seed=7,
        header_lines=["# Scan: raw", "# Intensity units: counts"],
    )
    res = run_pipeline(p, config=_fast_cfg())
    custom_ratios = {5: 1.5, 10: 2.25, 25: 3.75, 50: 4.5}
    mock_corr = SimpleNamespace(**{**res.bg_result.correlation.__dict__, "block_var_ratios": custom_ratios})
    mock_bg = SimpleNamespace(**{**res.bg_result.__dict__, "correlation": mock_corr})
    mock_res = SimpleNamespace(**{**res.__dict__, "bg_result": mock_bg})

    fig = plot_correlation_diagnostics(mock_res)
    try:
        ax = fig.axes[0]
        np.testing.assert_allclose(ax.lines[0].get_xdata(), [5, 10, 25, 50])
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [1.5, 2.25, 3.75, 4.5])
    finally:
        plt.close(fig)


def test_lazy_import_and_public_reexport() -> None:
    assert "plot_all" in xrd_toolkit.__all__
    cmd = (
        "import sys, xrd_toolkit, xrd_toolkit.plotting; "
        "assert 'matplotlib' not in sys.modules; "
        "_ = xrd_toolkit.plot_all; "
        "assert 'matplotlib' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", cmd], check=True)


def test_plot_combined_returns_figure(tmp_path: Path) -> None:
    paths = (
        _write_synthetic_xy(tmp_path / "raw-combined.xy", seed=81),
        _write_synthetic_xy(tmp_path / "blank-combined.xy", seed=82,
            peak_centers=(), peak_heights=(), peak_fwhms=(), peak_etas=()),
        _write_synthetic_xy(tmp_path / "nonuniform-combined.xy", seed=83, non_uniform=True),
    )
    for path in paths:
        result = run_pipeline(path, config=_fast_cfg())
        fig = plot_combined(result)
        try:
            assert isinstance(fig, Figure)
            assert len(fig.axes) == 1
            assert "Diffraction Pattern" in fig.axes[0].get_title()
        finally:
            plt.close(fig)


def test_plot_combined_kalpha2_stripped_uses_I1_and_faint_raw(tmp_path: Path) -> None:
    from types import SimpleNamespace

    path = _write_synthetic_xy(tmp_path / "stripped-combined.xy", seed=84)
    result = run_pipeline(path, config=_fast_cfg())
    strip = SimpleNamespace(applied=True, valid=np.ones_like(result.preproc_result.x_smp, dtype=bool),
                            I1=np.full_like(result.preproc_result.y_smp, 7.0))
    mock = SimpleNamespace(**{**result.__dict__, "strip_result": strip})
    fig = plot_combined(mock)
    try:
        ax = fig.axes[0]
        raw = next(line for line in ax.lines if line.get_label() == "raw (unstripped)")
        primary = next(line for line in ax.lines if line.get_label() == "scan (Kα2 stripped)")
        assert raw.get_alpha() == pytest.approx(0.25)
        np.testing.assert_allclose(primary.get_ydata(), result.bg_result.background + strip.I1)
        assert "Kα2 stripped" in ax.get_title()
        fitted = next((line for line in ax.lines if str(line.get_label()).startswith("fitted peaks")), None)
        if result.fit_result.groups:
            assert fitted is not None
            group = next(g for g in result.fit_result.groups if g.x_win is not None and g.model_win is not None)
            expected = np.interp(group.x_win, result.preproc_result.x_smp, result.bg_result.background) + group.model_win
            np.testing.assert_allclose(fitted.get_ydata(), expected)
    finally:
        plt.close(fig)


def test_plot_combined_is_public_lazy_export() -> None:
    assert "plot_combined" in xrd_toolkit.__all__
    cmd = (
        "import sys, xrd_toolkit; assert 'matplotlib' not in sys.modules; "
        "_ = xrd_toolkit.plot_combined; assert 'matplotlib' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", cmd], check=True)