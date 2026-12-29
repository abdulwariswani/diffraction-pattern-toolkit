"""Regression tests for Issue #13 (CLI/library default parity) and Issue #14 (canonical constants & variance floor)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from xrd_toolkit import (
    BackgroundConfig,
    BackgroundResult,
    ToolkitConfig,
    detect_and_fit_peaks,
    fit_chebyshev_lmfit,
)
from xrd_toolkit.cli import _TUBE_WAVELENGTHS, _build_standard_spec
from xrd_toolkit.project import ProjectConfig
from xrd_toolkit.radiation_treatment import (
    A_LAB6,
    LAMBDA_KBETA1,
    R_KA,
    RHO_KA,
    stage2_net_variance,
)


def test_project_config_defaults_match_toolkit_config_defaults() -> None:
    """Issue #13: CLI ProjectConfig and library ToolkitConfig must match canonical defaults."""
    lib_cfg = ToolkitConfig()
    proj_cfg = ProjectConfig(
        tube="cu",
        lambda_kalpha1_A=_TUBE_WAVELENGTHS["cu"][0],
        lambda_kalpha2_A=_TUBE_WAVELENGTHS["cu"][1],
        default_wavelength_A=_TUBE_WAVELENGTHS["cu"][0],
    )
    cli_cfg = proj_cfg.to_toolkit_config()

    assert cli_cfg.background.snip_bias_trials == lib_cfg.background.snip_bias_trials == 40
    assert cli_cfg.detection.n_sim == lib_cfg.detection.n_sim == 500
    assert cli_cfg.detection.false_alarm_rate == lib_cfg.detection.false_alarm_rate == 0.01


def test_project_config_from_dict_fallbacks_match_toolkit_config() -> None:
    """Issue #13: Legacy config.json missing optional keys must fall back to canonical defaults."""
    lib_cfg = ToolkitConfig()
    rehydrated = ProjectConfig.from_dict(
        {
            "instrument": {
                "tube": "cu",
                "lambda_kalpha1_A": _TUBE_WAVELENGTHS["cu"][0],
                "lambda_kalpha2_A": _TUBE_WAVELENGTHS["cu"][1],
            }
        }
    ).to_toolkit_config()

    assert rehydrated.background.snip_bias_trials == lib_cfg.background.snip_bias_trials == 40
    assert rehydrated.detection.n_sim == lib_cfg.detection.n_sim == 500
    assert rehydrated.detection.false_alarm_rate == lib_cfg.detection.false_alarm_rate == 0.01


def test_physical_constants_consistency_and_certified_lab6() -> None:
    """Issue #14: CLI and radiation_treatment must agree on NIST SRM 660c and Cu constants."""
    spec_lab6, a_lab6_cli = _build_standard_spec("lab6")
    _, a_si_cli = _build_standard_spec("si640f")

    assert a_lab6_cli == pytest.approx(4.156826, rel=0.0, abs=1e-12)
    assert A_LAB6 == a_lab6_cli
    assert spec_lab6.reference_d_angstrom is not None
    assert spec_lab6.reference_d_angstrom[0] == pytest.approx(A_LAB6, rel=0.0, abs=1e-12)
    assert a_si_cli == pytest.approx(5.431144, rel=0.0, abs=1e-12)

    cu_ka1, cu_ka2, cu_kb1 = _TUBE_WAVELENGTHS["cu"]
    assert LAMBDA_KBETA1 == cu_kb1
    assert R_KA == pytest.approx(cu_ka2 / cu_ka1, rel=0.0, abs=1e-12)
    assert RHO_KA == 0.5


def test_constants_module_aliases_match_public_symbols() -> None:
    """Issue #14: Canonical constants module backs all preserved public aliases."""
    from xrd_toolkit.constants import (
        CU_KALPHA_RATIO,
        CU_KBETA1_WAVELENGTH_ANGSTROM,
        DEFAULT_KALPHA2_INTENSITY_RATIO,
        LAB6_SRM_660C_A_ANGSTROM,
        SI_SRM_640F_A_ANGSTROM,
        TUBE_WAVELENGTHS_ANGSTROM,
    )

    _, a_lab6_cli = _build_standard_spec("lab6")
    _, a_si_cli = _build_standard_spec("si640f")

    assert a_lab6_cli == A_LAB6 == LAB6_SRM_660C_A_ANGSTROM
    assert a_si_cli == SI_SRM_640F_A_ANGSTROM
    assert _TUBE_WAVELENGTHS == TUBE_WAVELENGTHS_ANGSTROM
    assert LAMBDA_KBETA1 == CU_KBETA1_WAVELENGTH_ANGSTROM
    assert R_KA == CU_KALPHA_RATIO
    assert RHO_KA == DEFAULT_KALPHA2_INTENSITY_RATIO


def test_poisson_variance_floor_matches_stage2_and_stage3_including_low_counts() -> None:
    """Issue #14: Shared floor handles counts < 1 with g > 1 identically across Stage 2 and Stage 3."""
    from xrd_toolkit.constants import poisson_variance_floor

    counts = np.array([0.0, 0.5, 1.0, 10.0])
    g = 2.0
    expected_floor = np.array([2.0, 2.0, 2.0, 20.0])
    np.testing.assert_allclose(poisson_variance_floor(counts, g), expected_floor)

    var_bg = np.array([0.25, 0.5, 1.0, 2.0])
    dummy_stage2 = BackgroundResult(
        background=np.ones_like(counts),
        net=np.zeros_like(counts),
        mask=np.ones_like(counts, dtype=bool),
        var_background=var_bg,
        g=g,
        snip_M=3,
        selected_method="chebyshev",
        selected_order=0,
        delta_step_deg=0.02,
        aic_table=[],
        snip_background=np.ones_like(counts),
        snip_var_background=var_bg,
        poly_background=None,
        poly_var_background=None,
        q1={},
        q2={},
        sigma_validated=False,
        diagnostics={"g": g},
        correlation=None,  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(
        stage2_net_variance(counts, dummy_stage2),
        expected_floor + var_bg,
    )

    x = np.linspace(10.0, 20.0, 50)
    y_alt = np.where(np.arange(len(x)) % 2 == 0, 0.0, 1.0)
    fit_alt = fit_chebyshev_lmfit(x, y_alt, np.ones_like(x, dtype=bool), order=0, g=2.0)
    expected_sigma = np.sqrt(poisson_variance_floor(fit_alt["background"], 2.0))
    np.testing.assert_allclose(
        fit_alt["residuals"],
        (y_alt - fit_alt["background"]) / expected_sigma,
    )


def test_detect_and_fit_peaks_preserves_narrow_5sigma_peak_with_background_noise_floor() -> None:
    """Guard against switching background.py:783 from first_background to y."""
    dx = 0.02
    x = np.arange(10.0, 50.0, dx)
    bg = np.full_like(x, 10.0)
    gamma = 0.05
    y = bg + 25.0 * np.exp(-4.0 * math.log(2.0) * ((x - 30.0) / gamma) ** 2)
    fitted, det = detect_and_fit_peaks(
        x, y, bg, g=1.0, cfg=BackgroundConfig(), is_uniform=True
    )
    assert det["count"] >= 1
    assert len(fitted) == 1
    assert fitted[0]["center"] == pytest.approx(30.0, abs=0.02)