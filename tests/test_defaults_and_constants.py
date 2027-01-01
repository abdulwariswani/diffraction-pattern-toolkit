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


def test_project_config_preserves_positional_goniometer_radius() -> None:
    cfg = ProjectConfig("cu", 1.540593, 1.544427, 1.540593, "2", "auto", False, 185.0)

    assert cfg.goniometer_radius_mm == 185.0
    assert cfg.kbeta_wavelength_A is None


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


def test_v1_config_json_migrates_legacy_defaults_on_load(tmp_path) -> None:
    """Real v1 config.json saved with old (8, 30, 0.05) defaults must upgrade on load."""
    import json
    from xrd_toolkit import CalibrationConfig, GeometryConfig, StandardSpec, ToolkitConfig, calibrate_instrument
    from xrd_toolkit.constants import LAB6_SRM_660C_A_ANGSTROM
    from xrd_toolkit.project import PROJECT_SCHEMA_VERSION, load_project, save_project

    standard = tmp_path / "std.xy"
    standard.write_text("standard\n", encoding="utf-8")

    # Minimal valid CalibrationResult
    spec = StandardSpec(
        name="LaB6_SRM_660c",
        reference_two_theta_deg=(21.358, 30.386),
        hkl_labels=("100", "110"),
        wavelength_angstrom=_TUBE_WAVELENGTHS["cu"][0],
    )
    from types import SimpleNamespace
    fit = SimpleNamespace(
        peaks=(
            SimpleNamespace(two_theta_deg=21.36, sigma_two_theta=0.001, fwhm_deg=0.1, sigma_fwhm=0.001),
            SimpleNamespace(two_theta_deg=30.39, sigma_two_theta=0.001, fwhm_deg=0.1, sigma_fwhm=0.001),
        ),
        sigma_validated=True,
    )
    cal = calibrate_instrument(
        fit,
        ToolkitConfig(
            geometry=GeometryConfig(wavelength_angstrom=_TUBE_WAVELENGTHS["cu"][0]),
            calibration=CalibrationConfig(standard_path=str(standard), standard_spec=spec),
        ),
    )

    proj_dir = tmp_path / "legacy_proj"
    old_cfg = ProjectConfig(
        tube="cu",
        lambda_kalpha1_A=_TUBE_WAVELENGTHS["cu"][0],
        lambda_kalpha2_A=_TUBE_WAVELENGTHS["cu"][1],
        default_wavelength_A=_TUBE_WAVELENGTHS["cu"][0],
        project_schema_version="1",
        snip_bias_trials=8,
        n_sim=30,
        false_alarm_rate=0.05,
    )
    save_project(
        proj_dir,
        config=old_cfg,
        calibration=cal,
        standard_path=standard,
        standard_a_angstrom=LAB6_SRM_660C_A_ANGSTROM,
    )

    loaded_cfg, _ = load_project(proj_dir)
    tk = loaded_cfg.to_toolkit_config()
    assert tk.background.snip_bias_trials == 40
    assert tk.detection.n_sim == 500
    assert tk.detection.false_alarm_rate == 0.01

    # Customized v1 settings must NOT be overwritten
    custom_proj = tmp_path / "custom_v1_proj"
    custom_cfg = ProjectConfig(
        tube="cu",
        lambda_kalpha1_A=_TUBE_WAVELENGTHS["cu"][0],
        lambda_kalpha2_A=_TUBE_WAVELENGTHS["cu"][1],
        default_wavelength_A=_TUBE_WAVELENGTHS["cu"][0],
        project_schema_version="1",
        snip_bias_trials=8,
        n_sim=100,
        false_alarm_rate=0.05,
    )
    save_project(
        custom_proj,
        config=custom_cfg,
        calibration=cal,
        standard_path=standard,
        standard_a_angstrom=LAB6_SRM_660C_A_ANGSTROM,
    )
    loaded_custom, _ = load_project(custom_proj)
    assert loaded_custom.n_sim == 100

    # New projects write schema_version == "2"
    fresh = ProjectConfig(
        tube="cu",
        lambda_kalpha1_A=_TUBE_WAVELENGTHS["cu"][0],
        lambda_kalpha2_A=_TUBE_WAVELENGTHS["cu"][1],
        default_wavelength_A=_TUBE_WAVELENGTHS["cu"][0],
    )
    assert fresh.project_schema_version == PROJECT_SCHEMA_VERSION == "2"
    assert json.loads((proj_dir / "config.json").read_text(encoding="utf-8"))["schema_version"] == "1"



def test_scaled_intensity_pipeline_preserves_stage3_stage4_and_cps_conversion(tmp_path) -> None:
    """Bug 13: Scaled data preserves Stage 3-5 detection, and cps+time converts cleanly."""
    from xrd_toolkit import (
        DetectionConfig,
        PreprocessingConfig,
        RadiationConfig,
        apply_optional_roi_and_unit_conversion,
        compute_background,
        detect_peaks,
        fit_profile_groups,
        ingest_scan,
        strip_kalpha2,
    )

    rng = np.random.default_rng(42)
    x = np.arange(20.0, 80.0 + 1e-9, 0.02)
    bg = 120.0 + 30.0 * ((2.0 * x - 100.0) / 60.0)
    peaks = np.zeros_like(x)
    for c_p, h, gm in ((30.0, 800.0, 0.25), (45.0, 1500.0, 0.28), (62.0, 600.0, 0.30)):
        z = (x - c_p) / gm
        peaks += h * (0.5 / (1.0 + 4.0 * z * z) + 0.5 * np.exp(-4.0 * math.log(2.0) * z * z))
    y_counts = rng.poisson(bg + peaks).astype(float)
    y_norm = y_counts / float(np.max(y_counts))

    bg_c = compute_background(x, y_counts, config=BackgroundConfig(snip_bias_trials=4))
    bg_n = compute_background(x, y_norm, config=BackgroundConfig(snip_bias_trials=4))

    nv_c = stage2_net_variance(y_counts, bg_c)
    nv_n = stage2_net_variance(y_norm, bg_n)
    st_c = strip_kalpha2(x, bg_c.net, nv_c, config=RadiationConfig(kalpha2_mode="off"))
    st_n = strip_kalpha2(x, bg_n.net, nv_n, config=RadiationConfig(kalpha2_mode="off"))
    det_c = detect_peaks(x, st_c.I1, st_c.V1, st_c.valid, bg_c, config=DetectionConfig(snr_threshold=5.0))
    det_n = detect_peaks(x, st_n.I1, st_n.V1, st_n.valid, bg_n, config=DetectionConfig(snr_threshold=5.0))

    assert bg_n.q2["passed"] is True
    assert det_n.n_peaks == det_c.n_peaks and det_n.n_peaks >= 3
    fit_n = fit_profile_groups(x, st_n.I1, st_n.V1, st_n.valid, det_n.candidates, bg_n, st_n)
    assert len(fit_n.peaks) == det_n.n_peaks

    # Confirmed cps + time_per_step converts back to counts cleanly before Stage 2.
    cps_path = tmp_path / "cps_scan.xy"
    lines = ["# Intensity units: cps", "# Time per step: 0.5 s"] + [
        f"{xi:.4f}\t{yi / 0.5:.17g}" for xi, yi in zip(x, y_counts)
    ]
    cps_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    scan = ingest_scan(cps_path)
    prep = apply_optional_roi_and_unit_conversion(
        scan, PreprocessingConfig(target_intensity_units="counts")
    )
    assert prep.unit_conversion_applied is True
    np.testing.assert_allclose(prep.y_smp, y_counts, rtol=1e-12)


def test_project_config_kbeta_wavelength_parity_and_edge_tubes() -> None:
    """Bug 18: ProjectConfig resolves tube Kbeta wavelength while ToolkitConfig stays neutral."""
    cu_ka1, cu_ka2, cu_kb1 = _TUBE_WAVELENGTHS["cu"]
    lib_cfg = ToolkitConfig()
    assert lib_cfg.background.kbeta_wavelength_A is None

    proj_cfg = ProjectConfig(
        tube="cu",
        lambda_kalpha1_A=cu_ka1,
        lambda_kalpha2_A=cu_ka2,
        default_wavelength_A=cu_ka1,
        kbeta_filtered=False,
    )
    tk_proj = proj_cfg.to_toolkit_config()
    assert tk_proj.background.kbeta_filtered is False
    assert tk_proj.background.lambda_primary_A == pytest.approx(cu_ka1)
    assert tk_proj.background.kbeta_wavelength_A == pytest.approx(cu_kb1)

    none_tube_cfg = ProjectConfig(
        tube=None,  # type: ignore[arg-type]
        lambda_kalpha1_A=cu_ka1,
        lambda_kalpha2_A=cu_ka2,
        default_wavelength_A=cu_ka1,
    ).to_toolkit_config()
    assert none_tube_cfg.background.kbeta_wavelength_A is None

    unknown_tube_cfg = ProjectConfig(
        tube="ag",
        lambda_kalpha1_A=0.5594,
        lambda_kalpha2_A=0.5638,
        default_wavelength_A=0.5594,
    ).to_toolkit_config()
    assert unknown_tube_cfg.background.kbeta_wavelength_A is None