from __future__ import annotations

import numpy as np
import pytest

from xrd_toolkit import (
    GateRegistry,
    RadiationConfig,
    inverse_kalpha1_angle_deg,
    strip_kalpha2,
)


def _arrays(x_min: float = 50.0, x_max: float = 90.0, step: float = 0.01):
    x = np.arange(x_min, x_max + step / 2.0, step)
    net = 100.0 + 500.0 * np.exp(-0.5 * ((x - 65.0) / 0.2) ** 2)
    var = np.maximum(net, 1.0)
    return x, net, var


def test_inverse_kalpha1_mapping_is_below_observed_kalpha2_angle() -> None:
    x = np.array([30.0, 45.0, 60.0, 90.0])
    source = inverse_kalpha1_angle_deg(x)
    assert np.all(source < x)
    assert np.all(np.diff(source) > 0)


def test_auto_mode_skips_unknown_metadata_and_records_not_applicable() -> None:
    x, net, var = _arrays()
    registry = GateRegistry(verbose=False)

    result = strip_kalpha2(
        x, net, var, config=RadiationConfig(), metadata={}, registry=registry, default_tube=None
    )

    assert result.applied is False
    assert result.kalpha2_mode_used == "auto_skipped"
    np.testing.assert_array_equal(result.I1, net)
    np.testing.assert_array_equal(result.V1, var)
    assert result.strip_valid.all()
    assert registry.records[-1].status == "NOT_APPLICABLE"


@pytest.mark.parametrize(
    "metadata",
    [
        {"kalpha2_status": "monochromatic"},
        {"kalpha2_status": "already_stripped"},
        {"kalpha2_present": False},
        {"kalpha2_stripped": True},
    ],
)
def test_auto_mode_skips_explicitly_absent_kalpha2(metadata) -> None:
    x, net, var = _arrays()
    result = strip_kalpha2(
        x, net, var, config=RadiationConfig(), metadata=metadata
    )
    assert result.applied is False
    assert result.warnings == ("KALPHA2_ABSENT_OR_ALREADY_STRIPPED",)


def test_auto_mode_runs_when_metadata_identifies_doublet_wavelengths() -> None:
    x, net, var = _arrays()
    result = strip_kalpha2(
        x,
        net,
        var,
        config=RadiationConfig(),
        metadata={
            "k_alpha1_angstrom": 1.54056,
            "k_alpha2_angstrom": 1.54439,
        },
    )
    assert result.applied is True
    assert result.kalpha2_mode_used == "rachinger_4pt"
    assert result.valid.any()
    assert np.all(result.V1 >= 0.0)
    assert result.stripping_correlation_unmodeled is True
    assert "NON_INTEGER_KALPHA2_V1_APPROX" in result.warnings


def test_auto_mode_runs_when_metadata_explicitly_marks_kalpha2_present() -> None:
    x, net, var = _arrays()
    result = strip_kalpha2(
        x,
        net,
        var,
        config=RadiationConfig(),
        metadata={"kalpha2_present": "yes"},
    )
    assert result.applied is True


def test_explicit_strip_mode_preserves_read_only_inputs() -> None:
    x, net, var = _arrays()
    x.setflags(write=False)
    net.setflags(write=False)
    var.setflags(write=False)
    original = (x.copy(), net.copy(), var.copy())

    result = strip_kalpha2(
        x, net, var, config=RadiationConfig(kalpha2_mode="strip")
    )

    assert result.applied is True
    np.testing.assert_array_equal(x, original[0])
    np.testing.assert_array_equal(net, original[1])
    np.testing.assert_array_equal(var, original[2])


def test_nonuniform_grid_is_skipped_and_recorded_as_not_applicable() -> None:
    x, net, var = _arrays()
    x[1000:] += 0.01
    registry = GateRegistry(verbose=False)

    result = strip_kalpha2(
        x,
        net,
        var,
        config=RadiationConfig(kalpha2_mode="strip"),
        registry=registry,
    )

    assert result.applied is False
    assert result.warnings == ("KALPHA2_SKIPPED_NON_UNIFORM_STEP",)
    assert registry.records[-1].status == "NOT_APPLICABLE"


def test_coarse_step_is_skipped_without_raising() -> None:
    x, net, var = _arrays(50.0, 90.0, 1.0)
    result = strip_kalpha2(
        x, net, var, config=RadiationConfig(kalpha2_mode="strip")
    )
    assert result.applied is False
    assert "KALPHA2_SKIPPED_COARSE_STEP" in result.warnings


def test_explicit_doublet_mode_is_reserved() -> None:
    x, net, var = _arrays()
    with pytest.raises(NotImplementedError, match="explicit_doublet"):
        strip_kalpha2(
            x,
            net,
            var,
            config=RadiationConfig(kalpha2_mode="explicit_doublet"),
        )


def test_radiation_config_validates_mode_and_wavelength_pair() -> None:
    with pytest.raises(ValueError, match="kalpha2_mode"):
        RadiationConfig(kalpha2_mode="sometimes")
    with pytest.raises(ValueError, match="provided together"):
        RadiationConfig(lambda_kalpha1=1.54056)


@pytest.mark.parametrize("label", ["Cu", "CuKa", "Cu-Ka", "Cu_Ka", "CuKα", "Copper"])
def test_auto_mode_strips_all_cu_radiation_spellings(label: str) -> None:
    x, net, var = _arrays()
    result = strip_kalpha2(
        x, net, var, config=RadiationConfig(), metadata={"radiation": label}
    )
    assert result.applied is True
    assert "KALPHA2_ASSUMED_CU_DOUBLET" in result.warnings


@pytest.mark.parametrize("label", ["Co", "Cobalt", "Mo", "Molybdenum", "Cr", "Fe", "Ag", "Synchrotron"])
def test_auto_mode_never_strips_non_cu_radiation_with_cu_ratio(label: str) -> None:
    x, net, var = _arrays()
    result = strip_kalpha2(
        x, net, var, config=RadiationConfig(), metadata={"radiation": label}
    )
    assert result.applied is False
    assert result.warnings == ("KALPHA2_STATUS_UNKNOWN",)


def test_auto_mode_does_not_infer_doublet_from_lone_legacy_kalpha2_wavelength() -> None:
    x, net, var = _arrays()
    result = strip_kalpha2(
        x, net, var, config=RadiationConfig(), metadata={"lambda_kalpha2": 1.79285}
    )
    assert result.warnings == ("KALPHA2_STATUS_UNKNOWN",)
    np.testing.assert_array_equal(result.I1, net)


@pytest.mark.parametrize(
    "label",
    [
        "Cu Kα2 stripped",
        "Cu Ka2 stripped",
        "Cu K alpha 2 stripped",
        "Cu Kα2 removed",
        "Cu Kα2 stripped already",
        "Cu Kα2 was already removed",
    ],
)
def test_auto_mode_skips_radiation_labels_declaring_kalpha2_stripped(label: str) -> None:
    x, net, var = _arrays()
    result = strip_kalpha2(
        x, net, var, config=RadiationConfig(), metadata={"radiation": label}
    )
    assert result.applied is False
    assert result.warnings == ("KALPHA2_ABSENT_OR_ALREADY_STRIPPED",)
    np.testing.assert_array_equal(result.I1, net)


@pytest.mark.parametrize(
    "label",
    [
        "Cu Kα2 unstripped",
        "Cu Ka1+Ka2, background removed",
        "Cu Ka1+Ka2, background already stripped",
        "Cu Ka2 non-stripped",
        "Cu Ka2 not stripped",
        "Cu Ka2 not   stripped",
        "Cu Ka2 was not already stripped",
    ],
)
def test_auto_mode_does_not_skip_without_kalpha2_removal(label: str) -> None:
    x, net, var = _arrays()
    result = strip_kalpha2(
        x,
        net,
        var,
        config=RadiationConfig(),
        metadata={
            "radiation": label,
            "kalpha2_present": True,
            "k_alpha1_angstrom": 1.54056,
            "k_alpha2_angstrom": 1.54439,
        },
    )
    assert result.applied is True
    assert result.warnings != ("KALPHA2_ABSENT_OR_ALREADY_STRIPPED",)
