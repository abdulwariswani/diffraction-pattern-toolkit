"""Canonical crystallographic constants, tube wavelengths, and counting-noise floor."""

from __future__ import annotations

from typing import Any

import numpy as np

# NIST SRM 660c certified lattice parameter: a = 0.4156826 +/- 0.000008 nm at 22.5 C.
LAB6_SRM_660C_A_ANGSTROM: float = 4.156826

# NIST SRM 640f certified lattice parameter: a = 0.5431144 nm.
SI_SRM_640F_A_ANGSTROM: float = 5.431144

# Characteristic X-ray wavelengths in Angstrom: (Kalpha1, Kalpha2, Kbeta1).
TUBE_WAVELENGTHS_ANGSTROM: dict[str, tuple[float, float, float]] = {
    "cu": (1.540593, 1.544427, 1.392246),
    "co": (1.78897, 1.79285, 1.62079),
    "fe": (1.93604, 1.93998, 1.75661),
    "cr": (2.28970, 2.29361, 2.08487),
    "mo": (0.70930, 0.71359, 0.63229),
}

CU_KALPHA1_WAVELENGTH_ANGSTROM: float = TUBE_WAVELENGTHS_ANGSTROM["cu"][0]
CU_KALPHA2_WAVELENGTH_ANGSTROM: float = TUBE_WAVELENGTHS_ANGSTROM["cu"][1]
CU_KBETA1_WAVELENGTH_ANGSTROM: float = TUBE_WAVELENGTHS_ANGSTROM["cu"][2]

CU_KALPHA_RATIO: float = CU_KALPHA2_WAVELENGTH_ANGSTROM / CU_KALPHA1_WAVELENGTH_ANGSTROM
DEFAULT_KALPHA2_INTENSITY_RATIO: float = 0.5


def poisson_variance_floor(counts: Any, g: float) -> np.ndarray:
    """Shared counting-noise variance floor: max(g * max(counts, 1.0), 1.0)."""
    return np.maximum(
        float(g) * np.maximum(np.asarray(counts, dtype=np.float64), 1.0),
        1.0,
    )
