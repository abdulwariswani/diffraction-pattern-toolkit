"""Canonical crystallographic constants, tube wavelengths, and counting-noise floor."""

from __future__ import annotations

import math
import re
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

_RADIATION_TUBE_RE = re.compile(
    r"(copper|cobalt|molybdenum|chromium|iron|silver|cu|co|mo|cr|fe|ag)(?=$|[^a-z]|k)"
)
_K_BETA_RE = re.compile(r"k\s*[-_]?\s*(?:beta|β|b)(?![a-z])")
_K_ALPHA2_RE = re.compile(r"k\s*[-_]?\s*(?:alpha\s*|α\s*|a\s*)2(?![0-9])")
_K_ALPHA1_RE = re.compile(r"k\s*[-_]?\s*(?:alpha\s*|α\s*|a\s*)1(?![0-9])")
_K_ALPHA2_REMOVED_RE = re.compile(
    rf"{_K_ALPHA2_RE.pattern}\s+(?:(?:is|was|has\s+been)\s+)?"
    r"(?:already\s+)?(?:stripped|removed)\b",
    re.IGNORECASE,
)
_RADIATION_NAME_TO_SYMBOL: dict[str, str] = {
    "copper": "cu",
    "cobalt": "co",
    "molybdenum": "mo",
    "chromium": "cr",
    "iron": "fe",
    "silver": "ag",
}


def radiation_indicates_kalpha2_removal(label: str) -> bool:
    """Recognize an affirmative removal statement directly following K-alpha2."""
    return _K_ALPHA2_REMOVED_RE.search(label) is not None


def radiation_matches_tube(radiation: Any, tube: str) -> bool:
    """Return whether the radiation label permits K-alpha defaults for the tube."""
    text = str(radiation or "").strip().lower()
    if text in {"", "unknown", "none"}:
        return True
    if _K_BETA_RE.search(text):
        return False
    # Reject only a lone K-alpha2 line; doublet labels and "K-alpha2 stripped" are valid.
    if _K_ALPHA2_RE.search(text) and not (
        _K_ALPHA1_RE.search(text) or radiation_indicates_kalpha2_removal(text)
    ):
        return False
    match = _RADIATION_TUBE_RE.match(text)
    if match is None:
        return False
    token = match.group(1)
    return _RADIATION_NAME_TO_SYMBOL.get(token, token) == tube.strip().lower()


def resolve_intensity_floor(counts: Any, g: float) -> float:
    """Resolve the intensity scale corresponding to ~1 effective count.

    Preserves 1.0 for raw-count or upscaled data (``g >= 1.0``), and scales
    down with ``g`` for normalized/rescaled intensities (``g < 1.0``) so
    variance floors do not clamp sub-unit signals to 1.0. Because
    :func:`poisson_variance_floor` applies ``max(g * max(counts, f), f**2)``,
    the resulting variance floor is ``f**2`` (exact ``c**2`` when ``g_raw=1``,
    and bounded below by ``1e-30`` on non-zero data or ``1e-12`` on all-zero
    arrays to prevent zero-division).
    """
    arr = np.asarray(counts, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    y_max = float(np.max(finite)) if finite.size else 0.0
    g_val = float(g)
    g_pos = max(g_val, 0.0) if math.isfinite(g_val) else 0.0
    if not math.isfinite(y_max) or y_max <= 0.0:
        return min(1.0, max(g_pos, 1e-12))
    return min(1.0, max(g_pos, 1e-12 * y_max, 1e-30))


def poisson_variance_floor(
    counts: Any, g: float, *, floor: float = 1.0
) -> np.ndarray:
    """Shared counting-noise variance floor: max(g * max(counts, floor), floor**2)."""
    f = float(floor)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError("floor must be finite and positive.")
    return np.maximum(
        float(g) * np.maximum(np.asarray(counts, dtype=np.float64), f),
        f * f,
    )
