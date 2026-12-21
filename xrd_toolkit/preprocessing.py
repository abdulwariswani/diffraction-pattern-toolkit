"""Separated preprocessing layer: optional ROI truncation and confirmed unit conversion."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from .config import PreprocessingConfig, Provenance
from .ingestion import ScanData, _normalize_intensity_units

_CONFIRMED_PROVENANCES: frozenset[Provenance] = frozenset(
    {
        Provenance.PARSED_HEADER,
        Provenance.USER_CONFIGURED,
        Provenance.USER_ASSUMED,
    }
)


@dataclass(frozen=True)
class PreprocessedScan:
    """Derived sample arrays ready for downstream Modules 1–6."""

    x_smp: np.ndarray
    y_smp: np.ndarray
    intensity_units: str
    roi_applied: bool
    roi_deg: Optional[Tuple[float, float]]
    unit_conversion_applied: bool
    unit_conversion_note: str
    raw_sha256: str
    metadata: Optional[Mapping[str, Any]] = None
    provenance: Optional[Mapping[str, Any]] = None


def _is_field_confirmed(scan: ScanData, field_name: str) -> bool:
    entry = scan.provenance.get(field_name)
    if entry is None:
        return False
    return entry.provenance in _CONFIRMED_PROVENANCES


def apply_optional_roi_and_unit_conversion(
    scan: ScanData,
    config: Optional[PreprocessingConfig] = None,
    *,
    sample_roi_deg: Optional[Tuple[float, float]] = None,
    target_intensity_units: Optional[str] = None,
) -> PreprocessedScan:
    """
    Apply optional angular ROI truncation and confirmed intensity unit scaling.

    Never mutates ``scan.raw_x`` or ``scan.raw_y``; returns new derived arrays
    ``(x_smp, y_smp)`` carrying ``scan.raw_sha256`` for downstream exit verification.

    Unit conversion only runs when both ``time_per_step_s`` (finite, > 0) and
    ``intensity_units`` (``"cps"`` or ``"counts"``) are confirmed in provenance.
    Converting ``"cps"`` to ``"counts"`` produces **total counts** (not
    background-subtracted net counts). ``"net_counts"`` is intentionally not
    converted back to ``"cps"`` without an explicit background model.
    """
    cfg = config if config is not None else PreprocessingConfig()
    eff_roi = sample_roi_deg if sample_roi_deg is not None else cfg.sample_roi_deg
    eff_target = (
        target_intensity_units
        if target_intensity_units is not None
        else cfg.target_intensity_units
    )

    # Always work on copies so immutable raw arrays stay untouched.
    x_smp = np.array(scan.raw_x, dtype=np.float64, copy=True)
    y_smp = np.array(scan.raw_y, dtype=np.float64, copy=True)

    # 1. Optional angular Region-of-Interest (ROI) truncation.
    roi_applied = False
    applied_roi: Optional[Tuple[float, float]] = None
    if eff_roi is not None:
        if len(eff_roi) != 2:
            raise ValueError(
                "sample_roi_deg must be a 2-tuple (min_deg, max_deg)."
            )
        lo, hi = float(eff_roi[0]), float(eff_roi[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or not (hi > lo):
            raise ValueError(
                f"sample_roi_deg requires finite max_deg > min_deg; got ({lo}, {hi})."
            )
        mask = (x_smp >= lo) & (x_smp <= hi)
        if not np.any(mask):
            raise ValueError(
                f"ROI [{lo}, {hi}] deg contains no data points within scan range "
                f"[{float(x_smp.min())}, {float(x_smp.max())}] deg."
            )
        if int(np.count_nonzero(mask)) < 2:
            raise ValueError(
                f"ROI [{lo}, {hi}] deg leaves fewer than 2 data points "
                f"({int(np.count_nonzero(mask))} found)."
            )
        x_smp = np.ascontiguousarray(x_smp[mask], dtype=np.float64)
        y_smp = np.ascontiguousarray(y_smp[mask], dtype=np.float64)
        roi_applied = True
        applied_roi = (lo, hi)

    # 2. Optional intensity unit conversion (only when metadata is confirmed).
    raw_units = scan.metadata.get("intensity_units", "unknown")
    current_units = (
        _normalize_intensity_units(raw_units) if raw_units not in (None, "unknown") else "unknown"
    )
    time_per_step = scan.metadata.get("time_per_step_s")

    unit_conversion_applied = False
    unit_conversion_note = "no conversion requested"

    if eff_target is not None:
        target_norm = _normalize_intensity_units(eff_target)
        units_confirmed = _is_field_confirmed(scan, "intensity_units") and current_units in {
            "cps",
            "counts",
        }
        time_confirmed = (
            _is_field_confirmed(scan, "time_per_step_s")
            and isinstance(time_per_step, (int, float))
            and math.isfinite(float(time_per_step))
            and float(time_per_step) > 0.0
        )

        if target_norm not in {"cps", "counts"}:
            raise ValueError(
                f"Unsupported target_intensity_units {eff_target!r}; "
                "supported targets are 'counts' and 'cps'."
            )

        if not units_confirmed or not time_confirmed:
            missing: list[str] = []
            if not units_confirmed:
                missing.append("intensity_units")
            if not time_confirmed:
                missing.append("time_per_step_s")
            unit_conversion_note = (
                "skipped: unconfirmed or missing metadata ("
                + ", ".join(missing)
                + ")"
            )
        elif current_units == target_norm:
            unit_conversion_note = f"no-op: already in '{target_norm}'"
        elif current_units == "cps" and target_norm == "counts":
            y_smp = y_smp * float(time_per_step)
            current_units = "counts"
            unit_conversion_applied = True
            units_prov = scan.provenance["intensity_units"].provenance.value
            time_prov = scan.provenance["time_per_step_s"].provenance.value
            unit_conversion_note = (
                f"converted cps -> total counts using time_per_step_s={float(time_per_step)} "
                f"(provenance: intensity_units={units_prov}, time_per_step_s={time_prov})"
            )
        elif current_units == "counts" and target_norm == "cps":
            y_smp = y_smp / float(time_per_step)
            current_units = "cps"
            unit_conversion_applied = True
            units_prov = scan.provenance["intensity_units"].provenance.value
            time_prov = scan.provenance["time_per_step_s"].provenance.value
            unit_conversion_note = (
                f"converted total counts -> cps using time_per_step_s={float(time_per_step)} "
                f"(provenance: intensity_units={units_prov}, time_per_step_s={time_prov})"
            )

    return PreprocessedScan(
        x_smp=x_smp,
        y_smp=y_smp,
        intensity_units=current_units,
        roi_applied=roi_applied,
        roi_deg=applied_roi,
        unit_conversion_applied=unit_conversion_applied,
        unit_conversion_note=unit_conversion_note,
        raw_sha256=scan.raw_sha256,
        metadata=scan.metadata,
        provenance=scan.provenance,
    )
