"""Stage 3: Cu K-alpha-2 stripping with the recursive Rachinger correction.
 
Inputs are background-subtracted Stage 2 intensities and their variances.
The primary output uses recursive 4-point Lagrange interpolation. Literal
observed-data subtraction and recursive linear interpolation are returned as
labelled comparisons, as specified in the Stage 3 blueprint.
"""
 
from __future__ import annotations
 
from dataclasses import dataclass
import re
from typing import Any, Optional, Sequence
 
import numpy as np
from scipy.optimize import curve_fit

from .config import GateRegistry, RadiationConfig
from .constants import (
    CU_KALPHA_RATIO,
    CU_KBETA1_WAVELENGTH_ANGSTROM,
    DEFAULT_KALPHA2_INTENSITY_RATIO,
    LAB6_SRM_660C_A_ANGSTROM,
    TUBE_WAVELENGTHS_ANGSTROM,
    poisson_variance_floor,
    radiation_matches_tube,
)

R_KA = CU_KALPHA_RATIO
RHO_KA = DEFAULT_KALPHA2_INTENSITY_RATIO
LAMBDA_KBETA1 = CU_KBETA1_WAVELENGTH_ANGSTROM
A_LAB6 = LAB6_SRM_660C_A_ANGSTROM

# Matches line-specific K-alpha2 tokens ("kα2", "ka2", "k alpha 2", "k-alpha2")
# and stripped/removed wording, so labels like "Cu Kα2 stripped" count as
# explicit absence while "unstripped" does not (word boundary required).
_KA2_LINE_RE = re.compile(r"k\s*[-_]?\s*(?:alpha\s*|α\s*|a\s*)2(?![0-9])")
_STRIPPED_WORD_RE = re.compile(r"(?<!not )\b(?:stripped|removed)\b")
 
 
@dataclass
class StripResult:
    I1: np.ndarray
    V1: np.ndarray
    valid: np.ndarray
    I1_literal: np.ndarray
    V1_literal: np.ndarray
    I1_linear: np.ndarray
    V1_linear: np.ndarray
    applied: bool
    kalpha2_mode_used: str
    shift_is_integer: bool
    stripping_correlation_unmodeled: bool
    residual_kalpha2_score: Optional[float]
    warnings: tuple[str, ...]
    x_first_usable: float
    first_strippable_angle: float
    gate_records: tuple[dict[str, Any], ...] = ()
    rho_used: float = RHO_KA
    wavelength_ratio_used: float = R_KA

    @property
    def strip_valid(self) -> np.ndarray:
        """Compatibility alias used by the Stage 3 handoff description."""
        return self.valid
 
 
def doublet_separation_deg(two_theta_deg: float | np.ndarray,
                           r: float = R_KA) -> float | np.ndarray:
    """Exact K-alpha doublet separation Δ(2θ), in degrees."""
    x = np.asarray(two_theta_deg, dtype=float)
    theta = np.deg2rad(x / 2.0)
    arg = r * np.sin(theta)
    if np.any(np.abs(arg) > 1.0):
        raise ValueError("Angle is outside the real inverse-Bragg domain.")
    value = np.rad2deg(2.0 * (np.arcsin(arg) - theta))
    return float(value) if value.ndim == 0 else value
 
 
def inverse_kalpha1_angle_deg(two_theta_deg: float | np.ndarray,
                              r: float = R_KA) -> float | np.ndarray:
    """Map an observed K-alpha-2 angle to its exact K-alpha-1 source angle."""
    x = np.asarray(two_theta_deg, dtype=float)
    theta = np.deg2rad(x / 2.0)
    arg = np.sin(theta) / r
    if np.any(np.abs(arg) > 1.0):
        raise ValueError("Angle is outside the real inverse-Bragg domain.")
    value = np.rad2deg(2.0 * np.arcsin(arg))
    return float(value) if value.ndim == 0 else value
 
 
def _validate_inputs(x: np.ndarray, y: np.ndarray, var: np.ndarray) -> None:
    if x.ndim != 1 or y.ndim != 1 or var.ndim != 1:
        raise ValueError("x, net, and variance must be one-dimensional arrays.")
    if not (len(x) == len(y) == len(var)) or len(x) < 5:
        raise ValueError("x, net, and variance must have equal length (at least 5).")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(var))):
        raise ValueError("Inputs must contain only finite values.")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x must be strictly increasing.")
    if np.any(var < 0):
        raise ValueError("Variance must be nonnegative.")
 
 
def _lagrange4(xq: float, x: np.ndarray) -> tuple[int, np.ndarray]:
    """Four-point stencil j-1..j+2 around xq on a strictly increasing grid."""
    j = int(np.searchsorted(x, xq, side="right") - 1)
    j = max(1, min(j, len(x) - 3))
    start = j - 1
    nodes = x[start:start + 4]
    weights = np.ones(4, dtype=float)
    for k in range(4):
        for m in range(4):
            if m != k:
                weights[k] *= (xq - nodes[m]) / (nodes[k] - nodes[m])
    return start, weights
 
 
def _linear2(xq: float, x: np.ndarray) -> tuple[int, np.ndarray]:
    j = int(np.searchsorted(x, xq, side="right") - 1)
    j = max(0, min(j, len(x) - 2))
    t = (xq - x[j]) / (x[j + 1] - x[j])
    return j, np.array([1.0 - t, t])
 
 
_UNSET_TUBE: Any = object()


def strip_kalpha2(
    x: Sequence[float],
    net: Sequence[float],
    var: Sequence[float],
    rho: Optional[float] = None,
    r: Optional[float] = None,
    x_first_usable: Optional[float] = None,
    *,
    config: Optional[RadiationConfig] = None,
    metadata: Optional[dict[str, Any]] = None,
    registry: Optional[GateRegistry] = None,
    default_tube: Any = _UNSET_TUBE,
    primary_wavelength: Optional[float] = None,
    wavelength_source: Optional[str] = None,
) -> StripResult:
    """Strip K-alpha-2 recursively in ascending 2θ order.
 
    ``x_first_usable`` is the lowest source angle supported by the 4-point
    interpolation stencil. Outputs whose inverse-mapped source lies below it
    remain unchanged and are marked invalid. Variance propagation follows the
    blueprint and omits covariance between neighboring stripped points.
    Raises ValueError if the scan step is too coarse for the recursion.

    ``wavelength_source`` is the source returned by the geometry resolver.
    A primary wavelength supplied without a source is treated as explicit.
    """
    x, net, var = (np.array(a, dtype=float, copy=True) for a in (x, net, var))
    _validate_inputs(x, net, var)
    # A direct legacy call retains the original always-strip behavior. New pipeline
    # callers pass RadiationConfig, whose default auto mode is metadata guarded.
    intensity_ratio, ratio, cfg = _resolve_strip_params(rho, r, config, metadata)
    active_registry = registry if registry is not None else GateRegistry(verbose=False)
    meta = metadata or {}

    mode = cfg.kalpha2_mode
    if mode == "explicit_doublet":
        raise NotImplementedError(
            "explicit_doublet fitting is reserved for a future release."
        )

    status_value = meta.get("kalpha2_status") or "unknown"
    status = str(status_value).strip().lower().replace(" ", "_")
    absent_statuses = {"monochromatic", "stripped", "already_stripped", "absent", "none", "off"}
    present_statuses = {"present", "doublet", "kalpha2_present", "unstripped"}
    radiation_description = str(meta.get("radiation", "")).strip().lower()
    present_flag = meta.get("kalpha2_present")
    stripped_flag = meta.get("kalpha2_stripped")
    mono_flag = meta.get("monochromatic")
    present_yes = present_flag is True or str(present_flag).strip().lower() in {
        "yes", "true", "on", "1"
    }
    present_no = present_flag is False or str(present_flag).strip().lower() in {
        "no", "false", "off", "0"
    }
    stripped_yes = stripped_flag is True or str(stripped_flag).strip().lower() in {
        "yes", "true", "on", "1"
    }
    mono_yes = mono_flag is True or str(mono_flag).strip().lower() in {
        "yes", "true", "on", "1"
    }
    explicit_absence = (
        status in absent_statuses
        or present_no
        or stripped_yes
        or mono_yes
        or "monochromatic" in radiation_description
        or "already stripped" in radiation_description
        or (
            _KA2_LINE_RE.search(radiation_description) is not None
            and _STRIPPED_WORD_RE.search(radiation_description) is not None
        )
    )
    explicit_presence = status in present_statuses or present_yes

    wavelength_ratio = _resolve_wavelength_ratio(cfg, meta)

    eff_default_tube = (
        default_tube
        if default_tube is not _UNSET_TUBE
        else (getattr(config, "default_tube", "cu") if config is not None else "cu")
    )
    if eff_default_tube is not None:
        eff_default_tube = str(eff_default_tube).strip().lower()
        if eff_default_tube not in TUBE_WAVELENGTHS_ANGSTROM:
            raise ValueError(
                f"default_tube must be one of {sorted(TUBE_WAVELENGTHS_ANGSTROM)} or None; "
                f"got {eff_default_tube!r}."
            )
    if primary_wavelength is not None and (
        not np.isfinite(float(primary_wavelength)) or float(primary_wavelength) <= 0.0
    ):
        raise ValueError("primary_wavelength must be finite and > 0 when provided.")

    if wavelength_source is None:
        wavelength_source = "none" if primary_wavelength is None else "explicit"

    skip_reason: Optional[str] = None
    mode_used = "rachinger_4pt"
    assumed_doublet_warning: Optional[str] = None
    if mode == "off":
        skip_reason, mode_used = "KALPHA2_DISABLED_BY_CONFIG", "off"
    elif mode == "auto":
        if explicit_absence:
            skip_reason, mode_used = "KALPHA2_ABSENT_OR_ALREADY_STRIPPED", "auto_skipped"
        elif not explicit_presence and wavelength_ratio is None:
            has_wavelength_metadata = any(
                meta.get(key) is not None
                for key in (
                    "wavelength_angstrom",
                    "k_alpha1_angstrom",
                    "k_alpha2_angstrom",
                    "lambda_kalpha1",
                    "lambda_kalpha2",
                )
            )
            if (
                eff_default_tube is not None
                and not has_wavelength_metadata
                and wavelength_source in {"none", f"assumed_{eff_default_tube}_default"}
                and radiation_matches_tube(meta.get("radiation"), eff_default_tube)
            ):
                tube_lam1, tube_lam2, _ = TUBE_WAVELENGTHS_ANGSTROM[eff_default_tube]
                wavelength_ratio = float(tube_lam2) / float(tube_lam1)
                if r is None:
                    ratio = wavelength_ratio
                assumed_doublet_warning = f"KALPHA2_ASSUMED_{eff_default_tube.upper()}_DOUBLET"
            else:
                skip_reason, mode_used = "KALPHA2_STATUS_UNKNOWN", "auto_skipped"

    if skip_reason is not None:
        active_registry.gate(
            "Q3_KALPHA2",
            "Kα₂ stripping applicability",
            mode_used,
            "explicit Kα₂ doublet and supported grid",
            None,
            skip_reason,
        )
        passthrough = net.copy()
        passthrough_var = var.copy()
        return StripResult(
            I1=passthrough,
            V1=passthrough_var,
            valid=np.ones(len(x), dtype=bool),
            I1_literal=passthrough.copy(),
            V1_literal=passthrough_var.copy(),
            I1_linear=passthrough.copy(),
            V1_linear=passthrough_var.copy(),
            applied=False,
            kalpha2_mode_used=mode_used,
            shift_is_integer=True,
            stripping_correlation_unmodeled=False,
            residual_kalpha2_score=None,
            warnings=(skip_reason,),
            x_first_usable=float(x[0]),
            first_strippable_angle=float("nan"),
            gate_records=tuple(active_registry.to_dicts()),
            rho_used=intensity_ratio,
            wavelength_ratio_used=ratio,
        )

    prep = _prepare_kalpha2_4pt_stencils(
        x,
        rho=rho,
        r=r if r is not None else wavelength_ratio,
        x_first_usable=x_first_usable,
        config=cfg,
        metadata=meta,
    )
    if not prep.applied:
        assert prep.skip_warning is not None
        active_registry.gate(
            "Q3_KALPHA2",
            "Kα₂ stripping applicability",
            "skipped",
            prep.skip_criterion,
            None,
            prep.skip_detail,
        )
        return _passthrough_result(
            x, net, var, prep.skip_warning, active_registry, mode_used=prep.skip_mode
        )

    rec, vrec = _apply_kalpha2_4pt_stencils(
        net,
        var,
        prep.intensity_ratio,
        prep.out_indices,
        prep.j4_arr,
        prep.w4_arr,
        prep.w4_sq_arr,
    )
    literal, vliteral = net.copy(), var.copy()
    linear, vlinear = net.copy(), var.copy()
    rho_sq = prep.intensity_ratio * prep.intensity_ratio
    for k in range(len(prep.out_indices)):
        i = int(prep.out_indices[k])
        j4 = int(prep.j4_arr[k])
        j2 = int(prep.j2_arr[k])
        literal[i] = net[i] - prep.intensity_ratio * float(np.dot(prep.w4_arr[k], net[j4 : j4 + 4]))
        vliteral[i] = var[i] + rho_sq * float(np.dot(prep.w4_sq_arr[k], var[j4 : j4 + 4]))
        linear[i] = net[i] - prep.intensity_ratio * float(np.dot(prep.w2_arr[k], linear[j2 : j2 + 2]))
        vlinear[i] = var[i] + rho_sq * float(np.dot(prep.w2_sq_arr[k], vlinear[j2 : j2 + 2]))

    first = float(x[np.flatnonzero(prep.valid)[0]]) if prep.valid.any() else float("nan")
    warnings_list: list[str] = []
    if not prep.shift_is_integer:
        warnings_list.append("NON_INTEGER_KALPHA2_V1_APPROX")
    if assumed_doublet_warning is not None:
        warnings_list.append(assumed_doublet_warning)
    warnings = tuple(warnings_list)
    active_registry.gate(
        "Q3_KALPHA2", "Kα₂ stripping applicability", mode_used,
        "uniform grid and resolvable Kα₁/Kα₂ shift", True,
        f"minimum shift={prep.min_shift_steps:.4g} steps; "
        f"integer_shift={prep.shift_is_integer}",
    )
    return StripResult(
        I1=rec,
        V1=vrec,
        valid=prep.valid,
        I1_literal=literal,
        V1_literal=vliteral,
        I1_linear=linear,
        V1_linear=vlinear,
        applied=True,
        kalpha2_mode_used=mode_used,
        shift_is_integer=prep.shift_is_integer,
        stripping_correlation_unmodeled=not prep.shift_is_integer,
        residual_kalpha2_score=None,
        warnings=warnings,
        x_first_usable=prep.cutoff,
        first_strippable_angle=first,
        gate_records=tuple(active_registry.to_dicts()),
        rho_used=prep.intensity_ratio,
        wavelength_ratio_used=prep.ratio,
    )


def _resolve_wavelength_ratio(
    cfg: RadiationConfig, meta: dict[str, Any]
) -> Optional[float]:
    """Kα₂/Kα₁ wavelength ratio from explicit config or metadata, if known."""
    meta_lambda1 = meta.get("k_alpha1_angstrom", meta.get("lambda_kalpha1"))
    meta_lambda2 = meta.get("k_alpha2_angstrom", meta.get("lambda_kalpha2"))
    if (meta_lambda1 is None) != (meta_lambda2 is None):
        meta_lambda1 = meta_lambda2 = None
    lambda1 = cfg.lambda_kalpha1 if cfg.lambda_kalpha1 is not None else meta_lambda1
    lambda2 = cfg.lambda_kalpha2 if cfg.lambda_kalpha2 is not None else meta_lambda2
    return (
        float(lambda2) / float(lambda1)
        if lambda1 is not None and lambda2 is not None
        else None
    )


def _resolve_strip_params(
    rho: Optional[float],
    r: Optional[float],
    config: Optional[RadiationConfig],
    metadata: Optional[dict[str, Any]],
) -> tuple[float, float, RadiationConfig]:
    cfg = config if config is not None else RadiationConfig(kalpha2_mode="strip")
    cfg.validate()
    meta = metadata or {}
    intensity_ratio = cfg.kalpha2_ratio if rho is None else float(rho)
    if intensity_ratio < 0 or not np.isfinite(intensity_ratio):
        raise ValueError("rho must be finite and nonnegative.")
    wavelength_ratio = _resolve_wavelength_ratio(cfg, meta)
    ratio = float(r) if r is not None else (wavelength_ratio or R_KA)
    return intensity_ratio, ratio, cfg


@dataclass(frozen=True)
class _PreparedKAlpha2Stencils:
    applied: bool
    intensity_ratio: float
    ratio: float
    cutoff: float
    valid: np.ndarray
    out_indices: np.ndarray
    j4_arr: np.ndarray
    w4_arr: np.ndarray
    w4_sq_arr: np.ndarray
    j2_arr: np.ndarray
    w2_arr: np.ndarray
    w2_sq_arr: np.ndarray
    shift_is_integer: bool
    min_shift_steps: float
    skip_warning: Optional[str] = None
    skip_mode: str = "rachinger_4pt"
    skip_criterion: str = ""
    skip_detail: str = ""


def _prepare_kalpha2_4pt_stencils(
    x: np.ndarray,
    *,
    rho: Optional[float] = None,
    r: Optional[float] = None,
    x_first_usable: Optional[float] = None,
    config: Optional[RadiationConfig] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> _PreparedKAlpha2Stencils:
    """Single source of truth for Kα₂ applicability checks and interpolation stencils."""
    intensity_ratio, ratio, cfg = _resolve_strip_params(rho, r, config, metadata)
    if ratio <= 1.0 or not np.isfinite(ratio):
        raise ValueError("Kα₂/Kα₁ wavelength ratio r must be finite and > 1.")
    cutoff = float(x[1] if x_first_usable is None else x_first_usable)
    if not np.isfinite(cutoff):
        raise ValueError("x_first_usable must be finite.")

    ones_valid = np.ones(len(x), dtype=bool)
    empty_i = np.empty(0, dtype=int)
    empty_w4 = np.empty((0, 4), dtype=float)
    empty_w2 = np.empty((0, 2), dtype=float)

    dxs = np.diff(x)
    dx = float(np.median(dxs))
    relative_step_deviation = float(np.max(np.abs(dxs - dx)) / dx)
    if relative_step_deviation > cfg.uniform_step_rtol:
        return _PreparedKAlpha2Stencils(
            applied=False,
            intensity_ratio=intensity_ratio,
            ratio=ratio,
            cutoff=cutoff,
            valid=ones_valid,
            out_indices=empty_i,
            j4_arr=empty_i,
            w4_arr=empty_w4,
            w4_sq_arr=empty_w4,
            j2_arr=empty_i,
            w2_arr=empty_w2,
            w2_sq_arr=empty_w2,
            shift_is_integer=True,
            min_shift_steps=0.0,
            skip_warning="KALPHA2_SKIPPED_NON_UNIFORM_STEP",
            skip_mode="skipped_non_uniform_step",
            skip_criterion=f"relative step deviation <= {cfg.uniform_step_rtol:g}",
            skip_detail=f"relative step deviation={relative_step_deviation:.6g}",
        )

    source_angles = inverse_kalpha1_angle_deg(x, ratio)
    shift_steps = (x - source_angles) / dx
    min_shift = float(np.min(shift_steps))
    if min_shift < cfg.min_shift_steps:
        return _PreparedKAlpha2Stencils(
            applied=False,
            intensity_ratio=intensity_ratio,
            ratio=ratio,
            cutoff=cutoff,
            valid=ones_valid,
            out_indices=empty_i,
            j4_arr=empty_i,
            w4_arr=empty_w4,
            w4_sq_arr=empty_w4,
            j2_arr=empty_i,
            w2_arr=empty_w2,
            w2_sq_arr=empty_w2,
            shift_is_integer=True,
            min_shift_steps=min_shift,
            skip_warning="KALPHA2_SKIPPED_COARSE_STEP",
            skip_mode="skipped_coarse_step",
            skip_criterion=f"minimum separation >= {cfg.min_shift_steps:g} steps",
            skip_detail=f"minimum separation={min_shift:.6g} steps",
        )

    valid = np.zeros(len(x), dtype=bool)
    out_indices: list[int] = []
    j4_list: list[int] = []
    w4_list: list[np.ndarray] = []
    j2_list: list[int] = []
    w2_list: list[np.ndarray] = []

    for i in range(len(x)):
        x_prev = float(source_angles[i])
        if x_prev < cutoff:
            continue
        j4, w4 = _lagrange4(x_prev, x)
        j2, w2 = _linear2(x_prev, x)
        if j4 + 4 > i or j2 + 2 > i:
            return _PreparedKAlpha2Stencils(
                applied=False,
                intensity_ratio=intensity_ratio,
                ratio=ratio,
                cutoff=cutoff,
                valid=ones_valid,
                out_indices=empty_i,
                j4_arr=empty_i,
                w4_arr=empty_w4,
                w4_sq_arr=empty_w4,
                j2_arr=empty_i,
                w2_arr=empty_w2,
                w2_sq_arr=empty_w2,
                shift_is_integer=True,
                min_shift_steps=min_shift,
                skip_warning="KALPHA2_SKIPPED_COARSE_STEP",
                skip_mode="skipped_coarse_step",
                skip_criterion="recursive interpolation stencils strictly before output point",
                skip_detail="at least one source stencil overlaps its output point",
            )
        valid[i] = True
        out_indices.append(i)
        j4_list.append(j4)
        w4_list.append(w4)
        j2_list.append(j2)
        w2_list.append(w2)

    w4_arr = np.vstack(w4_list) if w4_list else empty_w4
    w2_arr = np.vstack(w2_list) if w2_list else empty_w2
    shift_is_integer = bool(np.all(np.abs(shift_steps - np.rint(shift_steps)) < 1e-3))
    return _PreparedKAlpha2Stencils(
        applied=True,
        intensity_ratio=intensity_ratio,
        ratio=ratio,
        cutoff=cutoff,
        valid=valid,
        out_indices=np.asarray(out_indices, dtype=int),
        j4_arr=np.asarray(j4_list, dtype=int),
        w4_arr=w4_arr,
        w4_sq_arr=w4_arr * w4_arr,
        j2_arr=np.asarray(j2_list, dtype=int),
        w2_arr=w2_arr,
        w2_sq_arr=w2_arr * w2_arr,
        shift_is_integer=shift_is_integer,
        min_shift_steps=min_shift,
    )


def _apply_kalpha2_4pt_stencils(
    net: np.ndarray,
    var: np.ndarray,
    intensity_ratio: float,
    out_indices: np.ndarray,
    j4_arr: np.ndarray,
    w4_arr: np.ndarray,
    w4_sq_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Execute recursive 4-point K-alpha-2 subtraction using precomputed stencils."""
    rec = net.copy()
    vrec = var.copy()
    rho_sq = intensity_ratio * intensity_ratio
    for k in range(len(out_indices)):
        i = int(out_indices[k])
        j = int(j4_arr[k])
        rec[i] = net[i] - intensity_ratio * float(np.dot(w4_arr[k], rec[j : j + 4]))
        vrec[i] = var[i] + rho_sq * float(np.dot(w4_sq_arr[k], vrec[j : j + 4]))
    return rec, vrec


def _passthrough_result(
    x: np.ndarray,
    net: np.ndarray,
    var: np.ndarray,
    warning: str,
    registry: GateRegistry,
    *,
    mode_used: str = "auto_skipped",
    rho_used: float = RHO_KA,
    wavelength_ratio_used: float = R_KA,
) -> StripResult:
    return StripResult(
        I1=net.copy(),
        V1=var.copy(),
        valid=np.ones(len(x), dtype=bool),
        I1_literal=net.copy(),
        V1_literal=var.copy(),
        I1_linear=net.copy(),
        V1_linear=var.copy(),
        applied=False,
        kalpha2_mode_used=mode_used,
        shift_is_integer=True,
        stripping_correlation_unmodeled=False,
        residual_kalpha2_score=None,
        warnings=(warning,),
        x_first_usable=float(x[0]),
        first_strippable_angle=float("nan"),
        gate_records=tuple(registry.to_dicts()),
        rho_used=rho_used,
        wavelength_ratio_used=wavelength_ratio_used,
    )
 
 
def stage2_net_variance(raw_counts: Sequence[float], stage2: Any) -> np.ndarray:
    """Build net-signal variance from a Stage2Result handoff.
 
    Counting noise scales with the TOTAL measured counts (peak + background),
    so Var(raw)=g*raw. The fitted-background prediction variance is added.
    """
    raw = np.asarray(raw_counts, dtype=float)
    background = np.asarray(stage2.background, dtype=float)
    var_background = np.asarray(stage2.var_background, dtype=float)
    if not (raw.shape == background.shape == var_background.shape):
        raise ValueError("Raw counts and Stage 2 arrays must have matching shapes.")
    g = float(stage2.diagnostics["g"])
    if g <= 0 or not np.isfinite(g):
        raise ValueError("Stage 2 dispersion factor g must be positive and finite.")
    return poisson_variance_floor(raw, g) + np.maximum(var_background, 0.0)
 
 
def gaussian(x: np.ndarray, amp: float, centre: float,
             fwhm: float, bg: float) -> np.ndarray:
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return bg + amp * np.exp(-0.5 * ((x - centre) / sigma) ** 2)
 
 
def fit_peak(x: Sequence[float], y: Sequence[float], var: Sequence[float],
             x0: float, half_window: float = 0.6,
             valid: Optional[Sequence[bool]] = None) -> dict[str, Any]:
    """Weighted Gaussian+constant fit, restricted to valid points in window."""
    x, y, var = (np.asarray(a, dtype=float) for a in (x, y, var))
    ok = np.ones(len(x), dtype=bool) if valid is None else np.asarray(valid, bool)
    use = (np.abs(x - x0) <= half_window) & ok & np.isfinite(y) & np.isfinite(var)
    xw, yw, vw = x[use], y[use], var[use]
    if len(xw) < 6:
        return {"success": False, "error": "Fewer than six valid points in fit window."}
    p0 = [max(float(np.ptp(yw)), 1.0), float(xw[np.argmax(yw)]),
          min(2.0 * half_window * 0.4, 0.5), float(np.min(yw))]
    bounds = ([0.0, x0 - half_window, min(0.01, half_window / 4), -np.inf],
              [np.inf, x0 + half_window, 2.0 * half_window, np.inf])
    try:
        params, covariance = curve_fit(
            gaussian, xw, yw, p0=p0, sigma=np.sqrt(np.maximum(vw, 1e-12)),
            absolute_sigma=True, bounds=bounds, maxfev=10000,
        )
        errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        return {"amp": params[0], "centre": params[1], "fwhm": params[2],
                "bg": params[3], "centre_err": errors[1],
                "fwhm_err": errors[2], "success": True}
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        return {"success": False, "error": str(exc)}
 
 
def quantify_methods_on_lab6(x: Sequence[float], net: Sequence[float],
                             var: Sequence[float], result: StripResult,
                             peaks: Sequence[float],
                             names: Sequence[str]) -> list[dict[str, Any]]:
    """Compare widths and centres before/after each stripping method."""
    x, net, var = (np.asarray(a, dtype=float) for a in (x, net, var))
    if len(peaks) != len(names):
        raise ValueError("peaks and names must have equal lengths.")
    reports = []
    valid_x = x[result.valid]
    edge_angle = float(valid_x[0]) if len(valid_x) else float("nan")
    for x0, name in zip(peaks, names):
        # Keep the (110) fit symmetric and entirely above the invalid edge zone.
        hw = min(0.6, max(0.0, float(x0) - edge_angle))
        if hw < 0.05:
            fits = {key: {"success": False, "error": "Peak is inside edge-invalid zone."}
                    for key in ("net", "recursive", "literal", "linear")}
        else:
            fits = {
                "net": fit_peak(x, net, var, x0, hw, result.valid),
                "recursive": fit_peak(x, result.I1, result.V1, x0, hw, result.valid),
                "literal": fit_peak(x, result.I1_literal, result.V1_literal, x0, hw, result.valid),
                "linear": fit_peak(x, result.I1_linear, result.V1_linear, x0, hw, result.valid),
            }
        row: dict[str, Any] = {"line": name, "x0_approx": float(x0),
                               "hw_deg": hw, "edge_angle": edge_angle}
        for method, fit in fits.items():
            row[f"{method}_fit"] = fit
            for key in ("fwhm", "centre", "fwhm_err", "centre_err"):
                row[f"{method}_{key}"] = fit.get(key, np.nan)
        for method in ("literal", "linear"):
            row[f"dFWHM_{method}_vs_recursive"] = (
                row[f"{method}_fwhm"] - row["recursive_fwhm"])
            row[f"dCentre_{method}_vs_recursive"] = (
                row[f"{method}_centre"] - row["recursive_centre"])
        row["dFWHM_recursive_vs_net"] = row["recursive_fwhm"] - row["net_fwhm"]
        row["dCentre_recursive_vs_net"] = row["recursive_centre"] - row["net_centre"]
        reports.append(row)
    return reports
 
 
def residual_kalpha2_metric(x: Sequence[float], net: Sequence[float],
                            stripped: Sequence[float], var_stripped: Sequence[float],
                            x0: float, fwhm_gamma: float,
                            valid: Optional[Sequence[bool]] = None,
                            r: float = R_KA,
                            rho: float = RHO_KA) -> dict[str, float]:
    """Fraction of the K-alpha-2 left, from the asymmetry of the peak.
 
    A symmetric K-alpha-1 peak centred on x0 has equal intensity at x0+Δ and
    x0-Δ, so the difference isolates K-alpha-2 from the K-alpha-1 flank.
    ratio = asymmetry after / asymmetry before:
    0 = removed, 1 = untouched, negative = over-stripped.
    x0 should be the fitted centre. Instrumental peak asymmetry also
    contributes, mostly at low angles.
    """
    x, net, stripped, var = (np.asarray(a, dtype=float)
                             for a in (x, net, stripped, var_stripped))
    ok = np.ones(len(x), bool) if valid is None else np.asarray(valid, bool)
    delta = float(doublet_separation_deg(x0, r))
    step = float(np.median(np.diff(x)))
    half = max(1, int(round(fwhm_gamma / 4.0 / step)))
    u = step * np.arange(-half, half + 1)
    high, low = x0 + delta + u, x0 - delta - u
    out = {"x_ka2": x0 + delta, "delta_deg": delta, "asym_before": np.nan,
           "asym_after": np.nan, "ratio": np.nan, "noise_esd": np.nan,
           "n_points": len(u)}
    span = (x >= low.min() - step) & (x <= high.max() + step)
    if low.min() < x[0] or high.max() > x[-1] or not ok[span].all():
        return out
 
    def asymmetry(y: np.ndarray) -> float:
        scale = rho * float(np.interp(x0, x, y))
        if scale <= 0:
            return np.nan
        return float(np.mean(np.interp(high, x, y) - np.interp(low, x, y))) / scale
 
    before, after = asymmetry(net), asymmetry(stripped)
    if not (np.isfinite(before) and np.isfinite(after)) or before == 0:
        return out
    noise = np.sqrt((np.mean(np.interp(high, x, var))
                     + np.mean(np.interp(low, x, var))) / len(u))
    esd = noise / (rho * float(np.interp(x0, x, stripped))) / abs(before)
    out.update(asym_before=before, asym_after=after, ratio=after / before,
               noise_esd=float(esd))
    return out
 
 
def compute_kbeta_positions(a: float = A_LAB6,
                            wavelength: float = LAMBDA_KBETA1) -> dict[str, float]:
    """Expected LaB6 K-beta-1 2θ positions from Bragg's law."""
    output = {}
    for name, (h, k, l) in {"111": (1, 1, 1), "200": (2, 0, 0)}.items():
        d = a / np.sqrt(h*h + k*k + l*l)
        q = wavelength / (2.0 * d)
        if q < 1.0:
            output[name] = float(np.rad2deg(2.0 * np.arcsin(q)))
    return output
 
 
def inspect_kbeta_positions(x: Sequence[float], net: Sequence[float],
                            var: Sequence[float], half_window: float = 0.35
                            ) -> dict[str, dict[str, float | str]]:
    """Inspect expected (111)/(200) K-beta regions against nearby sidebands."""
    x, net, var = (np.asarray(a, dtype=float) for a in (x, net, var))
    results = {}
    for hkl, pos in compute_kbeta_positions().items():
        core = np.abs(x - pos) <= half_window
        side = (np.abs(x - pos) > half_window) & (np.abs(x - pos) <= 2*half_window)
        if not core.any():
            continue
        baseline = float(np.median(net[side])) if side.any() else 0.0
        peak_idx = np.flatnonzero(core)[int(np.argmax(net[core]))]
        excess = float(net[peak_idx] - baseline)
        snr = excess / np.sqrt(max(float(var[peak_idx]), 1e-12))
        results[f"Kbeta_{hkl}"] = {
            "expected_2theta": pos, "excess_over_sideband": excess,
            "snr_excess": float(snr),
            "assessment": "no significant K-beta" if snr < 5 else "possible K-beta signal",
        }
    return results
 
 
def plot_lab6_diagnostics(x: Sequence[float], net: Sequence[float],
                          result: StripResult, peaks: Sequence[float],
                          names: Sequence[str], r: float = R_KA):
    """2×2 LaB6 zoom with net, recursive/literal strips, and K-alpha-2 markers."""
    import matplotlib.pyplot as plt
    x, net = np.asarray(x, float), np.asarray(net, float)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, x0, name in zip(axes.ravel(), peaks, names):
        use = (np.abs(x - x0) <= 0.6) & result.valid
        ax.plot(x[use], net[use], color="black", label="Net, before stripping")
        ax.plot(x[use], result.I1[use], color="tab:blue", label="Recursive strip")
        ax.plot(x[use], result.I1_literal[use], "--", color="tab:red", label="Literal strip")
        x2 = float(x0 + doublet_separation_deg(x0, r))
        ax.axvline(x2, color="tab:green", ls=":", label=f"Expected Kα2 ({x2:.3f}°)")
        ax.set(title=f"{name} (~{x0:.2f}°)", xlabel="2θ (deg)", ylabel="Net intensity")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("LaB₆ Kα2 stripping (±0.6°)")
    fig.tight_layout()
    return fig
 
 
def plot_sample_diagnostics(x: Sequence[float], net: Sequence[float],
                            result: StripResult,
                            zoom_range: tuple[float, float] = (37.0, 46.0)):
    """Full-range and 37–46° sample overlays after background→strip→smooth order."""
    import matplotlib.pyplot as plt
    x, net = np.asarray(x, float), np.asarray(net, float)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8))
    ax1.plot(x, net, color="black", lw=0.8, alpha=0.7, label="Net, before stripping")
    ax1.plot(x[result.valid], result.I1[result.valid], color="tab:blue", lw=0.9,
             label="Recursive strip")
    if np.isfinite(result.first_strippable_angle):
        ax1.axvspan(x[0], result.first_strippable_angle, color="gray", alpha=0.2,
                    label="Edge-invalid points")
    ax1.set(title="Sample: full range", xlabel="2θ (deg)", ylabel="Net intensity")
    ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)
    z = (x >= zoom_range[0]) & (x <= zoom_range[1]) & result.valid
    ax2.plot(x[z], net[z], color="black", lw=1.2, label="Net, before stripping")
    ax2.plot(x[z], result.I1[z], color="tab:blue", lw=1.2, label="Recursive strip")
    ax2.set(title=f"Sample zoom ({zoom_range[0]}–{zoom_range[1]}°)",
            xlabel="2θ (deg)", ylabel="Net intensity")
    ax2.legend(); ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig
 
 
def run_stage3(x_lab6: Sequence[float], net_lab6: Sequence[float],
               var_lab6: Sequence[float], lab6_peaks: Sequence[float],
               lab6_names: Sequence[str], x_sample: Sequence[float],
               net_sample: Sequence[float], var_sample: Sequence[float],
               x_first_usable_lab6: Optional[float] = None,
               x_first_usable_sample: Optional[float] = None,
               show_plots: bool = True,
               config: Optional[RadiationConfig] = None,
               metadata: Optional[dict[str, Any]] = None,
               registry: Optional[GateRegistry] = None) -> dict[str, Any]:
    """Run Stage 3 on LaB6 and sample Stage 2 outputs and report diagnostics."""
    import matplotlib.pyplot as plt
    print("=" * 68 + "\nSTAGE 3: Kα2 STRIPPING (RACHINGER)\n" + "=" * 68)
    if len(lab6_peaks) == 0:
        raise ValueError("No LaB6 reference lines lie inside the scan range.")
    lab = strip_kalpha2(
        x_lab6, net_lab6, var_lab6,
        x_first_usable=x_first_usable_lab6,
        config=config,
        metadata=metadata,
        registry=registry,
    )
    sample = strip_kalpha2(
        x_sample, net_sample, var_sample,
        x_first_usable=x_first_usable_sample,
        config=config,
        metadata=metadata,
        registry=registry,
    )
    print(f"LaB₆ first strippable 2θ={lab.first_strippable_angle:.3f}°; "
          f"edge-invalid points={np.sum(~lab.valid)}")
    print(f"Sample first strippable 2θ={sample.first_strippable_angle:.3f}°; "
          f"edge-invalid points={np.sum(~sample.valid)}")
 
    reports = quantify_methods_on_lab6(x_lab6, net_lab6, var_lab6, lab,
                                       lab6_peaks, lab6_names)
    print("\nLaB₆ peak fits (centre and FWHM changes):")
    for row in reports:
        print(f"{row['line']} ±{row['hw_deg']:.3f}° | "
              f"net Γ={row['net_fwhm']:.4f}, recursive Γ={row['recursive_fwhm']:.4f}, "
              f"literal ΔΓ={row['dFWHM_literal_vs_recursive']:+.4f}, "
              f"linear ΔΓ={row['dFWHM_linear_vs_recursive']:+.4f}; "
              f"literal Δcentre={row['dCentre_literal_vs_recursive']:+.4f}, "
              f"linear Δcentre={row['dCentre_linear_vs_recursive']:+.4f}")
 
    # (111) is the reference line for the residual metric, using its fitted
    # centre and width (the nominal position ignores any instrument zero shift).
    line_index = next((i for i, name in enumerate(lab6_names)
                       if "111" in name.replace(" ", "")), 0)
    ref = reports[line_index]
    gamma, centre = ref["recursive_fwhm"], ref["recursive_centre"]
    if not np.isfinite(gamma) or gamma <= 0:
        gamma = 0.22
    if not np.isfinite(centre):
        centre = lab6_peaks[line_index]
    if lab.applied:
        residual = residual_kalpha2_metric(
            x_lab6, net_lab6, lab.I1, lab.V1, centre, gamma, lab.valid
        )
        lab.residual_kalpha2_score = (
            float(residual["ratio"]) if np.isfinite(residual["ratio"]) else None
        )
        print(f"\nResidual Kα2 at {ref['line']}: position={residual['x_ka2']:.3f}°, "
              f"fraction left={residual['ratio']:+.4f} "
              f"(0 = removed, 1 = untouched), noise ESD={residual['noise_esd']:.4f}")
    else:
        residual = {
            "ratio": np.nan,
            "noise_esd": np.nan,
            "warning": lab.warnings[0] if lab.warnings else "Kα₂ stripping skipped",
        }
        print(f"\nResidual Kα2 check skipped: {residual['warning']}")
 
    kb = inspect_kbeta_positions(x_lab6, net_lab6, var_lab6)
    print("\nKβ1 inspection (expected positions):")
    for name, item in kb.items():
        print(f"{name}: {item['expected_2theta']:.2f}°, "
              f"excess={item['excess_over_sideband']:.2f}, "
              f"SNR={item['snr_excess']:.2f} ({item['assessment']})")
 
    figures = [plot_lab6_diagnostics(x_lab6, net_lab6, lab, lab6_peaks, lab6_names),
               plot_sample_diagnostics(x_sample, net_sample, sample)]
    print("\nCheck the plots: the LaB₆ Kα2 shoulder should be gone, with no "
          "negative dip on the high-angle side.")
    print("Processing order: background subtraction → stripping → optional smoothing "
          "for peak search only. No smoothing is applied before fitting.")
    if show_plots:
        plt.show()
    return {"lab6": lab, "sample": sample, "fits": reports,
            "residual_kalpha2": residual, "kbeta": kb, "figures": figures}
 
