"""Calibration-project persistence layer (config.json + calibration.json + standard/)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping, Optional

import numpy as np

from .calibration import CalibrationResult, MatchedCalibrationPeak, calibrate_instrument
from .config import (
    DEFAULT_FALSE_ALARM_RATE,
    DEFAULT_N_SIM,
    DEFAULT_SNIP_BIAS_TRIALS,
    BackgroundConfig,
    CalibrationConfig,
    DetectionConfig,
    GateRegistry,
    GeometryConfig,
    MetadataConfig,
    RadiationConfig,
    SCHEMA_VERSION,
    StandardSpec,
    ToolkitConfig,
)
from .constants import TUBE_WAVELENGTHS_ANGSTROM

PROJECT_SCHEMA_VERSION = "2"

# v1 config.json files baked in the old "fast" shortcut statistical defaults.
# On load, a stored value equal to its legacy sentinel is treated as untouched
# and upgraded to the canonical default; customized values are preserved.
_LEGACY_PROJECT_SCHEMA_VERSION = "1"
_LEGACY_SNIP_BIAS_TRIALS = 8
_LEGACY_N_SIM = 30
_LEGACY_FALSE_ALARM_RATE = 0.05


def _migrated_stat(
    raw: Any, legacy_sentinel: float, canonical: Any, *, legacy: bool, cast: type
) -> Any:
    """Return ``canonical`` for missing keys and untouched v1 sentinel values."""
    if raw is None:
        return canonical
    if legacy and float(raw) == float(legacy_sentinel):
        return canonical
    return cast(raw)


@dataclass(frozen=True)
class ProjectConfig:
    """Persistent instrument and default-stage configuration for a calibration project."""

    tube: str
    lambda_kalpha1_A: float
    lambda_kalpha2_A: float
    default_wavelength_A: float
    project_schema_version: str = PROJECT_SCHEMA_VERSION
    kalpha2_mode: str = "auto"
    kbeta_filtered: Optional[bool] = None
    goniometer_radius_mm: Optional[float] = None
    scan_processing_status: str = "unknown"
    intensity_units: str = "unknown"
    time_per_step_s: Optional[float] = None
    bg_method: str = "auto"
    snip_bias_trials: int = DEFAULT_SNIP_BIAS_TRIALS
    snip_half_window: Optional[int] = None
    snr_threshold: Optional[float] = None
    n_sim: int = DEFAULT_N_SIM
    false_alarm_rate: float = DEFAULT_FALSE_ALARM_RATE
    calibration_reference: str = "calibration.json"
    kbeta_wavelength_A: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.project_schema_version,
            "instrument": {
                "tube": self.tube,
                "lambda_kalpha1_A": self.lambda_kalpha1_A,
                "lambda_kalpha2_A": self.lambda_kalpha2_A,
                "kalpha2_mode": self.kalpha2_mode,
                "kbeta_filtered": self.kbeta_filtered,
                "kbeta_wavelength_A": self.kbeta_wavelength_A,
                "goniometer_radius_mm": self.goniometer_radius_mm,
                "default_wavelength_A": self.default_wavelength_A,
            },
            "metadata_defaults": {
                "scan_processing_status": self.scan_processing_status,
                "intensity_units": self.intensity_units,
                "time_per_step_s": self.time_per_step_s,
            },
            "background_defaults": {
                "method": self.bg_method,
                "snip_bias_trials": self.snip_bias_trials,
                "snip_half_window": self.snip_half_window,
            },
            "detection_defaults": {
                "snr_threshold": self.snr_threshold,
                "n_sim": self.n_sim,
                "false_alarm_rate": self.false_alarm_rate,
            },
            "calibration_reference": self.calibration_reference,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProjectConfig":
        inst = data["instrument"]
        meta = data.get("metadata_defaults", {})
        bg = data.get("background_defaults", {})
        det = data.get("detection_defaults", {})
        raw_version = data.get("schema_version")
        legacy_v1 = raw_version is None or str(raw_version) == _LEGACY_PROJECT_SCHEMA_VERSION
        return cls(
            project_schema_version=PROJECT_SCHEMA_VERSION,
            tube=str(inst["tube"]),
            lambda_kalpha1_A=float(inst["lambda_kalpha1_A"]),
            lambda_kalpha2_A=float(inst["lambda_kalpha2_A"]),
            kalpha2_mode=str(inst.get("kalpha2_mode", "auto")),
            kbeta_filtered=inst.get("kbeta_filtered"),
            kbeta_wavelength_A=(float(inst["kbeta_wavelength_A"]) if inst.get("kbeta_wavelength_A") is not None else None),
            goniometer_radius_mm=(float(inst["goniometer_radius_mm"]) if inst.get("goniometer_radius_mm") is not None else None),
            default_wavelength_A=float(inst.get("default_wavelength_A", inst["lambda_kalpha1_A"])),
            scan_processing_status=str(meta.get("scan_processing_status", "unknown")),
            intensity_units=str(meta.get("intensity_units", "unknown")),
            time_per_step_s=(float(meta["time_per_step_s"]) if meta.get("time_per_step_s") is not None else None),
            bg_method=str(bg.get("method", "auto")),
            snip_bias_trials=_migrated_stat(
                bg.get("snip_bias_trials"), _LEGACY_SNIP_BIAS_TRIALS,
                DEFAULT_SNIP_BIAS_TRIALS, legacy=legacy_v1, cast=int,
            ),
            snip_half_window=(int(bg["snip_half_window"]) if bg.get("snip_half_window") is not None else None),
            snr_threshold=(float(det["snr_threshold"]) if det.get("snr_threshold") is not None else None),
            n_sim=_migrated_stat(
                det.get("n_sim"), _LEGACY_N_SIM, DEFAULT_N_SIM,
                legacy=legacy_v1, cast=int,
            ),
            false_alarm_rate=_migrated_stat(
                det.get("false_alarm_rate"), _LEGACY_FALSE_ALARM_RATE,
                DEFAULT_FALSE_ALARM_RATE, legacy=legacy_v1, cast=float,
            ),
            calibration_reference=str(data.get("calibration_reference", "calibration.json")),
        )

    def to_toolkit_config(self, *, verbose_gates: bool = False) -> ToolkitConfig:
        configured: dict[str, Any] = {}
        if self.intensity_units != "unknown":
            configured["intensity_units"] = self.intensity_units
        if self.time_per_step_s is not None:
            configured["time_per_step_s"] = self.time_per_step_s
        tube_key = self.tube.lower() if self.tube is not None else ""
        kbeta_wavelength = self.kbeta_wavelength_A
        if kbeta_wavelength is None and tube_key in TUBE_WAVELENGTHS_ANGSTROM:
            kbeta_wavelength = TUBE_WAVELENGTHS_ANGSTROM[tube_key][2]
        return ToolkitConfig(
            metadata=MetadataConfig(configured=configured, scan_processing_status=self.scan_processing_status),
            background=BackgroundConfig(
                method=self.bg_method, snip_bias_trials=self.snip_bias_trials,
                snip_half_window=self.snip_half_window, kbeta_filtered=self.kbeta_filtered,
                lambda_primary_A=self.lambda_kalpha1_A,
                kbeta_wavelength_A=kbeta_wavelength,
            ),
            radiation=RadiationConfig(
                kalpha2_mode=self.kalpha2_mode, lambda_kalpha1=self.lambda_kalpha1_A,
                lambda_kalpha2=self.lambda_kalpha2_A,
            ),
            detection=DetectionConfig(
                snr_threshold=self.snr_threshold, n_sim=self.n_sim,
                false_alarm_rate=self.false_alarm_rate,
            ),
            geometry=GeometryConfig(
                wavelength_angstrom=self.default_wavelength_A,
                goniometer_radius_mm=self.goniometer_radius_mm,
            ),
            verbose_gates=verbose_gates,
        )


def _opt_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Expected finite float or None, got {val!r}.")
    return f


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def calibration_to_dict(
    cal: CalibrationResult, *, standard_sha256: Optional[str] = None,
    standard_a_angstrom: Optional[float] = None, wavelength_angstrom: Optional[float] = None,
    created_utc: Optional[str] = None, toolkit_version: str = SCHEMA_VERSION,
) -> dict[str, Any]:
    """Serialize calibration results and provenance to a JSON-safe dictionary."""
    stamp = created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    matched = [{
        "hkl": pk.hkl,
        "two_theta_obs_deg": float(pk.two_theta_obs_deg),
        "sigma_two_theta_deg": _opt_float(pk.sigma_two_theta_deg),
        "fwhm_deg": float(pk.fwhm_deg),
        "sigma_fwhm_deg": _opt_float(pk.sigma_fwhm_deg),
        "two_theta_ref_deg": float(pk.two_theta_ref_deg),
        "d_ref_angstrom": _opt_float(pk.d_ref_angstrom),
        "residual_deg": float(pk.residual_deg),
    } for pk in cal.matched_peaks]
    return {
        "schema_version": PROJECT_SCHEMA_VERSION, "created_utc": stamp,
        "toolkit_version": str(toolkit_version), "standard_name": cal.standard_name,
        "standard_sha256": standard_sha256,
        "standard_a_angstrom": _opt_float(standard_a_angstrom),
        "wavelength_angstrom": _opt_float(wavelength_angstrom),
        "calibrated": bool(cal.calibrated),
        "zero_shift_deg": _opt_float(cal.zero_shift_deg),
        "sigma_zero_deg": _opt_float(cal.sigma_zero_deg),
        "caglioti_model": str(cal.caglioti_model),
        "caglioti_subset_rule": cal.caglioti_subset_rule,
        "caglioti_U": _opt_float(cal.caglioti_U), "caglioti_V": _opt_float(cal.caglioti_V),
        "caglioti_W": _opt_float(cal.caglioti_W),
        "caglioti_cov": cal.caglioti_cov.tolist() if cal.caglioti_cov is not None else None,
        "matched_peaks": matched, "sigma_validated": bool(cal.sigma_validated),
        "warnings": list(cal.warnings),
    }


def calibration_from_dict(d: Mapping[str, Any]) -> CalibrationResult:
    """Reconstruct a ``CalibrationResult`` from a decoded calibration document."""
    cov_raw = d.get("caglioti_cov")
    cov_arr = np.asarray(cov_raw, dtype=float) if cov_raw is not None else None
    if cov_arr is not None and not np.all(np.isfinite(cov_arr)):
        raise ValueError("caglioti_cov must contain only finite numbers.")
    matched = tuple(MatchedCalibrationPeak(
        hkl=item.get("hkl"), two_theta_obs_deg=float(item["two_theta_obs_deg"]),
        sigma_two_theta_deg=_opt_float(item.get("sigma_two_theta_deg")),
        fwhm_deg=float(item["fwhm_deg"]), sigma_fwhm_deg=_opt_float(item.get("sigma_fwhm_deg")),
        two_theta_ref_deg=float(item["two_theta_ref_deg"]),
        d_ref_angstrom=_opt_float(item.get("d_ref_angstrom")),
        residual_deg=float(item["residual_deg"]),
    ) for item in d.get("matched_peaks", ()))
    return CalibrationResult(
        calibrated=bool(d["calibrated"]), standard_name=d.get("standard_name"),
        zero_shift_deg=_opt_float(d.get("zero_shift_deg")),
        sigma_zero_deg=_opt_float(d.get("sigma_zero_deg")),
        caglioti_U=_opt_float(d.get("caglioti_U")), caglioti_V=_opt_float(d.get("caglioti_V")),
        caglioti_W=_opt_float(d.get("caglioti_W")), caglioti_model=str(d["caglioti_model"]),
        caglioti_subset_rule=d.get("caglioti_subset_rule"), caglioti_cov=cov_arr,
        matched_peaks=matched, sigma_validated=bool(d.get("sigma_validated", False)),
        warnings=tuple(str(w) for w in d.get("warnings", ())),
    )


def calibration_metadata_from_dict(d: Mapping[str, Any]) -> dict[str, Any]:
    """Extract calibration provenance fields from a decoded document."""
    return {
        key: (_opt_float(d.get(key)) if key in {"standard_a_angstrom", "wavelength_angstrom"} else d.get(key))
        for key in ("schema_version", "created_utc", "toolkit_version", "standard_name", "standard_sha256", "standard_a_angstrom", "wavelength_angstrom")
    }


def _copy_standard_into_project(project_dir: Path, standard_path: Path) -> Path:
    std_dir = project_dir / "standard"
    std_dir.mkdir(parents=True, exist_ok=True)
    dst = std_dir / standard_path.name
    if standard_path.resolve() != dst.resolve():
        shutil.copy2(standard_path, dst)
    return dst


def save_project(
    project_dir: Path, *, config: ProjectConfig, calibration: CalibrationResult,
    standard_path: Path, standard_a_angstrom: Optional[float] = None,
) -> Path:
    """Save project config, calibration provenance and a standard-file copy."""
    proj, src_std = Path(project_dir), Path(standard_path)
    if not src_std.is_file():
        raise FileNotFoundError(f"Standard file not found: {src_std}")
    proj.mkdir(parents=True, exist_ok=True)
    std_sha = _sha256_file(src_std)
    _copy_standard_into_project(proj, src_std)
    _atomic_write_json(proj / "config.json", config.to_dict())
    payload = calibration_to_dict(
        calibration, standard_sha256=std_sha, standard_a_angstrom=standard_a_angstrom,
        wavelength_angstrom=config.default_wavelength_A,
    )
    cal_path = proj / config.calibration_reference
    _atomic_write_json(cal_path, payload)
    return cal_path


def load_project(project_dir: Path) -> tuple[ProjectConfig, CalibrationResult]:
    """Load the project configuration and cached calibration."""
    proj = Path(project_dir)
    cfg_path = proj / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found in {proj}")
    config = ProjectConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    cal_path = proj / config.calibration_reference
    if not cal_path.is_file():
        raise FileNotFoundError(f"{config.calibration_reference} not found in {proj} — run 'xrd-toolkit init' first")
    return config, calibration_from_dict(json.loads(cal_path.read_text(encoding="utf-8")))


def load_calibration_provenance(project_dir: Path) -> dict[str, Any]:
    """Read calibration provenance plus SHA-256 of the calibration document."""
    proj = Path(project_dir)
    cfg = ProjectConfig.from_dict(json.loads((proj / "config.json").read_text(encoding="utf-8")))
    cal_path = proj / cfg.calibration_reference
    data = json.loads(cal_path.read_text(encoding="utf-8"))
    meta = calibration_metadata_from_dict(data)
    meta["calibration_path"] = str(cal_path)
    meta["calibration_sha256"] = _sha256_file(cal_path)
    return meta


def recalibrate_project(
    project_dir: Path, *, standard_path: Path, standard_spec: StandardSpec,
    standard_a_angstrom: Optional[float] = None,
) -> Path:
    """Re-run standard calibration, updating calibration.json and standard/ only."""
    from .pipeline import _build_standard_config, _run_stages_1_to_3c

    proj = Path(project_dir)
    cfg_path = proj / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found in {proj}")
    config = ProjectConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    src_std = Path(standard_path)
    if not src_std.is_file():
        raise FileNotFoundError(f"Standard file not found: {src_std}")
    if (standard_spec.wavelength_angstrom is not None and
            abs(float(standard_spec.wavelength_angstrom) - config.default_wavelength_A) > 0.01):
        raise ValueError(
            f"StandardSpec wavelength ({standard_spec.wavelength_angstrom:.5f} A) conflicts with project wavelength ({config.default_wavelength_A:.5f} A)."
        )
    tube_key = config.tube.lower() if config.tube is not None else ""
    kbeta_wavelength = config.kbeta_wavelength_A
    if kbeta_wavelength is None and tube_key in TUBE_WAVELENGTHS_ANGSTROM:
        kbeta_wavelength = TUBE_WAVELENGTHS_ANGSTROM[tube_key][2]
    base_cfg = ToolkitConfig(
        background=BackgroundConfig(
            method=config.bg_method, snip_bias_trials=config.snip_bias_trials,
            snip_half_window=config.snip_half_window, kbeta_filtered=config.kbeta_filtered,
            lambda_primary_A=config.lambda_kalpha1_A,
            kbeta_wavelength_A=kbeta_wavelength,
        ),
        radiation=RadiationConfig(
            kalpha2_mode=config.kalpha2_mode, lambda_kalpha1=config.lambda_kalpha1_A,
            lambda_kalpha2=config.lambda_kalpha2_A,
        ),
        detection=DetectionConfig(
            snr_threshold=config.snr_threshold, n_sim=config.n_sim,
            false_alarm_rate=config.false_alarm_rate,
        ),
        geometry=GeometryConfig(wavelength_angstrom=config.default_wavelength_A,
                                 goniometer_radius_mm=config.goniometer_radius_mm),
        calibration=CalibrationConfig(standard_path=str(src_std), standard_spec=standard_spec),
    )
    std_cfg = _build_standard_config(base_cfg)
    _, std_eff_cfg, _, _, _, _, _, fit_res = _run_stages_1_to_3c(
        src_std, std_cfg, GateRegistry(verbose=False)
    )
    cal = calibrate_instrument(fit_res, std_eff_cfg, registry=GateRegistry(verbose=False))
    if not cal.calibrated:
        raise ValueError(f"Recalibration failed ({', '.join(cal.warnings) or 'INSUFFICIENT_MATCHED_PEAKS'}).")
    std_sha = _sha256_file(src_std)
    _copy_standard_into_project(proj, src_std)
    payload = calibration_to_dict(
        cal, standard_sha256=std_sha, standard_a_angstrom=standard_a_angstrom,
        wavelength_angstrom=config.default_wavelength_A,
    )
    cal_path = proj / config.calibration_reference
    _atomic_write_json(cal_path, payload)
    return cal_path
