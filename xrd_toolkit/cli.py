"""HighScore-like command-line interface for xrd_toolkit (stdlib argparse)."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback
from typing import Any, Mapping, Optional, Sequence

from .calibration import CalibrationResult, calibrate_instrument
from .config import CalibrationConfig, GateHalt, GateRegistry, StandardSpec, SCHEMA_VERSION, ToolkitConfig
from .constants import (
    LAB6_SRM_660C_A_ANGSTROM,
    SI_SRM_640F_A_ANGSTROM,
    TUBE_WAVELENGTHS_ANGSTROM,
)
from .geometry import MicrostructureResult, compute_scherrer_or_wh
from .ingestion import SUPPORTED_TEXT_EXTENSIONS, ingest_scan
from .pipeline import PipelineResult, _build_standard_config, _run_stages_1_to_3c, run_xrd_analysis
from .plotting import plot_all, plot_combined
from .project import ProjectConfig, load_calibration_provenance, load_project, recalibrate_project, save_project
from .report import write_report

_TUBE_WAVELENGTHS: dict[str, tuple[float, float, float]] = TUBE_WAVELENGTHS_ANGSTROM
_LAB6_HKLS = ("100", "110", "111", "200", "210", "211", "220", "300", "310", "311", "222", "320", "321", "400", "410", "411", "331", "420", "421", "332", "422", "500", "510", "511")
_SI640F_HKLS = ("111", "220", "311", "400", "331", "422", "511", "440", "531", "620", "533", "444", "711", "642", "731")


class _CLIArgOrInputError(Exception):
    """Mapped to command-line exit code 3."""


class _CLICalibrationError(Exception):
    """Mapped to command-line exit code 4."""


def _build_standard_spec(spec_name: str, *, a_angstrom: Optional[float] = None,
                         wavelength_angstrom: Optional[float] = None) -> tuple[StandardSpec, float]:
    key = spec_name.lower()
    if key == "lab6":
        a = float(a_angstrom) if a_angstrom is not None else LAB6_SRM_660C_A_ANGSTROM
        hkls, label = _LAB6_HKLS, "LaB6_SRM_660c"
    elif key == "si640f":
        a = float(a_angstrom) if a_angstrom is not None else SI_SRM_640F_A_ANGSTROM
        hkls, label = _SI640F_HKLS, "Si_SRM_640f"
    else:
        raise _CLIArgOrInputError(f"Unknown --spec {spec_name!r}; expected 'lab6' or 'si640f'.")
    if not math.isfinite(a) or a <= 0:
        raise _CLIArgOrInputError(f"Lattice parameter --a must be finite and positive, got {a!r}.")
    ds = tuple(a / math.sqrt(sum(int(c) ** 2 for c in hkl)) for hkl in hkls)
    return StandardSpec(name=label, reference_d_angstrom=ds, hkl_labels=hkls,
                        wavelength_angstrom=wavelength_angstrom), a


def _atomic_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, allow_nan=False)
            fh.write("\n")
        os.replace(temp, path)
    except Exception:
        if os.path.exists(temp):
            os.unlink(temp)
        raise


def _write_microstructure_csv(path: Path, micro: MicrostructureResult) -> None:
    """Write the microstructure CSV.

    Peaks outside the requested phase have ``in_phase`` False and blank width
    and size fields, because nothing was computed for them.
    """
    columns = ("peak_id", "two_theta_corr_deg", "FWHM_obs_deg", "FWHM_inst_deg", "beta_sample_deg", "D_scherrer_nm", "in_phase")
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for pk in micro.peaks:
            writer.writerow((pk.peak_id, repr(pk.two_theta_corr_deg), repr(pk.fwhm_obs_deg),
                             repr(pk.fwhm_inst_deg) if pk.in_phase else "",
                             repr(pk.beta_sample_deg) if pk.in_phase else "",
                             "" if pk.d_scherrer_nm is None else repr(pk.d_scherrer_nm),
                             pk.in_phase))


def _finite_float_or_none(value: float) -> Optional[float]:
    return value if math.isfinite(value) else None


def _parse_phase_targets(raw: str) -> tuple[float, ...]:
    text = str(raw).strip()
    if not text:
        raise _CLIArgOrInputError("--phase requires a comma-separated list of 2theta angles in (0, 180) deg.")
    parsed: list[float] = []
    for tok in text.split(","):
        piece = tok.strip()
        if not piece:
            raise _CLIArgOrInputError(f"Invalid --phase list {raw!r}: empty angle entry.")
        try:
            val = float(piece)
        except ValueError as exc:
            raise _CLIArgOrInputError(f"Invalid --phase angle {piece!r}: expected a finite float in (0, 180) deg.") from exc
        if not math.isfinite(val) or not (0.0 < val < 180.0):
            raise _CLIArgOrInputError(f"Invalid --phase angle {piece!r}: must be finite and in (0, 180) deg.")
        parsed.append(val)
    parsed.sort()
    for i in range(1, len(parsed)):
        if abs(parsed[i] - parsed[i - 1]) <= 1e-9:
            raise _CLIArgOrInputError(f"Duplicate --phase angle {parsed[i]:g} deg.")
    return tuple(parsed)


def _validate_micro_phase_args(args: argparse.Namespace) -> tuple[Optional[tuple[float, ...]], float, bool]:
    tol = float(args.phase_tol)
    if not math.isfinite(tol) or tol <= 0.0:
        raise _CLIArgOrInputError(f"--phase-tol must be finite and positive; got {args.phase_tol!r}.")
    targets = _parse_phase_targets(args.phase) if args.phase is not None else None
    all_peaks = bool(args.all_peaks)
    if targets is not None and all_peaks:
        raise _CLIArgOrInputError("Cannot pass both --phase and --all-peaks.")
    if args.micro and targets is None and not all_peaks:
        raise _CLIArgOrInputError("--micro requires --phase <2theta_deg,...> or --all-peaks.")
    if not args.micro and targets is not None:
        print(
            "WARNING: --phase has no effect without --micro; re-run with --micro --phase ...",
            file=sys.stderr,
        )
    return targets, tol, all_peaks


def _report_phase_problems(scan: Path, micro: MicrostructureResult) -> bool:
    """Print phase-matching problems to stderr; return True if no peak matched."""
    problems = [w for w in micro.warnings if w.startswith("PHASE_")]
    if problems:
        print(
            f"WARNING: {scan.name}: phase matching matched {micro.n_phase_matched} peak(s), "
            f"excluded {micro.n_phase_excluded} ({', '.join(problems)}).",
            file=sys.stderr,
        )
    return "PHASE_WAVELENGTH_OR_ASSIGNMENT_MISMATCH" in problems


def _summary(res: PipelineResult, scan: Path, project: Optional[Path], tube: Optional[str],
             source: Mapping[str, Any], micro: Optional[MicrostructureResult]) -> dict[str, Any]:
    md = None if micro is None else {
        "computed": micro.computed, "k_scherrer": micro.k_scherrer,
        "all_peaks": micro.all_peaks,
        "phase_targets_deg": list(micro.phase_targets_deg) if micro.phase_targets_deg is not None else None,
        "phase_tol_deg": micro.phase_tol_deg,
        "n_phase_matched": micro.n_phase_matched,
        "n_phase_excluded": micro.n_phase_excluded,
        "unmatched_targets_deg": list(micro.unmatched_targets_deg),
        "n_peaks_total": len(micro.peaks), "n_broadened_peaks": micro.n_broadened_peaks,
        "wh_computed": micro.wh_computed, "wh_d_nm": micro.wh_d_nm,
        "wh_microstrain": micro.wh_microstrain, "wh_intercept": micro.wh_intercept,
        "wh_r_squared": micro.wh_r_squared, "warnings": list(micro.warnings),
        "peaks": [{
            "peak_id": pk.peak_id,
            "two_theta_corr_deg": _finite_float_or_none(pk.two_theta_corr_deg),
            "in_phase": pk.in_phase,
            "phase_target_deg": pk.phase_target_deg,
            "phase_residual_deg": pk.phase_residual_deg,
            "excluded_from_wh": pk.excluded_from_wh,
        } for pk in micro.peaks],
    }
    return {
        "schema_version": SCHEMA_VERSION, "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sample_path": str(scan), "sample_filename": scan.name, "raw_sha256": res.scan_data.raw_sha256,
        "project_name": project.name if project else None, "tube": tube,
        "wavelength_angstrom": res.geometry_result.wavelength_angstrom,
        "wavelength_source": res.geometry_result.wavelength_source,
        "wavelength_assumed": res.geometry_result.wavelength_source.startswith("assumed_"),
        "scan_processing_status": str(res.scan_data.metadata.get("scan_processing_status", "unknown")),
        "sigma_validated": bool(res.fit_result.sigma_validated), "n_peaks": len(res.fit_result.peaks),
        "intensity_floor": (getattr(res, "bg_result", None).diagnostics.get("intensity_floor") if getattr(res, "bg_result", None) is not None else None),
        "background_warnings": (list(getattr(res, "bg_result", None).diagnostics.get("warnings", ())) if getattr(res, "bg_result", None) is not None else []),
        "calibration_source": dict(source), "gates": res.registry.to_dicts(),
        "standard_gates": res.standard_registry.to_dicts() if res.standard_registry is not None else None,
        "microstructure": md,
    }


def _cmd_init(args: argparse.Namespace) -> int:
    tube = args.tube.lower()
    lam1, lam2, lam_kb = _TUBE_WAVELENGTHS[tube]
    standard = Path(args.standard)
    if not standard.is_file():
        raise _CLIArgOrInputError(f"Standard file not found: {standard}")
    spec, lattice = _build_standard_spec(args.spec, a_angstrom=args.a, wavelength_angstrom=lam1)
    cfg = ProjectConfig(tube=tube, lambda_kalpha1_A=lam1, lambda_kalpha2_A=lam2,
                        default_wavelength_A=lam1,
                        kbeta_filtered=True if args.kbeta_filtered else False if args.no_kbeta_filtered else None,
                        kbeta_wavelength_A=lam_kb)
    tk = replace(cfg.to_toolkit_config(verbose_gates=args.verbose),
                 calibration=CalibrationConfig(standard_path=str(standard), standard_spec=spec))
    _, effective, _, _, _, _, _, fit = _run_stages_1_to_3c(
        standard, _build_standard_config(tk), GateRegistry(verbose=args.verbose))
    cal = calibrate_instrument(fit, effective, registry=GateRegistry(verbose=args.verbose))
    if not cal.calibrated:
        raise _CLICalibrationError(f"Standard calibration failed ({', '.join(cal.warnings) or 'INSUFFICIENT_MATCHED_PEAKS'}).")
    cal_path = save_project(Path(args.project), config=cfg, calibration=cal,
                            standard_path=standard, standard_a_angstrom=lattice)
    if not args.quiet:
        z = f"{cal.zero_shift_deg:+.4f}" if cal.zero_shift_deg is not None else "None"
        print(f"Initialized project {args.project} ({cal.standard_name}, zero_shift={z}°, model={cal.caglioti_model}) -> {cal_path}")
    return 0


def _cmd_recalibrate(args: argparse.Namespace) -> int:
    proj = Path(args.project)
    cfg_path = proj / "config.json"
    if not cfg_path.is_file():
        raise _CLICalibrationError(f"config.json not found in {proj}")
    try:
        cfg = ProjectConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    except (KeyError, json.JSONDecodeError, ValueError) as exc:
        raise _CLICalibrationError(f"Corrupt config.json in {proj}: {exc}") from exc
    std = Path(args.standard)
    if not std.is_file():
        raise _CLIArgOrInputError(f"Standard file not found: {std}")
    spec, lattice = _build_standard_spec(args.spec, a_angstrom=args.a,
                                          wavelength_angstrom=cfg.default_wavelength_A)
    try:
        path = recalibrate_project(proj, standard_path=std, standard_spec=spec,
                                   standard_a_angstrom=lattice)
    except (FileNotFoundError, ValueError) as exc:
        raise _CLICalibrationError(str(exc)) from exc
    if not args.quiet:
        print(f"Recalibrated project {proj} -> {path}")
    return 0


def _run_analyze(scan: Path, out: Path, *, project: Optional[Path], tube: Optional[str],
                 standard: Optional[str], spec_name: Optional[str], lattice: Optional[float],
                 units: Optional[str], time_step: Optional[float], status: Optional[str],
                 micro: bool, diagnostics: bool, strict: bool, max_age: int,
                 quiet: bool, verbose: bool, emit_cal_notices: bool = True,
                 phase_targets_deg: Optional[Sequence[float]] = None,
                 phase_tol_deg: float = 0.25,
                 all_peaks: bool = False,
                 kbeta_filtered: Optional[bool] = None) -> int:
    if not scan.is_file():
        raise _CLIArgOrInputError(f"Scan file not found: {scan}")
    if (standard is None) != (spec_name is None):
        raise _CLIArgOrInputError("--standard and --spec must be provided together.")

    proj_cfg = None
    cached: Optional[CalibrationResult] = None
    source: dict[str, Any] = {"mode": "none", "path": None, "sha256": None,
                              "standard_name": None, "standard_sha256": None,
                              "created_utc": None, "age_days": None, "calibrated": False,
                              "zero_shift_deg": None, "sigma_zero_deg": None, "caglioti_model": "NONE"}

    if project is not None and standard is not None:
        print("WARNING: Both --project and --standard supplied; ignoring cached calibration.json and running fresh calibration.", file=sys.stderr)
        cfg_file = project / "config.json"
        if cfg_file.is_file():
            try:
                proj_cfg = ProjectConfig.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")))
            except (KeyError, json.JSONDecodeError, ValueError) as exc:
                raise _CLICalibrationError(f"Corrupt config.json in {project}: {exc}") from exc
    elif project is not None:
        try:
            proj_cfg, cached = load_project(project)
            provenance = load_calibration_provenance(project)
        except (FileNotFoundError, KeyError, json.JSONDecodeError, ValueError) as exc:
            raise _CLICalibrationError(f"calibration.json not found or corrupt in {project} — run 'xrd-toolkit init' first ({exc})") from exc
        cal_lam = provenance.get("wavelength_angstrom")
        if tube and cal_lam is not None:
            requested = _TUBE_WAVELENGTHS[tube.lower()][0]
            if abs(requested - float(cal_lam)) > .01:
                raise _CLICalibrationError(f"Tube/wavelength mismatch: --tube {tube} ({requested:.5f} A) conflicts with calibration.json ({float(cal_lam):.5f} A).")
        created = provenance.get("created_utc")
        try:
            age = max(0, (datetime.now(timezone.utc) - datetime.fromisoformat(str(created).replace("Z", "+00:00")).astimezone(timezone.utc)).days) if created else None
        except ValueError:
            age = None
        if emit_cal_notices and age is not None and age > max_age:
            print(f"WARNING: Calibration in {project} is {age} days old (> {max_age} days); consider 'xrd-toolkit recalibrate'.", file=sys.stderr)
        source = {"mode": "project_cache", "path": provenance.get("calibration_path"),
                  "sha256": provenance.get("calibration_sha256"), "standard_name": cached.standard_name,
                  "standard_sha256": provenance.get("standard_sha256"), "created_utc": created,
                  "age_days": age, "calibrated": cached.calibrated,
                  "zero_shift_deg": cached.zero_shift_deg, "sigma_zero_deg": cached.sigma_zero_deg,
                  "caglioti_model": cached.caglioti_model}
        if emit_cal_notices and not quiet:
            z = f"{cached.zero_shift_deg:+.4f}" if cached.zero_shift_deg is not None else "None"
            sz = f"{cached.sigma_zero_deg:.4f}" if cached.sigma_zero_deg is not None else "None"
            print(f"Calibration: {cached.standard_name}, zero_shift {z} ± {sz}°, from {created or 'unknown'} (age: {age if age is not None else '?'} days, source: calibration.json)")

    effective_tube = tube.lower() if tube else (proj_cfg.tube if proj_cfg else None)
    tk = proj_cfg.to_toolkit_config(verbose_gates=verbose) if proj_cfg else ToolkitConfig(verbose_gates=verbose)
    if tube:
        l1, l2, lkb = _TUBE_WAVELENGTHS[tube.lower()]
        tk = replace(tk, radiation=replace(tk.radiation, lambda_kalpha1=l1, lambda_kalpha2=l2),
                     geometry=replace(tk.geometry, wavelength_angstrom=l1),
                     background=replace(tk.background, lambda_primary_A=l1, kbeta_wavelength_A=lkb))
    if kbeta_filtered is not None:
        tk = replace(tk, background=replace(tk.background, kbeta_filtered=kbeta_filtered))

    configured = dict(tk.metadata.configured)
    if units:
        configured["intensity_units"] = units
    if time_step is not None:
        configured["time_per_step_s"] = float(time_step)
    tk = replace(tk, metadata=replace(tk.metadata, configured=configured,
                  scan_processing_status=status if status is not None else tk.metadata.scan_processing_status))
    eff_units = units or configured.get("intensity_units")
    eff_time = time_step if time_step is not None else configured.get("time_per_step_s")
    if eff_units == "cps" and eff_time is None:
        print("WARNING: --units-in cps supplied without --time-per-step; skipping conversion to counts and keeping intensity units as 'cps'.", file=sys.stderr)
    elif eff_units == "cps":
        tk = replace(tk, preprocessing=replace(tk.preprocessing, target_intensity_units="counts"))

    if standard is not None and spec_name is not None:
        std = Path(standard)
        if not std.is_file():
            raise _CLIArgOrInputError(f"Standard file not found: {std}")
        std_spec, _ = _build_standard_spec(spec_name, a_angstrom=lattice,
                                            wavelength_angstrom=tk.geometry.wavelength_angstrom)
        tk = replace(tk, calibration=CalibrationConfig(standard_path=str(std), standard_spec=std_spec))

    out.mkdir(parents=True, exist_ok=True)
    try:
        result = run_xrd_analysis(scan, config=tk, output_dir=out, calibration_result=cached)
    except ValueError as exc:
        if standard is not None:
            raise _CLICalibrationError(f"Inline standard calibration failed: {exc}") from exc
        raise

    if standard is not None:
        if not result.calibration_result.calibrated:
            raise _CLICalibrationError(f"Inline standard calibration failed ({', '.join(result.calibration_result.warnings)}).")
        src = Path(standard)
        std_sha = hashlib.sha256(src.read_bytes()).hexdigest()
        source = {"mode": "inline_standard", "path": str(src), "sha256": std_sha,
                  "standard_name": result.calibration_result.standard_name, "standard_sha256": std_sha,
                  "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "age_days": 0,
                  "calibrated": result.calibration_result.calibrated,
                  "zero_shift_deg": result.calibration_result.zero_shift_deg,
                  "sigma_zero_deg": result.calibration_result.sigma_zero_deg,
                  "caglioti_model": result.calibration_result.caglioti_model}
        if not quiet:
            z = f"{result.calibration_result.zero_shift_deg:+.4f}" if result.calibration_result.zero_shift_deg is not None else "None"
            sz = f"{result.calibration_result.sigma_zero_deg:.4f}" if result.calibration_result.sigma_zero_deg is not None else "None"
            print(f"Calibration: {result.calibration_result.standard_name}, zero_shift {z} ± {sz}°, source: inline --standard")
    elif project is None and not quiet:
        print("Calibration: none (uncalibrated)")

    plot_dir = out / "plots"
    plot_all(result, plot_dir)
    import matplotlib.pyplot as plt
    fig = plot_combined(result)
    try:
        fig.savefig(plot_dir / "combined.png", format="png", dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    micro_res = None
    no_phase_match = False
    if micro:
        x_smp = result.preproc_result.x_smp
        # Phase targets and geometry peaks are in corrected 2θ coordinates.
        zero_shift = result.geometry_result.zero_shift_deg or 0.0
        scan_range = (
            (float(x_smp.min()) - zero_shift, float(x_smp.max()) - zero_shift)
            if len(x_smp) >= 2 else None
        )
        micro_res = compute_scherrer_or_wh(
            result.fit_result,
            result.geometry_result,
            result.calibration_result,
            phase_targets_deg=phase_targets_deg,
            phase_tol_deg=phase_tol_deg,
            all_peaks=all_peaks,
            scan_range_deg=scan_range,
        )
        _write_microstructure_csv(out / "microstructure.csv", micro_res)
        no_phase_match = _report_phase_problems(scan, micro_res)
    _atomic_json(out / "summary.json", _summary(result, scan, project, effective_tube, source, micro_res))
    write_report(out, res=result, unfold_diagnostics=diagnostics)
    return 2 if strict and (no_phase_match or not result.registry.all_passed) else 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    phase_targets, phase_tol, all_peaks = _validate_micro_phase_args(args)
    kb_filtered = True if args.kbeta_filtered else False if args.no_kbeta_filtered else None
    return _run_analyze(Path(args.scan), Path(args.out), project=Path(args.project) if args.project else None,
        tube=args.tube, standard=args.standard, spec_name=args.spec, lattice=args.a,
        units=args.units_in, time_step=args.time_per_step, status=args.scan_status,
        micro=args.micro, diagnostics=args.diagnostics, strict=args.strict,
        max_age=args.max_calibration_age_days, quiet=args.quiet, verbose=args.verbose,
        phase_targets_deg=phase_targets, phase_tol_deg=phase_tol, all_peaks=all_peaks,
        kbeta_filtered=kb_filtered)


def _cmd_batch(args: argparse.Namespace) -> int:
    phase_targets, phase_tol, all_peaks = _validate_micro_phase_args(args)
    kb_filtered = True if args.kbeta_filtered else False if args.no_kbeta_filtered else None
    in_dir = Path(args.scan_dir)
    if not in_dir.is_dir():
        raise _CLIArgOrInputError(f"Batch input directory not found: {in_dir}")
    proj = Path(args.project)
    try:
        proj_cfg, cached = load_project(proj)
        prov = load_calibration_provenance(proj)
    except (FileNotFoundError, KeyError, json.JSONDecodeError, ValueError) as exc:
        raise _CLICalibrationError(f"calibration.json not found or corrupt in {proj} — run 'xrd-toolkit init' first ({exc})") from exc

    tube = args.tube.lower() if args.tube else None
    if tube and prov.get("wavelength_angstrom") is not None:
        lam = _TUBE_WAVELENGTHS[tube][0]
        if abs(lam - float(prov["wavelength_angstrom"])) > .01:
            raise _CLICalibrationError(f"Tube/wavelength mismatch: --tube {args.tube} ({lam:.5f} A) conflicts with calibration.json ({float(prov['wavelength_angstrom']):.5f} A).")
    cal_lam = prov.get("wavelength_angstrom")
    if cal_lam is not None and abs(float(proj_cfg.default_wavelength_A) - float(cal_lam)) > .01:
        raise _CLICalibrationError(f"Project wavelength ({proj_cfg.default_wavelength_A:.5f} A) conflicts with calibration.json ({float(cal_lam):.5f} A).")

    created = prov.get("created_utc")
    try:
        age = max(0, (datetime.now(timezone.utc) - datetime.fromisoformat(str(created).replace("Z", "+00:00")).astimezone(timezone.utc)).days) if created else None
    except ValueError:
        age = None
    if age is not None and age > args.max_calibration_age_days:
        print(f"WARNING: Calibration in {proj} is {age} days old (> {args.max_calibration_age_days} days); consider 'xrd-toolkit recalibrate'.", file=sys.stderr)
    if not args.quiet:
        z = f"{cached.zero_shift_deg:+.4f}" if cached.zero_shift_deg is not None else "None"
        sz = f"{cached.sigma_zero_deg:.4f}" if cached.sigma_zero_deg is not None else "None"
        print(f"Calibration: {cached.standard_name}, zero_shift {z} ± {sz}°, from {created or 'unknown'} (age: {age if age is not None else '?'} days, source: calibration.json)")

    scans = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_TEXT_EXTENSIONS)
    counts: dict[str, int] = {}
    for p in scans:
        counts[p.stem] = counts.get(p.stem, 0) + 1
    rows: list[list[Any]] = []
    highest = 0
    for scan in scans:
        name = scan.stem if counts[scan.stem] == 1 else f"{scan.stem}_{scan.suffix.lstrip('.')}"
        dest = Path(args.out) / name
        code, err = 0, ""
        try:
            code = _run_analyze(scan, dest, project=proj, tube=tube, standard=None, spec_name=None,
                lattice=None, units=args.units_in, time_step=args.time_per_step, status=args.scan_status,
                micro=args.micro, diagnostics=args.diagnostics, strict=args.strict,
                max_age=args.max_calibration_age_days, quiet=args.quiet, verbose=args.verbose,
                emit_cal_notices=False, phase_targets_deg=phase_targets,
                phase_tol_deg=phase_tol, all_peaks=all_peaks,
                kbeta_filtered=kb_filtered)
        except (_CLIArgOrInputError, GateHalt, ValueError) as exc:
            code, err = 3, str(exc)
        except _CLICalibrationError as exc:
            code, err = 4, str(exc)
        except (AssertionError, RuntimeError) as exc:
            code, err = 5, str(exc)
        except Exception as exc:
            code, err = 1, str(exc)
        highest = max(highest, code)
        summary_path = dest / "summary.json"
        if code in (0, 2) and summary_path.is_file():
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            gate = {g["id"]: g["status"] for g in data.get("gates", ())}
            micro_data = data.get("microstructure") or {}
            rows.append([scan.name, str(dest), code, data.get("n_peaks", ""), data.get("sigma_validated", ""),
                *(gate.get(k, "") for k in ("Q1", "Q2", "Q3_KALPHA2", "Q4_DETECTION", "Q5_FITTING", "Q6_GEOMETRY", "Q7_CALIBRATION")),
                micro_data.get("wh_d_nm", ""), micro_data.get("wh_microstrain", ""), err])
        else:
            rows.append([scan.name, str(dest), code, "", "", "", "", "", "", "", "", "", "", "", err])

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "batch_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(("scan_file", "output_dir", "exit_code", "n_peaks", "sigma_validated", "q1_status", "q2_status", "q3_status", "q4_status", "q5_status", "q6_status", "q7_status", "wh_d_nm", "wh_microstrain", "error_message"))
        writer.writerows(rows)
    return highest


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.scan)
    if not path.is_file():
        raise _CLIArgOrInputError(f"Scan file not found: {path}")
    reg = GateRegistry(verbose=False)
    scan = ingest_scan(path, delimiter=args.delimiter, header_rows=args.header_rows,
                       x_col=args.x_col, y_col=args.y_col, encoding=args.encoding, registry=reg)
    qc = scan.qc_summary
    print(f"File: {scan.path} (encoding={scan.detected_encoding}, delim={scan.detected_delimiter!r}, header_rows={scan.header_rows})")
    print(f"Range: {qc.data_range[0]:.4f}..{qc.data_range[1]:.4f} deg | N_pts={qc.n_pts} | step_median={qc.delta_median:.6g} | step_dev={qc.step_dev:.3e}")
    print(f"I_max={qc.i_max:.3g} | N_bg={qc.n_bg:.3g} | sigma_bg={qc.sigma_bg} ({qc.sigma_bg_basis})")
    print(f"Metadata: status={scan.metadata.get('scan_processing_status')}, units={scan.metadata.get('intensity_units')}, wavelength={scan.metadata.get('wavelength_angstrom')}")
    for rec in reg.records:
        print(f"Gate {rec.id}: {rec.status} ({rec.observed})")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    path = Path(args.results_dir)
    if not path.is_dir():
        raise _CLIArgOrInputError(f"Results directory not found: {path}")
    print(f"Report written -> {write_report(path, unfold_diagnostics=args.diagnostics)}")
    return 0


def _read_compare(path: Path) -> tuple[list[dict[str, str]], dict[tuple[str, str], str]]:
    if not (path / "peaks_table.csv").is_file() or not (path / "parameters_table.csv").is_file():
        raise _CLIArgOrInputError(f"Missing peaks_table.csv or parameters_table.csv in {path}")
    with (path / "peaks_table.csv").open(encoding="utf-8", newline="") as fh:
        peaks = list(csv.DictReader(fh))
    with (path / "parameters_table.csv").open(encoding="utf-8", newline="") as fh:
        params = {(r["section"], r["key"]): r["value"] for r in csv.DictReader(fh)}
    return peaks, params


def _cmd_compare(args: argparse.Namespace) -> int:
    da, db = Path(args.dir_a), Path(args.dir_b)
    a, pa = _read_compare(da)
    b, pb = _read_compare(db)
    ca, cb = pa.get(("calibration", "calibrated"), "False"), pb.get(("calibration", "calibrated"), "False")
    if ca != cb:
        print("WARNING: Mixed calibration status (calibrated vs uncalibrated); two_theta_corr_deg in the uncalibrated run equals two_theta_obs_deg.")
    angle = lambda r: float(r.get("two_theta_corr_deg") or r.get("two_theta_obs_deg", ""))
    tol, ksig = float(args.tolerance_2theta), float(args.k_sigma)
    pairs = sorted((abs(angle(x)-angle(y)), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if abs(angle(x)-angle(y)) <= tol)
    useda: set[int] = set(); usedb: set[int] = set()
    print(f"Compare: {da} vs {db} (tol={tol:.3f} deg, k_sigma={ksig:.2f})")
    try:
        za_raw = float(pa.get(("geometry", "sigma_zero_deg"), "") or 0) if ca == "True" else 0.0
    except (ValueError, TypeError):
        za_raw = 0.0
    try:
        zb_raw = float(pb.get(("geometry", "sigma_zero_deg"), "") or 0) if cb == "True" else 0.0
    except (ValueError, TypeError):
        zb_raw = 0.0
    za = za_raw if math.isfinite(za_raw) else 0.0
    zb = zb_raw if math.isfinite(zb_raw) else 0.0
    for _, i, j in pairs:
        if i in useda or j in usedb: continue
        useda.add(i); usedb.add(j)
        ra, rb = a[i], b[j]
        try:
            a_fwhm, b_fwhm = float(ra['fwhm_deg']), float(rb['fwhm_deg'])
            d_fwhm = f"{a_fwhm - b_fwhm:+.4f}°" if math.isfinite(a_fwhm) and math.isfinite(b_fwhm) else "—"
        except (KeyError, ValueError, TypeError):
            d_fwhm = "—"
        try:
            a_eta, b_eta = float(ra['eta']), float(rb['eta'])
            d_eta = f"{a_eta - b_eta:+.3f}" if math.isfinite(a_eta) and math.isfinite(b_eta) else "—"
        except (KeyError, ValueError, TypeError):
            d_eta = "—"
        validated = (ra.get("sigma_validated") == "True" and ra.get("descriptive_only") == "False" and rb.get("sigma_validated") == "True" and rb.get("descriptive_only") == "False" and ra.get("sigma_two_theta") and rb.get("sigma_two_theta"))
        if validated:
            try:
                sa = float(ra["sigma_two_theta"])
                sb = float(rb["sigma_two_theta"])
                sigma = math.hypot(math.hypot(sa, za), math.hypot(sb, zb))
                valid_sigma = math.isfinite(sa) and math.isfinite(sb) and math.isfinite(sigma) and sigma > 0.0
            except (KeyError, ValueError, TypeError):
                sigma = 0.0
                valid_sigma = False
        else:
            sigma = 0.0
            valid_sigma = False
        if valid_sigma:
            z = abs(angle(ra) - angle(rb)) / sigma
            state = "MATCH_WITHIN_K_SIGMA" if z <= ksig else "SHIFT_EXCEEDS_K_SIGMA"
            note = f"z={z:.2f}"
        else:
            state = "RAW_DIFF_ONLY"
            note = "non-finite/zero sigma" if validated else "descriptive_only (σ unvalidated; k·σ test skipped)"
        print(f"Peak A#{ra.get('peak_index')} ({angle(ra):.4f}°) <-> B#{rb.get('peak_index')} ({angle(rb):.4f}°): Δ2θ={angle(ra)-angle(rb):+.4f}°, ΔFWHM={d_fwhm}, Δη={d_eta} | {state} ({note})")
    ua = [a[i].get("peak_index") for i in range(len(a)) if i not in useda]
    ub = [b[i].get("peak_index") for i in range(len(b)) if i not in usedb]
    if ua or ub: print(f"Unmatched peaks: A={ua}, B={ub}")
    keys = sorted({key for sec, key in set(pa) | set(pb) if sec == "gates" and key.endswith(".status")})
    for key in keys:
        va, vb = pa.get(("gates", key), "—"), pb.get(("gates", key), "—")
        if va != vb: print(f"Gate diff {key}: {va} -> {vb}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="xrd-toolkit")
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="Initialize calibration project")
    init.add_argument("project"); init.add_argument("--tube", default="cu", choices=tuple(_TUBE_WAVELENGTHS))
    init.add_argument("--standard", required=True); init.add_argument("--spec", required=True, choices=("lab6", "si640f")); init.add_argument("--a", type=float)
    kb = init.add_mutually_exclusive_group(); kb.add_argument("--kbeta-filtered", action="store_true"); kb.add_argument("--no-kbeta-filtered", action="store_true")
    init.add_argument("--quiet", action="store_true"); init.add_argument("--verbose", action="store_true")
    rec = sub.add_parser("recalibrate", help="Refresh calibration without changing config")
    rec.add_argument("project"); rec.add_argument("--standard", required=True); rec.add_argument("--spec", required=True, choices=("lab6", "si640f")); rec.add_argument("--a", type=float); rec.add_argument("--quiet", action="store_true"); rec.add_argument("--verbose", action="store_true")
    def analysis_flags(p: argparse.ArgumentParser, required: bool) -> None:
        p.add_argument("--project", required=required, default=None); p.add_argument("--out", required=True)
        p.add_argument("--tube", choices=tuple(_TUBE_WAVELENGTHS)); p.add_argument("--units-in", choices=("counts", "cps")); p.add_argument("--time-per-step", type=float)
        p.add_argument("--scan-status", choices=("raw", "smoothed", "unknown")); p.add_argument("--micro", action="store_true"); p.add_argument("--phase", default=None, help="Comma-separated target 2theta angles (deg) to include in --micro size/strain"); p.add_argument("--phase-tol", type=float, default=0.25, help="Matching tolerance in deg for --phase (default: 0.25)"); p.add_argument("--all-peaks", action="store_true", help="Allow --micro to use all peaks without --phase filtering"); p.add_argument("--diagnostics", action="store_true"); p.add_argument("--strict", action="store_true")
        kb_grp = p.add_mutually_exclusive_group(); kb_grp.add_argument("--kbeta-filtered", action="store_true"); kb_grp.add_argument("--no-kbeta-filtered", action="store_true")
        p.add_argument("--max-calibration-age-days", type=int, default=30); p.add_argument("--quiet", action="store_true"); p.add_argument("--verbose", action="store_true")
    analyze = sub.add_parser("analyze", help="Analyze one scan"); analyze.add_argument("scan"); analyze.add_argument("--standard"); analyze.add_argument("--spec", choices=("lab6", "si640f")); analyze.add_argument("--a", type=float); analysis_flags(analyze, False)
    batch = sub.add_parser("batch", help="Analyze scans in a directory"); batch.add_argument("scan_dir"); analysis_flags(batch, True)
    inspect = sub.add_parser("inspect", help="Inspect scan metadata and QC"); inspect.add_argument("scan")
    inspect.add_argument("--delimiter"); inspect.add_argument("--header-rows", type=int); inspect.add_argument("--x-col", type=int); inspect.add_argument("--y-col", type=int); inspect.add_argument("--encoding")
    report = sub.add_parser("report", help="Regenerate report from existing outputs"); report.add_argument("results_dir"); report.add_argument("--diagnostics", action="store_true")
    compare = sub.add_parser("compare", help="Compare two result directories"); compare.add_argument("dir_a"); compare.add_argument("dir_b"); compare.add_argument("--k-sigma", type=float, default=3.0); compare.add_argument("--tolerance-2theta", type=float, default=.25)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        handlers = {"init": _cmd_init, "recalibrate": _cmd_recalibrate, "analyze": _cmd_analyze,
                    "batch": _cmd_batch, "inspect": _cmd_inspect, "report": _cmd_report, "compare": _cmd_compare}
        return handlers[args.command](args)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 3
    except (_CLIArgOrInputError, GateHalt, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr); return 3
    except _CLICalibrationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr); return 4
    except (AssertionError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr); return 5
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if "args" in locals() and getattr(args, "verbose", False): traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
