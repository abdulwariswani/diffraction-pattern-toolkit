"""Stage 1: Flexible delimited-text ingestion, strict QC, SHA-256 provenance, and metadata resolution."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .config import (
    ExpectedScanSpec,
    GateRegistry,
    IngestionConfig,
    MetadataConfig,
    Provenance,
    ProvenanceEntry,
)

SUPPORTED_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {".txt", ".asc", ".csv", ".xy", ".dat"}
)

KNOWN_BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {".raw", ".brml", ".xrdml", ".ras", ".udf", ".bin", ".h5", ".hdf5", ".npz", ".npy"}
)

# Safe neutral defaults when neither header nor user config supplies metadata (Section A.4).
SAFE_DEFAULTS: dict[str, Any] = {
    "scan_processing_status": "unknown",
    "smoothing_method": None,
    "smoothing_params": None,
    "kalpha2_status": "unknown",
    "radiation": "unknown",
    "wavelength_angstrom": None,
    "k_alpha1_angstrom": None,
    "k_alpha2_angstrom": None,
    "k_alpha_ratio": None,
    "time_per_step_s": None,
    "intensity_units": "unknown",
    "step_size_deg": None,
    "scan_mode": "unknown",
    "slit_type": "auto",
    "divergence_slit_deg": None,
    "receiving_slit_mm": None,
    "tube_voltage_kv": None,
    "tube_current_ma": None,
    "goniometer_radius_mm": None,
    "temperature_k": None,
    "instrument": "unknown",
    "geometry": "unknown",
    "sample_name": None,
}

_NUMERIC_METADATA_FIELDS: frozenset[str] = frozenset(
    {
        "wavelength_angstrom",
        "k_alpha1_angstrom",
        "k_alpha2_angstrom",
        "k_alpha_ratio",
        "time_per_step_s",
        "step_size_deg",
        "divergence_slit_deg",
        "receiving_slit_mm",
        "tube_voltage_kv",
        "tube_current_ma",
        "goniometer_radius_mm",
        "temperature_k",
    }
)

_UNIT_ALIASES: dict[str, str] = {
    "cps": "cps",
    "c/s": "cps",
    "cts/s": "cps",
    "cts/sec": "cps",
    "count/s": "cps",
    "counts/s": "cps",
    "counts/sec": "cps",
    "counts per second": "cps",
    "count per second": "cps",
    "counts": "counts",
    "count": "counts",
    "cts": "counts",
    "total counts": "counts",
    "net counts": "net_counts",
    "a.u.": "arbitrary",
    "au": "arbitrary",
    "arb": "arbitrary",
    "arb. units": "arbitrary",
    "arbitrary": "arbitrary",
}

_HEADER_KEY_MAP: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"^(?:k\s*[- ]?\s*alpha\s*2\s*(?:status|processing)|ka2\s*status)$", re.I),
        "kalpha2_status",
    ),
    (re.compile(r"^(?:radiation|anode|target|x[- ]?ray\s+source)$", re.I), "radiation"),
    (re.compile(r"^(?:wavelength|lambda|λ)$", re.I), "wavelength_angstrom"),
    (re.compile(r"^(?:k[- ]?alpha\s*1|kα1|lambda\s*1|wavelength\s*1)$", re.I), "k_alpha1_angstrom"),
    (re.compile(r"^(?:k[- ]?alpha\s*2|kα2|lambda\s*2|wavelength\s*2)$", re.I), "k_alpha2_angstrom"),
    (re.compile(r"^(?:k[- ]?alpha\s*ratio|kα\s*ratio|i2/i1|alpha2/alpha1)$", re.I), "k_alpha_ratio"),
    (
        re.compile(r"^(?:time\s*per\s*step|step\s*time|dwell\s*time|counting\s*time|count\s*time|exposure)$", re.I),
        "time_per_step_s",
    ),
    (re.compile(r"^(?:intensity\s*units?|y[- ]?units?|units?)$", re.I), "intensity_units"),
    (re.compile(r"^(?:step\s*size|step|increment|delta\s*2?theta)$", re.I), "step_size_deg"),
    (re.compile(r"^(?:scan\s*mode|scan\s*type|mode)$", re.I), "scan_mode"),
    (re.compile(r"^(?:slit\s*type|slit\s*mode)$", re.I), "slit_type"),
    (re.compile(r"^(?:divergence\s*slit|ds)$", re.I), "divergence_slit_deg"),
    (re.compile(r"^(?:receiving\s*slit|rs)$", re.I), "receiving_slit_mm"),
    (re.compile(r"^(?:tube\s*voltage|voltage|kv)$", re.I), "tube_voltage_kv"),
    (re.compile(r"^(?:tube\s*current|current|ma)$", re.I), "tube_current_ma"),
    (re.compile(r"^(?:goniometer\s*radius|radius)$", re.I), "goniometer_radius_mm"),
    (re.compile(r"^(?:temperature|temp)$", re.I), "temperature_k"),
    (re.compile(r"^(?:instrument|diffractometer)$", re.I), "instrument"),
    (re.compile(r"^(?:geometry)$", re.I), "geometry"),
    (re.compile(r"^(?:sample|sample\s*name|sample\s*id)$", re.I), "sample_name"),
]

_FLOAT_WITH_UNIT_RE = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(?:\s*(.*?))?\s*$"
)
_DECIMAL_COMMA_FLOAT_RE = re.compile(
    r"^[+-]?(?:\d+,\d+|\d+,\d*[eE][+-]?\d+)$"
)
_KEY_UNIT_RE = re.compile(r"^(.*?)\s*[\(\[]\s*([^)\]]+?)\s*[\)\]]\s*$")
_COLUMN_UNIT_RE = re.compile(
    r"(?:intensity|counts?|cts|y)\s*[\(\[]\s*([^)\]]+?)\s*[\)\]]", re.I
)
_KV_SPLIT_RE = re.compile(r"^\s*([^:=]+?)\s*[:=]\s*(.+?)\s*$")
_LEADING_COMMENT_RE = re.compile(r"^(?://|[#!*;])+\s*")

# Unit conversion factors to canonical field units (multiplicative; temperature handled separately).
_LINEAR_UNIT_FACTORS: dict[str, dict[str, float]] = {
    "wavelength_angstrom": {
        "a": 1.0,
        "å": 1.0,
        "ang": 1.0,
        "angstrom": 1.0,
        "angstroms": 1.0,
        "ångström": 1.0,
        "nm": 10.0,
        "pm": 0.01,
    },
    "k_alpha1_angstrom": {
        "a": 1.0,
        "å": 1.0,
        "ang": 1.0,
        "angstrom": 1.0,
        "angstroms": 1.0,
        "ångström": 1.0,
        "nm": 10.0,
        "pm": 0.01,
    },
    "k_alpha2_angstrom": {
        "a": 1.0,
        "å": 1.0,
        "ang": 1.0,
        "angstrom": 1.0,
        "angstroms": 1.0,
        "ångström": 1.0,
        "nm": 10.0,
        "pm": 0.01,
    },
    "time_per_step_s": {
        "s": 1.0,
        "sec": 1.0,
        "secs": 1.0,
        "second": 1.0,
        "seconds": 1.0,
        "ms": 1e-3,
        "msec": 1e-3,
        "millisecond": 1e-3,
        "milliseconds": 1e-3,
        "us": 1e-6,
        "µs": 1e-6,
        "μs": 1e-6,
        "min": 60.0,
        "mins": 60.0,
        "minute": 60.0,
        "minutes": 60.0,
    },
    "step_size_deg": {
        "deg": 1.0,
        "°": 1.0,
        "degree": 1.0,
        "degrees": 1.0,
        "rad": 180.0 / math.pi,
        "radian": 180.0 / math.pi,
        "radians": 180.0 / math.pi,
        "mrad": (180.0 / math.pi) * 1e-3,
    },
    "divergence_slit_deg": {
        "deg": 1.0,
        "°": 1.0,
        "degree": 1.0,
        "degrees": 1.0,
        "rad": 180.0 / math.pi,
        "radian": 180.0 / math.pi,
        "radians": 180.0 / math.pi,
        "mrad": (180.0 / math.pi) * 1e-3,
    },
    "receiving_slit_mm": {
        "mm": 1.0,
        "cm": 10.0,
        "m": 1000.0,
        "um": 1e-3,
        "µm": 1e-3,
        "μm": 1e-3,
    },
    "goniometer_radius_mm": {
        "mm": 1.0,
        "cm": 10.0,
        "m": 1000.0,
        "um": 1e-3,
        "µm": 1e-3,
        "μm": 1e-3,
    },
    "tube_voltage_kv": {
        "kv": 1.0,
        "v": 1e-3,
    },
    "tube_current_ma": {
        "ma": 1.0,
        "a": 1000.0,
        "ua": 1e-3,
        "µa": 1e-3,
        "μa": 1e-3,
    },
    "k_alpha_ratio": {
        "": 1.0,
        "ratio": 1.0,
    },
}

_TEMP_UNIT_ALIASES: dict[str, str] = {
    "k": "k",
    "kelvin": "k",
    "c": "c",
    "°c": "c",
    "degc": "c",
    "deg c": "c",
    "celsius": "c",
    "f": "f",
    "°f": "f",
    "degf": "f",
    "deg f": "f",
    "fahrenheit": "f",
}


@dataclass(frozen=True)
class QCSummary:
    """Summary statistics computed from validated scan arrays."""

    data_range: Tuple[float, float]
    delta_median: float
    step_dev: float
    n_pts: int
    i_max: float
    n_bg: float
    sigma_bg: Optional[float]
    sigma_bg_basis: str = "not_applicable"


@dataclass(frozen=True)
class ScanData:
    """Immutable Stage 1 output carrying frozen raw arrays, hashes, and provenance."""

    path: Path
    raw_x: np.ndarray
    raw_y: np.ndarray
    raw_sha256: str
    file_sha256: str
    detected_delimiter: str
    header_rows: int
    x_col: int
    y_col: int
    raw_header_lines: tuple[str, ...]
    header_metadata: Mapping[str, Any]
    metadata: Mapping[str, Any]
    provenance: Mapping[str, ProvenanceEntry]
    qc_summary: QCSummary
    gate_records: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    detected_encoding: str = "utf-8-sig"
    decimal_separator: str = "."


@dataclass(frozen=True)
class ParsedHeaderMetadata:
    """Processing status explicitly described by the text header."""

    scan_processing_status: str = "unknown"
    smoothing_method: Optional[str] = None
    smoothing_params: Optional[tuple[tuple[str, str], ...]] = None
    status_source: str = "none"
    warnings: tuple[str, ...] = ()


def sha256_arrays(raw_x: np.ndarray, raw_y: np.ndarray) -> str:
    """Compute a deterministic SHA-256 hex digest over ``(raw_x, raw_y)``."""
    x_arr = np.ascontiguousarray(raw_x, dtype="<f8")
    y_arr = np.ascontiguousarray(raw_y, dtype="<f8")

    hasher = hashlib.sha256()
    hasher.update(f"x:{x_arr.ndim}:{x_arr.shape};".encode("ascii"))
    hasher.update(x_arr.tobytes())
    hasher.update(f"|y:{y_arr.ndim}:{y_arr.shape};".encode("ascii"))
    hasher.update(y_arr.tobytes())
    return hasher.hexdigest()


def freeze_raw_arrays(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Copy raw 1-D arrays into read-only float64 NumPy arrays and compute SHA-256."""
    raw_x = np.array(x, dtype=np.float64, copy=True)
    raw_y = np.array(y, dtype=np.float64, copy=True)
    raw_x.setflags(write=False)
    raw_y.setflags(write=False)
    return raw_x, raw_y, sha256_arrays(raw_x, raw_y)


def verify_raw_integrity(scan: ScanData) -> None:
    """
    Pipeline-exit assertion verifying raw arrays were never altered.

    Raises:
        RuntimeError: If the recomputed SHA-256 digest does not match ``scan.raw_sha256``.
    """
    current_hash = sha256_arrays(scan.raw_x, scan.raw_y)
    if current_hash != scan.raw_sha256:
        raise RuntimeError(
            "Raw arrays mutated during run: "
            f"expected sha256={scan.raw_sha256}, got {current_hash}"
        )


def _normalize_intensity_units(raw_value: Any) -> str:
    text = str(raw_value).strip()
    lowered = text.lower()
    return _UNIT_ALIASES.get(lowered, text)


def _convert_numeric_unit(field_name: str, val: float, unit_text: str) -> float:
    norm_unit = unit_text.strip().lower().rstrip(".")
    if not norm_unit:
        return val
    if field_name == "temperature_k":
        temp_unit = _TEMP_UNIT_ALIASES.get(norm_unit)
        if temp_unit is None:
            raise ValueError(
                f"Metadata field '{field_name}' has unrecognized unit {unit_text!r}."
            )
        if temp_unit == "k":
            return val
        if temp_unit == "c":
            return val + 273.15
        return (val - 32.0) * (5.0 / 9.0) + 273.15
    unit_map = _LINEAR_UNIT_FACTORS.get(field_name)
    if unit_map is not None:
        factor = unit_map.get(norm_unit)
        if factor is None:
            raise ValueError(
                f"Metadata field '{field_name}' has unrecognized unit {unit_text!r}."
            )
        return val * factor
    return val


def _parse_numeric_metadata(
    field_name: str, raw_value: Any, *, key_unit: str = ""
) -> float:
    if isinstance(raw_value, bool):
        raise ValueError(
            f"Metadata field '{field_name}' expects a finite number, got bool {raw_value!r}."
        )
    unit_text = key_unit.strip()
    if isinstance(raw_value, (int, float)):
        val = float(raw_value)
    else:
        match = _FLOAT_WITH_UNIT_RE.match(str(raw_value))
        if not match:
            raise ValueError(
                f"Metadata field '{field_name}' expects a numeric value, got {raw_value!r}."
            )
        val = float(match.group(1))
        val_unit = (match.group(2) or "").strip()
        if val_unit and unit_text:
            # Allow redundant matching units (e.g. "Time per step (s): 0.5 s"); reject conflicts.
            converted_key = _convert_numeric_unit(field_name, 1.0, unit_text)
            converted_val = _convert_numeric_unit(field_name, 1.0, val_unit)
            if not math.isclose(converted_key, converted_val, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(
                    f"Metadata field '{field_name}' has conflicting units: "
                    f"key {unit_text!r} vs value {val_unit!r}."
                )
            unit_text = val_unit
        elif val_unit:
            unit_text = val_unit
    if not math.isfinite(val):
        raise ValueError(
            f"Metadata field '{field_name}' must be finite, got {val!r}."
        )
    val = _convert_numeric_unit(field_name, val, unit_text)
    if not math.isfinite(val):
        raise ValueError(
            f"Metadata field '{field_name}' must be finite after unit conversion, got {val!r}."
        )
    if val < 0:
        raise ValueError(
            f"Metadata field '{field_name}' must be non-negative, got {val!r}."
        )
    return val


def _check_text_file(
    file_path: Path, file_bytes: bytes, encoding: Optional[str]
) -> tuple[str, str]:
    ext = file_path.suffix.lower()
    if ext in KNOWN_BINARY_EXTENSIONS:
        raise ValueError(
            f"Unsupported binary XRD format '{file_path.suffix}' for '{file_path}'. "
            f"Supported delimited-text formats: {sorted(SUPPORTED_TEXT_EXTENSIONS)}."
        )
    if ext not in SUPPORTED_TEXT_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{file_path.suffix}' for '{file_path}'. "
            f"Supported delimited-text formats: {sorted(SUPPORTED_TEXT_EXTENSIONS)}."
        )

    # Reject obvious binary payloads instead of guessing encodings or binary layouts.
    if b"\x00" in file_bytes:
        raise ValueError(
            f"File '{file_path}' contains null bytes and appears to be binary, "
            "not a delimited-text scan."
        )

    sample = file_bytes[:4096]
    if sample:
        non_text = sum(
            1 for b in sample if b < 9 or (13 < b < 32 and b != 27)
        )
        if non_text / len(sample) > 0.05:
            raise ValueError(
                f"File '{file_path}' contains excessive binary control bytes "
                "and cannot be parsed as delimited text."
            )

    if encoding is not None:
        try:
            return file_bytes.decode(encoding), encoding
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"File '{file_path}' could not be decoded as '{encoding}' text "
                f"(byte offset {exc.start}): {exc.reason}"
            ) from exc

    # Auto mode: prefer UTF-8 (with optional BOM), then CP1252 for legacy exports (° ± Å µ).
    last_exc: Optional[UnicodeDecodeError] = None
    for candidate_encoding in ("utf-8-sig", "cp1252"):
        try:
            return file_bytes.decode(candidate_encoding), candidate_encoding
        except UnicodeDecodeError as exc:
            last_exc = exc
    assert last_exc is not None
    raise ValueError(
        f"File '{file_path}' could not be decoded as UTF-8 or CP1252 text "
        f"(byte offset {last_exc.start}): {last_exc.reason}. "
        "Supply encoding explicitly if the file uses another text encoding."
    ) from last_exc


def _split_line(line: str, delimiter: str) -> list[str]:
    if delimiter == "whitespace":
        return line.strip().split()
    if len(delimiter) == 1 and '"' in line:
        try:
            row = next(csv.reader([line], delimiter=delimiter, skipinitialspace=True))
            return [part.strip() for part in row]
        except csv.Error:
            pass
    return [part.strip() for part in line.split(delimiter)]


def _parse_float_token(token: str, decimal_separator: str) -> float:
    text = token.strip()
    if decimal_separator == ",":
        if "." in text:
            raise ValueError(f"Unexpected '.' with decimal_separator=',': {token!r}")
        if "," in text:
            text = text.replace(",", ".")
    return float(text)


def _normalize_delimiter_override(delimiter: str) -> str:
    if delimiter == "":
        raise ValueError("delimiter must be a non-empty string or None.")
    if delimiter in {"whitespace", r"\s+"}:
        return "whitespace"
    if delimiter == r"\t":
        return "\t"
    return delimiter


def _is_comment_line(
    stripped: str,
    comment_prefixes: Sequence[str],
    delimiter: Optional[str],
) -> bool:
    for prefix in comment_prefixes:
        if prefix == ";" and delimiter == ";":
            continue
        if stripped.startswith(prefix):
            return True
    return False


def _line_is_numeric_pair(
    line: str,
    delimiter: str,
    x_col: int,
    y_col: int,
    decimal_separator: str = ".",
) -> bool:
    parts = _split_line(line, delimiter)
    if max(x_col, y_col) >= len(parts):
        return False
    try:
        _parse_float_token(parts[x_col], decimal_separator)
        _parse_float_token(parts[y_col], decimal_separator)
        return True
    except ValueError:
        return False


def _detect_decimal_separator(
    lines: Sequence[str],
    *,
    delimiter: str,
    header_rows: Optional[int],
    x_col: int,
    y_col: int,
    comment_prefixes: Sequence[str],
) -> str:
    """Auto-detect decimal separator ('.' or ',') for non-comma delimiters."""
    if delimiter == ",":
        return "."
    start_idx = header_rows if header_rows is not None else 0
    dot_hits = 0
    comma_hits = 0
    seen = 0
    for raw_line in lines[start_idx:]:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if _is_comment_line(stripped, comment_prefixes, delimiter):
            continue
        parts = _split_line(raw_line, delimiter)
        if max(x_col, y_col) >= len(parts):
            continue
        tok_x, tok_y = parts[x_col], parts[y_col]
        if _DECIMAL_COMMA_FLOAT_RE.match(tok_x) or _DECIMAL_COMMA_FLOAT_RE.match(tok_y):
            if "." not in tok_x and "." not in tok_y:
                comma_hits += 1
        elif _line_is_numeric_pair(raw_line, delimiter, x_col, y_col, "."):
            if "." in tok_x or "." in tok_y:
                dot_hits += 1
        seen += 1
        if seen >= 25 and (comma_hits > 0 or dot_hits > 0):
            break
        if seen >= 200:
            break
    if comma_hits > 0 and dot_hits == 0:
        return ","
    return "."


def _detect_delimiter(
    lines: Sequence[str],
    *,
    header_rows: Optional[int],
    x_col: int,
    y_col: int,
    comment_prefixes: Sequence[str],
    decimal_separator: Optional[str] = None,
) -> str:
    """Auto-detect delimiter among tab, comma, semicolon, and whitespace."""
    start_idx = header_rows if header_rows is not None else 0
    candidate_lines: list[str] = []
    numeric_seen = 0
    for raw_line in lines[start_idx:]:
        stripped = raw_line.strip()
        if not stripped:
            continue
        # Only skip unambiguous comment prefixes during detection so ';' CSVs still work.
        if _is_comment_line(
            stripped, [p for p in comment_prefixes if p != ";"], None
        ):
            continue
        candidate_lines.append(stripped)
        if any(
            (d == "whitespace" or d in stripped)
            and any(
                _line_is_numeric_pair(stripped, d, x_col, y_col, dec)
                for dec in (
                    (decimal_separator,)
                    if decimal_separator is not None
                    else ((".") if d == "," else (".", ","))
                )
            )
            for d in ("\t", ",", ";", "whitespace")
        ):
            numeric_seen += 1
            if numeric_seen >= 25:
                break
        elif len(candidate_lines) >= 500:
            break

    if not candidate_lines:
        raise ValueError("Cannot detect delimiter: file contains no data lines.")

    # Score candidate delimiters by how many lines parse cleanly as numeric (x, y) pairs.
    # Order prefers explicit delimiters before generic whitespace.
    candidates = ("\t", ",", ";", "whitespace")
    best_delim: Optional[str] = None
    best_score = (0, 0)

    for delim in candidates:
        dec_options = (
            (decimal_separator,)
            if decimal_separator is not None
            else ((".",) if delim == "," else (".", ","))
        )
        for dec in dec_options:
            numeric_hits = 0
            consistent_cols = 0
            col_counts: dict[int, int] = {}
            for line in candidate_lines:
                if delim != "whitespace" and delim not in line:
                    continue
                if _line_is_numeric_pair(line, delim, x_col, y_col, dec):
                    numeric_hits += 1
                    n_cols = len(_split_line(line, delim))
                    col_counts[n_cols] = col_counts.get(n_cols, 0) + 1
            if col_counts:
                consistent_cols = max(col_counts.values())
            score = (numeric_hits, consistent_cols)
            if score > best_score:
                best_score = score
                best_delim = delim

    if best_delim is None or best_score[0] == 0:
        raise ValueError(
            "Unable to auto-detect delimiter for numeric data columns "
            f"(x_col={x_col}, y_col={y_col}). Supply delimiter/header_rows explicitly."
        )
    return best_delim


def extract_header_metadata(header_lines: Sequence[str]) -> dict[str, Any]:
    """
    Extract explicit physical metadata from raw header lines without inventing defaults.

    Only fields actually present in the header text are returned.
    """
    extracted: dict[str, Any] = {}

    for raw_line in header_lines:
        cleaned = _LEADING_COMMENT_RE.sub("", raw_line.strip()).strip()
        if not cleaned:
            continue

        # Check column-header unit hints such as "2theta, intensity (cps)".
        if "intensity_units" not in extracted:
            unit_match = _COLUMN_UNIT_RE.search(cleaned)
            if unit_match:
                candidate_unit = _normalize_intensity_units(unit_match.group(1))
                if candidate_unit.lower() in set(_UNIT_ALIASES.values()):
                    extracted["intensity_units"] = candidate_unit

        kv_match = _KV_SPLIT_RE.match(cleaned)
        if not kv_match:
            continue

        key_raw, val_raw = kv_match.group(1).strip(), kv_match.group(2).strip()
        if not val_raw:
            continue

        key_unit = ""
        key_base = key_raw
        key_unit_match = _KEY_UNIT_RE.match(key_raw)
        if key_unit_match:
            key_base = key_unit_match.group(1).strip()
            key_unit = key_unit_match.group(2).strip()

        for pattern, canonical_name in _HEADER_KEY_MAP:
            if pattern.match(key_raw) or pattern.match(key_base):
                if canonical_name in extracted:
                    break
                if canonical_name in _NUMERIC_METADATA_FIELDS:
                    try:
                        extracted[canonical_name] = _parse_numeric_metadata(
                            canonical_name, val_raw, key_unit=key_unit
                        )
                    except ValueError:
                        # Leave unparseable or unknown-unit header values unset rather than fabricating them.
                        pass
                elif canonical_name == "intensity_units":
                    extracted[canonical_name] = _normalize_intensity_units(val_raw)
                else:
                    extracted[canonical_name] = val_raw
                break

    processing = parse_processing_metadata(header_lines)
    if processing.scan_processing_status != "unknown":
        extracted["scan_processing_status"] = processing.scan_processing_status
        extracted["smoothing_method"] = processing.smoothing_method
        extracted["smoothing_params"] = processing.smoothing_params
    return extracted


def parse_processing_metadata(header_lines: Sequence[str]) -> ParsedHeaderMetadata:
    """Parse explicit raw/smoothing/rebinning statements without guessing from data."""
    text = "\n".join(str(line) for line in header_lines)
    low = text.lower()
    explicit_unsmoothed = re.search(
        r"\b(?:un[- ]?smoothed|not\s+smoothed)\b", low
    )
    explicit_smoothing_off = re.search(
        r"\b(?:smoothed|smoothing)\s*[:=]\s*(?:false|off|none|disabled|no)\b",
        low,
    )
    raw_match = re.search(r"\braw(?:\s+(?:scan|data))?\b", low)
    smooth_match: Optional[tuple[str, str]] = None
    for pattern, method in (
        (r"\bsavitzky[ -]?golay\b", "Savitzky-Golay"),
        (r"\bboxcar\b", "boxcar"),
        (r"\bmoving\s+average\b", "moving average"),
        (r"\bsmoothed\b", "unknown_smoothed"),
        (r"\bsmoothing\s*(?:applied|enabled|on)\b", "unknown_smoothed"),
        (r"\bsmoothing\s*[:=]\s*(?:true|yes|on)\b", "unknown_smoothed"),
    ):
        match = re.search(pattern, low)
        if match:
            smooth_match = (match.group(0), method)
            break
    rebin_match = re.search(r"\b(rebinned|rebin(?:ning)?|interpolated)\b", low)

    # Explicit processing flags take precedence over method names mentioned elsewhere.
    if explicit_unsmoothed or explicit_smoothing_off:
        return ParsedHeaderMetadata(scan_processing_status="raw", status_source="parsed_header")
    if smooth_match is not None:
        _, method = smooth_match
        params: list[tuple[str, str]] = []
        for line in text.splitlines():
            for key, value in re.findall(
                r"\b(window|poly(?:nomial)?\s*order|degree|passes|factor)\s*[:=]\s*([^,;\s]+)",
                line,
                flags=re.I,
            ):
                params.append((re.sub(r"\s+", "_", key.lower()), value.strip()))
        return ParsedHeaderMetadata(
            scan_processing_status="smoothed",
            smoothing_method=method,
            smoothing_params=tuple(params) or None,
            status_source="parsed_header",
        )
    if rebin_match is not None:
        return ParsedHeaderMetadata(
            scan_processing_status="rebinned", status_source="parsed_header"
        )
    if raw_match is not None:
        return ParsedHeaderMetadata(scan_processing_status="raw", status_source="parsed_header")
    return ParsedHeaderMetadata()


def resolve_metadata_and_safe_defaults(
    header_metadata: Mapping[str, Any],
    metadata_config: Optional[MetadataConfig] = None,
) -> tuple[dict[str, Any], dict[str, ProvenanceEntry]]:
    """
    Resolve acquisition metadata with decoupled safe defaults and provenance tags (Section A.4).

    Precedence order:
      1. ``user_configured`` (explicit user override)
      2. ``parsed_header``   (extracted from file header)
      3. ``user_assumed``    (explicit user assumption fallback)
      4. ``unknown_skipped`` (neutral safe default: ``None``, ``"unknown"``, or ``"auto"``)
    """
    configured = dict(metadata_config.configured) if metadata_config else {}
    assumed = dict(metadata_config.assumed) if metadata_config else {}
    if metadata_config is not None:
        # The dedicated fields are the single public override path; legacy mapping
        # values remain accepted for compatibility when no dedicated value is set.
        if metadata_config.scan_processing_status != "unknown":
            configured["scan_processing_status"] = metadata_config.scan_processing_status
        if metadata_config.smoothing_method is not None:
            configured["smoothing_method"] = metadata_config.smoothing_method
        if metadata_config.smoothing_params is not None:
            configured["smoothing_params"] = metadata_config.smoothing_params

    all_fields: list[str] = list(SAFE_DEFAULTS.keys())
    for mapping in (header_metadata, configured, assumed):
        for key in mapping:
            if key not in SAFE_DEFAULTS and key not in all_fields:
                all_fields.append(key)

    resolved: dict[str, Any] = {}
    provenance: dict[str, ProvenanceEntry] = {}

    for field_name in all_fields:
        default_val = SAFE_DEFAULTS.get(field_name, None)

        if (
            field_name == "scan_processing_status"
            and configured.get(field_name, "unknown") == "unknown"
            and header_metadata.get(field_name) in {"raw", "smoothed", "rebinned"}
        ):
            val = header_metadata[field_name]
            prov = Provenance.PARSED_HEADER
            detail = "Explicit processing status extracted from file header"
        elif field_name == "scan_processing_status" and configured.get(field_name) == "unknown":
            val = "unknown"
            prov = Provenance.UNKNOWN_SKIPPED
            detail = "Processing status not provided; no raw-data assumption made"
        elif field_name in configured and configured[field_name] is not None:
            raw_val = configured[field_name]
            val = _coerce_metadata_field(field_name, raw_val)
            detail = "Explicit user configuration"
            if field_name in header_metadata and header_metadata[field_name] != val:
                detail = (
                    "Explicit user configuration "
                    f"(overrode header value {header_metadata[field_name]!r})"
                )
                if field_name == "scan_processing_status":
                    detail += "; METADATA_OVERRIDE_CONFLICT"
            prov = Provenance.USER_CONFIGURED
        elif field_name in header_metadata and header_metadata[field_name] is not None:
            val = _coerce_metadata_field(field_name, header_metadata[field_name])
            prov = Provenance.PARSED_HEADER
            detail = "Extracted from file header"
        elif field_name in assumed and assumed[field_name] is not None:
            val = _coerce_metadata_field(field_name, assumed[field_name])
            prov = Provenance.USER_ASSUMED
            detail = "Explicit user assumption fallback (missing from header)"
        else:
            val = default_val
            prov = Provenance.UNKNOWN_SKIPPED
            detail = f"Not provided; safe neutral default {default_val!r} retained"

        resolved[field_name] = val
        provenance[field_name] = ProvenanceEntry(
            field_name=field_name,
            value=val,
            provenance=prov,
            source_detail=detail,
        )

    return resolved, provenance


def _coerce_metadata_field(field_name: str, value: Any) -> Any:
    if field_name == "scan_processing_status":
        if value not in {"raw", "smoothed", "rebinned", "unknown"}:
            raise ValueError(f"Invalid scan_processing_status={value!r}.")
        return value
    if field_name == "smoothing_params":
        if value is None:
            return None
        return tuple((str(key), str(item)) for key, item in value)
    if field_name == "kalpha2_status":
        normalized = re.sub(r"[\s-]+", "_", str(value).strip().lower())
        aliases = {
            "yes": "present",
            "true": "present",
            "enabled": "present",
            "present": "present",
            "doublet": "doublet",
            "no": "absent",
            "false": "absent",
            "disabled": "absent",
            "absent": "absent",
            "monochromatic": "monochromatic",
            "stripped": "stripped",
            "already_stripped": "already_stripped",
            "unknown": "unknown",
            "none": "unknown",
        }
        if normalized not in aliases:
            raise ValueError(f"Invalid kalpha2_status={value!r}.")
        return aliases[normalized]
    if field_name in _NUMERIC_METADATA_FIELDS:
        return _parse_numeric_metadata(field_name, value)
    if field_name == "intensity_units":
        return _normalize_intensity_units(value)
    return value


def _coerce_expected_spec(
    expected_scan_spec: Optional[Union[ExpectedScanSpec, Mapping[str, Any]]]
) -> Optional[ExpectedScanSpec]:
    if expected_scan_spec is None:
        return None
    if isinstance(expected_scan_spec, ExpectedScanSpec):
        expected_scan_spec.validate()
        return expected_scan_spec
    if isinstance(expected_scan_spec, Mapping):
        spec = ExpectedScanSpec(
            x_min_exp=float(expected_scan_spec["x_min_exp"]),
            x_max_exp=float(expected_scan_spec["x_max_exp"]),
            delta_exp=float(expected_scan_spec["delta_exp"]),
            tolerance=float(expected_scan_spec.get("tolerance", 1e-4)),
        )
        return spec
    raise TypeError(
        "expected_scan_spec must be an ExpectedScanSpec, mapping, or None."
    )


def evaluate_ingestion_gates(
    x: np.ndarray,
    y: np.ndarray,
    *,
    expected_scan_spec: Optional[Union[ExpectedScanSpec, Mapping[str, Any]]] = None,
    registry: Optional[GateRegistry] = None,
    counts_confirmed: bool = False,
) -> QCSummary:
    """
    Compute summary metrics and run Stage 1 gates S1-G1..S1-G3 when a spec is supplied.

    ``sigma_bg`` is only computed using Poisson statistics (``sqrt(n_bg)``) when
    ``counts_confirmed`` is True (i.e., intensity units are confirmed as ``"counts"``).

    Gates:
      S1-G1: Expected point count (inclusive endpoints)
      S1-G2: Uniform step spacing relative to ``spec.delta_exp``
      S1-G3: Expected endpoint range within tolerance
    """
    deltas = np.diff(x)
    delta_median = float(np.median(deltas))
    step_dev = float(np.max(np.abs(deltas - delta_median)))

    data_range = (float(x.min()), float(x.max()))
    n_pts = int(len(x))
    i_max = float(np.max(y))
    n_bg = float(np.median(y))
    if counts_confirmed:
        sigma_bg: Optional[float] = float(math.sqrt(n_bg))
        sigma_bg_basis = "poisson_counts"
    else:
        sigma_bg = None
        sigma_bg_basis = "not_applicable_unconfirmed_or_non_counts"

    summary = QCSummary(
        data_range=data_range,
        delta_median=delta_median,
        step_dev=step_dev,
        n_pts=n_pts,
        i_max=i_max,
        n_bg=n_bg,
        sigma_bg=sigma_bg,
        sigma_bg_basis=sigma_bg_basis,
    )

    spec = _coerce_expected_spec(expected_scan_spec)
    active_registry = registry if registry is not None else GateRegistry()

    if active_registry.verbose:
        sigma_str = f"{sigma_bg:.2f}" if sigma_bg is not None else "N/A"
        print(
            f"Record: Range={data_range}, Δ_median={delta_median:.4f}, "
            f"N_pts={n_pts}, I_max={i_max}, "
            f"N_bg={n_bg:.2f}, σ_bg={sigma_str}\n"
        )

    if spec is None:
        return summary

    n_exp = int(np.round((spec.x_max_exp - spec.x_min_exp) / spec.delta_exp)) + 1

    active_registry.gate(
        "S1-G1",
        "Check Expected Points",
        n_pts,
        f"== {n_exp}",
        n_pts == n_exp,
        f"Point count mismatch. Got {n_pts}, expected {n_exp}.",
    )

    spec_step_dev = float(np.max(np.abs(deltas - spec.delta_exp)))
    active_registry.gate(
        "S1-G2",
        "Check Step Uniformity",
        f"{spec_step_dev:.2e}",
        f"<= {spec.tolerance}",
        spec_step_dev <= spec.tolerance,
        f"Step deviation {spec_step_dev} from expected step {spec.delta_exp} "
        f"exceeds resolution tolerance {spec.tolerance}.",
    )

    range_dev = max(
        abs(data_range[0] - spec.x_min_exp),
        abs(data_range[1] - spec.x_max_exp),
    )
    active_registry.gate(
        "S1-G3",
        "Check Scan Range",
        f"[{data_range[0]:.6g}, {data_range[1]:.6g}]",
        f"[{spec.x_min_exp:.6g}, {spec.x_max_exp:.6g}] ± {spec.tolerance}",
        range_dev <= spec.tolerance,
        f"Range endpoints differ by at most {range_dev:.6g}; allowed {spec.tolerance}.",
    )

    return summary


def ingest_scan(
    path: Union[str, Path],
    *,
    delimiter: Optional[str] = None,
    header_rows: Optional[int] = None,
    x_col: Optional[int] = None,
    y_col: Optional[int] = None,
    expected_scan_spec: Optional[Union[ExpectedScanSpec, Mapping[str, Any]]] = None,
    metadata_config: Optional[MetadataConfig] = None,
    ingestion_config: Optional[IngestionConfig] = None,
    registry: Optional[GateRegistry] = None,
    encoding: Optional[str] = None,
    decimal_separator: Optional[str] = None,
    min_points: Optional[int] = None,
) -> ScanData:
    """
    Ingest a delimited-text XRD scan (.txt, .asc, .csv, .xy, .dat) with strict QC.

    Executes Steps 1–4 of Stage 1:
      1. Parse delimited text (auto-detecting delimiter/decimal/header or applying overrides).
      2. Enforce strict QC (N >= 10 finite rows, strictly increasing 2θ, y >= 0) and
         run formal S1-G1..S1-G3 gates when ``expected_scan_spec`` is supplied.
      3. Freeze raw arrays immutably and compute SHA-256 provenance digest.
      4. Resolve acquisition metadata with decoupled safe defaults and provenance tags.
    """
    cfg = ingestion_config if ingestion_config is not None else IngestionConfig()
    eff_delim = delimiter if delimiter is not None else cfg.delimiter
    eff_header_rows = header_rows if header_rows is not None else cfg.header_rows
    eff_x_col = x_col if x_col is not None else (cfg.x_col if cfg.x_col is not None else 0)
    eff_y_col = y_col if y_col is not None else (cfg.y_col if cfg.y_col is not None else 1)
    eff_encoding = encoding if encoding is not None else cfg.encoding
    eff_decimal = (
        decimal_separator if decimal_separator is not None else cfg.decimal_separator
    )
    eff_min_points = min_points if min_points is not None else cfg.min_points
    eff_spec = expected_scan_spec if expected_scan_spec is not None else cfg.expected_scan_spec
    comment_prefixes = cfg.comment_prefixes

    if eff_delim is not None and eff_delim == "":
        raise ValueError("delimiter must be a non-empty string or None.")
    if eff_encoding is not None and eff_encoding == "":
        raise ValueError("encoding must be a non-empty string or None.")
    if eff_decimal not in {None, ".", ","}:
        raise ValueError(
            f"decimal_separator must be '.', ',', or None; got {eff_decimal!r}."
        )
    if eff_header_rows is not None and eff_header_rows < 0:
        raise ValueError(f"header_rows must be >= 0 or None; got {eff_header_rows}.")
    if eff_x_col < 0 or eff_y_col < 0:
        raise ValueError(
            f"x_col and y_col must be >= 0; got x_col={eff_x_col}, y_col={eff_y_col}."
        )
    if eff_x_col == eff_y_col:
        raise ValueError(f"x_col and y_col must be distinct; both are {eff_x_col}.")
    if eff_min_points < 10:
        raise ValueError(f"Strict QC requires min_points >= 10; got {eff_min_points}.")

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    file_bytes = file_path.read_bytes()
    file_sha256 = hashlib.sha256(file_bytes).hexdigest()
    text, detected_encoding = _check_text_file(file_path, file_bytes, eff_encoding)

    lines = text.splitlines()
    if not lines:
        raise ValueError(f"File '{file_path}' is empty.")

    if eff_delim is not None:
        active_delim = _normalize_delimiter_override(eff_delim)
    else:
        active_delim = _detect_delimiter(
            lines,
            header_rows=eff_header_rows,
            x_col=eff_x_col,
            y_col=eff_y_col,
            comment_prefixes=comment_prefixes,
            decimal_separator=eff_decimal,
        )

    if eff_decimal is not None:
        active_decimal = eff_decimal
    else:
        active_decimal = _detect_decimal_separator(
            lines,
            delimiter=active_delim,
            header_rows=eff_header_rows,
            x_col=eff_x_col,
            y_col=eff_y_col,
            comment_prefixes=comment_prefixes,
        )

    header_lines: list[str] = []
    x_list: list[float] = []
    y_list: list[float] = []
    data_line_nums: list[int] = []
    in_data = eff_header_rows is not None
    effective_header_count = eff_header_rows if eff_header_rows is not None else 0

    for line_num, raw_line in enumerate(lines, 1):
        if eff_header_rows is not None and line_num <= eff_header_rows:
            header_lines.append(raw_line)
            continue

        stripped = raw_line.strip()
        if not stripped:
            if not in_data:
                header_lines.append(raw_line)
                effective_header_count = line_num
            continue

        if _is_comment_line(stripped, comment_prefixes, active_delim):
            if not in_data:
                header_lines.append(raw_line)
                effective_header_count = line_num
            continue

        parts = _split_line(raw_line, active_delim)

        if not in_data:
            if _line_is_numeric_pair(
                raw_line, active_delim, eff_x_col, eff_y_col, active_decimal
            ):
                in_data = True
                effective_header_count = line_num - 1
            else:
                header_lines.append(raw_line)
                effective_header_count = line_num
                continue

        required_cols = max(eff_x_col, eff_y_col) + 1
        if len(parts) < required_cols:
            raise ValueError(
                f"Line {line_num}, column {required_cols}: expected at least "
                f"{required_cols} fields delimited by {active_delim!r}, "
                f"got {len(parts)}: '{stripped}'"
            )

        try:
            x_val = _parse_float_token(parts[eff_x_col], active_decimal)
        except ValueError as exc:
            raise ValueError(
                f"Line {line_num}, column {eff_x_col + 1}: non-numeric 2θ value "
                f"'{parts[eff_x_col]}' in line '{stripped}'"
            ) from exc

        try:
            y_val = _parse_float_token(parts[eff_y_col], active_decimal)
        except ValueError as exc:
            raise ValueError(
                f"Line {line_num}, column {eff_y_col + 1}: non-numeric intensity value "
                f"'{parts[eff_y_col]}' in line '{stripped}'"
            ) from exc

        if not math.isfinite(x_val):
            raise ValueError(
                f"Line {line_num}, column {eff_x_col + 1}: NaN or infinite 2θ value "
                f"({parts[eff_x_col]!r})."
            )
        if not math.isfinite(y_val):
            raise ValueError(
                f"Line {line_num}, column {eff_y_col + 1}: NaN or infinite intensity value "
                f"({parts[eff_y_col]!r})."
            )
        if y_val < 0:
            raise ValueError(
                f"Line {line_num}, column {eff_y_col + 1}: negative intensity value "
                f"({y_val})."
            )

        x_list.append(x_val)
        y_list.append(y_val)
        data_line_nums.append(line_num)

    # Strict QC: minimum finite row count.
    if len(x_list) < eff_min_points:
        raise ValueError(
            f"Strict QC failed for '{file_path}': expected at least {eff_min_points} "
            f"finite data rows, found {len(x_list)}."
        )

    # Strict QC: strictly increasing 2θ axis (no reversals or duplicate angles).
    x_arr = np.array(x_list, dtype=np.float64)
    diffs = np.diff(x_arr)
    if np.any(diffs <= 0):
        bad_idx = int(np.where(diffs <= 0)[0][0])
        line_a = data_line_nums[bad_idx]
        line_b = data_line_nums[bad_idx + 1]
        kind = "duplicate" if x_arr[bad_idx + 1] == x_arr[bad_idx] else "non-increasing"
        raise ValueError(
            f"Line {line_b}, column {eff_x_col + 1}: {kind} 2θ value "
            f"(line {line_a}: x={x_arr[bad_idx]}, line {line_b}: next={x_arr[bad_idx + 1]})."
        )

    # Step 4 (resolved before summary stats so σ_bg respects confirmed units):
    header_metadata = extract_header_metadata(header_lines)
    resolved_metadata, provenance = resolve_metadata_and_safe_defaults(
        header_metadata, metadata_config=metadata_config
    )
    units_entry = provenance.get("intensity_units")
    counts_confirmed = bool(
        units_entry is not None
        and units_entry.provenance
        in {
            Provenance.PARSED_HEADER,
            Provenance.USER_CONFIGURED,
            Provenance.USER_ASSUMED,
        }
        and resolved_metadata.get("intensity_units") == "counts"
    )

    # Step 2 (continued): summary statistics and formal S1-G1..S1-G3 gates.
    y_arr = np.array(y_list, dtype=np.float64)
    active_registry = registry if registry is not None else GateRegistry()
    qc_summary = evaluate_ingestion_gates(
        x_arr,
        y_arr,
        expected_scan_spec=eff_spec,
        registry=active_registry,
        counts_confirmed=counts_confirmed,
    )

    # Step 3: freeze raw arrays immutably & compute SHA-256 provenance hash.
    raw_x, raw_y, raw_sha256 = freeze_raw_arrays(x_arr, y_arr)

    return ScanData(
        path=file_path,
        raw_x=raw_x,
        raw_y=raw_y,
        raw_sha256=raw_sha256,
        file_sha256=file_sha256,
        detected_delimiter=active_delim,
        header_rows=effective_header_count,
        x_col=eff_x_col,
        y_col=eff_y_col,
        raw_header_lines=tuple(header_lines),
        header_metadata=MappingProxyType(header_metadata),
        metadata=MappingProxyType(resolved_metadata),
        provenance=MappingProxyType(provenance),
        qc_summary=qc_summary,
        gate_records=tuple(active_registry.to_dicts()),
        detected_encoding=detected_encoding,
        decimal_separator=active_decimal,
    )
