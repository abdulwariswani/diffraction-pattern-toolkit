"""Comprehensive tests for Stage 1 ingestion, QC gates, provenance, and preprocessing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from xrd_toolkit import (
    ExpectedScanSpec,
    GateHalt,
    GateRegistry,
    IngestionConfig,
    MetadataConfig,
    PreprocessingConfig,
    Provenance,
    ToolkitConfig,
    apply_optional_roi_and_unit_conversion,
    ingest_scan,
    parse_processing_metadata,
    resolve_metadata_and_safe_defaults,
    sha256_arrays,
    verify_raw_integrity,
)


def _write_scan_lines(
    path: Path,
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    sep: str = "\t",
    header: list[str] | None = None,
    extra_col: bool = False,
) -> Path:
    lines: list[str] = []
    if header:
        lines.extend(header)
    for i, (x, y) in enumerate(zip(xs, ys)):
        if extra_col:
            lines.append(f"{i}{sep}{x:.4f}{sep}{y:.2f}")
        else:
            lines.append(f"{x:.4f}{sep}{y:.2f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (["Processing: unsmoothed"], "raw"),
        (["Scan: unsmoothed"], "raw"),
        (["Smoothed: false"], "raw"),
        (["Smoothed = off"], "raw"),
        (["Smoothing: disabled"], "raw"),
        (["Smoothing: Savitzky-Golay"], "smoothed"),
    ],
)
def test_processing_metadata_parses_explicit_smoothing_flags(
    header: list[str], expected: str
) -> None:
    assert parse_processing_metadata(header).scan_processing_status == expected


class TestFlexibleIngestionFormats:
    @pytest.mark.parametrize(
        ("ext", "sep", "expected_delim"),
        [
            (".asc", "\t", "\t"),
            (".csv", ",", ","),
            (".txt", ";", ";"),
            (".xy", "  ", "whitespace"),
            (".dat", "\t", "\t"),
        ],
    )
    def test_auto_detects_supported_formats(
        self, tmp_path: Path, ext: str, sep: str, expected_delim: str
    ) -> None:
        xs = np.linspace(20.0, 22.0, 21)
        ys = np.linspace(100.0, 120.0, 21)
        path = _write_scan_lines(tmp_path / f"scan{ext}", xs, ys, sep=sep)

        reg = GateRegistry(verbose=False)
        scan = ingest_scan(path, registry=reg)

        assert scan.detected_delimiter == expected_delim
        assert scan.raw_x.shape == (21,)
        assert scan.raw_y.shape == (21,)
        np.testing.assert_allclose(scan.raw_x, xs)
        np.testing.assert_allclose(scan.raw_y, ys)

    def test_explicit_overrides_for_multi_column_and_header(self, tmp_path: Path) -> None:
        xs = np.linspace(30.0, 31.0, 11)
        ys = np.arange(10, 21, dtype=float)
        path = _write_scan_lines(
            tmp_path / "multi.csv",
            xs,
            ys,
            sep=",",
            header=["META ROW 1", "idx,two_theta,counts"],
            extra_col=True,
        )

        scan = ingest_scan(
            path,
            delimiter=",",
            header_rows=2,
            x_col=1,
            y_col=2,
            registry=GateRegistry(verbose=False),
        )

        assert scan.header_rows == 2
        assert scan.x_col == 1
        assert scan.y_col == 2
        np.testing.assert_allclose(scan.raw_x, xs)
        np.testing.assert_allclose(scan.raw_y, ys)

    def test_auto_detects_long_header_over_25_lines(self, tmp_path: Path) -> None:
        header = [f"Header line {i}" for i in range(35)]
        header.append("Wavelength: 1.5406")
        xs = np.linspace(10.0, 11.9, 20)
        ys = np.full(20, 50.0)
        path = _write_scan_lines(tmp_path / "long_hdr.txt", xs, ys, sep="\t", header=header)

        scan = ingest_scan(path, registry=GateRegistry(verbose=False))
        assert scan.header_rows == 36
        assert scan.metadata["wavelength_angstrom"] == pytest.approx(1.5406)

    def test_rejects_binary_extensions_and_null_bytes(self, tmp_path: Path) -> None:
        raw_path = tmp_path / "scan.raw"
        raw_path.write_bytes(b"\x00\x01\x02BINARY")
        with pytest.raises(ValueError, match="binary"):
            ingest_scan(raw_path, registry=GateRegistry(verbose=False))

        fake_asc = tmp_path / "corrupt.asc"
        fake_asc.write_bytes(b"30.0\t100\n\x00\x00\x00")
        with pytest.raises(ValueError, match="null bytes"):
            ingest_scan(fake_asc, registry=GateRegistry(verbose=False))


class TestStrictQCAndDiagnostics:
    def test_requires_at_least_10_rows(self, tmp_path: Path) -> None:
        xs = np.linspace(10.0, 10.8, 9)
        ys = np.ones(9) * 5.0
        path = _write_scan_lines(tmp_path / "short.asc", xs, ys)
        with pytest.raises(ValueError, match="at least 10"):
            ingest_scan(path, registry=GateRegistry(verbose=False))

    def test_rejects_duplicate_angle_with_line_and_col(self, tmp_path: Path) -> None:
        xs = np.array([10, 11, 12, 12, 13, 14, 15, 16, 17, 18, 19], dtype=float)
        ys = np.full_like(xs, 10.0)
        path = _write_scan_lines(tmp_path / "dup.asc", xs, ys, header=["# header"])
        with pytest.raises(ValueError, match=r"Line 5, column 1: duplicate"):
            ingest_scan(path, registry=GateRegistry(verbose=False))

    def test_rejects_reversal_with_line_and_col(self, tmp_path: Path) -> None:
        xs = np.array([10, 11, 12, 11.5, 13, 14, 15, 16, 17, 18, 19], dtype=float)
        ys = np.full_like(xs, 10.0)
        path = _write_scan_lines(tmp_path / "rev.asc", xs, ys)
        with pytest.raises(ValueError, match=r"Line 4, column 1: non-increasing"):
            ingest_scan(path, registry=GateRegistry(verbose=False))

    def test_rejects_negative_intensity_with_line_and_col(self, tmp_path: Path) -> None:
        xs = np.linspace(10.0, 20.0, 11)
        ys = np.full(11, 10.0)
        ys[3] = -1.5
        path = _write_scan_lines(tmp_path / "neg.asc", xs, ys, header=["# h1", "# h2"])
        with pytest.raises(ValueError, match=r"Line 6, column 2: negative intensity"):
            ingest_scan(path, registry=GateRegistry(verbose=False))

    def test_rejects_nan_and_inf_and_non_numeric(self, tmp_path: Path) -> None:
        base_lines = [f"{10 + i}\t100" for i in range(11)]

        nan_lines = list(base_lines)
        nan_lines[2] = "12\tnan"
        p_nan = tmp_path / "nan.asc"
        p_nan.write_text("\n".join(nan_lines), encoding="utf-8")
        with pytest.raises(ValueError, match=r"Line 3, column 2: NaN or infinite"):
            ingest_scan(p_nan, registry=GateRegistry(verbose=False))

        inf_lines = list(base_lines)
        inf_lines[4] = "inf\t100"
        p_inf = tmp_path / "inf.asc"
        p_inf.write_text("\n".join(inf_lines), encoding="utf-8")
        with pytest.raises(ValueError, match=r"Line 5, column 1: NaN or infinite"):
            ingest_scan(p_inf, registry=GateRegistry(verbose=False))

        bad_lines = list(base_lines)
        bad_lines[5] = "15\tabc"
        p_bad = tmp_path / "bad.asc"
        p_bad.write_text("\n".join(bad_lines), encoding="utf-8")
        with pytest.raises(ValueError, match=r"Line 6, column 2: non-numeric"):
            ingest_scan(p_bad, registry=GateRegistry(verbose=False))


class TestIngestionGatesAndThreadSafety:
    def test_gates_pass_with_matching_spec(self, tmp_path: Path) -> None:
        xs = np.round(np.arange(30.0, 30.20 + 1e-9, 0.01), 6)
        ys = np.full_like(xs, 100.0)
        path = _write_scan_lines(tmp_path / "ok.asc", xs, ys)
        spec = ExpectedScanSpec(x_min_exp=30.0, x_max_exp=30.20, delta_exp=0.01, tolerance=1e-4)
        reg = GateRegistry(verbose=False)

        scan = ingest_scan(path, expected_scan_spec=spec, registry=reg)

        assert [r.id for r in reg.records] == ["S1-G1", "S1-G2", "S1-G3"]
        assert reg.all_passed is True
        assert len(scan.gate_records) == 3

    def test_gate_s1_g1_halts_on_point_count_mismatch(self, tmp_path: Path) -> None:
        xs = np.round(np.arange(30.0, 30.19 + 1e-9, 0.01), 6)
        ys = np.full_like(xs, 100.0)
        path = _write_scan_lines(tmp_path / "count_fail.asc", xs, ys)
        spec = ExpectedScanSpec(x_min_exp=30.0, x_max_exp=30.20, delta_exp=0.01, tolerance=1e-4)
        reg = GateRegistry(verbose=False)

        with pytest.raises(GateHalt, match="S1-G1"):
            ingest_scan(path, expected_scan_spec=spec, registry=reg)
        assert not reg.all_passed
        assert [r.id for r in reg.failed_gates] == ["S1-G1"]

    def test_gate_s1_g2_halts_on_non_uniform_step(self, tmp_path: Path) -> None:
        xs = np.round(np.arange(30.0, 30.20 + 1e-9, 0.01), 6)
        xs[5] += 0.002
        ys = np.full_like(xs, 100.0)
        path = _write_scan_lines(tmp_path / "step_fail.asc", xs, ys)
        spec = ExpectedScanSpec(x_min_exp=30.0, x_max_exp=30.20, delta_exp=0.01, tolerance=1e-4)
        reg = GateRegistry(verbose=False)

        with pytest.raises(GateHalt, match="S1-G2"):
            ingest_scan(path, expected_scan_spec=spec, registry=reg)
        assert [r.id for r in reg.failed_gates] == ["S1-G2"]

    def test_gate_s1_g3_halts_on_endpoint_range_mismatch(self, tmp_path: Path) -> None:
        xs = np.round(np.arange(30.1, 30.30 + 1e-9, 0.01), 6)
        ys = np.full_like(xs, 100.0)
        path = _write_scan_lines(tmp_path / "range_fail.asc", xs, ys)
        spec = ExpectedScanSpec(x_min_exp=30.0, x_max_exp=30.20, delta_exp=0.01, tolerance=1e-4)
        reg = GateRegistry(verbose=False)

        with pytest.raises(GateHalt, match="S1-G3"):
            ingest_scan(path, expected_scan_spec=spec, registry=reg)
        assert [r.id for r in reg.failed_gates] == ["S1-G3"]

    def test_gate_registry_is_thread_safe(self) -> None:
        reg = GateRegistry(verbose=False)

        def worker(idx: int) -> None:
            for j in range(50):
                reg.gate(f"T{idx}-{j}", "Concurrent check", j, ">= 0", True)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(8)))

        assert len(reg) == 400
        assert reg.all_passed is True


class TestRawImmutabilityAndProvenance:
    def test_raw_arrays_are_read_only_and_hash_verified(self, tmp_path: Path) -> None:
        xs = np.linspace(10.0, 20.0, 11)
        ys = np.linspace(5.0, 15.0, 11)
        path = _write_scan_lines(tmp_path / "immut.asc", xs, ys)

        scan = ingest_scan(path, registry=GateRegistry(verbose=False))
        assert scan.raw_x.flags.writeable is False
        assert scan.raw_y.flags.writeable is False

        with pytest.raises(ValueError, match="read-only"):
            scan.raw_y[0] = 999.0

        verify_raw_integrity(scan)
        assert scan.raw_sha256 == sha256_arrays(scan.raw_x, scan.raw_y)

        # Simulate downstream replacement/tampering with a different hash.
        tampered = scan.__class__(**{**scan.__dict__, "raw_sha256": "0" * 64})
        with pytest.raises(RuntimeError, match="Raw arrays mutated during run"):
            verify_raw_integrity(tampered)


class TestMetadataResolutionAndPreprocessing:
    def test_safe_defaults_never_assume_cu_or_fixed_slits(self, tmp_path: Path) -> None:
        xs = np.linspace(10.0, 20.0, 11)
        ys = np.full(11, 20.0)
        path = _write_scan_lines(tmp_path / "bare.xy", xs, ys, sep=" ")

        scan = ingest_scan(path, registry=GateRegistry(verbose=False))

        assert scan.metadata["radiation"] == "unknown"
        assert scan.metadata["wavelength_angstrom"] is None
        assert scan.metadata["time_per_step_s"] is None
        assert scan.metadata["intensity_units"] == "unknown"
        assert scan.metadata["slit_type"] == "auto"
        assert scan.provenance["radiation"].provenance == Provenance.UNKNOWN_SKIPPED
        assert scan.provenance["slit_type"].provenance == Provenance.UNKNOWN_SKIPPED

    def test_metadata_precedence_and_provenance_categories(self) -> None:
        header = {
            "radiation": "Co",
            "time_per_step_s": 0.5,
            "intensity_units": "cts/s",
        }
        cfg = MetadataConfig(
            configured={"radiation": "Mo"},
            assumed={"wavelength_angstrom": 1.789, "time_per_step_s": 2.0},
        )
        resolved, prov = resolve_metadata_and_safe_defaults(header, cfg)

        assert resolved["radiation"] == "Mo"
        assert prov["radiation"].provenance == Provenance.USER_CONFIGURED
        assert resolved["time_per_step_s"] == pytest.approx(0.5)
        assert prov["time_per_step_s"].provenance == Provenance.PARSED_HEADER
        assert resolved["intensity_units"] == "cps"
        assert prov["intensity_units"].provenance == Provenance.PARSED_HEADER
        assert resolved["wavelength_angstrom"] == pytest.approx(1.789)
        assert prov["wavelength_angstrom"].provenance == Provenance.USER_ASSUMED
        assert resolved["goniometer_radius_mm"] is None
        assert prov["goniometer_radius_mm"].provenance == Provenance.UNKNOWN_SKIPPED

    def test_roi_and_confirmed_unit_conversion(self, tmp_path: Path) -> None:
        xs = np.linspace(10.0, 30.0, 21)
        ys = np.full(21, 40.0)
        header = [
            "# Intensity units: cps",
            "# Time per step: 0.5 s",
        ]
        path = _write_scan_lines(tmp_path / "cps.txt", xs, ys, header=header)

        cfg = ToolkitConfig(
            ingestion=IngestionConfig(),
            preprocessing=PreprocessingConfig(
                sample_roi_deg=(15.0, 25.0),
                target_intensity_units="counts",
            ),
            verbose_gates=False,
        )
        scan = ingest_scan(
            path,
            ingestion_config=cfg.ingestion,
            metadata_config=cfg.metadata,
            registry=GateRegistry(verbose=cfg.verbose_gates),
        )
        prep = apply_optional_roi_and_unit_conversion(scan, cfg.preprocessing)

        assert prep.roi_applied is True
        assert prep.roi_deg == (15.0, 25.0)
        assert prep.x_smp[0] == pytest.approx(15.0)
        assert prep.x_smp[-1] == pytest.approx(25.0)
        assert prep.unit_conversion_applied is True
        assert prep.intensity_units == "counts"
        np.testing.assert_allclose(prep.y_smp, 20.0)

        # Raw arrays remain untouched and pass exit verification.
        assert scan.raw_x.shape == (21,)
        np.testing.assert_allclose(scan.raw_y, 40.0)
        verify_raw_integrity(scan)

    def test_skips_unit_conversion_when_metadata_unconfirmed(self, tmp_path: Path) -> None:
        xs = np.linspace(10.0, 20.0, 11)
        ys = np.full(11, 50.0)
        path = _write_scan_lines(tmp_path / "nounits.asc", xs, ys)

        scan = ingest_scan(path, registry=GateRegistry(verbose=False))
        prep = apply_optional_roi_and_unit_conversion(
            scan, target_intensity_units="counts"
        )

        assert prep.unit_conversion_applied is False
        assert "skipped" in prep.unit_conversion_note
        np.testing.assert_allclose(prep.y_smp, 50.0)
        verify_raw_integrity(scan)


class TestStage1HardeningFixes:
    def test_quoted_csv_fields_and_european_decimal_commas(self, tmp_path: Path) -> None:
        xs = np.linspace(20.0, 22.0, 11)
        ys = np.linspace(100.5, 110.5, 11)

        quoted = tmp_path / "quoted.csv"
        quoted_lines = ['"two_theta","intensity","note"'] + [
            f'"{x:.4f}","{y:.2f}","ok,sample"' for x, y in zip(xs, ys)
        ]
        quoted.write_text("\n".join(quoted_lines) + "\n", encoding="utf-8")
        scan_q = ingest_scan(quoted, registry=GateRegistry(verbose=False))
        assert scan_q.detected_delimiter == ","
        np.testing.assert_allclose(scan_q.raw_x, xs)
        np.testing.assert_allclose(scan_q.raw_y, ys)

        euro = tmp_path / "euro.txt"
        euro_lines = [
            f"{x:.4f};{y:.2f}".replace(".", ",") for x, y in zip(xs, ys)
        ]
        euro.write_text("\n".join(euro_lines) + "\n", encoding="utf-8")
        scan_e = ingest_scan(euro, registry=GateRegistry(verbose=False))
        assert scan_e.detected_delimiter == ";"
        assert scan_e.decimal_separator == ","
        np.testing.assert_allclose(scan_e.raw_x, xs)
        np.testing.assert_allclose(scan_e.raw_y, ys)

    def test_cp1252_fallback_and_explicit_encoding_strictness(self, tmp_path: Path) -> None:
        xs = np.linspace(10.0, 20.0, 11)
        ys = np.full(11, 25.0)
        content = "# Scan range: 10° to 20°\n" + "\n".join(
            f"{x:.4f}\t{y:.2f}" for x, y in zip(xs, ys)
        )
        path = tmp_path / "legacy.asc"
        path.write_bytes(content.encode("cp1252"))

        scan = ingest_scan(path, registry=GateRegistry(verbose=False))
        assert scan.detected_encoding == "cp1252"

        with pytest.raises(ValueError, match="utf-8-sig"):
            ingest_scan(path, encoding="utf-8-sig", registry=GateRegistry(verbose=False))

    def test_header_unit_conversion_and_unknown_unit_skipped(self, tmp_path: Path) -> None:
        xs = np.linspace(10.0, 20.0, 11)
        ys = np.full(11, 36.0)
        header = [
            "# Wavelength [nm]: 0.15406",
            "# Time per step (ms): 500",
            "# Temperature (°C): 25",
            "# Goniometer radius: 24 cm",
            "# Step size (deg): 1.0",
            "# Divergence slit: 0.5°",
            "# Intensity units: total counts",
            "# Receiving slit: 5 widgets",
        ]
        path = _write_scan_lines(tmp_path / "units.txt", xs, ys, header=header)
        scan = ingest_scan(path, registry=GateRegistry(verbose=False))

        assert scan.metadata["wavelength_angstrom"] == pytest.approx(1.5406)
        assert scan.metadata["time_per_step_s"] == pytest.approx(0.5)
        assert scan.metadata["temperature_k"] == pytest.approx(298.15)
        assert scan.metadata["goniometer_radius_mm"] == pytest.approx(240.0)
        assert scan.metadata["step_size_deg"] == pytest.approx(1.0)
        assert scan.metadata["divergence_slit_deg"] == pytest.approx(0.5)
        assert scan.metadata["intensity_units"] == "counts"
        assert scan.metadata["receiving_slit_mm"] is None
        assert scan.provenance["receiving_slit_mm"].provenance == Provenance.UNKNOWN_SKIPPED

    def test_sigma_bg_respects_confirmed_counts_only(self, tmp_path: Path) -> None:
        xs = np.linspace(10.0, 20.0, 11)
        ys = np.full(11, 100.0)

        p_unk = _write_scan_lines(tmp_path / "unk.asc", xs, ys)
        scan_unk = ingest_scan(p_unk, registry=GateRegistry(verbose=False))
        assert scan_unk.qc_summary.sigma_bg is None

        p_cps = _write_scan_lines(tmp_path / "cps_only.asc", xs, ys, header=["# Intensity units: cps"])
        scan_cps = ingest_scan(p_cps, registry=GateRegistry(verbose=False))
        assert scan_cps.qc_summary.sigma_bg is None

        p_cts = _write_scan_lines(tmp_path / "cts.asc", xs, ys, header=["# Intensity units: counts"])
        scan_cts = ingest_scan(p_cts, registry=GateRegistry(verbose=False))
        assert scan_cts.qc_summary.sigma_bg == pytest.approx(10.0)
        assert scan_cts.qc_summary.sigma_bg_basis == "poisson_counts"

    def test_scan_data_mappings_are_immutable_and_config_validation_strict(
        self, tmp_path: Path
    ) -> None:
        xs = np.linspace(10.0, 20.0, 11)
        ys = np.full(11, 10.0)
        path = _write_scan_lines(tmp_path / "ro.asc", xs, ys)
        scan = ingest_scan(path, registry=GateRegistry(verbose=False))

        with pytest.raises(TypeError):
            scan.metadata["radiation"] = "Cu"  # type: ignore[index]
        with pytest.raises(TypeError):
            scan.header_metadata["radiation"] = "Cu"  # type: ignore[index]

        with pytest.raises(ValueError, match="non-empty"):
            IngestionConfig(delimiter="")
        with pytest.raises(ValueError, match="decimal_separator"):
            IngestionConfig(decimal_separator=";")
        with pytest.raises(ValueError, match="finite"):
            PreprocessingConfig(sample_roi_deg=(float("-inf"), float("inf")))

    def test_net_counts_kept_distinct_from_total_counts(self, tmp_path: Path) -> None:
        xs = np.linspace(10.0, 20.0, 11)
        ys = np.full(11, 20.0)
        path = _write_scan_lines(
            tmp_path / "net.asc",
            xs,
            ys,
            header=["# Intensity units: net counts", "# Time per step: 0.5 s"],
        )
        scan = ingest_scan(path, registry=GateRegistry(verbose=False))
        assert scan.metadata["intensity_units"] == "net_counts"
        prep = apply_optional_roi_and_unit_conversion(scan, target_intensity_units="cps")
        assert prep.unit_conversion_applied is False
        assert "skipped" in prep.unit_conversion_note


class TestRigakuMiniFlexIngestion:
    @staticmethod
    def _build_miniflex_ras_bytes(*, multi_block: bool = False, attenuator: float = 1.0) -> bytes:
        xs = np.round(np.arange(20.0, 20.40 + 1e-9, 0.02), 4)
        ys = np.arange(90, 90 + len(xs), dtype=float)
        header = [
            "*RAS_DATA_START",
            "*RAS_HEADER_START",
            '*DISP_UNIT_Y "cps"',
            '*FILE_SAMPLE "Si Standard"',
            '*FILE_TYPE "RAS_RAW"',
            '*HW_COUNTER_NAME-3 "モノクロメータ|Detector monochromator"',
            '*HW_GONIOMETER_NAME "MiniFlex 300/600|MiniFlex 300/600"',
            '*HW_XG_TARGET_ATOMIC_NUMBER "29.0000000000"',
            '*HW_XG_TARGET_NAME "Cu"',
            '*HW_XG_WAVE_LENGTH_ALPHA1 "1.540593"',
            '*HW_XG_WAVE_LENGTH_ALPHA2 "1.544414"',
            '*HW_XG_WAVE_LENGTH_BETA "1.392250"',
            '*MEAS_COND_AXIS_NAME-3 "DS"',
            '*MEAS_COND_AXIS_NAME-6 "RS"',
            '*MEAS_COND_AXIS_POSITION-3 "1.250deg"',
            '*MEAS_COND_AXIS_POSITION-6 "0.3mm"',
            '*MEAS_COND_XG_CURRENT "10.0000000000"',
            '*MEAS_COND_XG_VOLTAGE "30.0000000000"',
            f'*MEAS_DATA_COUNT "{len(xs):.10f}"',
            '*MEAS_SCAN_SPEED "2.0000"',
            '*MEAS_SCAN_SPEED_UNIT "deg/min"',
            '*MEAS_SCAN_START "20.0000000000"',
            '*MEAS_SCAN_STEP "0.0200000000"',
            '*MEAS_SCAN_STOP "20.4000000000"',
            '*MEAS_SCAN_UNIT_X "deg"',
            '*MEAS_SCAN_UNIT_Y "counts"',
            '*MEAS_SCAN_AXIS_X "Theta/2-Theta"',
            '*MEAS_SCAN_AXIS_X_INTERNAL "TwoThetaTheta"',
            "*RAS_HEADER_END",
        ]
        block = ["*RAS_INT_START"] + [
            f"{x:.4f} {y:.4f} {attenuator:.4f}" for x, y in zip(xs, ys)
        ] + ["*RAS_INT_END"]
        lines = header + block
        if multi_block:
            lines.extend(["*RAS_HEADER_START", "*RAS_HEADER_END", *block])
        lines.append("*RAS_DATA_END")
        return "\r\n".join(lines).encode("cp932") + b"\r\n"

    @staticmethod
    def _build_miniflex_asc_text(*, group_count: int = 1, multi_begin: bool = False) -> str:
        xs = np.round(np.arange(20.0, 20.40 + 1e-9, 0.02), 4)
        ys = np.arange(90, 90 + len(xs), dtype=int)  # 21 pts -> 5 rows of 4 + 1 trailing row of 1
        rows = [
            ", ".join(str(v) for v in ys[i : i + 4])
            for i in range(0, len(ys), 4)
        ]
        header = [
            "*TYPE\t\t=  Raw",
            "*CLASS\t\t=  ASCII CLASS",
            "*SAMPLE\t\t=  Si Standard",
            "*FNAME\t\t=  SI_Standard_Theta_2-Theta.asc",
            f"*GROUP_COUNT\t=  {group_count}",
            "*GONIO\t\t=  MiniFlex 300/600, 150",
            "*SLIT_NAME\t=  1, DS",
            "*SLIT_NAME\t=  3, RS",
            "*TARGET\t\t=  29",
            "*WAVE_LENGTH1\t=  1.54059",
            "*WAVE_LENGTH2\t=  1.54441",
            "*XUNIT\t\t=  deg.",
            "*YUNIT\t\t=  counts",
            "*BEGIN",
            "*GROUP\t\t=  0",
            "*START\t\t=  20",
            "*STOP\t\t=  20.4",
            "*STEP\t\t=  0.02",
            "*SPEED\t\t=  0.6",
            "*SPEED_DIM\t=  sec./step",
            "*SLIT_SPEC\t=  1, 1.250deg, 1.25, 0.000000",
            "*SLIT_SPEC\t=  3, 0.3mm, 0.3, 0.000000",
            "*KV\t\t=  30",
            "*MA\t\t=  10",
            f"*COUNT\t\t=  {len(ys)}",
        ]
        lines = header + rows + ["*END"]
        if multi_begin:
            lines.extend(["*BEGIN", "*GROUP\t\t=  1", "*COUNT\t\t=  1", "100", "*END"])
        lines.append("*EOF")
        return "\n".join(lines) + "\n"

    def test_ingests_miniflex_ras_cp932_metadata_and_gates(self, tmp_path: Path) -> None:
        ras_path = tmp_path / "miniflex.ras"
        ras_path.write_bytes(self._build_miniflex_ras_bytes())
        spec = ExpectedScanSpec(x_min_exp=20.0, x_max_exp=20.40, delta_exp=0.02, tolerance=1e-4)
        reg = GateRegistry(verbose=False)

        scan = ingest_scan(ras_path, expected_scan_spec=spec, registry=reg)

        assert scan.detected_encoding == "cp932"
        assert scan.raw_x.shape == (21,)
        assert scan.raw_y.shape == (21,)
        assert scan.raw_x[0] == pytest.approx(20.0)
        assert scan.raw_x[-1] == pytest.approx(20.4)
        assert scan.raw_y[0] == pytest.approx(90.0)
        assert scan.raw_y[-1] == pytest.approx(110.0)
        assert scan.metadata["scan_processing_status"] == "raw"
        assert scan.provenance["scan_processing_status"].provenance == Provenance.PARSED_HEADER
        assert scan.metadata["radiation"] == "Cu"
        assert scan.metadata["k_alpha1_angstrom"] == pytest.approx(1.540593)
        assert scan.metadata["k_alpha2_angstrom"] == pytest.approx(1.544414)
        assert scan.metadata["kbeta_wavelength_angstrom"] == pytest.approx(1.392250)
        assert scan.metadata["wavelength_angstrom"] == pytest.approx(1.540593)
        assert scan.metadata["intensity_units"] == "counts"  # must not pick *DISP_UNIT_Y "cps"
        assert scan.metadata["time_per_step_s"] == pytest.approx(0.6)
        assert scan.metadata["step_size_deg"] == pytest.approx(0.02)
        assert scan.metadata["divergence_slit_deg"] == pytest.approx(1.25)
        assert scan.metadata["receiving_slit_mm"] == pytest.approx(0.3)
        assert scan.metadata["tube_voltage_kv"] == pytest.approx(30.0)
        assert scan.metadata["tube_current_ma"] == pytest.approx(10.0)
        assert [r.id for r in reg.records] == ["S1-G1", "S1-G2", "S1-G3"]
        assert reg.all_passed is True
        verify_raw_integrity(scan)

    def test_ingests_miniflex_asc_intensity_grid_with_short_last_row(self, tmp_path: Path) -> None:
        asc_path = tmp_path / "SI_Standard_Theta_2-Theta.asc"
        asc_path.write_text(self._build_miniflex_asc_text(), encoding="utf-8")
        spec = ExpectedScanSpec(x_min_exp=20.0, x_max_exp=20.40, delta_exp=0.02, tolerance=1e-4)
        reg = GateRegistry(verbose=False)

        scan = ingest_scan(asc_path, expected_scan_spec=spec, registry=reg)

        assert scan.raw_x.shape == (21,)
        assert scan.raw_y.shape == (21,)
        assert scan.raw_x[0] == pytest.approx(20.0)
        assert scan.raw_x[-1] == pytest.approx(20.4)
        assert scan.raw_y[0] == pytest.approx(90.0)
        assert scan.raw_y[-1] == pytest.approx(110.0)
        assert scan.metadata["scan_processing_status"] == "raw"
        assert scan.metadata["radiation"] == "Cu"
        assert scan.metadata["goniometer_radius_mm"] == pytest.approx(150.0)
        assert scan.metadata["k_alpha1_angstrom"] == pytest.approx(1.54059)
        assert scan.metadata["k_alpha2_angstrom"] == pytest.approx(1.54441)
        assert scan.metadata["intensity_units"] == "counts"
        assert scan.metadata["time_per_step_s"] == pytest.approx(0.6)
        assert scan.metadata["divergence_slit_deg"] == pytest.approx(1.25)
        assert scan.metadata["receiving_slit_mm"] == pytest.approx(0.3)
        assert reg.all_passed is True
        verify_raw_integrity(scan)

    def test_content_sniffing_handles_ras_markers_under_txt_or_asc_extension(self, tmp_path: Path) -> None:
        txt_ras = tmp_path / "renamed_ras.txt"
        txt_ras.write_bytes(self._build_miniflex_ras_bytes())
        scan = ingest_scan(txt_ras, registry=GateRegistry(verbose=False))
        assert scan.raw_x.shape == (21,)
        assert scan.metadata["intensity_units"] == "counts"

    def test_rejects_binary_ras_rasx_nonunit_attenuator_and_multiscan_files(self, tmp_path: Path) -> None:
        bin_ras = tmp_path / "binary.ras"
        bin_ras.write_bytes(b"\x00\x01\x02\x03BINARY_RAS")
        with pytest.raises(ValueError, match="null bytes"):
            ingest_scan(bin_ras, registry=GateRegistry(verbose=False))

        rasx = tmp_path / "smartlab.rasx"
        rasx.write_bytes(b"PK\x03\x04ZIPDATA")
        with pytest.raises(ValueError, match="binary"):
            ingest_scan(rasx, registry=GateRegistry(verbose=False))

        att_ras = tmp_path / "attenuated.ras"
        att_ras.write_bytes(self._build_miniflex_ras_bytes(attenuator=10.0))
        with pytest.raises(ValueError, match="attenuator"):
            ingest_scan(att_ras, registry=GateRegistry(verbose=False))

        multi_ras = tmp_path / "multi.ras"
        multi_ras.write_bytes(self._build_miniflex_ras_bytes(multi_block=True))
        with pytest.raises(ValueError, match="Multi-scan"):
            ingest_scan(multi_ras, registry=GateRegistry(verbose=False))

        multi_asc_group = tmp_path / "multi_group.asc"
        multi_asc_group.write_text(self._build_miniflex_asc_text(group_count=2), encoding="utf-8")
        with pytest.raises(ValueError, match="Multi-group"):
            ingest_scan(multi_asc_group, registry=GateRegistry(verbose=False))

        multi_asc_begin = tmp_path / "multi_begin.asc"
        multi_asc_begin.write_text(self._build_miniflex_asc_text(multi_begin=True), encoding="utf-8")
        with pytest.raises(ValueError, match="Multi-group"):
            ingest_scan(multi_asc_begin, registry=GateRegistry(verbose=False))

    @pytest.mark.parametrize("bad_axis", ["Omega", "Phi", "Chi"])
    def test_rejects_non_powder_scan_axes_in_ras_and_asc(
        self, tmp_path: Path, bad_axis: str
    ) -> None:
        ras_text = self._build_miniflex_ras_bytes().decode("cp932")
        ras_bad = (
            ras_text
            .replace('*MEAS_SCAN_AXIS_X "Theta/2-Theta"', f'*MEAS_SCAN_AXIS_X "{bad_axis}"')
            .replace('*MEAS_SCAN_AXIS_X_INTERNAL "TwoThetaTheta"', f'*MEAS_SCAN_AXIS_X_INTERNAL "{bad_axis}"')
        ).encode("cp932")
        p_ras = tmp_path / f"bad_{bad_axis.lower()}.ras"
        p_ras.write_bytes(ras_bad)
        with pytest.raises(ValueError, match="scan axis"):
            ingest_scan(p_ras, registry=GateRegistry(verbose=False))

        asc_text = self._build_miniflex_asc_text().replace(
            "*BEGIN", f"*SCAN_AXIS\t=  {bad_axis}\n*BEGIN"
        )
        p_asc = tmp_path / f"bad_{bad_axis.lower()}.asc"
        p_asc.write_text(asc_text, encoding="utf-8")
        with pytest.raises(ValueError, match="scan axis"):
            ingest_scan(p_asc, registry=GateRegistry(verbose=False))

    def test_warns_on_unrecognized_rigaku_scan_axis(self, tmp_path: Path) -> None:
        ras_text = self._build_miniflex_ras_bytes().decode("cp932")
        ras_unk = (
            ras_text
            .replace('*MEAS_SCAN_AXIS_X "Theta/2-Theta"', '*MEAS_SCAN_AXIS_X "2Theta/Omega"')
            .replace('*MEAS_SCAN_AXIS_X_INTERNAL "TwoThetaTheta"', '*MEAS_SCAN_AXIS_X_INTERNAL "TwoThetaOmega"')
        ).encode("cp932")
        p_ras = tmp_path / "gixrd.ras"
        p_ras.write_bytes(ras_unk)
        with pytest.warns(UserWarning, match="Unrecognized Rigaku scan axis"):
            scan = ingest_scan(p_ras, registry=GateRegistry(verbose=False))
        assert scan.raw_x.shape == (21,)

    def test_delimiter_or_header_rows_never_bypasses_rigaku_reader(self, tmp_path: Path) -> None:
        att_ras = tmp_path / "att_override.ras"
        att_ras.write_bytes(self._build_miniflex_ras_bytes(attenuator=10.0))
        with pytest.raises(ValueError, match="attenuator"):
            ingest_scan(att_ras, delimiter=" ", header_rows=20, registry=GateRegistry(verbose=False))

        ok_ras = tmp_path / "ok_override.ras"
        ok_ras.write_bytes(self._build_miniflex_ras_bytes())
        scan_ras = ingest_scan(ok_ras, delimiter=" ", header_rows=5, registry=GateRegistry(verbose=False))
        assert scan_ras.metadata["radiation"] == "Cu"
        assert scan_ras.metadata["intensity_units"] == "counts"

        ok_asc = tmp_path / "ok_override.asc"
        ok_asc.write_text(self._build_miniflex_asc_text(), encoding="utf-8")
        scan_asc = ingest_scan(ok_asc, delimiter=",", header_rows=5, registry=GateRegistry(verbose=False))
        assert scan_asc.raw_x.shape == (21,)

    def test_rejects_truncated_ras_without_ras_int_end_and_truncated_asc_without_end(
        self, tmp_path: Path
    ) -> None:
        ras_lines = [
            ln
            for ln in self._build_miniflex_ras_bytes().decode("cp932").splitlines()
            if not ln.startswith("*MEAS_DATA_COUNT")
            and ln.strip().upper() not in {"*RAS_INT_END", "*RAS_DATA_END"}
        ]
        # Cut off the trailing lines as well
        trunc_ras = tmp_path / "trunc.ras"
        trunc_ras.write_bytes(("\r\n".join(ras_lines[:-5]) + "\r\n").encode("cp932"))
        with pytest.raises(ValueError, match=r"missing \*RAS_INT_END"):
            ingest_scan(trunc_ras, registry=GateRegistry(verbose=False))

        asc_lines = [
            ln
            for ln in self._build_miniflex_asc_text().splitlines()
            if ln.strip().upper() not in {"*END", "*EOF"}
        ]
        trunc_asc = tmp_path / "trunc.asc"
        trunc_asc.write_text("\n".join(asc_lines) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=r"missing \*END"):
            ingest_scan(trunc_asc, registry=GateRegistry(verbose=False))

    @pytest.mark.parametrize(
        ("header_line", "expected_val", "expected_prov"),
        [
            ("# K-beta filtered: false", False, Provenance.PARSED_HEADER),
            ("# K-beta filter: unfiltered.", False, Provenance.PARSED_HEADER),
            ("# Kbeta filtered: TRUE;", True, Provenance.PARSED_HEADER),
            ("# K-beta filter: Ni", None, Provenance.UNKNOWN_SKIPPED),
            ("# K-beta filtered: unknown", None, Provenance.UNKNOWN_SKIPPED),
        ],
    )
    def test_parses_kbeta_filtered_header_and_skips_ambiguous_material(
        self, tmp_path: Path, header_line: str, expected_val, expected_prov: Provenance
    ) -> None:
        xs = np.linspace(20.0, 22.0, 11)
        ys = np.full(11, 50.0)
        path = _write_scan_lines(tmp_path / "kb.xy", xs, ys, header=[header_line])
        scan = ingest_scan(path, registry=GateRegistry(verbose=False))
        assert scan.metadata["kbeta_filtered"] is expected_val
        assert scan.provenance["kbeta_filtered"].provenance == expected_prov

        with pytest.raises(ValueError, match="kbeta_filtered"):
            ingest_scan(
                path,
                metadata_config=MetadataConfig(configured={"kbeta_filtered": "Ni"}),
                registry=GateRegistry(verbose=False),
            )
