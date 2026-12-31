import csv
import math

import numpy as np
import pytest

from xrd_toolkit.cli import build_parser, main
from xrd_toolkit.constants import radiation_matches_tube

L1, L2 = 1.540593, 1.544427


def _scan(path, a, ns, fwhm):
    x = np.arange(20, 100, 0.02)
    y = np.full_like(x, 100.0)
    for n in ns:
        d = a / math.sqrt(n)
        for lam, height in ((L1, 3000), (L2, 1500)):
            centre = 2 * math.degrees(math.asin(lam / (2 * d)))
            y += height * np.exp(-4 * math.log(2) * ((x - centre) / fwhm) ** 2)
    y = np.random.default_rng(1).poisson(y)
    rows = [f"{t:.4f} {i}" for t, i in zip(x, y)]
    path.write_text("\n".join(["# Intensity units: counts", *rows]) + "\n")


@pytest.mark.parametrize("label", [
    "Cu Ka1+Ka2", "Cu Ka1/Ka2", "Cu Kα1, Kα2", "Cu Kα2 stripped", "Cu Ka2 not stripped",
])
def test_doublet_and_stripped_labels_match_copper(label):
    expected = label != "Cu Ka2 not stripped"
    assert radiation_matches_tube(label, "cu") is expected


@pytest.mark.parametrize("label", [
    "Cu Ka2", "Cu Ka2, background removed", "Cu Ka2 non-stripped", "Cu Ka2 not   stripped",
])
def test_lone_kalpha2_label_is_rejected(label):
    assert radiation_matches_tube(label, "cu") is False


def test_init_tube_defaults_to_copper():
    args = build_parser().parse_args(["init", "p", "--standard", "s.xy", "--spec", "lab6"])
    assert args.tube == "cu"


def test_wrong_phase_warns_fails_strict_and_leaves_csv_blank(tmp_path, capsys):
    std, sample, proj = tmp_path / "std.xy", tmp_path / "al.xy", tmp_path / "proj"
    _scan(std, 4.156826, (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13), 0.08)
    _scan(sample, 4.0494, (3, 4, 8, 11, 12), 0.25)
    assert main(["init", str(proj), "--standard", str(std), "--spec", "lab6"]) == 0
    base = ["analyze", str(sample), "--project", str(proj), "--micro", "--phase", "25,35,55"]
    capsys.readouterr()

    assert main([*base, "--out", str(tmp_path / "plain")]) == 0
    assert "PHASE_WAVELENGTH_OR_ASSIGNMENT_MISMATCH" in capsys.readouterr().err
    assert main([*base, "--strict", "--out", str(tmp_path / "strict")]) == 2

    with (tmp_path / "plain" / "microstructure.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    for row in rows:
        assert row["in_phase"] == "False"
        assert row["FWHM_inst_deg"] == row["beta_sample_deg"] == ""
