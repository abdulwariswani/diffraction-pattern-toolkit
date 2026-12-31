"""Single-file static HTML report generator with tiered disclosure, embedded PNGs, and inline JS table sorting."""

from __future__ import annotations

import base64
import csv
import html
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

_CSS = """
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:24px auto;max-width:1200px;padding:0 16px;color:#1f2328}
h1,h2,h3{margin-top:1.2em}.header-card,.card{border:1px solid #d0d7de;border-radius:6px;padding:14px 16px;margin-bottom:16px;background:#f6f8fa}
.grid-2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0 18px}
th,td{border:1px solid #d0d7de;padding:6px 8px;text-align:left}th{background:#eaeef2}th.sortable{cursor:pointer}.plot-wrap img{max-width:100%;height:auto;border:1px solid #d0d7de}
.badge{padding:2px 7px;border-radius:4px;font-weight:600;font-size:12px}.badge-PASS{background:#dafbe1;color:#116329}.badge-FAIL{background:#ffebe9;color:#82071e}.badge-NOT_APPLICABLE{background:#eaeef2;color:#57606a}
.warn-box{border-left:4px solid #cf222e;background:#ffebe9;padding:10px 14px;margin:10px 0}.info-box{border-left:4px solid #0969da;background:#ddf4ff;padding:10px 14px;margin:10px 0}
details.tier-fold{border:1px solid #d0d7de;border-radius:6px;padding:10px 14px;margin-bottom:16px}details.tier-fold>summary{font-size:1.15em;font-weight:600;cursor:pointer}.muted{color:#57606a;font-size:12px}
""".strip()

_SORT_JS = """
(function(){var tbl=document.getElementById('peaks-table');if(!tbl)return;var body=tbl.querySelector('tbody'),active=-1,asc=true;
tbl.querySelectorAll('th.sortable').forEach(function(th,col){th.addEventListener('click',function(){asc=active===col?!asc:true;active=col;var numeric=th.dataset.type==='num';var rows=Array.from(body.querySelectorAll('tr'));
rows.sort(function(a,b){var ca=a.children[col],cb=b.children[col];var x=('sortVal'in ca.dataset)?ca.dataset.sortVal:ca.textContent.trim(),y=('sortVal'in cb.dataset)?cb.dataset.sortVal:cb.textContent.trim();var nx=parseFloat(x),ny=parseFloat(y);var ex=!x||x==='σ suppressed'||x==='suppressed'||x==='—'||(numeric&&isNaN(nx)),ey=!y||y==='σ suppressed'||y==='suppressed'||y==='—'||(numeric&&isNaN(ny));if(ex||ey)return ex===ey?0:(ex?1:-1);if(numeric)return asc?nx-ny:ny-nx;return asc?x.localeCompare(y):y.localeCompare(x);});rows.forEach(function(r){body.appendChild(r);});});});})();
""".strip()


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _encode_png_img(path: Path, alt: str) -> str:
    if not path.is_file():
        return f'<p class="muted">Plot not present: {_esc(path.name)}</p>'
    image = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<div class="plot-wrap"><img src="data:image/png;base64,{image}" alt="{_esc(alt)}"></div>'


def _fmt_num(raw: str, fmt: str = ".4f") -> str:
    if not raw:
        return ""
    try:
        if fmt.endswith("f"):
            places = int(fmt[1:-1])
            quantum = Decimal("1").scaleb(-places)
            return format(
                Decimal(str(raw).strip()).quantize(quantum, rounding=ROUND_HALF_UP),
                f".{places}f",
            )
        return format(float(raw), fmt)
    except (ValueError, TypeError, ArithmeticError):
        return raw


def _gates_from_parameters(rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    gates: dict[str, dict[str, str]] = {}
    for row in rows:
        if row.get("section") != "gates":
            continue
        key = row.get("key", "")
        if "." not in key:
            continue
        gate_id, field = key.rsplit(".", 1)
        gates.setdefault(gate_id, {"id": gate_id, "description": "—", "observed": "—", "criterion": "—", "status": "—", "diagnostics": "—"})[field] = row.get("value", "")
    return list(gates.values())


def write_report(
    outdir: Path, *, res: Optional[Any] = None, unfold_diagnostics: bool = False
) -> Path:
    """Build an HTML report strictly from CSV/JSON/PNG artifacts in ``outdir``."""
    del res
    out = Path(outdir)
    peaks_path, params_path = out / "peaks_table.csv", out / "parameters_table.csv"
    if not peaks_path.is_file():
        raise FileNotFoundError(f"peaks_table.csv not found in {out}")
    if not params_path.is_file():
        raise FileNotFoundError(f"parameters_table.csv not found in {out}")
    peak_rows, param_rows = _read_csv_rows(peaks_path), _read_csv_rows(params_path)
    pmap = {(r.get("section", ""), r.get("key", "")): r.get("value", "") for r in param_rows}
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
    micro_path = out / "microstructure.csv"
    micro_rows = _read_csv_rows(micro_path) if micro_path.is_file() else []
    plots = out / "plots"
    fold_attr = " open" if unfold_diagnostics else ""
    sample = (summary or {}).get("sample_filename") or "sample"
    tube = (summary or {}).get("tube") or "unknown"
    wavelength = pmap.get(("geometry", "wavelength_angstrom")) or (summary or {}).get("wavelength_angstrom") or "unknown"
    project = (summary or {}).get("project_name") or "none"
    date = (summary or {}).get("generated_utc") or "—"
    source = (summary or {}).get("calibration_source")
    source_html = ""
    if isinstance(source, Mapping):
        source_html = (f'<div><strong>Calibration source:</strong> mode={_esc(source.get("mode"))}, path={_esc(source.get("path") or "—")}, '
                       f'created_utc={_esc(source.get("created_utc") or "—")}, sha256={_esc(str(source.get("sha256") or "—")[:16])}</div>')

    peak_trs: list[str] = []
    for row in peak_rows:
        validated = row.get("sigma_validated") == "True" and row.get("descriptive_only") != "True"
        if validated and row.get("sigma_two_theta"):
            s2t, s2t_sort = _fmt_num(row["sigma_two_theta"], ".5f"), row["sigma_two_theta"]
            sd, sd_sort = _fmt_num(row.get("sigma_d_angstrom", ""), ".6f") or "—", row.get("sigma_d_angstrom", "")
            pv, pv_sort = _fmt_num(row.get("p_value", ""), ".3g") or "suppressed", row.get("p_value", "")
        else:
            s2t = sd = "σ suppressed"
            s2t_sort = sd_sort = ""
            pv, pv_sort = "suppressed", ""
        flags = ", ".join(v for v in (row.get("bound_pegged_params", ""), row.get("fit_uncertainty_regime", ""), row.get("gls_mode_used", "")) if v)
        vals = [
            (row.get("peak_index", ""), row.get("peak_index", "")), (row.get("group_id", ""), row.get("group_id", "")),
            (_fmt_num(row.get("two_theta_obs_deg", "")), row.get("two_theta_obs_deg", "")),
            (_fmt_num(row.get("two_theta_corr_deg", "")), row.get("two_theta_corr_deg", "")),
            (s2t, s2t_sort), (_fmt_num(row.get("d_spacing_angstrom", ""), ".5f") or "—", row.get("d_spacing_angstrom", "")),
            (sd, sd_sort), (_fmt_num(row.get("height", ""), ".1f"), row.get("height", "")),
            (_fmt_num(row.get("fwhm_deg", "")), row.get("fwhm_deg", "")), (_fmt_num(row.get("eta", ""), ".3f"), row.get("eta", "")),
            (_fmt_num(row.get("area", ""), ".2f"), row.get("area", "")), (pv, pv_sort), (flags, flags),
        ]
        peak_trs.append("<tr>" + "".join(f'<td data-sort-val="{_esc(sort)}">{_esc(display)}</td>' for display, sort in vals) + "</tr>")

    cal_card = (f'<div class="card"><h3>Calibration Summary</h3><div><strong>Calibrated:</strong> {_esc(pmap.get(("calibration", "calibrated"), "False"))}</div>'
                f'<div><strong>Standard:</strong> {_esc(pmap.get(("calibration", "standard_name"), "") or "—")}</div>'
                f'<div><strong>Zero shift (deg):</strong> {_esc(_fmt_num(pmap.get(("geometry", "zero_shift_deg"), ""), ".6f") or "—")} ± {_esc(_fmt_num(pmap.get(("geometry", "sigma_zero_deg"), ""), ".6f") or "—")}</div>'
                f'<div><strong>Caglioti model:</strong> {_esc(pmap.get(("calibration", "caglioti_model"), "") or "NONE")}</div>'
                f'<div><strong>U / V / W:</strong> {_esc(pmap.get(("calibration", "caglioti_U"), "") or "—")} / {_esc(pmap.get(("calibration", "caglioti_V"), "") or "—")} / {_esc(pmap.get(("calibration", "caglioti_W"), "") or "—")}</div></div>')
    meta_card = (f'<div class="card"><h3>Instrument &amp; Scan Metadata</h3><div><strong>Tube:</strong> {_esc(tube)}</div>'
                 f'<div><strong>Wavelength (Å):</strong> {_esc(wavelength)} ({_esc(pmap.get(("geometry", "wavelength_source"), "unknown"))})</div>'
                 f'<div><strong>Goniometer radius (mm):</strong> {_esc(pmap.get(("geometry", "goniometer_radius_mm"), "") or "unknown")}</div>'
                 f'<div><strong>Processing status:</strong> {_esc(pmap.get(("provenance", "scan_processing_status"), "unknown"))}</div>'
                 f'<div><strong>Smoothing method:</strong> {_esc(pmap.get(("provenance", "smoothing_method"), "") or "none")}</div></div>')

    micro_html = ""
    micro = (summary or {}).get("microstructure")
    if micro or micro_rows:
        wh = ""
        if isinstance(micro, Mapping):
            r2 = "n/a (n=2)" if micro.get("n_broadened_peaks") == 2 else (f'{float(micro["wh_r_squared"]):.4f}' if micro.get("wh_r_squared") is not None else "—")
            dwh = f'{float(micro["wh_d_nm"]):.2f} nm' if micro.get("wh_d_nm") is not None else "—"
            eps = f'{float(micro["wh_microstrain"]):.6g}' if micro.get("wh_microstrain") is not None else "—"
            wh = f'<div><strong>W-H Crystallite Size D:</strong> {_esc(dwh)} | <strong>Microstrain ε:</strong> {_esc(eps)} | <strong>R²:</strong> {_esc(r2)} | <strong>Broadened peaks:</strong> {_esc(micro.get("n_broadened_peaks"))}</div>'
            if micro.get("phase_targets_deg") is not None:
                tgts = ", ".join(f"{float(t):.3f}" for t in micro["phase_targets_deg"])
                tol_txt = f"±{float(micro['phase_tol_deg']):g}°" if micro.get("phase_tol_deg") is not None else ""
                if micro.get("computed") is False:
                    phase_status = "Phase matching not evaluated"
                else:
                    phase_status = (
                        f'<strong>Matched:</strong> {_esc(micro.get("n_phase_matched", 0))} | '
                        f'<strong>Excluded:</strong> {_esc(micro.get("n_phase_excluded", 0))}'
                    )
                wh += f'<div><strong>Phase targets (2θ°):</strong> {_esc(tgts)} ({_esc(tol_txt)}) | {phase_status}</div>'
                unmatched = micro.get("unmatched_targets_deg") or ()
                if unmatched:
                    wh += f'<div class="muted">Unmatched targets (2θ°): {_esc(", ".join(f"{float(t):.3f}" for t in unmatched))}</div>'
            elif micro.get("all_peaks"):
                wh += '<div><strong>Phase filter:</strong> all peaks (--all-peaks)</div>'
            warns = ", ".join(map(str, micro.get("warnings", ())))
            if warns:
                wh += f'<div class="muted">Warnings: {_esc(warns)}</div>'
        columns = ("peak_id", "two_theta_corr_deg", "FWHM_obs_deg", "FWHM_inst_deg", "beta_sample_deg", "D_scherrer_nm")
        mt = "".join("<tr>" + "".join(f'<td>{_esc(row.get(c, ""))}</td>' for c in columns) + "</tr>" for row in micro_rows)
        table = f'<table><thead><tr><th>Peak</th><th>2θ_corr (°)</th><th>FWHM_obs (°)</th><th>FWHM_inst (°)</th><th>β_sample (°)</th><th>D_Scherrer (nm)</th></tr></thead><tbody>{mt}</tbody></table>' if micro_rows else ""
        micro_html = f'<div class="card"><h3>Microstructure (Scherrer &amp; Williamson-Hall)</h3>{wh}{table}</div>'

    gate_list = (summary.get("gates") if summary and isinstance(summary.get("gates"), list) else _gates_from_parameters(param_rows))
    gate_trs = "".join(f'<tr><td><strong>{_esc(g.get("id", ""))}</strong></td><td><span class="badge badge-{_esc(g.get("status", "NOT_APPLICABLE"))}">{_esc(g.get("status", ""))}</span></td><td>{_esc(g.get("description", "—"))}</td><td>{_esc(g.get("observed", ""))}</td><td>{_esc(g.get("criterion", "—"))}</td><td>{_esc(g.get("diagnostics", "—"))}</td></tr>' for g in gate_list)
    q2_fail = pmap.get(("gates", "Q2.status")) == "FAIL"
    q2 = (f'<div class="warn-box"><strong>Q2 Background Flatness FAIL</strong><br><strong>Diagnosis cause:</strong> {_esc(pmap.get(("correlation_diagnosis", "diagnosis_cause"), ""))}<br><strong>Recommended action:</strong> {_esc(pmap.get(("correlation_diagnosis", "recommended_action"), ""))}</div>' if q2_fail else "")
    unvalidated = any(r.get("sigma_validated") != "True" for r in peak_rows) or (summary is not None and not summary.get("sigma_validated", False))
    sigma_banner = ('<div class="info-box"><strong>Uncertainties descriptive only (sigma_validated=False):</strong> Formal goodness-of-fit p-values are suppressed because strict validation requires confirmed raw unsmoothed counting statistics, Q1 dispersion consistency, no unmodeled Kα2 stripping correlation, and agreement between g_point and g_lag.</div>' if unvalidated else "")
    raw_sha = pmap.get(("provenance", "raw_sha256"), "—")
    param_trs = "".join(f'<tr><td>{_esc(r.get("section", ""))}</td><td>{_esc(r.get("key", ""))}</td><td>{_esc(r.get("value", ""))}</td><td>{_esc(r.get("value_type", ""))}</td><td>{_esc(r.get("schema_version", ""))}</td></tr>' for r in param_rows)

    html_doc = f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>XRD Report — {_esc(sample)}</title><style>{_CSS}</style></head><body>
<div class="header-card"><h1 style="margin-top:0">XRD Analysis Report: {_esc(sample)}</h1><div><strong>Project:</strong> {_esc(project)} | <strong>Tube:</strong> {_esc(tube)} | <strong>Wavelength:</strong> {_esc(wavelength)} Å | <strong>Date:</strong> {_esc(date)}</div>{source_html}</div>
<section id="tier-results"><h2>Tier 1 — Results ({len(peak_rows)} peaks)</h2>{_encode_png_img(plots / "combined.png", "Combined Scan and Fitted Profile")}
<table id="peaks-table"><thead><tr><th class="sortable" data-type="num">#</th><th class="sortable" data-type="num">Group</th><th class="sortable" data-type="num">2θ_obs (°)</th><th class="sortable" data-type="num">2θ_corr (°)</th><th class="sortable" data-type="num">σ(2θ) (°)</th><th class="sortable" data-type="num">d (Å)</th><th class="sortable" data-type="num">σ(d) (Å)</th><th class="sortable" data-type="num">Height</th><th class="sortable" data-type="num">FWHM (°)</th><th class="sortable" data-type="num">η</th><th class="sortable" data-type="num">Area</th><th class="sortable" data-type="num">p-value</th><th class="sortable" data-type="str">Flags / Regime</th></tr></thead><tbody>{''.join(peak_trs)}</tbody></table>
<div class="grid-2">{cal_card}{meta_card}</div>{micro_html}</section>
<details class="tier-fold"{fold_attr}><summary>Tier 2 — Diagnostics</summary>{q2}{sigma_banner}<table><thead><tr><th>Gate</th><th>Status</th><th>Description</th><th>Observed</th><th>Criterion</th><th>Diagnostics</th></tr></thead><tbody>{gate_trs}</tbody></table>
<div class="grid-2"><div><h3>Correlation Diagnostics</h3>{_encode_png_img(plots / "correlation.png", "Correlation Diagnostics")}</div><div><h3>Background Sensitivity</h3>{_encode_png_img(plots / "sensitivity.png", "Background Sensitivity")}</div></div></details>
<details class="tier-fold"{fold_attr}><summary>Tier 3 — Technical details</summary><div class="card"><strong>raw_sha256:</strong> <code>{_esc(raw_sha)}</code></div><div class="grid-2">
<div><h3>Overview (Diagnostic)</h3>{_encode_png_img(plots / "overview.png", "Overview")}</div><div><h3>Background Diagnostics</h3>{_encode_png_img(plots / "background.png", "Background Diagnostics")}</div><div><h3>Detection</h3>{_encode_png_img(plots / "detection.png", "Detection")}</div><div><h3>Calibration</h3>{_encode_png_img(plots / "calibration.png", "Calibration")}</div><div><h3>Gate Dashboard</h3>{_encode_png_img(plots / "gates.png", "Gate Dashboard")}</div><div><h3>Group Peak Fits</h3>{_encode_png_img(plots / "peak_fits.png", "Peak Fits")}</div></div>
<h3>Full Parameters Table</h3><table><thead><tr><th>Section</th><th>Key</th><th>Value</th><th>Type</th><th>Schema</th></tr></thead><tbody>{param_trs}</tbody></table></details><script>{_SORT_JS}</script></body></html>'''
    report_path = out / "report.html"
    report_path.write_text(html_doc, encoding="utf-8")
    return report_path
