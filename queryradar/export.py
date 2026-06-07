"""Exporters — markdown (canonical), JSON (machine), interactive HTML dashboard.

Dashboard: KPI row with drift score, alerts panel, multi-dim quality bars,
2D cluster scatter, click-to-expand cluster cards, recommended actions.
Self-contained (opens offline); auto-refreshes from data.json when served.
"""
from __future__ import annotations

import dataclasses
import html
import json
import os

from .types import DriftReport, ClusterStatus

_EMOJI = {ClusterStatus.NEW:"🆕", ClusterStatus.GROWING:"📈", ClusterStatus.SHRINKING:"📉",
          ClusterStatus.DEAD:"💀", ClusterStatus.DEGRADED:"⚠️", ClusterStatus.STABLE:"✅"}
_COLOR = {ClusterStatus.NEW:"#3182ce", ClusterStatus.GROWING:"#38a169",
          ClusterStatus.SHRINKING:"#718096", ClusterStatus.DEAD:"#2d3748",
          ClusterStatus.DEGRADED:"#e53e3e", ClusterStatus.STABLE:"#68d391"}
_SEV = {"high":"#e53e3e", "medium":"#dd6b20", "low":"#718096"}


def to_json(report: DriftReport, indent: int = 2) -> str:
    return json.dumps(dataclasses.asdict(report), indent=indent, default=str)


def _current(report):
    return [c for c in report.clusters if c.window != "dead" and c.size > 0]


def to_markdown(report: DriftReport) -> str:
    m = report.metrics
    psi = f"PSI={m.psi} ({m.psi_label})" if m.psi is not None else ""
    L = ["# QueryRadar — Drift Analysis Report", "",
         f"_run `{report.run_id}` · {report.timestamp[:19]} · {report.n_queries} queries · "
         f"{report.n_clusters} clusters · {report.n_alerts} alerts{(' · ' + psi) if psi else ''}_", "",
         "## Summary", "", report.summary or "_(no summary)_", "",
         "## Drift Alerts", ""]
    if not report.alerts:
        L.append("_No significant drift detected._")
    for a in report.alerts:
        L += [f"### {_EMOJI.get(a.status,'')} [{a.severity.upper()}] {a.label}", a.detail]
        if a.sample_queries:
            L.append(f"> _{a.sample_queries[0]}_")
        L.append("")
    L += ["## Cluster Quality (multi-dimensional)", "",
          "| Cluster | Status | Size | Help | Acc | Fmt | Agg | Helpful(1-5) | Complete(1-3) | Failure modes |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for c in sorted(_current(report), key=lambda x: -(x.quality_score or 0)):
        q = c.quality
        h = f"{q.helpfulness:.1f}" if q else "—"
        a = f"{q.accuracy:.1f}" if q else "—"
        f_ = f"{q.format:.1f}" if q else "—"
        agg = f"{q.aggregate:.1f}" if q else "—"
        ar = c.autorater
        hr = f"{ar.helpfulness:.1f}" if ar and ar.helpfulness is not None else "—"
        cr = f"{ar.completion:.1f}" if ar and ar.completion is not None else "—"
        fm = ", ".join(c.failure_modes[:2]) or "none"
        L.append(f"| {_EMOJI.get(c.status,'')} {c.label} | {c.status.value} | {c.size} "
                 f"| {h} | {a} | {f_} | {agg} | {hr} | {cr} | {fm} |")
    L += ["", "## Recommended actions", ""]
    L += _actions_md(report)
    return "\n".join(L)


def _actions_md(report):
    out = []
    if report.metrics.psi and report.metrics.psi > 0.25:
        out.append(f"1. **Major distribution shift (PSI={report.metrics.psi:.3f}).** "
                   "Review the full eval suite.")
    for c in [x for x in report.clusters if x.status == ClusterStatus.NEW][:3]:
        out.append(f"- **Add eval coverage for '{c.label}'** — new cluster, no baseline presence.")
    for c in [x for x in report.clusters if x.status == ClusterStatus.DEGRADED][:2]:
        fms = "; ".join(c.failure_modes[:2]) or "quality regression"
        out.append(f"- **Investigate '{c.label}' regression** "
                   f"({c.baseline_quality:.1f}→{c.quality_score:.1f}): {fms}.")
    return out or ["_No immediate action required._"]


# ───────────────────────────────────────────────── HTML dashboard
_CSS = """
:root{--bg:#f7f8fa;--card:#fff;--bd:#e2e8f0;--mut:#718096}
*{box-sizing:border-box;margin:0;padding:0}
body{font:14px/1.6 -apple-system,Segoe UI,sans-serif;background:var(--bg);color:#1a202c;padding:20px}
.page{max-width:1180px;margin:0 auto}h1{font-size:24px}
.meta{color:var(--mut);font-size:13px;margin:2px 0 18px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:18px}
.kpi{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:14px;text-align:center}
.kpi .n{font-size:26px;font-weight:700}.kpi .l{font-size:11px;color:var(--mut);text-transform:uppercase}
.badge{display:inline-block;color:#fff;border-radius:20px;padding:5px 13px;font-weight:600;font-size:13px}
.g2{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:16px}
.card h3{font-size:13px;color:var(--mut);text-transform:uppercase;margin-bottom:10px}
.al{border-left:4px solid;border-radius:0 6px 6px 0;padding:8px 12px;margin:6px 0}
.pill{display:inline-block;color:#fff;border-radius:10px;padding:1px 8px;font-size:11px;margin-left:6px}
.cc{border:1px solid var(--bd);border-radius:8px;margin:6px 0;overflow:hidden}
.ch{display:flex;justify-content:space-between;align-items:center;padding:9px 13px;cursor:pointer}
.ch:hover{background:#f1f5f9}.cb{display:none;padding:10px 13px;border-top:1px solid var(--bd);font-size:13px;color:var(--mut)}
.cb.open{display:block}.dim{display:flex;align-items:center;gap:8px;margin:3px 0;font-size:12px}
.dim .lb{width:75px;color:var(--mut)}.dim .tr{flex:1;height:6px;background:#edf2f7;border-radius:3px}
.dim .fl{height:100%;border-radius:3px}.wrap{height:240px}
.act{background:#ebf8ff;border:1px solid #bee3f8;border-radius:10px;padding:16px;margin-top:16px}
.act h3{color:#2b6cb0}.act li{color:#2c5282;font-size:13px;margin:4px 0}
@media(max-width:700px){.kpis,.g2{grid-template-columns:1fr}}
"""


def to_html(report: DriftReport) -> str:
    m = report.metrics
    cur = _current(report)
    sevc = {"low":"#38a169","medium":"#dd6b20","high":"#e53e3e","critical":"#9b2c2c","unknown":"#718096"}
    sc = sevc.get(m.severity, "#718096")

    alerts = "".join(
        f'<div class="al" style="border-color:{_SEV.get(a.severity,"#718096")}">'
        f'{_EMOJI.get(a.status,"")} <b>{html.escape(a.label)}</b>'
        f'<span class="pill" style="background:{_SEV.get(a.severity,"#718096")}">{a.severity}</span>'
        f'<span style="font-size:12px;color:var(--mut)"> · {a.status.value}</span>'
        f'<div style="font-size:12px;color:#4a5568;margin-top:3px">{html.escape(a.detail)}</div></div>'
        for a in report.alerts[:10]) or "<p style='color:#38a169'>✅ No significant drift.</p>"

    cards = ""
    for i, c in enumerate(sorted(cur, key=lambda x: -(x.quality_score or 0))):
        q = c.quality
        bid = f"cb{i}"
        bars = ""
        if q:
            for k, lbl, col in [("helpfulness","Helpful","#38a169"),
                                ("accuracy","Accurate","#3182ce"),("format","Format","#805ad5")]:
                v = getattr(q, k)
                bars += (f'<div class="dim"><span class="lb">{lbl}</span>'
                         f'<div class="tr"><div class="fl" style="width:{v*10}%;background:{col}"></div></div>'
                         f'<span>{v:.1f}</span></div>')
        fails = "".join(f"<li>{html.escape(x)}</li>" for x in c.failure_modes[:3]) or "<li>None noted</li>"
        chg = ""
        if c.baseline_size:
            d = c.size - c.baseline_size
            chg = f" ({'+' if d>=0 else ''}{d} vs base)"
        ar = c.autorater
        ar_html = ""
        if ar and (ar.helpfulness is not None or ar.completion is not None):
            hv = f"{ar.helpfulness:.1f}/5" if ar.helpfulness is not None else "—"
            cv = f"{ar.completion:.1f}/3" if ar.completion is not None else "—"
            ar_html = (f'<div style="margin-top:6px;font-size:12px">'
                       f'<b>Autorater</b> · helpfulness <b>{hv}</b> · '
                       f'task completion <b>{cv}</b> · n={ar.n}</div>')
        ar_badge = ""
        if ar and ar.helpfulness is not None:
            hc = "#e53e3e" if ar.helpfulness < 2.5 else "#dd6b20" if ar.helpfulness < 3.5 else "#38a169"
            ar_badge = f'<span style="margin-left:8px;color:{hc};font-size:12px">👍 {ar.helpfulness:.1f}/5</span>'
        cards += (
            f'<div class="cc"><div class="ch" onclick="t(\'{bid}\')">'
            f'<span>{_EMOJI.get(c.status,"")} <b>{html.escape(c.label)}</b>'
            f'<span style="font-size:12px;color:var(--mut)"> · n={c.size}{html.escape(chg)}</span></span>'
            f'<span><span class="pill" style="background:{_COLOR.get(c.status,"#718096")}">{c.status.value}</span>'
            f'<span style="margin-left:8px">⭐ {c.quality_score:.1f}</span>{ar_badge}</span></div>'
            f'<div class="cb" id="{bid}"><div style="display:grid;grid-template-columns:1fr 1fr;gap:12px">'
            f'<div><b>Quality</b>{bars}{ar_html}</div><div><b>Failure modes</b>'
            f'<ul style="padding-left:14px">{fails}</ul></div></div></div></div>')

    labels = json.dumps([c.label[:22] for c in cur])
    hs = json.dumps([round(c.quality.helpfulness,1) if c.quality else 0 for c in cur])
    as_ = json.dumps([round(c.quality.accuracy,1) if c.quality else 0 for c in cur])
    fs = json.dumps([round(c.quality.format,1) if c.quality else 0 for c in cur])
    cs = json.dumps([c.size for c in cur])
    bs = json.dumps([c.baseline_size or 0 for c in cur])
    cols = json.dumps([_COLOR.get(c.status,"#718096") for c in cur])
    scatter = json.dumps([{"x":c.proj[0],"y":c.proj[1],"label":c.label[:20],
                           "color":_COLOR.get(c.status,"#718096")} for c in cur if c.proj])

    acts = ""
    items = ""
    if m.psi and m.psi > 0.25:
        items += f"<li>🚨 Major shift (PSI={m.psi:.3f}). Review the eval suite.</li>"
    for c in [x for x in report.clusters if x.status==ClusterStatus.NEW][:3]:
        items += f"<li>➕ Add eval coverage for <b>{html.escape(c.label)}</b>.</li>"
    for c in [x for x in report.clusters if x.status==ClusterStatus.DEGRADED][:2]:
        items += f"<li>🔧 Investigate <b>{html.escape(c.label)}</b> regression.</li>"
    if items:
        acts = f'<div class="act"><h3>🎯 Recommended actions</h3><ul style="padding-left:16px">{items}</ul></div>'

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QueryRadar · {html.escape(report.run_id)}</title><style>{_CSS}</style></head>
<body><div class="page">
<h1>🔭 QueryRadar</h1>
<div class="meta">run <code>{html.escape(report.run_id)}</code> · {html.escape(report.timestamp[:19])} ·
 <a href="report.json" style="color:#3182ce">report.json</a></div>
<div class="kpis">
 <div class="kpi"><div class="n">{report.n_queries}</div><div class="l">Queries</div></div>
 <div class="kpi"><div class="n">{report.n_clusters}</div><div class="l">Clusters</div></div>
 <div class="kpi"><div class="n">{report.n_alerts}</div><div class="l">Alerts</div></div>
 <div class="kpi"><div class="n"><span class="badge" style="background:{sc}">
   {('PSI '+format(m.psi,'.3f')) if m.psi is not None else 'PSI n/a'}</span></div>
   <div class="l">{m.psi_label} · JSD {format(m.jsd,'.3f') if m.jsd is not None else 'n/a'}</div></div>
</div>
<div class="g2">
 <div class="card"><h3>📡 Drift Alerts</h3>{alerts}</div>
 <div class="card"><h3>📊 Volume: baseline vs current</h3><div class="wrap"><canvas id="vol"></canvas></div></div>
</div>
<div class="g2">
 <div class="card"><h3>⭐ Multi-dimensional quality</h3><div class="wrap"><canvas id="qual"></canvas></div></div>
 <div class="card"><h3>🗺 Cluster map</h3><div class="wrap"><canvas id="sc"></canvas></div></div>
</div>
<div class="card"><h3>🗂 Cluster details <span style="font-weight:400;font-size:11px">(click to expand)</span></h3>{cards}</div>
<div class="card" style="margin-top:16px"><h3>📋 Summary</h3><p>{html.escape(report.summary or '')}</p></div>
{acts}
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<script>
function t(id){{document.getElementById(id).classList.toggle('open')}}
if(location.protocol!='file:')setTimeout(()=>location.reload(),60000);
const L={labels};
new Chart(vol,{{type:'bar',data:{{labels:L,datasets:[
 {{label:'Baseline',data:{bs},backgroundColor:'#a0aec0',borderRadius:3}},
 {{label:'Current',data:{cs},backgroundColor:{cols},borderRadius:3}}]}},
 options:{{plugins:{{legend:{{position:'top'}}}},scales:{{x:{{ticks:{{font:{{size:10}},maxRotation:30}}}}}}}}}});
new Chart(qual,{{type:'bar',data:{{labels:L,datasets:[
 {{label:'Helpful',data:{hs},backgroundColor:'rgba(56,161,105,.8)'}},
 {{label:'Accurate',data:{as_},backgroundColor:'rgba(49,130,206,.8)'}},
 {{label:'Format',data:{fs},backgroundColor:'rgba(128,90,213,.8)'}}]}},
 options:{{indexAxis:'y',plugins:{{legend:{{position:'top'}}}},scales:{{x:{{min:0,max:10}},y:{{ticks:{{font:{{size:10}}}}}}}}}}}});
const SD={scatter};
if(SD.length){{new Chart(sc,{{type:'scatter',data:{{datasets:[{{data:SD,
 backgroundColor:SD.map(d=>d.color),pointRadius:8}}]}},
 options:{{plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{label:c=>c.raw.label}}}}}},
 scales:{{x:{{display:false}},y:{{display:false}}}}}}}});}}
else{{sc.parentElement.innerHTML='<p style="color:#718096;padding:20px">Scatter available with real embeddings.</p>';}}
</script></body></html>"""


def write_all(report: DriftReport, out_dir: str = ".", stem: str = "report",
              html_too: bool = True) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for ext, fn in [("md", to_markdown), ("json", to_json)] + ([("html", to_html)] if html_too else []):
        p = os.path.join(out_dir, f"{stem}.{ext}")
        with open(p, "w", encoding="utf-8") as f:
            f.write(fn(report))
        written.append(p)
    with open(os.path.join(out_dir, "data.json"), "w") as f:
        f.write(to_json(report))
    return written
