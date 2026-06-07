#!/usr/bin/env python3
"""
run_sample.py — run queryradar on the bundled sample eval data.

Usage (from the unpacked queryradar directory):
    python run_sample.py

What it does:
  1. Generates sample_data/baseline.csv and sample_data/current.csv
     (real AI-assistant queries with planted drift — see below)
  2. Runs the full queryradar pipeline (embed → cluster → drift → quality judge)
  3. Writes reports/report.html, reports/report.md, reports/report.json
  4. Prints the drift alerts and summary to your terminal
  5. Tells you how to open the interactive dashboard

Planted truth (what you should see in the output):
  🆕 NEW       ai_safety    — AI safety/regulation queries (0 baseline → 25 current)
  📈 GROWING   coding       — coding help queries +40% (20 → 28)
  📉 SHRINKING products     — product questions -33% (18 → 12)
  ⚠️  DEGRADED  data_science — same volume, but responses are bad in current window
  ✅ STABLE    writing, concepts — unchanged

Requires: numpy, scipy, scikit-learn  (all in pyproject.toml requirements)
No internet connection needed. No API key needed (uses the offline stub LLM).
"""
import os
import sys

# make sure the package is importable when run from the project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from queryradar.sample_data import generate
from queryradar.loader import load_csv
from queryradar.llm import make_client
from queryradar.pipeline import analyze
from queryradar.export import write_all
from queryradar.types import ClusterStatus

_STATUS_EMOJI = {
    ClusterStatus.NEW:       "🆕 NEW",
    ClusterStatus.GROWING:   "📈 GROWING",
    ClusterStatus.SHRINKING: "📉 SHRINKING",
    ClusterStatus.DEAD:      "💀 DEAD",
    ClusterStatus.DEGRADED:  "⚠️  DEGRADED",
    ClusterStatus.STABLE:    "✅ STABLE",
}
_SEV_COLOR = {"high": "\033[91m", "medium": "\033[93m", "low": "\033[90m"}
_RESET = "\033[0m"
_BOLD = "\033[1m"


def main():
    print(f"\n{_BOLD}{'='*60}")
    print("  queryradar — sample data run")
    print(f"{'='*60}{_RESET}")

    # ── Step 0: generate sample CSVs ─────────────────────────────
    print(f"\n{_BOLD}[1/4] Generating sample data...{_RESET}")
    base_path, cur_path = generate(output_dir="sample_data")
    baseline = load_csv(base_path, window="baseline")
    current  = load_csv(cur_path,  window="current")
    print(f"      baseline: {len(baseline)} queries | current: {len(current)} queries")

    # ── Step 1-3: full pipeline ───────────────────────────────────
    print(f"\n{_BOLD}[2/4] Running the analysis pipeline...{_RESET}")
    print("      embed → cluster → drift-detect → quality-judge")
    llm = make_client("stub")    # offline deterministic LLM
    report = analyze(baseline, current, llm)

    # ── Step 4: write output files ────────────────────────────────
    print(f"\n{_BOLD}[3/4] Writing reports...{_RESET}")
    out_dir = "reports"
    paths = write_all(report, out_dir=out_dir, html_too=True)
    for p in paths:
        print(f"      {p}")

    # ── Step 5: print report to terminal ─────────────────────────
    print(f"\n{_BOLD}[4/4] Results{_RESET}")
    print(f"\n  Queries analysed : {report.n_queries}")
    print(f"  Clusters found   : {report.n_clusters}")
    m = report.metrics
    if m.psi is not None:
        print(f"  Drift score (PSI): {m.psi:.4f}  — {m.psi_label}")
        print(f"  Drift score (JSD): {m.jsd:.4f}  — {m.jsd_label}")
    dedup = report.dedup
    if dedup:
        br = dedup.get("baseline", {}).get("dedup_ratio", 0)
        cr = dedup.get("current",  {}).get("dedup_ratio", 0)
        print(f"  Dedup removed    : {br:.0%} baseline · {cr:.0%} current")

    print(f"\n  {_BOLD}Summary:{_RESET}")
    print(f"  {report.summary}\n")

    if report.alerts:
        print(f"  {_BOLD}Drift alerts ({report.n_alerts}):{_RESET}")
        for a in report.alerts:
            sev_col = _SEV_COLOR.get(a.severity, "")
            status_str = _STATUS_EMOJI.get(a.status, a.status.value)
            print(f"  {sev_col}[{a.severity.upper():6}]{_RESET} "
                  f"{status_str:<14}  {a.label}")
            print(f"           {a.detail}")
            if a.sample_queries:
                print(f"           > \"{a.sample_queries[0][:70]}\"")
        print()
    else:
        print("  No significant drift detected.\n")

    print(f"  {_BOLD}Cluster quality (current window):{_RESET}")
    cur_clusters = sorted(
        [c for c in report.clusters if c.window == "current" and c.size > 0],
        key=lambda c: -(c.quality_score or 0))
    for c in cur_clusters:
        qv = c.quality
        h = qv.helpfulness if qv else "?"
        a_ = qv.accuracy if qv else "?"
        f_ = qv.format if qv else "?"
        q = f"{c.quality_score:.1f}" if c.quality_score is not None else "  ?"
        status_col = "\033[91m" if c.status in (ClusterStatus.DEGRADED, ClusterStatus.NEW) \
                     else "\033[92m" if c.status == ClusterStatus.GROWING else ""
        print(f"  {status_col}{c.label[:32]:32}{_RESET} "
              f"agg={q}  H={h if isinstance(h,str) else f'{h:.1f}'}  "
              f"A={a_ if isinstance(a_,str) else f'{a_:.1f}'}  "
              f"F={f_ if isinstance(f_,str) else f'{f_:.1f}'}  "
              f"[{c.status.value}]")

    # recommended actions
    new_cs  = [c for c in report.clusters if c.status == ClusterStatus.NEW]
    deg_cs  = [c for c in report.clusters if c.status == ClusterStatus.DEGRADED]
    if new_cs or deg_cs:
        print(f"\n  {_BOLD}Recommended actions:{_RESET}")
        for c in new_cs[:3]:
            print(f"  ➕ Add eval items for '{c.label}' — new cluster, no baseline coverage")
        for c in deg_cs[:2]:
            fms = "; ".join(c.failure_modes[:2]) if c.failure_modes else "quality regression"
            print(f"  🔧 Investigate '{c.label}' regression — {fms}")

    print(f"\n{_BOLD}{'='*60}")
    print(f"  Dashboard: open reports/report.html in your browser")
    print(f"  Markdown : reports/report.md")
    print(f"  Raw data : reports/report.json")
    print(f"  Serve    : python -m queryradar serve --out reports")
    print(f"{'='*60}{_RESET}\n")


if __name__ == "__main__":
    main()
