"""Pipeline integration tests — structural correctness, stats, exports, taxonomy.
Component-level drift logic is verified in test_core with known-answer clusters;
here we verify the pipeline runs end-to-end and produces valid, complete output.
Run: python -m demo.test_pipeline"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from queryradar.datagen import make_query_dataset
from queryradar.llm import make_client
from queryradar.pipeline import analyze
from queryradar.export import to_json, to_markdown, to_html
from queryradar.taxonomy import Taxonomy

PASS = FAIL = 0
def check(n, c):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(c), FAIL + (not c)
    print(f"  {'PASS' if c else 'FAIL'}  {n}")


def main():
    base, cur, _ = make_query_dataset(n_per_topic=40, seed=42)
    report = analyze(base, cur, make_client("stub"))

    print("structural correctness")
    check("runs", report is not None)
    check("has summary", bool(report.summary))
    check("n_queries correct", report.n_queries == len(base) + len(cur))
    check("clusters found", report.n_clusters >= 2)
    check("current clusters labelled",
          all(c.label for c in report.clusters if c.window == "current"))
    check("current clusters have quality",
          all(c.quality is not None
              for c in report.clusters if c.window == "current" and c.size > 0))
    check("quality in range",
          all(0 <= c.quality_score <= 10
              for c in report.clusters if c.quality_score is not None))

    print("multi-dimensional quality")
    cc = next((c for c in report.clusters if c.window == "current" and c.quality), None)
    check("has 3 dims", cc and all(getattr(cc.quality, d) >= 0
                                   for d in ("helpfulness","accuracy","format")))
    check("aggregate is harmonic-ish", cc and cc.quality.aggregate > 0)

    print("drift metrics")
    m = report.metrics
    check("PSI computed", m.psi is not None)
    check("JSD computed", m.jsd is not None)
    check("severity labelled", m.severity in ("low","medium","high","critical","unknown"))
    check("psi_label set", m.psi_label in ("stable","minor shift","major shift","unknown"))

    print("dedup recorded")
    check("dedup present", "baseline" in report.dedup and "current" in report.dedup)
    check("ratio in [0,1]", 0 <= report.dedup["current"]["dedup_ratio"] <= 1)

    print("taxonomy")
    tax = Taxonomy()
    tax.update(report.clusters, "run_001")
    tax.update(report.clusters, "run_002")
    check("populated", len(tax.entries) > 0)
    check("run count >= 2", any(e.run_count >= 2 for e in tax.entries.values()))
    check("size history tracked", any(len(e.size_history) >= 2 for e in tax.entries.values()))

    print("exports — markdown")
    md = to_markdown(report)
    check("header", "# QueryRadar" in md)
    check("alerts section", "## Drift Alerts" in md)
    check("quality table", "| Cluster |" in md)
    check("recommended actions", "## Recommended actions" in md)

    print("exports — json")
    obj = json.loads(to_json(report))
    check("valid dict", isinstance(obj, dict))
    check("clusters serialised", len(obj["clusters"]) == len(report.clusters))
    check("metrics serialised", "metrics" in obj and "psi" in obj["metrics"])

    print("exports — html")
    h = to_html(report)
    check("html doc", "<!doctype html>" in h)
    check("chart.js", "chart.umd.min.js" in h)
    check("PSI shown", "PSI" in h)
    check("scatter canvas", "id=\"sc\"" in h)
    check("multi-dim bars", "Helpful" in h)
    check("expand JS", "function t(" in h)

    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
