"""Autorater tests: helpfulness (1-5) + completion (1-3), result parsing, aggregation.
Run: python -m demo.test_autorater"""
import sys, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from queryradar.types import Query, Cluster, AutoraterScores
from queryradar.config import AutoraterConfig, Config
from queryradar.autorater import autorate_cluster, _extract_result, _parse_scores
from queryradar.llm import make_client
from queryradar.datagen import make_query_dataset
from queryradar.pipeline import analyze

PASS = FAIL = 0
def check(n, c):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(c), FAIL + (not c)
    print(f"  {'PASS' if c else 'FAIL'}  {n}")


def main():
    cfg = AutoraterConfig(enabled=True, sample_size=8)
    llm = make_client("stub")

    print("result extraction (text / markdown / image)")
    qt = Query("1", "how do I sort a list", response="Use sorted().")
    txt, media = _extract_result(qt, cfg)
    check("inline text used", "sorted" in txt and media is None)

    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
        f.write("# Result\nFull markdown answer here.")
        md_path = f.name
    qm = Query("2", "explain X", result_kind="markdown", result_ref=md_path)
    txt2, media2 = _extract_result(qm, cfg)
    check("markdown file read from disk", "markdown answer" in txt2 and media2 is None)
    os.unlink(md_path)

    qi = Query("3", "make a chart", result_kind="image", result_ref="chart.png",
               response="[bar chart of revenue]")
    txt3, media3 = _extract_result(qi, cfg)
    check("image becomes media payload", media3 and media3[0]["kind"] == "image")
    check("image carries parsed-text fallback", media3[0]["parsed_text"] == "[bar chart of revenue]")

    print("score parsing + clamping")
    obj = {"scores": [{"id": 0, "helpfulness": 5}, {"id": 1, "helpfulness": 9},
                      {"id": 2, "helpfulness": 0}]}
    vals = _parse_scores(obj, "helpfulness", 1, 5, 3)
    check("valid score kept", vals[0] == 5)
    check("over-range clamped to 5", vals[1] == 5)
    check("under-range clamped to 1", vals[2] == 1)

    print("cluster autorating + aggregation")
    base, cur, _ = make_query_dataset(n_per_topic=30)
    qmap = {q.query_id: q for q in cur}
    ds_ids = [q.query_id for q in cur if q.meta.get("_topic") == "data_science"]
    cl = Cluster(cluster_id="c_ds", label="Data Science & ML", keywords=["data", "science", "ml"],
                 query_ids=ds_ids, window="current", size=len(ds_ids))
    scores = autorate_cluster(cl, qmap, llm, cfg)
    check("helpfulness in [1,5]", 1 <= scores.helpfulness <= 5)
    check("completion in [1,3]", 1 <= scores.completion <= 3)
    check("degraded cluster scores low helpfulness", scores.helpfulness <= 3)
    check("score distribution recorded", len(scores.helpfulness_dist) >= 1)
    check("n matches sample", scores.n == min(cfg.sample_size, len(ds_ids)))

    coding_ids = [q.query_id for q in cur if q.meta.get("_topic") == "coding"]
    cl2 = Cluster(cluster_id="c_code", label="Code & Debugging", keywords=["code", "debug", "python"],
                  query_ids=coding_ids, window="current", size=len(coding_ids))
    s2 = autorate_cluster(cl2, qmap, llm, cfg)
    check("good cluster scores higher than degraded", s2.helpfulness > scores.helpfulness)
    check("good cluster completion higher", s2.completion >= scores.completion)

    print("pipeline integration (autorate toggle)")
    c_on = Config(); c_on.autorate.enabled = True
    rep = analyze(base, cur, llm, config=c_on)
    rated = [c for c in rep.clusters if c.window == "current" and c.autorater
             and c.autorater.helpfulness is not None]
    check("autorater scores attached when enabled", len(rated) >= 1)

    c_off = Config()  # disabled by default
    rep2 = analyze(base, cur, llm, config=c_off)
    none_rated = all(c.autorater is None for c in rep2.clusters)
    check("autoraters skipped when disabled", none_rated)

    print("taxonomy tracks autorater history over time")
    from queryradar.taxonomy import Taxonomy
    tax = Taxonomy()
    tax.update(rep.clusters, "run_001")
    tax.update(rep.clusters, "run_002")
    has_help = any(len(e.helpfulness_history) >= 2 for e in tax.entries.values())
    check("helpfulness history accumulates across runs", has_help)

    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
