"""Core tests: loader, embedder, c-TF-IDF, stats, dedup, drift gates.
Run: python -m demo.test_core"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from queryradar.loader import queries_to_csv, load_rows, infer_colmap
from queryradar.embedder import TfidfEmbedder, embed_queries
from queryradar.labeler import ctfidf_keywords, keywords_to_label
from queryradar.stats import benjamini_hochberg, cohens_h, psi, jsd, overall_drift
from queryradar.dedup import deduplicate
from queryradar.drift import match_clusters, classify_drift, build_alerts, quality_drift
from queryradar.types import Cluster, ClusterStatus, Query, QualityVector
from queryradar.datagen import make_query_dataset
import csv, io

PASS = FAIL = 0
def check(n, c):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(c), FAIL + (not c)
    print(f"  {'PASS' if c else 'FAIL'}  {n}")


def _cl(cid, lbl, size, cen, win="current", q=None, bq=None, bs=None):
    c = Cluster(cluster_id=cid, label=lbl, size=size, centroid=cen, window=win,
                baseline_quality=bq, baseline_size=bs)
    c.query_ids = [f"q{i}" for i in range(size)]
    if q is not None:
        c.quality = QualityVector(aggregate=q)
    return c


def main():
    base, current, truth = make_query_dataset(n_per_topic=30, seed=42)

    print("loader")
    txt = queries_to_csv(current[:20])
    rows = list(csv.DictReader(io.StringIO(txt)))
    back = load_rows(rows)
    check("round-trip count", len(back) == 20)
    check("window preserved", all(q.window == "current" for q in back))
    check("colmap infers text", "text" in infer_colmap(list(rows[0].keys())))

    print("embedder")
    emb = TfidfEmbedder()
    vecs = emb.fit_embed([q.text for q in current[:50]])
    check("rows match", vecs.shape[0] == 50)
    check("unit-normed", np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5))

    print("c-TF-IDF labeler")
    ds = [q.text for q in current if q.meta.get("_topic") == "data_science"]
    kws = ctfidf_keywords(ds, [q.text for q in current], n_terms=5)
    check("keywords extracted", len(kws) >= 2)
    check("label non-empty", len(keywords_to_label(kws)) > 3)

    print("stats")
    rej, adj = benjamini_hochberg([0.001, 0.04, 0.3, 0.8, 0.002])
    check("BH rejects low", rej[0] and rej[4])
    check("BH keeps high", not rej[2] and not rej[3])
    check("adjusted >= raw", all(a >= r for a, r in zip(adj, [0.001,0.04,0.3,0.8,0.002])))
    check("cohens_h large for different", cohens_h(0.8, 0.2) > 0.5)
    check("cohens_h ~0 for equal", abs(cohens_h(0.5, 0.5)) < 1e-6)
    check("PSI ~0 identical", abs(psi([.5,.5],[.5,.5])) < 0.01)
    check("PSI large for shift", psi([.8,.2],[.2,.8]) > 0.25)
    check("JSD in [0,1]", 0 <= jsd([.9,.1],[.1,.9]) <= 1)
    check("JSD ~0 identical", jsd([.5,.5],[.5,.5]) < 0.01)
    dm = overall_drift([80,20],[20,80])
    check("overall drift severity high/critical", dm.severity in ("high","critical"))
    check("overall drift has psi+jsd", dm.psi is not None and dm.jsd is not None)

    print("dedup")
    sample = current[:30]
    vs, _ = embed_queries(sample)
    vs[1] = vs[0]
    dq, dv, st = deduplicate(sample, vs, threshold=0.99)
    check("removes duplicate", len(dq) < len(sample))
    check("stats populated", st["n_removed"] >= 1)
    check("ratio in [0,1]", 0 <= st["dedup_ratio"] <= 1)

    print("drift classification")
    bc = [_cl("b0","Coding",50,[1,0,0,0],"baseline",q=7.5),
          _cl("b1","Math",40,[0,1,0,0],"baseline",q=7.5)]
    cc = [_cl("c0","Coding help",50,[.99,.1,0,0],"current",q=7.5,bq=7.5),
          _cl("c1","Math q",15,[.1,.99,0,0],"current",q=5.5,bq=7.5,bs=40),
          _cl("c2","AI regs",30,[0,0,1,0],"current",q=6.5)]
    res = classify_drift(bc, cc)
    st = {c.cluster_id: c.status for c in res}
    check("stable detected", st.get("c0") == ClusterStatus.STABLE)
    check("new detected", st.get("c2") == ClusterStatus.NEW)
    quality_drift(res)
    check("degraded detected", {c.cluster_id: c.status for c in res}.get("c1") == ClusterStatus.DEGRADED)
    al = build_alerts(res)
    sev = {a.cluster_id: a.severity for a in al}
    check("new is high", sev.get("c2") == "high")
    check("degraded is high", sev.get("c1") == "high")
    check("stable no alert", "c0" not in sev)
    check("alerts high-first", al[0].severity == "high")

    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
