"""Pipeline — orchestrate the full analysis: load → embed → dedup → cluster →
judge (parallel) → drift (BH) → distribution-drift → report."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from .types import DriftReport
from .config import Config, DEFAULT
from .embedder import TfidfEmbedder, embed_queries, project_2d
from .dedup import deduplicate
from .clusterer import build_clusters
from .judge import judge_cluster
from .drift import classify_drift, quality_drift, build_alerts, compute_distribution_drift
from .taxonomy import Taxonomy


def analyze(baseline: list, current: list, llm,
            config: Config | None = None,
            taxonomy: Taxonomy | None = None,
            run_id: str | None = None) -> DriftReport:
    cfg = config or DEFAULT
    run_id = run_id or f"run_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    all_q = baseline + current
    if not all_q:
        return DriftReport(run_id=run_id, timestamp=datetime.utcnow().isoformat(),
                           n_queries=0, n_clusters=0, n_alerts=0)

    # embed full corpus once (shared vocabulary)
    all_vecs, _ = embed_queries(all_q, cfg=cfg.embed)
    base_vecs, cur_vecs = all_vecs[:len(baseline)], all_vecs[len(baseline):]
    all_texts = [q.text for q in all_q]

    # dedup each window
    base_q, base_vecs, base_dd = deduplicate(baseline, base_vecs, cfg.drift.dedup_threshold)
    cur_q,  cur_vecs,  cur_dd  = deduplicate(current,  cur_vecs,  cfg.drift.dedup_threshold)

    # cluster
    base_clusters = build_clusters(base_q, base_vecs, llm, all_texts, "baseline", cfg.cluster) if base_q else []
    cur_clusters  = build_clusters(cur_q,  cur_vecs,  llm, all_texts, "current",  cfg.cluster)

    # quality (parallel)
    qmap = {q.query_id: q for q in all_q}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(judge_cluster, c, qmap, llm, cfg.quality)
                for c in base_clusters + cur_clusters]
        for f in as_completed(futs):
            try: f.result()
            except Exception: pass

    # per-result autoraters (helpfulness 1-5, completion 1-3) — optional, parallel
    if cfg.autorate.enabled:
        from .autorater import autorate_cluster
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(autorate_cluster, c, qmap, llm, cfg.autorate)
                    for c in base_clusters + cur_clusters]
            for f in as_completed(futs):
                try: f.result()
                except Exception: pass

    # drift
    all_clusters = classify_drift(base_clusters, cur_clusters, cfg.drift)
    quality_drift(all_clusters, cfg.drift, cfg.quality.degraded_threshold)
    alerts = build_alerts(all_clusters)
    metrics = compute_distribution_drift(base_clusters, cur_clusters, cfg.drift.sim_threshold)

    # 2D projection for scatter
    if cur_vecs.shape[0] >= 3:
        proj = project_2d(cur_vecs)
        ids = [q.query_id for q in cur_q]
        for c in (x for x in all_clusters if x.window == "current"):
            idx = [i for i, qid in enumerate(ids) if qid in set(c.query_ids)]
            if idx:
                c.proj = (round(float(proj[idx, 0].mean()), 3),
                          round(float(proj[idx, 1].mean()), 3))

    summary = _summary(metrics, alerts, llm)
    if taxonomy:
        taxonomy.update(all_clusters, run_id)

    return DriftReport(
        run_id=run_id, timestamp=datetime.utcnow().isoformat(),
        n_queries=len(all_q), n_clusters=len([c for c in cur_clusters if c.size > 0]),
        n_alerts=len(alerts), clusters=all_clusters, alerts=alerts, metrics=metrics,
        summary=summary, dedup={"baseline": base_dd, "current": cur_dd},
        taxonomy_version=taxonomy.version if taxonomy else 1)


def _summary(metrics, alerts, llm) -> str:
    psi = f"PSI={metrics.psi} ({metrics.psi_label})" if metrics.psi is not None else "n/a"
    hint = {"psi": psi, "alerts": [f"{a.label} ({a.status.value})" for a in alerts[:5]]}
    sys = "Summarize query distribution drift for an ML team. Mention the drift score and top alerts. 2-3 sentences."
    prompt = f"Drift: {psi}\nAlerts: {hint['alerts']}\n<hint>{json.dumps(hint)}</hint>"
    try:
        obj, _ = llm.complete_json(sys, prompt, intent="drift_summary")
        return obj.get("summary", "")
    except Exception:
        return ""
