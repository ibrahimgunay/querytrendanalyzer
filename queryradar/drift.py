"""Drift detection — statistically rigorous cluster comparison.

Every claim is evidence-backed: chi-square on volume proportions, BH correction
across all cluster tests, Cohen's h effect-size gating, PSI/JSD on the full
distribution. Status: NEW / GROWING / SHRINKING / DEAD / STABLE / DEGRADED.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2_contingency

from .types import Cluster, ClusterStatus, DriftAlert, DriftMetrics
from .config import DriftConfig, DEFAULT
from .stats import benjamini_hochberg, cohens_h, overall_drift


def _cosine(a, b):
    va, vb = np.array(a, float), np.array(b, float)
    d = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / d) if d > 0 else 0.0


def match_clusters(baseline, current, sim_threshold=0.65):
    mapping = {}
    for cur in current:
        best, best_s = None, -1.0
        for base in baseline:
            if not cur.centroid or not base.centroid:
                continue
            s = _cosine(cur.centroid, base.centroid)
            if s > best_s:
                best_s, best = s, base.cluster_id
        mapping[cur.cluster_id] = best if best_s >= sim_threshold else None
    return mapping


def _prop_p(n_cur, tot_cur, n_base, tot_base):
    if tot_cur < 1 or tot_base < 1:
        return 1.0
    table = [[n_cur, max(0, tot_cur - n_cur)], [n_base, max(0, tot_base - n_base)]]
    try:
        return float(chi2_contingency(table, correction=False)[1])
    except Exception:
        return 1.0


def classify_drift(baseline, current, cfg: DriftConfig | None = None):
    cfg = cfg or DEFAULT.drift
    tot_base = sum(c.size for c in baseline)
    tot_cur = sum(c.size for c in current)
    mapping = match_clusters(baseline, current, cfg.sim_threshold)
    base_by_id = {c.cluster_id: c for c in baseline}
    matched = {v for v in mapping.values() if v}

    pairs = []
    for cur in current:
        bid = mapping.get(cur.cluster_id)
        if bid is None:
            continue
        base = base_by_id[bid]
        pairs.append((cur.cluster_id, _prop_p(cur.size, tot_cur, base.size, tot_base),
                      cur.size / tot_cur if tot_cur else 0,
                      base.size / tot_base if tot_base else 0))
    rejects, _ = benjamini_hochberg([p for _, p, _, _ in pairs], cfg.alpha) if pairs else ([], [])
    pinfo = {cid: (rej, sc, sb) for (cid, _, sc, sb), rej in zip(pairs, rejects)}

    for cur in current:
        bid = mapping.get(cur.cluster_id)
        if bid is None:
            cur.status = ClusterStatus.NEW
            cur.baseline_size = 0
            continue
        base = base_by_id[bid]
        cur.baseline_size = base.size
        cur.baseline_quality = base.quality_score
        info = pinfo.get(cur.cluster_id)
        if not info:
            cur.status = ClusterStatus.STABLE
            continue
        rej, sc, sb = info
        if not rej or abs(cohens_h(sc, sb)) < cfg.min_effect_h:
            cur.status = ClusterStatus.STABLE
        else:
            cur.status = ClusterStatus.GROWING if sc > sb else ClusterStatus.SHRINKING

    dead = [Cluster(cluster_id=f"dead_{b.cluster_id}", label=b.label,
                    status=ClusterStatus.DEAD, window="dead", size=0, baseline_size=b.size)
            for b in baseline if b.cluster_id not in matched]
    return current + dead


def quality_drift(clusters, cfg: DriftConfig | None = None,
                  threshold: float | None = None):
    th = threshold if threshold is not None else DEFAULT.quality.degraded_threshold
    for c in clusters:
        if (c.quality_score is not None and c.baseline_quality is not None
                and c.baseline_quality - c.quality_score >= th):
            c.status = ClusterStatus.DEGRADED


def compute_distribution_drift(baseline, current, sim_threshold=0.65) -> DriftMetrics:
    mapping = match_clusters(baseline, current, sim_threshold)
    base_by_id = {c.cluster_id: c for c in baseline}
    tot_base = sum(c.size for c in baseline) or 1
    tot_cur = sum(c.size for c in current) or 1
    b_props, c_props = [], []
    for cur in current:
        bid = mapping.get(cur.cluster_id)
        b_props.append(base_by_id[bid].size / tot_base if bid else 0.0)
        c_props.append(cur.size / tot_cur)
    if not c_props:
        return DriftMetrics()
    return overall_drift(b_props, c_props)


def build_alerts(clusters):
    sev = {ClusterStatus.NEW: "high", ClusterStatus.DEGRADED: "high",
           ClusterStatus.GROWING: "medium", ClusterStatus.DEAD: "medium",
           ClusterStatus.SHRINKING: "low"}
    detail = {
        ClusterStatus.NEW: "Absent in baseline — genuinely emerging query type.",
        ClusterStatus.GROWING: "Volume share significantly increased (BH-corrected p<α, |h|≥0.2).",
        ClusterStatus.SHRINKING: "Volume share significantly decreased.",
        ClusterStatus.DEAD: "Present in baseline, absent in current window.",
        ClusterStatus.DEGRADED: "Quality score dropped ≥1 point vs baseline.",
    }
    alerts = [DriftAlert(c.cluster_id, c.label, c.status, detail.get(c.status, ""),
                         sev.get(c.status, "low"), c.exemplar_queries[:2])
              for c in clusters if c.status != ClusterStatus.STABLE]
    alerts.sort(key=lambda a: {"high": 0, "medium": 1, "low": 2}[a.severity])
    return alerts
