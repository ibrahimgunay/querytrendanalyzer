"""SOTA drift statistics — the production monitoring toolkit.

PSI (Population Stability Index): overall distribution shift, industry standard.
JSD (Jensen-Shannon Divergence): symmetric, bounded [0,1] info-theoretic distance.
Benjamini-Hochberg: false-discovery-rate control across many cluster tests.
Cohen's h: effect size for proportions — guards against tiny "significant" shifts.
"""
from __future__ import annotations

import numpy as np
from scipy.special import rel_entr

from .types import DriftMetrics


def benjamini_hochberg(p_values: list[float], alpha: float = 0.05):
    n = len(p_values)
    if n == 0:
        return [], []
    order = np.argsort(p_values)
    ranked = np.empty(n)
    ranked[order] = np.arange(1, n + 1)
    adj = np.minimum(1.0, np.array(p_values) * n / ranked)
    for i in range(n - 2, -1, -1):
        adj[order[i]] = min(adj[order[i]], adj[order[i + 1]])
    return (adj < alpha).tolist(), adj.tolist()


def cohens_h(p1: float, p2: float) -> float:
    return float(2 * np.arcsin(np.sqrt(max(0, p1))) -
                 2 * np.arcsin(np.sqrt(max(0, p2))))


def psi(baseline, current, eps=1e-6) -> float:
    b = np.array(baseline, dtype=float) + eps
    c = np.array(current, dtype=float) + eps
    b /= b.sum(); c /= c.sum()
    return float(np.sum((c - b) * np.log(c / b)))


def jsd(p, q, eps=1e-9) -> float:
    p = np.array(p, dtype=float) + eps
    q = np.array(q, dtype=float) + eps
    p /= p.sum(); q /= q.sum()
    m = (p + q) / 2
    return float(np.clip((rel_entr(p, m).sum() + rel_entr(q, m).sum()) / 2 / np.log(2), 0, 1))


def psi_label(s): return "stable" if s < 0.1 else "minor shift" if s < 0.25 else "major shift"
def jsd_label(s): return "negligible" if s < 0.05 else "moderate" if s < 0.15 else "large"


def overall_drift(baseline_sizes, current_sizes) -> DriftMetrics:
    b, c = np.array(baseline_sizes, float), np.array(current_sizes, float)
    if b.sum() == 0 or c.sum() == 0:
        return DriftMetrics()
    p, j = psi(b, c), jsd(b, c)
    sev = "critical" if p > 0.4 else "high" if p > 0.25 else "medium" if p > 0.1 else "low"
    return DriftMetrics(psi=round(p, 4), jsd=round(j, 4), severity=sev,
                        psi_label=psi_label(p), jsd_label=jsd_label(j))
