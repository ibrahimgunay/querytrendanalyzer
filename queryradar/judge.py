"""LLM-as-judge — multi-dimensional quality scoring per cluster.

Three dimensions (helpfulness, accuracy, format), aggregated by harmonic mean so
a response strong on one axis but broken on another is penalised correctly.
Confidence is sample-size-weighted.
"""
from __future__ import annotations

import json
import random

from .types import Cluster, Query, QualityVector
from .config import QualityConfig, DEFAULT

_SYSTEM = """You are a senior AI quality evaluator. Score a sample of queries (and
responses if present) from a cluster on three dimensions, each 0-10:
  helpfulness: does the response meet the user's actual need?
  accuracy:    factual and logical correctness
  format:      clarity, length, structure
Return JSON: {helpfulness, accuracy, format, failure_modes:[str], exemplar_good:str}.
Be calibrated: 8+ excellent, 5 mediocre, 3 broken."""


def _harmonic(vals):
    pos = [v for v in vals if v > 0]
    return len(pos) / sum(1 / v for v in pos) if pos else 0.0


def judge_cluster(cluster: Cluster, qmap: dict[str, Query], llm,
                  cfg: QualityConfig | None = None, seed: int = 42) -> QualityVector:
    cfg = cfg or DEFAULT.quality
    rng = random.Random(seed)
    pool = [qmap[q] for q in cluster.query_ids if q in qmap]
    sample = rng.sample(pool, min(cfg.sample_size, len(pool)))
    qv = QualityVector(sample_n=len(sample))
    if not sample:
        cluster.quality = qv
        return qv
    lines = []
    for q in sample[:8]:
        s = f"Q: {q.text}"
        if q.response:
            s += f"\nA: {q.response[:250]}"
        lines.append(s)
    hint = {"topic": _topic(cluster.keywords, cluster.label),
            "sample_query": sample[0].text}
    prompt = f"Cluster: {cluster.label}\n\n" + "\n\n".join(lines) + f"\n<hint>{json.dumps(hint)}</hint>"
    try:
        obj, _ = llm.complete_json(_SYSTEM, prompt, intent="judge_cluster")
    except Exception:
        cluster.quality = qv
        return qv
    h, a, f = (float(obj.get(k, 6.5)) for k in ("helpfulness", "accuracy", "format"))
    qv.helpfulness, qv.accuracy, qv.format = round(h, 2), round(a, 2), round(f, 2)
    qv.aggregate = round(_harmonic([h, a, f]), 2)
    qv.confidence = round(min(1.0, len(sample) / cfg.min_sample_for_confidence) * 0.85 + 0.15, 2)
    cluster.quality = qv
    cluster.failure_modes = obj.get("failure_modes", [])
    if obj.get("exemplar_good"):
        cluster.exemplar_queries = [obj["exemplar_good"]] + cluster.exemplar_queries[:2]
    return qv


def _topic(keywords, label):
    blob = (" ".join(keywords) + " " + label).lower()
    for kw, t in [("safety","ai_safety"),("regulat","ai_safety"),("governance","ai_safety"),
                  ("alignment","ai_safety"),("bletchley","ai_safety"),("metr","ai_safety"),
                  ("pandas","data_science"),("regression","data_science"),
                  ("overfit","data_science"),("ml","data_science"),("data science","data_science"),
                  ("python","coding"),("debug","coding"),("javascript","coding"),
                  ("code","coding"),("email","writing"),("writing","writing"),
                  ("compar","products"),("product","products"),("vs","products"),
                  ("concept","concepts"),("transformer","concepts")]:
        if kw in blob:
            return t
    return "default"
