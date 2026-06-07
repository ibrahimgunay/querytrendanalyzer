"""Clustering — group queries into semantic topics.

Agglomerative (Ward) by default: no epsilon to tune, stable on sparse TF-IDF,
coherent topic clusters. k via silhouette search when "auto". Labels come from
c-TF-IDF keywords, refined by the LLM.
"""
from __future__ import annotations

import json
import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from .types import Query, Cluster
from .config import ClusterConfig, DEFAULT
from .labeler import ctfidf_keywords, keywords_to_label


def _best_k(vecs, k_min, k_max):
    best_k, best_s = k_min, -1.0
    k_max = min(k_max, max(k_min, len(vecs) // 3))
    for k in range(k_min, k_max + 1):
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(vecs)
        if len(set(labels)) < 2:
            continue
        try:
            s = silhouette_score(vecs, labels, sample_size=min(500, len(vecs)), random_state=42)
        except Exception:
            continue
        if s > best_s:
            best_s, best_k = s, k
    return best_k


def _labels(vecs, cfg: ClusterConfig):
    if len(vecs) < 6:
        return np.zeros(len(vecs), dtype=int)
    if cfg.method == "dbscan":
        k = min(5, len(vecs) - 1)
        nn = NearestNeighbors(n_neighbors=k).fit(vecs)
        kth = np.sort(nn.kneighbors(vecs)[0][:, -1])
        grad = np.gradient(kth)
        eps = float(np.clip(kth[int(np.argmax(grad[len(grad)//4:]) + len(grad)//4)], 0.05, 0.95))
        return DBSCAN(eps=eps, min_samples=cfg.min_samples, metric="cosine").fit_predict(vecs)
    k = _best_k(vecs, cfg.k_min, cfg.k_max) if cfg.n_clusters == "auto" else int(cfg.n_clusters)
    return AgglomerativeClustering(n_clusters=min(k, len(vecs) - 1), linkage="ward").fit_predict(vecs)


def _centroid(vecs, idx):
    c = vecs[idx].mean(axis=0)
    n = float(np.linalg.norm(c))
    return (c / n if n > 0 else c).tolist()


def build_clusters(queries: list[Query], vecs: np.ndarray, llm,
                   all_texts: list[str] | None = None, window: str = "",
                   cfg: ClusterConfig | None = None) -> list[Cluster]:
    cfg = cfg or DEFAULT.cluster
    if len(queries) < cfg.min_samples:
        return []
    labels = _labels(vecs, cfg)
    groups: dict[int, list[int]] = {}
    for i, lbl in enumerate(labels):
        if lbl < 0:
            continue
        groups.setdefault(int(lbl), []).append(i)
    corpus = all_texts or [q.text for q in queries]
    clusters = []
    for lbl, idx in sorted(groups.items(), key=lambda x: -len(x[1])):
        texts = [queries[i].text for i in idx]
        keywords = ctfidf_keywords(texts, corpus, n_terms=6)
        label = _llm_label(texts[:5], keywords, llm) or keywords_to_label(keywords)
        clusters.append(Cluster(
            cluster_id=f"{window}_{lbl}", label=label, keywords=keywords,
            query_ids=[queries[i].query_id for i in idx],
            centroid=_centroid(vecs, idx), window=window, size=len(idx),
            exemplar_queries=texts[:3]))
    return clusters


def _llm_label(sample, keywords, llm) -> str:
    hint = {"keywords": keywords, "sample_query": sample[0] if sample else "",
            "topic": _guess_topic(keywords)}
    sys = ("You are a query taxonomy expert. Given discriminative keywords and sample "
           "queries, return JSON {label: str (<=5 words), keywords: [str], description: str}. "
           "Use the keywords as the primary signal.")
    prompt = (f"Keywords: {', '.join(keywords)}\nSamples:\n" +
              "\n".join(f"  - {q}" for q in sample[:5]) +
              f"\n<hint>{json.dumps(hint)}</hint>")
    try:
        obj, _ = llm.complete_json(sys, prompt, intent="label_cluster")
        return obj.get("label", "")
    except Exception:
        return ""


def _guess_topic(keywords: list[str]) -> str:
    blob = " ".join(keywords).lower()
    table = [("safety","ai_safety"),("regulat","ai_safety"),("alignment","ai_safety"),
             ("governance","ai_safety"),("bletchley","ai_safety"),("metr","ai_safety"),
             ("eval","ai_safety"),
             ("python","coding"),("javascript","coding"),("debug","coding"),
             ("function","coding"),("async","coding"),
             ("pandas","data_science"),("regression","data_science"),
             ("overfitting","data_science"),("cluster","data_science"),("model","data_science"),
             ("email","writing"),("summar","writing"),("sentence","writing"),
             ("compare","products"),("best","products"),("vs","products"),
             ("transformer","concepts"),("rag","concepts"),("kubernetes","concepts")]
    for kw, topic in table:
        if kw in blob:
            return topic
    return "default"
