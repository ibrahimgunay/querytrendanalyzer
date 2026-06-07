"""Embeddings — semantic vectors for queries.

Offline default: TF-IDF + Truncated SVD (Latent Semantic Analysis). Genuinely
semantic, zero API calls, milliseconds on tens of thousands of queries. Swap in
any embedding model for production via APIEmbedder (one class, agents unchanged).
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.preprocessing import normalize

from .types import Query
from .config import EmbedConfig, DEFAULT


class TfidfEmbedder:
    def __init__(self, cfg: EmbedConfig | None = None):
        cfg = cfg or DEFAULT.embed
        self.cfg = cfg
        self.tfidf = TfidfVectorizer(max_features=cfg.max_features,
                                     sublinear_tf=True, ngram_range=(1, cfg.ngram_max))
        self.svd = TruncatedSVD(n_components=cfg.n_components, random_state=42)
        self._fitted = False

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        mat = self.tfidf.fit_transform(texts)
        n_comp = min(self.cfg.n_components, max(2, mat.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self.svd.fit(mat)
        self._fitted = True
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(texts)
        vecs = self.svd.transform(self.tfidf.transform(texts))
        return normalize(vecs, norm="l2")

    def fit_embed(self, texts: list[str]) -> np.ndarray:
        return self.fit(texts).embed(texts)


class APIEmbedder:
    """Production seam: delegate to any client exposing .embed(texts)."""
    def __init__(self, client, fallback_cfg: EmbedConfig | None = None):
        self._client = client
        self._fallback = TfidfEmbedder(fallback_cfg)

    def fit_embed(self, texts: list[str]) -> np.ndarray:
        if hasattr(self._client, "embed"):
            return normalize(np.array(self._client.embed(texts), dtype=float), norm="l2")
        return self._fallback.fit_embed(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.fit_embed(texts)


def embed_queries(queries: list[Query], embedder=None, cfg: EmbedConfig | None = None):
    emb = embedder or TfidfEmbedder(cfg)
    texts = [q.text for q in queries]
    if isinstance(emb, TfidfEmbedder) and not emb._fitted:
        vecs = emb.fit_embed(texts)
    else:
        vecs = emb.embed(texts)
    return vecs, emb


def project_2d(vecs: np.ndarray) -> np.ndarray:
    """PCA projection to 2D for the dashboard scatter plot."""
    if vecs.shape[0] < 3:
        return np.zeros((vecs.shape[0], 2))
    out = PCA(n_components=min(2, vecs.shape[1]), random_state=42).fit_transform(vecs)
    if out.shape[1] == 1:
        out = np.hstack([out, np.zeros((out.shape[0], 1))])
    return out
