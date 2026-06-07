"""Near-duplicate removal before clustering. In real query logs 15-30% of queries
are rephrases/retries that skew centroids and inflate drift. Cosine-threshold dedup,
keeping the first occurrence (stable across runs)."""
from __future__ import annotations

import numpy as np
from .types import Query


def deduplicate(queries: list[Query], vecs: np.ndarray, threshold: float = 0.92):
    n = len(queries)
    if n == 0:
        return queries, vecs, {"n_removed": 0, "dedup_ratio": 0.0, "n_kept": 0}
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    nv = vecs / np.where(norms > 0, norms, 1)
    keep = np.ones(n, dtype=bool)
    if n <= 5000:
        sim = nv @ nv.T
        for i in range(n):
            if not keep[i]:
                continue
            keep[np.where(sim[i, i + 1:] >= threshold)[0] + i + 1] = False
    else:
        from collections import defaultdict
        blocks = defaultdict(list)
        for i, q in enumerate(queries):
            blocks[q.text[:4].lower()].append(i)
        for grp in blocks.values():
            if len(grp) < 2:
                continue
            gv = nv[grp]; sim = gv @ gv.T
            for bi, i in enumerate(grp):
                if not keep[i]:
                    continue
                for bj in range(bi + 1, len(grp)):
                    if sim[bi, bj] >= threshold:
                        keep[grp[bj]] = False
    idx = np.where(keep)[0]
    removed = n - len(idx)
    return ([queries[i] for i in idx], vecs[idx],
            {"n_removed": int(removed), "dedup_ratio": round(removed / n, 3),
             "n_kept": int(len(idx))})
