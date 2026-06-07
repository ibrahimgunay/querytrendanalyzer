"""c-TF-IDF — cluster-discriminative term extraction (BERTopic's core idea).

Compute each cluster's most discriminative terms against the rest of the corpus
*before* asking the LLM to label it. Offline, deterministic, far more reliable
than prompting an LLM to label from raw samples. The LLM then refines the label
from these keywords.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

_STOP = set("""a an the is are was were be been being have has had do does did will
would shall should may might must can could to of in for on with at by from as into
through during before after above below between out off over under again further then
once here there when where why how all both each few more most other some such no nor
not only own same so than too very just but and or if while about against this that
these those i you he she it we they me him her us them my your his its our their what
which who whom whose am get got make made let like use used using find give go know see
think come take want help write explain describe tell show create list""".split())


def ctfidf_keywords(cluster_texts: list[str], all_texts: list[str],
                    n_terms: int = 6, ngram_max: int = 2) -> list[str]:
    if not cluster_texts or not all_texts:
        return []
    try:
        cv = CountVectorizer(max_features=min(15000, max(1000, len(all_texts) * 10)),
                             ngram_range=(1, ngram_max), stop_words=list(_STOP),
                             token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9-]{2,}\b")
        all_mat = cv.fit_transform(all_texts)
        cluster_mat = cv.transform(cluster_texts)
    except ValueError:
        return _fallback(cluster_texts, n_terms)
    terms = cv.get_feature_names_out()
    counts = np.asarray(cluster_mat.sum(axis=0)).flatten()
    tf = counts / (counts.sum() + 1e-9)
    df = np.asarray((all_mat > 0).sum(axis=0)).flatten()
    idf = np.log(1 + all_mat.shape[0] / (df + 1))
    scores = tf * idf
    top = scores.argsort()[-n_terms * 2:][::-1]
    kws = [terms[i] for i in top if scores[i] > 0]
    out = []
    for kw in kws[:n_terms]:
        if not any(kw in o and kw != o for o in out):
            out.append(kw)
    return out[:n_terms]


def keywords_to_label(keywords: list[str]) -> str:
    if not keywords:
        return "General queries"
    bigrams = [k for k in keywords if " " in k]
    unigrams = [k for k in keywords if " " not in k]
    parts = (bigrams + unigrams)[:3]
    return " · ".join(p.title() for p in parts) if parts else "General queries"


def _fallback(texts, n):
    from collections import Counter
    words = [w.lower() for t in texts for w in t.split()
             if len(w) > 3 and w.lower() not in _STOP]
    return [w for w, _ in Counter(words).most_common(n)]
