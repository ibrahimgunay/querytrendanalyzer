"""Per-result autoraters — read each RESULT and score it on user-facing scales.

Two independent autoraters, both reading the actual result (inline text, a
markdown/text file, or an image sent to a multimodal model):

  helpfulness (1-5)  1 not helpful · 2 slightly · 3 moderately · 4 helpful · 5 very helpful
  completion  (1-3)  1 not complete · 2 partially complete · 3 fully complete

They run per query (sampled per cluster), then aggregate to a cluster mean and a
score distribution. The taxonomy stores these over time so you can follow the
helpfulness/completion trend across runs — the point of having autoraters.

Distinct from judge.py: judge.py rates a cluster's quality holistically (0-10 on
helpfulness/accuracy/format). The autoraters here rate INDIVIDUAL RESULTS on
calibrated 1-5 / 1-3 scales for longitudinal tracking.
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter

from .types import Cluster, Query, AutoraterScores
from .config import AutoraterConfig, DEFAULT

_IMAGE_EXT = (".png", ".jpg", ".jpeg", ".gif", ".webp")

_HELP_SYSTEM = """You are an autorater scoring how HELPFUL each AI result is to the
user who asked. For EACH numbered query/result pair, return an integer 1-5:
  1 = not helpful (off-topic, wrong, or unusable)
  2 = slightly helpful
  3 = moderately helpful
  4 = helpful
  5 = very helpful (fully addresses the need, clear and actionable)
Return JSON: {"scores": [{"id": int, "helpfulness": int, "reason": str}]} —
exactly one entry per pair, ids matching the input."""

_DONE_SYSTEM = """You are an autorater judging whether each user's TASK was COMPLETED
by the result. For EACH numbered query/result pair, return an integer 1-3:
  1 = not complete (task not accomplished)
  2 = partially complete (some of the task done; gaps remain)
  3 = fully complete (task fully accomplished)
Return JSON: {"scores": [{"id": int, "completion": int, "reason": str}]} —
exactly one entry per pair, ids matching the input."""


def _extract_result(q: Query, cfg: AutoraterConfig) -> tuple[str, list | None]:
    """Return (result_text, media). Reads markdown/text files; flags images."""
    kind = (q.result_kind or "text").lower()
    if kind == "image" and q.result_ref:
        media = ([{"kind": "image", "ref": q.result_ref, "parsed_text": q.response}]
                 if cfg.read_images else None)
        return (q.response or "[image result — see attached]"), media
    if kind in ("markdown", "text") and q.result_ref and os.path.exists(q.result_ref):
        try:
            with open(q.result_ref, encoding="utf-8") as fh:
                return fh.read()[:cfg.markdown_char_limit], None
        except Exception:
            pass
    # inline text (truncate very long results)
    return (q.response or "")[:cfg.markdown_char_limit], None


def _batch_prompt(samples, results, topic) -> str:
    blocks = []
    for i, (q, (rtext, _)) in enumerate(zip(samples, results)):
        blocks.append(f"{i}. Query: {q.text}\n   Result: {rtext or '[no result provided]'}")
    return "\n\n".join(blocks) + f"\n<hint>{json.dumps({'topic': topic, 'n': len(samples)})}</hint>"


def _media_for(results) -> list | None:
    media = []
    for _, m in results:
        if m:
            media.extend(m)
    return media or None


def _parse_scores(obj, key, lo, hi, n) -> list[int]:
    out = {}
    for s in obj.get("scores", []):
        try:
            i = int(s.get("id"))
            v = int(round(float(s.get(key))))
            out[i] = max(lo, min(hi, v))
        except (TypeError, ValueError):
            continue
    return [out.get(i) for i in range(n)]


def autorate_cluster(cluster: Cluster, qmap: dict[str, Query], llm,
                     cfg: AutoraterConfig | None = None, seed: int = 42) -> AutoraterScores:
    cfg = cfg or DEFAULT.autorate
    rng = random.Random(seed)
    pool = [qmap[q] for q in cluster.query_ids if q in qmap]
    sample = rng.sample(pool, min(cfg.sample_size, len(pool)))
    scores = AutoraterScores(n=len(sample))
    if not sample:
        cluster.autorater = scores
        return scores

    results = [_extract_result(q, cfg) for q in sample]
    media = _media_for(results)
    topic = _topic_hint(cluster)
    prompt = _batch_prompt(sample, results, topic)

    help_vals, done_vals = [], []
    try:
        h_obj, _ = llm.complete_json(_HELP_SYSTEM, prompt, intent="autorate_helpfulness", media=media)
        help_vals = [v for v in _parse_scores(h_obj, "helpfulness", 1, 5, len(sample)) if v]
    except Exception:
        pass
    try:
        d_obj, _ = llm.complete_json(_DONE_SYSTEM, prompt, intent="autorate_completion", media=media)
        done_vals = [v for v in _parse_scores(d_obj, "completion", 1, 3, len(sample)) if v]
    except Exception:
        pass

    if help_vals:
        scores.helpfulness = round(sum(help_vals) / len(help_vals), 2)
        scores.helpfulness_dist = dict(Counter(help_vals))
    if done_vals:
        scores.completion = round(sum(done_vals) / len(done_vals), 2)
        scores.completion_dist = dict(Counter(done_vals))
    cluster.autorater = scores
    return scores


def _topic_hint(cluster: Cluster) -> str:
    blob = (" ".join(cluster.keywords) + " " + cluster.label).lower()
    for kw, t in [("data science","data_science"),("pandas","data_science"),
                  ("ml","data_science"),("regression","data_science"),
                  ("safety","ai_safety"),("regulat","ai_safety"),("governance","ai_safety"),
                  ("code","coding"),("debug","coding"),("python","coding"),
                  ("writing","writing"),("email","writing"),
                  ("product","products"),("compar","products"),("concept","concepts")]:
        if kw in blob:
            return t
    return "default"
