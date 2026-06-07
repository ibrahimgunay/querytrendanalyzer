"""Load query data (CSV/TSV) into Query objects. Columns auto-mapped from common
names; override with a colmap. xlsx/Sheets: export to CSV or add a reader here."""
from __future__ import annotations

import csv
import io
from .types import Query

_ALIASES = {
    "query_id":  {"query_id","id","request_id","session_id","conversation_id","thread_id"},
    "text":      {"text","query","question","input","prompt","message","utterance","content"},
    "timestamp": {"timestamp","ts","created_at","date","time","event_time"},
    "window":    {"window","period","split","partition","cohort","batch"},
    "response":  {"response","answer","output","reply","completion"},
    "rating":    {"rating","score","feedback","thumbs","thumb"},
}


def infer_colmap(header: list[str]) -> dict:
    low = {h.lower().strip(): h for h in header}
    out = {}
    for canon, alts in _ALIASES.items():
        for a in alts:
            if a in low:
                out[canon] = low[a]
                break
    return out


def load_rows(rows: list[dict], colmap: dict | None = None,
              window: str = "current") -> list[Query]:
    if not rows:
        return []
    cm = colmap or infer_colmap(list(rows[0].keys()))
    out = []
    for i, r in enumerate(rows):
        text = r.get(cm.get("text", ""), "")
        if not text:
            continue
        raw = r.get(cm.get("rating", ""), None)
        try:
            rating = float(raw) if raw not in (None, "") else None
        except (ValueError, TypeError):
            rating = None
        out.append(Query(
            query_id=str(r.get(cm.get("query_id", ""), i)),
            text=str(text), timestamp=str(r.get(cm.get("timestamp", ""), "")),
            window=str(r.get(cm.get("window", ""), "") or window),
            response=str(r.get(cm.get("response", ""), "")),
            existing_rating=rating))
    return out


def load_csv(path: str, delimiter: str = ",", colmap: dict | None = None,
             window: str = "current") -> list[Query]:
    with open(path, newline="", encoding="utf-8") as f:
        return load_rows(list(csv.DictReader(f, delimiter=delimiter)), colmap, window)


def queries_to_csv(queries: list[Query]) -> str:
    cols = ["query_id", "text", "timestamp", "window", "response", "rating"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for q in queries:
        w.writerow({"query_id": q.query_id, "text": q.text, "timestamp": q.timestamp,
                    "window": q.window, "response": q.response,
                    "rating": "" if q.existing_rating is None else q.existing_rating})
    return buf.getvalue()
