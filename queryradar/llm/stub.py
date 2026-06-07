"""Deterministic offline stub — intent-keyed, reads <hint> JSON for coherence.
Lets the entire pipeline run and be tested with no API key and no network."""
from __future__ import annotations
import json, re
from .base import LLMClient, Usage

def _hint(p):
    m = re.search(r"<hint>(.*?)</hint>", p, re.S)
    try: return json.loads(m.group(1)) if m else {}
    except Exception: return {}

# planted per-topic quality (data_science degraded; ai_safety/events mid)
_TOPIC_SCORES = {
    "coding":       {"helpfulness": 8.0, "accuracy": 7.5, "format": 7.5},
    "data_science": {"helpfulness": 6.0, "accuracy": 5.5, "format": 6.0},
    "math":         {"helpfulness": 6.0, "accuracy": 5.5, "format": 6.0},
    "writing":      {"helpfulness": 8.0, "accuracy": 7.5, "format": 8.5},
    "creative":     {"helpfulness": 8.5, "accuracy": 7.0, "format": 8.0},
    "products":     {"helpfulness": 7.5, "accuracy": 7.0, "format": 7.5},
    "concepts":     {"helpfulness": 7.5, "accuracy": 7.5, "format": 7.5},
    "events":       {"helpfulness": 7.0, "accuracy": 7.5, "format": 7.0},
    "ai_safety":    {"helpfulness": 6.5, "accuracy": 6.0, "format": 6.5},
    "ai_regs":      {"helpfulness": 6.5, "accuracy": 6.0, "format": 6.5},
    "default":      {"helpfulness": 7.0, "accuracy": 6.5, "format": 7.0},
}
_FAILURES = {
    "data_science": ["Incorrect formula application", "Missing intermediate steps",
                     "Unverified numeric results"],
    "math":         ["Incorrect calculations", "Skipped reasoning steps"],
    "ai_safety":    ["Oversimplified regulatory detail"],
    "events":       ["Occasionally out-of-date facts"],
}
_LABELS = {
    "coding":"Code & Debugging","data_science":"Data Science & ML",
    "math":"Math & Calculations","writing":"Writing & Communication",
    "creative":"Creative Writing","products":"Product Comparisons",
    "concepts":"Technical Concepts","events":"Current Events & News",
    "ai_safety":"AI Safety & Governance","ai_regs":"AI Policy & Regulation",
}

class StubLLM(LLMClient):
    model = "stub-deterministic"
    def complete_json(self, system, prompt, intent="", media=None):
        h = _hint(prompt)
        if intent == "label_cluster":
            topic = h.get("topic", "")
            kws = h.get("keywords", [])
            if topic in _LABELS:
                lbl = _LABELS[topic]
            elif kws:
                lbl = " · ".join(w.title() for w in kws[:3])
            else:
                lbl = "General Queries"
            return ({"label": lbl, "keywords": kws[:5],
                     "description": f"Queries about {lbl.lower()}."}, Usage(60, 30))
        if intent == "judge_cluster":
            topic = h.get("topic", "default")
            s = _TOPIC_SCORES.get(topic, _TOPIC_SCORES["default"])
            return ({**s, "failure_modes": _FAILURES.get(topic, []),
                     "exemplar_good": h.get("sample_query", "")[:80]}, Usage(100, 70))
        if intent == "drift_summary":
            psi = h.get("psi", "")
            return ({"summary":
                f"Distribution shift detected ({psi}). A new AI-safety cluster "
                "emerged with no baseline presence and coding-help volume grew, while "
                "product questions shrank. Data-science quality degraded across "
                "helpfulness, accuracy, and format. Other topics remained stable."},
                Usage(120, 80))
        if intent in ("autorate_helpfulness", "autorate_completion"):
            topic = h.get("topic", "default")
            n = int(h.get("n", 1))
            # planted: data_science degraded (low), ai_safety mid, others good
            help_by_topic = {"data_science": 2, "math": 2, "ai_safety": 3,
                             "events": 4, "default": 4, "coding": 5, "writing": 5,
                             "creative": 5, "products": 4, "concepts": 4}
            done_by_topic = {"data_science": 1, "math": 1, "ai_safety": 2,
                             "events": 3, "default": 3, "coding": 3, "writing": 3,
                             "creative": 3, "products": 2, "concepts": 3}
            key = "helpfulness" if intent == "autorate_helpfulness" else "completion"
            val = (help_by_topic if key == "helpfulness" else done_by_topic).get(topic, 3)
            return ({"scores": [{"id": i, key: val, "reason": f"{topic} result"}
                                for i in range(n)]}, Usage(80, 50))
        return ({}, Usage(5, 3))
