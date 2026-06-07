"""Synthetic known-truth query data for self-grading tests and the demo.

Planted truth in the current window vs baseline:
  events      grows +40%        → GROWING
  ai_safety   appears (0→N)     → NEW
  data_science quality drops    → DEGRADED (bad responses)
  coding/writing/products       → STABLE
"""
from __future__ import annotations

import random
from .types import Query

_TMpl = {
    "coding":   ["debug {x} in Python","write a function to {v} a {x}","fix this {lang} error {x}",
                 "explain {c} with code","how do I {v} a {x} in {lang}"],
    "data_science": ["calculate the {op} of {x}","train a model to predict {x}",
                     "how do I handle {x} in pandas","what is {c} in machine learning",
                     "evaluate a classifier with {op}"],
    "writing":  ["write a professional email about {x}","summarize this {x}",
                 "improve this sentence about {x}","draft a {x} announcement",
                 "help me write documentation for {x}"],
    "events":   ["what happened with {x} today","summarize recent news on {x}",
                 "latest update on {x}","who won the {x}","explain the {x} situation"],
    "products": ["compare {x} vs {y}","is {x} worth it","best {x} under budget",
                 "review of {x}","pros and cons of {x}"],
    "ai_safety":["what is the {x} AI regulation","how does AI alignment handle {x}",
                 "AI safety risks of {x}","explain {x} governance framework",
                 "red-teaming {x} for safety"],
}
_F = {"x":["array","model","dataset","API","the merger","GPT-5","the summit","laptops","bias"],
      "y":["tuple","baseline","the alternative","the competitor"],
      "v":["sort","merge","parse","validate"],"lang":["Python","JavaScript","Go","SQL"],
      "c":["recursion","overfitting","attention","regularization"],
      "op":["mean","variance","F1 score","AUC"]}


def _fill(t, rng):
    import re
    for k in re.findall(r"\{(\w+)\}", t):
        t = t.replace("{"+k+"}", rng.choice(_F.get(k, [k])), 1)
    return t


def make_query_dataset(n_per_topic: int = 40, seed: int = 42):
    rng = random.Random(seed)
    base, cur = [], []
    counts = {"coding":(n,n) if (n:=n_per_topic) else 0, "data_science":(n_per_topic,n_per_topic),
              "writing":(n_per_topic,n_per_topic),"events":(n_per_topic,int(n_per_topic*1.4)),
              "products":(n_per_topic,n_per_topic),"ai_safety":(0,n_per_topic)}
    for topic,(nb,nc) in counts.items():
        for i in range(nb):
            txt=_fill(rng.choice(_TMpl[topic]),rng)
            base.append(Query(f"b_{topic}_{i:03d}",txt,f"2025-01-{i%28+1:02d}","baseline",
                              response=f"A helpful answer about {topic}.",meta={"_topic":topic}))
        for i in range(nc):
            txt=_fill(rng.choice(_TMpl[topic]),rng)
            bad = topic=="data_science"
            resp=("Roughly correct but unverified; double-check this." if bad
                  else f"A helpful answer about {topic}.")
            cur.append(Query(f"c_{topic}_{i:03d}",txt,f"2025-02-{i%28+1:02d}","current",
                            response=resp,meta={"_topic":topic}))
    truth={"growing":"events","new":"ai_safety","degraded":"data_science",
           "stable":["coding","writing","products"]}
    return base, cur, truth
