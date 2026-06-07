"""queryradar — semantic drift monitor for query/conversation streams.

Pipeline: load → embed → cluster (c-TF-IDF labels) → detect drift
(BH-corrected statistics) → judge quality (multi-dimensional) → report
(markdown + json + interactive HTML dashboard).

LLM for judgment, deterministic statistics for claims. Provider-agnostic,
offline-first (runs on a deterministic stub with zero API calls).
"""
__version__ = "0.4.0"
