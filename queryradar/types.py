"""Core types — the shared vocabulary. Every field here is used somewhere;
no speculative/dead types."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ClusterStatus(str, Enum):
    STABLE    = "stable"
    GROWING   = "growing"
    SHRINKING = "shrinking"
    NEW       = "new"        # appeared in current, absent in baseline
    DEAD      = "dead"       # present in baseline, absent now
    DEGRADED  = "degraded"   # quality dropped significantly


@dataclass
class Query:
    query_id: str
    text: str
    timestamp: str = ""
    window: str = ""               # "baseline" | "current"
    response: str = ""             # inline result text (for quality judging / autorating)
    result_kind: str = "text"      # "text" | "markdown" | "image"
    result_ref: str = ""           # path/URL to a result file or image (optional)
    existing_rating: float | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class QualityVector:
    """Multi-dimensional quality scores for a cluster."""
    helpfulness: float = 0.0
    accuracy: float = 0.0
    format: float = 0.0
    aggregate: float = 0.0         # harmonic mean of the dimensions
    confidence: float = 0.0        # sample-size-weighted
    sample_n: int = 0

    def as_dict(self) -> dict:
        return {"helpfulness": round(self.helpfulness, 2),
                "accuracy":    round(self.accuracy, 2),
                "format":      round(self.format, 2),
                "aggregate":   round(self.aggregate, 2),
                "confidence":  round(self.confidence, 2),
                "sample_n":    self.sample_n}


@dataclass
class AutoraterScores:
    """Per-result autorater aggregates for a cluster, tracked over time.
    helpfulness on a 1-5 scale (not helpful -> very helpful);
    completion on a 1-3 scale (not / partially / fully complete)."""
    helpfulness: float | None = None   # mean 1-5
    completion: float | None = None    # mean 1-3
    n: int = 0                          # number of results rated
    helpfulness_dist: dict = field(default_factory=dict)  # {score: count}
    completion_dist: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"helpfulness": round(self.helpfulness, 2) if self.helpfulness is not None else None,
                "completion":  round(self.completion, 2) if self.completion is not None else None,
                "n": self.n,
                "helpfulness_dist": self.helpfulness_dist,
                "completion_dist": self.completion_dist}


@dataclass
class Cluster:
    cluster_id: str
    label: str
    query_ids: list[str]           = field(default_factory=list)
    centroid: list[float]          = field(default_factory=list)
    keywords: list[str]            = field(default_factory=list)
    window: str = ""
    size: int = 0
    quality: QualityVector | None  = None
    autorater: AutoraterScores | None = None
    failure_modes: list[str]       = field(default_factory=list)
    exemplar_queries: list[str]    = field(default_factory=list)
    status: ClusterStatus          = ClusterStatus.STABLE
    baseline_size: int | None      = None
    baseline_quality: float | None = None
    proj: tuple[float, float] | None = None   # 2D position for scatter plot

    @property
    def quality_score(self) -> float | None:
        return self.quality.aggregate if self.quality else None


@dataclass
class DriftAlert:
    cluster_id: str
    label: str
    status: ClusterStatus
    detail: str
    severity: str                  # "high" | "medium" | "low"
    sample_queries: list[str]      = field(default_factory=list)


@dataclass
class DriftMetrics:
    """Distribution-level drift across the whole run."""
    psi: float | None = None
    jsd: float | None = None
    severity: str = "unknown"
    psi_label: str = "unknown"
    jsd_label: str = "unknown"


@dataclass
class DriftReport:
    run_id: str
    timestamp: str
    n_queries: int
    n_clusters: int
    n_alerts: int
    baseline_window: str = "baseline"
    current_window: str = "current"
    clusters: list[Cluster]   = field(default_factory=list)
    alerts: list[DriftAlert]  = field(default_factory=list)
    metrics: DriftMetrics     = field(default_factory=DriftMetrics)
    summary: str = ""
    dedup: dict = field(default_factory=dict)
    taxonomy_version: int = 1

    def to_markdown(self) -> str:
        from .export import to_markdown; return to_markdown(self)
    def to_json(self) -> str:
        from .export import to_json; return to_json(self)
    def to_html(self) -> str:
        from .export import to_html; return to_html(self)
