"""Unified configuration — one place to tune every threshold.

Every module reads from here rather than hard-coding constants. Build a custom
config with `Config.from_dict({...})` for production deployments.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EmbedConfig:
    n_components: int = 64          # SVD dimensions (LSA)
    max_features: int = 8000        # TF-IDF vocabulary cap
    ngram_max: int = 2              # use unigrams + bigrams


@dataclass
class ClusterConfig:
    method: str = "agglomerative"   # "agglomerative" | "dbscan"
    n_clusters: int | str = "auto"  # "auto" = silhouette search, or fixed int
    k_min: int = 3
    k_max: int = 15
    min_samples: int = 3            # DBSCAN core-point threshold (fallback)


@dataclass
class DriftConfig:
    sim_threshold: float = 0.65     # cosine similarity to match clusters across windows
    alpha: float = 0.05             # significance level (after BH correction)
    min_effect_h: float = 0.2       # Cohen's h floor — ignore tiny but "significant" shifts
    dedup_threshold: float = 0.92   # cosine threshold for near-duplicate removal


@dataclass
class QualityConfig:
    sample_size: int = 20           # queries sampled per cluster for judging
    min_sample_for_confidence: int = 5
    degraded_threshold: float = 1.0 # quality drop that triggers DEGRADED
    dimensions: tuple[str, ...] = ("helpfulness", "accuracy", "format")


@dataclass
class AutoraterConfig:
    enabled: bool = False           # toggle the per-result autoraters
    sample_size: int = 10           # results sampled per cluster for autorating
    read_images: bool = True        # send image results to a multimodal model
    markdown_char_limit: int = 4000 # truncate long markdown/text results


@dataclass
class Config:
    embed:   EmbedConfig   = field(default_factory=EmbedConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    drift:   DriftConfig   = field(default_factory=DriftConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    autorate: AutoraterConfig = field(default_factory=AutoraterConfig)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls(
            embed=EmbedConfig(**d.get("embed", {})),
            cluster=ClusterConfig(**d.get("cluster", {})),
            drift=DriftConfig(**d.get("drift", {})),
            quality=QualityConfig(**d.get("quality", {})),
            autorate=AutoraterConfig(**d.get("autorate", {})))


DEFAULT = Config()
