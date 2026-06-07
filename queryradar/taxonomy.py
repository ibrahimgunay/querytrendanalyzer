"""Taxonomy — versioned registry of clusters across runs. The system's memory:
lets you say 'degraded for 3 consecutive weeks', not just 'dropped this week'."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict

from .types import Cluster, ClusterStatus


@dataclass
class TaxonomyEntry:
    canonical_id: str
    label: str
    first_seen: str
    last_seen: str
    run_count: int = 0
    size_history: list = field(default_factory=list)
    quality_history: list = field(default_factory=list)
    helpfulness_history: list = field(default_factory=list)
    completion_history: list = field(default_factory=list)
    status_history: list = field(default_factory=list)
    current_status: str = ClusterStatus.STABLE.value


class Taxonomy:
    def __init__(self, path: str | None = None):
        self.path = path
        self.entries: dict[str, TaxonomyEntry] = {}
        self.version = 0
        if path and os.path.exists(path):
            self._load()

    def update(self, clusters: list[Cluster], run_id: str):
        self.version += 1
        for c in clusters:
            e = self.entries.get(c.cluster_id)
            if not e:
                e = TaxonomyEntry(c.cluster_id, c.label, run_id, run_id)
                self.entries[c.cluster_id] = e
            e.label = c.label
            e.last_seen = run_id
            e.run_count += 1
            e.size_history.append(c.size)
            if c.quality_score is not None:
                e.quality_history.append(c.quality_score)
            if c.autorater and c.autorater.helpfulness is not None:
                e.helpfulness_history.append(c.autorater.helpfulness)
            if c.autorater and c.autorater.completion is not None:
                e.completion_history.append(c.autorater.completion)
            e.status_history.append(c.status.value)
            e.current_status = c.status.value
        if self.path:
            self._save()

    def consecutive_degraded(self, cluster_id: str, n: int = 2) -> bool:
        e = self.entries.get(cluster_id)
        if not e or len(e.status_history) < n:
            return False
        return all(s == ClusterStatus.DEGRADED.value for s in e.status_history[-n:])

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w") as f:
            json.dump({"version": self.version,
                       "entries": {k: asdict(v) for k, v in self.entries.items()}}, f, indent=2)

    def _load(self):
        with open(self.path) as f:
            data = json.load(f)
        self.version = data.get("version", 0)
        for k, v in data.get("entries", {}).items():
            self.entries[k] = TaxonomyEntry(**v)
