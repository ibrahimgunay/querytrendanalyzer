# AGENTS.md — queryradar working context

## What this is
Semantic drift monitor for query/conversation streams. Clusters queries into topics,
detects NEW/GROWING/SHRINKING/DEAD/DEGRADED clusters across two time windows with
statistical rigor (BH correction, PSI/JSD, Cohen's h), scores quality via LLM-as-judge
(3 dimensions), outputs an interactive HTML dashboard + markdown + JSON.

## Commands
- python -m queryradar test            # 59 tests, offline
- python run_sample.py                 # bundled realistic sample data, end-to-end
- python -m queryradar demo            # synthetic known-truth
- python -m queryradar sample          # sample data via CLI
- python -m queryradar analyze --baseline b.csv --current c.csv [--provider openai]
- python -m queryradar serve --out reports

## Layout (all config-driven via config.py — no magic numbers)
- config.py    — EmbedConfig/ClusterConfig/DriftConfig/QualityConfig + DEFAULT
- types.py     — Query, Cluster, QualityVector, DriftAlert, DriftMetrics, DriftReport
- loader.py    — CSV/TSV → Query (auto colmap) + round-trip
- embedder.py  — TfidfEmbedder (LSA) + APIEmbedder seam + project_2d
- labeler.py   — c-TF-IDF discriminative keywords → labels
- stats.py     — benjamini_hochberg, cohens_h, psi, jsd, overall_drift
- dedup.py     — cosine near-duplicate removal
- clusterer.py — Agglomerative(Ward)+silhouette k OR DBSCAN; c-TF-IDF labels
- drift.py     — match_clusters, classify_drift (BH+effect size), quality_drift,
                 compute_distribution_drift, build_alerts
- judge.py     — multi-dim LLM quality (helpfulness/accuracy/format, harmonic mean)
- taxonomy.py  — versioned cluster history across runs
- pipeline.py  — analyze(baseline, current, llm, config=, taxonomy=)
- export.py    — to_markdown / to_json / to_html (interactive dashboard) / write_all
- datagen.py   — synthetic known-truth; sample_data.py — realistic bundled queries
- llm/         — make_client("stub"|"openai"|"gemini"); OpenAIClient has .embed()

## Invariants
- BH correction required before declaring growing/shrinking; Cohen's h ≥ 0.2 gate.
- Cluster match needs cosine ≥ 0.65 across windows; else NEW (or DEAD if baseline-only).
- DEGRADED only when quality drops ≥ 1.0 vs matched baseline.
- LLM explains; statistics decide claims. Provider keys: OPENAI_API_KEY, GOOGLE_API_KEY.

## Good next tasks
- Pass embedder through analyze(); serve --watch; --compare 3-way; alert dispatch.
