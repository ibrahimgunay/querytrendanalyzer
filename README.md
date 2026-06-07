# queryradar — semantic drift monitor for query streams

> Point it at two windows of query/conversation logs (last week vs this week) and
> it tells you which topics are **emerging**, **dying**, or **degrading in quality** —
> with statistical significance gates so it never claims a trend the data can't
> support. Outputs an interactive HTML dashboard, a markdown report, and JSON.

```
$ python -m queryradar test
28 passed · 31 passed · 17 passed           # 76 tests, offline, deterministic
```

Catching distribution shift fast — before it becomes a user-facing regression — is
one of the highest-leverage things an ML team can do. Most monitoring is quantitative
(latency, thumbs-up rate). queryradar is **semantic**: it reads the actual queries,
clusters them into topics, and tracks the topology of that space across time.

---

## Run it now (bundled sample data)

```bash
pip install -e .
python run_sample.py          # generates sample data, runs the pipeline, writes reports
open reports/report.html      # interactive dashboard
```

`run_sample.py` creates realistic AI-assistant queries with **planted drift** and runs
the full pipeline on them. You should see it detect:

| Pattern | Cluster | What's planted |
|---|---|---|
| 🆕 NEW | AI Safety & Governance | 0 queries in baseline → 25 in current |
| 📈 GROWING | Code & Debugging | +40% volume (20 → 28) |
| 📉 SHRINKING | Product Comparisons | −33% volume (18 → 12) |
| ⚠️ DEGRADED | Data Science & ML | same volume, bad responses in current |
| ✅ STABLE | Writing, Concepts | unchanged |

No internet and no API key required — it runs on the offline deterministic stub.

---

## The pipeline

```
baseline queries ─┐
                  ├─► embed ─► dedup ─► cluster ─► judge ─► drift ─► report
current  queries ─┘   TF-IDF   cosine   Agglom.    LLM 3-dim  BH-corrected  dashboard.html
                      +SVD     near-dup  +c-TF-IDF  quality    PSI/JSD       report.md/json
                                         labels
```

1. **Embed** — TF-IDF + Truncated SVD (offline LSA). Seam for any embedding API.
2. **Dedup** — cosine near-duplicate removal (real logs are 15–30% rephrases).
3. **Cluster** — Agglomerative (Ward) with silhouette-based k; **c-TF-IDF** extracts
   discriminative terms offline, the LLM refines them into a label.
4. **Judge** — LLM scores each cluster on **helpfulness / accuracy / format**
   (harmonic-mean aggregate), sample-size-weighted confidence.
5. **Detect drift** — chi-square on volume proportions, **Benjamini-Hochberg**
   correction across all clusters, **Cohen's h** effect-size gate; **PSI + JSD** for
   overall distribution shift. Classifies NEW / GROWING / SHRINKING / DEAD / STABLE /
   DEGRADED.
6. **Report** — ranked alerts, multi-dimensional quality, interactive dashboard
   (scatter + click-to-expand cards), recommended actions.

---

## Per-result autoraters (helpfulness + task completion)

Beyond cluster-level quality, queryradar can run two **per-result autoraters** that
read each individual result (inline text, a markdown/text file, or an **image** sent
to a multimodal model) and score it on calibrated, user-facing scales:

- **Helpfulness (1-5):** 1 not helpful → 5 very helpful
- **Task completion (1-3):** 1 not complete · 2 partially · 3 fully complete

They run per query (sampled per cluster), aggregate to a cluster mean + score
distribution, and the **taxonomy stores the history across runs** so you can follow
the helpfulness/completion trend over time. Enable with `--autorate`:

```bash
python -m queryradar sample --autorate
python -m queryradar analyze --baseline b.csv --current c.csv --autorate --provider openai
```

For image results, set `result_kind=image` and `result_ref=<path/url>` on the query;
a multimodal model reviews the image directly (offline stub falls back to text). These
autoraters are distinct from the cluster quality judge — the judge rates a cluster
holistically (0-10 on helpfulness/accuracy/format); the autoraters rate individual
results on 1-5 / 1-3 scales for longitudinal tracking.

## Why it's trustworthy

- **Statistics decide claims, the LLM only explains.** Benjamini-Hochberg controls
  false discoveries (no alert storms); Cohen's h suppresses tiny-but-significant noise;
  a 100% win on 4 points reads as "not yet significant".
- **Bias-resistant.** Near-duplicate dedup prevents rephrase spam from skewing centroids.
- **Calibrated.** Every cluster carries a confidence; non-significant patterns are shown
  but down-ranked.
- **Offline-first & provider-agnostic.** Runs on a deterministic stub; go live with
  `make_client("openai"|"gemini")` — one object, no other code changes.

---

## CLI

```bash
python -m queryradar demo                       # synthetic known-truth end-to-end
python -m queryradar sample                     # realistic bundled sample data
python -m queryradar analyze --baseline b.csv --current c.csv \
       --provider openai --out reports          # your data
python -m queryradar serve --out reports        # live dashboard (auto-refresh)
python -m queryradar test                       # 59 tests
```

CSV columns are auto-mapped from common names (`query`/`text`, `id`, `timestamp`,
`response`, `rating`, `window`).

---

## Production: real embeddings

```python
from queryradar.embedder import APIEmbedder
from queryradar.llm import make_client
from queryradar.pipeline import analyze
# Any client exposing .embed(texts) — OpenAIClient does.
report = analyze(baseline, current, llm=make_client("openai"))
```

TF-IDF is a strong offline baseline; real embeddings produce sharper topic clusters
at lower query volumes.

---

## Honest scope

Validated offline on synthetic + sample data with planted truth. Component-level drift
logic is unit-tested with known-answer clusters (test_core); the pipeline is
integration-tested for structure, stats, and exports (test_pipeline). Specific
topic recovery from TF-IDF on synthetic data is intentionally not asserted end-to-end —
real embeddings give cleaner separation. What's guaranteed regardless of model: no
trend claimed without statistical significance, near-duplicate resistance, and
calibrated confidence.

## What's next

- Wire the embedder seam through `analyze()` as a parameter.
- `serve --watch`: re-run on new CSV arrival.
- Three-way comparison (`--compare v1 v2 v3`) for model-release tracking.
- Slack / email dispatch on high-severity alerts.

## Repo map

`queryradar/` — `config` `types` `loader` `embedder` `labeler` (c-TF-IDF) `stats`
(PSI/JSD/BH) `dedup` `clusterer` `drift` `judge` `taxonomy` `pipeline` `export`
`datagen` `sample_data` · `llm/` (stub + OpenAI + Gemini) · `demo/` (59 tests) ·
`run_sample.py`
