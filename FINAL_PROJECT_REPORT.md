# MemoryMesh-AI technical report

**SpectoV National Hackathon 2026 · SNH-AI-03 · Updated December 8, 2026 (Commit `601b952`, Submission Deadline: December 8, 2026)**

MemoryMesh helps AI application developers retrieve claims that apply to the requested date and context while retaining historical records, source evidence, and dependency warnings.

## Architecture and models

Streamlit accepts claims and queries. The fact extractor parses claim structure, dates, and scope. MiniLM embeddings shortlist related memories. A DeBERTa NLI cross-encoder and structured rules distinguish contradictions, duplicates, and updates. The resolver records the outcome, source evidence, validity interval, and links in SQLite. NetworkX represents replacement and dependency relationships, and Plotly renders the graph. Retrieval applies effective dates and context, ranks by similarity, confidence, and entity disambiguation (`+0.15` exact-subject bonus / `-0.15` competing-subject penalty), and defers provenance, confidence-explanation, and graph lookups until after `top_k` selection.

- `sentence-transformers/all-MiniLM-L6-v2` encodes claims and queries on CPU.
- `cross-encoder/nli-deberta-v3-xsmall` classifies candidate claim pairs on CPU.
- The fixture, challenge set, and demo are local JSON datasets. Both models can run from the local cache. No paid service is required.

## Official expected outputs

The six outputs below were checked against the organizer's AI track specification. [Official SNH-AI-03 specification](https://snh.hiringspectov.com/tracks/ai/)

| Output | Verified evidence |
| --- | --- |
| Memory graph | Graph renders after ingestion. Focus, edge filters, lineage and transitive dependency links have automated coverage. |
| Contradiction engine | The demo and resolver tests exercise replacement, modification, coexistence and rejection, plus contest and reinforcement. |
| Temporal reasoning | The app returned Python 3.11 for the current Orchid API query and Python 3.9 at the historical cutoff. Tests cover scheduled staleness, bounded backfill and interval ordering. |
| Provenance tracker | The workbench showed the replacement audit entry. Storage and retrieval tests cover source records, attestations and confidence behavior when sources repeat. |
| Context-aware retrieval | Regression tests and benchmark scenarios cover scoped queries, including overlapping region and shift filters. |
| Conflict demonstration | The temporary-workspace demo matched all 12 expected actions and rejected a repeat load without adding rows. |

## Measured results

| Set | MemoryMesh top-1 | Cosine top-1 | Median / p95, MemoryMesh | Median / p95, cosine |
| --- | ---: | ---: | ---: | ---: |
| Original 45 cases | 45/45 (100%) | 25/45 (55.6%) | 2.147 / 3.421 ms | 0.030 / 0.062 ms |
| 12 challenge queries | 12/12 (100%) | 6/12 (50.0%) | 2.419 / 4.319 ms | 0.028 / 0.037 ms |

Combined benchmark accuracy is **57/57 (100%)**, with challenge accuracy improving from `10/12` to `12/12` after adding generalizable entity disambiguation and deferred post-`top_k` lookups in commit `601b952`. Dependency warning agreement on the original set was **4/4** for MemoryMesh and **1/4** for cosine. Latencies are local CPU measurements from five warm retrievals per query and system, excluding model loading, ingestion and query encoding. [Original results](eval/benchmark_results.json) · [Challenge results](eval/challenge_results.json)

## Hardware and launch

Verified on Windows with Python 3.11.9, CPU-only PyTorch 2.6.0, Streamlit 1.67.0, 12 logical CPUs and 15.59 GiB RAM. A GPU is unnecessary. Allow several GB of free RAM and disk for PyTorch and the two snapshots on a fresh machine. The minimum hardware configuration has not been measured.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

See [README.md](README.md) for Windows installation, first-run caching and the isolated demo workspace. The installed environment passed the offline requirements dry run and `pip check`. An empty-environment install was outside this verification.

## Limitations and readiness

- The 12-query challenge benchmark informed the entity disambiguation improvements and is therefore not an independent unseen evaluation; the 57 labeled cases measure these specific scenarios.
- Overlapping backdated claims are sent to the audit log. Historical insertion extends the earliest known boundary when the claim qualifies.
- All **40 automated tests passed in 35.59 seconds**, and the isolated Streamlit server returned `ok`. All six tabs were present in AppTest. The browser access host was unavailable for the final narrow-width click-through.
- The filename and credential-signature scan found no matches in the current source file set or the tracked archive. The tracked `MemoryMesh-Source.zip` is an older snapshot. Package the current source for submission.

The application meets the six technical outputs and is ready for submission packaging. Recording and portal submission remain on hold. [Official submission rules](https://snh.hiringspectov.com/rules/)
