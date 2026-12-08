# MemoryMesh-AI

MemoryMesh is a conflict-aware long-term memory workbench for the SpectoV National Hackathon 2026. It tracks when claims are valid, who asserted them, where they apply, and which other memories depend on them.

## Run locally

Use Python 3.11 on Windows. For a new checkout, create the environment and install the CPU dependencies from the repository root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The first demo load on an uncached machine needs internet access to fetch the two public model snapshots. Launch without the offline environment variables for that first run. Once both snapshots are cached, the app can run offline. If the environment and models are already available, go straight to the offline launch.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The **Load Demo Dataset** button requires an empty workspace. The benchmark below uses a temporary database so it can run alongside a populated workspace.

## Retrieval benchmark

```powershell
.\.venv\Scripts\python.exe -m eval.run_benchmark
.\.venv\Scripts\python.exe -m eval.run_benchmark --challenge
```

The benchmark uses [45 independently labeled queries across 15 scenarios](eval/benchmark_cases.json), separate from the demonstration dataset. Cases cover effective dates, scoped retrieval, conflicting sources, duplicate information, dependency staleness, and scenarios outside the demo.

Both systems receive the same claims and query text and use the same embedding model and minimum semantic score. MemoryMesh also applies the supplied context and effective date. The baseline stores every claim and ranks by cosine similarity, breaking ties by input order. Top-1 accuracy uses exact claim-text agreement. Dependency warning agreement also requires the correct claim and warning state.

| Set | MemoryMesh top-1 | Cosine top-1 | MemoryMesh median / p95 | Cosine median / p95 |
| --- | ---: | ---: | ---: | ---: |
| Original benchmark | 45/45 (100%) | 25/45 (55.6%) | 2.147 / 3.421 ms | 0.030 / 0.062 ms |
| Challenge queries | 12/12 (100%) | 6/12 (50.0%) | 2.419 / 4.319 ms | 0.028 / 0.037 ms |

These timings are from the local CPU with five measured retrievals per query and system. They include MemoryMesh's SQLite reads and ranking and the baseline's in-memory vector scan. They exclude ingestion, model loading, and query embedding computation.

On commit `601b952`, MemoryMesh reaches **57/57** combined (**45/45** original, **12/12** challenge, up from `10/12`) via generalizable entity disambiguation (`+0.15` exact-subject bonus and `-0.15` penalty for competing named subjects) and defers provenance, confidence-explanation, and graph relationship lookups until after `top_k` selection. On the original set, dependency warning agreement is **4/4** for MemoryMesh and **1/4** for cosine. Because the challenge benchmark informed these disambiguation improvements, it is not an independent unseen evaluation. The Dashboard's **Benchmark & Evaluation** selector shows both reports, including category scores and errors. [Original results](eval/benchmark_results.json) · [Challenge results](eval/challenge_results.json)

The [final technical report](FINAL_PROJECT_REPORT.md) maps the implementation and verification to the six official SNH-AI-03 expected outputs. Use the current source tree for packaging. The earlier tracked source archive predates these changes.

## Effective dates and the graph

Scheduled replacements and modifications affect dependency warnings at their effective date, including after restarting the app. A sufficiently trusted backdated claim can extend the start of a matching lineage. Claims that overlap a known interval are rejected and logged. Select **Focus on a memory** in the Knowledge Graph to show its immediate relationships and toggle labels for dense views.

## Test suite

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Hackathon walkthrough

Start a fresh demo workspace from the repository root. This server uses a temporary database for the rehearsal.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
@'
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from streamlit.web import cli
from memorymesh import config

with TemporaryDirectory(prefix="memorymesh-demo-") as folder:
    config.DEFAULT_DB_PATH = Path(folder) / "demo.db"
    sys.argv = ["streamlit", "run", "app.py", "--server.headless=true",
                "--server.address=127.0.0.1", "--server.port=8517",
                "--browser.gatherUsageStats=false"]
    cli.main()
'@ | .\.venv\Scripts\python.exe -
```

Open **http://127.0.0.1:8517** and follow this three-minute sequence.

1. **0:00–0:30 — Load the demo.** Click **Load Demo Dataset** and show the 12 expected and actual actions on **Dashboard**. Explain that a memory system has to choose which claim applies when facts change or sources disagree.
2. **0:30–1:15 — Show time travel.** In **Search & Time-Travel**, enter `What Python version does Server A use?`, set the context filter to `{"env":"prod"}`, and set **Top-K Results** to 1. Show Python 3.12. Enable **Time-Travel**, select June 15, 2025 at 12:00 UTC, and rerun the query to show Python 3.10.
3. **1:15–2:00 — Explain the decision.** In **Knowledge Graph**, show the Python replacement and the billing worker's dependency. In **Conflict & Staleness Center**, show the worker warning and the rejected OAuth1 claim. Use **Provenance & Audit Log** to show the sources and reasons for those decisions.
4. **2:00–3:00 — Show the comparison.** Open **Benchmark & Evaluation** on the Dashboard to show accuracy, latency, and incorrect predictions from the separate evaluation dataset.

Before recording, narrow the browser viewport and check that all six tab labels remain visible and selectable. Restore the wider viewport for the presentation.
