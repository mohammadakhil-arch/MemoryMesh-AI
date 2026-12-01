# MemoryMesh — Project Status (`SNH-AI-03`)

**Last Updated:** 2026-12-01  
**Target Freeze:** 2026-12-05 (Submission Deadline: 2026-12-06)  
**Current Phase:** Final technical verification complete — ready for submission packaging

---

## Verified Environment & Hardware
- **Python:** 3.11.9 (64-bit) via `.venv\Scripts\python.exe`
- **CPU / RAM:** 12 logical cores (`AMD64`), 15.59 GB RAM (Peak RSS with both models loaded: `582.2 MB`)
- **Models:** `sentence-transformers/all-MiniLM-L6-v2` (`91.58 MB`), `cross-encoder/nli-deberta-v3-xsmall` (`294.48 MB`)
- **UI Packages Installed:** `streamlit==1.67.0`, `plotly==5.24.1`

---

## Completed Milestones
- [x] **Day 1 — Storage & Graph Foundation** *(6/6 tests passing)*
- [x] **Day 2 — NLP & Hybrid Contradiction Engine** *(16/16 tests passing)*
- [x] **Day 3 — Resolution Policy, Confidence, Retrieval & Unified Engine** *(20/20 tests passing)*
- [x] **Streamlit Workbench & Demo Integration**
  - Created `data/demo_scenarios.json` (12-step scenario exercising `CREATE`, `REINFORCE`, `REJECT`, `COEXIST`, `MODIFY`, `REPLACE`, `CONTEST`, and dependency staleness propagation).
  - Implemented `memorymesh/ui/graph_viz.py` (interactive NetworkX + Plotly graph with status colors, edge types, stale-dependency highlight rings, and hover metadata).
  - Implemented `app.py` with `@st.cache_resource` model caching and 6 tabs backed directly by `MemoryEngine`: Dashboard, Add Memory, Search & Time-Travel, Knowledge Graph, Conflict & Staleness Center, and Provenance & Audit Log.
  - Executed full pytest suite (`tests/test_storage_and_graph.py`, `tests/test_nlp_and_contradiction.py`, `tests/test_resolution_and_retrieval.py`, `tests/test_ui_and_demo.py`): **21/21 passed** in `35.38s`.

---

## Bug Fix Verification (2026-12-01)

- Fixed the sidebar indentation and made the demo loader check SQLite before ingesting. It runs only in an empty workspace and serializes demo clicks within the Streamlit process.
- SQLite write paths enforce valid intervals. Replacement and modification close the preceding interval atomically with the new memory.
- Confidence increases at most once per independent supporting source. Repeat submissions remain in the provenance log. Previously stored confidence scores were preserved.
- Current retrieval and the Dashboard's Active count use effective validity dates. A scheduled successor becomes eligible when its validity interval starts.
- Navigation tabs can wrap, and the app uses Streamlit's supported `width="stretch"` argument. The declared Streamlit minimum is 1.67, matching the installed and tested version.
- Full suite with the existing virtual environment and offline model caches: **29 passed in 46.98s**. The Streamlit test matched **12 of 12** expected demo actions and confirmed a repeat load in a new session left the rows and audit log unchanged.
- Streamlit started on localhost and `/_stcore/health` returned `ok`. AppTest verified all six tabs and the wrapping CSS. The browser access host was unavailable for a visual check at narrow widths.
- Read-only inspection found **11 existing workspace memories and zero inverted intervals**. Demo verification used temporary databases.

---

## Retrieval Benchmark (2026-12-01)

The original **45 queries across 15 scenarios** and their labels were preserved. A separate fixture contains **12 challenge queries**. On the same fixture hashes, the subject-match bonus improved MemoryMesh from **44/45 to 45/45** on the original and from **9/12 to 10/12** on the challenge set. No previously correct result became incorrect. Cosine-only accuracy was **25/45** and **6/12**, respectively.

Final warm median / p95 retrieval was **2.405 / 4.744 ms** for MemoryMesh and **0.030 / 0.062 ms** for cosine on the original set. On the challenge set it was **2.402 / 3.819 ms** and **0.028 / 0.037 ms**, respectively. The Dashboard lets users choose either measured report and inspect errors. See [README.md](README.md) for the timing scope.

## Temporal and UI improvements (2026-12-01)

- Future replacements and modifications defer transitive dependency warnings and confidence penalties to the effective date. Reopening the workspace preserves that behavior. Existing persisted stale flags are preserved.
- A matching backdated claim with source reliability of at least 0.85 can extend history before the first known version. The current memory stays intact. Claims that overlap known intervals are rejected and audited. Structured slot matches now take precedence over unrelated generic NLI matches during resolution.
- The graph can focus on a selected memory and its visible neighbors, hide labels, and show claim text in edge hover details. Dashboard metrics use two rows of three.
- The full offline test suite passed **36 tests in 22.94 seconds**, including the original 12 demo actions and new regressions for backfill, scheduled staleness, graph focus, and benchmark reporting.

## Launch Command
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## Final Verification (2026-12-01)

- The full offline suite passed **38 tests in 23.96 seconds**. AppTest covered all six navigation labels, Dashboard report selection, graph rendering, ingestion, current search, time travel and replacement audit. The isolated Streamlit server returned `ok`.
- The installed dependencies passed `pip check` and a requirements dry run with indexes disabled. The pytest range now includes the tested 9.2 release. A fresh install from an empty environment was outside this verification.
- The tracked source and archive were scanned for database, model, cache and environment artifacts and common credential signatures. No matches were found. The tracked `MemoryMesh-Source.zip` is outdated. Use the current source for packaging.
- The December 1 screenshot showed all six navigation labels wrapping. The latest browser access host was unavailable, so the final narrow-width visual click-through remains open.
- All six official technical outputs are mapped in [FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md). Recording and portal submission remain on hold.
