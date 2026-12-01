# MemoryMesh — Project Status (`SNH-AI-03`)

**Last Updated:** 2026-12-01  
**Target Freeze:** 2026-12-05 (Submission Deadline: 2026-12-06)  
**Current Phase:** Day 2 Complete (NLP & Hybrid Contradiction Engine) — Waiting for Day 3 Approval

---

## Verified Environment & Hardware
- **Python:** 3.11.9 (64-bit) via `.venv\Scripts\python.exe`
- **Pip / Git:** Pip 26.3 | Git 2.56.0.windows.4
- **CPU / Arch:** 12 logical cores (`AMD64`)
- **RAM:** 15.59 GB total (Peak RSS with both models loaded: **582.2 MB**)
- **Disk (`C:`):** 338.76 GB free / 508.83 GB total
- **Installed Day 2 Packages:** `torch==2.6.0+cpu`, `sentence-transformers==3.4.1`, `transformers==4.57.6`, `dateparser==1.5.1`, `sentencepiece==0.2.3`, `protobuf==7.36.2` *(plus Day 1: `pydantic`, `networkx`, `numpy`, `pytest`)*

---

## Verified Model Metadata & Measurements
- **Embedder:** `sentence-transformers/all-MiniLM-L6-v2` (`apache-2.0`, HF cache size: **91.58 MB**, 384-dim)
- **NLI Cross-Encoder:** `cross-encoder/nli-deberta-v3-xsmall` (`apache-2.0`, HF cache size: **294.48 MB**, `id2label`: `0=contradiction, 1=entailment, 2=neutral`)
- **Measured Process RSS:** Baseline `178.4 MB` -> +Embedder `398.4 MB` -> +NLI `582.2 MB` (Peak `582.2 MB`)
- **Measured CPU Latency:** Warm embedding `23.9–77.6 ms`; warm NLI pair `72.9–526.6 ms`

---

## Completed Milestones
- [x] **Day 1 — Environment & Storage Foundation** *(6/6 tests passing, commit `7928358`)*
- [x] **Day 2 — NLP & Hybrid Contradiction Engine**
  - Installed CPU-only `torch==2.6.0+cpu` and Hugging Face / NLP dependencies without CUDA.
  - Implemented `TextEmbedder` (`memorymesh/nlp/embedder.py`) with lazy loading, snapshot-first offline cache resolution, LRU embedding cache, and SQLite embedding similarity ranking.
  - Implemented `NLIEngine` (`memorymesh/nlp/nli.py`) with lazy loading, dynamic `id2label` mapping, batch inference on CPU, and pair LRU caching.
  - Implemented `extract_fact` (`memorymesh/nlp/extractor.py`) for subject/attribute/object, software versions, negations, update/modification cues, context scopes, and `dateparser` temporal parsing.
  - Implemented `ContradictionEngine` (`memorymesh/core/contradiction.py`) combining semantic similarity, bidirectional NLI, entity separation, context overlap, version/update detection, and partial modification detection.
  - Executed `pytest -v` (Day 1 + Day 2): **16/16 passed** in 38.35s offline.

---

## Remaining Phases
- [ ] **Day 3:** Implement `confidence.py`, `resolver.py` (`REPLACE`, `MODIFY`, `COEXIST`, `REJECT`, `REINFORCE`, dependency staleness cascade), and audit/provenance integration.
- [ ] **Day 4:** Implement context-aware & time-travel `retriever.py`, `engine.py`, naive vector baseline, `demo_scenarios.json`, and `eval/run_benchmark.py`.
- [ ] **Day 5:** Implement Streamlit UI (`app.py`, `graph_viz.py`), run full test suite, finalize `README.md` & submission demo.

---

## Known Limitations
- `extract_fact` uses deterministic regex/rule patterns for English declarative statements; highly complex multi-clause sentences without clear subject-predicate structure may fall back to `subject=None` and rely solely on semantic similarity + NLI.
- `cross-encoder/nli-deberta-v3-xsmall` weights occupy `294.48 MB` on disk (larger than initial ~85 MB estimate due to DeBERTa vocabulary embeddings), though runtime RAM stays compact (`582.2 MB` peak for both models combined).
- Cold import/load of `sentence-transformers` + `torch` on Windows takes ~21–44s once per process (mitigated in Streamlit via `@st.cache_resource`).
