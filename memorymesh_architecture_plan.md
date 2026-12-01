# MemoryMesh (`SNH-AI-03`) — Architecture, Schema & Execution Plan

> [!IMPORTANT]
> **No implementation code has been generated yet.** Review this plan and approve (or request adjustments) before Day 1 scaffolding begins.

---

## 1. Hackathon & Problem Analysis (Grounded in Official PDFs)

### 1.1 Event & Judging Alignment (`SNH 26 _ SpectoV National Hackathon.pdf`)
- **Track / Problem:** Track 1 — Artificial Intelligence | `SNH-AI-03`: *MemoryMesh: Conflict-Aware Long-Term AI Memory*
- **Format & Deadline:** Individual entry only. Submissions close **December 6, 2026** (target build completion: **December 5, 2026**).
- **Official Judging Rubric (Pages 14–15):**

| Judging Criterion | Weight | How MemoryMesh Maximizes Score |
| :--- | :---: | :--- |
| **Technical Implementation** | **25%** | Modular engine: SQLite relational store + NetworkX graph + hybrid NLI/rule contradiction resolution + deterministic unit/acceptance suite. |
| **Innovation & Originality** | **20%** | 4-way resolution (`REPLACE`, `MODIFY`, `COEXIST`, `REJECT`) + dependency staleness propagation + time-travel (`as_of`) queries. |
| **Problem Solving & Impact** | **20%** | Side-by-side benchmark vs. naive `Store -> Retrieve -> Generate` baseline showing elimination of stale/hallucinated memory recall. |
| **User Experience** | **15%** | Clean Streamlit workbench: interactive Plotly/NetworkX memory graph, audit decision trace, time-travel slider, and one-click conflict demos. |
| **Scalability & Feasibility** | **10%** | 100% CPU-only open-source models (~170 MB total), zero paid APIs, SQLite persistence, O(K) NLI evaluation via vector pre-filtering. |
| **Presentation & Demo** | **10%** | Built-in reproducible conflict scenarios (e.g., Python 3.10 -> 3.12 migration, context-scoped preferences, untrusted rumor rejection, dependency cascade). |

### 1.2 Mandatory Requirements (`AI Track _ SpectoV National Hackathon.pdf`, Pages 5–7)
Conventional systems use `Store -> Retrieve -> Generate`, failing when memory becomes **outdated, contradictory, duplicated, context-dependent, partially reliable, or temporally invalid**.

**Required State Dimensions & Actions:**
- **4 Memory Actions:** `Replace`, `Modify`, `Coexist`, `Reject` (plus `Reinforce` / `Create` for new non-conflicting corroboration).
- **6 Tracked Dimensions:**
  1. **Temporal validity** (`historically valid` vs. `currently valid`, valid intervals `[valid_from, valid_to]`).
  2. **Source provenance** (who/what asserted the claim, source reliability tier, multi-source attestation log).
  3. **Confidence** (dynamic score incorporating source trust, corroboration, contradictions, and dependency health).
  4. **Contradictions** (explicit conflict detection, contradiction edges, resolution status).
  5. **Context** (scope tags such as environment/domain/device—e.g., `prod` vs. `staging`, `work` vs. `personal`).
  6. **Dependency relationships** (`DEPENDS_ON` / `DERIVED_FROM` edges with automatic downstream staleness alerts when an upstream fact changes).

**6 Expected Deliverables:**
1. Memory graph
2. Contradiction engine
3. Temporal reasoning system
4. Provenance tracker
5. Context-aware retrieval
6. Demonstration involving intentionally conflicting information

---

## 2. Simplest Technically Strong Architecture

Skip FastAPI/microservices overhead. Build a **clean modular Python library (`memorymesh/`)** consumed directly by **Streamlit (`app.py`)** and a **reproducible evaluation/benchmark runner (`eval/`)**. FastAPI can wrap `memorymesh.MemoryEngine` in <50 lines later if an external REST endpoint is ever needed.

```mermaid
flowchart TD
    IN["Input: Claim + Source + Trust + Timestamp + Context"] --> EXT["1. Claim & Temporal Extractor (Regex + dateparser + Slot Parser)"]
    EXT --> EMB["2. Embedder (all-MiniLM-L6-v2) + SQLite Candidate Pre-Filter"]
    EMB --> NLI["3. Hybrid Conflict Engine (NLI Cross-Encoder + Slot/Numeric/Context Rules)"]
    NLI --> POL["4. Resolution Policy (Replace / Modify / Coexist / Reject / Reinforce)"]
    POL --> DB[("5. SQLite Store: Memories, Provenance, Edges, Audit Log")]
    POL --> GRAPH["6. NetworkX Directed MultiGraph + Dependency Cascade"]
    Q["Query + Context + Optional as_of Timestamp"] --> RET["7. Context-Aware & Time-Travel Retriever"]
    DB --> RET
    GRAPH --> RET
    RET --> UI["8. Streamlit UI + Plotly Graph + Audit Trace + Naive Baseline Comparison"]
```

### Why Hybrid Contradiction Detection (Instead of NLI Alone)?
Pure pretrained NLI models frequently misclassify **version/state migrations** (`"Server A uses Python 3.10"` vs. `"Server A migrated to Python 3.12"`) as `neutral`, or misclassify **context-scoped statements** (`"Prefers dark mode on mobile"` vs. `"Prefers light mode on desktop"`) as `contradiction`.
Our hybrid engine solves both deterministically on CPU:
1. **Candidate Blocking (`O(log N)` / fast vector scan):** Retrieve top-K (`K = 8`) memories by cosine similarity (`>= 0.45`) or matching `(subject, attribute)` slot.
2. **Structured Slot & Context Check:** Extract lightweight `(subject, attribute, value, polarity, temporal_markers, context_scope)`.
   - Same `subject + attribute`, **different `context_scope`** -> Force **`COEXIST`** (even if text looks opposite).
   - Same `subject + attribute`, **overlapping context**, **different value/version** -> Flag **State Update / Contradiction**.
3. **Cross-Encoder NLI Check:** Run pretrained NLI only on those top-K candidate pairs for free-form semantic contradictions/entailments (`contradiction` / `entailment` / `neutral`).
4. **Resolution Policy Decision Matrix:**
   - **Duplicate / Semantically Equivalent (`entailment` + high sim):** **`REINFORCE`** (boost confidence, append provenance attestation, avoid duplicate node).
   - **Contradiction + Newer Timestamp + Equal/Higher Source Trust:** **`REPLACE`** (mark old memory `HISTORICAL` with `valid_to = new.valid_from`, insert new `ACTIVE`, add `SUPERSEDES` edge, cascade staleness to `DEPENDS_ON` children).
   - **Contradiction + Lower Source Trust (e.g., unverified rumor vs. official log):** **`REJECT`** (store rejected attempt in `decision_audit_log` / `REJECTED` state with `CONTRADICTS` edge; keep active memory intact).
   - **Contradiction + Equal Trust & Ambiguous/Simultaneous Time:** Mark **`CONTESTED`** (or **`COEXIST`** with conflict warning and reduced confidence until corroborated).
   - **Partial Overlap / Refinement (adds constraint or parameter without negating core fact):** **`MODIFY`** (supersede or attach `MODIFIES` edge linking refined version to base claim).
   - **Different Context Scope:** **`COEXIST`** (both remain `ACTIVE` in their respective contexts, linked via `COEXISTS_WITH`).

---

## 3. Recommended Lightweight Open-Source Models (100% CPU, Zero Paid APIs)

| Role | Recommended Model / Library | Approx. Size | Why This Choice |
| :--- | :--- | :---: | :--- |
| **Semantic Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | ~90 MB | Fast CPU inference (384-dim), strong semantic similarity for candidate retrieval and context-aware search. |
| **Contradiction / Entailment (NLI)** | `cross-encoder/nli-deberta-v3-xsmall` | ~85 MB | High NLI accuracy per MB; runs only on top-K (`<= 8`) filtered pairs so ingestion stays fast on CPU. |
| **Fallback NLI (if lighter needed)** | `cross-encoder/nli-MiniLM2-L6-H768` | ~130 MB | Solid alternative if DeBERTa tokenizer/runtime hits any Windows CPU quirk. |
| **Temporal & Text Parsing** | `dateparser` + Python `re` | < 5 MB | Deterministic extraction of relative/absolute dates (`"yesterday"`, `"as of Nov 2026"`), version numbers, negations, and context tags without heavy LLMs. |
| **Graph & Visuals** | `networkx` + `plotly` | Pure Python | Interactive zoom/hover node-edge graph inside Streamlit; supports shortest-path dependency traversal and cycle/staleness checks. |

---

## 4. Risks & Hardware Requirements

### 4.1 Hardware & Environment Requirements
- **CPU:** 4-core x86_64 CPU (no GPU required).
- **RAM:** Minimum **4 GB free RAM** (8 GB+ total system RAM recommended; PyTorch CPU + both models + Streamlit consume ~1.0–1.8 GB RSS).
- **Disk:** ~2.5–3.0 GB free space (PyTorch CPU + Sentence-Transformers + HF cache + SQLite).
- **Internet:** Required once to install Python packages and cache the two HF models (~175 MB); runs **100% offline** afterward.

### 4.2 Identified Risks & Mitigations

| Risk | Severity | Mitigation |
| :--- | :---: | :--- |
| **Local Python environment missing/stubbed** *(Observed: `python.exe` / `py.exe` on this machine currently resolve only to `Microsoft\WindowsApps` stubs and failed to run)* | **High** | Verify/install standard Python 3.10–3.12 (with `venv` & `pip`) before Day 1 coding. |
| **NLI missing structured updates** (`3.10` -> `3.12`) | **High** | Hybrid rule layer checks `(subject, attribute)` + version/numeric diffs alongside NLI. |
| **False conflicts across contexts** (`dev` vs. `prod`) | **Medium** | Context-scope overlap check runs before `REPLACE` is allowed. |
| **Streamlit reloading models on every click** | **Medium** | Wrap model loaders in `@st.cache_resource` so models load once at startup. |
| **Orphaned/stale dependent memories** | **Medium** | Traverse incoming `DEPENDS_ON` edges on every `REPLACE`/`MODIFY`; automatically mark downstream nodes `STALE_DEPENDENCY` and lower confidence. |
| **Over-engineering in 5 days** | **High** | Freeze scope to SQLite + NetworkX + Streamlit; defer FastAPI unless explicitly needed after Day 4. |

---

## 5. SQLite Database Schema

SQLite acts as the single source of truth; NetworkX reconstructs the in-memory graph cleanly on startup from `memories` and `memory_edges`.

```sql
-- 1. Provenance Registry: tracks reliability of each information source
CREATE TABLE sources (
    source_id        TEXT PRIMARY KEY,
    name             TEXT NOT NULL UNIQUE,
    source_type      TEXT NOT NULL, -- 'system_log', 'admin', 'user', 'sensor', 'unverified_chat'
    base_reliability REAL NOT NULL CHECK (base_reliability BETWEEN 0.0 AND 1.0),
    created_at       TEXT NOT NULL
);

-- 2. Atomic Memory Nodes: core memory facts with temporal, context, and status metadata
CREATE TABLE memories (
    memory_id           TEXT PRIMARY KEY,
    raw_text            TEXT NOT NULL,
    canonical_text      TEXT NOT NULL,
    subject             TEXT,
    attribute           TEXT,
    object_value        TEXT,
    embedding           BLOB NOT NULL,       -- float32 numpy bytes (384-dim)
    context_scope       TEXT NOT NULL,       -- JSON array/object e.g. {"env":"prod","domain":"infra"}
    status              TEXT NOT NULL,       -- 'ACTIVE','HISTORICAL','MODIFIED','REJECTED','CONTESTED'
    confidence          REAL NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    valid_from          TEXT NOT NULL,       -- ISO-8601 UTC
    valid_to            TEXT,                -- NULL = still valid
    ingested_at         TEXT NOT NULL,
    source_id           TEXT NOT NULL REFERENCES sources(source_id),
    superseded_by       TEXT REFERENCES memories(memory_id),
    is_dependent_stale  INTEGER NOT NULL DEFAULT 0
);

-- 3. Knowledge Graph Edges: causal/conflict/temporal/dependency relations
CREATE TABLE memory_edges (
    edge_id         TEXT PRIMARY KEY,
    from_memory_id  TEXT NOT NULL REFERENCES memories(memory_id),
    to_memory_id    TEXT NOT NULL REFERENCES memories(memory_id),
    edge_type       TEXT NOT NULL, -- 'SUPERSEDES','MODIFIES','CONTRADICTS','COEXISTS_WITH','DEPENDS_ON','REINFORCES','DERIVED_FROM'
    weight          REAL NOT NULL DEFAULT 1.0,
    rationale       TEXT,
    created_at      TEXT NOT NULL
);

-- 4. Multi-Source Attestation Log: provenance history per memory
CREATE TABLE memory_provenance_events (
    event_id          TEXT PRIMARY KEY,
    memory_id         TEXT NOT NULL REFERENCES memories(memory_id),
    source_id         TEXT NOT NULL REFERENCES sources(source_id),
    stance            TEXT NOT NULL, -- 'ASSERTS','SUPPORTS','CONTRADICTS','UPDATES'
    source_confidence REAL NOT NULL,
    observed_at       TEXT NOT NULL
);

-- 5. Explainable Decision Audit Log: full trace of every ingestion decision
CREATE TABLE decision_audit_log (
    audit_id          TEXT PRIMARY KEY,
    incoming_text     TEXT NOT NULL,
    incoming_source   TEXT NOT NULL,
    target_memory_id  TEXT REFERENCES memories(memory_id),
    resulting_mem_id  TEXT REFERENCES memories(memory_id),
    action            TEXT NOT NULL, -- 'CREATE','REPLACE','MODIFY','COEXIST','REJECT','REINFORCE','CONTEST'
    nli_label         TEXT,
    nli_score         REAL,
    semantic_sim      REAL,
    context_overlap   REAL,
    confidence_before REAL,
    confidence_after  REAL,
    reason_summary    TEXT NOT NULL,
    created_at        TEXT NOT NULL
);

CREATE INDEX idx_memories_status ON memories(status);
CREATE INDEX idx_memories_subject_attr ON memories(subject, attribute);
CREATE INDEX idx_edges_from_to ON memory_edges(from_memory_id, to_memory_id);
```

---

## 6. Proposed Project Folder Structure

```text
MemoryMesh-AI/
├── app.py                          # Streamlit UI (Ingest, Query/Time-Travel, Graph, Audit, Benchmark)
├── requirements.txt                # Pinned CPU-compatible dependencies
├── README.md                       # Setup, architecture overview, and demo instructions
├── memorymesh/
│   ├── __init__.py
│   ├── config.py                   # Model names, similarity/NLI thresholds, trust weights
│   ├── models.py                   # Pydantic/dataclass schemas (Memory, Edge, DecisionTrace, QueryResult)
│   ├── nlp/
│   │   ├── __init__.py
│   │   ├── embedder.py             # Cached SentenceTransformer wrapper (all-MiniLM-L6-v2)
│   │   ├── nli.py                  # Cached CrossEncoder NLI wrapper (nli-deberta-v3-xsmall)
│   │   └── extractor.py            # Subject/attribute/value, version, negation & temporal parser
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── sqlite_store.py         # SQLite CRUD, schema migration, audit & provenance persistence
│   │   └── graph_store.py          # NetworkX DiGraph sync, dependency traversal, subgraph export
│   ├── core/
│   │   ├── __init__.py
│   │   ├── contradiction.py        # Hybrid NLI + slot/context conflict detector
│   │   ├── confidence.py           # Provenance-weighted confidence & decay calculations
│   │   ├── resolver.py             # Policy engine (REPLACE/MODIFY/COEXIST/REJECT/REINFORCE) + cascade
│   │   ├── retriever.py            # Context-aware, temporal (as_of), confidence-ranked retrieval
│   │   └── engine.py               # Public MemoryEngine facade + naive baseline comparator
│   └── ui/
│       ├── __init__.py
│       └── graph_viz.py            # Plotly interactive graph renderer with status/edge color coding
├── data/
│   └── demo_scenarios.json         # Curated conflicting scenarios for 1-click live demo
├── eval/
│   ├── benchmark_cases.json        # Reproducible ground-truth evaluation test suite
│   └── run_benchmark.py            # Evaluates MemoryMesh vs. naive vector retrieval baseline
└── tests/
    ├── test_extractor.py
    ├── test_contradiction_policy.py
    ├── test_temporal_and_deps.py
    └── test_retrieval_and_baseline.py
```

---

## 7. Module-Wise Acceptance Tests

| Module | Acceptance Test Criteria (Pass/Fail) |
| :--- | :--- |
| **Extractor (`nlp/extractor.py`)** | Parses `"Server A migrated to Python 3.12"` -> extracts `subject="server a"`, `object_value="python 3.12"`, detects migration/update cue; parses `"as of 2025-01-15"` into valid ISO timestamp. |
| **Embedder & NLI (`nlp/embedder.py`, `nlp/nli.py`)** | Loads once on CPU; embeds batch without error; NLI classifies `"Server A uses Python 3.10"` vs `"Server A does not use Python 3.10"` as `contradiction` (`score > 0.70`). |
| **Contradiction & Policy (`core/contradiction.py`, `core/resolver.py`)** | 1. **Replace:** `"Server A uses Python 3.10"` then `"Server A migrated to Python 3.12"` -> old marked `HISTORICAL`, new `ACTIVE`, `SUPERSEDES` edge created.<br>2. **Reject:** High-trust official log (`0.95`) vs. contradicting low-trust anonymous rumor (`0.25`) -> `REJECT` logged, official fact remains `ACTIVE`.<br>3. **Coexist:** `"User prefers dark mode"` (`context={"device":"mobile"}`) + `"User prefers light mode"` (`context={"device":"desktop"}`) -> both remain `ACTIVE` with `COEXISTS_WITH` edge.<br>4. **Modify:** `"API rate limit is 100 req/min"` + `"API rate limit increased to 100 req/min burst 150"` -> `MODIFIES` edge & updated spec.<br>5. **Deduplicate/Reinforce:** Re-ingesting semantically identical fact from second source -> no duplicate active node; confidence increases and provenance event appended. |
| **Dependencies & Confidence (`core/confidence.py`, `storage/graph_store.py`)** | Memory B (`"Deploy script requires Python 3.10"`) `DEPENDS_ON` Memory A (`"Server A uses Python 3.10"`). When A is replaced by `"Python 3.12"`, B is automatically flagged `is_dependent_stale=1` and its confidence drops. |
| **Temporal & Context Retrieval (`core/retriever.py`)** | Query `"What Python version does Server A use?"` at `as_of=now` returns `3.12` (`ACTIVE`); query with `as_of=past_date` returns `3.10` (`HISTORICAL` valid during that window). Context filter `device="mobile"` ranks dark mode above desktop light mode. |
| **Baseline Comparison (`eval/run_benchmark.py`)** | Reproducible script runs identical scenario set against (a) Naive top-k cosine vector retrieval and (b) MemoryMesh, outputting exact measured precision/conflict-resolution metrics with zero fabricated numbers. |

---

## 8. Development Roadmap (Dec 1 – Dec 5, 2026)

- **Day 1 (Dec 1 — Today): Environment & Storage Foundation**
  - Verify Python 3.10–3.12 `venv` + install CPU PyTorch, `sentence-transformers`, `transformers`, `streamlit`, `networkx`, `plotly`, `dateparser`, `pytest`.
  - Implement `config.py`, `models.py`, `sqlite_store.py`, `graph_store.py`, and verify schema + NetworkX round-trip tests.
- **Day 2 (Dec 2): NLP & Hybrid Contradiction Engine**
  - Implement `embedder.py`, `nli.py`, `extractor.py`, and `contradiction.py`.
  - Pass `test_extractor.py` and NLI/slot conflict detection tests.
- **Day 3 (Dec 3): Resolution Policy, Provenance, Confidence & Dependencies**
  - Implement `confidence.py`, `resolver.py` (`REPLACE`, `MODIFY`, `COEXIST`, `REJECT`, `REINFORCE`, dependency staleness cascade), and `decision_audit_log`.
  - Pass `test_contradiction_policy.py` and `test_temporal_and_deps.py`.
- **Day 4 (Dec 4): Context-Aware & Time-Travel Retrieval + Baseline Benchmark**
  - Implement `retriever.py`, `engine.py` (including naive RAG baseline), `data/demo_scenarios.json`, and `eval/run_benchmark.py`.
  - Pass `test_retrieval_and_baseline.py` and record genuine benchmark metrics.
- **Day 5 (Dec 5 — Target Freeze): Interactive Streamlit UI & End-to-End Polish**
  - Build `app.py` + `graph_viz.py` with 5 focused tabs: **Ingest & Conflict Inspector**, **Memory Knowledge Graph**, **Context & Time-Travel Query**, **Provenance & Audit Log**, and **MemoryMesh vs. Naive RAG Benchmark**.
  - Run full test suite (`pytest`), verify offline CPU cold-start, update `README.md`, and prepare Dec 6 submission artifacts (demo walkthrough / video / repo).
