"""MemoryMesh — Conflict-Aware Long-Term AI Memory (SNH-AI-03) Streamlit Workbench."""

from datetime import datetime, time as dt_time, timezone
import hashlib
from html import escape
import json
from pathlib import Path
from threading import Lock
from typing import Any

import streamlit as st

from eval.run_benchmark import CHALLENGE_DATASET, CHALLENGE_RESULTS, DATASET, RESULTS

from memorymesh.config import BASE_DIR, DEFAULT_DB_PATH, DEFAULT_SOURCE_RELIABILITY
from memorymesh.core.confidence import explain_confidence
from memorymesh.core.engine import MemoryEngine
from memorymesh.models import EdgeType, MemoryStatus, ResolutionAction, SourceType, utc_now_iso
from memorymesh.nlp.embedder import TextEmbedder
from memorymesh.nlp.nli import NLIEngine
from memorymesh.ui.graph_viz import build_memory_graph_figure

DEMO_FILE = BASE_DIR / "data" / "demo_scenarios.json"

ACTION_COLORS = {
    "CREATE": "#10b981",
    "REINFORCE": "#22c55e",
    "REPLACE": "#8b5cf6",
    "MODIFY": "#3b82f6",
    "COEXIST": "#14b8a6",
    "CONTEST": "#f59e0b",
    "REJECT": "#ef4444",
}

st.set_page_config(
    page_title="MemoryMesh | Conflict-Aware AI Memory",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 4rem; padding-bottom: 2rem; }
    [data-testid="stTabs"] [role="tablist"] { flex-wrap: wrap; }
    [data-testid="stTabs"] [role="tab"] {
        height: auto; min-height: 2.5rem; max-width: 100%;
        white-space: normal; overflow-wrap: anywhere;
    }
    [data-testid="stMetricLabel"] p { white-space: normal; overflow-wrap: anywhere; }
    .mm-badge {
        display: inline-block; padding: 0.2rem 0.6rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 700; color: #fff;
    }
    .mm-card {
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 0.75rem; padding: 0.9rem 1.1rem; margin-bottom: 0.75rem;
        background: rgba(15, 23, 42, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading CPU NLP models (all-MiniLM-L6-v2 & DeBERTa NLI)...")
def load_shared_models() -> tuple[TextEmbedder, NLIEngine]:
    """Load and cache lightweight open-source models once per Streamlit server process."""
    embedder = TextEmbedder()
    nli = NLIEngine()
    return embedder, nli


def get_engine() -> MemoryEngine:
    embedder, nli = load_shared_models()
    return MemoryEngine(db_path=DEFAULT_DB_PATH, embedder=embedder, nli=nli)


def _badge_html(label: str, color: str) -> str:
    return f'<span class="mm-badge" style="background:{color};">{label}</span>'


@st.cache_resource
def demo_load_lock() -> Lock:
    return Lock()


def load_demo_dataset(engine: MemoryEngine) -> list[dict[str, Any]] | None:
    """Load the curated demo once into an empty workspace."""
    with demo_load_lock():
        if engine.store.list_memories(include_rejected=True):
            return None
        return _ingest_demo_steps(engine)


def _ingest_demo_steps(engine: MemoryEngine) -> list[dict[str, Any]]:
    payload = json.loads(DEMO_FILE.read_text(encoding="utf-8"))
    step_to_mem_id: dict[str, str] = {}
    summary: list[dict[str, Any]] = []

    for step in payload["steps"]:
        dep_ids = (
            [step_to_mem_id[step["depends_on_step"]]]
            if step.get("depends_on_step") in step_to_mem_id
            else None
        )
        res = engine.ingest(
            step["text"],
            source_name=step["source_name"],
            source_type=SourceType(step["source_type"]),
            context_scope=step.get("context_scope") or None,
            valid_from=step.get("valid_from"),
            depends_on_ids=dep_ids,
        )
        if res.resulting_memory is not None:
            step_to_mem_id[step["id"]] = res.resulting_memory.memory_id
        summary.append(
            {
                "step": step["id"],
                "text": step["text"],
                "expected": step["expected_action"],
                "actual": res.action.value,
                "affected_dependents": len(res.affected_dependents),
            }
        )
    return summary


def render_benchmark() -> None:
    st.subheader("Benchmark & Evaluation")
    selected = st.selectbox("Evaluation set", ("Original benchmark", "Challenge queries"))
    dataset, results = (
        (CHALLENGE_DATASET, CHALLENGE_RESULTS) if selected == "Challenge queries"
        else (DATASET, RESULTS)
    )
    if not results.is_file():
        st.info("Run the offline evaluation to populate results.")
        return
    report = json.loads(results.read_text(encoding="utf-8"))
    if report["dataset_sha256"] != hashlib.sha256(dataset.read_bytes()).hexdigest():
        st.warning("The evaluation dataset changed. Rerun the benchmark to refresh these results.")
        return

    titles = {"memorymesh": "MemoryMesh", "cosine": "Cosine-only baseline"}
    st.caption(
        f"{report['dataset']} ? measured {report['measured_at']} ? "
        f"{report['repetitions']} timed warm runs per query"
    )
    st.dataframe(
        [
            {
                "System": titles[system],
                "Top-1 accuracy": f"{stats['correct']}/{stats['total']} ({stats['accuracy']:.1%})",
                "Median (ms)": round(stats["median_ms"], 3),
                "P95 (ms)": round(stats["p95_ms"], 3),
                "Dependency warning agreement": (
                    f"{stats['warnings_correct']}/{stats['warnings_total']}"
                    if stats["warnings_total"] else "—"
                ),
            }
            for system, stats in report["summary"].items()
        ],
        width="stretch", hide_index=True,
    )
    with st.expander("Category scores and incorrect predictions"):
        st.dataframe(
            [
                {"Category": category.replace("_", " ").title(),
                 **{titles[system]: f"{stats['correct']}/{stats['total']}"
                    for system, stats in systems.items()}}
                for category, systems in report["categories"].items()
            ],
            width="stretch", hide_index=True,
        )
        errors = [
            {
                "Case": case["id"], "System": title, "Query": case["query"],
                "Expected claim": case["expected"], "Retrieved claim": case[system]["text"],
                "Expected stale": case["expected_stale"], "Reported stale": case[system]["stale"],
            }
            for case in report["cases"]
            for system, title in titles.items()
            if not case[system]["correct"] or case[system]["warning_correct"] is False
        ]
        if errors:
            st.dataframe(errors, width="stretch", hide_index=True)
        else:
            st.success("No incorrect predictions or dependency warnings.")


def reset_database() -> None:
    db_path = Path(DEFAULT_DB_PATH)
    if db_path.exists():
        db_path.unlink()


# ------------------------------------------------------------------
# Sidebar Controls
# ------------------------------------------------------------------
engine = get_engine()

with st.sidebar:
    st.title("MemoryMesh")
    st.caption("SNH-AI-03 • Conflict-Aware Long-Term AI Memory")
    st.divider()

    st.subheader("Demo & Workspace Controls")
    if st.button("Load Demo Dataset", type="primary", width="stretch"):
        with st.spinner("Ingesting conflict scenarios through hybrid NLI engine..."):
            demo_summary = load_demo_dataset(engine)
        if demo_summary is None:
            st.warning("The demo dataset can only be loaded into an empty database.")
        else:
            st.session_state["last_demo_summary"] = demo_summary
            st.success(f"Ingested {len(demo_summary)} demo steps.")
            st.rerun()

    if st.button("Reset Memory Database", width="stretch"):
        reset_database()
        st.session_state.pop("last_demo_summary", None)
        st.session_state.pop("last_ingest_result", None)
        st.success("Database reset.")
        st.rerun()

    st.divider()
    stats = engine.graph_stats()
    st.metric("Total Memory Nodes", stats["node_count"])
    st.metric("Graph Relationships", stats["edge_count"])
    st.caption(f"DB: `{DEFAULT_DB_PATH.name}` | CPU-Only Local Models")


# ------------------------------------------------------------------
# Main Navigation Tabs
# ------------------------------------------------------------------
tab_dash, tab_add, tab_search, tab_graph, tab_conflict, tab_audit = st.tabs(
    [
        "Dashboard",
        "Add Memory",
        "Search & Time-Travel",
        "Knowledge Graph",
        "Conflict & Staleness Center",
        "Provenance & Audit Log",
    ]
)

all_memories = engine.list_memories(include_rejected=True)
memory_by_id = {memory.memory_id: memory for memory in all_memories}
sources_by_id = {s.source_id: s for s in engine.store.list_sources()}
audit_logs = engine.list_audit_logs(limit=200)

# ------------------------------------------------------------------
# 1. Dashboard
# ------------------------------------------------------------------
with tab_dash:
    st.header("System Overview")
    status_counts = stats.get("status_counts", {})
    currently_valid = engine.list_memories(as_of=utc_now_iso())
    stale_memories = [m for m in currently_valid if m.is_dependent_stale]

    c1, c2, c3 = st.columns(3)
    c4, c5, c6 = st.columns(3)
    c1.metric("Active", sum(m.status != MemoryStatus.CONTESTED for m in currently_valid))
    c2.metric("Historical", status_counts.get("HISTORICAL", 0))
    c3.metric("Modified", status_counts.get("MODIFIED", 0))
    c4.metric("Contested", status_counts.get("CONTESTED", 0))
    c5.metric("Rejected", status_counts.get("REJECTED", 0))
    c6.metric("Stale Dependents", len(stale_memories))

    if "last_demo_summary" in st.session_state:
        with st.expander("Last Demo Run Summary (Expected vs. Actual Resolution)", expanded=True):
            st.dataframe(st.session_state["last_demo_summary"], width="stretch")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Edge Relationships")
        edge_counts = stats.get("edge_counts", {})
        if edge_counts:
            st.dataframe(
                [{"Edge Type": k, "Count": v} for k, v in edge_counts.items()],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No graph edges yet. Add memories or load the demo dataset from the sidebar.")

    with col_right:
        st.subheader("Registered Sources")
        sources = engine.store.list_sources()
        if sources:
            st.dataframe(
                [
                    {
                        "Source": s.name,
                        "Type": s.source_type.value,
                        "Base Trust": s.base_reliability,
                    }
                    for s in sources
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No sources registered yet.")

    render_benchmark()

    st.subheader("Recent Resolution Decisions")
    if audit_logs:
        st.dataframe(
            [
                {
                    "Action": a.action.value,
                    "Incoming Claim": a.incoming_text,
                    "Source": a.incoming_source,
                    "NLI": f"{a.nli_label} ({a.nli_score:.2f})" if a.nli_label and a.nli_score is not None else "-",
                    "Sim": f"{a.semantic_sim:.2f}" if a.semantic_sim is not None else "-",
                    "Reason": a.reason_summary,
                }
                for a in audit_logs[:10]
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No ingestion decisions logged yet.")


# ------------------------------------------------------------------
# 2. Add Memory
# ------------------------------------------------------------------
with tab_add:
    st.header("Ingest Memory with Conflict & Provenance Analysis")
    with st.form("ingest_form"):
        claim_text = st.text_area(
            "Memory Statement",
            placeholder="e.g., Server A migrated to Python 3.12.",
            height=90,
        )
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            source_name = st.text_input("Source Name", value="ops_engineer")
            source_type = st.selectbox(
                "Source Type",
                options=[t.value for t in SourceType],
                index=1,
            )
        with fc2:
            default_rel = DEFAULT_SOURCE_RELIABILITY.get(source_type, 0.70)
            use_custom_rel = st.checkbox("Override default source reliability", value=False)
            reliability = st.slider(
                "Source Reliability",
                min_value=0.05,
                max_value=0.99,
                value=float(default_rel),
                step=0.05,
                disabled=not use_custom_rel,
            )
            context_json = st.text_input(
                "Context Scope (JSON)",
                value="{}",
                help='Optional JSON tags, e.g. {"env": "prod", "device": "mobile"}',
            )
        with fc3:
            use_custom_time = st.checkbox("Specify valid_from timestamp", value=False)
            v_date = st.date_input("Valid From Date", value=datetime.now(timezone.utc).date())
            v_time = st.time_input("Valid From Time (UTC)", value=dt_time(12, 0))

        active_options = {
            f"{m.memory_id} | {m.canonical_text[:65]}": m.memory_id
            for m in all_memories
            if m.status != MemoryStatus.REJECTED
        }
        dep_selection = st.multiselect(
            "Depends On Existing Memories (Optional)",
            options=list(active_options.keys()),
        )

        submitted = st.form_submit_button("Ingest & Resolve Conflicts", type="primary")

    if submitted:
        if not claim_text.strip():
            st.error("Please enter a memory statement.")
        else:
            try:
                parsed_ctx = json.loads(context_json.strip() or "{}")
                if not isinstance(parsed_ctx, dict):
                    raise ValueError("Context must be a JSON object.")
            except Exception as exc:
                st.error(f"Invalid Context JSON: {exc}")
                parsed_ctx = None

            if parsed_ctx is not None:
                valid_from_iso = (
                    datetime.combine(v_date, v_time, tzinfo=timezone.utc).isoformat()
                    if use_custom_time
                    else None
                )
                dep_ids = [active_options[k] for k in dep_selection] or None
                with st.spinner("Running semantic search, NLI, and policy resolver..."):
                    res = engine.ingest(
                        claim_text,
                        source_name=source_name.strip() or "default_user",
                        source_type=SourceType(source_type),
                        reliability=reliability if use_custom_rel else None,
                        context_scope=parsed_ctx or None,
                        valid_from=valid_from_iso,
                        depends_on_ids=dep_ids,
                    )
                st.session_state["last_ingest_result"] = res
                st.rerun()

    if "last_ingest_result" in st.session_state:
        res = st.session_state["last_ingest_result"]
        color = ACTION_COLORS.get(res.action.value, "#64748b")
        st.markdown(
            f"### Resolution Outcome: {_badge_html(res.action.value, color)}",
            unsafe_allow_html=True,
        )
        if res.audit_record:
            st.write(f"**Explanation:** {res.audit_record.reason_summary}")
        mcol1, mcol2, mcol3 = st.columns(3)
        if res.resulting_memory:
            mcol1.metric("Resulting Memory Status", res.resulting_memory.status.value)
            mcol2.metric("Confidence", f"{res.resulting_memory.confidence:.2f}")
        mcol3.metric("Affected Stale Dependents", len(res.affected_dependents))

        if res.analysis and res.analysis.assessments:
            with st.expander("Candidate Conflict Analysis Details", expanded=True):
                rows = [
                    {
                        "Target ID": a.target_memory.memory_id,
                        "Target Text": a.target_memory.canonical_text,
                        "Relation": a.relation.value,
                        "Recommended": a.recommended_action.value,
                        "Similarity": round(a.semantic_similarity, 3),
                        "NLI": f"{a.nli_label} ({a.nli_score:.2f})",
                        "Context Overlap": round(a.context_overlap, 2),
                        "Rationale": a.rationale,
                    }
                    for a in res.analysis.assessments
                ]
                st.dataframe(rows, width="stretch", hide_index=True)


# ------------------------------------------------------------------
# 3. Search & Time-Travel
# ------------------------------------------------------------------
with tab_search:
    st.header("Context-Aware Semantic Search & Time-Travel")
    sc1, sc2 = st.columns([2, 1])
    with sc1:
        query_text = st.text_input(
            "Query",
            placeholder="e.g., What Python version does Server A use?",
        )
        query_ctx_str = st.text_input(
            "Context Filter (JSON, optional)",
            value="{}",
            help='e.g. {"device": "mobile"} or {"env": "prod"}',
        )
    with sc2:
        enable_as_of = st.checkbox("Enable Time-Travel (as_of date)", value=False)
        as_of_date = st.date_input("As-Of Date", value=datetime(2025, 6, 15).date())
        as_of_time = st.time_input("As-Of Time (UTC)", value=dt_time(12, 0))
        include_hist = st.checkbox(
            "Include historical/modified (when time-travel off)", value=False
        )
        top_k = st.slider("Top-K Results", min_value=1, max_value=15, value=5)

    if st.button("Search Memories", type="primary"):
        if not query_text.strip():
            st.warning("Enter a query string.")
        else:
            try:
                q_ctx = json.loads(query_ctx_str.strip() or "{}")
                if not isinstance(q_ctx, dict):
                    raise ValueError("Context must be a JSON object.")
                as_of_iso = (
                    datetime.combine(as_of_date, as_of_time, tzinfo=timezone.utc).isoformat()
                    if enable_as_of
                    else None
                )
                hits = engine.query(
                    query_text,
                    context_scope=q_ctx or None,
                    as_of=as_of_iso,
                    top_k=top_k,
                    include_historical=include_hist,
                )
                st.subheader(f"Retrieved {len(hits)} Result(s)")
                if not hits:
                    st.info("No memories matched the query/context/time window.")
                for hit in hits:
                    m = hit.memory
                    src = sources_by_id.get(m.source_id)
                    src_label = f"{src.name} ({src.source_type.value})" if src else m.source_id
                    stale_tag = " | ⚠️ STALE DEPENDENCY" if m.is_dependent_stale else ""
                    with st.container():
                        st.markdown(
                            f"""
                            <div class="mm-card">
                            <strong>{escape(m.canonical_text)}</strong><br/>
                            <small>
                            ID: <code>{m.memory_id}</code> | Status: <b>{m.status.value}</b>{stale_tag} |
                            Score: <b>{hit.final_score:.3f}</b> (sim={hit.semantic_score:.2f}, ctx={hit.context_score:.2f}, conf={hit.effective_confidence:.2f})<br/>
                            Source: {escape(src_label)}<br/>
                            Valid: {escape(m.valid_from)} → {escape(m.valid_to or 'Open-ended')}<br/>
                            Context: {escape(str(m.context_scope))}
                            </small>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        with st.expander(f"Explainability & Lineage ({m.memory_id})"):
                            st.write(f"**Ranking:** {hit.explanation}")
                            st.write(f"**Confidence Breakdown:** {hit.confidence_breakdown.explanation}")
                            st.write(f"**Lineage IDs:** {hit.lineage_ids}")
                            st.write(f"**Conflicting IDs:** {hit.conflict_ids}")
                            st.write(f"**Dependent IDs:** {hit.dependent_ids}")
                            st.dataframe(
                                [
                                    {
                                        "Event": e.stance.value,
                                        "Source": sources_by_id[e.source_id].name if e.source_id in sources_by_id else e.source_id,
                                        "Confidence": e.source_confidence,
                                        "Observed At": e.observed_at[:19],
                                    }
                                    for e in hit.provenance_events
                                ],
                                width="stretch",
                                hide_index=True,
                            )
            except Exception as exc:
                st.error(f"Query error: {exc}")


# ------------------------------------------------------------------
# 4. Knowledge Graph
# ------------------------------------------------------------------
with tab_graph:
    st.header("Interactive Memory Knowledge Graph")
    gf1, gf2 = st.columns(2)
    with gf1:
        selected_statuses = st.multiselect(
            "Filter Node Status",
            options=[s.value for s in MemoryStatus],
            default=[s.value for s in MemoryStatus],
        )
    with gf2:
        selected_edges = st.multiselect(
            "Filter Edge Types",
            options=[e.value for e in EdgeType],
            default=[e.value for e in EdgeType],
        )

    focus_id = st.selectbox(
        "Focus on a memory",
        options=[None, *(m.memory_id for m in all_memories)],
        format_func=lambda mid: memory_by_id[mid].canonical_text if mid else "All memories",
    )
    show_labels = st.checkbox("Show graph labels", value=len(all_memories) <= 15)
    fig = build_memory_graph_figure(
        engine.graph_store,
        all_memories,
        status_filter=set(selected_statuses),
        edge_filter=set(selected_edges),
        focus_id=focus_id,
        show_labels=show_labels,
    )
    st.caption("Hover over nodes and edge diamonds for details. An orange outline marks a stale dependency.")
    st.plotly_chart(fig, width="stretch", theme=None)

    if all_memories:
        inspect_id = st.selectbox(
            "Inspect Node Details",
            options=[m.memory_id for m in all_memories],
            format_func=lambda mid: next(
                (f"{m.memory_id} ({m.status.value}) — {m.canonical_text[:60]}" for m in all_memories if m.memory_id == mid),
                mid,
            ),
        )
        mem = memory_by_id.get(inspect_id)
        if mem:
            prov = engine.store.get_provenance_events(mem.memory_id)
            src = sources_by_id.get(mem.source_id)
            bd = explain_confidence(mem, prov, src.base_reliability if src else mem.confidence)
            ic1, ic2, ic3 = st.columns(3)
            ic1.write(f"**Status:** `{mem.status.value}` | **Stale:** `{mem.is_dependent_stale}`")
            ic2.write(f"**Confidence:** `{bd.score:.2f}` ({bd.explanation})")
            ic3.write(f"**Lineage:** `{engine.graph_store.get_lineage(mem.memory_id)}`")


# ------------------------------------------------------------------
# 5. Conflict & Staleness Center
# ------------------------------------------------------------------
with tab_conflict:
    st.header("Conflict, Contested & Dependency Staleness Center")
    conflict_actions = {
        ResolutionAction.REPLACE,
        ResolutionAction.MODIFY,
        ResolutionAction.COEXIST,
        ResolutionAction.REJECT,
        ResolutionAction.CONTEST,
    }
    conflict_audits = [a for a in audit_logs if a.action in conflict_actions]

    st.subheader(f"Detected Conflicts & Resolutions ({len(conflict_audits)})")
    if conflict_audits:
        st.dataframe(
            [
                {
                    "Action": a.action.value,
                    "Incoming Claim": a.incoming_text,
                    "Source": a.incoming_source,
                    "Target Memory": a.target_memory_id,
                    "NLI Label": a.nli_label,
                    "NLI Score": round(a.nli_score, 3) if a.nli_score is not None else None,
                    "Similarity": round(a.semantic_sim, 3) if a.semantic_sim is not None else None,
                    "Explanation": a.reason_summary,
                }
                for a in conflict_audits
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No conflicts recorded yet.")

    st.subheader(f"Stale Dependent Memories ({len(stale_memories)})")
    if stale_memories:
        st.dataframe(
            [
                {
                    "Memory ID": m.memory_id,
                    "Claim": m.canonical_text,
                    "Status": m.status.value,
                    "Degraded Confidence": m.confidence,
                    "Context": json.dumps(m.context_scope),
                }
                for m in stale_memories
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.success("No stale dependent memories currently flagged.")


# ------------------------------------------------------------------
# 6. Provenance & Audit Log
# ------------------------------------------------------------------
with tab_audit:
    st.header("Full Decision Audit Log & Provenance")
    if audit_logs:
        st.dataframe(
            [
                {
                    "Timestamp": a.created_at[:19],
                    "Action": a.action.value,
                    "Source": a.incoming_source,
                    "Incoming": a.incoming_text,
                    "Target": a.target_memory_id,
                    "Resulting": a.resulting_mem_id,
                    "Conf Before": a.confidence_before,
                    "Conf After": a.confidence_after,
                    "Reason": a.reason_summary,
                }
                for a in audit_logs
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Audit log is empty.")

    st.subheader("All Stored Memories (Including Historical & Rejected)")
    if all_memories:
        st.dataframe(
            [
                {
                    "ID": m.memory_id,
                    "Status": m.status.value,
                    "Stale": m.is_dependent_stale,
                    "Confidence": m.confidence,
                    "Claim": m.canonical_text,
                    "Source": sources_by_id[m.source_id].name if m.source_id in sources_by_id else m.source_id,
                    "Valid From": m.valid_from[:19],
                    "Valid To": m.valid_to[:19] if m.valid_to else "Present",
                    "Context": json.dumps(m.context_scope),
                }
                for m in all_memories
            ],
            width="stretch",
            hide_index=True,
        )
