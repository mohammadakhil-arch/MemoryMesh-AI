"""End-to-end acceptance tests for demo dataset, Plotly graph builder, and Streamlit UI."""

import json
from pathlib import Path

from memorymesh.config import BASE_DIR
from memorymesh.core.engine import MemoryEngine
from memorymesh.models import SourceType
from memorymesh.nlp.embedder import TextEmbedder
from memorymesh.nlp.nli import NLIEngine
from memorymesh.ui.graph_viz import build_memory_graph_figure


def test_demo_dataset_all_actions_and_plotly_graph(tmp_path: Path) -> None:
    demo_path = BASE_DIR / "data" / "demo_scenarios.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))

    engine = MemoryEngine(
        db_path=tmp_path / "demo_test.db",
        embedder=TextEmbedder(),
        nli=NLIEngine(),
    )

    step_to_mem_id: dict[str, str] = {}
    observed_actions: list[str] = []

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
        observed_actions.append(res.action.value)
        assert res.action.value == step["expected_action"], (
            f"Step {step['id']} expected {step['expected_action']}, got {res.action.value}"
        )

    # Verify dependency staleness propagated from step_1 -> step_2 when step_10 replaced step_1
    dep_mem = engine.store.get_memory(step_to_mem_id["step_2"])
    assert dep_mem is not None and dep_mem.is_dependent_stale is True

    # Verify time-travel on demo dataset
    past = engine.query(
        "What Python version does Server A use?",
        as_of="2025-06-15T00:00:00+00:00",
    )
    assert past and "3.10" in past[0].memory.canonical_text

    now = engine.query("What Python version does Server A use?")
    assert now and "3.12" in now[0].memory.canonical_text

    # Verify Plotly graph figure generation
    all_mems = engine.list_memories(include_rejected=True)
    fig = build_memory_graph_figure(engine.graph_store, all_mems)
    assert len(fig.data) >= 2
    assert set(observed_actions) >= {
        "CREATE",
        "REINFORCE",
        "REJECT",
        "COEXIST",
        "MODIFY",
        "REPLACE",
        "CONTEST",
    }

def test_streamlit_tabs_and_demo_button_are_safe_across_sessions(tmp_path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    from memorymesh import config
    from memorymesh.storage.sqlite_store import SQLiteMemoryStore

    db_path = tmp_path / "streamlit.db"
    monkeypatch.setattr(config, "DEFAULT_DB_PATH", db_path)
    app_path = str(BASE_DIR / "app.py")
    app = AppTest.from_file(app_path, default_timeout=90).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Dashboard",
        "Add Memory",
        "Search & Time-Travel",
        "Knowledge Graph",
        "Conflict & Staleness Center",
        "Provenance & Audit Log",
    ]
    assert any(
        '[role="tablist"] { flex-wrap: wrap; }' in item.value
        and ".block-container { padding-top: 4rem;" in item.value
        for item in app.markdown
    )

    def click_demo(session):
        return next(button for button in session.button if button.label == "Load Demo Dataset").click().run()

    click_demo(app)
    assert not app.exception
    summary = app.session_state["last_demo_summary"]
    assert len(summary) == 12
    assert all(step["actual"] == step["expected"] for step in summary)
    store = SQLiteMemoryStore(db_path)
    before = store.list_memories(include_rejected=True)
    assert before
    audit_before = store.list_audit_logs()
    assert len(audit_before) == 12

    fresh_session = AppTest.from_file(app_path, default_timeout=90).run()
    click_demo(fresh_session)
    assert not fresh_session.exception
    assert any("empty database" in warning.value for warning in fresh_session.warning)
    assert store.list_memories(include_rejected=True) == before
    assert store.list_audit_logs() == audit_before

def test_graph_focus_and_edge_filter_hide_unrelated_relationships(tmp_path: Path) -> None:
    from memorymesh.models import EdgeType, MemoryEdge, MemoryRecord
    from memorymesh.storage.graph_store import MemoryGraphStore

    graph = MemoryGraphStore()
    root = MemoryRecord(raw_text="Root", canonical_text="Root", source_id="source")
    child = MemoryRecord(raw_text="Child", canonical_text="Child", source_id="source")
    other = MemoryRecord(raw_text="Other", canonical_text="Other", source_id="source")
    for memory in (root, child, other):
        graph.add_or_update_node(memory)
    graph.add_edge(MemoryEdge(
        from_memory_id=child.memory_id, to_memory_id=root.memory_id, edge_type=EdgeType.DEPENDS_ON
    ))

    visible = build_memory_graph_figure(graph, [root, child, other], focus_id=root.memory_id)
    assert set(visible.data[-1].text) == {"Root", "Child"}
    assert "Child" in visible.data[1].text[0]
    assert visible.data[0].legendgroup == visible.data[1].legendgroup
    filtered = build_memory_graph_figure(
        graph, [root, child, other], focus_id=root.memory_id, edge_filter=set(), show_labels=False
    )
    assert len(filtered.data) == 1
    assert list(filtered.data[0].text) == ["Root"]
    assert filtered.data[0].mode == "markers"


def test_dashboard_displays_measured_benchmark(tmp_path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    from eval.run_benchmark import RESULTS
    from memorymesh import config

    monkeypatch.setattr(config, "DEFAULT_DB_PATH", tmp_path / "dashboard.db")
    app = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=90).run()
    assert not app.exception
    assert any(item.value == "Benchmark & Evaluation" for item in app.subheader)
    summary = json.loads(RESULTS.read_text(encoding="utf-8"))["summary"]
    table = next(frame.value for frame in app.dataframe if "Top-1 accuracy" in frame.value)
    assert table["Top-1 accuracy"].tolist() == [
        f"{row['correct']}/{row['total']} ({row['accuracy']:.1%})" for row in summary.values()
    ]
    assert table["Median (ms)"].tolist() == [
        round(row["median_ms"], 3) for row in summary.values()
    ]

def test_workbench_ingestion_current_search_history_and_audit(tmp_path, monkeypatch) -> None:
    from datetime import date

    from streamlit.testing.v1 import AppTest

    from memorymesh import config

    db = tmp_path / "workbench.db"
    monkeypatch.setattr(config, "DEFAULT_DB_PATH", db)
    app = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=90).run()

    def widget(elements, label):
        return next(element for element in elements if element.label == label)

    for text, day in (
        ("Orchid API uses Python 3.9.", date(2024, 1, 1)),
        ("Orchid API migrated to Python 3.11.", date(2025, 1, 1)),
    ):
        app.text_area[0].set_value(text)
        widget(app.checkbox, "Specify valid_from timestamp").check()
        widget(app.date_input, "Valid From Date").set_value(day)
        widget(app.button, "Ingest & Resolve Conflicts").click().run()
        assert not app.exception
    assert app.session_state["last_ingest_result"].action.value == "REPLACE"
    assert app.get("plotly_chart")
    assert any(
        "Action" in table.value and "REPLACE" in table.value["Action"].tolist()
        for table in app.dataframe
    )

    widget(app.text_input, "Query").set_value("What Python version does the Orchid API use?")
    widget(app.slider, "Top-K Results").set_value(1)
    widget(app.button, "Search Memories").click().run()
    assert any("<strong>Orchid API migrated to Python 3.11." in item.value for item in app.markdown)

    widget(app.checkbox, "Enable Time-Travel (as_of date)").check()
    widget(app.date_input, "As-Of Date").set_value(date(2024, 8, 1))
    widget(app.button, "Search Memories").click().run()
    assert not app.exception
    assert any("<strong>Orchid API uses Python 3.9." in item.value for item in app.markdown)

    widget(app.selectbox, "Evaluation set").select("Challenge queries").run()
    assert not app.exception
    from eval.run_benchmark import CHALLENGE_RESULTS
    report = json.loads(CHALLENGE_RESULTS.read_text(encoding="utf-8"))
    table = next(frame.value for frame in app.dataframe if "Top-1 accuracy" in frame.value)
    assert table["Top-1 accuracy"].tolist() == [
        f"{row['correct']}/{row['total']} ({row['accuracy']:.1%})"
        for row in report["summary"].values()
    ]
