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
