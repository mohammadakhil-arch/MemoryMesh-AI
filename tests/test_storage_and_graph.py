"""Day 1 acceptance tests for SQLite persistence, temporal fields, provenance, and NetworkX graph."""

import numpy as np
import pytest

from memorymesh.models import (
    DecisionAuditRecord,
    EdgeType,
    MemoryEdge,
    MemoryRecord,
    MemoryStatus,
    ProvenanceEvent,
    ProvenanceStance,
    ResolutionAction,
    SourceRecord,
    SourceType,
    decode_embedding,
    encode_embedding,
)
from memorymesh.storage.graph_store import MemoryGraphStore
from memorymesh.storage.sqlite_store import SQLiteMemoryStore


@pytest.fixture()
def store(tmp_path) -> SQLiteMemoryStore:
    db_file = tmp_path / "test_memorymesh.db"
    return SQLiteMemoryStore(db_path=db_file)


def test_source_provenance_registry_and_upsert(store: SQLiteMemoryStore) -> None:
    src1 = store.upsert_source(
        SourceRecord(
            name="infra_deploy_log",
            source_type=SourceType.SYSTEM_LOG,
            base_reliability=0.95,
        )
    )
    src2 = store.upsert_source(
        SourceRecord(
            name="infra_deploy_log",
            source_type=SourceType.ADMIN,
            base_reliability=0.90,
        )
    )
    assert src1.source_id == src2.source_id
    fetched = store.get_source_by_name("infra_deploy_log")
    assert fetched is not None
    assert fetched.source_type == SourceType.ADMIN
    assert fetched.base_reliability == pytest.approx(0.90)
    assert len(store.list_sources()) == 1


def test_memory_crud_and_embedding_roundtrip(store: SQLiteMemoryStore) -> None:
    src = store.upsert_source(SourceRecord(name="ops_admin", source_type=SourceType.ADMIN, base_reliability=0.9))
    vec = np.array([0.1, -0.2, 0.3, 0.4], dtype=np.float32)

    mem = MemoryRecord(
        raw_text="Server A uses Python 3.10.",
        canonical_text="Server A uses Python 3.10.",
        subject="server a",
        attribute="python_version",
        object_value="3.10",
        embedding=encode_embedding(vec),
        context_scope={"env": "prod"},
        confidence=0.9,
        valid_from="2025-01-01T00:00:00+00:00",
        source_id=src.source_id,
    )
    store.create_memory(mem)

    loaded = store.get_memory(mem.memory_id)
    assert loaded is not None
    assert loaded.canonical_text == "Server A uses Python 3.10."
    assert loaded.context_scope == {"env": "prod"}
    assert np.allclose(decode_embedding(loaded.embedding), vec)

    # Initial provenance event automatically recorded
    prov = store.get_provenance_events(mem.memory_id)
    assert len(prov) == 1
    assert prov[0].stance == ProvenanceStance.ASSERTS

    # Update fields
    updated = store.update_memory(
        mem.memory_id,
        confidence=0.96,
        status=MemoryStatus.MODIFIED,
        is_dependent_stale=True,
    )
    assert updated is not None
    assert updated.confidence == pytest.approx(0.96)
    assert updated.status == MemoryStatus.MODIFIED
    assert updated.is_dependent_stale is True

    # Delete
    assert store.delete_memory(mem.memory_id) is True
    assert store.get_memory(mem.memory_id) is None


def test_temporal_validity_and_supersede(store: SQLiteMemoryStore) -> None:
    src = store.upsert_source(SourceRecord(name="ci_cd", source_type=SourceType.SYSTEM_LOG, base_reliability=0.95))

    old_mem = MemoryRecord(
        raw_text="Server A uses Python 3.10.",
        canonical_text="Server A uses Python 3.10.",
        subject="server a",
        attribute="python_version",
        object_value="3.10",
        valid_from="2025-01-01T00:00:00+00:00",
        source_id=src.source_id,
        confidence=0.95,
    )
    store.create_memory(old_mem)

    new_mem = MemoryRecord(
        raw_text="Server A migrated to Python 3.12.",
        canonical_text="Server A migrated to Python 3.12.",
        subject="server a",
        attribute="python_version",
        object_value="3.12",
        valid_from="2026-06-01T00:00:00+00:00",
        source_id=src.source_id,
        confidence=0.95,
    )
    edge = store.supersede_memory(old_mem.memory_id, new_mem, rationale="Python runtime upgrade")
    assert edge.edge_type == EdgeType.SUPERSEDES

    old_after = store.get_memory(old_mem.memory_id)
    assert old_after is not None
    assert old_after.status == MemoryStatus.HISTORICAL
    assert old_after.valid_to == "2026-06-01T00:00:00+00:00"
    assert old_after.superseded_by == new_mem.memory_id

    # Time-travel query in 2025 returns 3.10
    past_mems = store.list_memories(as_of="2025-06-15T00:00:00+00:00")
    assert [m.object_value for m in past_mems] == ["3.10"]

    # Time-travel query after migration returns 3.12
    curr_mems = store.list_memories(as_of="2026-07-01T00:00:00+00:00")
    assert [m.object_value for m in curr_mems] == ["3.12"]

    # Provenance event recorded on new superseding memory
    assert len(store.get_provenance_events(new_mem.memory_id)) == 1
    assert store.get_provenance_events(new_mem.memory_id)[0].stance == ProvenanceStance.UPDATES


def test_rejected_status_and_audit_log(store: SQLiteMemoryStore) -> None:
    src = store.upsert_source(
        SourceRecord(name="anon_chat", source_type=SourceType.UNVERIFIED_CHAT, base_reliability=0.25)
    )
    rejected = MemoryRecord(
        raw_text="Server A was decommissioned.",
        canonical_text="Server A was decommissioned.",
        status=MemoryStatus.REJECTED,
        confidence=0.25,
        source_id=src.source_id,
    )
    store.create_memory(rejected)

    # Default listing hides rejected memories unless requested
    assert store.list_memories() == []
    assert len(store.list_memories(include_rejected=True)) == 1

    store.add_provenance_event(
        ProvenanceEvent(
            memory_id=rejected.memory_id,
            source_id=src.source_id,
            stance=ProvenanceStance.CONTRADICTS,
            source_confidence=0.25,
        )
    )
    assert len(store.get_provenance_events(rejected.memory_id)) == 2

    audit = DecisionAuditRecord(
        incoming_text=rejected.raw_text,
        incoming_source="anon_chat",
        resulting_mem_id=rejected.memory_id,
        action=ResolutionAction.REJECT,
        nli_label="contradiction",
        nli_score=0.91,
        semantic_sim=0.78,
        context_overlap=1.0,
        confidence_before=0.95,
        confidence_after=0.95,
        reason_summary="Low-trust source contradicted verified system_log.",
    )
    store.add_audit_log(audit)
    logs = store.list_audit_logs()
    assert len(logs) == 1
    assert logs[0].action == ResolutionAction.REJECT


def test_graph_store_dependencies_lineage_and_conflicts(store: SQLiteMemoryStore) -> None:
    src = store.upsert_source(SourceRecord(name="architect", source_type=SourceType.ADMIN, base_reliability=0.9))

    m_base = MemoryRecord(
        raw_text="Auth service uses JWT HS256.",
        canonical_text="Auth service uses JWT HS256.",
        source_id=src.source_id,
        valid_from="2026-01-01T00:00:00+00:00",
    )
    m_dep1 = MemoryRecord(
        raw_text="Gateway verifies HS256 shared secret.",
        canonical_text="Gateway verifies HS256 shared secret.",
        source_id=src.source_id,
        valid_from="2026-01-02T00:00:00+00:00",
    )
    m_dep2 = MemoryRecord(
        raw_text="Alert rule monitors HS256 rotation.",
        canonical_text="Alert rule monitors HS256 rotation.",
        source_id=src.source_id,
        valid_from="2026-01-03T00:00:00+00:00",
    )
    m_new = MemoryRecord(
        raw_text="Auth service migrated to JWT RS256.",
        canonical_text="Auth service migrated to JWT RS256.",
        source_id=src.source_id,
        valid_from="2026-05-01T00:00:00+00:00",
    )
    m_rumor = MemoryRecord(
        raw_text="Auth service uses OAuth1 only.",
        canonical_text="Auth service uses OAuth1 only.",
        status=MemoryStatus.REJECTED,
        source_id=src.source_id,
        valid_from="2026-05-02T00:00:00+00:00",
    )

    for m in (m_base, m_dep1, m_dep2, m_rumor):
        store.create_memory(m)

    store.supersede_memory(m_base.memory_id, m_new, rationale="Asymmetric key migration")
    store.add_edge(
        MemoryEdge(
            from_memory_id=m_dep1.memory_id,
            to_memory_id=m_base.memory_id,
            edge_type=EdgeType.DEPENDS_ON,
            rationale="Gateway depends on auth signing algorithm",
        )
    )
    store.add_edge(
        MemoryEdge(
            from_memory_id=m_dep2.memory_id,
            to_memory_id=m_dep1.memory_id,
            edge_type=EdgeType.DERIVED_FROM,
            rationale="Alert derived from gateway config",
        )
    )
    store.add_edge(
        MemoryEdge(
            from_memory_id=m_rumor.memory_id,
            to_memory_id=m_new.memory_id,
            edge_type=EdgeType.CONTRADICTS,
            rationale="Conflicting claim rejected",
        )
    )

    graph_store = MemoryGraphStore()
    graph_store.rebuild_from_store(store)

    dependents = graph_store.get_dependents(m_base.memory_id, recursive=True)
    assert set(dependents) == {m_dep1.memory_id, m_dep2.memory_id}

    lineage = graph_store.get_lineage(m_base.memory_id)
    assert set(lineage) == {m_base.memory_id, m_new.memory_id}

    assert graph_store.get_contradictions(m_new.memory_id) == [m_rumor.memory_id]

    stats = graph_store.summary_stats()
    assert stats["node_count"] == 5
    assert stats["edge_count"] == 4


def test_graph_dependency_cycle_safety(store: SQLiteMemoryStore) -> None:
    src = store.upsert_source(SourceRecord(name="sys", source_type=SourceType.SYSTEM_LOG, base_reliability=0.95))
    m1 = MemoryRecord(raw_text="Node A", canonical_text="Node A", source_id=src.source_id)
    m2 = MemoryRecord(raw_text="Node B", canonical_text="Node B", source_id=src.source_id)
    store.create_memory(m1)
    store.create_memory(m2)
    store.add_edge(MemoryEdge(from_memory_id=m1.memory_id, to_memory_id=m2.memory_id, edge_type=EdgeType.DEPENDS_ON))
    store.add_edge(MemoryEdge(from_memory_id=m2.memory_id, to_memory_id=m1.memory_id, edge_type=EdgeType.DEPENDS_ON))

    graph_store = MemoryGraphStore()
    graph_store.rebuild_from_store(store)
    assert graph_store.get_dependents(m1.memory_id, recursive=True) == [m2.memory_id]

def test_store_rejects_inverted_intervals_without_partial_writes(store: SQLiteMemoryStore) -> None:
    source = store.upsert_source(SourceRecord(name="timeline"))
    base = MemoryRecord(
        source_id=source.source_id,
        raw_text="Current claim",
        canonical_text="current claim",
        valid_from="2026-02-01T00:00:00.000002Z",
    )
    earlier = "2026-02-01T01:00:00.000001+01:00"
    invalid = base.model_copy(update={"valid_to": earlier})
    with pytest.raises(ValueError, match="valid_to"):
        store.create_memory(invalid)
    assert store.list_memories() == []

    store.create_memory(base)
    with pytest.raises(ValueError, match="valid_to"):
        store.update_memory(base.memory_id, valid_to=earlier)
    successor = MemoryRecord(
        source_id=source.source_id,
        raw_text="Older claim",
        canonical_text="older claim",
        valid_from=earlier,
    )
    with pytest.raises(ValueError, match="valid_to"):
        store.supersede_memory(base.memory_id, successor, "Out of order")

    assert store.list_memories() == [base]
    assert store.list_edges() == []
