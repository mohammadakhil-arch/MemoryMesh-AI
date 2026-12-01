"""Day 3 acceptance tests for resolution actions, confidence, temporal/context retrieval, dependencies, and persistence."""

import pytest

from memorymesh.core.confidence import (
    contest_confidence,
    explain_confidence,
    reinforce_confidence,
    stale_dependency_confidence,
)
from memorymesh.core.engine import MemoryEngine
from memorymesh.models import MemoryStatus, ResolutionAction, SourceType
from memorymesh.nlp.embedder import TextEmbedder
from memorymesh.nlp.nli import NLIEngine


@pytest.fixture(scope="module")
def shared_models() -> tuple[TextEmbedder, NLIEngine]:
    return TextEmbedder(), NLIEngine()


@pytest.fixture()
def engine(tmp_path, shared_models: tuple[TextEmbedder, NLIEngine]) -> MemoryEngine:
    emb, nli = shared_models
    return MemoryEngine(db_path=tmp_path / "day3.db", embedder=emb, nli=nli)


def test_confidence_math_and_breakdown(engine: MemoryEngine) -> None:
    boosted, _ = reinforce_confidence(0.70, 0.90)
    assert boosted > 0.70
    penalized, _ = contest_confidence(0.80, 0.80)
    assert penalized < 0.80
    stale, _ = stale_dependency_confidence(0.90)
    assert stale < 0.90

    res = engine.ingest(
        "Cache uses Redis 7.0.",
        source_name="ops_log",
        source_type=SourceType.SYSTEM_LOG,
        valid_from="2026-01-01T00:00:00+00:00",
    )
    assert res.resulting_memory is not None
    prov = engine.store.get_provenance_events(res.resulting_memory.memory_id)
    breakdown = explain_confidence(res.resulting_memory, prov, 0.95)
    assert breakdown.corroboration_count == 1
    assert "base_trust=0.95" in breakdown.explanation


def test_replace_temporal_travel_and_dependency_cascade(engine: MemoryEngine) -> None:
    base = engine.ingest(
        "Server A uses Python 3.10.",
        source_name="ci_cd",
        source_type=SourceType.SYSTEM_LOG,
        valid_from="2025-01-01T00:00:00+00:00",
    )
    assert base.action == ResolutionAction.CREATE
    assert base.resulting_memory is not None
    base_id = base.resulting_memory.memory_id

    dep = engine.ingest(
        "Worker service requires Python 3.10 wheels.",
        source_name="ci_cd",
        source_type=SourceType.SYSTEM_LOG,
        valid_from="2025-02-01T00:00:00+00:00",
        depends_on_ids=[base_id],
    )
    assert dep.resulting_memory is not None
    dep_id = dep.resulting_memory.memory_id
    initial_dep_conf = dep.resulting_memory.confidence

    # Upgrade triggers REPLACE and cascades staleness to dependent
    upd = engine.ingest(
        "Server A migrated to Python 3.12.",
        source_name="ci_cd",
        source_type=SourceType.SYSTEM_LOG,
        valid_from="2026-06-01T00:00:00+00:00",
    )
    assert upd.action == ResolutionAction.REPLACE
    assert dep_id in upd.affected_dependents

    old_mem = engine.store.get_memory(base_id)
    assert old_mem is not None and old_mem.status == MemoryStatus.HISTORICAL

    dep_after = engine.store.get_memory(dep_id)
    assert dep_after is not None
    assert dep_after.is_dependent_stale is True
    assert dep_after.confidence < initial_dep_conf

    # Time-travel queries
    past_hits = engine.query(
        "What Python version does Server A use?",
        as_of="2025-06-01T00:00:00+00:00",
    )
    assert past_hits and "3.10" in past_hits[0].memory.canonical_text

    now_hits = engine.query("What Python version does Server A use?")
    assert now_hits and "3.12" in now_hits[0].memory.canonical_text


def test_reinforce_modify_coexist_reject_and_contest(engine: MemoryEngine) -> None:
    # 1. CREATE + REINFORCE (duplicate from second trusted source)
    m1 = engine.ingest(
        "Auth service uses JWT RS256.",
        source_name="security_admin",
        source_type=SourceType.ADMIN,
        valid_from="2026-01-01T00:00:00+00:00",
    )
    assert m1.action == ResolutionAction.CREATE
    assert m1.resulting_memory is not None

    m1_dup = engine.ingest(
        "Auth service uses JWT RS256.",
        source_name="infra_log",
        source_type=SourceType.SYSTEM_LOG,
        valid_from="2026-01-02T00:00:00+00:00",
    )
    assert m1_dup.action == ResolutionAction.REINFORCE
    assert m1_dup.resulting_memory is not None
    assert m1_dup.resulting_memory.memory_id == m1.resulting_memory.memory_id
    assert m1_dup.resulting_memory.confidence > m1.resulting_memory.confidence

    # 2. REJECT (unverified rumor contradicting high-confidence active memory)
    rej = engine.ingest(
        "Auth service uses OAuth1 only.",
        source_name="random_chat",
        source_type=SourceType.UNVERIFIED_CHAT,
        valid_from="2026-03-01T00:00:00+00:00",
    )
    assert rej.action == ResolutionAction.REJECT
    assert rej.resulting_memory is not None
    assert rej.resulting_memory.status == MemoryStatus.REJECTED

    # 3. COEXIST + Context-Aware Retrieval
    c1 = engine.ingest(
        "User prefers dark mode on mobile.",
        source_name="prefs",
        source_type=SourceType.USER,
        valid_from="2026-02-01T00:00:00+00:00",
    )
    c2 = engine.ingest(
        "User prefers light mode on desktop.",
        source_name="prefs",
        source_type=SourceType.USER,
        valid_from="2026-02-02T00:00:00+00:00",
    )
    assert c1.action == ResolutionAction.CREATE
    assert c2.action == ResolutionAction.COEXIST

    mob_hits = engine.query("What theme does user prefer?", context_scope={"device": "mobile"})
    assert mob_hits and "dark mode" in mob_hits[0].memory.canonical_text.lower()
    desk_hits = engine.query("What theme does user prefer?", context_scope={"device": "desktop"})
    assert desk_hits and "light mode" in desk_hits[0].memory.canonical_text.lower()

    # 4. MODIFY
    r1 = engine.ingest(
        "API rate limit is 100 req/min.",
        source_name="gateway",
        source_type=SourceType.SYSTEM_LOG,
        valid_from="2026-01-01T00:00:00+00:00",
    )
    r2 = engine.ingest(
        "API rate limit is 100 req/min with burst 150.",
        source_name="gateway",
        source_type=SourceType.SYSTEM_LOG,
        valid_from="2026-04-01T00:00:00+00:00",
    )
    assert r1.action == ResolutionAction.CREATE
    assert r2.action == ResolutionAction.MODIFY
    assert r1.resulting_memory is not None
    assert engine.store.get_memory(r1.resulting_memory.memory_id).status == MemoryStatus.MODIFIED

    # 5. CONTEST (equal trust & simultaneous timestamp)
    s1 = engine.ingest(
        "Feature flag beta_checkout is enabled.",
        source_name="alice",
        source_type=SourceType.USER,
        valid_from="2026-05-01T12:00:00+00:00",
    )
    s2 = engine.ingest(
        "Feature flag beta_checkout is not enabled.",
        source_name="bob",
        source_type=SourceType.USER,
        valid_from="2026-05-01T12:00:00+00:00",
    )
    assert s1.action == ResolutionAction.CREATE
    assert s2.action == ResolutionAction.CONTEST
    assert s2.target_memory is not None and s2.target_memory.status == MemoryStatus.CONTESTED


def test_persistence_across_engine_restart(
    tmp_path, shared_models: tuple[TextEmbedder, NLIEngine]
) -> None:
    emb, nli = shared_models
    db_file = tmp_path / "persist.db"

    eng1 = MemoryEngine(db_path=db_file, embedder=emb, nli=nli)
    eng1.ingest("Database host is db-prod-01.", source_name="infra", source_type=SourceType.ADMIN)
    stats1 = eng1.graph_stats()

    eng2 = MemoryEngine(db_path=db_file, embedder=emb, nli=nli)
    stats2 = eng2.graph_stats()
    assert stats2["node_count"] == stats1["node_count"] == 1
    assert len(eng2.list_audit_logs()) == 1
    hits = eng2.query("What is the database host?")
    assert hits and "db-prod-01" in hits[0].memory.canonical_text
