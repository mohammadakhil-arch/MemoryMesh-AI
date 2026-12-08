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

@pytest.mark.parametrize(
    ("base_text", "older_text", "forced_action"),
    [
        ("Server A uses Python 3.12.", "Server A migrated to Python 3.10.", None),
        ("API rate limit is 100 req/min.", "API rate limit is 100 req/min with burst 150.", None),
        ("Server A uses Python 3.12.", "Server A migrated to Python 3.10.", ResolutionAction.REPLACE),
        ("Server A uses Python 3.12.", "Server A migrated to Python 3.10.", ResolutionAction.MODIFY),
    ],
)
def test_older_claim_cannot_supersede_newer_memory(
    engine: MemoryEngine, base_text: str, older_text: str, forced_action
) -> None:
    base = engine.ingest(base_text, valid_from="2026-01-02T00:00:00Z").resulting_memory
    assert base is not None
    result = engine.ingest(
        older_text, valid_from="2026-01-02T01:00:00+02:00", force_action=forced_action
    )

    assert result.action == ResolutionAction.REJECT
    assert "predates" in result.audit_record.reason_summary
    assert engine.store.get_memory(base.memory_id) == base
    assert result.resulting_memory.valid_to == result.resulting_memory.valid_from


def test_repeated_source_only_boosts_confidence_once(engine: MemoryEngine) -> None:
    claim = "Auth service uses JWT RS256."
    original = engine.ingest(claim, source_name="security_admin").resulting_memory
    same_source = engine.ingest(claim, source_name="security_admin").resulting_memory
    independent = engine.ingest(claim, source_name="infra_log").resulting_memory
    repeated = engine.ingest(claim, source_name="infra_log").resulting_memory

    assert original.memory_id == same_source.memory_id == independent.memory_id == repeated.memory_id
    assert same_source.confidence == original.confidence
    assert independent.confidence > original.confidence
    assert repeated.confidence == independent.confidence
    provenance = engine.store.get_provenance_events(original.memory_id)
    assert len(provenance) == 4
    assert explain_confidence(repeated, provenance, 0.70).corroboration_count == 2


def test_scheduled_successor_becomes_valid_only_at_effective_time(engine: MemoryEngine) -> None:
    base = engine.ingest(
        "Server A uses Python 3.10.", valid_from="2025-01-01T00:00:00Z"
    ).resulting_memory
    successor = engine.ingest(
        "Server A migrated to Python 3.12.",
        valid_from="2099-01-01T02:00:00+02:00",
    ).resulting_memory
    query = "What Python version does Server A use?"

    for include_historical in (False, True):
        hits = engine.query(query, include_historical=include_historical)
        assert [hit.memory.memory_id for hit in hits] == [base.memory_id]
    at_boundary = engine.query(query, as_of="2099-01-01T00:00:00Z")
    assert [hit.memory.memory_id for hit in at_boundary] == [successor.memory_id]

def test_scheduled_replacement_defers_transitive_staleness_until_boundary(
    engine: MemoryEngine,
) -> None:
    base = engine.ingest(
        "Server A uses Python 3.10.", valid_from="2025-01-01T00:00:00Z"
    ).resulting_memory
    worker = engine.ingest(
        "Billing worker requires Python 3.10 wheels.",
        valid_from="2025-01-02T00:00:00Z",
        depends_on_ids=[base.memory_id],
    ).resulting_memory
    report = engine.ingest(
        "Monthly charge report reads billing worker outputs.",
        valid_from="2025-01-03T00:00:00Z",
        depends_on_ids=[worker.memory_id],
    ).resulting_memory
    transition = engine.ingest(
        "Server A migrated to Python 3.12.", valid_from="2099-05-01T00:00:00Z"
    )
    assert transition.action == ResolutionAction.REPLACE
    assert transition.affected_dependents == []
    assert engine.store.get_memory(worker.memory_id) == worker

    restarted = MemoryEngine(
        db_path=engine.store.db_path, embedder=engine.embedder, nli=engine.nli
    )
    before = {m.memory_id: m for m in restarted.list_memories(as_of="2099-04-30T23:59:59Z")}
    boundary = {m.memory_id: m for m in restarted.list_memories(as_of="2099-05-01T00:00:00Z")}
    for original in (worker, report):
        assert before[original.memory_id] == original
        assert boundary[original.memory_id].is_dependent_stale
        assert boundary[original.memory_id].confidence < original.confidence
    hit = restarted.query(worker.raw_text, top_k=1, as_of="2099-05-01T00:00:00Z")[0]
    assert hit.memory == boundary[worker.memory_id]
    assert hit.confidence_breakdown.is_dependent_stale
    assert restarted.store.get_memory(worker.memory_id) == worker


def test_trusted_backfill_extends_history_without_overwriting_known_intervals(
    engine: MemoryEngine,
) -> None:
    kwargs = {"source_name": "infra_log", "source_type": SourceType.SYSTEM_LOG}
    current = engine.ingest(
        "Inventory gateway uses Redis 7.2.", valid_from="2025-07-01T00:00:00Z", **kwargs
    ).resulting_memory
    older = engine.ingest(
        "Inventory gateway uses Redis 6.2.", valid_from="2024-04-01T00:00:00Z", **kwargs
    )
    history = older.resulting_memory
    assert older.action == ResolutionAction.CREATE
    assert history.status == MemoryStatus.HISTORICAL
    assert history.valid_to == current.valid_from
    assert history.superseded_by == current.memory_id
    assert current.memory_id in engine.graph_store.get_lineage(history.memory_id)
    assert engine.store.get_memory(current.memory_id) == current

    overlap = engine.ingest(
        "Inventory gateway uses Redis 6.0.", valid_from="2025-01-01T00:00:00Z", **kwargs
    )
    assert overlap.action == ResolutionAction.REJECT
    query = "What Redis version does the inventory gateway use?"
    assert engine.query(query, as_of="2025-06-30T23:59:59Z")[0].memory == history
    assert engine.query(query, as_of=current.valid_from)[0].memory == current

def test_subject_matching_respects_word_boundaries_and_specificity() -> None:
    from memorymesh.core.retriever import _matching_subjects
    from memorymesh.models import MemoryRecord

    subjects = ["Atlas", "Atlas gateway", "Atlas gateway backup", "Lab"]
    memories = [
        MemoryRecord(raw_text=subject, canonical_text=subject, subject=subject, source_id="source")
        for subject in subjects
    ]
    assert _matching_subjects("Does the ATLAS gateway need a lab badge?", memories) == {
        memories[1].memory_id, memories[3].memory_id
    }
    assert _matching_subjects("What label does Atlassian use?", memories) == set()


def test_nested_similar_entity_disambiguation(engine: MemoryEngine) -> None:
    kwargs = dict(
        source_name="ops",
        source_type=SourceType.SYSTEM_LOG,
        valid_from="2026-01-01T00:00:00Z",
    )
    engine.ingest("Orion queue uses Kafka.", **kwargs)
    engine.ingest("Orion staging queue uses RabbitMQ.", **kwargs)
    engine.ingest("Orion archive queue uses Parquet.", **kwargs)

    staging_hits = engine.query("Does Orion staging queue use Kafka?", top_k=1)
    assert staging_hits
    assert staging_hits[0].memory.raw_text == "Orion staging queue uses RabbitMQ."

    base_hits = engine.query("Does Orion queue use Parquet?", top_k=1)
    assert base_hits
    assert base_hits[0].memory.raw_text == "Orion queue uses Kafka."


def test_deferred_lookups_only_for_top_k(
    engine: MemoryEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    kwargs = dict(
        source_name="ops",
        source_type=SourceType.SYSTEM_LOG,
        valid_from="2026-01-01T00:00:00Z",
    )
    for idx in range(5):
        engine.ingest(f"Service node-{idx} uses port 800{idx}.", **kwargs)

    prov_calls = 0
    lineage_calls = 0
    orig_prov = engine.store.get_provenance_events
    orig_lineage = engine.graph_store.get_lineage

    def counted_prov(memory_id: str):
        nonlocal prov_calls
        prov_calls += 1
        return orig_prov(memory_id)

    def counted_lineage(memory_id: str):
        nonlocal lineage_calls
        lineage_calls += 1
        return orig_lineage(memory_id)

    monkeypatch.setattr(engine.store, "get_provenance_events", counted_prov)
    monkeypatch.setattr(engine.graph_store, "get_lineage", counted_lineage)

    hits = engine.query("Which port does service node-2 use?", top_k=1)
    assert len(hits) == 1
    assert prov_calls == 1
    assert lineage_calls == 1
    assert hits[0].provenance_events
    assert hits[0].lineage_ids
