"""Day 2 acceptance tests for fact extraction, real CPU models, and hybrid contradiction detection."""

import pytest

from memorymesh.core.contradiction import ConflictRelation, ContradictionEngine
from memorymesh.models import MemoryRecord, ResolutionAction, SourceRecord, SourceType
from memorymesh.nlp.embedder import TextEmbedder
from memorymesh.nlp.extractor import extract_fact
from memorymesh.nlp.nli import NLIEngine
from memorymesh.storage.sqlite_store import SQLiteMemoryStore


@pytest.fixture(scope="module")
def shared_embedder() -> TextEmbedder:
    return TextEmbedder()


@pytest.fixture(scope="module")
def shared_nli() -> NLIEngine:
    return NLIEngine()


@pytest.fixture()
def store_and_source(tmp_path) -> tuple[SQLiteMemoryStore, SourceRecord]:
    store = SQLiteMemoryStore(db_path=tmp_path / "day2_test.db")
    src = store.upsert_source(
        SourceRecord(
            name="verified_ops",
            source_type=SourceType.SYSTEM_LOG,
            base_reliability=0.95,
        )
    )
    return store, src


def _seed_memory(
    store: SQLiteMemoryStore,
    embedder: TextEmbedder,
    source_id: str,
    text: str,
    *,
    confidence: float = 0.90,
    context_scope: dict | None = None,
    valid_from: str = "2026-01-01T00:00:00+00:00",
) -> MemoryRecord:
    fact = extract_fact(text, context_scope=context_scope, valid_from=valid_from)
    mem = MemoryRecord(
        raw_text=fact.raw_text,
        canonical_text=fact.canonical_text,
        subject=fact.subject,
        attribute=fact.attribute,
        object_value=fact.object_value,
        embedding=embedder.embed_bytes(fact.canonical_text),
        context_scope=fact.context_scope,
        confidence=confidence,
        valid_from=fact.valid_from,
        source_id=source_id,
    )
    return store.create_memory(mem)


def test_extractor_facts_versions_context_temporal() -> None:
    fact = extract_fact(
        "Server A migrated to Python 3.12 in production as of 2026-06-01."
    )
    assert fact.subject == "server a"
    assert fact.attribute == "runtime_version"
    assert fact.versions == ["3.12"]
    assert fact.has_update_cue is True
    assert fact.context_scope == {"env": "prod"}
    assert fact.valid_from.startswith("2026-06-01")

    neg_fact = extract_fact("Server A does not use Python 3.10.")
    assert neg_fact.is_negated is True
    assert neg_fact.subject == "server a"


def test_lazy_loading_and_caching(
    shared_embedder: TextEmbedder, shared_nli: NLIEngine
) -> None:
    assert shared_embedder.is_loaded is False
    assert shared_nli.is_loaded is False

    vec1 = shared_embedder.embed("Server A uses Python 3.10.")
    vec2 = shared_embedder.embed("Server A uses Python 3.10.")
    assert shared_embedder.is_loaded is True
    assert vec1.shape == (384,)
    assert (vec1 == vec2).all()

    pred = shared_nli.predict(
        "Server A uses Python 3.10.", "Server A does not use Python 3.10."
    )
    assert shared_nli.is_loaded is True
    assert pred.label == "contradiction"
    assert pred.probabilities["contradiction"] > 0.65


def test_scenario_duplicate_information(
    store_and_source: tuple[SQLiteMemoryStore, SourceRecord],
    shared_embedder: TextEmbedder,
    shared_nli: NLIEngine,
) -> None:
    store, src = store_and_source
    _seed_memory(store, shared_embedder, src.source_id, "Server A uses Python 3.10.")
    engine = ContradictionEngine(embedder=shared_embedder, nli=shared_nli)

    res = engine.analyze("Server A runs Python 3.10.", store)
    assert res.primary_assessment is not None
    assert res.primary_assessment.relation == ConflictRelation.DUPLICATE
    assert res.recommended_action == ResolutionAction.REINFORCE


def test_scenario_contradictory_information(
    store_and_source: tuple[SQLiteMemoryStore, SourceRecord],
    shared_embedder: TextEmbedder,
    shared_nli: NLIEngine,
) -> None:
    store, src = store_and_source
    _seed_memory(
        store,
        shared_embedder,
        src.source_id,
        "Auth service uses JWT RS256.",
        confidence=0.95,
    )
    engine = ContradictionEngine(embedder=shared_embedder, nli=shared_nli)

    res = engine.analyze(
        "Auth service uses OAuth1 only.",
        store,
        incoming_reliability=0.30,
        valid_from="2026-06-01T00:00:00+00:00",
    )
    assert res.primary_assessment is not None
    assert res.primary_assessment.relation == ConflictRelation.CONTRADICTION
    assert res.recommended_action == ResolutionAction.REJECT


def test_scenario_software_version_update(
    store_and_source: tuple[SQLiteMemoryStore, SourceRecord],
    shared_embedder: TextEmbedder,
    shared_nli: NLIEngine,
) -> None:
    store, src = store_and_source
    _seed_memory(store, shared_embedder, src.source_id, "Server A uses Python 3.10.")
    engine = ContradictionEngine(embedder=shared_embedder, nli=shared_nli)

    res = engine.analyze(
        "Server A migrated to Python 3.12.",
        store,
        incoming_reliability=0.95,
        valid_from="2026-06-01T00:00:00+00:00",
    )
    assert res.primary_assessment is not None
    assert res.primary_assessment.relation == ConflictRelation.TEMPORAL_UPDATE
    assert res.recommended_action == ResolutionAction.REPLACE


def test_scenario_context_dependent_information(
    store_and_source: tuple[SQLiteMemoryStore, SourceRecord],
    shared_embedder: TextEmbedder,
    shared_nli: NLIEngine,
) -> None:
    store, src = store_and_source
    _seed_memory(
        store, shared_embedder, src.source_id, "User prefers dark mode on mobile."
    )
    engine = ContradictionEngine(embedder=shared_embedder, nli=shared_nli)

    res = engine.analyze("User prefers light mode on desktop.", store)
    assert res.primary_assessment is not None
    assert res.primary_assessment.relation == ConflictRelation.CONTEXT_DIFFERENCE
    assert res.recommended_action == ResolutionAction.COEXIST


def test_scenario_unrelated_information(
    store_and_source: tuple[SQLiteMemoryStore, SourceRecord],
    shared_embedder: TextEmbedder,
    shared_nli: NLIEngine,
) -> None:
    store, src = store_and_source
    _seed_memory(store, shared_embedder, src.source_id, "Server A uses Python 3.10.")
    engine = ContradictionEngine(embedder=shared_embedder, nli=shared_nli)

    res = engine.analyze("Office cafeteria serves lunch at noon.", store)
    assert res.recommended_action == ResolutionAction.CREATE
    if res.primary_assessment is not None:
        assert res.primary_assessment.relation == ConflictRelation.UNRELATED


def test_scenario_negation(
    store_and_source: tuple[SQLiteMemoryStore, SourceRecord],
    shared_embedder: TextEmbedder,
    shared_nli: NLIEngine,
) -> None:
    store, src = store_and_source
    _seed_memory(
        store,
        shared_embedder,
        src.source_id,
        "Server A uses Python 3.10.",
        confidence=0.80,
    )
    engine = ContradictionEngine(embedder=shared_embedder, nli=shared_nli)

    res = engine.analyze(
        "Server A does not use Python 3.10.",
        store,
        incoming_reliability=0.95,
        valid_from="2026-06-01T00:00:00+00:00",
    )
    assert res.primary_assessment is not None
    assert res.primary_assessment.relation == ConflictRelation.CONTRADICTION
    assert res.recommended_action == ResolutionAction.REPLACE


def test_scenario_different_entities(
    store_and_source: tuple[SQLiteMemoryStore, SourceRecord],
    shared_embedder: TextEmbedder,
    shared_nli: NLIEngine,
) -> None:
    store, src = store_and_source
    _seed_memory(store, shared_embedder, src.source_id, "Server A uses Python 3.10.")
    engine = ContradictionEngine(embedder=shared_embedder, nli=shared_nli)

    res = engine.analyze("Server B uses Python 3.10.", store)
    assert res.primary_assessment is not None
    assert res.primary_assessment.relation == ConflictRelation.UNRELATED
    assert res.recommended_action == ResolutionAction.CREATE


def test_scenario_partial_memory_modification(
    store_and_source: tuple[SQLiteMemoryStore, SourceRecord],
    shared_embedder: TextEmbedder,
    shared_nli: NLIEngine,
) -> None:
    store, src = store_and_source
    _seed_memory(store, shared_embedder, src.source_id, "API rate limit is 100 req/min.")
    engine = ContradictionEngine(embedder=shared_embedder, nli=shared_nli)

    res = engine.analyze("API rate limit is 100 req/min with burst 150.", store)
    assert res.primary_assessment is not None
    assert res.primary_assessment.relation == ConflictRelation.MODIFICATION
    assert res.recommended_action == ResolutionAction.MODIFY
