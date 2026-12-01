"""Unified MemoryEngine facade for Streamlit, evaluation, and API consumers."""

from pathlib import Path
from typing import Any, Optional

from memorymesh.config import DEFAULT_DB_PATH, DEFAULT_SOURCE_RELIABILITY
from memorymesh.core.contradiction import ContradictionEngine
from memorymesh.core.resolver import MemoryResolver, ResolutionResult
from memorymesh.core.retriever import MemoryRetriever, RetrievalHit
from memorymesh.models import (
    DecisionAuditRecord,
    EdgeType,
    MemoryEdge,
    MemoryRecord,
    MemoryStatus,
    ResolutionAction,
    SourceRecord,
    SourceType,
    parse_timestamp,
    utc_now_iso,
)
from memorymesh.nlp.embedder import TextEmbedder
from memorymesh.nlp.nli import NLIEngine
from memorymesh.storage.graph_store import MemoryGraphStore
from memorymesh.storage.sqlite_store import SQLiteMemoryStore


class MemoryEngine:
    """High-level conflict-aware AI memory engine coordinating storage, NLP, and graph."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        *,
        embedder: Optional[TextEmbedder] = None,
        nli: Optional[NLIEngine] = None,
    ) -> None:
        self.store = SQLiteMemoryStore(db_path=db_path)
        self.graph_store = MemoryGraphStore()
        self.graph_store.rebuild_from_store(self.store)

        self.embedder = embedder or TextEmbedder()
        self.nli = nli or NLIEngine()
        self.contradiction_engine = ContradictionEngine(
            embedder=self.embedder, nli=self.nli
        )
        self.resolver = MemoryResolver(self.store, self.graph_store)
        self.retriever = MemoryRetriever()

    def register_source(
        self,
        name: str,
        *,
        source_type: SourceType = SourceType.USER,
        reliability: Optional[float] = None,
    ) -> SourceRecord:
        rel = (
            reliability
            if reliability is not None
            else DEFAULT_SOURCE_RELIABILITY.get(source_type.value, 0.70)
        )
        return self.store.upsert_source(
            SourceRecord(name=name, source_type=source_type, base_reliability=rel)
        )

    def ingest(
        self,
        text: str,
        *,
        source_name: str = "default_user",
        source_type: SourceType = SourceType.USER,
        reliability: Optional[float] = None,
        context_scope: Optional[dict[str, Any]] = None,
        valid_from: Optional[str] = None,
        depends_on_ids: Optional[list[str]] = None,
        force_action: Optional[ResolutionAction] = None,
    ) -> ResolutionResult:
        """Ingest a claim, detect conflicts, resolve memory state, and log provenance/audit."""
        source = self.register_source(
            source_name, source_type=source_type, reliability=reliability
        )
        analysis = self.contradiction_engine.analyze(
            text,
            self.store,
            context_scope=context_scope,
            valid_from=valid_from,
            incoming_reliability=source.base_reliability,
        )
        return self.resolver.resolve(
            analysis,
            source,
            depends_on_ids=depends_on_ids,
            override_action=force_action,
        )

    def add_dependency(
        self,
        dependent_memory_id: str,
        dependency_memory_id: str,
        *,
        edge_type: EdgeType = EdgeType.DEPENDS_ON,
        rationale: Optional[str] = None,
    ) -> MemoryEdge:
        """Explicitly link dependent_memory_id -> dependency_memory_id."""
        edge = self.store.add_edge(
            MemoryEdge(
                from_memory_id=dependent_memory_id,
                to_memory_id=dependency_memory_id,
                edge_type=edge_type,
                rationale=rationale or "Explicit dependency link",
            )
        )
        self.graph_store.add_edge(edge)
        return edge

    def query(
        self,
        query_text: str,
        *,
        context_scope: Optional[dict[str, Any]] = None,
        as_of: Optional[str] = None,
        top_k: int = 5,
        include_historical: bool = False,
    ) -> list[RetrievalHit]:
        """Query memories with context-aware ranking and optional as_of time-travel."""
        return self.retriever.retrieve(
            query_text,
            self.store,
            self.graph_store,
            self.embedder,
            context_scope=context_scope,
            as_of=as_of,
            top_k=top_k,
            include_historical=include_historical,
        )

    def list_memories(
        self,
        *,
        status: Optional[MemoryStatus] = None,
        as_of: Optional[str] = None,
        include_rejected: bool = False,
    ) -> list[MemoryRecord]:
        memories = self.store.list_memories(
            status=status, as_of=as_of, include_rejected=include_rejected
        )
        stale_ids = self.graph_store.stale_dependents_at(parse_timestamp(as_of or utc_now_iso()))
        return [self.graph_store.project_staleness(memory, stale_ids) for memory in memories]

    def list_audit_logs(self, limit: int = 100) -> list[DecisionAuditRecord]:
        return self.store.list_audit_logs(limit=limit)

    def graph_stats(self) -> dict[str, Any]:
        return self.graph_store.summary_stats()
