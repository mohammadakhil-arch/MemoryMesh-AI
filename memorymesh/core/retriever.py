"""Context-aware semantic and temporal (time-travel) retrieval."""

from dataclasses import dataclass, field
import re
from typing import Any, Optional

from memorymesh.core.confidence import ConfidenceBreakdown, explain_confidence
from memorymesh.core.contradiction import compute_context_overlap
from memorymesh.models import (
    MemoryRecord, MemoryStatus, ProvenanceEvent, decode_embedding, parse_timestamp, utc_now_iso,
)
from memorymesh.nlp.embedder import TextEmbedder, cosine_similarity
from memorymesh.storage.graph_store import MemoryGraphStore
from memorymesh.storage.sqlite_store import SQLiteMemoryStore


@dataclass
class RetrievalHit:
    memory: MemoryRecord
    final_score: float
    semantic_score: float
    context_score: float
    effective_confidence: float
    confidence_breakdown: ConfidenceBreakdown
    provenance_events: list[ProvenanceEvent] = field(default_factory=list)
    lineage_ids: list[str] = field(default_factory=list)
    conflict_ids: list[str] = field(default_factory=list)
    dependent_ids: list[str] = field(default_factory=list)
    explanation: str = ""


def _score_context_for_query(
    query_ctx: Optional[dict[str, Any]], mem_ctx: dict[str, Any]
) -> tuple[float, bool]:
    """Return (context_score in [0,1], hard_mismatch)."""
    if not query_ctx:
        return 1.0, False
    if not mem_ctx:
        # Global memory is partially applicable to a scoped query
        return 0.65, False
    overlap, is_diff = compute_context_overlap(query_ctx, mem_ctx)
    if is_diff and overlap == 0.0:
        return 0.0, True
    return max(0.35, overlap), False


def _matching_subjects(query: str, memories: list[MemoryRecord]) -> set[str]:
    """Match whole subject phrases, preferring a longer named subject over its substring."""
    normalized_query = " " + " ".join(re.findall(r"\w+", query.casefold())) + " "
    matches: dict[str, str] = {}
    for memory in memories:
        if memory.subject:
            phrase = " " + " ".join(re.findall(r"\w+", memory.subject.casefold())) + " "
            if phrase.strip() and phrase in normalized_query:
                matches[memory.memory_id] = phrase
    phrases = set(matches.values())
    return {
        memory_id for memory_id, phrase in matches.items()
        if not any(phrase != other and phrase in other for other in phrases)
    }


class MemoryRetriever:
    """Ranks memories using semantic similarity, context alignment, temporal window, and confidence."""

    def retrieve(
        self,
        query_text: str,
        store: SQLiteMemoryStore,
        graph_store: MemoryGraphStore,
        embedder: TextEmbedder,
        *,
        context_scope: Optional[dict[str, Any]] = None,
        as_of: Optional[str] = None,
        top_k: int = 5,
        include_historical: bool = False,
        min_semantic: float = 0.20,
    ) -> list[RetrievalHit]:
        """Retrieve relevant memories with optional context filter and as_of time-travel."""
        cutoff = as_of if as_of is not None else utc_now_iso()
        if as_of is None and include_historical:
            now = parse_timestamp(cutoff)
            pool = [
                memory for memory in store.list_memories()
                if parse_timestamp(memory.valid_from) <= now
            ]
        else:
            pool = store.list_memories(as_of=cutoff)

        if not pool:
            return []

        query_vec = embedder.embed(query_text)
        source_cache = {s.source_id: s for s in store.list_sources()}
        hits: list[RetrievalHit] = []
        eligible = []
        for memory in pool:
            context_score, mismatch = _score_context_for_query(context_scope, memory.context_scope)
            if not mismatch:
                eligible.append((memory, context_score))
        subject_matches = _matching_subjects(query_text, [memory for memory, _ in eligible])

        stale_ids = graph_store.stale_dependents_at(parse_timestamp(cutoff))
        scored_candidates: list[tuple[float, MemoryRecord, float, float, float, bool]] = []
        for mem, ctx_score in eligible:
            mem = graph_store.project_staleness(mem, stale_ids)

            vec = decode_embedding(mem.embedding)
            if vec.size != query_vec.size:
                vec = embedder.embed(mem.canonical_text)
            sem_score = cosine_similarity(query_vec, vec)
            if sem_score < min_semantic:
                continue

            eff_conf = mem.confidence * (0.85 if mem.is_dependent_stale else 1.0)
            final_score = 0.55 * sem_score + 0.25 * ctx_score + 0.20 * eff_conf
            subject_match = mem.memory_id in subject_matches
            if subject_matches:
                if subject_match:
                    final_score = min(1.0, final_score + 0.15)
                elif mem.subject and mem.subject.strip():
                    final_score = max(0.0, final_score - 0.15)
            if mem.status == MemoryStatus.CONTESTED:
                final_score *= 0.90

            scored_candidates.append(
                (final_score, mem, sem_score, ctx_score, eff_conf, subject_match)
            )

        scored_candidates.sort(key=lambda item: item[0], reverse=True)
        for final_score, mem, sem_score, ctx_score, eff_conf, subject_match in scored_candidates[:top_k]:
            prov_events = store.get_provenance_events(mem.memory_id)
            src = source_cache.get(mem.source_id)
            base_rel = src.base_reliability if src else mem.confidence
            breakdown = explain_confidence(mem, prov_events, base_rel)

            explanation = (
                f"sim={sem_score:.2f}, ctx={ctx_score:.2f}, "
                f"conf={eff_conf:.2f}, status={mem.status.value}"
            )
            if mem.is_dependent_stale:
                explanation += " [STALE_DEPENDENCY]"
            if subject_match:
                explanation += " [SUBJECT_MATCH]"

            hits.append(
                RetrievalHit(
                    memory=mem,
                    final_score=round(final_score, 4),
                    semantic_score=round(sem_score, 4),
                    context_score=round(ctx_score, 4),
                    effective_confidence=round(eff_conf, 4),
                    confidence_breakdown=breakdown,
                    provenance_events=prov_events,
                    lineage_ids=graph_store.get_lineage(mem.memory_id),
                    conflict_ids=graph_store.get_contradictions(mem.memory_id),
                    dependent_ids=graph_store.get_dependents(mem.memory_id),
                    explanation=explanation,
                )
            )

        return hits
