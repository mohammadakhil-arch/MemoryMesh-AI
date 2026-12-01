"""Conflict resolution policy engine with provenance, audit logs, and dependency cascade."""

from dataclasses import dataclass, field
from typing import Optional

from memorymesh.core.confidence import (
    contest_confidence,
    initial_confidence,
    stale_dependency_confidence,
)
from memorymesh.core.contradiction import CandidateAssessment, ConflictAnalysisResult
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
    parse_timestamp,
    utc_now_iso,
)
from memorymesh.storage.graph_store import MemoryGraphStore
from memorymesh.storage.sqlite_store import SQLiteMemoryStore


@dataclass
class ResolutionResult:
    action: ResolutionAction
    resulting_memory: Optional[MemoryRecord]
    target_memory: Optional[MemoryRecord]
    affected_dependents: list[str] = field(default_factory=list)
    audit_record: Optional[DecisionAuditRecord] = None
    analysis: Optional[ConflictAnalysisResult] = None


class MemoryResolver:
    """Executes resolution policies atomically across SQLite and NetworkX."""

    def __init__(
        self,
        store: SQLiteMemoryStore,
        graph_store: MemoryGraphStore,
    ) -> None:
        self.store = store
        self.graph_store = graph_store

    def resolve(
        self,
        analysis: ConflictAnalysisResult,
        source: SourceRecord,
        *,
        depends_on_ids: Optional[list[str]] = None,
        override_action: Optional[ResolutionAction] = None,
    ) -> ResolutionResult:
        """Apply policy decision to SQLite and synchronize NetworkX graph."""
        assessment = analysis.primary_assessment
        action = override_action or analysis.recommended_action
        if assessment is None:
            action = ResolutionAction.CREATE

        rejection_reason = None
        historical_target = None
        if (
            assessment is not None
            and action in {ResolutionAction.REPLACE, ResolutionAction.MODIFY, ResolutionAction.CONTEST}
            and parse_timestamp(analysis.incoming_fact.valid_from)
            < parse_timestamp(assessment.target_memory.valid_from)
        ):
            if override_action is None:
                historical_target = self._find_backfill_target(analysis, assessment, source)
            action = ResolutionAction.REJECT
            rejection_reason = "Incoming claim predates the target and cannot supersede or contest it."

        try:
            if historical_target is not None:
                result = self._handle_backfill(analysis, assessment, source, historical_target)
            elif action == ResolutionAction.REINFORCE and assessment is not None:
                result = self._handle_reinforce(analysis, assessment, source)
            elif action == ResolutionAction.REPLACE and assessment is not None:
                result = self._handle_replace(analysis, assessment, source)
            elif action == ResolutionAction.MODIFY and assessment is not None:
                result = self._handle_modify(analysis, assessment, source)
            elif action == ResolutionAction.COEXIST and assessment is not None:
                result = self._handle_coexist(analysis, assessment, source)
            elif action == ResolutionAction.REJECT and assessment is not None:
                result = self._handle_reject(
                    analysis, assessment, source, reason=rejection_reason
                )
            elif action == ResolutionAction.CONTEST and assessment is not None:
                result = self._handle_contest(analysis, assessment, source)
            else:
                result = self._handle_create(analysis, source)

            if (
                depends_on_ids
                and result.resulting_memory is not None
                and result.action != ResolutionAction.REJECT
            ):
                self._attach_dependencies(result.resulting_memory.memory_id, depends_on_ids)

            return result
        except Exception:
            self.graph_store.rebuild_from_store(self.store)
            raise

    def _find_backfill_target(
        self,
        analysis: ConflictAnalysisResult,
        assessment: CandidateAssessment,
        source: SourceRecord,
    ) -> Optional[MemoryRecord]:
        fact = analysis.incoming_fact
        target = assessment.target_memory
        if (
            source.base_reliability < 0.85
            or fact.context_scope != target.context_scope
            or not fact.subject
            or fact.subject != target.subject
            or fact.attribute != target.attribute
        ):
            return None

        lineage = [
            self.store.get_memory(memory_id)
            for memory_id in self.graph_store.get_lineage(target.memory_id)
        ]
        earliest = min((memory for memory in lineage if memory is not None),
                       key=lambda memory: parse_timestamp(memory.valid_from))
        if parse_timestamp(fact.valid_from) < parse_timestamp(earliest.valid_from):
            return earliest
        return None

    def _handle_backfill(
        self,
        analysis: ConflictAnalysisResult,
        assessment: CandidateAssessment,
        source: SourceRecord,
        successor: MemoryRecord,
    ) -> ResolutionResult:
        memory = self._build_memory(analysis, source, status=MemoryStatus.HISTORICAL)
        memory.valid_to = successor.valid_from
        memory.superseded_by = successor.memory_id
        edge = MemoryEdge(
            from_memory_id=successor.memory_id,
            to_memory_id=memory.memory_id,
            edge_type=EdgeType.SUPERSEDES,
            rationale="Historical claim ends at the start of the earliest known version.",
        )
        self.store.create_memory(memory, lineage_edge=edge)
        self.graph_store.add_or_update_node(memory)
        self.graph_store.add_edge(edge)
        audit = self._log_audit(
            analysis, source, action=ResolutionAction.CREATE, assessment=assessment,
            resulting_mem_id=memory.memory_id, conf_before=None, conf_after=memory.confidence,
            reason=edge.rationale,
        )
        return ResolutionResult(
            action=ResolutionAction.CREATE, resulting_memory=memory, target_memory=successor,
            audit_record=audit, analysis=analysis,
        )

    def _build_memory(
        self,
        analysis: ConflictAnalysisResult,
        source: SourceRecord,
        *,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        confidence: Optional[float] = None,
    ) -> MemoryRecord:
        fact = analysis.incoming_fact
        return MemoryRecord(
            raw_text=fact.raw_text,
            canonical_text=fact.canonical_text,
            subject=fact.subject,
            attribute=fact.attribute,
            object_value=fact.object_value,
            embedding=analysis.incoming_embedding,
            context_scope=fact.context_scope,
            status=status,
            confidence=confidence
            if confidence is not None
            else initial_confidence(source.base_reliability),
            valid_from=fact.valid_from,
            source_id=source.source_id,
        )

    def _attach_dependencies(self, memory_id: str, depends_on_ids: list[str]) -> None:
        for dep_id in depends_on_ids:
            if dep_id == memory_id or self.store.get_memory(dep_id) is None:
                continue
            edge = self.store.add_edge(
                MemoryEdge(
                    from_memory_id=memory_id,
                    to_memory_id=dep_id,
                    edge_type=EdgeType.DEPENDS_ON,
                    rationale="Declared dependency at ingestion",
                )
            )
            self.graph_store.add_edge(edge)

    def _propagate_staleness(self, root_memory_id: str, effective_from: str) -> list[str]:
        if parse_timestamp(effective_from) > parse_timestamp(utc_now_iso()):
            return []
        dependents = self.graph_store.get_dependents(root_memory_id, recursive=True)
        affected: list[str] = []
        for dep_id in dependents:
            dep_mem = self.store.get_memory(dep_id)
            if dep_mem is None or dep_mem.is_dependent_stale or dep_mem.status in {
                MemoryStatus.HISTORICAL,
                MemoryStatus.REJECTED,
            }:
                continue
            new_conf, _ = stale_dependency_confidence(dep_mem.confidence)
            updated = self.store.update_memory(
                dep_id,
                confidence=new_conf,
                is_dependent_stale=True,
            )
            if updated is not None:
                self.graph_store.add_or_update_node(updated)
                affected.append(dep_id)
        return affected

    def _log_audit(
        self,
        analysis: ConflictAnalysisResult,
        source: SourceRecord,
        *,
        action: ResolutionAction,
        assessment: Optional[CandidateAssessment],
        resulting_mem_id: Optional[str],
        conf_before: Optional[float],
        conf_after: Optional[float],
        reason: str,
    ) -> DecisionAuditRecord:
        audit = DecisionAuditRecord(
            incoming_text=analysis.incoming_fact.raw_text,
            incoming_source=source.name,
            target_memory_id=assessment.target_memory.memory_id if assessment else None,
            resulting_mem_id=resulting_mem_id,
            action=action,
            nli_label=assessment.nli_label if assessment else None,
            nli_score=assessment.nli_score if assessment else None,
            semantic_sim=assessment.semantic_similarity if assessment else None,
            context_overlap=assessment.context_overlap if assessment else None,
            confidence_before=conf_before,
            confidence_after=conf_after,
            reason_summary=reason,
        )
        return self.store.add_audit_log(audit)

    def _handle_create(
        self, analysis: ConflictAnalysisResult, source: SourceRecord
    ) -> ResolutionResult:
        new_mem = self._build_memory(analysis, source, status=MemoryStatus.ACTIVE)
        self.store.create_memory(new_mem)
        self.graph_store.add_or_update_node(new_mem)
        audit = self._log_audit(
            analysis,
            source,
            action=ResolutionAction.CREATE,
            assessment=analysis.primary_assessment,
            resulting_mem_id=new_mem.memory_id,
            conf_before=None,
            conf_after=new_mem.confidence,
            reason="No conflict with existing memories; created new active memory.",
        )
        return ResolutionResult(
            action=ResolutionAction.CREATE,
            resulting_memory=new_mem,
            target_memory=None,
            audit_record=audit,
            analysis=analysis,
        )

    def _handle_reinforce(
        self,
        analysis: ConflictAnalysisResult,
        assessment: CandidateAssessment,
        source: SourceRecord,
    ) -> ResolutionResult:
        target = assessment.target_memory
        updated, conf_reason = self.store.record_support(
            ProvenanceEvent(
                memory_id=target.memory_id,
                source_id=source.source_id,
                stance=ProvenanceStance.SUPPORTS,
                source_confidence=source.base_reliability,
                observed_at=analysis.incoming_fact.valid_from,
            )
        )
        self.graph_store.add_or_update_node(updated)
        audit = self._log_audit(
            analysis,
            source,
            action=ResolutionAction.REINFORCE,
            assessment=assessment,
            resulting_mem_id=updated.memory_id,
            conf_before=target.confidence,
            conf_after=updated.confidence,
            reason=f"{assessment.rationale} {conf_reason}",
        )
        return ResolutionResult(
            action=ResolutionAction.REINFORCE,
            resulting_memory=updated,
            target_memory=target,
            audit_record=audit,
            analysis=analysis,
        )

    def _handle_replace(
        self,
        analysis: ConflictAnalysisResult,
        assessment: CandidateAssessment,
        source: SourceRecord,
    ) -> ResolutionResult:
        target = assessment.target_memory
        new_mem = self._build_memory(analysis, source, status=MemoryStatus.ACTIVE)
        edge = self.store.supersede_memory(
            target.memory_id,
            new_mem,
            rationale=assessment.rationale,
        )
        old_updated = self.store.get_memory(target.memory_id)
        if old_updated is not None:
            self.graph_store.add_or_update_node(old_updated)
        self.graph_store.add_or_update_node(new_mem)
        self.graph_store.add_edge(edge)

        affected = self._propagate_staleness(target.memory_id, new_mem.valid_from)
        reason = assessment.rationale
        if affected:
            reason += f" Marked {len(affected)} dependent memory(ies) stale."

        audit = self._log_audit(
            analysis,
            source,
            action=ResolutionAction.REPLACE,
            assessment=assessment,
            resulting_mem_id=new_mem.memory_id,
            conf_before=target.confidence,
            conf_after=new_mem.confidence,
            reason=reason,
        )
        return ResolutionResult(
            action=ResolutionAction.REPLACE,
            resulting_memory=new_mem,
            target_memory=old_updated or target,
            affected_dependents=affected,
            audit_record=audit,
            analysis=analysis,
        )

    def _handle_modify(
        self,
        analysis: ConflictAnalysisResult,
        assessment: CandidateAssessment,
        source: SourceRecord,
    ) -> ResolutionResult:
        target = assessment.target_memory
        new_mem = self._build_memory(analysis, source, status=MemoryStatus.ACTIVE)
        edge = self.store.supersede_memory(
            target.memory_id,
            new_mem,
            rationale=assessment.rationale,
            is_modification=True,
        )
        old_updated = self.store.get_memory(target.memory_id)
        if old_updated is not None:
            self.graph_store.add_or_update_node(old_updated)
        self.graph_store.add_or_update_node(new_mem)
        self.graph_store.add_edge(edge)

        affected = self._propagate_staleness(target.memory_id, new_mem.valid_from)
        audit = self._log_audit(
            analysis,
            source,
            action=ResolutionAction.MODIFY,
            assessment=assessment,
            resulting_mem_id=new_mem.memory_id,
            conf_before=target.confidence,
            conf_after=new_mem.confidence,
            reason=assessment.rationale,
        )
        return ResolutionResult(
            action=ResolutionAction.MODIFY,
            resulting_memory=new_mem,
            target_memory=old_updated or target,
            affected_dependents=affected,
            audit_record=audit,
            analysis=analysis,
        )

    def _handle_coexist(
        self,
        analysis: ConflictAnalysisResult,
        assessment: CandidateAssessment,
        source: SourceRecord,
    ) -> ResolutionResult:
        target = assessment.target_memory
        new_mem = self._build_memory(analysis, source, status=MemoryStatus.ACTIVE)
        self.store.create_memory(new_mem)
        edge = self.store.add_edge(
            MemoryEdge(
                from_memory_id=new_mem.memory_id,
                to_memory_id=target.memory_id,
                edge_type=EdgeType.COEXISTS_WITH,
                rationale=assessment.rationale,
            )
        )
        self.graph_store.add_or_update_node(new_mem)
        self.graph_store.add_edge(edge)
        audit = self._log_audit(
            analysis,
            source,
            action=ResolutionAction.COEXIST,
            assessment=assessment,
            resulting_mem_id=new_mem.memory_id,
            conf_before=target.confidence,
            conf_after=new_mem.confidence,
            reason=assessment.rationale,
        )
        return ResolutionResult(
            action=ResolutionAction.COEXIST,
            resulting_memory=new_mem,
            target_memory=target,
            audit_record=audit,
            analysis=analysis,
        )

    def _handle_reject(
        self,
        analysis: ConflictAnalysisResult,
        assessment: CandidateAssessment,
        source: SourceRecord,
        *,
        reason: Optional[str] = None,
    ) -> ResolutionResult:
        target = assessment.target_memory
        rejected_mem = self._build_memory(analysis, source, status=MemoryStatus.REJECTED)
        rejected_mem.valid_to = rejected_mem.valid_from
        self.store.create_memory(rejected_mem)
        self.store.add_provenance_event(
            ProvenanceEvent(
                memory_id=target.memory_id,
                source_id=source.source_id,
                stance=ProvenanceStance.CONTRADICTS,
                source_confidence=source.base_reliability,
                observed_at=rejected_mem.valid_from,
            )
        )
        edge = self.store.add_edge(
            MemoryEdge(
                from_memory_id=rejected_mem.memory_id,
                to_memory_id=target.memory_id,
                edge_type=EdgeType.CONTRADICTS,
                rationale=assessment.rationale,
            )
        )
        self.graph_store.add_or_update_node(rejected_mem)
        self.graph_store.add_edge(edge)
        reason = reason or (
            f"Rejected incoming claim from '{source.name}' "
            f"(trust={source.base_reliability:.2f}) against higher-confidence "
            f"active memory (conf={target.confidence:.2f}). {assessment.rationale}"
        )
        audit = self._log_audit(
            analysis,
            source,
            action=ResolutionAction.REJECT,
            assessment=assessment,
            resulting_mem_id=rejected_mem.memory_id,
            conf_before=target.confidence,
            conf_after=target.confidence,
            reason=reason,
        )
        return ResolutionResult(
            action=ResolutionAction.REJECT,
            resulting_memory=rejected_mem,
            target_memory=target,
            audit_record=audit,
            analysis=analysis,
        )

    def _handle_contest(
        self,
        analysis: ConflictAnalysisResult,
        assessment: CandidateAssessment,
        source: SourceRecord,
    ) -> ResolutionResult:
        target = assessment.target_memory
        target_conf, _ = contest_confidence(target.confidence, source.base_reliability)
        challenger_conf, _ = contest_confidence(
            source.base_reliability, target.confidence
        )
        updated_target = self.store.update_memory(
            target.memory_id,
            status=MemoryStatus.CONTESTED,
            confidence=target_conf,
        )
        challenger = self._build_memory(
            analysis,
            source,
            status=MemoryStatus.CONTESTED,
            confidence=challenger_conf,
        )
        self.store.create_memory(challenger)
        self.store.add_provenance_event(
            ProvenanceEvent(
                memory_id=target.memory_id,
                source_id=source.source_id,
                stance=ProvenanceStance.CONTRADICTS,
                source_confidence=source.base_reliability,
                observed_at=challenger.valid_from,
            )
        )
        edge = self.store.add_edge(
            MemoryEdge(
                from_memory_id=challenger.memory_id,
                to_memory_id=target.memory_id,
                edge_type=EdgeType.CONTRADICTS,
                rationale=assessment.rationale,
            )
        )
        if updated_target is not None:
            self.graph_store.add_or_update_node(updated_target)
        self.graph_store.add_or_update_node(challenger)
        self.graph_store.add_edge(edge)
        audit = self._log_audit(
            analysis,
            source,
            action=ResolutionAction.CONTEST,
            assessment=assessment,
            resulting_mem_id=challenger.memory_id,
            conf_before=target.confidence,
            conf_after=target_conf,
            reason=f"Ambiguous/simultaneous conflict marked CONTESTED. {assessment.rationale}",
        )
        return ResolutionResult(
            action=ResolutionAction.CONTEST,
            resulting_memory=challenger,
            target_memory=updated_target or target,
            audit_record=audit,
            analysis=analysis,
        )
