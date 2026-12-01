"""Hybrid contradiction, duplicate, update, modification, and context-difference detector."""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from memorymesh.config import (
    CANDIDATE_TOP_K,
    DUPLICATE_SIMILARITY_THRESHOLD,
    MIN_CANDIDATE_SIMILARITY,
    NLI_CONTRADICTION_THRESHOLD,
    NLI_ENTAILMENT_THRESHOLD,
)
from memorymesh.models import MemoryRecord, MemoryStatus, ResolutionAction, parse_timestamp
from memorymesh.nlp.embedder import TextEmbedder
from memorymesh.nlp.extractor import ExtractedFact, extract_fact
from memorymesh.nlp.nli import NLIEngine, NLIPrediction
from memorymesh.storage.sqlite_store import SQLiteMemoryStore


class ConflictRelation(str, Enum):
    DUPLICATE = "DUPLICATE"
    ENTAILMENT = "ENTAILMENT"
    CONTRADICTION = "CONTRADICTION"
    TEMPORAL_UPDATE = "TEMPORAL_UPDATE"
    MODIFICATION = "MODIFICATION"
    CONTEXT_DIFFERENCE = "CONTEXT_DIFFERENCE"
    UNRELATED = "UNRELATED"


@dataclass
class CandidateAssessment:
    target_memory: MemoryRecord
    relation: ConflictRelation
    recommended_action: ResolutionAction
    semantic_similarity: float
    nli_label: str
    nli_score: float
    nli_probs: dict[str, float]
    context_overlap: float
    rationale: str


@dataclass
class ConflictAnalysisResult:
    incoming_fact: ExtractedFact
    incoming_embedding: bytes
    primary_assessment: Optional[CandidateAssessment]
    assessments: list[CandidateAssessment]
    recommended_action: ResolutionAction


def _clean_subject(subject: Optional[str]) -> Optional[str]:
    if not subject:
        return None
    cleaned = subject.strip().lower()
    for prefix in ("the ", "a ", "an "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    return cleaned.strip()


def subjects_conflict_as_different_entities(
    subj_a: Optional[str], subj_b: Optional[str]
) -> bool:
    """Return True when two extracted subjects clearly refer to distinct entities."""
    a = _clean_subject(subj_a)
    b = _clean_subject(subj_b)
    if not a or not b:
        return False
    if a == b:
        return False
    # Exact match failed; distinct entity names (e.g. 'server a' vs 'server b')
    return True


def compute_context_overlap(
    ctx_a: dict[str, Any], ctx_b: dict[str, Any]
) -> tuple[float, bool]:
    """Compare two context_scope dicts; returns (overlap_score, is_different_context)."""
    if not ctx_a and not ctx_b:
        return 1.0, False
    if bool(ctx_a) != bool(ctx_b):
        # One statement is global while the other is explicitly scoped
        return 0.25, True

    all_keys = set(ctx_a.keys()) | set(ctx_b.keys())
    shared_keys = set(ctx_a.keys()) & set(ctx_b.keys())
    if not shared_keys:
        return 0.0, True

    matches = 0
    for key in shared_keys:
        if str(ctx_a[key]).strip().lower() != str(ctx_b[key]).strip().lower():
            return 0.0, True
        matches += 1

    overlap = matches / len(all_keys)
    return overlap, overlap < 0.5


class ContradictionEngine:
    """Combines semantic retrieval, NLI cross-encoder, and deterministic slot/context rules."""

    def __init__(
        self,
        embedder: Optional[TextEmbedder] = None,
        nli: Optional[NLIEngine] = None,
    ) -> None:
        self.embedder = embedder or TextEmbedder()
        self.nli = nli or NLIEngine()

    def analyze(
        self,
        incoming_text: str,
        store: SQLiteMemoryStore,
        *,
        context_scope: Optional[dict[str, Any]] = None,
        valid_from: Optional[str] = None,
        incoming_reliability: float = 0.70,
        top_k: int = CANDIDATE_TOP_K,
    ) -> ConflictAnalysisResult:
        """Analyze an incoming statement against active memories in SQLiteMemoryStore."""
        incoming_fact = extract_fact(
            incoming_text, context_scope=context_scope, valid_from=valid_from
        )
        incoming_emb = self.embedder.embed_bytes(incoming_fact.canonical_text)

        candidate_pool = store.list_memories(status=MemoryStatus.ACTIVE)
        candidate_pool.extend(store.list_memories(status=MemoryStatus.CONTESTED))

        if not candidate_pool:
            return ConflictAnalysisResult(
                incoming_fact=incoming_fact,
                incoming_embedding=incoming_emb,
                primary_assessment=None,
                assessments=[],
                recommended_action=ResolutionAction.CREATE,
            )

        ranked = self.embedder.rank_memories(
            incoming_fact.canonical_text,
            candidate_pool,
            top_k=top_k,
            min_similarity=MIN_CANDIDATE_SIMILARITY,
        )

        # Also include exact (subject, attribute) matches even if phrasing lowers embedding similarity
        seen_ids = {mem.memory_id for mem, _ in ranked}
        if incoming_fact.subject:
            for mem in candidate_pool:
                if mem.memory_id in seen_ids:
                    continue
                if not subjects_conflict_as_different_entities(
                    incoming_fact.subject, mem.subject
                ):
                    sim = self.embedder.rank_memories(
                        incoming_fact.canonical_text,
                        [mem],
                        top_k=1,
                        min_similarity=0.0,
                    )[0][1]
                    ranked.append((mem, sim))
                    seen_ids.add(mem.memory_id)

        ranked = ranked[:top_k]
        if not ranked:
            return ConflictAnalysisResult(
                incoming_fact=incoming_fact,
                incoming_embedding=incoming_emb,
                primary_assessment=None,
                assessments=[],
                recommended_action=ResolutionAction.CREATE,
            )

        # Bidirectional NLI batch for top-K candidates so asymmetric contradictions are caught
        nli_pairs: list[tuple[str, str]] = []
        for mem, _ in ranked:
            nli_pairs.append((mem.canonical_text, incoming_fact.canonical_text))
            nli_pairs.append((incoming_fact.canonical_text, mem.canonical_text))
        nli_preds = self.nli.predict_batch(nli_pairs)

        assessments: list[CandidateAssessment] = []
        for idx, (mem, sim) in enumerate(ranked):
            fwd = nli_preds[2 * idx]
            rev = nli_preds[2 * idx + 1]
            assessment = self._assess_candidate(
                incoming_fact=incoming_fact,
                target_memory=mem,
                semantic_sim=sim,
                fwd_nli=fwd,
                rev_nli=rev,
                incoming_reliability=incoming_reliability,
            )
            assessments.append(assessment)

        # Prioritize actionable conflicts/duplicates/modifications over UNRELATED
        priority = {
            ConflictRelation.CONTRADICTION: 6,
            ConflictRelation.TEMPORAL_UPDATE: 5,
            ConflictRelation.MODIFICATION: 4,
            ConflictRelation.DUPLICATE: 3,
            ConflictRelation.ENTAILMENT: 2,
            ConflictRelation.CONTEXT_DIFFERENCE: 1,
            ConflictRelation.UNRELATED: 0,
        }
        def assessment_rank(assessment: CandidateAssessment) -> tuple[bool, int, float]:
            target = assessment.target_memory
            relation_priority = priority[assessment.relation]
            same_slot = (
                relation_priority >= priority[ConflictRelation.ENTAILMENT]
                and bool(incoming_fact.subject and incoming_fact.attribute)
                and _clean_subject(incoming_fact.subject) == _clean_subject(target.subject)
                and incoming_fact.attribute == target.attribute
            )
            return same_slot, relation_priority, assessment.semantic_similarity

        assessments.sort(key=assessment_rank, reverse=True)

        primary = assessments[0] if assessments else None
        if primary is None or primary.relation == ConflictRelation.UNRELATED:
            rec_action = ResolutionAction.CREATE
        else:
            rec_action = primary.recommended_action

        return ConflictAnalysisResult(
            incoming_fact=incoming_fact,
            incoming_embedding=incoming_emb,
            primary_assessment=primary,
            assessments=assessments,
            recommended_action=rec_action,
        )

    def _assess_candidate(
        self,
        *,
        incoming_fact: ExtractedFact,
        target_memory: MemoryRecord,
        semantic_sim: float,
        fwd_nli: NLIPrediction,
        rev_nli: NLIPrediction,
        incoming_reliability: float,
    ) -> CandidateAssessment:
        target_fact = extract_fact(
            target_memory.canonical_text,
            context_scope=target_memory.context_scope,
            valid_from=target_memory.valid_from,
        )
        # Ensure stored structured fields take precedence if present
        target_subj = target_memory.subject or target_fact.subject
        target_attr = target_memory.attribute or target_fact.attribute
        target_obj = target_memory.object_value or target_fact.object_value

        contra_prob = max(
            fwd_nli.probabilities.get("contradiction", 0.0),
            rev_nli.probabilities.get("contradiction", 0.0),
        )
        entail_prob = min(
            fwd_nli.probabilities.get("entailment", 0.0),
            rev_nli.probabilities.get("entailment", 0.0),
        )
        max_entail = max(
            fwd_nli.probabilities.get("entailment", 0.0),
            rev_nli.probabilities.get("entailment", 0.0),
        )
        best_nli = (
            ("contradiction", contra_prob)
            if contra_prob >= max_entail
            else (fwd_nli.label, fwd_nli.score)
        )
        combined_probs = {
            "contradiction": contra_prob,
            "entailment": max_entail,
            "neutral": max(
                fwd_nli.probabilities.get("neutral", 0.0),
                rev_nli.probabilities.get("neutral", 0.0),
            ),
        }

        ctx_overlap, is_diff_context = compute_context_overlap(
            incoming_fact.context_scope, target_memory.context_scope
        )

        # 1. Distinct entities (e.g. Server A vs Server B) must not conflict or deduplicate
        if subjects_conflict_as_different_entities(incoming_fact.subject, target_subj):
            return CandidateAssessment(
                target_memory=target_memory,
                relation=ConflictRelation.UNRELATED,
                recommended_action=ResolutionAction.CREATE,
                semantic_similarity=semantic_sim,
                nli_label=best_nli[0],
                nli_score=best_nli[1],
                nli_probs=combined_probs,
                context_overlap=ctx_overlap,
                rationale=(
                    f"Distinct subjects ('{incoming_fact.subject}' vs '{target_subj}') "
                    "detected despite semantic similarity."
                ),
            )

        # 2. Disjoint or differently scoped context -> COEXIST
        if is_diff_context:
            return CandidateAssessment(
                target_memory=target_memory,
                relation=ConflictRelation.CONTEXT_DIFFERENCE,
                recommended_action=ResolutionAction.COEXIST,
                semantic_similarity=semantic_sim,
                nli_label=best_nli[0],
                nli_score=best_nli[1],
                nli_probs=combined_probs,
                context_overlap=ctx_overlap,
                rationale=(
                    f"Different context scopes ({incoming_fact.context_scope} vs "
                    f"{target_memory.context_scope}); memories can coexist."
                ),
            )

        same_polarity = incoming_fact.is_negated == target_fact.is_negated
        same_attr = (
            bool(incoming_fact.attribute and target_attr)
            and incoming_fact.attribute == target_attr
        )
        versions_differ = (
            bool(incoming_fact.versions and target_fact.versions)
            and incoming_fact.versions != target_fact.versions
        )
        values_differ = (
            bool(incoming_fact.object_value and target_obj)
            and incoming_fact.object_value != target_obj
        )

        same_versions = (
            bool(incoming_fact.versions and target_fact.versions)
            and incoming_fact.versions == target_fact.versions
        )
        effective_values_differ = values_differ and not (
            same_versions and semantic_sim >= 0.80
        )

        # 3. Duplicate / semantic equivalence (same polarity, no version/value change)
        if (
            same_polarity
            and not versions_differ
            and not incoming_fact.has_update_cue
            and not incoming_fact.has_modification_cue
            and (
                semantic_sim >= DUPLICATE_SIMILARITY_THRESHOLD
                or (
                    entail_prob >= NLI_ENTAILMENT_THRESHOLD
                    and contra_prob < 0.25
                    and semantic_sim >= 0.72
                )
            )
            and not effective_values_differ
        ):
            return CandidateAssessment(
                target_memory=target_memory,
                relation=ConflictRelation.DUPLICATE,
                recommended_action=ResolutionAction.REINFORCE,
                semantic_similarity=semantic_sim,
                nli_label="entailment" if max_entail >= 0.5 else best_nli[0],
                nli_score=max(max_entail, semantic_sim),
                nli_probs=combined_probs,
                context_overlap=ctx_overlap,
                rationale="Semantically equivalent claim in matching context; reinforce provenance.",
            )

        # 4. Partial memory modification (refinement/extension without negating base claim)
        extends_base_value = (
            bool(target_obj and incoming_fact.object_value)
            and target_obj in incoming_fact.object_value
            and len(incoming_fact.object_value) > len(target_obj)
        )
        if (
            same_polarity
            and not incoming_fact.has_update_cue
            and (incoming_fact.has_modification_cue or extends_base_value)
            and semantic_sim >= 0.55
        ):
            return CandidateAssessment(
                target_memory=target_memory,
                relation=ConflictRelation.MODIFICATION,
                recommended_action=ResolutionAction.MODIFY,
                semantic_similarity=semantic_sim,
                nli_label=best_nli[0],
                nli_score=best_nli[1],
                nli_probs=combined_probs,
                context_overlap=ctx_overlap,
                rationale="Incoming statement refines or extends existing memory constraint.",
            )

        # 5. Software version or explicit temporal state update
        if same_polarity and (
            (incoming_fact.has_update_cue and (versions_differ or values_differ or same_attr))
            or (same_attr and versions_differ)
        ):
            action = (
                ResolutionAction.REJECT
                if incoming_reliability + 0.15 < target_memory.confidence
                else ResolutionAction.REPLACE
            )
            return CandidateAssessment(
                target_memory=target_memory,
                relation=ConflictRelation.TEMPORAL_UPDATE,
                recommended_action=action,
                semantic_similarity=semantic_sim,
                nli_label=best_nli[0],
                nli_score=best_nli[1],
                nli_probs=combined_probs,
                context_overlap=ctx_overlap,
                rationale=(
                    f"State/version update detected ({target_obj} -> "
                    f"{incoming_fact.object_value}); NLI contradiction={contra_prob:.2f}."
                ),
            )

        # 6. Negation flip or high-confidence NLI contradiction
        polarity_flip_conflict = (
            not same_polarity
            and semantic_sim >= 0.60
            and (same_attr or (incoming_fact.subject and incoming_fact.subject == target_subj))
        )
        single_value_conflict = (
            same_attr
            and values_differ
            and target_attr in {"is", "runtime_version", "uses"}
            and semantic_sim >= 0.65
        )
        if (
            contra_prob >= NLI_CONTRADICTION_THRESHOLD
            or polarity_flip_conflict
            or single_value_conflict
        ):
            if incoming_reliability + 0.15 < target_memory.confidence:
                action = ResolutionAction.REJECT
            elif parse_timestamp(incoming_fact.valid_from) > parse_timestamp(
                target_memory.valid_from
            ):
                action = ResolutionAction.REPLACE
            else:
                action = ResolutionAction.CONTEST
            return CandidateAssessment(
                target_memory=target_memory,
                relation=ConflictRelation.CONTRADICTION,
                recommended_action=action,
                semantic_similarity=semantic_sim,
                nli_label="contradiction",
                nli_score=contra_prob,
                nli_probs=combined_probs,
                context_overlap=ctx_overlap,
                rationale=(
                    f"Contradiction detected (NLI={contra_prob:.2f}, "
                    f"polarity_flip={polarity_flip_conflict}, slot_conflict={single_value_conflict})."
                ),
            )

        # 7. Entailment without exact duplicate (corroboration/related)
        if max_entail >= NLI_ENTAILMENT_THRESHOLD and semantic_sim >= 0.68:
            return CandidateAssessment(
                target_memory=target_memory,
                relation=ConflictRelation.ENTAILMENT,
                recommended_action=ResolutionAction.REINFORCE,
                semantic_similarity=semantic_sim,
                nli_label="entailment",
                nli_score=max_entail,
                nli_probs=combined_probs,
                context_overlap=ctx_overlap,
                rationale="Incoming statement is entailed by existing memory.",
            )

        return CandidateAssessment(
            target_memory=target_memory,
            relation=ConflictRelation.UNRELATED,
            recommended_action=ResolutionAction.CREATE,
            semantic_similarity=semantic_sim,
            nli_label=best_nli[0],
            nli_score=best_nli[1],
            nli_probs=combined_probs,
            context_overlap=ctx_overlap,
            rationale="No conflict or semantic equivalence above threshold.",
        )
