"""Explainable confidence scoring for MemoryMesh."""

from dataclasses import dataclass

from memorymesh.models import MemoryRecord, ProvenanceEvent, ProvenanceStance


@dataclass(frozen=True)
class ConfidenceBreakdown:
    score: float
    base_reliability: float
    corroboration_count: int
    contradiction_count: int
    is_contested: bool
    is_dependent_stale: bool
    explanation: str


def clamp_confidence(value: float) -> float:
    """Keep confidence strictly bounded inside [0.05, 0.99]."""
    return round(max(0.05, min(0.99, float(value))), 4)


def initial_confidence(source_reliability: float) -> float:
    """Compute initial memory confidence directly from source reliability."""
    return clamp_confidence(source_reliability)


def reinforce_confidence(
    current_confidence: float, new_source_reliability: float
) -> tuple[float, str]:
    """Boost confidence using damped noisy-OR corroboration."""
    updated = clamp_confidence(
        1.0 - (1.0 - current_confidence) * (1.0 - 0.5 * new_source_reliability)
    )
    reason = (
        f"Corroborated by source (trust={new_source_reliability:.2f}): "
        f"confidence {current_confidence:.2f} -> {updated:.2f}."
    )
    return updated, reason


def contest_confidence(
    current_confidence: float, challenger_reliability: float
) -> tuple[float, str]:
    """Reduce confidence when an equally credible or conflicting claim contests it."""
    penalty = 0.35 * challenger_reliability
    updated = clamp_confidence(current_confidence * (1.0 - penalty))
    reason = (
        f"Contested by conflicting claim (trust={challenger_reliability:.2f}): "
        f"confidence {current_confidence:.2f} -> {updated:.2f}."
    )
    return updated, reason


def stale_dependency_confidence(
    current_confidence: float, penalty: float = 0.25
) -> tuple[float, str]:
    """Degrade confidence when an upstream dependency is superseded or modified."""
    updated = clamp_confidence(current_confidence * (1.0 - penalty))
    reason = (
        f"Upstream dependency changed: confidence degraded "
        f"{current_confidence:.2f} -> {updated:.2f}."
    )
    return updated, reason


def explain_confidence(
    memory: MemoryRecord,
    provenance_events: list[ProvenanceEvent],
    base_reliability: float,
) -> ConfidenceBreakdown:
    """Build an explainable confidence breakdown for UI and audit inspection."""
    supporting_sources = {memory.source_id}
    supporting_sources.update(
        event.source_id for event in provenance_events
        if event.stance in {ProvenanceStance.ASSERTS, ProvenanceStance.SUPPORTS, ProvenanceStance.UPDATES}
    )
    supports = len(supporting_sources)
    contradictions = sum(
        1 for e in provenance_events if e.stance == ProvenanceStance.CONTRADICTS
    )
    is_contested = memory.status.value == "CONTESTED"
    parts = [f"base_trust={base_reliability:.2f}", f"supporting_sources={supports}"]
    if contradictions:
        parts.append(f"contradicting_events={contradictions}")
    if is_contested:
        parts.append("status=CONTESTED")
    if memory.is_dependent_stale:
        parts.append("stale_dependency_penalty")

    return ConfidenceBreakdown(
        score=memory.confidence,
        base_reliability=base_reliability,
        corroboration_count=supports,
        contradiction_count=contradictions,
        is_contested=is_contested,
        is_dependent_stale=memory.is_dependent_stale,
        explanation="; ".join(parts),
    )
