"""NetworkX knowledge graph synchronized with SQLiteMemoryStore."""

from collections import Counter, deque
from datetime import datetime
import networkx as nx

from memorymesh.core.confidence import stale_dependency_confidence
from memorymesh.models import EdgeType, MemoryEdge, MemoryRecord, parse_timestamp
from memorymesh.storage.sqlite_store import SQLiteMemoryStore

DEPENDENCY_EDGE_TYPES = {EdgeType.DEPENDS_ON.value, EdgeType.DERIVED_FROM.value}
LINEAGE_EDGE_TYPES = {EdgeType.SUPERSEDES.value, EdgeType.MODIFIES.value}


class MemoryGraphStore:
    """In-memory NetworkX MultiDiGraph mirror of persisted MemoryMesh nodes and edges."""

    def __init__(self) -> None:
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()

    def clear(self) -> None:
        self.graph.clear()

    def rebuild_from_store(self, store: SQLiteMemoryStore) -> None:
        """Load all memories (including rejected for auditability) and edges from SQLite."""
        self.clear()
        for mem in store.list_memories(include_rejected=True):
            self.add_or_update_node(mem)
        for edge in store.list_edges():
            self.add_edge(edge)

    def add_or_update_node(self, memory: MemoryRecord) -> None:
        self.graph.add_node(
            memory.memory_id,
            canonical_text=memory.canonical_text,
            subject=memory.subject,
            attribute=memory.attribute,
            object_value=memory.object_value,
            status=memory.status.value,
            confidence=memory.confidence,
            valid_from=memory.valid_from,
            valid_to=memory.valid_to,
            superseded_by=memory.superseded_by,
            context_scope=memory.context_scope,
            source_id=memory.source_id,
            is_dependent_stale=memory.is_dependent_stale,
        )

    def remove_node(self, memory_id: str) -> None:
        if memory_id in self.graph:
            self.graph.remove_node(memory_id)

    def add_edge(self, edge: MemoryEdge) -> None:
        self.graph.add_edge(
            edge.from_memory_id,
            edge.to_memory_id,
            key=edge.edge_id,
            edge_id=edge.edge_id,
            edge_type=edge.edge_type.value,
            weight=edge.weight,
            rationale=edge.rationale,
            created_at=edge.created_at,
        )

    def get_dependents(self, memory_id: str, recursive: bool = True) -> list[str]:
        """Return memory IDs that depend on `memory_id` via DEPENDS_ON or DERIVED_FROM."""
        if memory_id not in self.graph:
            return []

        visited: set[str] = {memory_id}
        dependents: list[str] = []
        queue: deque[str] = deque([memory_id])

        while queue:
            current = queue.popleft()
            for u, _, _, data in self.graph.in_edges(current, keys=True, data=True):
                if data.get("edge_type") in DEPENDENCY_EDGE_TYPES and u not in visited:
                    visited.add(u)
                    dependents.append(u)
                    if recursive:
                        queue.append(u)
        return dependents

    def stale_dependents_at(self, cutoff: datetime) -> set[str]:
        """Find dependents of successors that have taken effect by the cutoff."""
        stale: set[str] = set()
        for memory_id, attrs in self.graph.nodes(data=True):
            end = attrs.get("valid_to")
            if attrs.get("superseded_by") and end and parse_timestamp(end) <= cutoff:
                stale.update(self.get_dependents(memory_id))
        return stale

    @staticmethod
    def project_staleness(memory: MemoryRecord, stale_ids: set[str]) -> MemoryRecord:
        if memory.is_dependent_stale or memory.memory_id not in stale_ids:
            return memory
        confidence, _ = stale_dependency_confidence(memory.confidence)
        return memory.model_copy(update={"is_dependent_stale": True, "confidence": confidence})

    def get_lineage(self, memory_id: str) -> list[str]:
        """Return connected memory IDs along SUPERSEDES and MODIFIES edges."""
        if memory_id not in self.graph:
            return []

        visited: set[str] = {memory_id}
        queue: deque[str] = deque([memory_id])
        lineage: list[str] = [memory_id]

        while queue:
            current = queue.popleft()
            neighbors = list(self.graph.out_edges(current, keys=True, data=True)) + list(
                self.graph.in_edges(current, keys=True, data=True)
            )
            for u, v, _, data in neighbors:
                if data.get("edge_type") not in LINEAGE_EDGE_TYPES:
                    continue
                other = v if u == current else u
                if other not in visited:
                    visited.add(other)
                    lineage.append(other)
                    queue.append(other)
        return lineage

    def get_contradictions(self, memory_id: str) -> list[str]:
        """Return memory IDs linked by a CONTRADICTS edge in either direction."""
        if memory_id not in self.graph:
            return []

        conflicts: set[str] = set()
        for _, v, _, data in self.graph.out_edges(memory_id, keys=True, data=True):
            if data.get("edge_type") == EdgeType.CONTRADICTS.value:
                conflicts.add(v)
        for u, _, _, data in self.graph.in_edges(memory_id, keys=True, data=True):
            if data.get("edge_type") == EdgeType.CONTRADICTS.value:
                conflicts.add(u)
        return sorted(conflicts)

    def summary_stats(self) -> dict[str, object]:
        status_counts = Counter(
            attrs.get("status", "UNKNOWN") for _, attrs in self.graph.nodes(data=True)
        )
        edge_counts = Counter(
            attrs.get("edge_type", "UNKNOWN")
            for _, _, _, attrs in self.graph.edges(keys=True, data=True)
        )
        return {
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
            "status_counts": dict(status_counts),
            "edge_counts": dict(edge_counts),
        }
