"""SQLite persistence engine for MemoryMesh."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Iterator, Optional

from memorymesh.config import DEFAULT_DB_PATH
from memorymesh.core.confidence import reinforce_confidence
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
    parse_timestamp,
)


def _validate_interval(start: str, end: Optional[str]) -> None:
    start_time = parse_timestamp(start)
    if end is not None and parse_timestamp(end) < start_time:
        raise ValueError("valid_to must be on or after valid_from.")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sources (
    source_id        TEXT PRIMARY KEY,
    name             TEXT NOT NULL UNIQUE,
    source_type      TEXT NOT NULL,
    base_reliability REAL NOT NULL CHECK (base_reliability BETWEEN 0.0 AND 1.0),
    created_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    memory_id           TEXT PRIMARY KEY,
    raw_text            TEXT NOT NULL,
    canonical_text      TEXT NOT NULL,
    subject             TEXT,
    attribute           TEXT,
    object_value        TEXT,
    embedding           BLOB NOT NULL,
    context_scope       TEXT NOT NULL,
    status              TEXT NOT NULL,
    confidence          REAL NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    valid_from          TEXT NOT NULL,
    valid_to            TEXT,
    ingested_at         TEXT NOT NULL,
    source_id           TEXT NOT NULL REFERENCES sources(source_id),
    superseded_by       TEXT REFERENCES memories(memory_id),
    is_dependent_stale  INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS memory_edges (
    edge_id         TEXT PRIMARY KEY,
    from_memory_id  TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
    to_memory_id    TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
    edge_type       TEXT NOT NULL,
    weight          REAL NOT NULL DEFAULT 1.0,
    rationale       TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_provenance_events (
    event_id          TEXT PRIMARY KEY,
    memory_id         TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
    source_id         TEXT NOT NULL REFERENCES sources(source_id),
    stance            TEXT NOT NULL,
    source_confidence REAL NOT NULL CHECK (source_confidence BETWEEN 0.0 AND 1.0),
    observed_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS decision_audit_log (
    audit_id          TEXT PRIMARY KEY,
    incoming_text     TEXT NOT NULL,
    incoming_source   TEXT NOT NULL,
    target_memory_id  TEXT REFERENCES memories(memory_id) ON DELETE SET NULL,
    resulting_mem_id  TEXT REFERENCES memories(memory_id) ON DELETE SET NULL,
    action            TEXT NOT NULL,
    nli_label         TEXT,
    nli_score         REAL,
    semantic_sim      REAL,
    context_overlap   REAL,
    confidence_before REAL,
    confidence_after  REAL,
    reason_summary    TEXT NOT NULL,
    created_at        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status);
CREATE INDEX IF NOT EXISTS idx_memories_subject_attr ON memories(subject, attribute);
CREATE INDEX IF NOT EXISTS idx_memories_valid_window ON memories(valid_from, valid_to);
CREATE INDEX IF NOT EXISTS idx_edges_from_to ON memory_edges(from_memory_id, to_memory_id);
CREATE INDEX IF NOT EXISTS idx_prov_memory ON memory_provenance_events(memory_id);
"""


class SQLiteMemoryStore:
    """Thread-safe per-operation SQLite storage for memories, provenance, edges, and audits."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create tables and indexes if they do not exist."""
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    # ------------------------------------------------------------------
    # Source Provenance Registry CRUD
    # ------------------------------------------------------------------
    def upsert_source(self, source: SourceRecord) -> SourceRecord:
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM sources WHERE name = ?", (source.name,)
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE sources
                    SET source_type = ?, base_reliability = ?
                    WHERE source_id = ?
                    """,
                    (
                        source.source_type.value,
                        source.base_reliability,
                        existing["source_id"],
                    ),
                )
                return SourceRecord(
                    source_id=existing["source_id"],
                    name=existing["name"],
                    source_type=source.source_type,
                    base_reliability=source.base_reliability,
                    created_at=existing["created_at"],
                )

            conn.execute(
                """
                INSERT INTO sources (source_id, name, source_type, base_reliability, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    source.source_id,
                    source.name,
                    source.source_type.value,
                    source.base_reliability,
                    source.created_at,
                ),
            )
            return source

    def get_source(self, source_id: str) -> Optional[SourceRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sources WHERE source_id = ?", (source_id,)
            ).fetchone()
        return self._row_to_source(row) if row else None

    def get_source_by_name(self, name: str) -> Optional[SourceRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sources WHERE name = ?", (name,)
            ).fetchone()
        return self._row_to_source(row) if row else None

    def list_sources(self) -> list[SourceRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sources ORDER BY base_reliability DESC, name ASC"
            ).fetchall()
        return [self._row_to_source(r) for r in rows]

    # ------------------------------------------------------------------
    # Memory Node CRUD + Temporal Filtering
    # ------------------------------------------------------------------
    def create_memory(
        self,
        memory: MemoryRecord,
        record_initial_provenance: bool = True,
        *,
        lineage_edge: Optional[MemoryEdge] = None,
    ) -> MemoryRecord:
        _validate_interval(memory.valid_from, memory.valid_to)
        with self._connect() as conn:
            if lineage_edge is not None:
                conn.execute("BEGIN IMMEDIATE")
                prior = conn.execute(
                    "SELECT 1 FROM memories WHERE superseded_by = ?", (memory.superseded_by,)
                ).fetchone()
                if prior is not None:
                    raise ValueError("Historical lineage changed. Reanalyze the claim and retry.")
            conn.execute(
                """
                INSERT INTO memories (
                    memory_id, raw_text, canonical_text, subject, attribute, object_value,
                    embedding, context_scope, status, confidence, valid_from, valid_to,
                    ingested_at, source_id, superseded_by, is_dependent_stale
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory.memory_id,
                    memory.raw_text,
                    memory.canonical_text,
                    memory.subject,
                    memory.attribute,
                    memory.object_value,
                    sqlite3.Binary(memory.embedding),
                    json.dumps(memory.context_scope, sort_keys=True),
                    memory.status.value,
                    memory.confidence,
                    memory.valid_from,
                    memory.valid_to,
                    memory.ingested_at,
                    memory.source_id,
                    memory.superseded_by,
                    int(memory.is_dependent_stale),
                ),
            )
            if record_initial_provenance:
                event = ProvenanceEvent(
                    memory_id=memory.memory_id,
                    source_id=memory.source_id,
                    stance=ProvenanceStance.ASSERTS,
                    source_confidence=memory.confidence,
                    observed_at=memory.valid_from,
                )
                self._insert_provenance_event(conn, event)
            if lineage_edge is not None:
                self._insert_edge(conn, lineage_edge)
        return memory

    def get_memory(self, memory_id: str) -> Optional[MemoryRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        return self._row_to_memory(row) if row else None

    def update_memory(
        self,
        memory_id: str,
        *,
        canonical_text: Optional[str] = None,
        object_value: Optional[str] = None,
        context_scope: Optional[dict] = None,
        status: Optional[MemoryStatus] = None,
        confidence: Optional[float] = None,
        valid_to: Optional[str] = None,
        superseded_by: Optional[str] = None,
        is_dependent_stale: Optional[bool] = None,
    ) -> Optional[MemoryRecord]:
        updates: list[str] = []
        params: list[object] = []

        field_map = {
            "canonical_text": canonical_text,
            "object_value": object_value,
            "context_scope": (
                json.dumps(context_scope, sort_keys=True)
                if context_scope is not None
                else None
            ),
            "status": status.value if status is not None else None,
            "confidence": confidence,
            "valid_to": valid_to,
            "superseded_by": superseded_by,
            "is_dependent_stale": (
                int(is_dependent_stale) if is_dependent_stale is not None else None
            ),
        }
        for col, val in field_map.items():
            if val is not None:
                updates.append(f"{col} = ?")
                params.append(val)

        if not updates:
            return self.get_memory(memory_id)

        params.append(memory_id)
        with self._connect() as conn:
            if valid_to is not None:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT valid_from FROM memories WHERE memory_id = ?", (memory_id,)
                ).fetchone()
                if row is not None:
                    _validate_interval(row["valid_from"], valid_to)
            cursor = conn.execute(
                f"UPDATE memories SET {', '.join(updates)} WHERE memory_id = ?",
                params,
            )
            if cursor.rowcount == 0:
                return None
        return self.get_memory(memory_id)

    def delete_memory(self, memory_id: str) -> bool:
        with self._connect() as conn:
            conn.execute(
                "UPDATE memories SET superseded_by = NULL WHERE superseded_by = ?",
                (memory_id,),
            )
            cursor = conn.execute(
                "DELETE FROM memories WHERE memory_id = ?", (memory_id,)
            )
            return cursor.rowcount > 0

    def list_memories(
        self,
        *,
        status: Optional[MemoryStatus] = None,
        subject: Optional[str] = None,
        attribute: Optional[str] = None,
        source_id: Optional[str] = None,
        as_of: Optional[str] = None,
        include_rejected: bool = False,
    ) -> list[MemoryRecord]:
        clauses: list[str] = []
        params: list[object] = []

        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        elif not include_rejected:
            clauses.append("status != ?")
            params.append(MemoryStatus.REJECTED.value)

        if subject is not None:
            clauses.append("LOWER(subject) = LOWER(?)")
            params.append(subject)
        if attribute is not None:
            clauses.append("LOWER(attribute) = LOWER(?)")
            params.append(attribute)
        if source_id is not None:
            clauses.append("source_id = ?")
            params.append(source_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM memories {where_sql} ORDER BY valid_from DESC, ingested_at DESC",
                params,
            ).fetchall()
        if as_of is not None:
            timestamp = parse_timestamp(as_of)
            rows = [
                row for row in rows
                if parse_timestamp(row["valid_from"]) <= timestamp
                and (row["valid_to"] is None or timestamp < parse_timestamp(row["valid_to"]))
            ]
        return [self._row_to_memory(r) for r in rows]

    # ------------------------------------------------------------------
    # Knowledge Graph Edges CRUD
    # ------------------------------------------------------------------
    def add_edge(self, edge: MemoryEdge) -> MemoryEdge:
        with self._connect() as conn:
            self._insert_edge(conn, edge)
        return edge

    @staticmethod
    def _insert_edge(conn: sqlite3.Connection, edge: MemoryEdge) -> None:
        conn.execute(
            """
            INSERT INTO memory_edges (
                edge_id, from_memory_id, to_memory_id, edge_type, weight, rationale, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                edge.edge_id,
                edge.from_memory_id,
                edge.to_memory_id,
                edge.edge_type.value,
                edge.weight,
                edge.rationale,
                edge.created_at,
            ),
        )

    def list_edges(
        self,
        *,
        memory_id: Optional[str] = None,
        edge_type: Optional[EdgeType] = None,
    ) -> list[MemoryEdge]:
        clauses: list[str] = []
        params: list[object] = []
        if memory_id is not None:
            clauses.append("(from_memory_id = ? OR to_memory_id = ?)")
            params.extend([memory_id, memory_id])
        if edge_type is not None:
            clauses.append("edge_type = ?")
            params.append(edge_type.value)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM memory_edges {where_sql} ORDER BY created_at ASC",
                params,
            ).fetchall()
        return [self._row_to_edge(r) for r in rows]

    def delete_edge(self, edge_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM memory_edges WHERE edge_id = ?", (edge_id,)
            )
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Provenance Attestations & Explainable Audit Log
    # ------------------------------------------------------------------
    def add_provenance_event(self, event: ProvenanceEvent) -> ProvenanceEvent:
        with self._connect() as conn:
            self._insert_provenance_event(conn, event)
        return event

    def record_support(self, event: ProvenanceEvent) -> tuple[MemoryRecord, str]:
        """Record the attestation and boost confidence once per supporting source."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (event.memory_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Memory '{event.memory_id}' not found.")
            memory = self._row_to_memory(row)
            prior_support = conn.execute(
                """
                SELECT 1 FROM memory_provenance_events
                WHERE memory_id = ? AND source_id = ?
                AND stance IN ('ASSERTS', 'SUPPORTS', 'UPDATES')
                LIMIT 1
                """,
                (event.memory_id, event.source_id),
            ).fetchone()
            reason = "Source already supports this memory; confidence is unchanged."
            if event.source_id != memory.source_id and prior_support is None:
                memory.confidence, reason = reinforce_confidence(
                    memory.confidence, event.source_confidence
                )
                conn.execute(
                    "UPDATE memories SET confidence = ? WHERE memory_id = ?",
                    (memory.confidence, memory.memory_id),
                )
            self._insert_provenance_event(conn, event)
        return memory, reason

    @staticmethod
    def _insert_provenance_event(conn: sqlite3.Connection, event: ProvenanceEvent) -> None:
        conn.execute(
            """
            INSERT INTO memory_provenance_events (
                event_id, memory_id, source_id, stance, source_confidence, observed_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.memory_id,
                event.source_id,
                event.stance.value,
                event.source_confidence,
                event.observed_at,
            ),
        )

    def get_provenance_events(self, memory_id: str) -> list[ProvenanceEvent]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM memory_provenance_events
                WHERE memory_id = ?
                ORDER BY observed_at ASC
                """,
                (memory_id,),
            ).fetchall()
        return [
            ProvenanceEvent(
                event_id=r["event_id"],
                memory_id=r["memory_id"],
                source_id=r["source_id"],
                stance=ProvenanceStance(r["stance"]),
                source_confidence=r["source_confidence"],
                observed_at=r["observed_at"],
            )
            for r in rows
        ]

    def add_audit_log(self, audit: DecisionAuditRecord) -> DecisionAuditRecord:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO decision_audit_log (
                    audit_id, incoming_text, incoming_source, target_memory_id,
                    resulting_mem_id, action, nli_label, nli_score, semantic_sim,
                    context_overlap, confidence_before, confidence_after,
                    reason_summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit.audit_id,
                    audit.incoming_text,
                    audit.incoming_source,
                    audit.target_memory_id,
                    audit.resulting_mem_id,
                    audit.action.value,
                    audit.nli_label,
                    audit.nli_score,
                    audit.semantic_sim,
                    audit.context_overlap,
                    audit.confidence_before,
                    audit.confidence_after,
                    audit.reason_summary,
                    audit.created_at,
                ),
            )
        return audit

    def list_audit_logs(self, limit: int = 100) -> list[DecisionAuditRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM decision_audit_log ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            DecisionAuditRecord(
                audit_id=r["audit_id"],
                incoming_text=r["incoming_text"],
                incoming_source=r["incoming_source"],
                target_memory_id=r["target_memory_id"],
                resulting_mem_id=r["resulting_mem_id"],
                action=ResolutionAction(r["action"]),
                nli_label=r["nli_label"],
                nli_score=r["nli_score"],
                semantic_sim=r["semantic_sim"],
                context_overlap=r["context_overlap"],
                confidence_before=r["confidence_before"],
                confidence_after=r["confidence_after"],
                reason_summary=r["reason_summary"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Atomic Supersede Helper
    # ------------------------------------------------------------------
    def supersede_memory(
        self,
        old_memory_id: str,
        new_memory: MemoryRecord,
        rationale: str,
        *,
        is_modification: bool = False,
    ) -> MemoryEdge:
        """Create a successor, close the target interval, and record lineage atomically."""
        _validate_interval(new_memory.valid_from, new_memory.valid_to)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            old_row = conn.execute(
                "SELECT valid_from, superseded_by FROM memories WHERE memory_id = ?",
                (old_memory_id,),
            ).fetchone()
            if not old_row:
                raise KeyError(f"Memory '{old_memory_id}' not found.")
            if old_row["superseded_by"] is not None:
                raise ValueError("The target already has a successor. Reanalyze the claim and retry.")
            _validate_interval(old_row["valid_from"], new_memory.valid_from)

            conn.execute(
                """
                INSERT INTO memories (
                    memory_id, raw_text, canonical_text, subject, attribute, object_value,
                    embedding, context_scope, status, confidence, valid_from, valid_to,
                    ingested_at, source_id, superseded_by, is_dependent_stale
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_memory.memory_id,
                    new_memory.raw_text,
                    new_memory.canonical_text,
                    new_memory.subject,
                    new_memory.attribute,
                    new_memory.object_value,
                    sqlite3.Binary(new_memory.embedding),
                    json.dumps(new_memory.context_scope, sort_keys=True),
                    new_memory.status.value,
                    new_memory.confidence,
                    new_memory.valid_from,
                    new_memory.valid_to,
                    new_memory.ingested_at,
                    new_memory.source_id,
                    new_memory.superseded_by,
                    int(new_memory.is_dependent_stale),
                ),
            )
            conn.execute(
                """
                UPDATE memories
                SET status = ?, valid_to = ?, superseded_by = ?
                WHERE memory_id = ?
                """,
                (
                    (MemoryStatus.MODIFIED if is_modification else MemoryStatus.HISTORICAL).value,
                    new_memory.valid_from,
                    new_memory.memory_id,
                    old_memory_id,
                ),
            )
            edge = MemoryEdge(
                from_memory_id=new_memory.memory_id,
                to_memory_id=old_memory_id,
                edge_type=EdgeType.MODIFIES if is_modification else EdgeType.SUPERSEDES,
                rationale=rationale,
            )
            conn.execute(
                """
                INSERT INTO memory_edges (
                    edge_id, from_memory_id, to_memory_id, edge_type, weight, rationale, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    edge.edge_id,
                    edge.from_memory_id,
                    edge.to_memory_id,
                    edge.edge_type.value,
                    edge.weight,
                    edge.rationale,
                    edge.created_at,
                ),
            )
            prov = ProvenanceEvent(
                memory_id=new_memory.memory_id,
                source_id=new_memory.source_id,
                stance=ProvenanceStance.UPDATES,
                source_confidence=new_memory.confidence,
                observed_at=new_memory.valid_from,
            )
            self._insert_provenance_event(conn, prov)
        return edge

    # ------------------------------------------------------------------
    # Row Mappers
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_source(row: sqlite3.Row) -> SourceRecord:
        return SourceRecord(
            source_id=row["source_id"],
            name=row["name"],
            source_type=SourceType(row["source_type"]),
            base_reliability=row["base_reliability"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            memory_id=row["memory_id"],
            raw_text=row["raw_text"],
            canonical_text=row["canonical_text"],
            subject=row["subject"],
            attribute=row["attribute"],
            object_value=row["object_value"],
            embedding=bytes(row["embedding"]) if row["embedding"] is not None else b"",
            context_scope=json.loads(row["context_scope"]),
            status=MemoryStatus(row["status"]),
            confidence=row["confidence"],
            valid_from=row["valid_from"],
            valid_to=row["valid_to"],
            ingested_at=row["ingested_at"],
            source_id=row["source_id"],
            superseded_by=row["superseded_by"],
            is_dependent_stale=bool(row["is_dependent_stale"]),
        )

    @staticmethod
    def _row_to_edge(row: sqlite3.Row) -> MemoryEdge:
        return MemoryEdge(
            edge_id=row["edge_id"],
            from_memory_id=row["from_memory_id"],
            to_memory_id=row["to_memory_id"],
            edge_type=EdgeType(row["edge_type"]),
            weight=row["weight"],
            rationale=row["rationale"],
            created_at=row["created_at"],
        )
