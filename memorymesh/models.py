"""Core domain schemas and enums for MemoryMesh."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
import uuid

import numpy as np
from pydantic import BaseModel, Field, field_validator


def utc_now_iso() -> str:
    """Return current UTC timestamp as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def parse_timestamp(value: str) -> datetime:
    """Parse an ISO-8601 timestamp, interpreting naive values as UTC."""
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def new_id(prefix: str) -> str:
    """Generate a short prefixed unique identifier."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def encode_embedding(vector: list[float] | np.ndarray) -> bytes:
    """Serialize a float32 embedding vector into compact bytes for SQLite BLOB storage."""
    arr = np.asarray(vector, dtype=np.float32)
    return arr.tobytes()


def decode_embedding(blob: bytes) -> np.ndarray:
    """Deserialize float32 embedding bytes back into a 1D numpy array."""
    if not blob:
        return np.array([], dtype=np.float32)
    return np.frombuffer(blob, dtype=np.float32)


class SourceType(str, Enum):
    SYSTEM_LOG = "system_log"
    ADMIN = "admin"
    SENSOR = "sensor"
    USER = "user"
    UNVERIFIED_CHAT = "unverified_chat"


class MemoryStatus(str, Enum):
    ACTIVE = "ACTIVE"
    HISTORICAL = "HISTORICAL"
    MODIFIED = "MODIFIED"
    REJECTED = "REJECTED"
    CONTESTED = "CONTESTED"


class EdgeType(str, Enum):
    SUPERSEDES = "SUPERSEDES"
    MODIFIES = "MODIFIES"
    CONTRADICTS = "CONTRADICTS"
    COEXISTS_WITH = "COEXISTS_WITH"
    DEPENDS_ON = "DEPENDS_ON"
    REINFORCES = "REINFORCES"
    DERIVED_FROM = "DERIVED_FROM"


class ResolutionAction(str, Enum):
    CREATE = "CREATE"
    REPLACE = "REPLACE"
    MODIFY = "MODIFY"
    COEXIST = "COEXIST"
    REJECT = "REJECT"
    REINFORCE = "REINFORCE"
    CONTEST = "CONTEST"


class ProvenanceStance(str, Enum):
    ASSERTS = "ASSERTS"
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    UPDATES = "UPDATES"


class SourceRecord(BaseModel):
    source_id: str = Field(default_factory=lambda: new_id("src"))
    name: str
    source_type: SourceType = SourceType.USER
    base_reliability: float = Field(default=0.70, ge=0.0, le=1.0)
    created_at: str = Field(default_factory=utc_now_iso)


class MemoryRecord(BaseModel):
    memory_id: str = Field(default_factory=lambda: new_id("mem"))
    raw_text: str
    canonical_text: str
    subject: Optional[str] = None
    attribute: Optional[str] = None
    object_value: Optional[str] = None
    embedding: bytes = b""
    context_scope: dict[str, Any] = Field(default_factory=dict)
    status: MemoryStatus = MemoryStatus.ACTIVE
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    valid_from: str = Field(default_factory=utc_now_iso)
    valid_to: Optional[str] = None
    ingested_at: str = Field(default_factory=utc_now_iso)
    source_id: str
    superseded_by: Optional[str] = None
    is_dependent_stale: bool = False

    @field_validator("raw_text", "canonical_text")
    @classmethod
    def non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Memory text must not be empty.")
        return cleaned


class MemoryEdge(BaseModel):
    edge_id: str = Field(default_factory=lambda: new_id("edge"))
    from_memory_id: str
    to_memory_id: str
    edge_type: EdgeType
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)


class ProvenanceEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: new_id("prov"))
    memory_id: str
    source_id: str
    stance: ProvenanceStance = ProvenanceStance.ASSERTS
    source_confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    observed_at: str = Field(default_factory=utc_now_iso)


class DecisionAuditRecord(BaseModel):
    audit_id: str = Field(default_factory=lambda: new_id("aud"))
    incoming_text: str
    incoming_source: str
    target_memory_id: Optional[str] = None
    resulting_mem_id: Optional[str] = None
    action: ResolutionAction
    nli_label: Optional[str] = None
    nli_score: Optional[float] = None
    semantic_sim: Optional[float] = None
    context_overlap: Optional[float] = None
    confidence_before: Optional[float] = None
    confidence_after: Optional[float] = None
    reason_summary: str
    created_at: str = Field(default_factory=utc_now_iso)
