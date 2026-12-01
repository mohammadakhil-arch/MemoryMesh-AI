"""Central configuration constants for MemoryMesh."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_DB_PATH = DATA_DIR / "memorymesh.db"

# Lightweight CPU-compatible open-source model identifiers (used starting Day 2)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-xsmall"

# Retrieval and conflict detection thresholds
CANDIDATE_TOP_K = 8
MIN_CANDIDATE_SIMILARITY = 0.45
DUPLICATE_SIMILARITY_THRESHOLD = 0.88
NLI_CONTRADICTION_THRESHOLD = 0.65
NLI_ENTAILMENT_THRESHOLD = 0.65

# Default source reliability scores by source_type
DEFAULT_SOURCE_RELIABILITY: dict[str, float] = {
    "system_log": 0.95,
    "admin": 0.90,
    "sensor": 0.85,
    "user": 0.70,
    "unverified_chat": 0.30,
}
