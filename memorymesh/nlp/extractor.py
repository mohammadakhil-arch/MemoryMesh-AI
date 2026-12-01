"""Deterministic fact, version, negation, context, and temporal extractor."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from typing import Any, Optional

import dateparser

from memorymesh.models import utc_now_iso

# Verbs/phrases that indicate state replacement or migration rather than mere addition
UPDATE_CUES = (
    "migrated to",
    "upgraded to",
    "updated to",
    "switched to",
    "moved to",
    "changed to",
    "replaced with",
    "now uses",
    "now runs",
    "now is",
    "no longer uses",
    "deprecated",
)

# Phrases that indicate partial refinement / modification of an existing fact
MODIFICATION_CUES = (
    "with burst",
    "also supports",
    "also uses",
    "also allows",
    "additionally",
    "plus",
    "except",
    "increased to",
    "decreased to",
    "expanded to",
    "capped at",
    "extended with",
)

NEGATION_PATTERNS = re.compile(
    r"\b(?:not|never|no longer|doesn't|don't|isn't|aren't|wasn't|weren't|cannot|can't|won't|disabled|removed|stopped using)\b",
    re.IGNORECASE,
)

VERSION_PATTERN = re.compile(r"\bv?(\d+(?:\.\d+)+)\b", re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?)\b")

# Common inline context phrases -> normalized context_scope keys
CONTEXT_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\bon\s+mobile\b", re.I), "device", "mobile"),
    (re.compile(r"\bon\s+desktop\b", re.I), "device", "desktop"),
    (re.compile(r"\bon\s+web\b", re.I), "platform", "web"),
    (re.compile(r"\bin\s+(?:production|prod)\b", re.I), "env", "prod"),
    (re.compile(r"\bin\s+staging\b", re.I), "env", "staging"),
    (re.compile(r"\bin\s+(?:development|dev)\b", re.I), "env", "dev"),
    (re.compile(r"\bat\s+work\b", re.I), "domain", "work"),
    (re.compile(r"\bat\s+home\b", re.I), "domain", "personal"),
    (re.compile(r"\bfor\s+admins?\b", re.I), "role", "admin"),
    (re.compile(r"\bfor\s+(?:regular\s+)?users?\b", re.I), "role", "user"),
]

# Temporal preamble or suffix cues
TEMPORAL_PHRASE_PATTERN = re.compile(
    r"\b(?:as of|since|from|effective|starting|on)\s+([A-Za-z0-9,\-/:\s]{4,30}?)(?=$|[.;,])",
    re.IGNORECASE,
)

# Subject-predicate-object patterns ordered from specific to general
SPO_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"^(?P<subj>.+?)\s+(?:migrated|upgraded|updated|switched|moved|changed)\s+(?:from\s+.+?\s+)?to\s+(?P<obj>.+)$",
            re.I,
        ),
        "uses",
    ),
    (
        re.compile(
            r"^(?P<subj>.+?)\s+(?:no longer|does not|doesn't|stopped)\s+(?:use|uses|using|run|runs|support|supports)\s+(?P<obj>.+)$",
            re.I,
        ),
        "uses",
    ),
    (
        re.compile(
            r"^(?P<subj>.+?)\s+(?:now\s+)?(?P<pred>uses|runs|requires|prefers|supports|has|contains|targets|enforces)\s+(?P<obj>.+)$",
            re.I,
        ),
        "",
    ),
    (
        re.compile(
            r"^(?P<subj>.+?)\s+(?:is|are|was|were)\s+(?:not\s+)?(?:set\s+to\s+|configured\s+(?:to|as)\s+)?(?P<obj>.+)$",
            re.I,
        ),
        "is",
    ),
    (
        re.compile(
            r"^(?P<subj>.+?)\s+(?:increased|decreased|changed|adjusted)\s+to\s+(?P<obj>.+)$",
            re.I,
        ),
        "is",
    ),
]


@dataclass
class ExtractedFact:
    raw_text: str
    canonical_text: str
    subject: Optional[str] = None
    attribute: Optional[str] = None
    object_value: Optional[str] = None
    versions: list[str] = field(default_factory=list)
    numbers: list[float] = field(default_factory=list)
    is_negated: bool = False
    has_update_cue: bool = False
    has_modification_cue: bool = False
    context_scope: dict[str, Any] = field(default_factory=dict)
    valid_from: str = field(default_factory=utc_now_iso)


def _normalize_token(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().strip(".!?")).lower()


def _strip_context_and_temporal_clauses(text: str) -> str:
    cleaned = text.strip().rstrip(".!?")
    for pattern, _, _ in CONTEXT_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    cleaned = TEMPORAL_PHRASE_PATTERN.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" ,.;")


def extract_context_scope(
    text: str, explicit_context: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """Extract normalized context tags from text and merge with explicit_context."""
    scope: dict[str, Any] = {}
    for pattern, key, val in CONTEXT_PATTERNS:
        if pattern.search(text):
            scope[key] = val
    if explicit_context:
        for k, v in explicit_context.items():
            scope[str(k).strip().lower()] = (
                str(v).strip().lower() if isinstance(v, str) else v
            )
    return scope


def extract_valid_from(
    text: str,
    explicit_valid_from: Optional[str] = None,
    reference_time: Optional[datetime] = None,
) -> str:
    """Resolve valid_from timestamp from explicit input or inline temporal expressions."""
    if explicit_valid_from:
        return explicit_valid_from

    ref = reference_time or datetime.now(timezone.utc)
    match = TEMPORAL_PHRASE_PATTERN.search(text)
    if match:
        candidate = match.group(1).strip()
        parsed = dateparser.parse(
            candidate,
            settings={
                "RELATIVE_BASE": ref.replace(tzinfo=None),
                "RETURN_AS_TIMEZONE_AWARE": True,
                "TIMEZONE": "UTC",
            },
        )
        if parsed is not None:
            return parsed.astimezone(timezone.utc).isoformat()

    lowered = text.lower()
    if "yesterday" in lowered:
        parsed = dateparser.parse(
            "yesterday",
            settings={
                "RELATIVE_BASE": ref.replace(tzinfo=None),
                "RETURN_AS_TIMEZONE_AWARE": True,
                "TIMEZONE": "UTC",
            },
        )
        if parsed is not None:
            return parsed.astimezone(timezone.utc).isoformat()

    return ref.astimezone(timezone.utc).isoformat()


def extract_fact(
    text: str,
    *,
    context_scope: Optional[dict[str, Any]] = None,
    valid_from: Optional[str] = None,
    reference_time: Optional[datetime] = None,
) -> ExtractedFact:
    """Extract structured subject/attribute/object, versions, negation, context, and timestamp."""
    raw = text.strip()
    canonical = re.sub(r"\s+", " ", raw)
    lowered = canonical.lower()

    extracted_context = extract_context_scope(canonical, context_scope)
    resolved_valid_from = extract_valid_from(canonical, valid_from, reference_time)

    is_negated = bool(NEGATION_PATTERNS.search(canonical))
    has_update_cue = any(cue in lowered for cue in UPDATE_CUES)
    has_mod_cue = any(cue in lowered for cue in MODIFICATION_CUES)

    core_clause = _strip_context_and_temporal_clauses(canonical)
    subject: Optional[str] = None
    attribute: Optional[str] = None
    object_value: Optional[str] = None

    for pattern, forced_attr in SPO_PATTERNS:
        m = pattern.match(core_clause)
        if m:
            subject = _normalize_token(m.group("subj"))
            if forced_attr:
                attribute = forced_attr
            elif "pred" in m.groupdict() and m.group("pred"):
                attribute = _normalize_token(m.group("pred"))
            else:
                attribute = "is"
            object_value = _normalize_token(m.group("obj"))
            break

    # Normalize software/version attributes so "uses Python 3.10" aligns with "Python version is 3.10"
    versions = VERSION_PATTERN.findall(core_clause)
    numbers = [float(n) for n in NUMBER_PATTERN.findall(core_clause)]
    if subject and ("python" in lowered or "node" in lowered or "java" in lowered) and versions:
        if attribute in {"uses", "runs", "is"}:
            attribute = "runtime_version"

    return ExtractedFact(
        raw_text=raw,
        canonical_text=canonical,
        subject=subject,
        attribute=attribute,
        object_value=object_value,
        versions=versions,
        numbers=numbers,
        is_negated=is_negated,
        has_update_cue=has_update_cue,
        has_modification_cue=has_mod_cue,
        context_scope=extracted_context,
        valid_from=resolved_valid_from,
    )
