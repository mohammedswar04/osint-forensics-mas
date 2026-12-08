"""Shared LangGraph state for a single investigation.

Every node reads from and returns partial updates to ``InvestigationState``. Keys written by
the three Stage 1 agents in the same superstep are disjoint, and the shared lists carry an
``operator.add`` reducer so concurrent appends merge instead of raising
``InvalidUpdateError``.
"""

import operator
import uuid
from enum import Enum
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

InputType = Literal["upload", "url"]
Language = Literal["ar", "en"]


class Verdict(str, Enum):
    """The only five values ``final_verdict["category"]`` may take."""

    AUTHENTIC = "Authentic"
    OUT_OF_CONTEXT = "Out-of-Context"
    DIGITALLY_MANIPULATED = "Digitally Manipulated"
    AI_GENERATED = "AI-Generated"
    INCONCLUSIVE = "Inconclusive"


VERDICT_DISPLAY_AR: Dict[Verdict, str] = {
    Verdict.AUTHENTIC: "صحيحة",
    Verdict.OUT_OF_CONTEXT: "مضللة (خارج السياق)",
    Verdict.DIGITALLY_MANIPULATED: "معدّلة رقمياً",
    Verdict.AI_GENERATED: "مفبركة بالذكاء الاصطناعي",
    Verdict.INCONCLUSIVE: "غير حاسمة",
}

VERDICT_VALUES: tuple[str, ...] = tuple(v.value for v in Verdict)

# Version of the analysis logic. Cached investigations are served only when they were
# produced by the same version, so a verdict computed before a fix is never shown again.
# Bump it whenever agents, routing or court rules change how a verdict is reached.
# 2 = situation analysis before any check (2026-12-07).
PIPELINE_VERSION = "2"


class FinalVerdict(TypedDict):
    """Shape of ``InvestigationState["final_verdict"]``."""

    category: str
    risk_score: int
    confidence: float
    detailed_arabic_report: str


class InvestigationState(TypedDict, total=False):
    """Single shared state for the LangGraph pipeline.

    ``total=False`` because nodes return partial updates. Use
    :func:`new_investigation_state` to build a complete initial state.
    """

    # Identification and input
    case_id: str
    input_type: InputType
    source_url: Optional[str]
    claim_text: str
    language: Language
    image_path: str
    ela_image_path: Optional[str]
    image_phash: Optional[str]
    cache_hit: bool
    raw_exif: Dict[str, Any]

    # Situation analysis (context_agent): what kind of post this is, what the image is
    # claimed to show, and which checks apply. Written once, before the parallel agents.
    case_context: Dict[str, Any]

    # Parallel agent outputs (one key per agent, never shared). A report with
    # status "skipped" means the situation analysis judged that check irrelevant.
    forensics_report: Dict[str, Any]
    osint_report: Dict[str, Any]
    geochrono_report: Dict[str, Any]

    # Courtroom debate outputs
    prosecutor_argument: str
    initial_verdict_guess: str
    defender_argument: str
    final_verdict: Dict[str, Any]

    # Additional keys required by the project rules (see design.md, section 3.5)
    original_image_path: str
    source_metadata: Dict[str, Any]
    is_demo_fixture: bool
    errors: Annotated[List[str], operator.add]
    evidence_log: Annotated[List[str], operator.add]


def new_case_id() -> str:
    """Return a fresh case identifier, also used as the workspace folder name."""
    return uuid.uuid4().hex


def validate_verdict_category(value: str) -> Verdict:
    """Return the matching :class:`Verdict` or raise ``ValueError``."""
    try:
        return Verdict(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid verdict category {value!r}; expected one of {', '.join(VERDICT_VALUES)}"
        ) from exc


def make_final_verdict(
    category: str,
    risk_score: int,
    confidence: float,
    detailed_arabic_report: str,
) -> FinalVerdict:
    """Build a validated ``final_verdict`` dictionary.

    Raises ``ValueError`` when the category is not one of the five verdicts, the risk score
    is outside 0-100, the confidence is outside 0.0-1.0, or the report is empty.
    """
    verdict = validate_verdict_category(category)
    if isinstance(risk_score, bool) or not isinstance(risk_score, int):
        raise ValueError(f"risk_score must be an int, got {type(risk_score).__name__}")
    if not 0 <= risk_score <= 100:
        raise ValueError(f"risk_score must be within 0-100, got {risk_score}")
    confidence_value = float(confidence)
    if not 0.0 <= confidence_value <= 1.0:
        raise ValueError(f"confidence must be within 0.0-1.0, got {confidence_value}")
    if not detailed_arabic_report or not detailed_arabic_report.strip():
        raise ValueError("detailed_arabic_report must not be empty")
    return FinalVerdict(
        category=verdict.value,
        risk_score=risk_score,
        confidence=confidence_value,
        detailed_arabic_report=detailed_arabic_report.strip(),
    )


def new_investigation_state(
    *,
    case_id: str,
    input_type: InputType,
    claim_text: str,
    language: Language,
    image_path: str,
    original_image_path: str,
    raw_exif: Dict[str, Any],
    source_url: Optional[str] = None,
    source_metadata: Optional[Dict[str, Any]] = None,
    evidence_log: Optional[List[str]] = None,
) -> InvestigationState:
    """Return a complete initial state with every key present and empty outputs."""
    return InvestigationState(
        case_id=case_id,
        input_type=input_type,
        source_url=source_url,
        claim_text=claim_text,
        language=language,
        image_path=image_path,
        ela_image_path=None,
        image_phash=None,
        cache_hit=False,
        raw_exif=raw_exif,
        case_context={},
        forensics_report={},
        osint_report={},
        geochrono_report={},
        prosecutor_argument="",
        initial_verdict_guess="",
        defender_argument="",
        final_verdict={},
        original_image_path=original_image_path,
        source_metadata=dict(source_metadata or {}),
        is_demo_fixture=False,
        errors=[],
        evidence_log=list(evidence_log or []),
    )
