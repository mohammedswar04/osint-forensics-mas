"""Shared LangGraph state for a single investigation.

Every node reads from and returns partial updates to ``InvestigationState``. Keys written by
the four Stage 1 agents in the same superstep are disjoint, and the shared lists carry an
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
    """The only six values ``final_verdict["category"]`` may take."""

    AUTHENTIC = "Authentic"
    OUT_OF_CONTEXT = "Out-of-Context"
    DIGITALLY_MANIPULATED = "Digitally Manipulated"
    AI_GENERATED = "AI-Generated"
    FALSE_CLAIM = "False Claim"
    INCONCLUSIVE = "Inconclusive"


VERDICT_DISPLAY_AR: Dict[Verdict, str] = {
    Verdict.AUTHENTIC: "صحيحة",
    Verdict.OUT_OF_CONTEXT: "مضللة (خارج السياق)",
    Verdict.DIGITALLY_MANIPULATED: "معدّلة رقمياً",
    Verdict.AI_GENERATED: "مفبركة بالذكاء الاصطناعي",
    Verdict.FALSE_CLAIM: "خبر كاذب",
    Verdict.INCONCLUSIVE: "غير حاسمة",
}

VERDICT_VALUES: tuple[str, ...] = tuple(v.value for v in Verdict)

# Version of the analysis logic. Cached investigations are served only when they were
# produced by the same version, so a verdict computed before a fix is never shown again.
# Bump it whenever agents, routing or decision rules change how a verdict is reached.
# 2 = situation analysis before any check (2026-12-07).
# 3 = no check skipped on an uncertain classification; user can set the image role (2026-12-12).
# 4 = textual claim verification agent (2026-12-12).
# 5 = court model + temperature 0, single-source AI estimate with calibration (2026-12-12).
# 6 = competing-hypotheses matrix with fixed rules, red team, wider free OSINT (2026-12-12).
# 7 = sixth verdict False Claim: a refuted text is its own hypothesis, not Out-of-Context (2026-12-14).
# 8 = geo/weather agent removed, facts-only text, AllSides outlet bias, fixed weighted risk (2026-12-14).
# 9 = updated pages (galleries, roundups) no longer date an image in OSINT (2026-12-14).
# 10 = image check on request, OSINT on the text without it, OSINT split into parallel
#      sub-agents, Gemini JSON mode for structured calls (2026-12-15).
# 11 = independent outlets counted by owner (Wikidata ownership), owner shown in the report (2026-12-17).
# 13 = the edit finding needs two sites showing the same difference, another shot of the same
#      scene is no longer a copy, reverse search of uploads with consent (2026-12-18).
# 14 = a source about another event or claim no longer refutes a statement (2026-12-18).
# 15 = a photo published with the same story up to 7 days earlier is from the same event, not
#      recycled (2026-12-18).
# 16 = a fact-check rating in another language is translated; an unreadable one no longer
#      counts as "false" (2026-12-18).
# 17 = for a post about a past event, dated copies with the same story on two sites support it
#      (2026-12-18).
PIPELINE_VERSION = "17"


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
    diff_image_path: Optional[str]   # post image with the regions that differ from an older copy framed
    copy_image_path: Optional[str]   # that older copy aligned onto the post's frame
    image_phash: Optional[str]
    cache_hit: bool
    raw_exif: Dict[str, Any]

    # Situation analysis (context_agent): what kind of post this is, what the image is
    # claimed to show, and which checks apply. Written once, before the parallel agents.
    case_context: Dict[str, Any]
    # Image role chosen by the user in the form ("documentary", "identification",
    # "illustrative"); None lets the situation analysis decide.
    user_image_role: Optional[str]
    # Whether the user asked for the image to be checked (forensics and image OSINT). False: the
    # text alone is verified and OSINT traces the story instead of the image. Missing = True.
    image_check: bool
    # The user agreed to publish the uploaded image on a short-lived public link so Google Lens
    # can search for it. Missing = False: without consent an upload never leaves for an image host.
    reverse_search_consent: bool
    # URLs whose findings must be ignored: a benchmark case's own fact-check, so the
    # evaluation cannot be answered by finding its source (see evaluation/README.md).
    excluded_sources: List[str]

    # Parallel agent outputs (one key per agent, never shared). A report with
    # status "skipped" means the situation analysis judged that check irrelevant.
    forensics_report: Dict[str, Any]
    osint_report: Dict[str, Any]
    claim_report: Dict[str, Any]

    # Decision stage: evidence items, the red team's challenges and the hypothesis matrix
    # (see evaluation/EVIDENCE_RULES.md). Written sequentially after the parallel agents.
    evidence_items: List[Dict[str, Any]]
    red_team_challenges: List[Dict[str, Any]]
    decision: Dict[str, Any]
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

    Raises ``ValueError`` when the category is not one of the six verdicts, the risk score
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
        diff_image_path=None,
        copy_image_path=None,
        image_phash=None,
        cache_hit=False,
        raw_exif=raw_exif,
        case_context={},
        forensics_report={},
        osint_report={},
        claim_report={},
        evidence_items=[],
        red_team_challenges=[],
        decision={},
        final_verdict={},
        original_image_path=original_image_path,
        source_metadata=dict(source_metadata or {}),
        is_demo_fixture=False,
        errors=[],
        evidence_log=list(evidence_log or []),
    )
