"""Background investigation jobs for the Flask interface.

A live run takes minutes, so it runs in a worker thread that streams ``graph.stream()``
updates into an in-memory job record; the browser polls the record. Jobs live only as long
as the process: a restart forgets them (the verdicts themselves are kept in the cache).
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import urlparse

from agents import get_shared_cache_manager
from core.cache_manager import build_demo_cases
from core.graph import (
    CACHE_NODE,
    CLAIM_NODE,
    CONTEXT_NODE,
    DECISION_NODE,
    FORENSICS_NODE,
    OSINT_NODE,
    PARALLEL_NODES,
    RED_TEAM_NODE,
    REPORT_NODE,
    build_forensic_graph,
    graph_node_names,
    selected_agent_nodes,
)
from core.ingestion import IngestionError, LoginWallError, MediaIngestor
from core.state import InvestigationState

logger = logging.getLogger(__name__)

DEMO_CASES: Dict[str, str] = {
    "demo-refinery-fire-2018": "حريق مصفاة 2018 يُقدَّم كخبر عاجل",
    "demo-ai-flood": "صورة سيول مولّدة بالذكاء الاصطناعي",
}

NODE_LABELS: Dict[str, str] = {
    CACHE_NODE: "الذاكرة المؤقتة",
    CONTEXT_NODE: "تحليل الموقف",
    FORENSICS_NODE: "فحص الصورة",
    OSINT_NODE: "المصادر المفتوحة",
    CLAIM_NODE: "صحة النص",
    RED_TEAM_NODE: "الفريق الأحمر",
    DECISION_NODE: "مصفوفة الأدلة",
    REPORT_NODE: "كتابة التقرير",
}
NODE_DONE_MESSAGES: Dict[str, str] = {
    CACHE_NODE: "حُسبت بصمة الصورة وبُحث عنها في الذاكرة المؤقتة.",
    CONTEXT_NODE: "حُدّد نوع المنشور والفحوص التي تلزمه.",
    FORENSICS_NODE: "انتهى فحص البكسلات والطيف واحتمال التوليد.",
    OSINT_NODE: "انتهى البحث عن نسخ سابقة للصورة ومطابقتها.",
    CLAIM_NODE: "انتهت مطابقة حقائق النص بالتدقيق والأخبار.",
    RED_TEAM_NODE: "اعترض الفريق الأحمر على الأدلة الداعمة للحكم المتصدر.",
    DECISION_NODE: "حُسب الحكم من مصفوفة الأدلة بالقواعد الثابتة.",
    REPORT_NODE: "كُتب التقرير العربي.",
}
# Steps inside the OSINT node (agents/osint_graph.py), shown in the progress log as they finish.
OSINT_STEP_MESSAGES: Dict[str, str] = {
    "osint_plan": "المصادر المفتوحة: خُطّطت عبارات البحث بالعربية والإنجليزية.",
    "osint_search_ar": "المصادر المفتوحة: انتهى البحث العربي في الويب والأخبار.",
    "osint_search_en": "المصادر المفتوحة: انتهى البحث الإنجليزي في الويب والأخبار.",
    "osint_gdelt": "المصادر المفتوحة: انتهى البحث في أرشيف أخبار GDELT.",
    "osint_image_text": "المصادر المفتوحة: قُرئ النص الظاهر في الصورة وبُحث به.",
    "osint_factcheck": "المصادر المفتوحة: انتهى البحث في التحقيقات المنشورة عن الصورة.",
    "osint_link_origin": "المصادر المفتوحة: حُدّد أول ظهور لرابط المنشور في الأرشيف.",
    "osint_image_merge": "المصادر المفتوحة: طوبقت الصور المرشحة مع صورة المنشور وأُرّخت.",
    "osint_text_merge": "المصادر المفتوحة: جُمعت التقارير التي تروي القصة نفسها وأُرّخت.",
}

LOGIN_WALLED_HOSTS = ("facebook.com", "fb.com", "fb.watch", "instagram.com", "threads.net", "x.com", "twitter.com", "tiktok.com")


def ingestion_error_message(url: str, exc: Exception) -> str:
    """Arabic explanation of an ingestion failure, with a concrete next step."""
    host = (urlparse(url).hostname or "").lower() if url else ""
    walled = any(host == h or host.endswith("." + h) for h in LOGIN_WALLED_HOSTS)
    if isinstance(exc, LoginWallError) or walled:
        return (
            f"تعذّر جلب المنشور من {host or 'الرابط'}: المنصة تطلب تسجيل الدخول أو المنشور غير عام. "
            "احفظ الصورة من متصفحك، ثم اختر «رفع صورة» والصق نص المنشور."
        )
    return f"تعذّر قراءة المدخل: {exc}"


def with_claim_context(claim: str, claimed_date: Optional[str], claimed_place: str) -> str:
    extras = []
    if claimed_date:
        extras.append(f"التاريخ المزعوم: {claimed_date}")
    if claimed_place.strip():
        extras.append(f"المكان المزعوم: {claimed_place.strip()}")
    return f"{claim.strip()} ({'، '.join(extras)})" if extras else claim.strip()


@dataclass
class Job:
    job_id: str
    use_red_team: bool
    state: str = "running"  # running | done | failed
    nodes: Dict[str, str] = field(default_factory=dict)
    log: List[Dict[str, str]] = field(default_factory=list)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def public(self) -> Dict[str, Any]:
        verdict = ((self.result or {}).get("final_verdict") or {}) if self.result else {}
        return {
            "id": self.job_id,
            "state": self.state,
            "nodes": [{"id": n, "label": NODE_LABELS[n], "status": self.nodes.get(n, "pending")} for n in graph_node_names(self.use_red_team)],
            "log": self.log[-12:],
            "error": self.error,
            "verdict": verdict.get("category") if isinstance(verdict, Mapping) else None,
        }


_JOBS: Dict[str, Job] = {}
_LOCK = threading.Lock()


def get_job(job_id: str) -> Optional[Job]:
    with _LOCK:
        return _JOBS.get(job_id)


def _store(job: Job) -> Job:
    with _LOCK:
        _JOBS[job.job_id] = job
    return job


def warm_up() -> None:
    """Load the cache (and its embedding model) once and seed the demo cases."""
    get_shared_cache_manager().seed_demo_cases()


def saved_case_list() -> List[Dict[str, Any]]:
    """The public saved-cases list: the admin's saved cases, or the two fixtures while none."""
    try:
        saved = get_shared_cache_manager().list_saved_cases()
    except Exception as exc:
        logger.warning("Saved cases not readable: %s", exc)
        saved = []
    if saved:
        return [
            {"id": row["id"], "title": row["saved_title"] or row["claim"][:90], "verdict": row["verdict"],
             "date": row["saved_at"][:10], "fixture": False}
            for row in saved
        ]
    return [{"id": case_id, "title": label, "verdict": "", "date": "", "fixture": True} for case_id, label in DEMO_CASES.items()]


def load_demo_job(case_id: str) -> Job:
    """A finished job from a stored case (fixture, saved case or a user run), read by id."""
    manager = get_shared_cache_manager()
    state: Optional[Dict[str, Any]] = None
    try:
        loaded = manager.load_record(case_id)
        state = dict(loaded) if loaded is not None else None
    except Exception as exc:
        logger.warning("Case %s not readable from ChromaDB: %s", case_id, exc)
    if state is None:
        state = next((dict(s) for s in build_demo_cases() if s["case_id"] == case_id), None)
    if state is None:
        raise KeyError(case_id)
    state["cache_hit"] = True
    job = Job(job_id=uuid.uuid4().hex, use_red_team=True, state="done", result=state)
    job.nodes = {n: "cached" for n in graph_node_names(True)}
    job.nodes[CACHE_NODE] = "done"
    return _store(job)


def _advance(job: Job, node: str, update: Mapping[str, Any]) -> None:
    """Mark ``node`` done and infer which nodes start next from the fixed topology."""
    nodes = job.nodes
    nodes[node] = "done"
    if node == CACHE_NODE:
        if update.get("cache_hit"):
            for other in graph_node_names(job.use_red_team)[1:]:
                nodes[other] = "cached"
        else:
            nodes[CONTEXT_NODE] = "running"
    elif node == CONTEXT_NODE:
        selected = selected_agent_nodes(update.get("case_context") or {})
        for parallel in PARALLEL_NODES:
            nodes[parallel] = "running" if parallel in selected else "skipped"
    elif node in PARALLEL_NODES and all(nodes.get(p) in {"done", "skipped"} for p in PARALLEL_NODES):
        nodes[RED_TEAM_NODE if job.use_red_team else DECISION_NODE] = "running"
    elif node == RED_TEAM_NODE:
        nodes[DECISION_NODE] = "running"
    elif node == DECISION_NODE:
        nodes[REPORT_NODE] = "running"


def _run(job: Job, state: InvestigationState, refresh_cache: bool) -> None:
    graph = build_forensic_graph(use_devils_advocate=job.use_red_team, refresh_cache=refresh_cache)
    final: Dict[str, Any] = dict(state)
    try:
        for namespace, mode, chunk in graph.stream(state, stream_mode=["updates", "values"], subgraphs=True):
            if namespace:  # a step inside the OSINT subgraph
                if mode == "updates":
                    with _LOCK:
                        for step in (chunk or {}):
                            if step in OSINT_STEP_MESSAGES:
                                job.log.append({"node": OSINT_NODE, "text": OSINT_STEP_MESSAGES[step]})
                continue
            if mode == "values":
                final = dict(chunk)
                continue
            for node, update in (chunk or {}).items():
                if node not in NODE_LABELS:
                    continue
                with _LOCK:
                    _advance(job, node, update or {})
                    message = NODE_DONE_MESSAGES[node]
                    if node == OSINT_NODE and ((update or {}).get("osint_report") or {}).get("mode") == "text":
                        message = "انتهى تتبع الخبر: أقدم ظهور له، ومن نشره، ومتى ظهر رابطه أول مرة."
                    if node == FORENSICS_NODE and ((update or {}).get("forensics_report") or {}).get("status") == "skipped":
                        message = "لم يُطلب فحص الصورة، فتُحقق من النص وحده."
                    if node == CACHE_NODE and (update or {}).get("cache_hit"):
                        message = "القضية محفوظة مسبقاً؛ تُعرض النتيجة المخزنة دون أي استدعاء خارجي."
                    job.log.append({"node": node, "text": message})
        with _LOCK:
            job.result, job.state = final, "done"
    except Exception as exc:
        logger.exception("Investigation %s failed", job.job_id)
        with _LOCK:
            job.error, job.state = f"توقف التحقيق بسبب خطأ تقني: {type(exc).__name__}: {exc}", "failed"


def start_job(
    *,
    upload_path: Optional[Path],
    url: str,
    claim: str,
    claimed_date: Optional[str],
    claimed_place: str,
    image_role: str,
    use_red_team: bool,
    refresh_cache: bool,
    image_check: bool = False,
    reverse_search_consent: bool = False,
) -> Job:
    """Ingest the input now (so input errors surface in the form) and run the graph in a thread.

    Raises ``ValueError`` with an Arabic message when the input cannot be used.
    """
    ingestor = MediaIngestor()
    try:
        if upload_path is not None:
            if not claim.strip():
                raise ValueError("اكتب نص المنشور مع الصورة.")
            state = ingestor.ingest_from_upload(upload_path, with_claim_context(claim, claimed_date, claimed_place))
        else:
            if not url.strip():
                raise ValueError("أدخل رابط المنشور.")
            custom = with_claim_context(claim, claimed_date, claimed_place) if claim.strip() else None
            state = ingestor.ingest_from_url(url.strip(), custom)
    except IngestionError as exc:
        raise ValueError(ingestion_error_message(url, exc)) from exc
    state["user_image_role"] = image_role or None  # type: ignore[typeddict-unknown-key]
    state["image_check"] = image_check
    # Consent is for an uploaded image that will be checked; a link post already has a public image.
    state["reverse_search_consent"] = reverse_search_consent and image_check and upload_path is not None
    job = Job(job_id=uuid.uuid4().hex, use_red_team=use_red_team)
    job.nodes = {n: "pending" for n in graph_node_names(use_red_team)}
    job.nodes[CACHE_NODE] = "running"
    _store(job)
    threading.Thread(target=_run, args=(job, state, refresh_cache), daemon=True, name=f"job-{job.job_id[:8]}").start()
    return job
