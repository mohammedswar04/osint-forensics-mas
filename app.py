"""Streamlit forensic dashboard (Arabic, right-to-left).

Run with:  streamlit run app.py  (add ``--theme.base dark`` for the dark theme)

Three input modes: upload an image with a claim, paste a post URL, or Demo Safe-Mode, which
loads the two pre-seeded Arabic cases from ChromaDB without any network or LLM call. Live
runs stream ``graph.stream()`` events into a Graphviz diagram whose nodes turn blue while
running and green when done.
"""

from __future__ import annotations

import hmac
import html
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
from urllib.parse import urlparse

import graphviz
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents import get_shared_cache_manager
from config import get_settings
from core.cache_manager import ForensicCacheManager, build_demo_cases
from core.graph import (
    CACHE_NODE,
    CONTEXT_NODE,
    DECISION_NODE,
    FORENSICS_NODE,
    CLAIM_NODE,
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
from exporter.pdf_generator import build_report_context, generate_pdf_report, is_pdf

# On a public deployment, live analysis (which spends free API quota) requires this code.
# Read after `config` is imported, so values from .env are already loaded.
ACCESS_CODE = os.getenv("APP_ACCESS_CODE", "").strip()

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="منصة التحقق الجنائي الرقمي | OSINT Forensics",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEMO_CASES: Dict[str, str] = {
    "demo-refinery-fire-2018": "حريق مصفاة 2018 يُقدَّم كخبر عاجل (مضللة)",
    "demo-ai-flood": "صورة سيول مولّدة بالذكاء الاصطناعي (مفبركة)",
}
MODE_UPLOAD = "رفع صورة + ادعاء (Upload Image + Claim)"
MODE_URL = "رابط منشور (Paste Post URL)"
MODE_DEMO = "وضع العرض الآمن للمناقشة (Demo Safe-Mode)"

NODE_LABELS: Dict[str, str] = {
    CACHE_NODE: "فحص الذاكرة المؤقتة\nCache lookup",
    CONTEXT_NODE: "تحليل الموقف\nSituation analysis",
    FORENSICS_NODE: "الوكيل الجنائي\nForensics",
    OSINT_NODE: "المصادر المفتوحة\nOSINT",
    CLAIM_NODE: "صحة النص\nClaim check",
    RED_TEAM_NODE: "الفريق الأحمر\nRed team",
    DECISION_NODE: "مصفوفة الفرضيات\nRule decision",
    REPORT_NODE: "كاتب التقرير\nReport",
}
NODE_DONE_MESSAGES: Dict[str, str] = {
    CACHE_NODE: "اكتمل فحص الذاكرة المؤقتة وحساب البصمة الإدراكية.",
    CONTEXT_NODE: "اكتمل تحليل الموقف: حُدّد نوع المنشور والفحوص ذات الصلة.",
    FORENSICS_NODE: "أنهى الوكيل الجنائي تحليل مستوى الخطأ والطيف وكشف التوليد.",
    OSINT_NODE: "أنهى وكيل المصادر المفتوحة البحث ومطابقة البصمات والأرشيف.",
    CLAIM_NODE: "أنهى وكيل التحقق من النص مطابقة العبارات بقواعد التدقيق والأخبار.",
    RED_TEAM_NODE: "اعترض الفريق الأحمر على الأدلة الداعمة للفرضية المتصدرة.",
    DECISION_NODE: "حُسب الحكم من مصفوفة الأدلة بالقواعد الثابتة.",
    REPORT_NODE: "كُتب التقرير العربي حول الحكم المحسوب.",
}
NODE_STYLES: Dict[str, Dict[str, str]] = {
    "pending": {"style": "rounded,dashed", "color": "#64748b", "fillcolor": "#1e293b", "fontcolor": "#94a3b8", "penwidth": "1.4"},
    "running": {"style": "rounded,filled", "color": "#60a5fa", "fillcolor": "#1e40af", "fontcolor": "#ffffff", "penwidth": "3"},
    "done": {"style": "rounded,filled", "color": "#34d399", "fillcolor": "#065f46", "fontcolor": "#ffffff", "penwidth": "2"},
    "skipped": {"style": "rounded,dotted", "color": "#475569", "fillcolor": "#0f172a", "fontcolor": "#64748b", "penwidth": "1"},
    "cached": {"style": "rounded,filled", "color": "#38bdf8", "fillcolor": "#0c4a6e", "fontcolor": "#e0f2fe", "penwidth": "1.6"},
}
TONE_COLOURS: Dict[str, Tuple[str, str]] = {
    "green": ("#34d399", "rgba(16, 185, 129, 0.14)"),
    "amber": ("#fbbf24", "rgba(245, 158, 11, 0.14)"),
    "red": ("#f87171", "rgba(239, 68, 68, 0.14)"),
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');
html, body, .stApp, [data-testid="stSidebar"], button, input, textarea, select {
  font-family: 'Cairo', 'Segoe UI', Tahoma, Arial, sans-serif !important;
}
/* RTL applies inside the main column and the sidebar content only: setting it on the app
   shell flips Streamlit's sidebar layout and leaves a strip of the collapsed sidebar on phones. */
.block-container, [data-testid="stSidebarContent"], [data-testid="stMarkdownContainer"], [data-testid="stChatMessage"],
[data-testid="stExpander"], [data-testid="stTabs"], [data-testid="stMetric"], .stRadio, .stSelectbox,
.stTextInput, .stTextArea, .stFileUploader, [data-testid="stStatusWidget"], [data-testid="stAlert"] {
  direction: rtl;
  text-align: right;
}
[data-testid="stGraphVizChart"], .js-plotly-plot, [data-testid="stImage"], [data-testid="stDataFrame"],
iframe, .ltr, code {
  direction: ltr;
  unicode-bidi: isolate;
}
.ltr { font-family: Consolas, 'Courier New', monospace; font-size: 0.86em; word-break: break-all; }
.block-container { padding-top: 3.6rem; padding-bottom: 3rem; }
h1, h2, h3 { letter-spacing: 0; }
.hero-title { font-size: 1.9rem; font-weight: 800; margin: 0; line-height: 1.35; }
.hero-sub { opacity: 0.72; margin: 0.15rem 0 1rem; }
.glass {
  background: rgba(148, 163, 184, 0.08);
  border: 1px solid rgba(148, 163, 184, 0.24);
  border-radius: 14px;
  padding: 1rem 1.15rem;
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  margin-bottom: 0.8rem;
}
table.matrix { width: 100%; border-collapse: collapse; font-size: 0.92rem; margin-bottom: 0.8rem; }
table.matrix th, table.matrix td { border-bottom: 1px solid rgba(148, 163, 184, 0.24); padding: 0.4rem 0.5rem; vertical-align: top; }
table.matrix th { background: rgba(148, 163, 184, 0.12); }
.verdict {
  border-radius: 16px;
  padding: 1.1rem 1.3rem;
  border: 1.5px solid var(--tone);
  background: var(--tone-bg);
  margin-bottom: 0.6rem;
}
.verdict .label { font-size: 1.75rem; font-weight: 800; color: var(--tone); line-height: 1.3; }
.verdict .code { opacity: 0.75; font-size: 0.9rem; }
.verdict .note { margin-top: 0.45rem; font-size: 0.97rem; }
.badge {
  display: inline-block;
  border-radius: 999px;
  padding: 0.12rem 0.7rem;
  font-size: 0.82rem;
  font-weight: 700;
  margin: 0 0 0.35rem 0.35rem;
  border: 1px solid currentColor;
}
.badge.cache { color: #38bdf8; background: rgba(56, 189, 248, 0.12); }
.badge.demo { color: #c084fc; background: rgba(192, 132, 252, 0.12); }
.badge.ok { color: #34d399; background: rgba(52, 211, 153, 0.12); }
.badge.warn { color: #fbbf24; background: rgba(251, 191, 36, 0.12); }
.badge.bad { color: #f87171; background: rgba(248, 113, 113, 0.12); }
.badge.muted { color: #94a3b8; background: rgba(148, 163, 184, 0.12); }
.cue-card { min-height: 100%; }
.cue-card .cue { font-weight: 700; margin-bottom: 0.35rem; }
.cue-card .row { display: flex; justify-content: space-between; gap: 0.6rem; font-size: 0.92rem; padding: 0.15rem 0; }
.cue-card .row span:first-child { opacity: 0.7; white-space: nowrap; }
.cue-card.flagged { border-color: rgba(248, 113, 113, 0.7); box-shadow: 0 0 0 1px rgba(248, 113, 113, 0.35) inset; }
.timeline { position: relative; margin: 0.4rem 0 0.8rem; padding-right: 1.2rem; border-right: 2px solid rgba(148, 163, 184, 0.35); }
.timeline .event { position: relative; padding: 0.25rem 0 0.75rem; }
.timeline .event::before {
  content: ""; position: absolute; right: -1.62rem; top: 0.55rem; width: 0.75rem; height: 0.75rem;
  border-radius: 50%; background: var(--dot, #60a5fa); border: 2px solid rgba(15, 23, 42, 0.6);
}
.timeline .when { font-weight: 700; }
.timeline .what { opacity: 0.85; font-size: 0.93rem; }
.source-card a { color: #60a5fa; text-decoration: none; }
.source-card .title { font-weight: 700; margin-bottom: 0.2rem; }
.source-card .meta { font-size: 0.85rem; opacity: 0.75; }
.status-line { font-size: 0.92rem; padding: 0.1rem 0; }
@media (max-width: 640px) {
  .hero-title { font-size: 1.45rem; }
  .verdict .label { font-size: 1.4rem; }
  .block-container { padding-left: 1rem; padding-right: 1rem; }
}
</style>
"""


# Cached resources ------------------------------------------------------------------------


@st.cache_resource(show_spinner="جارٍ تحميل الذاكرة المؤقتة ونموذج التضمين…")
def get_cache_manager() -> ForensicCacheManager:
    """Shared cache manager (the same instance the report node saves to); seeds demo cases once."""
    manager = get_shared_cache_manager()
    manager.seed_demo_cases()
    return manager


def get_ingestor() -> MediaIngestor:
    """A fresh ingestor per run. It is cheap to build, and caching it with st.cache_resource
    kept an instance from before a module hot-reload, whose IngestionError was a different
    class than the one this script catches, so ingestion errors escaped as raw tracebacks."""
    return MediaIngestor()


IMAGE_ROLE_CHOICES: Dict[str, str] = {
    "": "تلقائي (يحدده تحليل الموقف)",
    "documentary": "توثيقية: تُقدَّم دليلاً على الحدث نفسه",
    "illustrative": "توضيحية أو رمزية: لا توثّق الحدث نفسه",
    "identification": "تعريفية: صورة شخص أو منتج، وعمرها لا يهم",
}

LOGIN_WALLED_HOSTS: Tuple[str, ...] = (
    "facebook.com",
    "fb.com",
    "fb.watch",
    "instagram.com",
    "threads.net",
    "x.com",
    "twitter.com",
    "tiktok.com",
)


def ingestion_error_message(url: str, exc: Exception) -> str:
    """Arabic explanation of an ingestion failure, with a concrete next step."""
    host = (urlparse(url).hostname or "").lower() if url else ""
    walled_host = any(host == h or host.endswith("." + h) for h in LOGIN_WALLED_HOSTS)
    if isinstance(exc, LoginWallError) or walled_host:
        return (
            f"تعذّر جلب المنشور من {host or 'الرابط'}: المنصة أعادت صفحة تسجيل الدخول بدل المنشور، أو أن المنشور غير عام، "
            "فلا تُتاح الصورة للأدوات الآلية. الحل: افتح المنشور في متصفحك، واحفظ الصورة، ثم استخدم وضع "
            "«رفع صورة + ادعاء» والصق نص المنشور في خانة الادعاء."
        )
    return f"تعذّر استيعاب المدخل: {exc}"


@st.cache_resource(show_spinner="جارٍ تجهيز مخطط الوكلاء…")
def get_graph(use_devils_advocate: bool, refresh_cache: bool = False) -> Any:
    return build_forensic_graph(use_devils_advocate=use_devils_advocate, refresh_cache=refresh_cache)


# Helpers ---------------------------------------------------------------------------------


def esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def safe_link(url: Any, text: Optional[str] = None) -> str:
    target = str(url or "").strip()
    if not target.lower().startswith(("http://", "https://")):
        return esc(text or target or "—")
    return f'<a class="ltr" href="{esc(target)}" target="_blank" rel="noopener noreferrer">{esc(text or target)}</a>'


def badge(text: str, kind: str) -> str:
    return f'<span class="badge {kind}">{esc(text)}</span>'


def load_demo_case(case_id: str) -> Tuple[InvestigationState, str]:
    """Read a seeded case straight from ChromaDB; fall back to the in-code copy.

    ForensicCacheManager has no public get-by-id (Phase 1 is locked), so this reads its
    collection and uses its own deserializer to stay format-compatible.
    """
    manager = get_cache_manager()
    try:
        records = manager._collection.get(ids=[case_id], include=["metadatas"])  # noqa: SLF001
        metadatas = records.get("metadatas") or []
        if metadatas and metadatas[0]:
            state = ForensicCacheManager._deserialize(dict(metadatas[0]))  # noqa: SLF001
            state["cache_hit"] = True
            return state, "chromadb"
    except Exception as exc:
        logger.warning("Demo case %s not readable from ChromaDB: %s", case_id, exc)
    for state in build_demo_cases():
        if state["case_id"] == case_id:
            state["cache_hit"] = True
            return state, "fallback"
    raise KeyError(case_id)


def initial_status(use_devils_advocate: bool) -> Dict[str, str]:
    return {node: "pending" for node in graph_node_names(use_devils_advocate)}


def cached_status(use_devils_advocate: bool) -> Dict[str, str]:
    status = {node: "cached" for node in graph_node_names(use_devils_advocate)}
    status[CACHE_NODE] = "done"
    return status


def render_graph(status: Mapping[str, str], use_devils_advocate: bool) -> graphviz.Digraph:
    dot = graphviz.Digraph(
        graph_attr={"rankdir": "LR", "bgcolor": "transparent", "pad": "0.25", "nodesep": "0.35", "ranksep": "0.55"},
        node_attr={"shape": "box", "fontname": "Cairo, Tahoma, Arial", "fontsize": "12", "margin": "0.18,0.08"},
        edge_attr={"color": "#64748b", "arrowsize": "0.7"},
    )
    for node in graph_node_names(use_devils_advocate):
        state = status.get(node, "pending")
        label = NODE_LABELS[node]
        if state == "done":
            label = "✓ " + label
        elif state == "cached":
            label = label + "\n(من الذاكرة)"
        elif state == "skipped":
            label = label + "\n(غير ذي صلة)"
        dot.node(node, label=label, **NODE_STYLES[state])
    dot.edge(CACHE_NODE, CONTEXT_NODE)
    after_agents = RED_TEAM_NODE if use_devils_advocate else DECISION_NODE
    for node in PARALLEL_NODES:
        dot.edge(CONTEXT_NODE, node)
        dot.edge(node, after_agents)
    if use_devils_advocate:
        dot.edge(RED_TEAM_NODE, DECISION_NODE)
    dot.edge(DECISION_NODE, REPORT_NODE)
    return dot


def advance_status(status: Dict[str, str], node: str, update: Mapping[str, Any], use_devils_advocate: bool) -> None:
    """Mark ``node`` done and infer which nodes start next from the fixed topology."""
    status[node] = "done"
    if node == CACHE_NODE:
        if update.get("cache_hit"):
            for other in graph_node_names(use_devils_advocate)[1:]:
                status[other] = "cached"
        else:
            status[CONTEXT_NODE] = "running"
    elif node == CONTEXT_NODE:
        selected = selected_agent_nodes(update.get("case_context") or {})
        for parallel in PARALLEL_NODES:
            status[parallel] = "running" if parallel in selected else "skipped"
    elif node in PARALLEL_NODES and all(status.get(p) in {"done", "skipped"} for p in PARALLEL_NODES):
        status[RED_TEAM_NODE if use_devils_advocate else DECISION_NODE] = "running"
    elif node == RED_TEAM_NODE:
        status[DECISION_NODE] = "running"
    elif node == DECISION_NODE:
        status[REPORT_NODE] = "running"


def build_report(result: Mapping[str, Any]) -> Tuple[bytes, str, str]:
    data = generate_pdf_report(result)  # type: ignore[arg-type]
    case_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(result.get("case_id") or "case"))
    if is_pdf(data):
        return data, "application/pdf", f"forensic_report_{case_id}.pdf"
    return data, "text/html", f"forensic_report_{case_id}.html"


def set_result(result: Mapping[str, Any], status: Dict[str, str], source: str, use_devils_advocate: bool) -> None:
    st.session_state["result"] = dict(result)
    st.session_state["node_status"] = status
    st.session_state["result_source"] = source
    st.session_state["result_use_da"] = use_devils_advocate
    try:
        st.session_state["report"] = build_report(result)
        st.session_state["report_error"] = None
    except Exception as exc:
        logger.exception("Report generation failed")
        st.session_state["report"] = None
        st.session_state["report_error"] = f"{type(exc).__name__}: {exc}"


# Live investigation ----------------------------------------------------------------------


def with_claim_context(claim: str, claimed_date: Optional[str], claimed_place: str) -> str:
    extras = []
    if claimed_date:
        extras.append(f"التاريخ المزعوم: {claimed_date}")
    if claimed_place.strip():
        extras.append(f"المكان المزعوم: {claimed_place.strip()}")
    return f"{claim.strip()} ({'، '.join(extras)})" if extras else claim.strip()


def run_live_investigation(state: InvestigationState, use_devils_advocate: bool) -> None:
    graph = get_graph(use_devils_advocate, bool(st.session_state.get("refresh_cache", False)))
    status = initial_status(use_devils_advocate)
    status[CACHE_NODE] = "running"
    st.markdown("#### مخطط الوكلاء المباشر")
    graph_box = st.empty()
    graph_box.graphviz_chart(render_graph(status, use_devils_advocate), width="stretch")
    final: Dict[str, Any] = dict(state)
    with st.status("جارٍ التحقيق…", expanded=True) as progress:
        try:
            for mode, chunk in graph.stream(state, stream_mode=["updates", "values"]):
                if mode == "values":
                    final = dict(chunk)
                    continue
                for node, update in (chunk or {}).items():
                    if node not in NODE_LABELS:
                        continue
                    advance_status(status, node, update or {}, use_devils_advocate)
                    graph_box.graphviz_chart(render_graph(status, use_devils_advocate), width="stretch")
                    message = NODE_DONE_MESSAGES[node]
                    if node == CACHE_NODE and (update or {}).get("cache_hit"):
                        message = "وُجدت القضية في الذاكرة المؤقتة؛ عُرضت النتيجة المخزنة دون أي استدعاء خارجي."
                    progress.markdown(f'<div class="status-line">✓ {esc(message)}</div>', unsafe_allow_html=True)
                    st.toast(message, icon="✅")
        except Exception as exc:
            logger.exception("Live investigation failed")
            progress.update(label="توقف التحقيق بسبب خطأ تقني", state="error")
            st.error(f"توقف التحقيق: {type(exc).__name__}: {exc}")
            return
        progress.update(label="اكتمل التحقيق", state="complete", expanded=False)
    set_result(final, status, "cache" if final.get("cache_hit") else "live", use_devils_advocate)


def save_upload(uploaded: Any) -> Path:
    folder = get_settings().temp_workspace_path / "_uploads"
    folder.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded.name).suffix.lower()[:8] or ".img"
    target = folder / f"{uuid.uuid4().hex}{suffix}"
    target.write_bytes(uploaded.getvalue())
    return target


# Rendering: summary ----------------------------------------------------------------------


def render_context_card(context: Mapping[str, Any]) -> None:
    """Situation analysis: what kind of post this is and which checks were run, and why."""
    if not context.get("present"):
        st.markdown('<div class="glass"><b>🧭 تحليل الموقف:</b> لم يُسجَّل تحليل موقف لهذه القضية.</div>', unsafe_allow_html=True)
        return
    default_note = (
        f'<div style="opacity:.8;margin-top:.3rem">⚠️ {esc(context.get("summary"))}</div>' if context["status"] == "default" else ""
    )
    questions = "".join(f"<li>{esc(q)}</li>" for q in context["key_questions"])
    facts = "".join(f"<li>{esc(f)}</li>" for f in context.get("facts") or [])
    facts_html = (
        f'<div style="margin-top:.5rem"><b>الحقائق المستخرجة من النص (بلا كلمات إضافية):</b><ul style="margin:.2rem 0 .4rem">{facts}</ul></div>'
        if facts
        else ""
    )
    expectations = "، ".join(esc(e) for e in context["expectations"])
    checks = "".join(
        f'<div class="row"><span>{"✅" if c["run"] else "⏭️"} {esc(c["name_ar"])}</span>'
        f'<span>{esc(c["interpretation"] if c["run"] else c["reason"]) or "—"}</span></div>'
        for c in context["checks"]
    )
    card = f"""<div class="glass cue-card">
              <div class="cue">🧭 تحليل الموقف (قبل أي فحص تقني)</div>
              <div>{badge(context["claim_type_ar"], "cache")}{badge("الصورة " + context["image_role_short_ar"], "muted")}
                {badge("عمر الصورة مهم" if context["time_sensitive"] else "عمر الصورة غير مهم", "warn" if context["time_sensitive"] else "ok")}
                {badge("ضرر الاتهام الخاطئ عالٍ" if context["harm_high"] else "ضرر الاتهام الخاطئ منخفض", "bad" if context["harm_high"] else "muted")}
                {badge("التصنيف غير مؤكد: شُغّلت كل الفحوص", "warn") if context.get("uncertain") else ""}
                {badge("دور الصورة حدده المستخدم", "muted") if context.get("user_override") else ""}</div>
              {f'<div style="margin:.35rem 0">{esc(context["summary"])}</div>' if context["status"] != "default" else default_note}
              {f'<div style="opacity:.8;font-size:.92rem">ما تُظهره الصورة: {esc(context["image_subject"])}</div>' if context["image_subject"] else ""}
              {facts_html}
              <div style="margin-top:.5rem"><b>الأسئلة التي تحسم القضية:</b><ul style="margin:.2rem 0 .4rem">{questions}</ul></div>
              {f'<div style="font-size:.92rem;opacity:.85"><b>أمور طبيعية في هذا النوع ولا تُحتسب ضده:</b> {expectations}</div>' if expectations else ""}
              <div style="margin-top:.5rem"><b>الفحوص:</b>{checks}</div>
            </div>"""
    # One line: an empty optional badge leaves a blank line, which ends Markdown's HTML block
    # and makes Streamlit print the rest of the card as an indented code block.
    st.markdown("".join(line.strip() for line in card.splitlines()), unsafe_allow_html=True)


def render_verdict_banner(result: Mapping[str, Any], ctx: Mapping[str, Any]) -> None:
    verdict = ctx["verdict"]
    tone, tone_bg = TONE_COLOURS[verdict["tone"]]
    badges = ""
    if ctx["case"]["from_cache"]:
        badges += badge("مُقدَّم من الذاكرة المؤقتة (Served from cache)", "cache")
    if ctx["case"]["is_demo"]:
        badges += badge("حالة توضيحية", "demo")
    source = st.session_state.get("result_source")
    if source == "fallback":
        badges += badge("نسخة احتياطية من الكود", "warn")

    final = verdict["category"]
    note = ctx["matrix"]["reason"] if ctx["matrix"]["present"] else "هذه القضية محفوظة قبل اعتماد مصفوفة الأدلة، فلا توجد لها مصفوفة؛ حكمها وتقريرها من الإصدار السابق."
    if verdict["changed_by_red_team"]:
        note += f" قبل اعتراضات الفريق الأحمر كانت القواعد تعطي «{verdict['initial_guess_ar']}»."

    st.markdown(
        f"""
        <div class="verdict" style="--tone: {tone}; --tone-bg: {tone_bg};">
          <div>{badges}</div>
          <div class="label">{esc(verdict['label_ar'])}</div>
          <div class="code ltr">{esc(final)}</div>
          <div class="note">{esc(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    risk = ctx["matrix"].get("risk") or {}
    if risk.get("present"):
        st.markdown("**كيف حُسبت نسبة الخطورة** — معادلة ثابتة لكل الأخبار: النسبة = 100 × Σ(الوزن × الدرجة) ÷ Σ أوزان المحاور المفحوصة")
        body = "".join(
            f"<tr><td>{esc(r['title'])}</td><td style='text-align:center'>{r['weight_pct']}%</td>"
            f"<td style='text-align:center'>{r['effective_pct']}%</td><td style='text-align:center'>{esc(r['score'])}</td>"
            f"<td style='text-align:center'><b>{esc(r['contribution'])}</b></td><td class='small'>{esc(r['basis'])}</td></tr>"
            for r in risk["rows"]
        )
        st.markdown(
            '<table class="matrix"><tr><th>المحور</th><th>الوزن الثابت</th><th>الوزن بعد الاستبعاد</th>'
            f'<th>الدرجة (0–1)</th><th>المساهمة</th><th>الأساس</th></tr>{body}'
            f'<tr><td colspan="4"><b>المجموع</b></td><td style="text-align:center"><b>{esc(risk["total"])}</b></td><td></td></tr></table>',
            unsafe_allow_html=True,
        )
    questions = ctx["matrix"].get("questions") or []
    if questions:
        rows = "".join(
            f"<tr><td><b>{esc(q['title'])}</b></td><td>{badge(q['answer'], {'green': 'ok', 'red': 'bad'}.get(q['tone'], 'warn'))}</td>"
            f"<td class='small'>{esc(q['basis'])}</td></tr>"
            for q in questions
        )
        st.markdown(f'<table class="matrix">{rows}</table>', unsafe_allow_html=True)
    col_risk, col_conf, col_dl = st.columns([2, 1, 1])
    with col_risk:
        st.markdown(f"**درجة الخطورة:** {verdict['risk_pct']}%")
        st.progress(verdict["risk_pct"] / 100)
    with col_conf:
        st.metric("درجة الثقة", f"{verdict['confidence_pct']}%")
    with col_dl:
        report = st.session_state.get("report")
        if report:
            data, mime, filename = report
            label = "⬇️ تنزيل التقرير PDF" if mime == "application/pdf" else "⬇️ تنزيل التقرير (HTML)"
            st.download_button(label, data=data, file_name=filename, mime=mime, width="stretch", key="download_report")
            if mime != "application/pdf":
                st.caption("مكتبات WeasyPrint غير مثبتة على هذا الجهاز، فصدر التقرير بصيغة HTML مستقلة.")
        else:
            st.warning(f"تعذّر توليد التقرير: {st.session_state.get('report_error')}")


# Rendering: tabs -------------------------------------------------------------------------


def render_visual_tab(result: Mapping[str, Any], ctx: Mapping[str, Any]) -> None:
    forensics = ctx["forensics"]
    if forensics["status"] == "skipped":
        st.info(f"لم يُشغَّل التحليل الجنائي لأنه غير ذي صلة بهذا المنشور: {forensics.get('skip_reason') or ''}")
        return
    if forensics["status"] not in {"completed", "missing"}:
        st.warning(f"لم يكتمل التحليل الجنائي: {forensics.get('reason') or 'سبب غير معروف'}")
    original = str(result.get("image_path") or "")
    ela = str(result.get("ela_image_path") or "")
    has_original, has_ela = bool(original) and Path(original).is_file(), bool(ela) and Path(ela).is_file()

    if has_original and has_ela:
        try:
            from streamlit_image_comparison import image_comparison

            # in_memory=True stops the component from writing copies into ./temp on every render.
            image_comparison(img1=original, img2=ela, label1="الأصلية", label2="ELA", width=720, make_responsive=True, in_memory=True)
        except Exception as exc:
            logger.info("Image comparison widget unavailable (%s); using columns", exc)
            left, right = st.columns(2)
            left.image(original, caption="الصورة الأصلية", width="stretch")
            right.image(ela, caption="خريطة تحليل مستوى الخطأ (ELA)", width="stretch")
    elif has_original:
        st.image(original, caption="الصورة الأصلية", width="stretch")
        st.info("لا تتوفر خريطة تحليل مستوى الخطأ لهذه القضية.")
    else:
        st.info("هذه القضية لا تتضمن ملف صورة محفوظاً (حالات العرض التوضيحية مخزنة بلا صور)، فتُعرض نتائج التحليل فقط.")

    gauge_col, info_col = st.columns([1, 1])
    with gauge_col:
        probability = forensics["ai_probability_pct"]
        if probability is None:
            st.info("لا يتوفر تقدير لاحتمال التوليد بالذكاء الاصطناعي.")
        else:
            figure = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability,
                    number={"suffix": "%", "font": {"size": 40}},
                    title={"text": "احتمال التوليد بالذكاء الاصطناعي", "font": {"size": 16}},
                    gauge={
                        "axis": {"range": [0, 100], "tickwidth": 1},
                        "bar": {"color": "#f87171" if probability >= 70 else "#fbbf24" if probability >= 30 else "#34d399"},
                        "steps": [
                            {"range": [0, 30], "color": "rgba(52, 211, 153, 0.18)"},
                            {"range": [30, 70], "color": "rgba(251, 191, 36, 0.18)"},
                            {"range": [70, 100], "color": "rgba(248, 113, 113, 0.18)"},
                        ],
                    },
                )
            )
            figure.update_layout(height=270, margin={"l": 20, "r": 20, "t": 50, "b": 10}, paper_bgcolor="rgba(0,0,0,0)", font={"family": "Cairo, Tahoma, Arial"})
            st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
            st.caption("تقدير احتمالي وليس حكماً قاطعاً؛ القيم بين 30% و70% ضعيفة الدلالة.")
    with info_col:
        tampering = forensics["tampering_pct"]
        st.metric("مؤشر التلاعب (ELA)", f"{tampering}%" if tampering is not None else "—")
        st.metric("بيانات اعتماد C2PA", "موجودة" if forensics["c2pa_present"] else "غير موجودة")
        if forensics.get("method"):
            st.markdown(f'طريقة التقدير: <span class="ltr">{esc(forensics["method"])}</span>', unsafe_allow_html=True)
        if forensics.get("calibration_note"):
            st.caption("المعايرة: " + str(forensics["calibration_note"]))
        if forensics["signatures"]:
            st.error("تواقيع أدوات توليد في الملف: " + "، ".join(forensics["signatures"]))
    for title, text in (("تحليل مستوى الخطأ", forensics.get("ela_note")), ("التحليل الطيفي", forensics.get("spectral_note")), ("بيانات الاعتماد", forensics.get("c2pa_note"))):
        if text:
            st.markdown(f"**{title}:** {text}")
    if forensics.get("summary"):
        st.markdown(f'<div class="glass"><b>الخلاصة:</b> {esc(forensics["summary"])}</div>', unsafe_allow_html=True)
    if forensics.get("limitations"):
        st.caption("حدود التحليل: " + str(forensics["limitations"]))

    with st.expander("البيانات الوصفية EXIF والملاحظات عليها"):
        if forensics["exif_rows"]:
            st.dataframe(
                pd.DataFrame(
                    [{"الحقل": r["field"], "الملاحظة": r["finding"], "قوة الدليل": r["strength_ar"], "تفسير": r["note"]} for r in forensics["exif_rows"]]
                ),
                hide_index=True,
                width="stretch",
            )
        raw = result.get("raw_exif") or {}
        rows = [{"الوسم": f"{group}.{key}", "القيمة": str(value)[:300]} for group in ("tags", "gps", "timestamps") for key, value in (raw.get(group) or {}).items()]
        rows += [{"الوسم": key, "القيمة": str(raw[key])} for key in ("format", "mode", "width", "height", "has_exif") if key in raw]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.caption("لا توجد بيانات وصفية مستخرجة.")


def timeline_html(events: Iterable[Tuple[str, str, str]]) -> str:
    items = "".join(
        f'<div class="event" style="--dot: {colour};"><div class="when ltr">{esc(when)}</div><div class="what">{esc(what)}</div></div>'
        for when, what, colour in events
    )
    return f'<div class="timeline">{items}</div>'


def render_reverse_search(osint: Mapping[str, Any], reverse_links: Mapping[str, Any]) -> None:
    """Automated reverse search status plus manual links the user can open (not part of the verdict)."""
    auto = osint.get("reverse_search") or {}
    if auto.get("status") == "completed":
        st.caption(f"البحث العكسي الآلي ({auto.get('provider', '')}): {auto.get('results', 0)} نتيجة بصرية فُحصت بالبصمة.")
    elif auto.get("reason_ar"):
        st.caption(f"البحث العكسي الآلي: {auto['reason_ar']}")
    hint = (
        "افتح البحث العكسي يدوياً بالصورة نفسها:"
        if reverse_links.get("by_url")
        else "ارفع الصورة يدوياً في أحد محركات البحث العكسي:"
    )
    links = " &nbsp;·&nbsp; ".join(safe_link(item["url"], item["name"]) for item in reverse_links.get("links", []))
    st.markdown(
        f'<div class="glass" style="font-size:.92rem">🔁 {hint} {links}'
        '<div style="opacity:.7;font-size:.85rem">نتائج هذه الروابط لا تدخل في الحكم الآلي.</div></div>',
        unsafe_allow_html=True,
    )


def render_osint_tab(ctx: Mapping[str, Any]) -> None:
    osint = ctx["osint"]
    if osint["status"] == "skipped":
        st.info(f"لم يُشغَّل التتبع في المصادر المفتوحة لأنه غير ذي صلة بهذا المنشور: {osint.get('skip_reason') or ''}")
        return
    if osint["status"] not in {"completed", "missing"}:
        st.warning(f"لم يكتمل التتبع في المصادر المفتوحة: {osint.get('reason') or 'سبب غير معروف'}")
    recycled = osint["is_recycled"]
    recycled_badge = badge("صورة معاد تدويرها", "bad") if recycled is True else badge("لا تسبق الحدث", "ok") if recycled is False else badge("إعادة التدوير: غير معروف", "muted")
    render_reverse_search(osint, ctx["reverse_links"])
    c1, c2, c3 = st.columns(3)
    c1.metric("أقدم ظهور معروف", osint["earliest_date"] or "غير معروف")
    c2.metric("التاريخ المزعوم للحدث", osint["claimed_date"] or "غير محدد")
    with c3:
        st.markdown("**حالة إعادة التدوير**")
        st.markdown(recycled_badge, unsafe_allow_html=True)

    events: List[Tuple[str, str, str]] = []
    for source in osint["sources"]:
        if source.get("date"):
            events.append((source["date"], f"ظهور مؤكد للصورة: {source.get('title') or source['url']}", "#f87171"))
    capture = osint.get("source_capture") or {}
    if capture.get("date"):
        events.append((capture["date"], "أول أرشفة لرابط المنشور نفسه (لا تدل على عمر الصورة)", "#94a3b8"))
    if osint["claimed_date"]:
        events.append((osint["claimed_date"], "التاريخ الذي يزعمه الادعاء للحدث", "#fbbf24"))
    if events:
        st.markdown("#### الخط الزمني للمصدر")
        st.markdown(timeline_html(sorted(events, key=lambda e: e[0])), unsafe_allow_html=True)

    st.markdown("#### المصادر المطابقة بالبصمة")
    if osint["sources"]:
        for source in osint["sources"]:
            distance = source.get("distance")
            st.markdown(
                f"""<div class="glass source-card">
                      <div class="title">{esc(source.get('title') or 'مصدر مطابق')}</div>
                      <div>{safe_link(source['url'])}</div>
                      <div class="meta">أقدم تاريخ: <span class="ltr">{esc(source.get('date') or '—')}</span>
                        &nbsp;|&nbsp; مسافة البصمة: <span class="ltr">{esc(distance if distance is not None else '—')}</span>
                        {('&nbsp;|&nbsp; ' + safe_link(source['wayback_url'], 'لقطة Wayback')) if source.get('wayback_url') else ''}
                        &nbsp;|&nbsp; القصة: {esc(source.get('story_ar') or 'غير محدد')}</div>
                      {f'<div class="meta">{esc(source["story_reason"])}</div>' if source.get('story_reason') else ''}
                    </div>""",
                unsafe_allow_html=True,
            )
    else:
        st.info("لم يُعثر على تطابق مؤكد للصورة؛ هذا يعني «غير معروف» وليس «غير معاد تدويرها».")

    if osint["search_matches"]:
        with st.expander(f"نتائج بحث ذات صلة غير مؤكدة بصرياً ({len(osint['search_matches'])})"):
            for item in osint["search_matches"][:15]:
                st.markdown(
                    f"""<div class="glass source-card"><div class="title">{esc(item.get('title') or '—')}</div>
                        <div>{safe_link(item['url'])}</div>
                        <div class="meta">{esc(item.get('snippet') or '')}</div></div>""",
                    unsafe_allow_html=True,
                )
    if osint.get("summary"):
        st.markdown(f'<div class="glass"><b>الخلاصة:</b> {esc(osint["summary"])}</div>', unsafe_allow_html=True)
    if osint.get("limitations"):
        st.caption("حدود التحليل: " + str(osint["limitations"]))


def render_claim_tab(ctx: Mapping[str, Any]) -> None:
    claim = ctx["claim"]
    if claim["status"] == "skipped":
        st.info(f"لم يُشغَّل التحقق من النص: {claim.get('skip_reason') or ''}")
        return
    if claim["status"] == "missing":
        st.info("لم يُسجَّل تحقق من النص لهذه القضية.")
        return
    if claim["status"] != "completed":
        st.warning(f"لم يكتمل التحقق من النص: {claim.get('reason') or 'سبب غير معروف'}")
        return
    note = " · نفتها جهة تدقيق حقائق" if claim["refuted_by_fact_check"] else ""
    st.markdown(f"**النتيجة العامة:** {badge(claim['overall_ar'] + note, claim['tone'])}", unsafe_allow_html=True)
    if not claim["claims"] and claim.get("summary"):
        st.info(str(claim["summary"]))
    for item in claim["claims"]:
        sources = "".join(
            f'<div class="meta">{esc(src["stance_ar"])}: {safe_link(src["url"], src["title"])}'
            f'{" (" + esc(src["publisher"]) + ")" if src["publisher"] else ""}'
            f'{" · تدقيق: " + esc(src["rating"]) if src["is_fact_check"] else ""}'
            f'{"<br>" + esc(src["note"]) if src["note"] else ""}</div>'
            for src in item["sources"]
        ) or '<div class="meta">لا مصادر.</div>'
        st.markdown(
            f"""<div class="glass source-card">
                  <div class="title">«{esc(item['statement'])}» {badge(item['status_ar'], item['tone'])}</div>
                  <div>{esc(item['explanation'])}</div>
                  {sources}
                </div>""",
            unsafe_allow_html=True,
        )
    if claim.get("limitations"):
        st.caption("حدود التحليل: " + str(claim["limitations"]))


def render_matrix_tab(ctx: Mapping[str, Any]) -> None:
    matrix, verdict = ctx["matrix"], ctx["verdict"]
    st.caption(
        "كل دليل يُقيَّم مقابل كل فرضية: ✔ يتسق معها، ✘ يناقضها، · محايد. قوة الدليل تحددها قاعدة ثابتة "
        "(قوي=3، متوسط=2، ضعيف=1)، والحكم يُحسب من المصفوفة لا من نموذج لغوي."
    )
    if not matrix["present"]:
        st.info("هذه القضية محفوظة قبل اعتماد مصفوفة الأدلة، فلا توجد لها مصفوفة؛ حكمها وتقريرها من الإصدار السابق.")
    elif matrix["rows"]:
        header = "".join(f"<th>{esc(h)}</th>" for h in matrix["hypotheses_ar"])
        body = ""
        for row in matrix["rows"]:
            note = (
                f'<div style="opacity:.75;font-size:.85rem">⬇️ خُفّض استناداً إلى {esc(row["downgraded_by"])}: {esc(row["challenge"])}</div>'
                if row["downgraded_by"]
                else ""
            )
            if row.get("bias_note"):
                note += f'<div style="opacity:.75;font-size:.85rem">⚖️ {esc(row["bias_note"])}</div>'
            links = " ".join(safe_link(u, "↗") for u in row["urls"][:2])
            cells = "".join(f'<td style="text-align:center">{esc(m)}</td>' for m in row["stances"])
            body += (
                f'<tr><td class="ltr">{esc(row["id"])}</td><td>{esc(row["statement"])} {links}{note}</td>'
                f'<td>{esc(row["source_ar"])}</td><td>{esc(row["strength_ar"])}</td>{cells}</tr>'
            )
        scores = "".join(f'<td style="text-align:center"><b>{esc(v)}</b></td>' for v in matrix["scores"])
        st.markdown(
            f'<table class="matrix"><tr><th>#</th><th>الدليل</th><th>المصدر</th><th>القوة</th>{header}</tr>{body}'
            f'<tr><td></td><td colspan="3"><b>درجة التناقض (الأقل يتصدر)</b></td>{scores}</tr></table>',
            unsafe_allow_html=True,
        )
    else:
        st.info("لم تُنتج الفحوص أي دليل؛ لذلك الحكم «غير حاسمة».")
    if matrix["present"]:
        st.markdown(f"**سبب الحكم:** {matrix['reason'] or '—'}")
    if matrix["challenges"]:
        st.markdown("#### اعتراضات الفريق الأحمر")
        for c in matrix["challenges"]:
            outcome = "قُبل وخُفّض الدليل" if c["accepted"] else "سُجّل دون أثر لعدم استناده إلى دليل آخر"
            st.markdown(f"- **{c['item_id']}**: {c['alternative']} — _{outcome}_")
    with st.expander("التقرير النهائي", expanded=True):
        for paragraph in verdict["report_paragraphs"]:
            st.markdown(paragraph.replace("\n", "  \n"))


def render_result() -> None:
    result: Optional[Dict[str, Any]] = st.session_state.get("result")
    if not result:
        st.markdown(
            '<div class="glass">اختر وضع الإدخال من الشريط الجانبي. في <b>وضع العرض الآمن</b> تُحمَّل '
            "قضيتان عربيتان مخزّنتان مسبقاً من ChromaDB دون إنترنت ودون أي استدعاء لنموذج لغوي.</div>",
            unsafe_allow_html=True,
        )
        return
    ctx = build_report_context(result)
    use_da = bool(st.session_state.get("result_use_da", True))
    status = st.session_state.get("node_status") or cached_status(use_da)

    st.markdown(f'<div class="glass"><b>الادعاء:</b> {esc(ctx["case"]["claim"])}'
                f'<div><span style="opacity:.7">رقم القضية:</span> <span class="ltr">{esc(ctx["case"]["id"])}</span></div>'
                f'<div><span style="opacity:.7">البصمة الإدراكية (pHash):</span> <span class="ltr">{esc(ctx["case"]["phash"] or "غير متوفرة")}</span></div></div>',
                unsafe_allow_html=True)
    render_context_card(ctx["context"])
    render_verdict_banner(result, ctx)
    with st.expander("مخطط الوكلاء", expanded=False):
        st.graphviz_chart(render_graph(status, use_da), width="stretch")

    tabs = st.tabs(
        ["🔬 الفحص البصري و AI", "🌐 التتبع والمصادر", "📰 صحة النص", "🧮 مصفوفة الأدلة"]
    )
    with tabs[0]:
        render_visual_tab(result, ctx)
    with tabs[1]:
        render_osint_tab(ctx)
    with tabs[2]:
        render_claim_tab(ctx)
    with tabs[3]:
        render_matrix_tab(ctx)
    if ctx["errors"]:
        with st.expander(f"ملاحظات تقنية ({len(ctx['errors'])})"):
            for item in ctx["errors"]:
                st.markdown(f'<div class="ltr">{esc(item)}</div>', unsafe_allow_html=True)


# Page ------------------------------------------------------------------------------------


def live_access_granted() -> bool:
    """Live analysis spends the owner's free API quota; on a public deployment it needs a code."""
    if not ACCESS_CODE:
        return True
    entered = str(st.session_state.get("access_code") or "")
    return hmac.compare_digest(entered.encode("utf-8"), ACCESS_CODE.encode("utf-8"))


def sidebar() -> Tuple[str, bool]:
    settings = get_settings()
    with st.sidebar:
        st.markdown("### لوحة التحكم")
        mode = st.radio("وضع الإدخال", [MODE_UPLOAD, MODE_URL, MODE_DEMO], index=2, key="mode")
        use_da = st.toggle("تفعيل الفريق الأحمر", value=True, key="use_da", help="أوقفه لتشغيل وضع المقارنة (Ablation) دون اعتراضات الفريق الأحمر.")
        st.toggle(
            "إعادة التحليل دون الذاكرة المؤقتة",
            value=False,
            key="refresh_cache",
            help="يتجاهل أي نتيجة مخزنة لهذه الصورة والادعاء ويحلل من جديد، ثم يستبدل النتيجة المخزنة بالجديدة.",
        )
        if ACCESS_CODE:
            st.text_input(
                "رمز الوصول للتحليل الحي",
                type="password",
                key="access_code",
                help="التحليل الحي يستهلك حصص مفاتيح مجانية محدودة، لذا يتطلب رمزاً. وضع العرض الآمن متاح للجميع.",
            )
            st.markdown(
                badge("التحليل الحي مفتوح", "ok") if live_access_granted() else badge("التحليل الحي مقفل", "warn"),
                unsafe_allow_html=True,
            )
        st.divider()
        st.markdown("**حالة مزودي النماذج**")
        if settings.force_local_mode:
            st.markdown(badge("الوضع المحلي مفروض (Ollama)", "warn"), unsafe_allow_html=True)
        st.markdown(
            badge("Gemini مفعّل" if settings.use_gemini else "Gemini غير مفعّل", "ok" if settings.use_gemini else "muted")
            + badge("OpenRouter مفعّل (احتياطي)" if settings.use_openrouter else "OpenRouter غير مفعّل", "ok" if settings.use_openrouter else "muted")
            + badge("Ollama محلي (احتياطي أخير)", "muted"),
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div style="font-size:.85rem;opacity:.75">نموذج النص: <span class="ltr">{esc(settings.reasoning_model)}</span><br>'
            f'نموذج الرؤية: <span class="ltr">{esc(settings.vision_model)}</span><br>'
            f'احتياطي OpenRouter: <span class="ltr">{esc(settings.openrouter_text_models[0] if settings.openrouter_text_models else "—")}</span></div>',
            unsafe_allow_html=True,
        )
    return mode, use_da


def input_panel(mode: str, use_da: bool) -> None:
    if mode == MODE_DEMO:
        st.markdown("#### وضع العرض الآمن للمناقشة")
        st.caption("قضايا مخزّنة مسبقاً تُحمَّل من ChromaDB فوراً دون إنترنت ودون أي استدعاء لنموذج لغوي.")
        case_id = st.selectbox("اختر القضية", list(DEMO_CASES), format_func=lambda cid: DEMO_CASES[cid], key="demo_case")
        if st.button("📂 تحميل القضية", type="primary", key="load_demo"):
            try:
                state, source = load_demo_case(case_id)
            except KeyError:
                st.error("القضية غير موجودة في الذاكرة المؤقتة.")
                return
            set_result(state, cached_status(True), source, True)
            st.toast("حُمّلت القضية من الذاكرة المؤقتة.", icon="📂")
        return

    if not live_access_granted():
        st.markdown("#### التحليل الحي مقفل")
        st.info(
            "التحليل الحي يستهلك حصص مفاتيح النماذج المجانية، لذا يتطلب رمز وصول. أدخل الرمز في الشريط "
            "الجانبي، أو جرّب «وضع العرض الآمن للمناقشة» المتاح للجميع."
        )
        return

    if mode == MODE_UPLOAD:
        st.markdown("#### رفع صورة مع الادعاء")
        uploaded = st.file_uploader("الصورة", type=["jpg", "jpeg", "png", "webp", "gif", "bmp", "tif", "tiff"], key="upload_file")
        claim = st.text_area("نص الادعاء", key="upload_claim", height=90, placeholder="مثال: صورة لحريق في مصفاة النفط اليوم وسط أمطار غزيرة")
    else:
        st.markdown("#### تحليل رابط منشور")
        uploaded = None
        url = st.text_input("رابط المنشور أو المقال", key="post_url", placeholder="https://")
        claim = st.text_area("نص الادعاء (اختياري؛ يُستخرج من الصفحة إن تُرك فارغاً)", key="url_claim", height=80)
    c1, c2 = st.columns(2)
    claimed_date = c1.date_input("التاريخ المزعوم (اختياري)", value=None, key="claimed_date")
    claimed_place = c2.text_input("المكان المزعوم (اختياري)", key="claimed_place")
    image_role = st.selectbox(
        "دور الصورة في المنشور",
        list(IMAGE_ROLE_CHOICES),
        format_func=lambda key: IMAGE_ROLE_CHOICES[key],
        key="image_role",
        help="اتركه «تلقائي» ليحدده تحليل الموقف. اختر يدوياً إذا كنت تعرف دور الصورة، فيُبنى عليه اختيار الفحوص.",
    )
    image_check = st.checkbox(
        "افحص الصورة أيضاً (أبطأ)",
        value=False,
        key="image_check",
        help="دون هذا الخيار يُتحقق من النص وحده ويُتتبَّع الخبر في المصادر المفتوحة؛ معه تُفحص الصورة: هل هي مولّدة أو معدّلة، وهل تعود فعلاً لهذا الخبر.",
    )
    if not st.button("🔎 بدء التحقيق", type="primary", key="start"):
        return

    get_cache_manager()
    ingestor = get_ingestor()
    date_text = claimed_date.isoformat() if claimed_date else None
    try:
        with st.spinner("جارٍ استيعاب الصورة وتنقيتها…"):
            if mode == MODE_UPLOAD:
                if uploaded is None or not claim.strip():
                    st.warning("ارفع صورة واكتب نص الادعاء أولاً.")
                    return
                state = ingestor.ingest_from_upload(save_upload(uploaded), with_claim_context(claim, date_text, claimed_place))
            else:
                if not url.strip():
                    st.warning("أدخل رابط المنشور أولاً.")
                    return
                custom = with_claim_context(claim, date_text, claimed_place) if claim.strip() else None
                state = ingestor.ingest_from_url(url, custom)
    except IngestionError as exc:
        st.error(ingestion_error_message(url if mode == MODE_URL else "", exc))
        return
    except Exception as exc:
        logger.exception("Unexpected ingestion failure")
        st.error(f"خطأ غير متوقع أثناء استيعاب المدخل: {type(exc).__name__}: {exc}")
        return
    state["user_image_role"] = image_role or None
    state["image_check"] = bool(image_check)
    run_live_investigation(state, use_da)  # type: ignore[arg-type]


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-title">🔎 منصة التحقق الجنائي الرقمي</div>'
        '<div class="hero-sub">تحقق متعدد الوكلاء من الخبر كاملاً: صحة النص (الحقائق فقط)، وهل الصورة مولّدة أو معدّلة، وهل تخص الخبر، ثم مصفوفة أدلة بقواعد ثابتة يراجعها فريق أحمر ونسبة خطورة بأوزان معلنة.</div>',
        unsafe_allow_html=True,
    )
    mode, use_da = sidebar()
    get_cache_manager()
    with st.container():
        input_panel(mode, use_da)
    st.divider()
    render_result()


main()
