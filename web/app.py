"""Flask web interface for the verification pipeline (Arabic, right-to-left).

Run with:  python -m web.app   (port from WEB_PORT, default 8600)

Pages: home (what the system checks), investigate (input form), a live progress page per
job, the result page, and the method page (the risk formula and its weights). The
Streamlit app (app.py) stays available as a fallback; both use the same pipeline and the
same view-model (``exporter.pdf_generator.build_report_context``).
"""

from __future__ import annotations

import hmac
import logging
import os
import re
import secrets
import uuid
from pathlib import Path
from urllib.parse import urlparse
from typing import Any, Dict, Optional

from flask import Flask, abort, jsonify, make_response, redirect, render_template, request, send_file, session, url_for
from markupsafe import Markup, escape

from config import get_settings
from core.risk import AXES
from exporter.pdf_generator import build_report_context, generate_pdf_report, is_pdf
from web import i18n, jobs

logger = logging.getLogger(__name__)

ACCESS_CODE = os.getenv("APP_ACCESS_CODE", "").strip()
UPLOAD_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
IMAGE_ROLES: Dict[str, str] = {
    "": "يحدده تحليل الموقف",
    "documentary": "توثيقية: دليل على الحدث نفسه",
    "illustrative": "توضيحية أو رمزية",
    "identification": "تعريفية: صورة شخص أو منتج",
}
# Page colour in the light theme; the result page takes its verdict's colour instead.
PAGE_TONES = {"home": "cobalt", "investigate": "signal", "method": "lime", "running": "signal"}
VERDICT_TONES = {
    "Authentic": "authentic",
    "Out-of-Context": "context",
    "Digitally Manipulated": "edited",
    "AI-Generated": "synthetic",
    "False Claim": "false",
    "Inconclusive": "unsure",
}

app = Flask(__name__, root_path=str(Path(__file__).resolve().parent), template_folder="templates", static_folder="static")
app.config.update(
    SECRET_KEY=os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32),
    MAX_CONTENT_LENGTH=25 * 1024 * 1024,
    SESSION_COOKIE_SAMESITE="Lax",
    JSON_AS_ASCII=False,
)


def live_access_granted() -> bool:
    """Live analysis spends the owner's free API quota; on a public deployment it needs a code."""
    if not ACCESS_CODE:
        return True
    entered = str(session.get("access_code") or "")
    return hmac.compare_digest(entered.encode("utf-8"), ACCESS_CODE.encode("utf-8"))


@app.template_filter("safe_url")
def safe_url(value: Any) -> str:
    """Only http(s) links are rendered as links."""
    target = str(value or "").strip()
    return target if target.lower().startswith(("http://", "https://")) else ""


@app.template_filter("words")
def words(value: Any) -> Markup:
    """Wrap each word in a span so headlines can move word by word (Arabic letters stay joined)."""
    return Markup(" ".join(f'<span class="w"><span class="wi">{escape(w)}</span></span>' for w in str(value).split()))


@app.template_filter("tr")
def tr_filter(value: Any) -> str:
    """English for a fixed Arabic label when the page is in English (web/i18n.py)."""
    return i18n.tr(value)


@app.context_processor
def globals_for_templates() -> Dict[str, Any]:
    lang = i18n.current_lang()
    return {
        "access_required": bool(ACCESS_CODE),
        "access_ok": live_access_granted(),
        "lang": lang,
        "text_dir": "ltr" if lang == "en" else "rtl",
        "t": i18n.t,
    }


@app.get("/lang/<code>")
def set_language(code: str) -> Any:
    """Switch the interface language and go back to the same page (same site only)."""
    target = request.referrer or ""
    parsed = urlparse(target)
    back = parsed.path + (f"?{parsed.query}" if parsed.query else "") if parsed.netloc == request.host else url_for("home")
    response = make_response(redirect(back or url_for("home")))
    if code in i18n.LANGS:
        response.set_cookie(i18n.COOKIE, code, max_age=365 * 24 * 3600, samesite="Lax")
    return response


# Pages ------------------------------------------------------------------------------------


@app.get("/")
def home() -> str:
    return render_template("home.html", page="home", tone=PAGE_TONES["home"], axes=AXES)


@app.get("/method")
def method() -> str:
    return render_template("method.html", page="method", tone=PAGE_TONES["method"], axes=AXES)


@app.get("/investigate")
def investigate() -> str:
    return render_template(
        "investigate.html",
        page="investigate",
        tone=PAGE_TONES["investigate"],
        demo_cases=jobs.DEMO_CASES,
        roles=IMAGE_ROLES,
        error=request.args.get("error"),
        mode=request.args.get("mode", "url"),
    )


@app.post("/access")
def access() -> Any:
    session["access_code"] = request.form.get("access_code", "")
    return redirect(url_for("investigate"))


@app.post("/investigate")
def start_investigation() -> Any:
    mode = request.form.get("mode", "url")
    if not live_access_granted():
        return redirect(url_for("investigate", mode=mode, error="التحليل الحي يحتاج رمز الوصول."))
    upload_path: Optional[Path] = None
    if mode == "upload":
        uploaded = request.files.get("image")
        suffix = Path(uploaded.filename or "").suffix.lower() if uploaded else ""
        if not uploaded or suffix not in UPLOAD_SUFFIXES:
            return redirect(url_for("investigate", mode=mode, error="اختر صورة بصيغة JPG أو PNG أو WEBP."))
        folder = get_settings().temp_workspace_path / "_uploads"
        folder.mkdir(parents=True, exist_ok=True)
        upload_path = folder / f"{uuid.uuid4().hex}{suffix}"
        uploaded.save(upload_path)
    try:
        job = jobs.start_job(
            upload_path=upload_path,
            url=request.form.get("url", "") if mode == "url" else "",
            claim=request.form.get("claim", ""),
            claimed_date=request.form.get("claimed_date") or None,
            claimed_place=request.form.get("claimed_place", ""),
            image_role=request.form.get("image_role", "") if request.form.get("image_role", "") in IMAGE_ROLES else "",
            use_red_team=request.form.get("red_team") == "on",
            image_check=request.form.get("image_check") == "on",
            refresh_cache=request.form.get("refresh_cache") == "on",
        )
    except ValueError as exc:
        return redirect(url_for("investigate", mode=mode, error=str(exc)))
    except Exception as exc:
        logger.exception("Could not start an investigation")
        return redirect(url_for("investigate", mode=mode, error=f"خطأ غير متوقع: {type(exc).__name__}"))
    return redirect(url_for("running", job_id=job.job_id))


@app.post("/demo")
def demo() -> Any:
    try:
        job = jobs.load_demo_job(request.form.get("case_id", ""))
    except KeyError:
        return redirect(url_for("investigate", mode="demo", error="القضية المحفوظة غير موجودة."))
    return redirect(url_for("result", job_id=job.job_id))


@app.get("/case/<job_id>")
def running(job_id: str) -> Any:
    job = _job_or_404(job_id)
    if job.state == "done":
        return redirect(url_for("result", job_id=job_id))
    return render_template("running.html", page="running", tone=PAGE_TONES["running"], job=job.public())


@app.get("/api/jobs/<job_id>")
def job_status(job_id: str) -> Any:
    job = _job_or_404(job_id)
    data = job.public()
    lang = i18n.current_lang()
    for node in data["nodes"]:
        node["label"] = i18n.translate(node["label"], lang)
    data["log"] = [{**entry, "text": i18n.translate(entry["text"], lang)} for entry in data["log"]]
    if data.get("error"):
        data["error"] = i18n.translate(data["error"], lang)
    data["tone"] = VERDICT_TONES.get(data["verdict"] or "", "unsure")
    data["result_url"] = url_for("result", job_id=job_id)
    return jsonify(data)


@app.get("/case/<job_id>/result")
def result(job_id: str) -> Any:
    job = _job_or_404(job_id)
    if job.state != "done" or not job.result:
        return redirect(url_for("running", job_id=job_id))
    ctx = build_report_context(job.result)
    tone = VERDICT_TONES.get(ctx["verdict"]["category"], "unsure")
    return render_template("result.html", page="result", tone=tone, ctx=ctx, job=job.public(), job_id=job_id)


@app.get("/case/<job_id>/report")
def report(job_id: str) -> Any:
    job = _job_or_404(job_id)
    if not job.result:
        abort(404)
    data = generate_pdf_report(job.result)  # type: ignore[arg-type]
    case_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(job.result.get("case_id") or "case"))
    pdf = is_pdf(data)
    path = get_settings().temp_workspace_path / "_reports" / f"{case_id}.{'pdf' if pdf else 'html'}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return send_file(
        path,
        mimetype="application/pdf" if pdf else "text/html",
        as_attachment=True,
        download_name=f"forensic_report_{case_id}.{'pdf' if pdf else 'html'}",
    )


def _job_or_404(job_id: str) -> jobs.Job:
    job = jobs.get_job(job_id) if re.fullmatch(r"[0-9a-f]{32}", job_id) else None
    if job is None:
        abort(404)
    return job


@app.errorhandler(404)
def not_found(_: Any) -> Any:
    return render_template("missing.html", page="missing", tone="signal"), 404


@app.errorhandler(413)
def too_large(_: Any) -> Any:
    return redirect(url_for("investigate", mode="upload", error="الصورة أكبر من 25 ميغابايت."))


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    jobs.warm_up()
    port = int(os.getenv("WEB_PORT", "8600"))
    app.run(host=os.getenv("WEB_HOST", "127.0.0.1"), port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
