"""Every report the UI shows survives a cache round trip (no embedding model or Chroma needed)."""

from __future__ import annotations

from core.cache_manager import ForensicCacheManager


def test_all_reports_round_trip() -> None:
    state = {
        "case_id": "c1",
        "claim_text": "x",
        "case_context": {"image_role": "documentary"},
        "forensics_report": {"status": "completed"},
        "osint_report": {"status": "completed"},
        "claim_report": {"status": "completed", "overall": "supported"},
        "final_verdict": {"category": "Authentic"},
    }
    restored = ForensicCacheManager._deserialize(ForensicCacheManager._serialize(state))
    for key in ("case_context", "forensics_report", "osint_report", "claim_report"):
        assert restored[key] == state[key], key
