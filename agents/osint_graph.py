"""OSINT as a subgraph of parallel steps, run as one node of the main graph.

The main graph keeps one OSINT node (one edge into the red team), so no join can wait for an
agent the situation analysis did not select. Inside the node:

    plan ──(image check)──► search_ar │ search_en │ gdelt │ image_text │ factcheck ──► image_merge
         └──(text only)───► search_ar │ search_en │ gdelt │ link_origin             ──► text_merge

``plan`` makes one search plan that every step shares. Each step catches its own failure and
returns its part; the merge fails only when every search failed. Both merges write
``osint_report`` (``mode`` "image" or "text").
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Annotated, Callable, Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents import failed_report
from agents import osint_agent as osint
from agents import text_osint
from core.state import InvestigationState

logger = logging.getLogger(__name__)

PLAN_NODE = "osint_plan"
IMAGE_MERGE_NODE = "osint_image_merge"
TEXT_MERGE_NODE = "osint_text_merge"
IMAGE_STEPS = ("search_ar", "search_en", "gdelt", "image_text", "factcheck")
TEXT_STEPS = ("search_ar", "search_en", "gdelt", "link_origin")
# Node names are prefixed so the progress page can tell them from the main graph's nodes.
STEP_NODE = {name: f"osint_{name}" for name in sorted(set(IMAGE_STEPS) | set(TEXT_STEPS))}


def _merge_parts(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    return {**(left or {}), **(right or {})}


class OsintState(TypedDict, total=False):
    inv: Dict[str, Any]          # the investigation state, read only
    planned: Dict[str, Any]      # output of plan_step
    parts: Annotated[Dict[str, Any], _merge_parts]
    out: Dict[str, Any]          # update returned to the main graph


def _image_mode(s: OsintState) -> bool:
    return bool(s["inv"].get("image_check", True))


def _plan(s: OsintState) -> Dict[str, Any]:
    return {"planned": osint.plan_step(s["inv"], "image" if _image_mode(s) else "story")}


def _claimed(s: OsintState) -> Any:
    return osint.parse_date(s["planned"].get("claimed_event_date"))


STEP_FUNCS: Dict[str, Callable[[OsintState], Dict[str, Any]]] = {
    "search_ar": lambda s: osint.search_step(osint.plan_from(s["planned"]), "ar", include_images=_image_mode(s)),
    "search_en": lambda s: osint.search_step(osint.plan_from(s["planned"]), "en", include_images=_image_mode(s)),
    "gdelt": lambda s: osint.gdelt_step(osint.plan_from(s["planned"]), _claimed(s)),
    "image_text": lambda s: osint.image_text_step(s["inv"], _claimed(s)),
    "factcheck": lambda s: osint.factcheck_step(s["inv"], s["planned"]["claim"]),
    "link_origin": lambda s: text_osint.link_origin_step(s["inv"]),
}


def _step(name: str) -> Callable[[OsintState], Dict[str, Any]]:
    func = STEP_FUNCS[name]

    def node(s: OsintState) -> Dict[str, Any]:
        try:
            part = func(s)
        except Exception as exc:
            logger.exception("OSINT step %s failed", name)
            part = {"failed": True, "errors": [f"osint {name}: {type(exc).__name__}: {str(exc)[:160]}"]}
        return {"parts": {name: part}}

    return node


def _merge(builder: Callable[..., Dict[str, Any]]) -> Callable[[OsintState], Dict[str, Any]]:
    def node(s: OsintState) -> Dict[str, Any]:
        try:
            return {"out": builder(s["inv"], s["planned"], s.get("parts") or {})}
        except Exception as exc:
            logger.exception("OSINT merge failed")
            return {"out": {"osint_report": failed_report("osint", exc), "errors": [f"osint: {type(exc).__name__}: {exc}"]}}

    return node


def _route(s: OsintState) -> List[str]:
    return [STEP_NODE[n] for n in (IMAGE_STEPS if _image_mode(s) else TEXT_STEPS)]


@lru_cache(maxsize=1)
def build_osint_graph() -> CompiledStateGraph:
    graph = StateGraph(OsintState)
    graph.add_node(PLAN_NODE, _plan)
    for name, node_name in STEP_NODE.items():
        graph.add_node(node_name, _step(name))
    graph.add_node(IMAGE_MERGE_NODE, _merge(osint.image_report))
    graph.add_node(TEXT_MERGE_NODE, _merge(text_osint.story_report))
    graph.add_edge(START, PLAN_NODE)
    graph.add_conditional_edges(PLAN_NODE, _route, list(STEP_NODE.values()))
    # Each merge waits for its own mode's steps; only one mode runs per investigation.
    graph.add_edge([STEP_NODE[n] for n in IMAGE_STEPS], IMAGE_MERGE_NODE)
    graph.add_edge([STEP_NODE[n] for n in TEXT_STEPS], TEXT_MERGE_NODE)
    graph.add_edge(IMAGE_MERGE_NODE, END)
    graph.add_edge(TEXT_MERGE_NODE, END)
    return graph.compile()


def run_osint(state: InvestigationState) -> Dict[str, Any]:
    """Run the subgraph and return the main-graph update (``osint_report`` and logs)."""
    result = build_osint_graph().invoke({"inv": dict(state), "parts": {}})
    return result.get("out") or {"osint_report": failed_report("osint", RuntimeError("OSINT produced no report"))}
