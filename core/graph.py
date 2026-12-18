"""LangGraph orchestration: cache lookup -> situation analysis -> relevant evidence agents
-> red team -> rule-based decision -> report.

    START -> cache_lookup --(hit)--> END
                         --(miss)--> context_node
             -> the agents it selected among forensics_node | osint_node | claim_node
                (one superstep)
             -> red_team_node (optional) -> decision_node -> report_node -> END

``build_forensic_graph(use_devils_advocate=False)`` removes exactly one node, the red team,
for the ablation study (the flag keeps its historical name); ``use_context_analysis=False``
removes the situation analysis and runs every agent, so its effect can be measured the same
way; ``use_cache=False`` skips the lookup and the save so benchmark runs bypass the cache.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Union

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents import failed_report, get_shared_cache_manager
from agents.claim_agent import claim_agent
from agents.context_agent import IMAGE_NOT_REQUESTED_AR, context_agent, skipped_report
from agents.decision import decision_agent, red_team_agent, report_agent
from agents.forensics_agent import forensics_agent
from agents.osint_agent import osint_agent
from core.cache_manager import ForensicCacheManager
from core.state import InvestigationState, Verdict, make_final_verdict

logger = logging.getLogger(__name__)

CACHE_NODE = "cache_lookup"
CONTEXT_NODE = "context_node"
FORENSICS_NODE = "forensics_node"
OSINT_NODE = "osint_node"
CLAIM_NODE = "claim_node"
RED_TEAM_NODE = "red_team_node"
DECISION_NODE = "decision_node"
REPORT_NODE = "report_node"
PARALLEL_NODES: List[str] = [FORENSICS_NODE, OSINT_NODE, CLAIM_NODE]
AGENT_NODES: Dict[str, str] = {
    "forensics": FORENSICS_NODE,
    "osint": OSINT_NODE,
    "claim": CLAIM_NODE,
}


def graph_node_names(use_devils_advocate: bool = True, use_context_analysis: bool = True) -> List[str]:
    """Node names in execution order, for UIs that draw the graph."""
    head = [CACHE_NODE] + ([CONTEXT_NODE] if use_context_analysis else [])
    tail = ([RED_TEAM_NODE] if use_devils_advocate else []) + [DECISION_NODE, REPORT_NODE]
    return [*head, *PARALLEL_NODES, *tail]


def selected_agent_nodes(case_context: Dict[str, Any]) -> List[str]:
    """Agent nodes the situation analysis chose to run (all of them if it chose none)."""
    chosen = [AGENT_NODES[name] for name in case_context.get("checks_run", []) if name in AGENT_NODES]
    return chosen or list(PARALLEL_NODES)


# Keys copied from a cached investigation into the current one; identity keys (case_id,
# claim, paths, source) stay those of the current submission.
_CACHED_KEYS = (
    "case_context",
    "forensics_report",
    "osint_report",
    "claim_report",
    "evidence_items",
    "red_team_challenges",
    "decision",
    "final_verdict",
    "diff_image_path",
    "copy_image_path",
    "is_demo_fixture",
)


def cache_lookup(state: InvestigationState, *, use_cache: bool = True) -> Dict[str, Any]:
    """Entry node: compute the pHash and, when enabled, serve a stored investigation."""
    updates: Dict[str, Any] = {"cache_hit": False}
    image_path = Path(state["image_path"])
    try:
        updates["image_phash"] = ForensicCacheManager.compute_phash(image_path)
    except Exception as exc:
        logger.warning("pHash computation failed: %s", exc)
        updates["errors"] = [f"cache_lookup: pHash failed: {type(exc).__name__}: {exc}"]
        return updates
    if not use_cache:
        updates["evidence_log"] = ["cache: lookup bypassed (use_cache=False)"]
        return updates
    try:
        cached = get_shared_cache_manager().check_cache(
            image_path,
            state["claim_text"],
            image_check=bool(state.get("image_check", True)),
            reverse_search=bool(state.get("reverse_search_consent")),
        )
    except Exception as exc:
        logger.warning("Cache lookup failed, continuing as a miss: %s", exc)
        updates["errors"] = [f"cache_lookup: {type(exc).__name__}: {exc}"]
        return updates
    if cached is None:
        return updates
    updates["cache_hit"] = True
    for key in _CACHED_KEYS:
        if key in cached:
            updates[key] = cached[key]
    updates["evidence_log"] = list(cached.get("evidence_log", []))[-1:]
    return updates


def route_after_cache_to_context(state: InvestigationState) -> str:
    """END on a cache hit, otherwise the situation analysis."""
    return END if state.get("cache_hit") else CONTEXT_NODE


def route_after_cache_to_agents(state: InvestigationState) -> Union[str, List[str]]:
    """Without situation analysis: END on a cache hit, otherwise every evidence agent."""
    return END if state.get("cache_hit") else list(PARALLEL_NODES)


def route_after_context(state: InvestigationState) -> List[str]:
    """Fan out to the agents the situation analysis selected."""
    return selected_agent_nodes(state.get("case_context") or {})


def _forensics_on_request(state: InvestigationState) -> Dict[str, Any]:
    """Pixel forensics runs only when the user asked for the image check (also without context)."""
    if not state.get("image_check", True):
        return {"forensics_report": skipped_report("forensics", IMAGE_NOT_REQUESTED_AR)}
    return forensics_agent(state)


def _guard(name: str, report_key: str, func: Callable[[InvestigationState], Dict[str, Any]]) -> Callable[[InvestigationState], Dict[str, Any]]:
    """Last line of defence: an agent that raises still returns a failed report."""

    def node(state: InvestigationState) -> Dict[str, Any]:
        try:
            return func(state)
        except Exception as exc:
            logger.exception("Node %s raised", name)
            return {report_key: failed_report(name, exc), "errors": [f"{name}: {type(exc).__name__}: {exc}"]}

    node.__name__ = name
    return node


def build_forensic_graph(
    use_devils_advocate: bool = True,
    use_cache: bool = True,
    use_context_analysis: bool = True,
    refresh_cache: bool = False,
) -> CompiledStateGraph:
    """Compile the investigation graph.

    ``use_devils_advocate=False`` drops the red team, so no evidence is downgraded (ablation).
    ``use_cache=False`` neither reads nor writes the case cache (benchmark runs).
    ``use_context_analysis=False`` skips the situation analysis and runs every agent (ablation).
    ``refresh_cache=True`` skips the lookup but still stores the new verdict, replacing the old one.
    """
    graph = StateGraph(InvestigationState)

    def cache_node(state: InvestigationState) -> Dict[str, Any]:
        return cache_lookup(state, use_cache=use_cache and not refresh_cache)

    def decision_node(state: InvestigationState) -> Dict[str, Any]:
        try:
            return decision_agent(state, use_red_team=use_devils_advocate)
        except Exception as exc:
            logger.exception("Decision node raised")
            return {
                "final_verdict": dict(
                    make_final_verdict(
                        Verdict.INCONCLUSIVE.value,
                        50,
                        0.0,
                        "الحكم: غير حاسمة.\n\nتعذّر حساب الحكم بسبب خطأ تقني غير متوقع.",
                    )
                ),
                "errors": [f"decision: {type(exc).__name__}: {exc}"],
            }

    def report_node(state: InvestigationState) -> Dict[str, Any]:
        try:
            return report_agent(state, persist_to_cache=use_cache)
        except Exception as exc:
            logger.exception("Report node raised")
            return {"errors": [f"report: {type(exc).__name__}: {exc}"]}

    graph.add_node(CACHE_NODE, cache_node)
    graph.add_node(FORENSICS_NODE, _guard("forensics", "forensics_report", _forensics_on_request))
    graph.add_node(OSINT_NODE, _guard("osint", "osint_report", osint_agent))
    graph.add_node(CLAIM_NODE, _guard("claim", "claim_report", claim_agent))
    graph.add_node(DECISION_NODE, decision_node)
    graph.add_node(REPORT_NODE, report_node)

    graph.add_edge(START, CACHE_NODE)
    if use_context_analysis:
        graph.add_node(CONTEXT_NODE, context_agent)
        graph.add_conditional_edges(CACHE_NODE, route_after_cache_to_context, [CONTEXT_NODE, END])
        graph.add_conditional_edges(CONTEXT_NODE, route_after_context, list(PARALLEL_NODES))
    else:
        graph.add_conditional_edges(CACHE_NODE, route_after_cache_to_agents, [*PARALLEL_NODES, END])

    # One edge per agent rather than a single join over all four: when only some agents are
    # selected, a join would wait forever for the others. The selected agents run in the same
    # superstep, so the next node still runs exactly once, after all of them.
    after_agents = RED_TEAM_NODE if use_devils_advocate else DECISION_NODE
    if use_devils_advocate:
        graph.add_node(RED_TEAM_NODE, red_team_agent)
        graph.add_edge(RED_TEAM_NODE, DECISION_NODE)
    for node in PARALLEL_NODES:
        graph.add_edge(node, after_agents)
    graph.add_edge(DECISION_NODE, REPORT_NODE)
    graph.add_edge(REPORT_NODE, END)
    return graph.compile()


@lru_cache(maxsize=8)
def _compiled_graph(use_devils_advocate: bool, use_cache: bool, use_context_analysis: bool) -> CompiledStateGraph:
    return build_forensic_graph(
        use_devils_advocate=use_devils_advocate,
        use_cache=use_cache,
        use_context_analysis=use_context_analysis,
    )


def run_investigation(
    initial_state: InvestigationState,
    *,
    use_devils_advocate: bool = True,
    use_cache: bool = True,
    use_context_analysis: bool = True,
) -> InvestigationState:
    """Run the full pipeline and always return a state with a ``final_verdict``."""
    try:
        result = _compiled_graph(use_devils_advocate, use_cache, use_context_analysis).invoke(initial_state)
        return InvestigationState(**result)  # type: ignore[typeddict-item]
    except Exception as exc:
        logger.exception("Investigation %s failed", initial_state.get("case_id"))
        state: Dict[str, Any] = dict(initial_state)
        state["errors"] = list(state.get("errors", [])) + [f"graph: {type(exc).__name__}: {exc}"]
        state["final_verdict"] = dict(
            make_final_verdict(
                Verdict.INCONCLUSIVE.value,
                50,
                0.0,
                "الحكم: غير حاسمة.\n\nتوقف خط التحليل بسبب خطأ تقني قبل اكتماله، فلا يمكن إصدار حكم.",
            )
        )
        return InvestigationState(**state)  # type: ignore[typeddict-item]
