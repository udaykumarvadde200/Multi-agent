"""LangGraph 10-agent parallel StateGraph assembly, routing logic, and FastAPI runner entrypoints."""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.agents.budget_agent import budget_agent
from src.agents.critic_agent import critic_agent
from src.agents.destination_discovery_agent import destination_discovery_agent
from src.agents.final_agent import final_agent
from src.agents.flight_agent import flight_agent
from src.agents.hitl_agent import (
    clarify_details_node,
    human_approval_agent,
    select_attractions_node,
    select_flight_node,
    select_hotel_node,
    should_clarify_details,
)
from src.agents.hotel_agent import hotel_agent
from src.agents.itinerary_agent import itinerary_agent
from src.agents.normalize_constraints import normalize_constraints_node
from src.agents.price_research_agent import price_research_agent
from src.agents.supervisor_agent import AGENT_ORDER, guardrail_blocked_agent, supervisor_agent
from src.agents.transport_agent import transport_agent
from src.agents.weather_agent import weather_agent
from src.database import get_travel_graph
from src.llm import logger
from src.route_planner import route_planner_node
from src.state import TravelState, _empty_constraints

PARALLEL_SPECIALISTS = [
    "flight_agent",
    "hotel_agent",
    "destination_agent",
    "weather_agent",
]

ROUTE_MAP = {
    "clarify_details": "clarify_details",
    "guardrail_blocked": "guardrail_blocked",
    "flight_agent": "flight_agent",
    "hotel_agent": "hotel_agent",
    "destination_agent": "destination_agent",
    "weather_agent": "weather_agent",
    "budget_agent": "budget_agent",
    "itinerary_agent": "itinerary_agent",
}

MAX_ITINERARY_REVISIONS = int(os.getenv("MAX_ITINERARY_REVISIONS", "2"))
MAX_CRITIC_REVISIONS = int(os.getenv("MAX_CRITIC_REVISIONS", "2"))
GRAPH_RECURSION_LIMIT = int(os.getenv("GRAPH_RECURSION_LIMIT", "45"))


def _selected_agents(state: TravelState) -> list[str]:
    selected = state.get("selected_agents", [])
    return [agent for agent in AGENT_ORDER if agent in selected]


def specialist_join(state: TravelState) -> dict[str, Any]:
    """Fan-in barrier after parallel specialist agents complete."""
    return {}


def route_from_supervisor(state: TravelState) -> str:
    if not state.get("guardrail_allowed", True):
        return "guardrail_blocked"
    return "normalize_constraints"


def route_after_normalize(state: TravelState) -> str | list[str]:
    selected = _selected_agents(state)
    parallel = [agent for agent in PARALLEL_SPECIALISTS if agent in selected]
    if "hotel_agent" in selected and "destination_agent" not in parallel:
        parallel.append("destination_agent")
    if parallel:
        return parallel
    if "budget_agent" in selected:
        return "budget_agent"
    return "itinerary_agent"


def route_from_normalize(state: TravelState) -> str | list[str]:
    if should_clarify_details(state):
        return "clarify_details"
    return route_after_normalize(state)


def route_after_specialists(state: TravelState) -> str:
    selected = _selected_agents(state)
    if "hotel_agent" in selected or "destination_agent" in selected or state.get("attraction_options") or state.get("hotel_options"):
        return "route_agent"
    if "budget_agent" in selected:
        return "budget_agent"
    return "itinerary_agent"


def route_after_transport(state: TravelState) -> str:
    if state.get("pending_price_requests"):
        return "price_research_agent"
    selected = _selected_agents(state)
    if "budget_agent" in selected or state.get("selected_flight") or state.get("selected_hotel"):
        return "budget_agent"
    return "itinerary_agent"


def route_after_select_flight(state: TravelState) -> str:
    selected = _selected_agents(state)
    if "budget_agent" in selected or state.get("selected_hotel"):
        return "budget_agent"
    return "itinerary_agent"


def route_after_select_hotel(state: TravelState) -> str:
    hotel_segments = state.get("hotel_segments") or []
    selected_hotels = state.get("selected_hotels") or {}
    if len(hotel_segments) > 1:
        for seg in hotel_segments:
            seg_id = str(seg.get("segment_id") or "")
            if seg_id and seg_id not in selected_hotels and (seg.get("options") or []):
                return "select_hotel"
    return "route_agent"


def route_after_critic(state: TravelState) -> str:
    # Do not hijack user-initiated feedback revisions back into full specialist re-runs;
    # return the revised draft (with any Critic warnings displayed) straight to human approval.
    if str(state.get("approval_action") or "").strip().lower() == "revise":
        return "human_approval"
    report = state.get("validation_results") or {}
    status = str(report.get("status") or "passed")
    rev_count = int(state.get("revision_count") or 0)
    if status != "revision_required" or rev_count > MAX_CRITIC_REVISIONS:
        return "human_approval"
    targets = list(state.get("revision_targets") or report.get("revision_targets") or [])
    valid_routes = {
        "destination_agent",
        "flight_agent",
        "hotel_agent",
        "route_agent",
        "transport_agent",
        "budget_agent",
        "itinerary_agent",
    }
    for target in targets:
        if target in valid_routes:
            return target
    return "human_approval"


def route_after_human_approval(state: TravelState) -> str:
    if state.get("approved", False):
        return "final_agent"
    action = str(state.get("approval_action") or "").strip().lower()
    if action == "change_flight" and state.get("flight_options"):
        return "select_flight"
    if action == "change_attractions" and (state.get("attraction_options") or state.get("discovered_attractions")):
        return "select_attractions"
    if action == "change_hotel" and (state.get("hotel_options") or state.get("hotel_segments")):
        return "select_hotel"
    if int(state.get("revision_attempts") or 0) <= MAX_ITINERARY_REVISIONS:
        return "itinerary_agent"
    return "final_agent"


# =========================
# Build 10-Agent Parallel Graph
# =========================
graph = StateGraph(TravelState)

graph.add_node("supervisor", supervisor_agent)
graph.add_node("normalize_constraints", normalize_constraints_node)
graph.add_node("clarify_details", clarify_details_node)
graph.add_node("guardrail_blocked", guardrail_blocked_agent)
graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("destination_agent", destination_discovery_agent)
graph.add_node("weather_agent", weather_agent)
graph.add_node("specialist_join", specialist_join)
graph.add_node("route_agent", route_planner_node)
graph.add_node("transport_agent", transport_agent)
graph.add_node("price_research_agent", price_research_agent)
graph.add_node("budget_agent", budget_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("critic_agent", critic_agent)
graph.add_node("select_flight", select_flight_node)
graph.add_node("select_attractions", select_attractions_node)
graph.add_node("select_hotel", select_hotel_node)
graph.add_node("human_approval", human_approval_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges(
    "supervisor",
    route_from_supervisor,
    {
        "guardrail_blocked": "guardrail_blocked",
        "normalize_constraints": "normalize_constraints",
    },
)
graph.add_conditional_edges("normalize_constraints", route_from_normalize, ROUTE_MAP)
graph.add_edge("clarify_details", "normalize_constraints")

# Parallel specialist fan-out -> fan-in barrier
graph.add_edge("flight_agent", "specialist_join")
graph.add_edge("hotel_agent", "specialist_join")
graph.add_edge("destination_agent", "specialist_join")
graph.add_edge("weather_agent", "specialist_join")

graph.add_conditional_edges(
    "specialist_join",
    route_after_specialists,
    {
        "route_agent": "route_agent",
        "budget_agent": "budget_agent",
        "itinerary_agent": "itinerary_agent",
    },
)
graph.add_edge("route_agent", "transport_agent")
graph.add_conditional_edges(
    "transport_agent",
    route_after_transport,
    {
        "price_research_agent": "price_research_agent",
        "budget_agent": "budget_agent",
        "itinerary_agent": "itinerary_agent",
    },
)
graph.add_edge("price_research_agent", "budget_agent")
graph.add_edge("budget_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "critic_agent")

# Critic bounded revision loop -> Human Approval
graph.add_conditional_edges(
    "critic_agent",
    route_after_critic,
    {
        "destination_agent": "destination_agent",
        "flight_agent": "flight_agent",
        "hotel_agent": "hotel_agent",
        "route_agent": "route_agent",
        "transport_agent": "transport_agent",
        "budget_agent": "budget_agent",
        "itinerary_agent": "itinerary_agent",
        "human_approval": "human_approval",
    },
)

# HITL review + swap loops
graph.add_conditional_edges(
    "human_approval",
    route_after_human_approval,
    {
        "itinerary_agent": "itinerary_agent",
        "select_flight": "select_flight",
        "select_attractions": "select_attractions",
        "select_hotel": "select_hotel",
        "final_agent": "final_agent",
    },
)
graph.add_conditional_edges(
    "select_flight",
    route_after_select_flight,
    {
        "budget_agent": "budget_agent",
        "itinerary_agent": "itinerary_agent",
    },
)
graph.add_edge("select_attractions", "route_agent")
graph.add_conditional_edges(
    "select_hotel",
    route_after_select_hotel,
    {
        "select_hotel": "select_hotel",
        "route_agent": "route_agent",
    },
)
graph.add_edge("final_agent", END)
graph.add_edge("guardrail_blocked", END)


# =========================
# FastAPI-facing helpers & runners
# =========================
def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        return None
    first_interrupt = interrupts[0]
    payload = getattr(first_interrupt, "value", first_interrupt)
    return payload if isinstance(payload, dict) else {"value": payload}


def _serialize_result(
    result: dict[str, Any],
    thread_id: str,
    latency_seconds: float | None = None,
) -> dict[str, Any]:
    messages = result.get("messages", [])
    last_message = messages[-1].content if messages else ""
    answer = result.get("final_response") or last_message
    interrupt_payload = _interrupt_payload(result)
    interrupt_step = interrupt_payload.get("step") if interrupt_payload else None
    requires_clarification = interrupt_step == "clarify_details"
    requires_selection = interrupt_step in {"select_flight", "select_attractions", "select_hotel"}
    requires_approval = (
        interrupt_payload is not None
        and not requires_selection
        and not requires_clarification
    )

    if interrupt_payload and requires_approval:
        answer = interrupt_payload.get("draft_itinerary") or result.get("itinerary", "")

    return {
        "thread_id": thread_id,
        "answer": answer,
        "interrupt_step": interrupt_step,
        "interrupt_question": interrupt_payload.get("question", "") if interrupt_payload else "",
        "interrupt_options": interrupt_payload.get("options", []) if interrupt_payload else [],
        "interrupt_multi_select": bool((interrupt_payload or {}).get("multi_select", False)),
        "interrupt_segment_id": (interrupt_payload or {}).get("segment_id", ""),
        "interrupt_city": (interrupt_payload or {}).get("city", ""),
        "interrupt_fields": interrupt_payload.get("fields", []) if interrupt_payload else [],
        "interrupt_validation_errors": (
            interrupt_payload.get("validation_errors", []) if interrupt_payload else []
        ),
        "requires_clarification": requires_clarification,
        "requires_selection": requires_selection,
        "requires_approval": requires_approval,
        "can_change_flight": bool(
            (interrupt_payload or {}).get("can_change_flight", bool(result.get("flight_options")))
        ),
        "can_change_attractions": bool(
            (interrupt_payload or {}).get(
                "can_change_attractions",
                bool(result.get("attraction_options") or result.get("discovered_attractions")),
            )
        ),
        "can_change_hotel": bool(
            (interrupt_payload or {}).get(
                "can_change_hotel",
                bool(result.get("hotel_options") or result.get("hotel_segments")),
            )
        ),
        "approval_request": (
            interrupt_payload.get("approval_request", "")
            if interrupt_payload
            else result.get("approval_request", "")
        ),
        "flight_results": result.get("flight_results", ""),
        "flight_results_data": result.get("flight_results_data", {}),
        "hotel_results": result.get("hotel_results", ""),
        "hotel_results_data": result.get("hotel_results_data", {}),
        "weather_results": result.get("weather_results", ""),
        "budget_results": result.get("budget_results", ""),
        "budget_results_data": result.get("budget_results_data", {}),
        "destination_results": result.get("destination_results", {}),
        "destination_coordinates": result.get("destination_coordinates", {}),
        "attraction_options": result.get("attraction_options", []),
        "restaurant_options": result.get("restaurant_options", []),
        "route_results": result.get("route_results", {}),
        "transport_results": result.get("transport_results", {}),
        "price_research_results": result.get("price_research_results", {}),
        "itinerary_results": result.get("itinerary_results", {}),
        "validation_results": result.get("validation_results", {}),
        "agent_statuses": result.get("agent_statuses", {}),
        "errors": result.get("errors", []),
        "itinerary": (
            interrupt_payload.get("draft_itinerary", "")
            if interrupt_payload
            else result.get("itinerary", "")
        ),
        "selected_agents": result.get("selected_agents", []),
        "selected_flight": result.get("selected_flight", {}),
        "selected_attractions": result.get("selected_attractions", []),
        "attraction_clusters": result.get("attraction_clusters", []),
        "recommended_hotel_areas": result.get("recommended_hotel_areas", []),
        "city_segments": result.get("city_segments", []),
        "selected_hotel": result.get("selected_hotel", {}),
        "selected_hotels": result.get("selected_hotels", {}),
        "trip_constraints": result.get("trip_constraints", {}),
        "normalized_constraints": result.get("normalized_constraints", {}),
        "budget_summary": result.get("budget_summary", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "guardrail_allowed": result.get("guardrail_allowed", True),
        "guardrail_reason": result.get("guardrail_reason", ""),
        "approved": result.get("approved"),
        "human_feedback": result.get("human_feedback", ""),
        "revision_attempts": int(result.get("revision_attempts") or 0),
        "max_revisions": MAX_ITINERARY_REVISIONS,
        "revision_count": result.get("revision_count", 0),
        "llm_calls": result.get("llm_calls", 0),
        "latency_seconds": round(latency_seconds, 2) if latency_seconds is not None else None,
    }


def _assert_pending_interrupt_step(
    travel_graph: Any,
    config: dict[str, Any],
    expected_steps: set[str],
) -> None:
    """Verify the thread is paused at one of expected_steps before resuming."""
    snapshot = travel_graph.get_state(config)
    tasks = getattr(snapshot, "tasks", None) or ()
    current_step = None
    for task in tasks:
        interrupts = getattr(task, "interrupts", None) or ()
        if interrupts:
            val = getattr(interrupts[0], "value", interrupts[0])
            if isinstance(val, dict):
                current_step = val.get("step")
                break
    if current_step not in expected_steps:
        raise ValueError(
            f"Thread is not waiting on {sorted(expected_steps)} (current step: {current_step or 'none'})."
        )


def run_travel_agent(user_input: str, thread_id: str | None = None):
    """Start a new parallel 10-agent travel-planning run and pause at HITL approval."""
    started = time.perf_counter()
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": GRAPH_RECURSION_LIMIT,
    }
    travel_graph = get_travel_graph()

    result = travel_graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "trip_id": thread_id,
            "user_query": user_input,
            "guardrail_allowed": True,
            "guardrail_reason": "",
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "normalized_constraints": {},
            "supervisor_reasoning": "",
            "agent_statuses": {},
            "errors": [],
            "flight_results": "",
            "flight_results_data": {},
            "flight_options": [],
            "outbound_flight_options": [],
            "return_flight_options": [],
            "selected_flight": {},
            "city_segments": [],
            "destination_results": {},
            "destination_coordinates": {},
            "attraction_options": [],
            "discovered_attractions": [],
            "restaurant_options": [],
            "selected_attractions": [],
            "attraction_search_status": "",
            "attraction_search_error": "",
            "route_results": {},
            "attraction_clusters": [],
            "recommended_hotel_areas": [],
            "hotel_results": "",
            "hotel_results_data": {},
            "hotel_options": [],
            "hotel_segments": [],
            "selected_hotel": {},
            "selected_hotels": {},
            "hotel_search_signature": "",
            "weather_results": "",
            "transport_results": {},
            "price_research_results": {},
            "pending_price_requests": [],
            "budget_results": "",
            "budget_results_data": {},
            "budget_summary": {},
            "itinerary_results": {},
            "validation_results": {},
            "choose_cheapest": False,
            "clarify_attempts": 0,
            "reselection_attempts": 0,
            "reselection_attempted": False,
            "revision_attempts": 0,
            "revision_count": 0,
            "revision_targets": [],
            "approval_action": "",
            "itinerary": "",
            "approval_request": "",
            "approved": False,
            "human_feedback": "",
            "final_response": "",
            "llm_calls": 0,
        },
        config=config,
    )

    elapsed = time.perf_counter() - started
    logger.info(
        "[workflow] draft run thread=%s latency=%.2fs llm_calls=%s",
        thread_id[:12],
        elapsed,
        result.get("llm_calls", 0),
    )
    return _serialize_result(result, thread_id, latency_seconds=elapsed)


def resume_travel_clarification(thread_id: str, details: dict[str, Any]):
    """Resume a paused LangGraph thread with clarified trip details from the human."""
    started = time.perf_counter()
    if not thread_id:
        raise ValueError("thread_id is required to submit trip details.")

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": GRAPH_RECURSION_LIMIT,
    }
    travel_graph = get_travel_graph()
    _assert_pending_interrupt_step(travel_graph, config, {"clarify_details"})
    result = travel_graph.invoke(Command(resume={"details": details}), config=config)

    elapsed = time.perf_counter() - started
    logger.info(
        "[workflow] clarification thread=%s latency=%.2fs llm_calls=%s",
        thread_id[:12],
        elapsed,
        result.get("llm_calls", 0),
    )
    return _serialize_result(result, thread_id, latency_seconds=elapsed)


def resume_travel_selection(
    thread_id: str,
    choice_id: str = "",
    choice_ids: list[str] | None = None,
):
    """Resume a paused LangGraph thread with a user flight, attraction(s), or hotel selection."""
    started = time.perf_counter()
    if not thread_id:
        raise ValueError("thread_id is required to submit a selection.")

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": GRAPH_RECURSION_LIMIT,
    }
    travel_graph = get_travel_graph()
    _assert_pending_interrupt_step(
        travel_graph,
        config,
        {"select_flight", "select_attractions", "select_hotel"},
    )
    clean_ids = [str(c).strip() for c in (choice_ids or []) if str(c).strip()]
    clean_single = (choice_id or "").strip() or (clean_ids[0] if clean_ids else "")
    if not clean_ids and clean_single:
        clean_ids = [clean_single]

    result = travel_graph.invoke(
        Command(resume={"choice_id": clean_single, "choice_ids": clean_ids}),
        config=config,
    )

    elapsed = time.perf_counter() - started
    logger.info(
        "[workflow] selection thread=%s choice=%s latency=%.2fs llm_calls=%s",
        thread_id[:12],
        clean_ids or clean_single,
        elapsed,
        result.get("llm_calls", 0),
    )
    return _serialize_result(result, thread_id, latency_seconds=elapsed)


def resume_travel_agent(
    thread_id: str,
    approved: bool,
    feedback: str = "",
    action: str = "",
):
    """Resume the paused LangGraph thread after human review or selection-change action."""
    started = time.perf_counter()
    if not thread_id:
        raise ValueError("thread_id is required to resume a travel plan.")

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": GRAPH_RECURSION_LIMIT,
    }
    travel_graph = get_travel_graph()
    _assert_pending_interrupt_step(travel_graph, config, {"approve_itinerary"})
    normalized_action = (action or "").strip().lower()
    if normalized_action not in {
        "approve",
        "revise",
        "change_flight",
        "change_attractions",
        "change_hotel",
    }:
        normalized_action = "approve" if approved else "revise"

    result = travel_graph.invoke(
        Command(
            resume={
                "approved": normalized_action == "approve",
                "action": normalized_action,
                "feedback": feedback.strip(),
            }
        ),
        config=config,
    )

    elapsed = time.perf_counter() - started
    logger.info(
        "[workflow] resume thread=%s action=%s latency=%.2fs llm_calls=%s",
        thread_id[:12],
        normalized_action,
        elapsed,
        result.get("llm_calls", 0),
    )
    return _serialize_result(result, thread_id, latency_seconds=elapsed)


def get_travel_status(thread_id: str) -> dict[str, Any]:
    """Inspect a persisted thread's current state and active HITL interrupt without advancing it."""
    if not thread_id:
        raise ValueError("thread_id is required.")

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": GRAPH_RECURSION_LIMIT,
    }
    travel_graph = get_travel_graph()
    snapshot = travel_graph.get_state(config)
    values = getattr(snapshot, "values", None) or {}
    if not values:
        raise ValueError(f"Thread '{thread_id}' was not found.")

    pending_interrupt = None
    for task in getattr(snapshot, "tasks", None) or ():
        interrupts = getattr(task, "interrupts", None) or ()
        if interrupts:
            pending_interrupt = interrupts[0]
            break

    state_payload = dict(values)
    if pending_interrupt is not None:
        state_payload["__interrupt__"] = [pending_interrupt]
    return _serialize_result(state_payload, thread_id)
