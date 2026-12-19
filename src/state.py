"""LangGraph state schema and empty-constraint defaults for TripMate AI."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage


def _merge_dicts(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    """Non-conflicting merge reducer for parallel LangGraph nodes updating status maps."""
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    trip_id: str
    user_query: str
    trip_request: dict[str, Any]

    # Supervisor + guardrail state
    guardrail_allowed: bool
    guardrail_reason: str
    selected_agents: list[str]
    trip_constraints: dict[str, Any]
    normalized_constraints: dict[str, Any]
    supervisor_reasoning: str
    agent_statuses: Annotated[dict[str, str], _merge_dicts]
    errors: Annotated[list[dict[str, Any]], operator.add]

    # Specialist results (legacy flat fields preserved + structured envelopes)
    flight_results: str
    flight_results_data: dict[str, Any]
    flight_options: list[dict[str, Any]]
    outbound_flight_options: list[dict[str, Any]]
    return_flight_options: list[dict[str, Any]]
    selected_flight: dict[str, Any]

    city_segments: list[dict[str, Any]]
    destination_results: dict[str, Any]
    destination_coordinates: dict[str, Any]
    attraction_options: list[dict[str, Any]]
    discovered_attractions: list[dict[str, Any]]
    restaurant_options: list[dict[str, Any]]
    selected_attractions: list[dict[str, Any]]
    attraction_search_status: str
    attraction_search_error: str

    route_results: dict[str, Any]
    attraction_clusters: list[dict[str, Any]]
    recommended_hotel_areas: list[dict[str, Any]]

    hotel_results: str
    hotel_results_data: dict[str, Any]
    hotel_options: list[dict[str, Any]]
    hotel_segments: list[dict[str, Any]]
    selected_hotel: dict[str, Any]
    selected_hotels: dict[str, dict[str, Any]]
    hotel_search_signature: str

    weather_results: str
    transport_results: dict[str, Any]
    price_research_results: dict[str, Any]
    pending_price_requests: list[dict[str, Any]]

    itinerary: str
    itinerary_results: dict[str, Any]

    # Budget + Validation + HITL state
    budget_results: str
    budget_results_data: dict[str, Any]
    budget_summary: dict[str, Any]
    validation_results: dict[str, Any]
    choose_cheapest: bool
    clarify_attempts: int
    reselection_attempts: int
    reselection_attempted: bool
    revision_attempts: int
    revision_count: int
    revision_targets: list[str]
    approval_status: str
    approval_action: str
    approval_request: str
    approved: bool
    human_feedback: str
    final_response: str
    final_output: dict[str, Any]

    llm_calls: Annotated[int, operator.add]


def _empty_constraints() -> dict[str, Any]:
    return {
        "destination": "",
        "cities": [],
        "origin": "",
        "origin_iata": "",
        "destination_iata": "",
        "departure_date": "",
        "return_date": "",
        "travelers_count": None,
        "children_count": 0,
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }
