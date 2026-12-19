"""Backwards-compatible facade for TripMate AI's modular LangGraph backend.

Individual components live under:
- src/state.py                    (TravelState schema)
- src/llm.py                      (Groq LLM client, logging, JSON extraction)
- src/database.py                 (PostgreSQL checkpointer lifecycle)
- src/agents/supervisor_agent.py  (Input guardrail + routing)
- src/agents/normalize_constraints.py
- src/agents/flight_agent.py
- src/agents/hotel_agent.py
- src/agents/weather_agent.py
- src/agents/budget_agent.py
- src/agents/itinerary_agent.py
- src/agents/hitl_agent.py
- src/agents/final_agent.py
- src/graph.py                    (StateGraph wiring, routing edges, FastAPI runners)
"""

from src.agents.budget_agent import (
    MAX_BUDGET_RESELECTION_ATTEMPTS,
    _format_budget_summary,
    _render_verified_budget_markdown,
    _replace_or_append_verified_budget,
    budget_agent,
)
from src.agents.critic_agent import critic_agent, validate_trip_plan
from src.agents.destination_discovery_agent import (
    destination_discovery_agent,
    enrich_missing_attraction_coordinates,
    filter_and_rank_attractions,
)
from src.agents.price_research_agent import price_research_agent, research_missing_price
from src.agents.transport_agent import transport_agent
from src.agents.final_agent import final_agent
from src.agents.flight_agent import FLIGHT_AGENT_PROMPT, _has_past_departure_error, flight_agent
from src.agents.hitl_agent import (
    _numeric_cost,
    clarify_details_node,
    get_missing_detail_fields,
    human_approval_agent,
    select_attractions_node,
    select_flight_node,
    select_hotel_node,
    should_clarify_details,
)
from src.hotel_ranker import rank_hotels
from src.route_planner import (
    allocate_city_segments,
    cluster_attractions,
    compute_route_network,
    evaluate_hotel_routes,
    identify_hotel_areas,
    route_planner_node,
)
from src.agents.hotel_agent import _build_hotel_sharing_options, hotel_agent
from src.agents.itinerary_agent import _build_presentation_rules, _enforce_exact_nights, itinerary_agent
from src.agents.normalize_constraints import normalize_constraints_node
from src.agents.supervisor_agent import (
    AGENT_ORDER,
    KNOWN_AGENTS,
    _parse_bool_flag,
    guardrail_blocked_agent,
    supervisor_agent,
)
from src.agents.weather_agent import _days_until_departure, weather_agent
from src.budget_engine import (
    calculate_budget,
    normalize_constraints_data,
    validate_budget,
    validate_final_response_consistency,
    validate_hotel_nights_consistency,
)
from src.database import (
    close_checkpointer,
    get_database_url,
    get_travel_graph,
    init_checkpointer,
    is_database_ready,
)
from src.graph import (
    GRAPH_RECURSION_LIMIT,
    MAX_CRITIC_REVISIONS,
    MAX_ITINERARY_REVISIONS,
    PARALLEL_SPECIALISTS,
    ROUTE_MAP,
    _assert_pending_interrupt_step,
    _interrupt_payload,
    _selected_agents,
    _serialize_result,
    get_travel_status,
    graph,
    resume_travel_agent,
    resume_travel_clarification,
    resume_travel_selection,
    route_after_critic,
    route_after_human_approval,
    route_after_normalize,
    route_after_select_flight,
    route_after_select_hotel,
    route_after_specialists,
    route_after_transport,
    route_from_normalize,
    route_from_supervisor,
    run_travel_agent,
    specialist_join,
)
from src.llm import (
    GROQ_API_KEY,
    GROQ_MAX_TOKENS,
    GROQ_MODEL,
    _clip_text,
    _json_from_llm,
    _llm_text,
    llm,
    logger,
)
from src.mcp_client import (
    aviation_mcp_call,
    build_booking_links,
    extract_destination,
    forecast_mcp_search,
    search_live_flight_prices,
    search_live_hotel_prices,
    search_parallel_flight_prices,
    tavily_mcp_search,
    weather_mcp_search,
)
from src.state import TravelState, _empty_constraints
from src.travel_apis import (
    compute_geoapify_route_matrix,
    fetch_webpage_jina,
    geocode_geoapify,
    get_exchange_rate,
    get_openweather_current,
    get_openweather_forecast,
    sanitize_error_message,
    search_aviationstack_routes,
    search_geoapify_places,
    search_parallel_flights,
    search_serpapi_google_search,
    search_serpapi_hotels,
    search_tavily,
)
