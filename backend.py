import os
import certifi
from dotenv import load_dotenv

load_dotenv()
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from typing import Any, TypedDict, Annotated
from datetime import date, datetime
import logging
import math
import operator
import threading
import time
import uuid
import asyncio
import json
from urllib.parse import urlparse
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command, interrupt
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_groq import ChatGroq


from mcp_client import (
    tavily_mcp_search,
    aviation_mcp_call,
    build_booking_links,
    extract_destination,
    forecast_mcp_search,
    search_live_flight_prices,
    search_live_hotel_prices,
    weather_mcp_search,
)
from budget_engine import (
    calculate_budget,
    normalize_constraints_data,
    validate_budget,
    validate_final_response_consistency,
)


def get_database_url() -> str:
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. "
            "Please add your PostgreSQL connection URL to .env"
        )

    if "sslmode=" not in database_url:
        parsed = urlparse(database_url)
        host = (parsed.hostname or "").lower()
        is_local = host in {"", "localhost", "127.0.0.1", "::1"}
        sslmode = "prefer" if is_local else "require"
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode={sslmode}"

    return database_url


if not logging.getLogger().handlers:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

# Prevent third-party HTTP loggers from printing URLs with query-string API keys.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = logging.getLogger("tripmate.backend")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")

# =========================
# LLM
# =========================
llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=GROQ_API_KEY,
)

# =========================
# State - original fields kept, new control fields added
# =========================
class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str

    # Supervisor + guardrail state
    guardrail_allowed: bool
    guardrail_reason: str
    selected_agents: list[str]
    trip_constraints: dict[str, Any]
    normalized_constraints: dict[str, Any]
    supervisor_reasoning: str

    # Original specialist results
    flight_results: str
    flight_options: list[dict[str, Any]]
    selected_flight: dict[str, Any]
    hotel_results: str
    hotel_options: list[dict[str, Any]]
    selected_hotel: dict[str, Any]
    weather_results: str
    itinerary: str

    # New budget + HITL state
    budget_results: str
    budget_summary: dict[str, Any]
    approval_request: str
    approved: bool
    human_feedback: str
    final_response: str

    llm_calls: Annotated[int, operator.add]


# =========================
# Shared helpers
# =========================
KNOWN_AGENTS = {
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
}

AGENT_ORDER = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
]


def _llm_text(system_prompt: str, user_prompt: str) -> str:
    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    return str(response.content)


def _json_from_llm(text: str) -> dict[str, Any]:
    """Extract the first complete JSON object returned by the model."""
    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("The model did not return a JSON object.")

    return json.loads(text[start : end + 1])


def _empty_constraints() -> dict[str, Any]:
    return {
        "destination": "",
        "origin": "",
        "origin_iata": "",
        "destination_iata": "",
        "departure_date": "",
        "return_date": "",
        "travelers_count": None,
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }


def _clip_text(value: Any, max_chars: int = 2000) -> str:
    """Bound prompt context size to stay within model token-per-minute limits."""
    text = str(value or "").strip()
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n...[truncated]"


# =========================
# Supervisor Agent + Input Guardrail
# =========================
def supervisor_agent(state: TravelState):
    started = time.perf_counter()
    query = state["user_query"]
    llm_calls = 0

    guardrail_prompt = f"""
Determine whether the following request belongs to travel planning or travel
information. Valid requests can include destinations, flights, hotels, weather,
budgets, visas, transportation, sightseeing, food, packing, or itineraries.

Block clearly unrelated requests and requests asking for harmful or illegal
instructions. Do not block a valid travel request merely because some details
are missing.

Return strict JSON only:
{{
  "allowed": true,
  "reason": ""
}}

User request:
{query}
"""

    # Fail open on parser/model errors so a temporary JSON-format issue does not
    # break the original travel-planning behavior.
    try:
        guardrail_raw = _llm_text(
            "You are the input guardrail for a travel-planning application. "
            "Return strict JSON only.",
            guardrail_prompt,
        )
        guardrail_result = _json_from_llm(guardrail_raw)
        allowed = bool(guardrail_result.get("allowed", True))
        guardrail_reason = str(guardrail_result.get("reason", "")).strip()
        llm_calls += 1
    except Exception as exc:
        print(f"Guardrail fallback used: {exc}")
        allowed = True
        guardrail_reason = "Guardrail validation fallback allowed the request."

    if not allowed:
        reason = guardrail_reason or (
            "TripMate AI can only help with travel-planning requests. "
            "Please ask about a destination, flight, hotel, weather, budget, "
            "or itinerary."
        )
        logger.info(
            "[supervisor] blocked in %.2fs",
            time.perf_counter() - started,
        )
        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason,
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [AIMessage(content=f"Guardrail blocked request: {reason}")],
            "llm_calls": llm_calls,
        }

    supervisor_prompt = f"""
You are the supervisor of a multi-agent travel-planning system.
Choose only the specialist agents needed for the request.

Available agents:
- flight_agent: flights, airports, airlines, routes, airfare, or booking advice
- hotel_agent: hotels, accommodation, neighborhoods, or places to stay
- weather_agent: weather, climate, season, forecast, or packing advice
- budget_agent: cost, affordability, price limits, or budget feasibility
- itinerary_agent: creates the integrated travel plan and must always be included

Return strict JSON only using this schema:
{{
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "origin_iata": "",
    "destination_iata": "",
    "departure_date": "",
    "return_date": "",
    "travelers_count": null,
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "reasoning": ""
}}

User request:
{query}
"""

    try:
        supervisor_raw = _llm_text(
            "You route work to travel specialist agents. Return strict JSON only.",
            supervisor_prompt,
        )
        parsed = _json_from_llm(supervisor_raw)
        requested_agents = parsed.get("selected_agents", [])
        selected_agents = [
            name for name in AGENT_ORDER
            if name in requested_agents and name in KNOWN_AGENTS
        ]

        # The itinerary agent integrates whichever specialist results were selected.
        if "itinerary_agent" not in selected_agents:
            selected_agents.append("itinerary_agent")

        constraints = _empty_constraints()
        parsed_constraints = parsed.get("trip_constraints", {})
        if isinstance(parsed_constraints, dict):
            constraints.update(parsed_constraints)

        reasoning = str(parsed.get("reasoning", "")).strip()
        llm_calls += 1
    except Exception as exc:
        print(f"Supervisor fallback used: {exc}")
        # Original workflow behavior is preserved as the fallback.
        selected_agents = AGENT_ORDER.copy()
        constraints = _empty_constraints()
        reasoning = (
            "Supervisor parsing failed, so the original full travel workflow "
            "was selected as a safe fallback."
        )

    logger.info(
        "[supervisor] selected=%s in %.2fs",
        selected_agents,
        time.perf_counter() - started,
    )
    return {
        "guardrail_allowed": True,
        "guardrail_reason": guardrail_reason,
        "selected_agents": selected_agents,
        "trip_constraints": constraints,
        "supervisor_reasoning": reasoning,
        "messages": [AIMessage(content="Supervisor created the agent plan.")],
        "llm_calls": llm_calls,
    }


# =========================
# Constraint Normalizer (Deterministic)
# =========================
def normalize_constraints_node(state: TravelState) -> dict[str, Any]:
    started = time.perf_counter()
    normalized = normalize_constraints_data(
        user_query=state.get("user_query", ""),
        raw_constraints=state.get("trip_constraints"),
    )
    logger.info(
        "[normalize_constraints] nights=%s days=%s travelers=%s budget=%s %s in %.2fs",
        normalized.get("nights"),
        normalized.get("calendar_days"),
        normalized.get("travelers_count"),
        normalized.get("budget_amount"),
        normalized.get("currency"),
        time.perf_counter() - started,
    )
    return {
        "normalized_constraints": normalized,
        "messages": [AIMessage(content="Trip constraints normalized.")],
    }


# =========================
# Guardrail blocked response
# =========================
def guardrail_blocked_agent(state: TravelState):
    reason = state.get("final_response") or state.get("guardrail_reason") or (
        "This request was blocked by the travel input guardrail."
    )
    return {
        "final_response": reason,
        "messages": [AIMessage(content=reason)],
    }


# =========================
# Flight Agent - original behavior kept
# =========================
FLIGHT_AGENT_PROMPT = """
You are a travel flight expert.

User Query:
{query}

Live Ticket Price Lookup:
{live_prices}

Booking Deep Links:
{booking_links}

Airport Information:
{airport_data}

Airline Information:
{airline_data}

Generate:
1. Likely departure airport
2. Likely arrival airport
3. Airlines serving this route
4. Typical flight duration
5. Live or estimated airfare range (clearly mark whether live or estimated)
6. Peak season pricing warning
7. Booking advice and clickable booking link(s)

Return concise travel guidance.
"""


def flight_agent(state: TravelState):
    started = time.perf_counter()
    query = state["user_query"]
    constraints = state.get("normalized_constraints") or state.get("trip_constraints") or {}
    target_currency = constraints.get("currency") or "USD"
    booking_links = build_booking_links(
        origin=constraints.get("origin", ""),
        destination=constraints.get("destination", ""),
        departure_date=constraints.get("departure_date", "") or "",
        return_date=constraints.get("return_date", "") or "",
    )

    flight_options: list[dict[str, Any]] = []
    try:
        live_prices = search_live_flight_prices(
            origin_iata=constraints.get("origin_iata", ""),
            destination_iata=constraints.get("destination_iata", ""),
            departure_date=constraints.get("departure_date", "") or "",
            return_date=constraints.get("return_date", "") or "",
            currency=target_currency,
        )
        for idx, item in enumerate(live_prices.get("flights", [])[:5]):
            price = item.get("price")
            if price is None:
                continue
            airline_str = ", ".join(item.get("airlines") or []) or "Airline"
            fno_str = ", ".join(item.get("flight_numbers") or [])
            stops = item.get("stops", 0)
            stop_str = "Nonstop" if stops == 0 else f"{stops} stop(s)"
            dep_t = item.get("departure_time", "")
            arr_t = item.get("arrival_time", "")
            dur = item.get("total_duration_min")
            curr = item.get("currency", target_currency)
            flight_options.append(
                {
                    "id": f"flight_{idx}",
                    "label": f"{airline_str} ({fno_str}) · {dep_t} → {arr_t} · {stop_str} · {price} {curr}".strip(),
                    "price": price,
                    "currency": curr,
                    "trip_type": item.get("trip_type", "round_trip"),
                    "airlines": item.get("airlines", []),
                    "flight_numbers": item.get("flight_numbers", []),
                    "departure_time": dep_t,
                    "arrival_time": arr_t,
                    "total_duration_min": dur,
                    "stops": stops,
                    "evidence_status": "live",
                }
            )
        airports = asyncio.run(aviation_mcp_call("list_airports"))
        airlines = asyncio.run(aviation_mcp_call("list_airlines"))

        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            live_prices=str(live_prices)[:1500],
            booking_links=booking_links,
            airport_data=str(airports)[:1500],
            airline_data=str(airlines)[:1500],
        )

        response = llm.invoke(
            [
                SystemMessage(content="You are an expert travel flight planner."),
                HumanMessage(content=prompt),
            ]
        )
        flight_data = response.content
    except Exception as exc:
        logger.warning("[flight_agent] fallback used: %s", type(exc).__name__)
        flight_data = f"Flight information unavailable: {exc}"

    logger.info("[flight_agent] completed (%d live options) in %.2fs", len(flight_options), time.perf_counter() - started)
    return {
        "flight_results": flight_data,
        "flight_options": flight_options,
        "messages": [AIMessage(content="Flight recommendations generated")],
        "llm_calls": 1,
    }


# =========================
# Hotel Agent - live options + sharing choices
# =========================
def _build_hotel_sharing_options(
    hotels: list[dict[str, Any]],
    travelers: int,
    currency: str,
) -> list[dict[str, Any]]:
    options: list[dict[str, Any]] = []
    idx = 0
    for prop in hotels[:3]:
        name = prop.get("name") or "Hotel"
        prop_type = (prop.get("type") or "hotel").lower()
        rate = prop.get("rate_per_night")
        if rate is None:
            continue
        curr = prop.get("currency") or currency

        if "rental" in prop_type or "villa" in prop_type or "apartment" in prop_type or "house" in prop_type:
            options.append(
                {
                    "id": f"hotel_{idx}",
                    "label": f"{name} (Full Property / Group Stay) · {rate} {curr}/night",
                    "name": name,
                    "sharing": "full_property",
                    "rate_per_night": rate,
                    "rooms_needed": 1,
                    "accommodation_pricing_basis": "total_property_per_night",
                    "currency": curr,
                    "evidence_status": "live",
                }
            )
            idx += 1
        elif travelers > 1:
            rooms_2share = math.ceil(travelers / 2)
            options.append(
                {
                    "id": f"hotel_{idx}",
                    "label": f"{name} (2-Sharing · {rooms_2share} rooms) · {rate} {curr}/room/night",
                    "name": name,
                    "sharing": "2_share",
                    "rate_per_night": rate,
                    "rooms_needed": rooms_2share,
                    "accommodation_pricing_basis": "per_room_per_night",
                    "currency": curr,
                    "evidence_status": "live",
                }
            )
            idx += 1
            options.append(
                {
                    "id": f"hotel_{idx}",
                    "label": f"{name} (Single-Sharing · {travelers} rooms) · {rate} {curr}/room/night",
                    "name": name,
                    "sharing": "single_share",
                    "rate_per_night": rate,
                    "rooms_needed": travelers,
                    "accommodation_pricing_basis": "per_room_per_night",
                    "currency": curr,
                    "evidence_status": "live",
                }
            )
            idx += 1
        else:
            options.append(
                {
                    "id": f"hotel_{idx}",
                    "label": f"{name} (1 room) · {rate} {curr}/night",
                    "name": name,
                    "sharing": "single_share",
                    "rate_per_night": rate,
                    "rooms_needed": 1,
                    "accommodation_pricing_basis": "per_room_per_night",
                    "currency": curr,
                    "evidence_status": "live",
                }
            )
            idx += 1
    return options[:6]


def hotel_agent(state: TravelState):
    started = time.perf_counter()
    constraints = state.get("normalized_constraints") or state.get("trip_constraints") or {}
    destination = constraints.get("destination") or ""
    dep_date = constraints.get("departure_date") or ""
    ret_date = constraints.get("return_date") or ""
    adults = constraints.get("travelers_count") or 2
    currency = constraints.get("currency") or "USD"

    live_hotels = search_live_hotel_prices(
        destination=destination,
        check_in_date=dep_date,
        check_out_date=ret_date,
        adults=adults,
        currency=currency,
    )

    hotel_options: list[dict[str, Any]] = []
    if live_hotels.get("available"):
        hotel_options = _build_hotel_sharing_options(
            live_hotels.get("hotels", []),
            travelers=int(adults),
            currency=currency,
        )
        hotel_results = f"Live Google Hotels Results ({live_hotels.get('checked_at_utc')}):\n{live_hotels}"
    else:
        query = f"Best hotels for {state['user_query']}"
        try:
            hotel_results = asyncio.run(tavily_mcp_search(query))
        except Exception as exc:
            logger.warning("[hotel_agent] fallback used: %s", type(exc).__name__)
            hotel_results = (
                "Live hotel search is temporarily unavailable. "
                "Provide general accommodation and neighborhood "
                "guidance based on the destination and clearly "
                "label it as non-live advice."
            )

    logger.info("[hotel_agent] completed (%d options) in %.2fs", len(hotel_options), time.perf_counter() - started)
    return {
        "hotel_results": hotel_results,
        "hotel_options": hotel_options,
        "messages": [
            AIMessage(
                content="Hotel information processed."
            )
        ],
        "llm_calls": 0,
    }


def _days_until_departure(departure_date: str) -> tuple[int | None, str]:
    """Return (days_away, month_name) for a YYYY-MM-DD departure date, or (None, '')."""
    raw = (departure_date or "").strip()
    if not raw:
        return None, ""
    try:
        dep = datetime.strptime(raw, "%Y-%m-%d").date()
        return (dep - date.today()).days, dep.strftime("%B")
    except ValueError:
        return None, ""


# =========================
# Weather Agent - date-aware (live forecast <= 5 days, seasonal climate > 5 days)
# =========================
def weather_agent(state: TravelState):
    started = time.perf_counter()
    constraints = state.get("trip_constraints") or {}
    city = (constraints.get("destination") or "").strip() or "the destination"
    days_away, month_name = _days_until_departure(constraints.get("departure_date", ""))
    llm_calls = 0

    try:
        if city == "the destination":
            city = extract_destination(state["user_query"])
            llm_calls = 1

        if days_away is not None and days_away > 5:
            climate_query = (
                f"{city} weather climate average temperature rainfall in {month_name}"
            )
            seasonal_data = asyncio.run(tavily_mcp_search(climate_query))
            weather_results = (
                f"Seasonal Climate Guidance for {city} in {month_name} "
                f"(departure is {days_away} days away; live short-term forecasts "
                f"are only available within 5 days of departure):\n"
                f"{seasonal_data}"
            )
            logger.info(
                "[weather_agent] seasonal mode (%s, +%dd) in %.2fs",
                month_name,
                days_away,
                time.perf_counter() - started,
            )
        else:
            weather_data = asyncio.run(weather_mcp_search(city))
            forecast_data = asyncio.run(forecast_mcp_search(city))
            weather_results = f"""
Current Weather:
{weather_data}

Forecast:
{forecast_data}
"""
            logger.info(
                "[weather_agent] live forecast mode in %.2fs",
                time.perf_counter() - started,
            )

    except Exception as exc:
        logger.warning("[weather_agent] fallback used: %s", type(exc).__name__)

        weather_results = (
            f"Live weather information for {city} "
            "is temporarily unavailable. Give general "
            f"{month_name + ' ' if month_name else ''}seasonal guidance and advise the traveler "
            "to verify the forecast before departure."
        )

    return {
        "weather_results": weather_results,
        "messages": [
            AIMessage(
                content="Weather information processed."
            )
        ],
        "llm_calls": llm_calls,
    }


# =========================
# Budget Agent - LLM extracts unit costs, Python owns math & validation
# =========================
def _format_budget_summary(summary: dict[str, Any]) -> str:
    curr = summary.get("currency") or ""
    status = summary.get("budget_status", "INCOMPLETE")
    lines = [
        f"Budget Status: {status}",
        f"Travelers: {summary.get('travelers_count')} | Nights: {summary.get('nights')} | Calendar Days: {summary.get('calendar_days')}",
        f"Evidence Status: {summary.get('evidence_status', 'estimated')}",
    ]
    if summary.get("budget_cap") is not None:
        lines.append(f"Budget Cap: {summary['budget_cap']} {curr}".strip())

    if summary.get("missing_inputs"):
        lines.append(f"Missing Inputs: {', '.join(summary['missing_inputs'])}")
    if summary.get("validation_errors"):
        lines.append(f"Validation Errors: {'; '.join(summary['validation_errors'])}")

    for label, key in (
        ("Flight Total", "flight_total"),
        ("Hotel Total", "hotel_total"),
        ("Food Total", "food_total"),
        ("Transport Total", "transport_total"),
        ("Activities Total", "activities_total"),
        ("Grand Total (Known)", "grand_total"),
        ("Per Person Total", "per_person_total"),
    ):
        if summary.get(key) is not None:
            lines.append(f"{label}: {summary[key]} {curr}".strip())

    if summary.get("deficit") is not None:
        lines.append(f"Over Budget Deficit: {summary['deficit']} {curr}".strip())
    elif summary.get("remaining_buffer") is not None:
        lines.append(f"Remaining Buffer: {summary['remaining_buffer']} {curr}".strip())
    return "\n".join(lines)


def budget_agent(state: TravelState):
    started = time.perf_counter()
    constraints = state.get("normalized_constraints") or normalize_constraints_data(
        state.get("user_query", ""),
        state.get("trip_constraints"),
    )
    target_currency = constraints.get("currency") or "INR"

    prompt = f"""
Extract realistic UNIT COSTS ONLY for this trip in strict JSON. Do NOT compute totals.
Use {target_currency} for all unit costs.
If a round-trip flight cost is unknown, set "flight_per_person": null.
If hotel cost is unknown, set "hotel_per_room_per_night": null.
Always provide realistic non-zero estimates for "food_per_person_per_day" and "local_transport_per_day" (or null if unknown).
Never recommend defunct airlines (GoAir, Go First, Kingfisher, Jet Airways).

User Query:
{state['user_query']}

Normalized Constraints:
{constraints}

Flight Results:
{_clip_text(state.get('flight_results', ''), 1800)}

Hotel Results:
{_clip_text(state.get('hotel_results', ''), 1800)}

Weather Results:
{_clip_text(state.get('weather_results', ''), 1200)}

Return strict JSON only:
{{
  "flight_per_person": 0,
  "flight_trip_type": "round_trip",
  "hotel_per_room_per_night": 0,
  "rooms_needed": 1,
  "accommodation_pricing_basis": "per_room_per_night",
  "food_per_person_per_day": 0,
  "local_transport_per_day": 0,
  "activities_total": 0,
  "currency": "{target_currency}",
  "evidence_status": "estimated",
  "notes": ""
}}
"""

    llm_calls = 0
    try:
        raw = _llm_text(
            "You extract travel unit costs into strict JSON. Return JSON only.",
            prompt,
        )
        cost_inputs = _json_from_llm(raw)
        llm_calls = 1
    except Exception as exc:
        logger.warning("[budget_agent] JSON extraction failed: %s", type(exc).__name__)
        cost_inputs = {"currency": target_currency, "evidence_status": "estimated"}

    selected_flight = state.get("selected_flight") or {}
    selected_hotel = state.get("selected_hotel") or {}
    if selected_flight:
        cost_inputs["flight_per_person"] = selected_flight.get("price")
        cost_inputs["flight_trip_type"] = selected_flight.get("trip_type", "round_trip")
        cost_inputs["currency"] = selected_flight.get("currency", target_currency)
    if selected_hotel:
        cost_inputs["hotel_per_room_per_night"] = selected_hotel.get("rate_per_night")
        cost_inputs["rooms_needed"] = selected_hotel.get("rooms_needed", 1)
        cost_inputs["accommodation_pricing_basis"] = selected_hotel.get(
            "accommodation_pricing_basis", "per_room_per_night"
        )
    if selected_flight and selected_hotel:
        cost_inputs["evidence_status"] = "live_selected"

    calc = calculate_budget(cost_inputs, constraints)
    summary = validate_budget(calc, constraints)
    formatted = _format_budget_summary(summary)
    if cost_inputs.get("notes"):
        formatted += f"\nNotes: {cost_inputs['notes']}"

    logger.info(
        "[budget_agent] status=%s total=%s cap=%s in %.2fs",
        summary.get("budget_status"),
        summary.get("grand_total"),
        summary.get("budget_cap"),
        time.perf_counter() - started,
    )
    return {
        "budget_results": formatted,
        "budget_summary": summary,
        "messages": [AIMessage(content="Budget assessment generated.")],
        "llm_calls": llm_calls,
    }


# =========================
# Itinerary Agent - original behavior extended with selected results
# =========================
def itinerary_agent(state: TravelState):
    started = time.perf_counter()
    norm = state.get("normalized_constraints") or {}
    budget_summary = state.get("budget_summary") or {}
    prompt = f"""
Create a complete travel itinerary.

User Query:
{state['user_query']}

Validated Constraints (MUST follow exact nights, calendar_days, travelers_count):
{norm}

Deterministic Budget Status (DO NOT alter these numbers or claim OVER_BUDGET/INCOMPLETE is budget-compliant):
{budget_summary}

Flight Results:
{_clip_text(state.get('flight_results', ''), 1800)}

Hotel Results:
{_clip_text(state.get('hotel_results', ''), 1800)}

Weather Results:
{_clip_text(state.get('weather_results', ''), 1200)}

Budget Breakdown:
{_clip_text(state.get('budget_results', ''), 1800)}

Rules:
- Match calendar_days and nights exactly if specified in Validated Constraints.
- If budget_status is OVER_BUDGET or INCOMPLETE, explicitly state it and suggest concrete cost reductions.
- Never present unverified estimates as confirmed live bookings.
Create a clear draft that is ready for human review.
"""

    response = llm.invoke(
        [
            SystemMessage(content="You are an expert travel planner."),
            HumanMessage(content=prompt),
        ]
    )

    approval_request = (
        "Please review the generated draft itinerary. Approve it to create the "
        "final polished plan, or provide feedback for revision."
    )

    logger.info("[itinerary_agent] draft ready in %.2fs", time.perf_counter() - started)
    return {
        "itinerary": response.content,
        "approval_request": approval_request,
        "messages": [AIMessage(content="Draft itinerary created for human review.")],
        "llm_calls": 1,
    }


# =========================
# Human-in-the-Loop approval
# =========================
def select_flight_node(state: TravelState):
    options = state.get("flight_options") or []
    if not options:
        return {}

    choice = interrupt(
        {
            "step": "select_flight",
            "question": "Choose your preferred live flight option:",
            "options": options,
        }
    )
    choice_id = str((choice or {}).get("choice_id", "")).strip()
    selected = next((opt for opt in options if opt["id"] == choice_id), options[0])
    return {
        "selected_flight": selected,
        "flight_results": f"User-Selected Live Flight: {selected['label']}\nDetails: {selected}",
        "messages": [AIMessage(content=f"Selected flight: {selected['label']}")],
    }


def select_hotel_node(state: TravelState):
    options = state.get("hotel_options") or []
    if not options:
        return {}

    choice = interrupt(
        {
            "step": "select_hotel",
            "question": "Choose your preferred hotel & room-sharing option:",
            "options": options,
        }
    )
    choice_id = str((choice or {}).get("choice_id", "")).strip()
    selected = next((opt for opt in options if opt["id"] == choice_id), options[0])
    return {
        "selected_hotel": selected,
        "hotel_results": f"User-Selected Live Hotel: {selected['label']}\nDetails: {selected}",
        "messages": [AIMessage(content=f"Selected hotel: {selected['label']}")],
    }


def human_approval_agent(state: TravelState):
    # Do not wrap interrupt() in try/except. LangGraph uses it to pause execution.
    review = interrupt(
        {
            "step": "approve_itinerary",
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "selected_agents": state.get("selected_agents", []),
            "supervisor_reasoning": state.get("supervisor_reasoning", ""),
            "expected_response": {
                "approved": True,
                "feedback": "Optional revision feedback",
            },
        }
    )

    approved = bool(review.get("approved", False))
    human_feedback = str(review.get("feedback", "")).strip()

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "messages": [AIMessage(content="Human approval step completed.")],
    }


# =========================
# Final Response Agent - original format kept, HITL feedback added
# =========================
def final_agent(state: TravelState):
    started = time.perf_counter()
    if state.get("approved", False):
        review_instruction = (
            "The user approved the draft. Preserve its decisions while polishing it."
        )
    else:
        review_instruction = f"""
The user requested a revision. Apply this feedback carefully:
{state.get('human_feedback', '') or 'Improve the draft before finalizing it.'}
"""

    norm = state.get("normalized_constraints") or {}
    budget_summary = state.get("budget_summary") or {}

    final_prompt = f"""
Generate the final travel response for the user.

Human Review:
{review_instruction}

User Request:
{state['user_query']}

Validated Constraints (MUST match exact nights, calendar_days, travelers_count):
{norm}

Deterministic Budget Summary (DO NOT alter Python-calculated totals or budget_status):
{budget_summary}

Flights:
{_clip_text(state.get('flight_results', ''), 1500)}

Hotels:
{_clip_text(state.get('hotel_results', ''), 1500)}

Weather:
{_clip_text(state.get('weather_results', ''), 1000)}

Budget Breakdown:
{_clip_text(state.get('budget_results', ''), 1500)}

Draft Itinerary:
{_clip_text(state.get('itinerary', ''), 3500)}

Format the final answer beautifully using these sections:
1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations

Important:
- Preserve the exact Python-calculated budget_status, grand_total, and deficit/remaining_buffer.
- If budget_status is OVER_BUDGET, clearly state the deficit and recommend ways to cut costs; never claim it is within budget.
- Clearly label unverified hotel/flight estimates as approximate/illustrative, not confirmed live availability.
- Include weather-based travel advice and incorporate human feedback when revision was requested.
"""

    response = llm.invoke(
        [
            SystemMessage(
                content="You are a professional AI travel booking assistant."
            ),
            HumanMessage(content=final_prompt),
        ]
    )

    final_text = str(response.content)
    consistency_issues = validate_final_response_consistency(final_text, budget_summary)
    if consistency_issues:
        logger.warning("[final_agent] consistency warning: %s", consistency_issues)
        final_text += (
            f"\n\n---\n**Verified Budget Check (`{budget_summary.get('budget_status')}`):** "
            f"Grand Total = `{budget_summary.get('grand_total')} {budget_summary.get('currency', '')}`"
        )
        if budget_summary.get("deficit") is not None:
            final_text += f" (Over budget by `{budget_summary['deficit']} {budget_summary.get('currency', '')}`)"

    logger.info("[final_agent] completed in %.2fs", time.perf_counter() - started)
    return {
        "final_response": final_text,
        "messages": [AIMessage(content=final_text)],
        "llm_calls": 1,
    }


# =========================
# Dynamic Supervisor Routing (Parallel Fan-Out / Fan-In)
# =========================
PARALLEL_SPECIALISTS = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
]

ROUTE_MAP = {
    "guardrail_blocked": "guardrail_blocked",
    "flight_agent": "flight_agent",
    "hotel_agent": "hotel_agent",
    "weather_agent": "weather_agent",
    "budget_agent": "budget_agent",
    "itinerary_agent": "itinerary_agent",
}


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
    if parallel:
        return parallel
    if "budget_agent" in selected:
        return "budget_agent"
    return "itinerary_agent"


def route_after_specialists(state: TravelState) -> str:
    selected = _selected_agents(state)
    if "budget_agent" in selected:
        return "budget_agent"
    return "itinerary_agent"


# =========================
# Build Graph
# =========================
graph = StateGraph(TravelState)

graph.add_node("supervisor", supervisor_agent)
graph.add_node("normalize_constraints", normalize_constraints_node)
graph.add_node("guardrail_blocked", guardrail_blocked_agent)
graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("weather_agent", weather_agent)
graph.add_node("specialist_join", specialist_join)
graph.add_node("select_flight", select_flight_node)
graph.add_node("select_hotel", select_hotel_node)
graph.add_node("budget_agent", budget_agent)
graph.add_node("itinerary_agent", itinerary_agent)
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
graph.add_conditional_edges("normalize_constraints", route_after_normalize, ROUTE_MAP)

graph.add_edge("flight_agent", "specialist_join")
graph.add_edge("hotel_agent", "specialist_join")
graph.add_edge("weather_agent", "specialist_join")
graph.add_edge("specialist_join", "select_flight")
graph.add_edge("select_flight", "select_hotel")
graph.add_conditional_edges(
    "select_hotel",
    route_after_specialists,
    {
        "budget_agent": "budget_agent",
        "itinerary_agent": "itinerary_agent",
    },
)
graph.add_edge("budget_agent", "itinerary_agent")

graph.add_edge("itinerary_agent", "human_approval")
graph.add_edge("human_approval", "final_agent")
graph.add_edge("final_agent", END)
graph.add_edge("guardrail_blocked", END)

# =========================
# PostgreSQL Checkpointer - lifecycle managed
# =========================
_db_lock = threading.Lock()
_pool: ConnectionPool | None = None
_checkpointer: PostgresSaver | None = None
_travel_graph = None


def init_checkpointer():
    """Initialize the PostgreSQL pool, checkpointer tables, and compiled graph."""
    global _pool, _checkpointer, _travel_graph

    with _db_lock:
        if _travel_graph is not None:
            return _travel_graph

        database_url = get_database_url()
        pool: ConnectionPool | None = None
        try:
            pool = ConnectionPool(
                conninfo=database_url,
                min_size=1,
                max_size=5,
                timeout=10,
                kwargs={"autocommit": True, "row_factory": dict_row},
                open=True,
            )
            checkpointer = PostgresSaver(pool)
            checkpointer.setup()
            compiled = graph.compile(checkpointer=checkpointer)
        except Exception as exc:
            if pool is not None:
                try:
                    pool.close()
                except Exception:
                    pass
            raise RuntimeError(
                "PostgreSQL initialization failed. Verify DATABASE_URL and that PostgreSQL is running."
            ) from exc

        _pool = pool
        _checkpointer = checkpointer
        _travel_graph = compiled
        return _travel_graph


def close_checkpointer() -> None:
    """Close the PostgreSQL connection pool on shutdown."""
    global _pool, _checkpointer, _travel_graph

    with _db_lock:
        if _pool is not None:
            try:
                _pool.close()
            finally:
                _pool = None
                _checkpointer = None
                _travel_graph = None


def get_travel_graph():
    """Return the compiled LangGraph instance, initializing PostgreSQL lazily if needed."""
    if _travel_graph is not None:
        return _travel_graph
    return init_checkpointer()


def is_database_ready() -> tuple[bool, str]:
    """Check whether PostgreSQL checkpointer pool is initialized and reachable."""
    if _pool is None:
        return False, "Database pool is not initialized."
    try:
        with _pool.connection(timeout=5) as conn:
            conn.execute("SELECT 1")
        return True, "connected"
    except Exception:
        return False, "Database connection check failed."


# =========================
# FastAPI-facing helpers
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
    requires_selection = interrupt_step in {"select_flight", "select_hotel"}
    requires_approval = interrupt_payload is not None and not requires_selection

    if interrupt_payload and requires_approval:
        answer = interrupt_payload.get("draft_itinerary") or result.get(
            "itinerary", ""
        )

    return {
        "thread_id": thread_id,
        "answer": answer,
        "interrupt_step": interrupt_step,
        "interrupt_question": interrupt_payload.get("question", "") if interrupt_payload else "",
        "interrupt_options": interrupt_payload.get("options", []) if interrupt_payload else [],
        "requires_selection": requires_selection,
        "requires_approval": requires_approval,
        "approval_request": (
            interrupt_payload.get("approval_request", "")
            if interrupt_payload
            else result.get("approval_request", "")
        ),
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "budget_results": result.get("budget_results", ""),
        "itinerary": (
            interrupt_payload.get("draft_itinerary", "")
            if interrupt_payload
            else result.get("itinerary", "")
        ),
        "selected_agents": result.get("selected_agents", []),
        "selected_flight": result.get("selected_flight", {}),
        "selected_hotel": result.get("selected_hotel", {}),
        "trip_constraints": result.get("trip_constraints", {}),
        "normalized_constraints": result.get("normalized_constraints", {}),
        "budget_summary": result.get("budget_summary", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "guardrail_allowed": result.get("guardrail_allowed", True),
        "guardrail_reason": result.get("guardrail_reason", ""),
        "approved": result.get("approved"),
        "human_feedback": result.get("human_feedback", ""),
        "llm_calls": result.get("llm_calls", 0),
        "latency_seconds": round(latency_seconds, 2) if latency_seconds is not None else None,
    }


def run_travel_agent(user_input: str, thread_id: str | None = None):
    """Start a new travel-planning run and pause at human approval."""
    started = time.perf_counter()
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {"configurable": {"thread_id": thread_id}}
    travel_graph = get_travel_graph()

    result = travel_graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "guardrail_allowed": True,
            "guardrail_reason": "",
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "normalized_constraints": {},
            "supervisor_reasoning": "",
            "flight_results": "",
            "flight_options": [],
            "selected_flight": {},
            "hotel_results": "",
            "hotel_options": [],
            "selected_hotel": {},
            "weather_results": "",
            "budget_results": "",
            "budget_summary": {},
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


def resume_travel_selection(thread_id: str, choice_id: str):
    """Resume a paused LangGraph thread with a user flight/hotel selection."""
    started = time.perf_counter()
    if not thread_id:
        raise ValueError("thread_id is required to submit a selection.")

    config = {"configurable": {"thread_id": thread_id}}
    travel_graph = get_travel_graph()
    result = travel_graph.invoke(
        Command(resume={"choice_id": choice_id}),
        config=config,
    )

    elapsed = time.perf_counter() - started
    logger.info(
        "[workflow] selection thread=%s choice=%s latency=%.2fs llm_calls=%s",
        thread_id[:12],
        choice_id,
        elapsed,
        result.get("llm_calls", 0),
    )
    return _serialize_result(result, thread_id, latency_seconds=elapsed)


def resume_travel_agent(
    thread_id: str,
    approved: bool,
    feedback: str = "",
):
    """Resume the paused LangGraph thread after human review."""
    started = time.perf_counter()
    if not thread_id:
        raise ValueError("thread_id is required to resume a travel plan.")

    config = {"configurable": {"thread_id": thread_id}}
    travel_graph = get_travel_graph()
    result = travel_graph.invoke(
        Command(
            resume={
                "approved": approved,
                "feedback": feedback.strip(),
            }
        ),
        config=config,
    )

    elapsed = time.perf_counter() - started
    logger.info(
        "[workflow] resume thread=%s approved=%s latency=%.2fs llm_calls=%s",
        thread_id[:12],
        approved,
        elapsed,
        result.get("llm_calls", 0),
    )
    return _serialize_result(result, thread_id, latency_seconds=elapsed)
