"""Flight specialist agent: outbound & return fares (Parallel Flights) + Aviationstack schedules."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.llm import llm, logger, register_default, resolve_dep
from src.mcp_client import (
    aviation_mcp_call,
    build_booking_links,
    search_live_flight_prices,
    search_parallel_flight_prices,
)
from src.schemas import FlightAgentOutput, utc_now_iso
from src.state import TravelState
from src.travel_apis import sanitize_error_message, search_aviationstack_routes, search_parallel_flights

register_default("search_parallel_flights", search_parallel_flights)
register_default("search_live_flight_prices", search_live_flight_prices)
register_default("search_parallel_flight_prices", search_parallel_flight_prices)
register_default("search_aviationstack_routes", search_aviationstack_routes)
register_default("aviation_mcp_call", aviation_mcp_call)
register_default("build_booking_links", build_booking_links)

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
5. Outbound and return airfare options sorted cheapest to highest across available cabin classes (explicitly distinguish actual live quotes from estimates; DO NOT claim anything is booked)
6. Peak season pricing warning
7. Booking advice and clickable booking link(s)

Return concise travel guidance.
"""


def _numeric_price(value: Any) -> float:
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return float("inf")


def _has_past_departure_error(constraints: dict[str, Any]) -> bool:
    dep = str(constraints.get("departure_date") or "").strip()
    if dep:
        try:
            if datetime.strptime(dep, "%Y-%m-%d").date() < date.today():
                return True
        except ValueError:
            pass
    return any("in the past" in str(e).lower() for e in (constraints.get("validation_errors") or []))


def _build_sorted_flight_options(
    raw_items: list[dict[str, Any]],
    *,
    ret_date: str,
    target_currency: str,
    direction: str = "outbound",
    id_prefix: str = "flight",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Normalize, sort cheapest-to-highest, and assign stable IDs to flight options."""
    normalized: list[dict[str, Any]] = []
    seen_sigs: set[tuple[Any, ...]] = set()
    for item in raw_items:
        price = item.get("price")
        if price is None or _numeric_price(price) == float("inf"):
            continue
        airlines = item.get("airlines") or []
        fnos = item.get("flight_numbers") or []
        cabin = str(item.get("cabin") or "economy").replace("_", " ").title()
        airline_str = ", ".join(airlines) or "Airline"
        fno_str = ", ".join(fnos)
        stops = item.get("stops", 0)
        stop_str = "Nonstop" if stops == 0 else f"{stops} stop(s)"
        dep_t = item.get("departure_time", "")
        arr_t = item.get("arrival_time", "")
        dur = item.get("total_duration_min")
        curr = item.get("currency", target_currency)
        trip_type = item.get("trip_type", "round_trip" if ret_date else "one_way")
        legs = item.get("legs", 2 if (ret_date and trip_type == "one_way") else 1)
        baggage = item.get("baggage") or item.get("baggage_allowance")

        sig = (direction, cabin, tuple(fnos), dep_t, _numeric_price(price))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        label_parts = [f"[{cabin}] {airline_str}"]
        if fno_str:
            label_parts[0] += f" ({fno_str})"
        if dep_t or arr_t:
            label_parts.append(f"{dep_t} → {arr_t}")
        label_parts.append(stop_str)
        label_parts.append(f"{price} {curr}/person")

        normalized.append(
            {
                "label": " · ".join(label_parts),
                "direction": direction,
                "price": price,
                "currency": curr,
                "cabin": cabin,
                "trip_type": trip_type,
                "legs": legs,
                "airlines": airlines,
                "flight_numbers": fnos,
                "departure_time": dep_t,
                "arrival_time": arr_t,
                "total_duration_min": dur,
                "stops": stops,
                "baggage": baggage,
                "url": item.get("url", ""),
                "evidence_status": "live",
                "price_type": "actual_quote",
            }
        )

    normalized.sort(key=lambda opt: _numeric_price(opt.get("price")))
    result = normalized[:limit] if limit is not None else normalized
    for idx, opt in enumerate(result):
        opt["id"] = f"{id_prefix}_{idx}"
    return result


def flight_agent(state: TravelState) -> dict[str, Any]:
    """Fetch live outbound/return flight fares across cabin classes, sort cheapest-to-highest, and fetch schedules."""
    started = time.perf_counter()
    query = state["user_query"]
    constraints = state.get("normalized_constraints") or state.get("trip_constraints") or {}
    target_currency = constraints.get("currency") or "INR"
    travelers_count = max(1, int(constraints.get("travelers_count") or 1))
    retrieved_at = utc_now_iso()
    booking_links_fn = resolve_dep("build_booking_links", build_booking_links)
    booking_links = booking_links_fn(
        origin=constraints.get("origin", ""),
        destination=constraints.get("destination", ""),
        departure_date=constraints.get("departure_date", "") or "",
        return_date=constraints.get("return_date", "") or "",
    )

    if _has_past_departure_error(constraints):
        output = FlightAgentOutput(
            status="skipped",
            currency=target_currency,
            price_type="unavailable",
            source="parallel_flights",
            retrieved_at=retrieved_at,
            notes=["Departure date is in the past; live flight search skipped."],
        ).model_dump()
        return {
            "flight_results": (
                f"Skipped live flight search because departure_date "
                f"({constraints.get('departure_date') or 'provided'}) is in the past. "
                "Please provide future travel dates."
            ),
            "flight_results_data": output,
            "flight_options": [],
            "outbound_flight_options": [],
            "return_flight_options": [],
            "agent_statuses": {"flight_agent": "skipped"},
            "messages": [AIMessage(content="Flight search skipped for past travel dates.")],
            "llm_calls": 0,
        }

    flight_options: list[dict[str, Any]] = []
    return_options: list[dict[str, Any]] = []
    notes: list[str] = []
    source_used = "parallel_flights"
    price_type = "unavailable"
    status_label = "no_results"
    llm_calls = 0

    pf_fn = resolve_dep("search_parallel_flights", search_parallel_flights)
    serp_fn = resolve_dep("search_live_flight_prices", search_live_flight_prices)
    pweb_fn = resolve_dep("search_parallel_flight_prices", search_parallel_flight_prices)
    av_rest_fn = resolve_dep("search_aviationstack_routes", search_aviationstack_routes)
    av_mcp_fn = resolve_dep("aviation_mcp_call", aviation_mcp_call)
    active_llm = resolve_dep("llm", llm)

    dep_date = constraints.get("departure_date", "") or ""
    ret_date = constraints.get("return_date", "") or ""
    origin_iata = constraints.get("origin_iata", "")
    dest_iata = constraints.get("destination_iata", "")
    existing_selected = state.get("selected_flight") or {}
    errors_out: list[dict[str, Any]] = []

    try:
        # Query adults=1 so Parallel Flights returns per-passenger fares across Economy and Business.
        def _fetch_leg(orig: str, dest: str, flight_date: str, cabin_name: str, leg_kind: str) -> dict[str, Any]:
            res = pf_fn(
                origin_iata=orig,
                destination_iata=dest,
                departure_date=flight_date,
                adults=1,
                cabin=cabin_name,
                currency=target_currency,
            )
            for item in res.get("flights") or []:
                item.setdefault("cabin", cabin_name)
                item.setdefault("direction", leg_kind)
                if leg_kind == "return":
                    item.setdefault("trip_type", "one_way")
                    item["legs"] = 1
                else:
                    item.setdefault("trip_type", "round_trip" if ret_date else "one_way")
                    if ret_date and item.get("trip_type") == "one_way":
                        item["legs"] = 2
            return res

        fetch_return_leg = bool(
            ret_date
            and dep_date
            and ret_date != dep_date
            and len(origin_iata) == 3
            and len(dest_iata) == 3
        )
        with ThreadPoolExecutor(max_workers=3) as pool:
            econ_future = pool.submit(_fetch_leg, origin_iata, dest_iata, dep_date, "economy", "outbound")
            biz_future = pool.submit(_fetch_leg, origin_iata, dest_iata, dep_date, "business", "outbound")
            ret_future = (
                pool.submit(_fetch_leg, dest_iata, origin_iata, ret_date, "economy", "return")
                if fetch_return_leg
                else None
            )
            econ_res = econ_future.result()
            biz_res = biz_future.result()
            ret_res = ret_future.result() if ret_future is not None else {}

        combined_flights = list(econ_res.get("flights") or []) + list(biz_res.get("flights") or [])
        raw_returns = list(ret_res.get("flights") or []) if isinstance(ret_res, dict) else []

        if combined_flights:
            source_used = "parallel_flights"
            status_label = "success"
            live_prices: dict[str, Any] = {
                "status": "success",
                "available": True,
                "source": "parallel_flights",
                "currency": target_currency,
                "flights": combined_flights,
                "return_flights": raw_returns,
            }
        else:
            live_prices = econ_res

        if not live_prices.get("available"):
            serp_prices = serp_fn(
                origin_iata=origin_iata,
                destination_iata=dest_iata,
                departure_date=dep_date,
                return_date=ret_date,
                currency=target_currency,
            )
            if serp_prices.get("available"):
                for item in serp_prices.get("flights") or []:
                    item.setdefault("cabin", "economy")
                live_prices = serp_prices
                source_used = "serpapi_google_flights"
                status_label = "success"
            else:
                parallel_web = pweb_fn(
                    origin=constraints.get("origin") or origin_iata,
                    destination=constraints.get("destination") or dest_iata,
                    departure_date=dep_date,
                    return_date=ret_date,
                    currency=target_currency,
                )
                if parallel_web.get("available"):
                    live_prices["parallel_web_search"] = parallel_web
                    source_used = "parallel_web_search"

        flight_options = _build_sorted_flight_options(
            live_prices.get("flights") or [],
            ret_date=ret_date,
            target_currency=target_currency,
            direction="outbound",
            id_prefix="flight",
        )
        return_options = _build_sorted_flight_options(
            raw_returns,
            ret_date="",
            target_currency=target_currency,
            direction="return",
            id_prefix="ret_flight",
        )

        # Explicitly track actual vs estimated round-trip classification
        if flight_options:
            if not ret_date:
                price_type = "actual_quote"
            elif return_options:
                price_type = "actual_quote"
                notes.append("Separate live outbound and return quotes retrieved.")
            elif any(o.get("trip_type") == "round_trip" for o in flight_options):
                price_type = "actual_quote"
                notes.append("Provider returned round-trip fare quote.")
            else:
                price_type = "estimated"
                notes.append("Return flight leg quote unavailable; round-trip total estimated using 2× outbound fare.")
                for o in flight_options:
                    o["price_type"] = "estimated"

        # Aviationstack is used strictly for flight schedules/status (not fares).
        route_schedules = av_rest_fn(origin_iata, dest_iata, limit=10)
        if route_schedules.get("available"):
            airports = route_schedules.get("flights", [])
            airlines = sorted({f.get("airline", "") for f in airports if f.get("airline")})
        else:
            async def _fetch_aviation_metadata():
                return await asyncio.gather(
                    av_mcp_fn("list_airports"),
                    av_mcp_fn("list_airlines"),
                )

            airports, airlines = asyncio.run(_fetch_aviation_metadata())

        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            live_prices=str(live_prices)[:1500],
            booking_links=booking_links,
            airport_data=str(airports)[:1500],
            airline_data=str(airlines)[:1500],
        )
        prompt += (
            f"\nToday's Date: {date.today().isoformat()}. "
            f"Departure Date: {dep_date or 'unspecified'}. Return Date: {ret_date or 'unspecified'}. "
            f"Travelers: {travelers_count}. Currency: {target_currency}. "
            f"Price Classification: {price_type}. "
            "Never suggest booking 2-3 months ahead if departure is less than 60 days away or in the past."
        )

        response = active_llm.invoke(
            [
                SystemMessage(content="You are an expert travel flight planner."),
                HumanMessage(content=prompt),
            ]
        )
        flight_data = response.content
        llm_calls = 1
    except Exception as exc:
        logger.warning("[flight_agent] fallback used: %s", type(exc).__name__)
        status_label = "api_error"
        flight_data = "Flight information is temporarily unavailable; please retry."
        errors_out.append(
            {
                "agent": "flight_agent",
                "error_type": type(exc).__name__,
                "message": sanitize_error_message(str(exc)),
                "recoverable": True,
                "timestamp": retrieved_at,
            }
        )

    # Set draft selection (marked user_selected=False) only if user has not manually chosen one yet
    selected_flight = dict(existing_selected) if existing_selected else {}
    total_round_trip_price: float | None = None
    if not selected_flight and flight_options:
        draft_out = dict(flight_options[0])
        draft_out["user_selected"] = False
        if return_options:
            draft_ret = return_options[0]
            out_p = _numeric_price(draft_out.get("price"))
            ret_p = _numeric_price(draft_ret.get("price"))
            if out_p < float("inf") and ret_p < float("inf"):
                draft_out["outbound_price"] = round(out_p, 2)
                draft_out["return_price"] = round(ret_p, 2)
                draft_out["return_flight"] = draft_ret
                draft_out["trip_type"] = "outbound_plus_return"
                draft_out["legs"] = 1
                total_round_trip_price = round((out_p + ret_p) * travelers_count, 2)
        else:
            out_p = _numeric_price(draft_out.get("price"))
            if out_p < float("inf"):
                mult = 2 if (ret_date and draft_out.get("trip_type") == "one_way") else int(draft_out.get("legs") or 1)
                total_round_trip_price = round(out_p * mult * travelers_count, 2)
        selected_flight = draft_out
    elif selected_flight:
        out_p = _numeric_price(selected_flight.get("outbound_price") or selected_flight.get("price"))
        ret_p = _numeric_price(selected_flight.get("return_price"))
        if ret_p < float("inf") and out_p < float("inf"):
            total_round_trip_price = round((out_p + ret_p) * travelers_count, 2)
        elif out_p < float("inf"):
            mult = 2 if (ret_date and selected_flight.get("trip_type") == "one_way") else int(selected_flight.get("legs") or 1)
            total_round_trip_price = round(out_p * mult * travelers_count, 2)

    output = FlightAgentOutput(
        status=status_label if status_label in {"success", "no_results", "skipped", "api_error", "configuration_error"} else "no_results",
        outbound_options=flight_options,
        return_options=return_options,
        selected_option=selected_flight,
        total_round_trip_price=total_round_trip_price,
        currency=target_currency,
        price_type=price_type if price_type in {"actual_quote", "published_price", "estimated", "user_provided", "unavailable"} else "unavailable",
        source=source_used,
        retrieved_at=retrieved_at,
        notes=notes,
    ).model_dump()

    logger.info(
        "[flight_agent] completed (%d outbound, %d return, price_type=%s) in %.2fs",
        len(flight_options),
        len(return_options),
        price_type,
        time.perf_counter() - started,
    )
    return {
        "flight_results": flight_data,
        "flight_results_data": output,
        "flight_options": flight_options,
        "outbound_flight_options": flight_options,
        "return_flight_options": return_options,
        "selected_flight": selected_flight,
        "agent_statuses": {"flight_agent": "completed" if status_label == "success" else ("failed" if status_label == "api_error" else "partial")},
        "errors": errors_out,
        "messages": [AIMessage(content="Flight recommendations generated")],
        "llm_calls": llm_calls,
    }
