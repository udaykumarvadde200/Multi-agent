"""Transport Agent (Agent 6): compares local transport options using verified routes & price research."""

from __future__ import annotations

import math
import time
from typing import Any

from langchain_core.messages import AIMessage

from src.llm import logger
from src.schemas import TransportAgentOutput, TransportOptionSchema, utc_now_iso
from src.state import TravelState


def _build_research_requests(
    destination: str,
    currency: str,
    travelers: int,
    has_airport_leg: bool,
    attractions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    reqs: list[dict[str, Any]] = []
    if has_airport_leg and destination:
        reqs.append(
            {
                "requesting_agent": "transport_agent",
                "category": "local_transport",
                "item": "airport_to_hotel_taxi",
                "query_official": f"{destination} official airport prepaid taxi tariff {currency}",
                "query_independent": f"{destination} airport to city centre taxi fare price {currency}",
                "destination": destination,
                "expected_unit": "per_journey",
                "currency": currency,
                "travelers_count": travelers,
            }
        )
    if destination:
        reqs.append(
            {
                "requesting_agent": "transport_agent",
                "category": "local_transport",
                "item": "daily_local_transport",
                "query_official": f"{destination} local bus scooter car rental rates tariff {currency}",
                "query_independent": f"{destination} daily local transport scooter taxi cost per day {currency}",
                "destination": destination,
                "expected_unit": "per_day",
                "currency": currency,
                "travelers_count": travelers,
            }
        )
        reqs.append(
            {
                "requesting_agent": "budget_agent",
                "category": "food",
                "item": "average_meal_cost",
                "query_official": f"{destination} tourism average meal restaurant price guide {currency}",
                "query_independent": f"average food cost per person per day in {destination} {currency}",
                "destination": destination,
                "expected_unit": "per_person_per_day",
                "currency": currency,
                "travelers_count": travelers,
            }
        )
    paid_or_unknown = [a for a in attractions[:3] if a.get("name")]
    if paid_or_unknown and destination:
        reqs.append(
            {
                "requesting_agent": "destination_agent",
                "category": "activities",
                "item": "attraction_entry_fees",
                "query_official": f"{destination} {paid_or_unknown[0]['name']} official ticket entry fee {currency}",
                "query_independent": f"{destination} tourist attractions entry fees prices {currency}",
                "destination": destination,
                "expected_unit": "per_person",
                "currency": currency,
                "travelers_count": travelers,
            }
        )
    return reqs


def _lookup_researched(price_research: dict[str, Any] | None, item_name: str) -> dict[str, Any] | None:
    for item in (price_research or {}).get("items") or []:
        if isinstance(item, dict) and item.get("item") == item_name and item.get("price_type") != "unavailable":
            return item
    return None


def transport_agent(state: TravelState) -> dict[str, Any]:
    """Evaluate local transportation modes from route_results and request web price research when missing."""
    started = time.perf_counter()
    norm = state.get("normalized_constraints") or state.get("trip_constraints") or {}
    destination = str(norm.get("destination") or "").strip()
    currency = str(norm.get("currency") or "INR").strip().upper()
    travelers = max(1, int(norm.get("travelers_count") or 1))
    calendar_days = max(1, int(norm.get("calendar_days") or 1))

    route_results = state.get("route_results") or {}
    airport_leg = route_results.get("airport_to_hotel") or {}
    hotel_legs = route_results.get("hotel_to_attractions") or []
    attr_legs = route_results.get("attraction_to_attractions") or []
    selected_attrs = list(state.get("selected_attractions") or state.get("attraction_options") or [])
    price_research = state.get("price_research_results") or {}
    retrieved_at = utc_now_iso()

    # Only use verified provider road distances; never substitute straight-line distance as road distance
    verified_distances = [
        float(l["distance_km"])
        for l in hotel_legs
        if l.get("status") == "provider_returned" and l.get("distance_km") is not None
    ]
    verified_air_km = (
        float(airport_leg["distance_km"])
        if airport_leg.get("status") == "provider_returned" and airport_leg.get("distance_km") is not None
        else None
    )
    avg_sight_km = round(sum(verified_distances) / len(verified_distances), 2) if verified_distances else None
    est_daily_km = round((avg_sight_km * 2.0), 2) if avg_sight_km is not None else None

    cabs_needed = max(1, math.ceil(travelers / 4))
    scooters_needed = max(1, math.ceil(travelers / 2))

    airport_quote = _lookup_researched(price_research, "airport_to_hotel_taxi")
    daily_quote = _lookup_researched(price_research, "daily_local_transport")

    options: list[TransportOptionSchema] = []
    notes: list[str] = []

    if airport_quote:
        rec = float(airport_quote.get("recommended_budget") or 0)
        lo = float(airport_quote.get("estimated_min") or rec)
        hi = float(airport_quote.get("estimated_max") or rec)
        options.append(
            TransportOptionSchema(
                mode="airport_taxi",
                route_label="Airport ↔ Hotel (round-trip transfers)",
                distance_km=verified_air_km,
                duration_minutes=airport_leg.get("duration_minutes"),
                price_per_journey=round(rec, 2),
                price_min=round(lo * 2 * cabs_needed, 2),
                price_max=round(hi * 2 * cabs_needed, 2),
                total_group_price=round(rec * 2 * cabs_needed, 2),
                currency=currency,
                price_type="estimated",
                source="price_research_agent",
                source_urls=[s.get("url", "") for s in (airport_quote.get("sources") or []) if s.get("url")],
                confidence=airport_quote.get("confidence", "low"),
                assumptions=[f"{cabs_needed} cab(s) × 2 transfers (arrival + departure)."] + list(airport_quote.get("assumptions") or []),
                retrieved_at=retrieved_at,
            )
        )
    else:
        options.append(
            TransportOptionSchema(
                mode="airport_taxi",
                route_label="Airport ↔ Hotel (round-trip transfers)",
                distance_km=verified_air_km,
                duration_minutes=airport_leg.get("duration_minutes"),
                currency=currency,
                price_type="unavailable",
                source="none",
                confidence="low",
                assumptions=[
                    "No verified airport taxi tariff available yet; queued for Price Research Agent."
                    if verified_air_km is not None
                    else "Airport-to-hotel road distance and taxi tariff unavailable."
                ],
                retrieved_at=retrieved_at,
            )
        )

    if daily_quote:
        d_rec = float(daily_quote.get("recommended_budget") or 0)
        d_lo = float(daily_quote.get("estimated_min") or d_rec)
        d_hi = float(daily_quote.get("estimated_max") or d_rec)
        options.append(
            TransportOptionSchema(
                mode="local_taxi_or_cab",
                route_label=f"Daily local sightseeing ({calendar_days} days)",
                distance_km=est_daily_km,
                price_per_journey=round(d_rec, 2),
                price_min=round(d_lo * calendar_days * cabs_needed, 2),
                price_max=round(d_hi * calendar_days * cabs_needed, 2),
                total_group_price=round(d_rec * calendar_days * cabs_needed, 2),
                currency=currency,
                price_type="estimated",
                source="price_research_agent",
                source_urls=[s.get("url", "") for s in (daily_quote.get("sources") or []) if s.get("url")],
                confidence=daily_quote.get("confidence", "low"),
                assumptions=[f"{cabs_needed} cab(s) for {travelers} traveler(s) × {calendar_days} days; includes parking/waiting note."]
                + list(daily_quote.get("assumptions") or []),
                retrieved_at=retrieved_at,
            )
        )
    else:
        for mode_name, desc in (
            ("local_taxi_or_cab", f"{cabs_needed} cab(s) needed for {travelers} traveler(s); per-km & waiting charges require research."),
            ("rental_scooter", f"{scooters_needed} scooter(s) option (fuel/parking extra) — availability depends on destination."),
            ("local_bus_transit", "Public transit option where supported; schedule/fares require research."),
        ):
            options.append(
                TransportOptionSchema(
                    mode=mode_name,
                    route_label=f"Daily local sightseeing ({calendar_days} days)",
                    distance_km=est_daily_km,
                    currency=currency,
                    price_type="unavailable",
                    source="none",
                    confidence="low",
                    assumptions=[desc],
                    retrieved_at=retrieved_at,
                )
            )

    if not verified_distances:
        notes.append("Verified road distance matrix unavailable; road distances are NOT estimated using straight-line math.")
    if attr_legs:
        notes.append(f"Evaluated {len(attr_legs)} attraction-to-attraction route leg(s) for local transit.")

    has_researched_prices = bool(airport_quote or daily_quote)
    pending_reqs = (
        []
        if has_researched_prices or price_research.get("status") in {"success", "partial", "unavailable"}
        else _build_research_requests(destination, currency, travelers, bool(airport_leg or destination), selected_attrs)
    )

    priced_opts = [o for o in options if o.total_group_price is not None]
    est_total = round(sum(o.total_group_price for o in priced_opts), 2) if priced_opts else None
    est_min = round(sum(o.price_min for o in priced_opts if o.price_min is not None), 2) if priced_opts else None
    est_max = round(sum(o.price_max for o in priced_opts if o.price_max is not None), 2) if priced_opts else None
    est_daily = round(est_total / calendar_days, 2) if (est_total is not None and calendar_days > 0) else None

    status_out = "needs_research" if pending_reqs else ("success" if priced_opts else "unavailable")
    output = TransportAgentOutput(
        status=status_out,
        options=options,
        recommended_mode="local_taxi_or_cab" if travelers >= 3 else "rental_scooter",
        estimated_daily_cost=est_daily,
        estimated_total_cost=est_total,
        estimated_min_total=est_min,
        estimated_max_total=est_max,
        currency=currency,
        price_type="estimated" if priced_opts else "unavailable",
        needs_price_research=bool(pending_reqs),
        research_requests=pending_reqs,
        notes=notes,
    ).model_dump()

    logger.info(
        "[transport_agent] status=%s modes=%d pending_research=%d est_total=%s in %.2fs",
        status_out,
        len(options),
        len(pending_reqs),
        est_total,
        time.perf_counter() - started,
    )
    return {
        "transport_results": output,
        "pending_price_requests": pending_reqs,
        "agent_statuses": {"transport_agent": "completed" if status_out == "success" else ("partial" if status_out == "needs_research" else "failed")},
        "messages": [AIMessage(content=f"Transport planning finished (status={status_out}, {len(pending_reqs)} price research request(s)).")],
        "llm_calls": 0,
    }
