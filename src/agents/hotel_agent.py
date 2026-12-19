"""Hotel specialist agent: SerpApi Google Hotels occupancy-aware search + sorted sharing options."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from typing import Any

from langchain_core.messages import AIMessage

from src.agents.flight_agent import _has_past_departure_error
from src.hotel_ranker import rank_hotels
from src.llm import logger, register_default, resolve_dep
from src.mcp_client import tavily_mcp_search
from src.route_planner import (
    allocate_city_segments,
    evaluate_hotel_routes,
    get_airport_coordinates,
)
from src.schemas import HotelAgentOutput, utc_now_iso
from src.state import TravelState
from src.travel_apis import geocode_geoapify, search_serpapi_hotels, search_tavily

register_default("search_serpapi_hotels", search_serpapi_hotels)
register_default("geocode_geoapify", geocode_geoapify)
register_default("search_tavily", search_tavily)
register_default("tavily_mcp_search", tavily_mcp_search)


def _numeric_rate(value: Any) -> float:
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return float("inf")


def _format_hotel_label(
    *,
    name: str,
    sharing_label: str,
    rooms: int,
    rate: Any,
    currency: str,
    nights: int | None,
) -> str:
    rate_val = _numeric_rate(rate)
    nightly_total = round(rate_val * rooms, 2)
    nightly_str = f"{int(nightly_total) if nightly_total.is_integer() else nightly_total}"
    stay_part = ""
    if nights is not None and nights > 0:
        stay_total = round(nightly_total * nights, 2)
        stay_str = f"{int(stay_total) if stay_total.is_integer() else stay_total}"
        stay_part = f" · Stay ({nights} nights): {stay_str} {currency}"
    return (
        f"{name} ({sharing_label} · {rooms} room{'s' if rooms != 1 else ''} "
        f"× {rate} {currency}/night = {nightly_str} {currency}/night{stay_part})"
    )


def _attach_option_metadata(
    base: dict[str, Any],
    prop: dict[str, Any],
    *,
    nightly_total: float | None,
    nights: int | None,
    stay_total: float | None,
    curr: str,
    segment_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach structured Section 7 metadata (address, coordinates, price, routes, ranking) to a hotel tier."""
    prop_price = prop.get("price") if isinstance(prop.get("price"), dict) else {}
    rate_val = base.get("rate_per_night")
    price_status = prop_price.get("status") or ("provider_returned" if stay_total is not None else "unavailable")
    if rate_val is None and stay_total is None:
        price_status = "unavailable"
    seg = segment_meta or {}
    return {
        **base,
        "hotel_id": prop.get("hotel_id") or prop.get("property_token") or "",
        "address": prop.get("address") or seg.get("city") or "",
        "coordinates": prop.get("coordinates"),
        "price": {
            "amount": stay_total,
            "per_night_total": nightly_total,
            "per_night_room_rate": rate_val,
            "currency": curr,
            "original_amount": prop_price.get("original_amount") or prop.get("original_total_rate"),
            "original_currency": prop_price.get("original_currency") or prop.get("original_currency") or curr,
            "converted": bool(prop_price.get("converted") or prop.get("currency_converted", False)),
            "exchange_rate": prop_price.get("exchange_rate") or prop.get("exchange_rate"),
            "price_type": "total_stay",
            "status": price_status,
        },
        "rating": prop.get("rating"),
        "review_count": prop.get("review_count") if prop.get("review_count") is not None else prop.get("reviews"),
        "amenities": list(prop.get("amenities") or []),
        "images": list(prop.get("images") or []),
        "image_url": prop.get("image_url"),
        "booking_url": prop.get("booking_url") or prop.get("link"),
        "travel_to_attractions": list(prop.get("travel_to_attractions") or []),
        "airport_access": prop.get("airport_access"),
        "ranking_score": prop.get("ranking_score"),
        "recommendation_reasons": list(prop.get("recommendation_reasons") or []),
        "area_query": prop.get("area_query") or "",
        "provider": prop.get("provider", "serpapi_google_hotels"),
        "retrieved_at": prop.get("retrieved_at"),
        "segment_id": seg.get("segment_id", ""),
        "city": seg.get("city", ""),
        "check_in_date": seg.get("check_in_date", ""),
        "check_out_date": seg.get("check_out_date", ""),
        "nights": nights,
    }


def _build_hotel_sharing_options(
    hotels: list[dict[str, Any]],
    travelers: int,
    currency: str,
    nights: int | None = None,
    *,
    sort_by: str = "nightly_total",
    include_unpriced: bool = False,
    segment_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build hotel + room-sharing options sorted by price or ranking score."""
    enriched: list[dict[str, Any]] = []
    for h in hotels:
        rate = h.get("rate_per_night")
        if _numeric_rate(rate) == float("inf") and nights and nights > 0:
            tot = _numeric_rate(h.get("total_rate"))
            if tot < float("inf"):
                rate = round(tot / nights, 2)
        if _numeric_rate(rate) < float("inf"):
            enriched.append({**h, "rate_per_night": rate})
        elif include_unpriced:
            enriched.append({**h, "rate_per_night": None})

    if sort_by != "rank":
        enriched.sort(key=lambda h: _numeric_rate(h.get("rate_per_night")))

    options: list[dict[str, Any]] = []
    for prop in enriched:
        name = prop.get("name") or "Hotel"
        prop_type = (prop.get("type") or "hotel").lower()
        rate = prop.get("rate_per_night")
        curr = prop.get("currency") or currency
        has_price = _numeric_rate(rate) < float("inf")

        if not has_price:
            tier_specs = [("single_share", "Price Unavailable", 1, "per_room_per_night")]
        elif "rental" in prop_type or "villa" in prop_type or "apartment" in prop_type or "house" in prop_type:
            tier_specs = [("full_property", "Full Property / Group Stay", 1, "total_property_per_night")]
        elif travelers > 1:
            tier_specs = [
                ("3_share", "3-Sharing Bed", math.ceil(travelers / 3), "per_room_per_night"),
                ("2_share", "2-Sharing Bed", math.ceil(travelers / 2), "per_room_per_night"),
                ("single_share", "1-Sharing Bed (Single)", travelers, "per_room_per_night"),
            ]
        else:
            tier_specs = [("single_share", "1-Sharing Bed (Single)", 1, "per_room_per_night")]

        seen_room_counts: set[tuple[str, int]] = set()
        for code, label_txt, rooms, basis in tier_specs:
            if (code, rooms) in seen_room_counts:
                continue
            seen_room_counts.add((code, rooms))
            if has_price:
                nightly_total = round(_numeric_rate(rate) * rooms, 2)
                stay_total = round(nightly_total * nights, 2) if (nights and nights > 0) else None
                lbl = _format_hotel_label(
                    name=name,
                    sharing_label=label_txt,
                    rooms=rooms,
                    rate=rate,
                    currency=curr,
                    nights=nights,
                )
            else:
                nightly_total = None
                stay_total = None
                lbl = f"{name} (Price unavailable from provider)"

            options.append(
                _attach_option_metadata(
                    {
                        "label": lbl,
                        "name": name,
                        "sharing": code,
                        "sharing_label": label_txt,
                        "rate_per_night": rate,
                        "rooms_needed": rooms,
                        "nightly_total": nightly_total,
                        "nights": nights,
                        "stay_total": stay_total,
                        "accommodation_pricing_basis": basis,
                        "currency": curr,
                        "evidence_status": "live" if has_price else "unavailable",
                    },
                    prop,
                    nightly_total=nightly_total,
                    nights=nights,
                    stay_total=stay_total,
                    curr=curr,
                    segment_meta=segment_meta,
                )
            )

    if sort_by == "rank":
        options.sort(
            key=lambda opt: (
                0 if opt.get("nightly_total") is not None else 1,
                -float(opt.get("ranking_score") or 0.0),
                _numeric_rate(opt.get("nightly_total")),
            )
        )
    else:
        options.sort(key=lambda opt: _numeric_rate(opt.get("nightly_total")))

    seg_prefix = (segment_meta or {}).get("segment_id")
    for idx, opt in enumerate(options):
        opt["id"] = f"{seg_prefix}_hotel_{idx}" if seg_prefix else f"hotel_{idx}"
    return options


def _compute_hotel_search_signature(
    city_segments: list[dict[str, Any]],
    areas: list[dict[str, Any]],
    selected_attractions: list[dict[str, Any]],
    adults: int,
    children: int,
    currency: str,
) -> str:
    payload = {
        "segments": [
            (s.get("city"), s.get("check_in_date"), s.get("check_out_date"), s.get("nights"))
            for s in city_segments
        ],
        "areas": [(a.get("city"), a.get("query_location")) for a in areas],
        "attractions": sorted(str(a.get("name") or "") for a in selected_attractions),
        "adults": adults,
        "children": children,
        "currency": currency,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def _enrich_missing_hotel_coordinates(
    hotels: list[dict[str, Any]],
    city: str,
    geocode_fn: Any,
) -> list[dict[str, Any]]:
    """Use Geoapify Forward Geocoding only for hotels missing coordinates from SerpAPI."""
    out: list[dict[str, Any]] = []
    geo_disabled = False
    for h in hotels:
        coords = h.get("coordinates")
        if coords and coords.get("latitude") is not None and coords.get("longitude") is not None:
            out.append(h)
            continue
        if geo_disabled or not h.get("name"):
            out.append(h)
            continue
        res = geocode_fn(f"{h['name']}, {city}", limit=1)
        if res.get("status") == "configuration_error":
            geo_disabled = True
            out.append(h)
            continue
        loc = res.get("location") if res.get("available") else None
        if loc and loc.get("coordinates"):
            out.append(
                {
                    **h,
                    "coordinates": loc["coordinates"],
                    "address": h.get("address") or loc.get("formatted", ""),
                }
            )
        else:
            out.append(h)
    return out


def hotel_agent(state: TravelState) -> dict[str, Any]:
    """Fetch attraction-aware, occupancy-accurate live hotels across city segments and rank them."""
    started = time.perf_counter()
    constraints = state.get("normalized_constraints") or state.get("trip_constraints") or {}
    destination = constraints.get("destination") or ""
    dep_date = constraints.get("departure_date") or ""
    ret_date = constraints.get("return_date") or ""
    adults = int(constraints.get("travelers_count") or 1)
    children = max(0, int(constraints.get("children_count") or 0))
    raw_nights = constraints.get("nights")
    nights = int(raw_nights) if isinstance(raw_nights, int) and raw_nights > 0 else None
    currency = constraints.get("currency") or "INR"

    if _has_past_departure_error(constraints):
        h_out = HotelAgentOutput(
            status="skipped",
            currency=currency,
            price_type="unavailable",
            retrieved_at=utc_now_iso(),
            notes=["Departure date is in the past; live hotel search skipped."],
        ).model_dump()
        return {
            "hotel_results": (
                f"Skipped live hotel search because departure_date "
                f"({dep_date or 'provided'}) is in the past. Please provide future travel dates."
            ),
            "hotel_results_data": h_out,
            "hotel_options": [],
            "hotel_segments": [],
            "agent_statuses": {"hotel_agent": "skipped"},
            "messages": [AIMessage(content="Hotel search skipped for past travel dates.")],
            "llm_calls": 0,
        }

    city_segments = list(state.get("city_segments") or [])
    if not city_segments and destination:
        cities = list(constraints.get("cities") or []) or [destination]
        city_segments = allocate_city_segments(cities, dep_date, ret_date, nights)

    recommended_areas = list(state.get("recommended_hotel_areas") or [])
    selected_attractions = list(state.get("selected_attractions") or [])
    sig = _compute_hotel_search_signature(
        city_segments,
        recommended_areas,
        selected_attractions,
        adults,
        children,
        currency,
    )
    if state.get("hotel_search_signature") == sig and (state.get("hotel_options") or state.get("hotel_segments")):
        logger.info("[hotel_agent] cache hit for signature=%s; skipping redundant API calls", sig[:10])
        return {}

    sh_fn = resolve_dep("search_serpapi_hotels", search_serpapi_hotels)
    geocode_fn = resolve_dep("geocode_geoapify", geocode_geoapify)
    tav_sdk_fn = resolve_dep("search_tavily", search_tavily)
    tav_mcp_fn = resolve_dep("tavily_mcp_search", tavily_mcp_search)

    dest_iata = str(constraints.get("destination_iata") or "").strip().upper()
    airport_coords = get_airport_coordinates(dest_iata)

    hotel_segments: list[dict[str, Any]] = []
    all_options: list[dict[str, Any]] = []
    segment_summaries: list[str] = []
    last_error_status = ""
    has_live_results = False
    sort_mode = "rank" if selected_attractions else "nightly_total"
    default_rooms = math.ceil(adults / 2) if adults > 1 else 1

    for seg in city_segments or [
        {
            "segment_id": "seg_0_default",
            "city": destination,
            "check_in_date": dep_date,
            "check_out_date": ret_date,
            "nights": nights or 1,
        }
    ]:
        seg_city = seg.get("city") or destination
        seg_in = seg.get("check_in_date") or dep_date
        seg_out = seg.get("check_out_date") or ret_date
        seg_nights = int(seg.get("nights") or nights or 1)
        seg_areas = [
            a for a in recommended_areas
            if a.get("segment_id") == seg.get("segment_id") or a.get("city", "").lower() == seg_city.lower()
        ]
        search_areas = [a.get("query_location", "") for a in seg_areas if a.get("query_location")] or [""]

        dedup_props: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        seg_checked_at = ""

        for area_q in search_areas:
            kwargs: dict[str, Any] = {
                "destination": seg_city,
                "check_in_date": seg_in,
                "check_out_date": seg_out,
                "adults": adults,
                "currency": currency,
            }
            if children > 0:
                kwargs["children"] = children
            if area_q and area_q.lower() != seg_city.lower():
                kwargs["area_query"] = area_q

            res = sh_fn(**kwargs)
            if res.get("available"):
                has_live_results = True
                seg_checked_at = seg_checked_at or str(res.get("checked_at_utc") or "")
                for prop in res.get("hotels") or []:
                    key = str(prop.get("hotel_id") or prop.get("property_token") or prop.get("name") or "").strip().lower()
                    if key and key in seen_keys:
                        continue
                    if key:
                        seen_keys.add(key)
                    dedup_props.append(prop)
            else:
                last_error_status = str(res.get("status") or last_error_status)

        if not dedup_props:
            continue

        dedup_props = _enrich_missing_hotel_coordinates(dedup_props, seg_city, geocode_fn)
        seg_attrs = [
            a for a in selected_attractions
            if not a.get("city") or a.get("city", "").strip().lower() == seg_city.lower()
        ] or selected_attractions

        routed = evaluate_hotel_routes(
            dedup_props,
            seg_attrs,
            airport_coords=airport_coords if len(city_segments) <= 1 else None,
        )
        ranked = rank_hotels(
            routed,
            nights=seg_nights,
            rooms_needed=default_rooms,
            adults=adults,
            children=children,
        )
        seg_opts = _build_hotel_sharing_options(
            ranked,
            travelers=adults,
            currency=currency,
            nights=seg_nights,
            sort_by=sort_mode,
            include_unpriced=True,
            segment_meta=seg if len(city_segments) > 1 else None,
        )
        hotel_segments.append(
            {
                "segment_id": seg.get("segment_id"),
                "city": seg_city,
                "check_in_date": seg_in,
                "check_out_date": seg_out,
                "nights": seg_nights,
                "areas_searched": [a for a in search_areas if a] or [seg_city],
                "options": seg_opts,
            }
        )
        all_options.extend(seg_opts)
        segment_summaries.append(
            f"[{seg_city} · {seg_in} to {seg_out} ({seg_nights} nights) · checked {seg_checked_at}]\n"
            + "\n".join(
                f"- {o['label']} | score={o.get('ranking_score')} | {'; '.join((o.get('recommendation_reasons') or [])[:2])}"
                for o in seg_opts[:8]
            )
        )

    if has_live_results and all_options:
        hotel_results = (
            f"Live Google Hotels Results (adults={adults}, children={children}):\n"
            + "\n\n".join(segment_summaries)
        )
    elif last_error_status == "no_results":
        hotel_results = (
            f"No live hotel pricing offers were returned by SerpApi Google Hotels for {destination} "
            f"({dep_date} to {ret_date}, adults={adults}, children={children}, {currency}). "
            "Do not reuse prices from a different occupancy."
        )
    else:
        query = f"Best hotels for {state['user_query']}"
        tavily_res = tav_sdk_fn(query, max_results=5)
        if tavily_res.get("available"):
            hotel_results = f"Non-live hotel guidance (Tavily):\n{tavily_res['results']}"
        else:
            try:
                hotel_results = asyncio.run(tav_mcp_fn(query))
            except Exception as exc:
                logger.warning("[hotel_agent] fallback used: %s", type(exc).__name__)
                hotel_results = (
                    "Live hotel search is temporarily unavailable. "
                    "Provide general accommodation and neighborhood "
                    "guidance based on the destination and clearly "
                    "label it as non-live advice."
                )

    # Provide initial draft selection (user_selected=False) so downstream Route/Budget/Critic work autonomously.
    existing_hotel = state.get("selected_hotel") or {}
    existing_hotels = dict(state.get("selected_hotels") or {})
    draft_selected_hotel = dict(existing_hotel) if existing_hotel else {}
    draft_selected_hotels = dict(existing_hotels)
    if not draft_selected_hotel and all_options:
        priced = [o for o in all_options if o.get("stay_total") is not None or o.get("rate_per_night") is not None]
        if priced:
            top = dict(priced[0])
            top["user_selected"] = False
            draft_selected_hotel = top
    if len(hotel_segments) > 1 and not draft_selected_hotels:
        for seg in hotel_segments:
            seg_id = str(seg.get("segment_id") or "")
            seg_opts_list = seg.get("options") or []
            priced_seg = [o for o in seg_opts_list if o.get("stay_total") is not None or o.get("rate_per_night") is not None]
            if seg_id and priced_seg:
                pick = dict(priced_seg[0])
                pick["user_selected"] = False
                draft_selected_hotels[seg_id] = pick

    h_status = "success" if (has_live_results and all_options) else ("no_results" if last_error_status == "no_results" else "api_error")
    h_price_type = "actual_quote" if (has_live_results and any(o.get("rate_per_night") is not None or o.get("stay_total") is not None for o in all_options)) else "unavailable"
    h_data = HotelAgentOutput(
        status=h_status,
        options=all_options,
        segments=hotel_segments,
        selected_option=draft_selected_hotel,
        currency=currency,
        price_type=h_price_type,
        source="serpapi_google_hotels" if has_live_results else "tavily",
        retrieved_at=utc_now_iso(),
        notes=[] if has_live_results else ["No live SerpApi Google Hotels offers returned."],
    ).model_dump()

    logger.info(
        "[hotel_agent] completed (%d options across %d segment(s)) in %.2fs",
        len(all_options),
        len(hotel_segments),
        time.perf_counter() - started,
    )
    return {
        "hotel_results": hotel_results,
        "hotel_results_data": h_data,
        "hotel_options": all_options,
        "hotel_segments": hotel_segments,
        "selected_hotel": draft_selected_hotel,
        "selected_hotels": draft_selected_hotels,
        "hotel_search_signature": sig,
        "agent_statuses": {"hotel_agent": "completed" if h_status == "success" else ("partial" if h_status == "no_results" else "failed")},
        "messages": [AIMessage(content="Hotel information processed.")],
        "llm_calls": 0,
    }
