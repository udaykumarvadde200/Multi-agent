"""Deterministic, explainable Python hotel ranking engine."""

from __future__ import annotations

import math
from typing import Any


PREFERRED_AMENITIES = {
    "free wi-fi",
    "wifi",
    "wi-fi",
    "breakfast",
    "free breakfast",
    "air conditioning",
    "parking",
    "free parking",
    "airport shuttle",
    "pool",
    "fitness",
    "family",
}


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(str(val).replace(",", "").strip())
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _resolve_hotel_prices(hotel: dict[str, Any], nights: int, rooms: int) -> dict[str, Any]:
    """Compute canonical total-stay vs per-night price metadata without ever treating missing prices as zero."""
    rate_per_night = _to_float(hotel.get("rate_per_night"))
    total_rate = _to_float(hotel.get("total_rate"))
    curr = str(hotel.get("currency") or "INR").strip().upper()
    orig_curr = str(hotel.get("original_currency") or curr).strip().upper()
    basis = str(hotel.get("accommodation_pricing_basis") or "per_room_per_night").lower()
    effective_rooms = 1 if basis == "total_property_per_night" else max(1, int(rooms or 1))
    effective_nights = max(1, int(nights or 1))

    per_night_all_rooms: float | None = None
    total_stay_all_rooms: float | None = None
    price_status = "unavailable"

    if total_rate is not None and total_rate > 0:
        total_stay_all_rooms = round(total_rate * effective_rooms, 2)
        if rate_per_night is None or rate_per_night <= 0:
            rate_per_night = round(total_rate / effective_nights, 2)
        per_night_all_rooms = round(rate_per_night * effective_rooms, 2)
        price_status = "provider_returned"
    elif rate_per_night is not None and rate_per_night > 0:
        per_night_all_rooms = round(rate_per_night * effective_rooms, 2)
        total_stay_all_rooms = round(per_night_all_rooms * effective_nights, 2)
        price_status = "derived_from_nightly"

    return {
        "amount": total_stay_all_rooms,
        "per_night_room_rate": round(rate_per_night, 2) if (rate_per_night is not None and rate_per_night > 0) else None,
        "per_night_total": per_night_all_rooms,
        "currency": curr,
        "original_amount": hotel.get("original_total_rate") or hotel.get("original_rate_per_night"),
        "original_currency": orig_curr,
        "converted": bool(hotel.get("currency_converted", False)),
        "exchange_rate": hotel.get("exchange_rate"),
        "price_type": "total_stay",
        "status": price_status,
    }


def _attraction_travel_stats(legs: list[dict[str, Any]]) -> tuple[float | None, float | None, str]:
    durations = [_to_float(l.get("duration_minutes")) for l in legs]
    valid_durs = [d for d in durations if d is not None]
    distances = [_to_float(l.get("distance_km")) for l in legs]
    valid_dists = [d for d in distances if d is not None]

    avg_dur = round(sum(valid_durs) / len(valid_durs), 1) if valid_durs else None
    avg_dist = round(sum(valid_dists) / len(valid_dists), 2) if valid_dists else None
    src = "geoapify_routes" if valid_durs else ("haversine_estimate" if valid_dists else "unavailable")
    return avg_dur, avg_dist, src


def rank_hotels(
    hotels: list[dict[str, Any]],
    *,
    nights: int = 1,
    rooms_needed: int = 1,
    adults: int = 2,
    children: int = 0,
    budget_remaining: float | None = None,
) -> list[dict[str, Any]]:
    """Rank hotels deterministically using travel time, total stay price, rating, capacity, amenities, and airport access."""
    if not hotels:
        return []

    prepared: list[dict[str, Any]] = []
    for idx, h in enumerate(hotels):
        price_obj = _resolve_hotel_prices(h, nights=nights, rooms=rooms_needed)
        legs = list(h.get("travel_to_attractions") or [])
        avg_dur, avg_dist, travel_src = _attraction_travel_stats(legs)
        airport_acc = h.get("airport_access") or {}
        air_dur = _to_float(airport_acc.get("duration_minutes"))
        air_dist = _to_float(airport_acc.get("distance_km"))

        prepared.append(
            {
                "raw": h,
                "idx": idx,
                "price": price_obj,
                "avg_dur": avg_dur,
                "avg_dist": avg_dist,
                "travel_src": travel_src,
                "air_dur": air_dur,
                "air_dist": air_dist,
            }
        )

    all_prices = [p["price"]["amount"] for p in prepared if p["price"]["amount"] is not None]
    min_price = min(all_prices) if all_prices else None
    max_price = max(all_prices) if all_prices else None

    all_travels = [
        (p["avg_dur"] if p["avg_dur"] is not None else p["avg_dist"])
        for p in prepared
        if (p["avg_dur"] is not None or p["avg_dist"] is not None)
    ]
    min_travel = min(all_travels) if all_travels else None
    max_travel = max(all_travels) if all_travels else None

    all_airports = [
        (p["air_dur"] if p["air_dur"] is not None else p["air_dist"])
        for p in prepared
        if (p["air_dur"] is not None or p["air_dist"] is not None)
    ]
    min_air = min(all_airports) if all_airports else None
    max_air = max(all_airports) if all_airports else None

    ranked: list[dict[str, Any]] = []
    for item in prepared:
        h = item["raw"]
        price_obj = item["price"]

        # 1. Attraction Travel Convenience (35 pts)
        t_metric = item["avg_dur"] if item["avg_dur"] is not None else item["avg_dist"]
        if t_metric is not None and min_travel is not None and max_travel is not None:
            if max_travel == min_travel:
                travel_score = 35.0
            else:
                travel_score = 35.0 * (1.0 - (t_metric - min_travel) / (max_travel - min_travel))
        else:
            travel_score = 12.0  # Neutral penalty when coordinates/routes are missing

        # 2. Total Stay Price (25 pts) — missing price never treated as free/zero
        p_amt = price_obj["amount"]
        if p_amt is not None and min_price is not None and max_price is not None:
            if max_price == min_price:
                price_score = 25.0
            else:
                price_score = 25.0 * (1.0 - (p_amt - min_price) / (max_price - min_price))
            if budget_remaining is not None and budget_remaining > 0 and p_amt > budget_remaining:
                price_score *= 0.65
        else:
            price_score = 0.0

        # 3. Rating & Review Volume (20 pts)
        rating_val = _to_float(h.get("rating"))
        reviews_val = _to_float(h.get("review_count") if h.get("review_count") is not None else h.get("reviews")) or 0.0
        if rating_val is not None:
            rating_norm = max(0.0, min(1.0, (rating_val - 2.5) / 2.5))
            review_conf = min(1.0, math.log10(max(1.0, reviews_val) + 1.0) / 3.0)
            rating_score = 20.0 * (0.75 * rating_norm + 0.25 * review_conf)
        else:
            rating_score = 6.0

        # 4. Guest Capacity & Amenities (15 pts = 10 capacity + 5 amenities)
        total_guests = max(1, int(adults or 1)) + max(0, int(children or 0))
        prop_type = str(h.get("type") or "hotel").lower()
        amenities = [str(a).strip() for a in (h.get("amenities") or []) if str(a).strip()]
        amen_lower = " ".join(amenities).lower()
        capacity_score = 10.0
        if children > 0 and ("family" in amen_lower or "apartment" in prop_type or "villa" in prop_type or rooms_needed >= 1):
            capacity_score = 10.0
        elif total_guests > 3 and "single" in prop_type:
            capacity_score = 6.0

        matched_amens = sum(1 for key in PREFERRED_AMENITIES if key in amen_lower)
        amenity_score = min(5.0, matched_amens * 1.25)

        # 5. Airport Accessibility (5 pts)
        air_metric = item["air_dur"] if item["air_dur"] is not None else item["air_dist"]
        if air_metric is not None and min_air is not None and max_air is not None:
            if max_air == min_air:
                air_score = 5.0
            else:
                air_score = 5.0 * (1.0 - (air_metric - min_air) / (max_air - min_air))
        else:
            air_score = 2.5

        total_score = round(travel_score + price_score + rating_score + capacity_score + amenity_score + air_score, 2)

        reasons: list[str] = []
        if item["avg_dur"] is not None:
            dist_part = f" ({item['avg_dist']} km)" if item["avg_dist"] is not None else ""
            reasons.append(f"Avg {item['avg_dur']} min{dist_part} drive to selected attractions")
        elif item["avg_dist"] is not None:
            reasons.append(f"Avg {item['avg_dist']} km straight-line from selected attractions (road route unavailable)")
        else:
            reasons.append("Attraction distance unavailable (missing hotel or attraction coordinates)")

        if p_amt is not None:
            curr = price_obj["currency"]
            status_lbl = "provider total" if price_obj["status"] == "provider_returned" else "estimated from nightly rate"
            reasons.append(f"Total stay: {p_amt:g} {curr} for {nights} night(s) ({status_lbl})")
        else:
            reasons.append("Total stay price unavailable from provider (not treated as zero)")

        if rating_val is not None:
            rev_txt = f" ({int(reviews_val)} reviews)" if reviews_val else ""
            reasons.append(f"Guest rating: {rating_val:g}/5{rev_txt}")
        if amenities:
            reasons.append("Key amenities: " + ", ".join(amenities[:4]))
        if item["air_dur"] is not None:
            reasons.append(f"Airport access: ~{item['air_dur']} min ({item['air_dist']} km)")
        elif item["air_dist"] is not None:
            reasons.append(f"Airport distance: ~{item['air_dist']} km straight-line")

        ranked.append(
            {
                "hotel_id": h.get("hotel_id") or h.get("property_token") or f"hotel_{item['idx']}",
                "name": h.get("name") or "Hotel",
                "type": h.get("type") or "hotel",
                "address": h.get("address") or "",
                "coordinates": h.get("coordinates"),
                "price": price_obj,
                "rate_per_night": price_obj["per_night_room_rate"],
                "total_rate": price_obj["amount"],
                "currency": price_obj["currency"],
                "rating": rating_val,
                "review_count": int(reviews_val) if reviews_val else h.get("review_count"),
                "amenities": amenities,
                "images": list(h.get("images") or []),
                "image_url": h.get("image_url"),
                "booking_url": h.get("booking_url") or h.get("link"),
                "travel_to_attractions": list(h.get("travel_to_attractions") or []),
                "airport_access": h.get("airport_access"),
                "ranking_score": total_score,
                "recommendation_reasons": reasons,
                "area_query": h.get("area_query", ""),
                "provider": h.get("provider", "serpapi_google_hotels"),
                "retrieved_at": h.get("retrieved_at"),
                "evidence_status": "live" if price_obj["status"] != "unavailable" else "unavailable",
            }
        )

    ranked.sort(
        key=lambda x: (
            1 if x["price"]["status"] == "unavailable" else 0,
            -float(x["ranking_score"]),
            x["price"]["amount"] if x["price"]["amount"] is not None else float("inf"),
        )
    )
    return ranked
