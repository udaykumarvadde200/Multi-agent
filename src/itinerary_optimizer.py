"""Clock-driven deterministic itinerary optimizer using flight times, route matrix durations, and category pacing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import os
import re
from typing import Any

from src.route_planner import haversine_km
from src.schemas import DailyItinerarySchema, DayActivitySchema

FULL_DAY_PARK_KEYWORDS = (
    "universal studios",
    "disneyland",
    "disneysea",
    "wonderla",
    "imagica",
    "ferrari world",
    "water park",
    "theme park",
    "amusement park",
)


@dataclass(frozen=True)
class ScheduleConfig:
    """Configurable pacing & clock boundaries (zero hardcoded destination rules)."""

    day_start_min: int = int(os.getenv("ITINERARY_DAY_START_MIN", str(9 * 60 + 30)))
    day_end_min: int = int(os.getenv("ITINERARY_DAY_END_MIN", str(20 * 60)))
    default_arrival_min: int = int(os.getenv("ITINERARY_DEFAULT_ARRIVAL_MIN", str(10 * 60)))
    checkin_buffer_min: int = int(os.getenv("ITINERARY_CHECKIN_BUFFER_MIN", "60"))
    checkout_buffer_min: int = int(os.getenv("ITINERARY_CHECKOUT_BUFFER_MIN", "45"))
    airport_departure_buffer_min: int = int(os.getenv("ITINERARY_AIRPORT_BUFFER_MIN", "120"))
    unverified_transfer_buffer_min: int = int(os.getenv("ITINERARY_TRANSFER_BUFFER_MIN", "45"))
    lunch_earliest_min: int = 12 * 60
    lunch_latest_min: int = 14 * 60 + 30
    lunch_duration_min: int = 60
    dinner_earliest_min: int = 19 * 60
    dinner_duration_min: int = 90
    full_day_park_min: int = 360


DEFAULT_SCHEDULE_CONFIG = ScheduleConfig()


def _parse_clock_minutes(raw_time: Any) -> int | None:
    """Parse ISO timestamps ('2026-12-25 14:35'), 24h ('14:35'), or 12h ('2:35 PM') to minutes since midnight."""
    text = str(raw_time or "").strip()
    if not text:
        return None
    m12 = re.search(r"\b(\d{1,2}):(\d{2})\s*(AM|PM)\b", text, re.IGNORECASE)
    if m12:
        hr = int(m12.group(1)) % 12
        if m12.group(3).upper() == "PM":
            hr += 12
        mn = int(m12.group(2))
        if 0 <= hr <= 23 and 0 <= mn <= 59:
            return hr * 60 + mn
    m24 = re.search(r"(?:^|[T\s])([01]?\d|2[0-3]):([0-5]\d)(?::\d{2})?(?:$|\s|Z|[+-])", text)
    if m24:
        return int(m24.group(1)) * 60 + int(m24.group(2))
    return None


def _format_hhmm(minutes: int) -> str:
    clamped = max(0, int(minutes)) % (24 * 60)
    return f"{clamped // 60:02d}:{clamped % 60:02d}"


def _round_up_5(minutes: float) -> int:
    return int(math.ceil(minutes / 5.0) * 5)


def _period_label(start_min: int) -> str:
    """Derive human-readable period label strictly from actual clock time."""
    if start_min < 10 * 60 + 30:
        return "Morning"
    if start_min < 12 * 60:
        return "Late Morning"
    if start_min < 13 * 60 + 30:
        return "Midday"
    if start_min < 16 * 60:
        return "Afternoon"
    if start_min < 18 * 60:
        return "Late Afternoon"
    return "Evening"


def _format_slot(start_min: int, end_min: int | None = None) -> str:
    label = _period_label(start_min)
    if end_min is not None and end_min > start_min:
        return f"{label} ({_format_hhmm(start_min)} - {_format_hhmm(end_min)})"
    return f"{label} ({_format_hhmm(start_min)})"


def _is_full_day_park(attraction: dict[str, Any]) -> bool:
    name = str(attraction.get("name") or "").lower()
    cats = " ".join(str(c).lower() for c in (attraction.get("categories") or []))
    return any(k in name for k in FULL_DAY_PARK_KEYWORDS) or "theme_park" in cats


def _estimate_visit_duration(attraction: dict[str, Any], cfg: ScheduleConfig) -> int:
    if _is_full_day_park(attraction):
        return cfg.full_day_park_min
    cats = " ".join(str(c).lower() for c in (attraction.get("categories") or []))
    if any(k in cats for k in ("museum", "heritage", "castle", "palace", "fort", "zoo", "aquarium")):
        return 120
    if any(k in cats for k in ("park", "garden", "beach", "natural")):
        return 90
    if any(k in cats for k in ("religion", "place_of_worship", "artwork", "memorial", "monument", "viewpoint")):
        return 60
    return 90


def _get_coords(item: dict[str, Any]) -> tuple[float, float] | None:
    nested = item.get("coordinates") if isinstance(item.get("coordinates"), dict) else {}
    lat = nested.get("latitude") if nested.get("latitude") is not None else item.get("latitude")
    lon = nested.get("longitude") if nested.get("longitude") is not None else item.get("longitude")
    if lat is None or lon is None:
        return None
    try:
        return float(lat), float(lon)
    except (TypeError, ValueError):
        return None


def _nearest_neighbor_order(
    attractions: list[dict[str, Any]],
    start_coords: tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    remaining = list(attractions)
    ordered: list[dict[str, Any]] = []
    cur = start_coords
    while remaining:
        if cur is None:
            nxt = remaining.pop(0)
        else:
            best_idx = 0
            best_dist = float("inf")
            for idx, item in enumerate(remaining):
                c = _get_coords(item)
                d = haversine_km(cur[0], cur[1], c[0], c[1]) if c else 9999.0
                if d < best_dist:
                    best_dist = d
                    best_idx = idx
            nxt = remaining.pop(best_idx)
        ordered.append(nxt)
        nxt_c = _get_coords(nxt)
        if nxt_c:
            cur = nxt_c
    return ordered


def _lookup_leg(
    origin_name: str,
    dest_name: str,
    route_results: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not route_results:
        return None
    o_low = origin_name.strip().lower()
    d_low = dest_name.strip().lower()
    for pool_key in ("hotel_to_attractions", "attraction_to_attractions"):
        for leg in route_results.get(pool_key) or []:
            lo = str(leg.get("origin_name") or "").strip().lower()
            ld = str(leg.get("destination_name") or leg.get("attraction") or "").strip().lower()
            if (lo == o_low and ld == d_low) or (lo == d_low and ld == o_low):
                return leg
    return None


def build_daily_schedule(
    *,
    attractions: list[dict[str, Any]],
    hotel: dict[str, Any] | None,
    route_results: dict[str, Any] | None,
    constraints: dict[str, Any],
    selected_flight: dict[str, Any] | None = None,
    config: ScheduleConfig = DEFAULT_SCHEDULE_CONFIG,
) -> tuple[list[DailyItinerarySchema], list[str]]:
    """Schedule activities along a monotonic clock cursor derived from flight times, route durations, and meal windows."""
    warnings: list[str] = []
    cal_days = max(1, int(constraints.get("calendar_days") or 1))
    nights = constraints.get("nights")
    exact_nights = int(nights) if nights is not None else max(0, cal_days - 1)
    city = str(constraints.get("destination") or "").strip()
    dep_str = str(constraints.get("departure_date") or "").strip()
    base_date = None
    if dep_str:
        try:
            base_date = datetime.strptime(dep_str, "%Y-%m-%d").date()
        except ValueError:
            base_date = None

    hotel_name = str((hotel or {}).get("name") or "Hotel")
    hotel_coords = _get_coords(hotel or {})
    ordered = _nearest_neighbor_order(list(attractions or []), start_coords=hotel_coords)

    full_day_parks = [a for a in ordered if _is_full_day_park(a)]
    regular_queue = [a for a in ordered if not _is_full_day_park(a)]

    # Reserve dedicated full days for theme parks (prefer middle full days when trip >= 3 days)
    reserved_park_by_day: dict[int, dict[str, Any]] = {}
    park_candidates = (list(range(1, cal_days - 1)) + [0, cal_days - 1]) if cal_days >= 3 else list(range(cal_days))
    for park in full_day_parks:
        slot = next((d for d in park_candidates if d not in reserved_park_by_day), None)
        if slot is not None:
            reserved_park_by_day[slot] = park
        else:
            warnings.append(f"Trip duration ({cal_days} days) is tight for full-day park '{park.get('name')}'.")

    air_leg = (route_results or {}).get("airport_to_hotel") or {}
    verified_air_min = (
        _round_up_5(float(air_leg["duration_minutes"]))
        if air_leg.get("status") == "provider_returned" and air_leg.get("duration_minutes") is not None
        else None
    )
    transfer_advance = verified_air_min if verified_air_min is not None else config.unverified_transfer_buffer_min

    flight_arr_min = _parse_clock_minutes((selected_flight or {}).get("arrival_time"))
    ret_flight = (selected_flight or {}).get("return_flight") or {}
    flight_ret_dep_min = _parse_clock_minutes(ret_flight.get("departure_time"))

    days: list[DailyItinerarySchema] = []
    for day_idx in range(cal_days):
        day_num = day_idx + 1
        d_date = (base_date + timedelta(days=day_idx)).isoformat() if base_date else ""
        is_first = day_idx == 0
        is_last = day_idx == cal_days - 1
        has_hotel_night = day_idx < exact_nights

        acts: list[DayActivitySchema] = []
        day_warns: list[str] = []
        prev_loc = hotel_name
        lunch_done = False

        # Initialize clock cursor & cutoff dynamically for this day
        if is_first:
            arr_start = flight_arr_min if flight_arr_min is not None else config.default_arrival_min
            arr_note = (
                "Scheduled from selected flight arrival time."
                if flight_arr_min is not None
                else "Flight arrival time not provided; clock anchored to default morning arrival."
            )
            acts.append(
                DayActivitySchema(
                    time_slot=_format_slot(arr_start, arr_start + transfer_advance),
                    activity_type="arrival",
                    title=f"Arrive in {city or 'destination'} & transfer to {hotel_name}",
                    location=hotel_name,
                    duration_minutes=transfer_advance,
                    travel_from_prev_minutes=air_leg.get("duration_minutes"),
                    travel_from_prev_km=air_leg.get("distance_km"),
                    travel_status=str(air_leg.get("status") or "unavailable"),
                    price_type="estimated",
                    notes=arr_note,
                )
            )
            cursor = arr_start + transfer_advance
            if cursor >= config.lunch_earliest_min and cursor <= config.lunch_latest_min:
                acts.append(
                    DayActivitySchema(
                        time_slot=_format_slot(cursor, cursor + config.lunch_duration_min),
                        activity_type="meal",
                        title="Lunch & rest break",
                        location=city or hotel_name,
                        duration_minutes=config.lunch_duration_min,
                        price_type="estimated",
                    )
                )
                cursor += config.lunch_duration_min
                lunch_done = True
            acts.append(
                DayActivitySchema(
                    time_slot=_format_slot(cursor, cursor + config.checkin_buffer_min),
                    activity_type="checkin",
                    title=f"Hotel check-in & freshen up at {hotel_name}",
                    location=hotel_name,
                    duration_minutes=config.checkin_buffer_min,
                    price_type="actual_quote" if (hotel or {}).get("stay_total") else "unavailable",
                )
            )
            cursor += config.checkin_buffer_min
            day_cutoff = config.day_end_min
        elif is_last:
            cursor = max(8 * 60, config.day_start_min - 30)
            acts.append(
                DayActivitySchema(
                    time_slot=_format_slot(cursor, cursor + config.checkout_buffer_min),
                    activity_type="checkout",
                    title=f"Check out from {hotel_name} (0 hotel nights tonight)",
                    location=hotel_name,
                    duration_minutes=config.checkout_buffer_min,
                )
            )
            cursor += config.checkout_buffer_min
            if flight_ret_dep_min is not None:
                day_cutoff = max(cursor, flight_ret_dep_min - config.airport_departure_buffer_min - transfer_advance)
            else:
                day_cutoff = config.day_end_min - transfer_advance
        else:
            cursor = config.day_start_min
            day_cutoff = config.day_end_min

        # Dedicated full-day theme park (never mixed with extra sightseeing stops)
        if day_idx in reserved_park_by_day:
            park = reserved_park_by_day[day_idx]
            park_name = str(park.get("name") or "Theme Park")
            leg = _lookup_leg(prev_loc, park_name, route_results)
            park_start = cursor
            park_end = min(config.day_end_min, park_start + config.full_day_park_min)
            if park_end - park_start < 240:
                day_warns.append(f"Arrival/departure window leaves limited time for full-day park '{park_name}'.")
            acts.append(
                DayActivitySchema(
                    time_slot=_format_slot(park_start, max(park_start + 60, park_end)),
                    activity_type="sightseeing",
                    title=park_name,
                    location=str(park.get("formatted_address") or park.get("area") or city),
                    duration_minutes=config.full_day_park_min,
                    travel_from_prev_minutes=leg.get("duration_minutes") if leg else None,
                    travel_from_prev_km=leg.get("distance_km") if leg else None,
                    travel_status=str((leg or {}).get("status") or "unavailable"),
                    opening_hours=str(park.get("opening_hours") or "not_verified"),
                    estimated_cost=None,
                    price_type="unavailable",
                )
            )
            cursor = max(park_start + 60, park_end)
            lunch_done = True
            theme = f"Full-Day Park: {park_name}"
        else:
            # Count only remaining non-park days that actually have usable sightseeing time
            # (e.g., do not reserve stops for a final morning whose return flight departs too early).
            last_day_usable = True
            if cal_days - 1 not in reserved_park_by_day and flight_ret_dep_min is not None:
                last_start = max(8 * 60, config.day_start_min - 30) + config.checkout_buffer_min
                last_cutoff = flight_ret_dep_min - config.airport_departure_buffer_min - transfer_advance
                last_day_usable = (last_cutoff - last_start) >= 90
            non_park_days_left = max(
                1,
                sum(
                    1
                    for d in range(day_idx, cal_days)
                    if d not in reserved_park_by_day and not (d == cal_days - 1 and not last_day_usable)
                ),
            )
            target_today = math.ceil(len(regular_queue) / non_park_days_left) if regular_queue else 0
            placed_today = 0

            while regular_queue and placed_today < target_today:
                nxt = regular_queue[0]
                nxt_name = str(nxt.get("name") or "Attraction")
                leg = _lookup_leg(prev_loc, nxt_name, route_results)
                verified_leg_min = (
                    _round_up_5(float(leg["duration_minutes"]))
                    if leg and leg.get("status") == "provider_returned" and leg.get("duration_minutes") is not None
                    else None
                )
                transit_step = verified_leg_min if verified_leg_min is not None else 20

                # Insert lunch cleanly before starting an afternoon stop when crossing lunch window
                if not lunch_done and cursor >= config.lunch_earliest_min and cursor <= config.lunch_latest_min:
                    if cursor + config.lunch_duration_min > day_cutoff:
                        break
                    acts.append(
                        DayActivitySchema(
                            time_slot=_format_slot(cursor, cursor + config.lunch_duration_min),
                            activity_type="meal",
                            title="Lunch & rest break",
                            location=str(nxt.get("area") or city),
                            duration_minutes=config.lunch_duration_min,
                            price_type="estimated",
                        )
                    )
                    cursor += config.lunch_duration_min
                    lunch_done = True

                visit_dur = _estimate_visit_duration(nxt, config)
                start_min = cursor + transit_step
                end_min = start_min + visit_dur
                if end_min > day_cutoff:
                    # Does not fit inside today's clock window; leave in queue for next day
                    break

                regular_queue.pop(0)
                acts.append(
                    DayActivitySchema(
                        time_slot=_format_slot(start_min, end_min),
                        activity_type="sightseeing",
                        title=nxt_name,
                        location=str(nxt.get("formatted_address") or nxt.get("area") or city),
                        duration_minutes=visit_dur,
                        travel_from_prev_minutes=leg.get("duration_minutes") if leg else None,
                        travel_from_prev_km=leg.get("distance_km") if leg else None,
                        travel_status=str((leg or {}).get("status") or "unavailable"),
                        opening_hours=str(nxt.get("opening_hours") or "not_verified"),
                        estimated_cost=None,
                        price_type="unavailable",
                    )
                )
                prev_loc = nxt_name
                cursor = end_min
                placed_today += 1

                if not lunch_done and cursor >= config.lunch_earliest_min and cursor <= config.lunch_latest_min:
                    acts.append(
                        DayActivitySchema(
                            time_slot=_format_slot(cursor, cursor + config.lunch_duration_min),
                            activity_type="meal",
                            title="Lunch & rest break",
                            location=str(nxt.get("area") or city),
                            duration_minutes=config.lunch_duration_min,
                            price_type="estimated",
                        )
                    )
                    cursor += config.lunch_duration_min
                    lunch_done = True

            theme = "Arrival & Local Exploration" if is_first else ("Departure Day" if is_last else f"{city or 'City'} Sightseeing Cluster")

        if not is_last:
            dinner_start = max(cursor, config.dinner_earliest_min)
            acts.append(
                DayActivitySchema(
                    time_slot=_format_slot(dinner_start, dinner_start + config.dinner_duration_min),
                    activity_type="meal",
                    title="Dinner & return to hotel for rest",
                    location=hotel_name,
                    duration_minutes=config.dinner_duration_min,
                    price_type="estimated",
                )
            )
        else:
            dep_leave = (
                max(cursor, flight_ret_dep_min - config.airport_departure_buffer_min - transfer_advance)
                if flight_ret_dep_min is not None
                else max(cursor, 17 * 60)
            )
            dep_note = (
                f"Timed for selected return flight departure ({ret_flight.get('departure_time')}) minus {config.airport_departure_buffer_min} min airport buffer."
                if flight_ret_dep_min is not None
                else "Confirm exact return flight departure time for airport transfer."
            )
            acts.append(
                DayActivitySchema(
                    time_slot=_format_slot(dep_leave, dep_leave + transfer_advance),
                    activity_type="departure",
                    title=f"Transfer to airport & depart {city or 'destination'}",
                    location="Departure Airport",
                    duration_minutes=transfer_advance,
                    travel_from_prev_minutes=air_leg.get("duration_minutes"),
                    travel_from_prev_km=air_leg.get("distance_km"),
                    travel_status=str(air_leg.get("status") or "unavailable"),
                    price_type="estimated",
                    notes=dep_note,
                )
            )

        days.append(
            DailyItinerarySchema(
                day=day_num,
                date=d_date,
                city=city,
                theme=theme,
                hotel_night=has_hotel_night,
                activities=acts,
                warnings=day_warns,
            )
        )

    if regular_queue:
        leftover = ", ".join(str(a.get("name") or "attraction") for a in regular_queue)
        warnings.append(
            f"{len(regular_queue)} attraction(s) did not fit within available trip clock windows: {leftover}."
        )

    return days, warnings
