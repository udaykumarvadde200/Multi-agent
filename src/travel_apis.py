"""Standalone API clients and response parsers for TripMate's five external APIs.

Normalized result states returned by all client functions:
- "success": provider returned one or more usable results.
- "no_results": provider request succeeded, but returned zero matching results.
- "api_error": provider returned an API error, timeout, or non-success HTTP status.
- "configuration_error": required environment variable or input parameter is missing.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import math
import os
import random
import re
import time
from typing import Any

import requests

logger = logging.getLogger("tripmate.apis")

PARALLEL_FLIGHTS_URL = "https://api.parallel.ai/v1/flights/search"
SERPAPI_URL = "https://serpapi.com/search.json"
AVIATIONSTACK_URL = "https://api.aviationstack.com/v1/flights"
OPENWEATHER_WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
OPENWEATHER_FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"
GEOAPIFY_GEOCODE_URL = "https://api.geoapify.com/v1/geocode/search"
GEOAPIFY_PLACES_URL = "https://api.geoapify.com/v2/places"
GEOAPIFY_ROUTEMATRIX_URL = "https://api.geoapify.com/v1/routematrix"
DEFAULT_GEOAPIFY_CATEGORIES = (
    "tourism.attraction,tourism.sights,entertainment.museum,entertainment.culture,"
    "leisure.park,heritage,religion,natural"
)
DEFAULT_GEOAPIFY_RADIUS_METERS = int(os.getenv("GEOAPIFY_SEARCH_RADIUS_METERS", "10000"))
DEFAULT_GEOAPIFY_PLACES_LIMIT = int(os.getenv("GEOAPIFY_PLACES_LIMIT", "100"))
DEFAULT_GEOAPIFY_LANG = os.getenv("GEOAPIFY_LANG", "en")

MAX_RETRY_ATTEMPTS = 3
RETRYABLE_HTTP_STATUSES = {429, 500, 502, 503, 504}
NON_RETRYABLE_HTTP_STATUSES = {400, 401, 403, 404}
MAX_RETRY_AFTER_SECONDS = 5.0
DEFAULT_TIMEOUT_SECONDS = float(os.getenv("MCP_TIMEOUT_SECONDS", "30"))
DEFAULT_USD_INR_RATE = float(os.getenv("USD_INR_RATE", "85"))


def sanitize_error_message(message: str) -> str:
    """Redact API keys and credentials from error strings before logging."""
    redacted = re.sub(
        r"(?i)(api[_-]?key|access_key|appid|token|secret|password|key)=([^&\s]+)",
        r"\1=[REDACTED]",
        message or "",
    )
    return re.sub(r"x-api-key['\"]?\s*[:=]\s*['\"]?[^'\"\s,}]+", "x-api-key=[REDACTED]", redacted)


def _retry_delay(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            parsed = float(retry_after.strip())
            if parsed >= 0:
                return min(parsed, MAX_RETRY_AFTER_SECONDS)
        except ValueError:
            pass
    base = 0.5 * (2**attempt)
    return base * (0.75 + 0.5 * random.random())


def _request_json(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    service_name: str = "API",
) -> dict[str, Any]:
    """Execute a read-only HTTP JSON request with bounded retries on transient failures."""
    for attempt in range(MAX_RETRY_ATTEMPTS):
        try:
            if method.upper() == "POST":
                resp = requests.post(
                    url,
                    params=params,
                    headers=headers,
                    json=json_body,
                    timeout=timeout_seconds,
                )
            else:
                resp = requests.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=timeout_seconds,
                )

            if resp.status_code in NON_RETRYABLE_HTTP_STATUSES:
                resp.raise_for_status()
            if resp.status_code in RETRYABLE_HTTP_STATUSES:
                if attempt < MAX_RETRY_ATTEMPTS - 1:
                    delay = _retry_delay(attempt, resp.headers.get("Retry-After"))
                    logger.warning(
                        "%s HTTP %s; retrying in %.2fs (attempt %d/%d)",
                        service_name,
                        resp.status_code,
                        delay,
                        attempt + 1,
                        MAX_RETRY_ATTEMPTS,
                    )
                    time.sleep(delay)
                    continue
                resp.raise_for_status()

            resp.raise_for_status()
            return resp.json()
        except (requests.Timeout, requests.ConnectionError) as exc:
            if attempt < MAX_RETRY_ATTEMPTS - 1:
                delay = _retry_delay(attempt)
                logger.warning(
                    "%s transient error (%s); retrying in %.2fs (attempt %d/%d)",
                    service_name,
                    type(exc).__name__,
                    delay,
                    attempt + 1,
                    MAX_RETRY_ATTEMPTS,
                )
                time.sleep(delay)
                continue
            raise
        except requests.HTTPError as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in RETRYABLE_HTTP_STATUSES and attempt < MAX_RETRY_ATTEMPTS - 1:
                retry_after = exc.response.headers.get("Retry-After") if exc.response is not None else None
                delay = _retry_delay(attempt, retry_after)
                logger.warning(
                    "%s HTTP %s; retrying in %.2fs (attempt %d/%d)",
                    service_name,
                    status,
                    delay,
                    attempt + 1,
                    MAX_RETRY_ATTEMPTS,
                )
                time.sleep(delay)
                continue
            raise
    raise RuntimeError(f"{service_name} failed after {MAX_RETRY_ATTEMPTS} attempts.")


def _parse_numeric_price(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = re.sub(r"[^\d.]", "", str(value))
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _normalize_price_currency_details(
    amount: Any,
    source_currency: str,
    target_currency: str,
) -> dict[str, Any]:
    num = _parse_numeric_price(amount)
    src = (source_currency or target_currency or "INR").strip().upper()
    tgt = (target_currency or src or "INR").strip().upper()
    if num is None:
        return {
            "amount": None,
            "currency": tgt,
            "original_amount": None,
            "original_currency": src,
            "converted": False,
            "exchange_rate": None,
        }
    if src == tgt:
        rounded = round(num, 2)
        return {
            "amount": rounded,
            "currency": tgt,
            "original_amount": rounded,
            "original_currency": src,
            "converted": False,
            "exchange_rate": 1.0,
        }
    if src == "USD" and tgt == "INR":
        return {
            "amount": round(num * DEFAULT_USD_INR_RATE, 2),
            "currency": "INR",
            "original_amount": round(num, 2),
            "original_currency": "USD",
            "converted": True,
            "exchange_rate": DEFAULT_USD_INR_RATE,
        }
    if src == "INR" and tgt == "USD":
        rate = round(1.0 / DEFAULT_USD_INR_RATE, 8)
        return {
            "amount": round(num / DEFAULT_USD_INR_RATE, 2),
            "currency": "USD",
            "original_amount": round(num, 2),
            "original_currency": "INR",
            "converted": True,
            "exchange_rate": rate,
        }
    rounded = round(num, 2)
    return {
        "amount": rounded,
        "currency": src,
        "original_amount": rounded,
        "original_currency": src,
        "converted": False,
        "exchange_rate": None,
    }


def _normalize_price_currency(amount: Any, source_currency: str, target_currency: str) -> tuple[float | None, str]:
    details = _normalize_price_currency_details(amount, source_currency, target_currency)
    return details["amount"], details["currency"]


# =========================================================
# 1. Parallel Flights (POST https://api.parallel.ai/v1/flights/search)
# =========================================================
def parse_parallel_flights_response(
    data: dict[str, Any],
    *,
    origin_iata: str,
    destination_iata: str,
    departure_date: str,
    currency: str = "INR",
    trip_type: str = "one_way",
) -> dict[str, Any]:
    """Parse Parallel Flights JSON into normalized flight itinerary dicts."""
    raw_results = data.get("results") or []
    flights: list[dict[str, Any]] = []
    curr = (currency or "INR").strip().upper()

    for item in raw_results:
        outbound = item.get("outbound") or {}
        segments = outbound.get("segments") or []
        airlines = sorted(
            {seg.get("airline", "").strip() for seg in segments if seg.get("airline")}
        )
        flight_numbers = [
            seg.get("flight_number", "").strip() for seg in segments if seg.get("flight_number")
        ]
        price_val, norm_curr = _normalize_price_currency(item.get("price"), curr, curr)
        flights.append(
            {
                "price": price_val,
                "currency": norm_curr,
                "trip_type": trip_type,
                "departure_airport": outbound.get("departure_airport", origin_iata),
                "arrival_airport": outbound.get("arrival_airport", destination_iata),
                "departure_time": outbound.get("departure_time", ""),
                "arrival_time": outbound.get("arrival_time", ""),
                "total_duration_min": outbound.get("duration_minutes"),
                "stops": outbound.get("stops", max(0, len(segments) - 1)),
                "airlines": airlines,
                "flight_numbers": flight_numbers,
                "segments": segments,
                "url": item.get("url", ""),
            }
        )

    status = "success" if flights else "no_results"
    return {
        "status": status,
        "available": bool(flights),
        "source": "parallel_flights",
        "search_id": data.get("search_id"),
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "route": f"{origin_iata} -> {destination_iata}",
        "currency": curr,
        "departure_date": departure_date,
        "flights": flights,
        "raw": data,
    }


def search_parallel_flights(
    origin_iata: str,
    destination_iata: str,
    departure_date: str,
    *,
    adults: int = 1,
    cabin: str = "economy",
    currency: str = "INR",
    max_results: int = 20,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch live flight ticket prices from Parallel Flights."""
    api_key = os.getenv("PARALLEL_API_KEY")
    if not api_key:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "parallel_flights",
            "reason": "PARALLEL_API_KEY is not configured.",
            "flights": [],
        }

    orig = (origin_iata or "").strip().upper()
    dest = (destination_iata or "").strip().upper()
    dep = (departure_date or "").strip()
    curr = (currency or "INR").strip().upper()
    if len(orig) != 3 or len(dest) != 3 or not dep:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "parallel_flights",
            "reason": "Origin/destination 3-letter IATA codes and departure_date (YYYY-MM-DD) are required.",
            "flights": [],
        }

    payload = {
        "origin": orig,
        "destination": dest,
        "departure_date": dep,
        "adults": max(1, int(adults or 1)),
        "cabin": (cabin or "economy").strip().lower(),
        "currency": curr,
        "sort": "price",
        "advanced_settings": {"max_results": max(1, int(max_results or 10))},
    }
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
    }

    started = time.perf_counter()
    try:
        data = _request_json(
            "POST",
            PARALLEL_FLIGHTS_URL,
            headers=headers,
            json_body=payload,
            timeout_seconds=timeout_seconds,
            service_name="Parallel Flights",
        )
    except requests.RequestException as exc:
        logger.warning(
            "Parallel Flights (%s->%s, %s) failed in %.2fs: %s",
            orig,
            dest,
            dep,
            time.perf_counter() - started,
            sanitize_error_message(str(exc)),
        )
        return {
            "status": "api_error",
            "available": False,
            "source": "parallel_flights",
            "reason": "Parallel Flights request failed.",
            "flights": [],
        }

    parsed = parse_parallel_flights_response(
        data,
        origin_iata=orig,
        destination_iata=dest,
        departure_date=dep,
        currency=curr,
    )
    logger.info(
        "Parallel Flights (%s->%s, %s, adults=%d) status=%s count=%d in %.2fs",
        orig,
        dest,
        curr,
        payload["adults"],
        parsed["status"],
        len(parsed["flights"]),
        time.perf_counter() - started,
    )
    return parsed


# =========================================================
# 2. SerpApi Google Hotels (GET https://serpapi.com/search.json)
# =========================================================
def parse_serpapi_hotels_response(
    data: dict[str, Any],
    *,
    destination: str,
    check_in_date: str,
    check_out_date: str,
    adults: int,
    currency: str = "INR",
    children: int = 0,
    area_query: str = "",
) -> dict[str, Any]:
    """Parse SerpApi Google Hotels JSON into normalized, coordinate-aware hotel dicts."""
    props = data.get("properties") or []
    curr = (currency or "INR").strip().upper()
    resp_currency = ((data.get("search_parameters") or {}).get("currency") or curr).strip().upper()
    checked_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    hotels: list[dict[str, Any]] = []
    for idx, prop in enumerate(props):
        rate_info = prop.get("rate_per_night") or {}
        total_info = prop.get("total_rate") or {}
        raw_rate = rate_info.get("extracted_lowest") or rate_info.get("lowest")
        raw_total = total_info.get("extracted_lowest") or total_info.get("lowest")
        rate_details = _normalize_price_currency_details(raw_rate, resp_currency, curr)
        total_details = _normalize_price_currency_details(raw_total, resp_currency, curr)

        gps = prop.get("gps_coordinates") or {}
        lat = gps.get("latitude")
        lng = gps.get("longitude")
        try:
            lat_f = float(lat) if lat is not None else None
            lng_f = float(lng) if lng is not None else None
        except (TypeError, ValueError):
            lat_f, lng_f = None, None
        coordinates = (
            {"latitude": lat_f, "longitude": lng_f}
            if (lat_f is not None and lng_f is not None)
            else None
        )

        raw_images = prop.get("images") or []
        image_urls: list[str] = []
        for img in raw_images:
            if isinstance(img, dict):
                url = img.get("thumbnail") or img.get("original_image") or ""
                if url:
                    image_urls.append(str(url))
            elif isinstance(img, str) and img.strip():
                image_urls.append(img.strip())

        nearby = prop.get("nearby_places") or []
        nearby_labels = [
            str(np.get("name") or "").strip()
            for np in nearby[:2]
            if isinstance(np, dict) and np.get("name")
        ]
        address = str(
            prop.get("address")
            or prop.get("location")
            or (", ".join(nearby_labels) if nearby_labels else "")
            or (area_query or destination)
        ).strip()

        hotel_id = str(prop.get("property_token") or f"serpapi_{idx}_{re.sub(r'[^a-z0-9]+', '_', str(prop.get('name') or 'hotel').lower()).strip('_')}")
        amenities = [str(a).strip() for a in (prop.get("amenities") or []) if str(a).strip()]
        rating_val = prop.get("overall_rating") if prop.get("overall_rating") is not None else prop.get("rating")
        review_count = prop.get("reviews")

        hotels.append(
            {
                "hotel_id": hotel_id,
                "name": prop.get("name"),
                "type": prop.get("type"),
                "address": address,
                "coordinates": coordinates,
                "rate_per_night": rate_details["amount"],
                "total_rate": total_details["amount"],
                "currency": total_details["currency"] or rate_details["currency"],
                "original_rate_per_night": rate_details["original_amount"],
                "original_total_rate": total_details["original_amount"],
                "original_currency": resp_currency,
                "currency_converted": bool(total_details["converted"] or rate_details["converted"]),
                "exchange_rate": total_details["exchange_rate"] or rate_details["exchange_rate"],
                "rating": rating_val,
                "review_count": review_count,
                "reviews": review_count,
                "amenities": amenities,
                "images": image_urls,
                "image_url": image_urls[0] if image_urls else None,
                "hotel_class": prop.get("extracted_hotel_class") or prop.get("hotel_class"),
                "property_token": prop.get("property_token"),
                "link": prop.get("link"),
                "booking_url": prop.get("link"),
                "adults": adults,
                "children": children,
                "area_query": area_query or destination,
                "provider": "serpapi_google_hotels",
                "retrieved_at": checked_at,
            }
        )

    status = "success" if hotels else "no_results"
    return {
        "status": status,
        "available": bool(hotels),
        "source": "serpapi_google_hotels",
        "checked_at_utc": checked_at,
        "destination": destination,
        "area_query": area_query or destination,
        "check_in_date": check_in_date,
        "check_out_date": check_out_date,
        "adults": adults,
        "children": children,
        "currency": curr,
        "hotels": hotels,
        "raw": data,
    }


def search_serpapi_hotels(
    destination: str,
    check_in_date: str,
    check_out_date: str,
    *,
    adults: int,
    children: int = 0,
    currency: str = "INR",
    gl: str = "in",
    hl: str = "en",
    area_query: str = "",
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch Google Hotels pricing via SerpApi respecting exact occupancy and target area."""
    api_key = os.getenv("SERPAPI_API_KEY")
    if not api_key:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "serpapi_google_hotels",
            "reason": "SERPAPI_API_KEY is not configured.",
            "hotels": [],
        }

    dest = (destination or "").strip()
    in_date = (check_in_date or "").strip()
    out_date = (check_out_date or "").strip()
    curr = (currency or "INR").strip().upper()
    if not dest or not in_date or not out_date or adults is None or int(adults) <= 0:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "serpapi_google_hotels",
            "reason": "Destination, check_in_date, check_out_date, and positive adults count are required.",
            "hotels": [],
        }

    exact_adults = int(adults)
    exact_children = max(0, int(children or 0))
    area = (area_query or "").strip()
    query_str = f"Hotels in {area}, {dest}" if (area and area.lower() not in dest.lower()) else f"Hotels in {dest}"
    params = {
        "engine": "google_hotels",
        "q": query_str,
        "check_in_date": in_date,
        "check_out_date": out_date,
        "adults": exact_adults,
        "children": exact_children,
        "gl": gl,
        "hl": hl,
        "currency": curr,
        "geo_search": "true",
        "api_key": api_key,
    }

    started = time.perf_counter()
    try:
        data = _request_json(
            "GET",
            SERPAPI_URL,
            params=params,
            timeout_seconds=timeout_seconds,
            service_name="SerpApi Google Hotels",
        )
        if isinstance(data, dict) and data.get("error"):
            logger.warning("SerpApi Google Hotels returned API error: %s", sanitize_error_message(str(data["error"])))
            return {
                "status": "api_error",
                "available": False,
                "source": "serpapi_google_hotels",
                "reason": "SerpApi returned an API error.",
                "hotels": [],
            }
    except requests.RequestException as exc:
        logger.warning(
            "SerpApi Google Hotels (%s, adults=%d) failed in %.2fs: %s",
            area or dest,
            exact_adults,
            time.perf_counter() - started,
            sanitize_error_message(str(exc)),
        )
        return {
            "status": "api_error",
            "available": False,
            "source": "serpapi_google_hotels",
            "reason": "SerpApi Google Hotels request failed.",
            "hotels": [],
        }

    parsed = parse_serpapi_hotels_response(
        data,
        destination=dest,
        check_in_date=in_date,
        check_out_date=out_date,
        adults=exact_adults,
        children=exact_children,
        currency=curr,
        area_query=area or dest,
    )
    logger.info(
        "SerpApi Google Hotels (%s, %s->%s, adults=%d, %s) status=%s count=%d in %.2fs",
        area or dest,
        in_date,
        out_date,
        exact_adults,
        curr,
        parsed["status"],
        len(parsed["hotels"]),
        time.perf_counter() - started,
    )
    return parsed


# =========================================================
# 3. Aviationstack (GET https://api.aviationstack.com/v1/flights)
# =========================================================
def parse_aviationstack_routes_response(
    payload: dict[str, Any],
    *,
    origin_iata: str,
    destination_iata: str,
) -> dict[str, Any]:
    """Parse and deduplicate codeshare Aviationstack flight schedule records (no fares)."""
    records = payload.get("data") or []
    pagination = payload.get("pagination") or {}

    seen_keys: set[tuple[str, str, str, str]] = set()
    flights: list[dict[str, Any]] = []
    for rec in records:
        airline = rec.get("airline") or {}
        flight_info = rec.get("flight") or {}
        departure = rec.get("departure") or {}
        arrival = rec.get("arrival") or {}
        codeshared = flight_info.get("codeshared") or {}

        dep_iata = (departure.get("iata") or origin_iata).strip().upper()
        arr_iata = (arrival.get("iata") or destination_iata).strip().upper()
        dep_sched = str(departure.get("scheduled") or "")
        arr_sched = str(arrival.get("scheduled") or "")
        operating_flight = str(
            codeshared.get("flight_iata") or flight_info.get("iata") or flight_info.get("number") or ""
        ).strip()

        dedup_key = (dep_iata, arr_iata, dep_sched, arr_sched)
        if dep_sched and arr_sched and dedup_key in seen_keys:
            continue
        if dep_sched and arr_sched:
            seen_keys.add(dedup_key)

        flights.append(
            {
                "airline": airline.get("name", ""),
                "flight_iata": flight_info.get("iata") or operating_flight,
                "flight_status": rec.get("flight_status", ""),
                "departure_airport": departure.get("airport", ""),
                "departure_iata": dep_iata,
                "departure_scheduled": dep_sched,
                "arrival_airport": arrival.get("airport", ""),
                "arrival_iata": arr_iata,
                "arrival_scheduled": arr_sched,
            }
        )

    status = "success" if flights else "no_results"
    return {
        "status": status,
        "available": bool(flights),
        "source": "aviationstack",
        "route": f"{origin_iata} -> {destination_iata}",
        "total": pagination.get("total", len(records)),
        "flights": flights,
        "raw": payload,
    }


def search_aviationstack_routes(
    origin_iata: str,
    destination_iata: str,
    *,
    limit: int = 10,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch flight schedule/status records from Aviationstack (schedules only, not fares)."""
    api_key = os.getenv("AVIATIONSTACK_API_KEY") or os.getenv("AVIATION_STACK_API_KEY")
    if not api_key:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "aviationstack",
            "reason": "AVIATIONSTACK_API_KEY is not configured.",
            "flights": [],
        }

    orig = (origin_iata or "").strip().upper()
    dest = (destination_iata or "").strip().upper()
    if len(orig) != 3 or len(dest) != 3:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "aviationstack",
            "reason": "Origin and destination 3-letter IATA codes are required.",
            "flights": [],
        }

    params = {
        "access_key": api_key,
        "dep_iata": orig,
        "arr_iata": dest,
        "limit": max(1, int(limit or 10)),
    }

    started = time.perf_counter()
    try:
        payload = _request_json(
            "GET",
            AVIATIONSTACK_URL,
            params=params,
            timeout_seconds=timeout_seconds,
            service_name="Aviationstack",
        )
        if payload.get("error"):
            logger.warning("Aviationstack returned API error: %s", sanitize_error_message(str(payload["error"])))
            return {
                "status": "api_error",
                "available": False,
                "source": "aviationstack",
                "reason": "Aviationstack returned an API error.",
                "flights": [],
            }
    except requests.RequestException as exc:
        logger.warning(
            "Aviationstack (%s->%s) failed in %.2fs: %s",
            orig,
            dest,
            time.perf_counter() - started,
            sanitize_error_message(str(exc)),
        )
        return {
            "status": "api_error",
            "available": False,
            "source": "aviationstack",
            "reason": "Aviationstack request failed.",
            "flights": [],
        }

    parsed = parse_aviationstack_routes_response(
        payload,
        origin_iata=orig,
        destination_iata=dest,
    )
    logger.info(
        "Aviationstack (%s->%s) status=%s count=%d in %.2fs",
        orig,
        dest,
        parsed["status"],
        len(parsed["flights"]),
        time.perf_counter() - started,
    )
    return parsed


# =========================================================
# 4. OpenWeatherMap (weather + 5-day/3-hour forecast)
# =========================================================
def parse_openweather_current_response(data: dict[str, Any]) -> dict[str, Any]:
    if str(data.get("cod")) != "200":
        return {
            "status": "api_error",
            "available": False,
            "source": "openweathermap_weather",
            "reason": data.get("message", "OpenWeatherMap error"),
            "weather": {},
        }
    weather = (data.get("weather") or [{}])[0]
    main_data = data.get("main") or {}
    wind = data.get("wind") or {}
    parsed = {
        "city": data.get("name", ""),
        "temp_c": main_data.get("temp"),
        "feels_like_c": main_data.get("feels_like"),
        "humidity_pct": main_data.get("humidity"),
        "description": weather.get("description", ""),
        "wind_speed_ms": wind.get("speed"),
    }
    return {
        "status": "success",
        "available": True,
        "source": "openweathermap_weather",
        "weather": parsed,
        "raw": data,
    }


def parse_openweather_forecast_response(data: dict[str, Any]) -> dict[str, Any]:
    if str(data.get("cod")) != "200":
        return {
            "status": "api_error",
            "available": False,
            "source": "openweathermap_forecast",
            "reason": data.get("message", "OpenWeatherMap forecast error"),
            "entries": [],
        }
    city = data.get("city") or {}
    items = data.get("list") or []
    entries = [
        {
            "dt_txt": item.get("dt_txt", ""),
            "temp_c": (item.get("main") or {}).get("temp"),
            "description": ((item.get("weather") or [{}])[0]).get("description", ""),
            "wind_speed_ms": (item.get("wind") or {}).get("speed"),
        }
        for item in items
    ]
    return {
        "status": "success" if entries else "no_results",
        "available": bool(entries),
        "source": "openweathermap_forecast",
        "city": city.get("name", ""),
        "country": city.get("country", ""),
        "entries": entries,
        "raw": data,
    }


def get_openweather_current(
    location: str,
    *,
    units: str = "metric",
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "openweathermap_weather",
            "reason": "OPENWEATHER_API_KEY is not configured.",
            "weather": {},
        }
    q = (location or "").strip()
    if not q:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "openweathermap_weather",
            "reason": "Location is required.",
            "weather": {},
        }
    try:
        data = _request_json(
            "GET",
            OPENWEATHER_WEATHER_URL,
            params={"q": q, "appid": api_key, "units": units},
            timeout_seconds=timeout_seconds,
            service_name="OpenWeatherMap Current",
        )
    except requests.RequestException as exc:
        logger.warning("OpenWeatherMap current (%s) failed: %s", q, sanitize_error_message(str(exc)))
        return {
            "status": "api_error",
            "available": False,
            "source": "openweathermap_weather",
            "reason": "OpenWeatherMap current request failed.",
            "weather": {},
        }
    return parse_openweather_current_response(data)


def get_openweather_forecast(
    location: str,
    *,
    units: str = "metric",
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "openweathermap_forecast",
            "reason": "OPENWEATHER_API_KEY is not configured.",
            "entries": [],
        }
    q = (location or "").strip()
    if not q:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "openweathermap_forecast",
            "reason": "Location is required.",
            "entries": [],
        }
    try:
        data = _request_json(
            "GET",
            OPENWEATHER_FORECAST_URL,
            params={"q": q, "appid": api_key, "units": units},
            timeout_seconds=timeout_seconds,
            service_name="OpenWeatherMap Forecast",
        )
    except requests.RequestException as exc:
        logger.warning("OpenWeatherMap forecast (%s) failed: %s", q, sanitize_error_message(str(exc)))
        return {
            "status": "api_error",
            "available": False,
            "source": "openweathermap_forecast",
            "reason": "OpenWeatherMap forecast request failed.",
            "entries": [],
        }
    return parse_openweather_forecast_response(data)


# =========================================================
# 5. Tavily Search (TavilyClient SDK)
# =========================================================
def parse_tavily_response(response: dict[str, Any]) -> dict[str, Any]:
    raw_results = response.get("results") or []
    results = [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "score": item.get("score"),
            "content": item.get("content") or "",
            "raw_content": item.get("raw_content"),
        }
        for item in raw_results
    ]
    return {
        "status": "success" if results else "no_results",
        "available": bool(results),
        "source": "tavily",
        "results": results,
        "raw": response,
    }


def search_tavily(query: str, *, max_results: int = 5) -> dict[str, Any]:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "tavily",
            "reason": "TAVILY_API_KEY is not configured.",
            "results": [],
        }
    q = (query or "").strip()
    if not q:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "tavily",
            "reason": "Query is required.",
            "results": [],
        }
    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=api_key)
        response = client.search(query=q, max_results=max(1, int(max_results or 5)))
    except Exception as exc:
        logger.warning("Tavily search failed: %s", sanitize_error_message(str(exc)))
        return {
            "status": "api_error",
            "available": False,
            "source": "tavily",
            "reason": "Tavily search request failed.",
            "results": [],
        }
    return parse_tavily_response(response)


# =========================================================
# 6. Geoapify (Forward Geocoding, Places v2, Route Matrix)
# =========================================================
def _extract_geoapify_datasource(props: dict[str, Any]) -> dict[str, Any]:
    ds = props.get("datasource") or {}
    raw = ds.get("raw") if isinstance(ds.get("raw"), dict) else {}
    return {
        "sourcename": ds.get("sourcename", "openstreetmap"),
        "attribution": ds.get("attribution", ""),
        "url": ds.get("url", ""),
        "osm_id": raw.get("osm_id"),
        "wikipedia": raw.get("wikipedia"),
        "wikidata": raw.get("wikidata"),
        "opening_hours": raw.get("opening_hours") or props.get("opening_hours"),
        "fee": raw.get("fee"),
    }


def _parse_geoapify_coords(lat: Any, lon: Any) -> dict[str, float] | None:
    if lat is None or lon is None:
        return None
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        return None
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        return None
    return {"latitude": lat_f, "longitude": lon_f}


def parse_geoapify_geocode_response(data: dict[str, Any], *, query: str = "") -> dict[str, Any]:
    """Parse Geoapify Forward Geocoding GeoJSON FeatureCollection into normalized locations."""
    if not isinstance(data, dict):
        return {
            "status": "api_error",
            "available": False,
            "source": "geoapify_geocoding",
            "reason": "Geoapify Geocoding returned invalid JSON payload.",
            "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "query": query,
            "location": None,
            "results": [],
        }
    features = data.get("features") or []
    results: list[dict[str, Any]] = []
    for feat in features:
        if not isinstance(feat, dict):
            continue
        props = feat.get("properties") or {}
        coords = _parse_geoapify_coords(props.get("lat"), props.get("lon"))
        if not coords:
            continue
        results.append(
            {
                "place_id": props.get("place_id", ""),
                "name": props.get("name") or props.get("city") or query,
                "formatted": props.get("formatted", ""),
                "city": props.get("city") or props.get("town") or props.get("state_district") or "",
                "state": props.get("state", ""),
                "country": props.get("country", ""),
                "country_code": props.get("country_code", ""),
                "result_type": props.get("result_type", ""),
                "coordinates": coords,
                "latitude": coords["latitude"],
                "longitude": coords["longitude"],
                "datasource": _extract_geoapify_datasource(props),
                "provider": "geoapify_geocoding",
            }
        )

    return {
        "status": "success" if results else "no_results",
        "available": bool(results),
        "source": "geoapify_geocoding",
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "query": query,
        "location": results[0] if results else None,
        "results": results,
    }


def geocode_geoapify(
    text: str,
    *,
    limit: int = 1,
    place_type: str | None = None,
    lang: str = DEFAULT_GEOAPIFY_LANG,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Resolve a city, destination, or named place to coordinates using Geoapify Forward Geocoding."""
    api_key = os.getenv("GEOAPIFY_API_KEY", "").strip()
    if not api_key:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "geoapify_geocoding",
            "reason": "GEOAPIFY_API_KEY is not configured.",
            "location": None,
            "results": [],
        }

    q = (text or "").strip()
    if not q:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "geoapify_geocoding",
            "reason": "Destination text is required for geocoding.",
            "location": None,
            "results": [],
        }

    params: dict[str, Any] = {
        "text": q,
        "limit": max(1, min(10, int(limit or 1))),
        "apiKey": api_key,
    }
    if place_type:
        params["type"] = place_type
    if (lang or "").strip():
        params["lang"] = str(lang).strip()

    started = time.perf_counter()
    try:
        data = _request_json(
            "GET",
            GEOAPIFY_GEOCODE_URL,
            params=params,
            timeout_seconds=timeout_seconds,
            service_name="Geoapify Geocoding",
        )
    except (requests.RequestException, ValueError) as exc:
        logger.warning(
            "Geoapify Geocoding (%s) failed in %.2fs: %s",
            q,
            time.perf_counter() - started,
            sanitize_error_message(str(exc)),
        )
        return {
            "status": "api_error",
            "available": False,
            "source": "geoapify_geocoding",
            "reason": "Geoapify Geocoding request failed.",
            "location": None,
            "results": [],
        }

    parsed = parse_geoapify_geocode_response(data, query=q)
    logger.info(
        "Geoapify Geocoding (%s) status=%s count=%d in %.2fs",
        q,
        parsed["status"],
        len(parsed["results"]),
        time.perf_counter() - started,
    )
    return parsed


def parse_geoapify_places_response(
    data: dict[str, Any],
    *,
    city: str = "",
    radius_meters: int = DEFAULT_GEOAPIFY_RADIUS_METERS,
) -> dict[str, Any]:
    """Parse Geoapify Places v2 GeoJSON FeatureCollection into normalized attractions."""
    if not isinstance(data, dict):
        return {
            "status": "api_error",
            "available": False,
            "source": "geoapify_places",
            "reason": "Geoapify Places API returned invalid JSON payload.",
            "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "radius_meters": radius_meters,
            "places": [],
        }
    features = data.get("features") or []
    places: list[dict[str, Any]] = []
    for feat in features:
        if not isinstance(feat, dict):
            continue
        props = feat.get("properties") or {}
        coords = _parse_geoapify_coords(props.get("lat"), props.get("lon"))

        dist_m = props.get("distance")
        try:
            dist_m_int = int(round(float(dist_m))) if dist_m is not None else None
        except (TypeError, ValueError):
            dist_m_int = None

        cats = [str(c).strip() for c in (props.get("categories") or []) if str(c).strip()]
        area = str(
            props.get("suburb")
            or props.get("district")
            or props.get("county")
            or props.get("address_line2")
            or ""
        ).strip()
        ds = _extract_geoapify_datasource(props)
        source_label = (
            f"geoapify_{ds['sourcename']}"
            if ds.get("sourcename")
            else "geoapify_openstreetmap"
        )
        places.append(
            {
                "place_id": str(props.get("place_id") or "").strip(),
                "name": str(props.get("name") or "").strip(),
                "address": str(props.get("formatted") or props.get("address_line2") or "").strip(),
                "formatted_address": str(props.get("formatted") or "").strip(),
                "city": str(props.get("city") or city or "").strip(),
                "area": area,
                "state": str(props.get("state") or "").strip(),
                "country": str(props.get("country") or "").strip(),
                "country_code": str(props.get("country_code") or "").strip(),
                "latitude": coords["latitude"] if coords else None,
                "longitude": coords["longitude"] if coords else None,
                "coordinates": coords,
                "categories": cats,
                "category": cats[-1] if cats else "attraction",
                "opening_hours": ds.get("opening_hours") or "not_verified",
                "entry_fee": ds.get("fee"),
                "distance_from_destination_m": dist_m_int,
                "distance_meters": dist_m_int,
                "distance_km": round(dist_m_int / 1000.0, 2) if dist_m_int is not None else None,
                "details": list(props.get("details") or []),
                "datasource": ds,
                "source": source_label,
                "provider": "geoapify_places",
            }
        )

    return {
        "status": "success" if places else "no_results",
        "available": bool(places),
        "source": "geoapify_places",
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "radius_meters": radius_meters,
        "places": places,
    }


def search_geoapify_places(
    latitude: float,
    longitude: float,
    *,
    radius_meters: int = DEFAULT_GEOAPIFY_RADIUS_METERS,
    categories: str = DEFAULT_GEOAPIFY_CATEGORIES,
    limit: int = DEFAULT_GEOAPIFY_PLACES_LIMIT,
    lang: str = DEFAULT_GEOAPIFY_LANG,
    city: str = "",
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Retrieve attractions around (latitude, longitude) using Geoapify Places v2 API."""
    api_key = os.getenv("GEOAPIFY_API_KEY", "").strip()
    if not api_key:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "geoapify_places",
            "reason": "GEOAPIFY_API_KEY is not configured.",
            "places": [],
        }

    coords = _parse_geoapify_coords(latitude, longitude)
    if not coords:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "geoapify_places",
            "reason": "Valid latitude and longitude are required for Geoapify Places search.",
            "places": [],
        }

    lat_f = coords["latitude"]
    lon_f = coords["longitude"]
    rad = max(500, int(radius_meters or DEFAULT_GEOAPIFY_RADIUS_METERS))
    params: dict[str, Any] = {
        "categories": categories,
        "filter": f"circle:{lon_f},{lat_f},{rad}",
        "bias": f"proximity:{lon_f},{lat_f}",
        "limit": max(1, min(500, int(limit or DEFAULT_GEOAPIFY_PLACES_LIMIT))),
        "apiKey": api_key,
    }
    if (lang or "").strip():
        params["lang"] = str(lang).strip()

    started = time.perf_counter()
    try:
        data = _request_json(
            "GET",
            GEOAPIFY_PLACES_URL,
            params=params,
            timeout_seconds=timeout_seconds,
            service_name="Geoapify Places API",
        )
    except (requests.RequestException, ValueError) as exc:
        logger.warning(
            "Geoapify Places (%s, r=%dm) failed in %.2fs: %s",
            city or f"{lat_f},{lon_f}",
            rad,
            time.perf_counter() - started,
            sanitize_error_message(str(exc)),
        )
        return {
            "status": "api_error",
            "available": False,
            "source": "geoapify_places",
            "reason": "Geoapify Places API request failed.",
            "places": [],
        }

    parsed = parse_geoapify_places_response(data, city=city, radius_meters=rad)
    logger.info(
        "Geoapify Places (%s, r=%dm) status=%s count=%d in %.2fs",
        city or f"{lat_f},{lon_f}",
        rad,
        parsed["status"],
        len(parsed["places"]),
        time.perf_counter() - started,
    )
    return parsed


def parse_geoapify_route_matrix_response(
    data: dict[str, Any],
    *,
    mode: str = "drive",
) -> dict[str, Any]:
    """Parse Geoapify v1/routematrix JSON into normalized origin-destination legs."""
    matrix = (data.get("sources_to_targets") if isinstance(data, dict) else None) or []
    routes: list[dict[str, Any]] = []
    for row_idx, row in enumerate(matrix):
        if not isinstance(row, list):
            continue
        for col_idx, cell in enumerate(row):
            if not isinstance(cell, dict):
                continue
            dist_m = cell.get("distance")
            dur_s = cell.get("time")
            if dist_m is None and dur_s is None:
                continue
            routes.append(
                {
                    "origin_index": int(cell.get("source_index", row_idx)),
                    "destination_index": int(cell.get("target_index", col_idx)),
                    "distance_meters": int(round(float(dist_m))) if dist_m is not None else None,
                    "distance_km": round(float(dist_m) / 1000.0, 2) if dist_m is not None else None,
                    "duration_seconds": int(round(float(dur_s))) if dur_s is not None else None,
                    "duration_minutes": round(float(dur_s) / 60.0, 1) if dur_s is not None else None,
                    "travel_mode": mode.upper(),
                    "provider": "geoapify_routes",
                }
            )

    return {
        "status": "success" if routes else "no_results",
        "available": bool(routes),
        "source": "geoapify_routes",
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "travel_mode": mode.upper(),
        "routes": routes,
    }


def compute_geoapify_route_matrix(
    origins: list[dict[str, float]],
    destinations: list[dict[str, float]],
    *,
    mode: str = "drive",
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Compute distance & travel time matrix between origins and destinations using Geoapify Route Matrix."""
    api_key = os.getenv("GEOAPIFY_API_KEY", "").strip()
    if not api_key:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "geoapify_routes",
            "reason": "GEOAPIFY_API_KEY is not configured.",
            "routes": [],
        }

    if not origins or not destinations:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "geoapify_routes",
            "reason": "Non-empty origin and destination coordinates are required.",
            "routes": [],
        }

    body = {
        "mode": mode,
        "sources": [{"location": [float(c["longitude"]), float(c["latitude"])]} for c in origins],
        "targets": [{"location": [float(c["longitude"]), float(c["latitude"])]} for c in destinations],
    }

    started = time.perf_counter()
    try:
        data = _request_json(
            "POST",
            GEOAPIFY_ROUTEMATRIX_URL,
            params={"apiKey": api_key},
            headers={"Content-Type": "application/json"},
            json_body=body,
            timeout_seconds=timeout_seconds,
            service_name="Geoapify Route Matrix",
        )
    except requests.RequestException as exc:
        logger.warning(
            "Geoapify Route Matrix (%dx%d, %s) failed in %.2fs: %s",
            len(origins),
            len(destinations),
            mode,
            time.perf_counter() - started,
            sanitize_error_message(str(exc)),
        )
        return {
            "status": "api_error",
            "available": False,
            "source": "geoapify_routes",
            "reason": "Geoapify Route Matrix request failed.",
            "routes": [],
        }

    parsed = parse_geoapify_route_matrix_response(data, mode=mode)
    logger.info(
        "Geoapify Route Matrix (%dx%d, %s) status=%s count=%d in %.2fs",
        len(origins),
        len(destinations),
        mode,
        parsed["status"],
        len(parsed["routes"]),
        time.perf_counter() - started,
    )
    return parsed


# =========================================================
# 7. Price Research (SerpApi Google Search, Jina Reader, Exchange Rates)
# =========================================================
JINA_READER_BASE = "https://r.jina.ai/"
OPEN_ER_API_URL = "https://open.er-api.com/v6/latest/"


def _extract_domain(url: str) -> str:
    from urllib.parse import urlparse

    host = (urlparse(url or "").hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def is_safe_public_url(url: str) -> bool:
    """Allow only public http(s) URLs; block localhost and private/link-local targets."""
    import ipaddress
    from urllib.parse import urlparse

    parsed = urlparse((url or "").strip())
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host or host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    except ValueError:
        pass
    return True


def parse_serpapi_google_search_response(data: dict[str, Any], *, query: str = "") -> dict[str, Any]:
    """Parse SerpApi engine=google organic results into source-attributed snippets."""
    if not isinstance(data, dict):
        return {
            "status": "api_error",
            "available": False,
            "source": "serpapi_google_search",
            "reason": "SerpApi Google Search returned invalid JSON.",
            "results": [],
        }
    if data.get("error"):
        return {
            "status": "api_error",
            "available": False,
            "source": "serpapi_google_search",
            "reason": sanitize_error_message(str(data["error"])),
            "results": [],
        }

    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    items: list[dict[str, Any]] = []
    for row in data.get("organic_results") or []:
        if not isinstance(row, dict):
            continue
        link = str(row.get("link") or "").strip()
        if not link:
            continue
        items.append(
            {
                "title": str(row.get("title") or "").strip(),
                "url": link,
                "domain": _extract_domain(link),
                "snippet": str(row.get("snippet") or "").strip(),
                "date": str(row.get("date") or "").strip(),
                "source": "serpapi_google_search",
                "retrieved_at": retrieved_at,
            }
        )

    return {
        "status": "success" if items else "no_results",
        "available": bool(items),
        "source": "serpapi_google_search",
        "query": query,
        "retrieved_at": retrieved_at,
        "results": items,
    }


def search_serpapi_google_search(
    query: str,
    *,
    num: int = 6,
    gl: str = "in",
    hl: str = "en",
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Run targeted web search via SerpApi Google Search reusing SERPAPI_API_KEY."""
    api_key = os.getenv("SERPAPI_API_KEY", "").strip()
    if not api_key:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "serpapi_google_search",
            "reason": "SERPAPI_API_KEY is not configured.",
            "results": [],
        }
    q = (query or "").strip()
    if not q:
        return {
            "status": "configuration_error",
            "available": False,
            "source": "serpapi_google_search",
            "reason": "Search query is required.",
            "results": [],
        }

    params = {
        "engine": "google",
        "q": q,
        "num": max(1, min(10, int(num or 6))),
        "gl": gl,
        "hl": hl,
        "api_key": api_key,
    }
    started = time.perf_counter()
    try:
        data = _request_json(
            "GET",
            SERPAPI_URL,
            params=params,
            timeout_seconds=timeout_seconds,
            service_name="SerpApi Google Search",
        )
    except (requests.RequestException, ValueError) as exc:
        logger.warning(
            "SerpApi Google Search failed in %.2fs: %s",
            time.perf_counter() - started,
            sanitize_error_message(str(exc)),
        )
        return {
            "status": "api_error",
            "available": False,
            "source": "serpapi_google_search",
            "reason": "SerpApi Google Search request failed.",
            "results": [],
        }
    parsed = parse_serpapi_google_search_response(data, query=q)
    logger.info("SerpApi Google Search status=%s count=%d in %.2fs", parsed["status"], len(parsed["results"]), time.perf_counter() - started)
    return parsed


def fetch_webpage_jina(
    url: str,
    *,
    max_chars: int = 4000,
    timeout_seconds: float = 15.0,
) -> dict[str, Any]:
    """Extract readable webpage markdown via free Jina Reader (optional JINA_API_KEY)."""
    target = (url or "").strip()
    if not is_safe_public_url(target):
        return {
            "status": "configuration_error",
            "available": False,
            "source": "jina_reader",
            "url": target,
            "content": "",
            "reason": "URL rejected by safety validation.",
        }

    headers: dict[str, str] = {"Accept": "text/plain"}
    jina_key = os.getenv("JINA_API_KEY", "").strip()
    if jina_key:
        headers["Authorization"] = f"Bearer {jina_key}"

    try:
        resp = requests.get(f"{JINA_READER_BASE}{target}", headers=headers, timeout=timeout_seconds)
        resp.raise_for_status()
        text = (resp.text or "").strip()[:max_chars]
        return {
            "status": "success" if text else "no_results",
            "available": bool(text),
            "source": "jina_reader",
            "url": target,
            "domain": _extract_domain(target),
            "content": text,
            "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    except requests.RequestException as exc:
        logger.warning("Jina Reader (%s) failed: %s", _extract_domain(target), sanitize_error_message(str(exc)))
        return {
            "status": "api_error",
            "available": False,
            "source": "jina_reader",
            "url": target,
            "content": "",
            "reason": "Webpage extraction request failed.",
        }


def get_exchange_rate(
    base_currency: str,
    target_currency: str,
    *,
    timeout_seconds: float = 10.0,
) -> dict[str, Any]:
    """Fetch live exchange rate from free open.er-api.com with USD_INR_RATE fallback."""
    base = (base_currency or "").strip().upper()
    target = (target_currency or "").strip().upper()
    if not base or not target:
        return {"status": "configuration_error", "rate": None, "source": "none"}
    if base == target:
        return {"status": "success", "rate": 1.0, "source": "identity", "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}

    try:
        resp = requests.get(f"{OPEN_ER_API_URL}{base}", timeout=timeout_seconds)
        resp.raise_for_status()
        data = resp.json()
        rates = (data.get("rates") if isinstance(data, dict) else None) or {}
        if target in rates and float(rates[target]) > 0:
            return {
                "status": "success",
                "rate": float(rates[target]),
                "source": "open_er_api",
                "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
    except (requests.RequestException, ValueError, TypeError) as exc:
        logger.warning("Exchange rate lookup (%s->%s) failed: %s", base, target, sanitize_error_message(str(exc)))

    if {base, target} == {"USD", "INR"}:
        env_rate = float(os.getenv("USD_INR_RATE", "85"))
        rate_val = env_rate if base == "USD" else (1.0 / env_rate if env_rate > 0 else 0.0)
        return {
            "status": "fallback",
            "rate": round(rate_val, 8),
            "source": "env_usd_inr_fallback",
            "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    return {"status": "unavailable", "rate": None, "source": "none"}
