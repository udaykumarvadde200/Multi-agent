"""Destination Discovery Agent: Geoapify forward geocoding + Places API filtering, dedup & ranking."""

from __future__ import annotations

import math
import re
import time
from typing import Any

from langchain_core.messages import AIMessage

from src.geo_validator import partition_places_by_destination
from src.llm import _json_from_llm, _llm_text, logger, register_default, resolve_dep
from src.route_planner import allocate_city_segments
from src.schemas import DestinationAgentOutput, utc_now_iso
from src.state import TravelState
from src.travel_apis import (
    DEFAULT_GEOAPIFY_PLACES_LIMIT,
    DEFAULT_GEOAPIFY_RADIUS_METERS,
    geocode_geoapify,
    search_geoapify_places,
    search_tavily,
)

register_default("geocode_geoapify", geocode_geoapify)
register_default("search_geoapify_places", search_geoapify_places)
register_default("search_tavily", search_tavily)

EXCLUDED_CATEGORIES = {
    "service",
    "commercial",
    "commercial.supermarket",
    "amenity.toilet",
    "amenity.parking",
    "parking",
    "catering.fast_food",
    "office",
    "building.residential",
    "healthcare",
    "fee",
}

INVALID_PLACE_NAMES = {"unnamed", "unknown", "n/a", "na", "none", "null", "untitled"}


def _extract_valid_lat_lon(item: dict[str, Any]) -> tuple[float, float] | None:
    coords = item.get("coordinates") if isinstance(item.get("coordinates"), dict) else {}
    lat = coords.get("latitude") if coords.get("latitude") is not None else item.get("latitude")
    lon = coords.get("longitude") if coords.get("longitude") is not None else item.get("longitude")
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
    return lat_f, lon_f


def _category_relevance_score(categories: list[str]) -> float:
    """Deterministic tiering per visitor value: High sights/museums/parks/religion > Medium culture > Low statues/memorials."""
    cats = [c.lower().strip() for c in (categories or []) if str(c).strip()]
    joined = " ".join(cats)

    # Low priority unless elevated by major-attraction / museum / heritage landmark tags
    is_low_tier_artifact = any(
        token in joined for token in ("artwork", "statue", "sculpture", "memorial", "wayside_shrine")
    )
    has_major_landmark = any(
        token in joined
        for token in (
            "tourism.attraction",
            "entertainment.museum",
            "museum",
            "palace",
            "castle",
            "fort",
            "leisure.park",
            "religion",
            "place_of_worship",
        )
    )
    if is_low_tier_artifact and not has_major_landmark:
        return 12.0

    # High priority: major tourist attractions, historical landmarks, museums, parks & gardens, religious sites
    if any(
        token in joined
        for token in (
            "tourism.attraction",
            "tourism.sights",
            "heritage",
            "palace",
            "castle",
            "fort",
            "entertainment.museum",
            "leisure.park",
            "garden",
            "religion",
            "place_of_worship",
        )
    ):
        return 45.0

    # Medium priority: cultural attractions, broader entertainment, natural features
    if any(token in joined for token in ("entertainment.culture", "entertainment", "natural", "tourism", "leisure")):
        return 28.0

    return 15.0


def _is_relevant_place(item: dict[str, Any]) -> bool:
    name = str(item.get("name") or "").strip()
    if not name or len(name) < 2:
        return False
    if name.lower() in INVALID_PLACE_NAMES or not re.search(r"[a-zA-Z\u00C0-\u024F\u0900-\u097F]", name):
        return False

    if _extract_valid_lat_lon(item) is None:
        return False

    cats = [str(c).lower() for c in (item.get("categories") or [])]
    if not cats:
        return True
    has_excluded = any(
        c in EXCLUDED_CATEGORIES or c.startswith(("service.", "commercial.", "office.", "healthcare."))
        for c in cats
    )
    has_tourism = any(
        c.startswith(("tourism", "leisure", "entertainment", "heritage", "natural", "religion"))
        for c in cats
    )
    if has_excluded and not has_tourism:
        return False
    return True


def _normalize_attraction(
    *,
    idx: int,
    name: str,
    city: str,
    area: str = "",
    address: str = "",
    formatted_address: str = "",
    coordinates: dict[str, float] | None = None,
    categories: list[str] | None = None,
    category: str = "",
    distance_meters: int | None = None,
    distance_km: float | None = None,
    place_id: str = "",
    datasource: dict[str, Any] | None = None,
    source: str = "geoapify_openstreetmap",
    provider: str = "geoapify_places",
) -> dict[str, Any]:
    clean_name = str(name or "").strip()
    slug = re.sub(r"[^a-z0-9]+", "_", clean_name.lower()).strip("_") or f"place_{idx}"
    clean_cats = list(categories or [])
    if not category and clean_cats:
        category = clean_cats[-1].replace(".", " · ").replace("_", " ")
    resolved_area = area
    if not resolved_area and (formatted_address or address):
        parts = [p.strip() for p in (formatted_address or address).split(",") if p.strip()]
        resolved_area = parts[1] if len(parts) >= 3 else (parts[0] if parts else "")
    lat_val = coordinates.get("latitude") if isinstance(coordinates, dict) else None
    lon_val = coordinates.get("longitude") if isinstance(coordinates, dict) else None
    return {
        "id": f"attr_{idx}_{slug[:24]}",
        "place_id": str(place_id or "").strip(),
        "name": clean_name,
        "city": city,
        "area": resolved_area,
        "address": formatted_address or address,
        "formatted_address": formatted_address or address,
        "latitude": lat_val,
        "longitude": lon_val,
        "coordinates": coordinates,
        "categories": clean_cats,
        "category": category or "attraction",
        "distance_from_destination_m": distance_meters,
        "distance_meters": distance_meters,
        "distance_km": distance_km if distance_km is not None else (
            round(distance_meters / 1000.0, 2) if distance_meters is not None else None
        ),
        "datasource": datasource or {"sourcename": "openstreetmap"},
        "opening_hours": (datasource or {}).get("opening_hours") or "not_verified",
        "entry_fee": (datasource or {}).get("fee"),
        "source": source,
        "provider": provider,
    }


def filter_and_rank_attractions(
    raw_places: list[dict[str, Any]],
    *,
    city: str,
    max_results: int = 15,
) -> list[dict[str, Any]]:
    """Filter invalid/unnamed entries, deduplicate by place_id then (name + coords), and rank deterministically."""
    deduped: dict[str, tuple[float, dict[str, Any]]] = {}
    place_id_to_key: dict[str, str] = {}

    for item in raw_places or []:
        if not _is_relevant_place(item):
            continue
        lat_lon = _extract_valid_lat_lon(item)
        if lat_lon is None:
            continue
        lat_f, lon_f = lat_lon
        name = str(item.get("name") or "").strip()
        norm_name = re.sub(r"[^a-z0-9]+", "", name.lower())
        if not norm_name:
            continue

        place_id = str(item.get("place_id") or "").strip()
        fallback_key = f"loc:{norm_name}:{round(lat_f, 3)}:{round(lon_f, 3)}"

        # Primary dedup: place_id when available; secondary/fallback dedup: normalized name + rounded coordinates
        if place_id and place_id in place_id_to_key:
            dedup_key = place_id_to_key[place_id]
        else:
            dedup_key = fallback_key
            if place_id:
                place_id_to_key[place_id] = dedup_key

        cats = [str(c).strip() for c in (item.get("categories") or []) if str(c).strip()]
        ds = item.get("datasource") or {}
        raw_dist = (
            item.get("distance_from_destination_m")
            if item.get("distance_from_destination_m") is not None
            else item.get("distance_meters")
        )
        dist_m = int(round(float(raw_dist))) if raw_dist is not None else None
        addr = str(item.get("formatted_address") or item.get("address") or "").strip()

        score = _category_relevance_score(cats)
        if ds.get("wikipedia") or ds.get("wikidata"):
            score += 20.0
        if "details.wiki_and_media" in (item.get("details") or []):
            score += 10.0
        if addr:
            score += 5.0
        if dist_m is not None:
            # Prefer attractions closer to the destination center without burying notable outer sights
            dist_km = float(dist_m) / 1000.0
            score += max(0.0, 15.0 - min(15.0, dist_km * 1.1))

        normalized = _normalize_attraction(
            idx=0,
            name=name,
            city=item.get("city") or city,
            area=str(item.get("area") or ""),
            address=addr,
            formatted_address=addr,
            coordinates={"latitude": lat_f, "longitude": lon_f},
            categories=cats,
            distance_meters=dist_m,
            distance_km=item.get("distance_km"),
            place_id=place_id,
            datasource=ds,
            source=str(item.get("source") or "geoapify_openstreetmap"),
            provider=str(item.get("provider") or "geoapify_places"),
        )
        normalized["rank_score"] = round(score, 2)

        prev = deduped.get(dedup_key)
        if prev is None or score > prev[0]:
            deduped[dedup_key] = (score, normalized)

    ranked = [
        pair[1]
        for pair in sorted(
            deduped.values(),
            key=lambda x: (-x[0], x[1].get("distance_from_destination_m") if x[1].get("distance_from_destination_m") is not None else 999999),
        )
    ]
    return ranked[:max_results]


def _discover_city_attractions(
    city: str,
    *,
    geocode_fn: Any,
    places_fn: Any,
    radius_meters: int = DEFAULT_GEOAPIFY_RADIUS_METERS,
    limit: int = DEFAULT_GEOAPIFY_PLACES_LIMIT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None, str, str]:
    """Geocode city center via Geoapify, fetch & geo-validate attractions and restaurants."""
    geo_res = geocode_fn(city, limit=1, place_type="city")
    if not geo_res.get("available") and geo_res.get("status") == "no_results":
        # Retry without restricting place_type in case destination is an island/region (e.g. Goa, Bali)
        geo_res = geocode_fn(city, limit=1)

    geo_loc = geo_res.get("location") if geo_res.get("available") else None
    if not geo_loc or geo_loc.get("latitude") is None or geo_loc.get("longitude") is None:
        reason = str(geo_res.get("reason") or f"Could not resolve coordinates for '{city}'.").strip()
        status = str(geo_res.get("status") or "geocoding_error")
        if status == "no_results":
            status = "geocoding_error"
            reason = f"Destination '{city}' could not be geocoded to a valid city location."
        return [], [], [], None, status, reason

    lat = float(geo_loc["latitude"])
    lon = float(geo_loc["longitude"])
    places_res = places_fn(lat, lon, radius_meters=radius_meters, limit=limit, city=city)
    places_status = str(places_res.get("status") or ("success" if places_res.get("available") else "no_results"))
    if places_status in {"api_error", "configuration_error"}:
        return (
            [],
            [],
            [],
            geo_loc,
            places_status,
            str(places_res.get("reason") or f"Geoapify Places search failed for '{city}'."),
        )

    raw_list = list(places_res.get("places") or [])
    city_label = geo_loc.get("city") or city
    geo_valid, rejected = partition_places_by_destination(raw_list, geo_loc, expected_city=city_label, max_radius_km=80.0)
    ranked = filter_and_rank_attractions(geo_valid, city=city_label)
    if len(ranked) < 5:
        wider_radius = max(int(radius_meters) * 2, 25000)
        wider = places_fn(lat, lon, radius_meters=wider_radius, limit=limit, city=city)
        if wider.get("available"):
            w_valid, w_rej = partition_places_by_destination(
                list(wider.get("places") or []), geo_loc, expected_city=city_label, max_radius_km=80.0
            )
            rejected.extend(w_rej)
            ranked = filter_and_rank_attractions(geo_valid + w_valid, city=city_label)

    # Fetch restaurants separately using Geoapify catering.restaurant; filter strictly so mocked attraction fixtures never leak in.
    restaurants: list[dict[str, Any]] = []
    try:
        rest_res = places_fn(
            lat,
            lon,
            radius_meters=min(int(radius_meters), 10000),
            categories="catering.restaurant",
            limit=20,
            city=city,
        )
        rest_raw = [
            p for p in (rest_res.get("places") or [])
            if any(str(c).lower().startswith("catering") for c in (p.get("categories") or []))
        ]
        if rest_raw:
            r_valid, r_rej = partition_places_by_destination(rest_raw, geo_loc, expected_city=city_label, max_radius_km=50.0)
            rejected.extend(r_rej)
            restaurants = filter_and_rank_attractions(r_valid, city=city_label, max_results=10)
    except Exception:
        restaurants = []

    if ranked:
        return ranked, restaurants, rejected, geo_loc, "success", ""
    return [], restaurants, rejected, geo_loc, "no_results", f"No suitable attractions returned by Geoapify around '{city}'."


def enrich_missing_attraction_coordinates(
    attractions: list[dict[str, Any]],
    *,
    geocode_fn: Any | None = None,
) -> list[dict[str, Any]]:
    """Populate missing attraction coordinates using Geoapify Forward Geocoding when available."""
    fn = geocode_fn or resolve_dep("geocode_geoapify", geocode_geoapify)
    out: list[dict[str, Any]] = []
    geo_disabled = False
    for attr in attractions or []:
        lat_lon = _extract_valid_lat_lon(attr)
        if lat_lon is not None:
            out.append(
                {
                    **attr,
                    "latitude": lat_lon[0],
                    "longitude": lat_lon[1],
                    "coordinates": {"latitude": lat_lon[0], "longitude": lat_lon[1]},
                }
            )
            continue
        if geo_disabled:
            out.append(attr)
            continue
        query = f"{attr.get('name', '')}, {attr.get('city', '')}".strip(", ")
        res = fn(query, limit=1) if query else {}
        if res.get("status") == "configuration_error":
            geo_disabled = True
            out.append(attr)
            continue
        loc = res.get("location") if res.get("available") else None
        if loc and loc.get("coordinates"):
            out.append(
                {
                    **attr,
                    "latitude": loc["coordinates"]["latitude"],
                    "longitude": loc["coordinates"]["longitude"],
                    "coordinates": loc["coordinates"],
                    "address": attr.get("address") or loc.get("formatted", ""),
                    "formatted_address": attr.get("formatted_address") or loc.get("formatted", ""),
                    "place_id": attr.get("place_id") or loc.get("place_id", ""),
                    "datasource": attr.get("datasource") or loc.get("datasource"),
                    "source": attr.get("source") or "geoapify_openstreetmap",
                    "provider": attr.get("provider") or "geoapify_geocoding",
                }
            )
        else:
            out.append(attr)
    return out


def destination_discovery_agent(state: TravelState) -> dict[str, Any]:
    """Geocode cities via Geoapify, discover & rank attractions, and update TravelState."""
    started = time.perf_counter()
    norm = state.get("normalized_constraints") or state.get("trip_constraints") or {}
    cities = list(norm.get("cities") or [])
    if not cities and norm.get("destination"):
        cities = [str(norm["destination"]).strip()]

    city_segments = allocate_city_segments(
        cities,
        norm.get("departure_date"),
        norm.get("return_date"),
        norm.get("nights"),
    )

    geocode_fn = resolve_dep("geocode_geoapify", geocode_geoapify)
    places_fn = resolve_dep("search_geoapify_places", search_geoapify_places)

    discovered: list[dict[str, Any]] = []
    restaurants_all: list[dict[str, Any]] = []
    rejected_all: list[dict[str, Any]] = []
    errors: list[str] = []
    statuses: list[str] = []
    primary_dest_coords: dict[str, Any] = {}

    for seg in city_segments:
        city_attrs, city_rests, city_rej, geo_loc, status, err_reason = _discover_city_attractions(
            seg["city"],
            geocode_fn=geocode_fn,
            places_fn=places_fn,
        )
        statuses.append(status)
        if err_reason:
            errors.append(err_reason)
        if geo_loc and geo_loc.get("coordinates"):
            seg["center_coordinates"] = geo_loc["coordinates"]
            seg["formatted_destination"] = geo_loc.get("formatted", seg["city"])
            if not primary_dest_coords:
                primary_dest_coords = {
                    "latitude": geo_loc["coordinates"]["latitude"],
                    "longitude": geo_loc["coordinates"]["longitude"],
                    "formatted": geo_loc.get("formatted", ""),
                    "city": geo_loc.get("city", seg["city"]),
                    "state": geo_loc.get("state", ""),
                    "country": geo_loc.get("country", ""),
                    "country_code": geo_loc.get("country_code", ""),
                    "place_id": geo_loc.get("place_id", ""),
                    "provider": geo_loc.get("provider", "geoapify_geocoding"),
                }
        discovered.extend(city_attrs)
        restaurants_all.extend(city_rests)
        rejected_all.extend(city_rej)

    for idx, item in enumerate(discovered):
        slug = re.sub(r"[^a-z0-9]+", "_", item["name"].lower()).strip("_") or f"place_{idx}"
        item["id"] = f"attr_{idx}_{slug[:24]}"

    if discovered:
        overall_status = "success"
    elif any(s in {"configuration_error", "geocoding_error", "api_error"} for s in statuses):
        overall_status = next(s for s in statuses if s in {"configuration_error", "geocoding_error", "api_error"})
    else:
        overall_status = "no_results" if city_segments else "configuration_error"

    error_text = "; ".join(errors) if (not discovered and errors) else ""
    if error_text:
        logger.warning("[destination_discovery] status=%s error=%s", overall_status, error_text)
    logger.info(
        "[destination_discovery] cities=%s status=%s attractions=%d restaurants=%d rejected=%d in %.2fs",
        [s["city"] for s in city_segments],
        overall_status,
        len(discovered),
        len(restaurants_all),
        len(rejected_all),
        time.perf_counter() - started,
    )

    dest_output = DestinationAgentOutput(
        status=overall_status if overall_status in {"success", "no_results", "geocoding_error", "api_error", "configuration_error"} else "no_results",
        destination_coordinates=primary_dest_coords,
        attractions=discovered,
        restaurants=restaurants_all,
        rejected_out_of_region=rejected_all,
        source="geoapify_openstreetmap",
        retrieved_at=utc_now_iso(),
        error=error_text,
    ).model_dump()

    msg = (
        f"Discovered {len(discovered)} ranked attraction(s) and {len(restaurants_all)} restaurant(s) via Geoapify across {len(city_segments)} city segment(s)."
        if discovered
        else f"Attraction discovery finished with status '{overall_status}'" + (f": {error_text}" if error_text else ".")
    )
    return {
        "city_segments": city_segments,
        "destination_results": dest_output,
        "destination_coordinates": primary_dest_coords,
        "attraction_options": discovered,
        "discovered_attractions": discovered,
        "restaurant_options": restaurants_all,
        "attraction_search_status": overall_status,
        "attraction_search_error": error_text,
        "agent_statuses": {"destination_agent": "completed" if overall_status == "success" else ("failed" if overall_status in {"api_error", "geocoding_error"} else "partial")},
        "messages": [AIMessage(content=msg)],
        "llm_calls": 0,
    }
