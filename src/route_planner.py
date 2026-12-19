"""Geographic attraction clustering, multi-city segment allocation, and Geoapify Routes evaluation."""

from __future__ import annotations

from datetime import datetime, timedelta
import math
from typing import Any

from langchain_core.messages import AIMessage

from src.llm import logger, register_default, resolve_dep
from src.schemas import RouteAgentOutput, RouteLegSchema, utc_now_iso
from src.state import TravelState
from src.travel_apis import compute_geoapify_route_matrix

register_default("compute_geoapify_route_matrix", compute_geoapify_route_matrix)

DEFAULT_CLUSTER_RADIUS_KM = 15.0
MAX_AREAS_PER_CITY = 3


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in kilometers between two WGS84 coordinates."""
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return round(2.0 * r * math.asin(min(1.0, math.sqrt(a))), 2)


def get_airport_coordinates(iata_code: str) -> dict[str, float] | None:
    """Look up airport coordinates from bundled airportsdata by 3-letter IATA code."""
    code = (iata_code or "").strip().upper()
    if len(code) != 3:
        return None
    try:
        import airportsdata

        info = airportsdata.load("IATA").get(code)
        if info and info.get("lat") is not None and info.get("lon") is not None:
            return {"latitude": float(info["lat"]), "longitude": float(info["lon"])}
    except Exception:
        pass
    return None


def allocate_city_segments(
    cities: list[str] | list[dict[str, Any]],
    departure_date: str | None,
    return_date: str | None,
    total_nights: int | None,
) -> list[dict[str, Any]]:
    """Allocate stay nights and contiguous check-in/check-out dates across one or more cities."""
    clean_entries: list[dict[str, Any]] = []
    for item in cities or []:
        if isinstance(item, dict):
            c_name = str(item.get("city") or item.get("name") or "").strip()
            req_nights = item.get("nights")
            if c_name:
                clean_entries.append({"city": c_name, "requested_nights": req_nights})
        else:
            c_name = str(item or "").strip()
            if c_name:
                clean_entries.append({"city": c_name, "requested_nights": None})

    if not clean_entries:
        return []

    dep_dt = None
    ret_dt = None
    try:
        if departure_date:
            dep_dt = datetime.strptime(departure_date.strip(), "%Y-%m-%d").date()
        if return_date:
            ret_dt = datetime.strptime(return_date.strip(), "%Y-%m-%d").date()
    except ValueError:
        pass

    nights = total_nights
    if nights is None and dep_dt and ret_dt and ret_dt > dep_dt:
        nights = (ret_dt - dep_dt).days
    if nights is None or nights <= 0:
        nights = max(1, len(clean_entries))

    n_cities = len(clean_entries)
    if all(isinstance(e["requested_nights"], int) and e["requested_nights"] > 0 for e in clean_entries):
        allocated = [int(e["requested_nights"]) for e in clean_entries]
        diff = nights - sum(allocated)
        if diff != 0 and allocated:
            allocated[0] = max(1, allocated[0] + diff)
    elif nights >= n_cities:
        base, rem = divmod(nights, n_cities)
        allocated = [base + (1 if i < rem else 0) for i in range(n_cities)]
    else:
        allocated = [1 if i < nights else 0 for i in range(n_cities)]

    segments: list[dict[str, Any]] = []
    cursor_dt = dep_dt
    for idx, (entry, seg_nights) in enumerate(zip(clean_entries, allocated)):
        if seg_nights <= 0:
            continue
        seg_in = cursor_dt.isoformat() if cursor_dt else (departure_date or "")
        if cursor_dt:
            seg_out_dt = cursor_dt + timedelta(days=seg_nights)
            seg_out = seg_out_dt.isoformat()
            cursor_dt = seg_out_dt
        else:
            seg_out = return_date or ""
        segments.append(
            {
                "segment_id": f"seg_{idx}_{entry['city'].lower().replace(' ', '_')}",
                "city": entry["city"],
                "check_in_date": seg_in,
                "check_out_date": seg_out,
                "nights": seg_nights,
            }
        )
    return segments


def _centroid(coords_list: list[dict[str, float]]) -> dict[str, float] | None:
    if not coords_list:
        return None
    lat = sum(c["latitude"] for c in coords_list) / len(coords_list)
    lon = sum(c["longitude"] for c in coords_list) / len(coords_list)
    return {"latitude": round(lat, 6), "longitude": round(lon, 6)}


def cluster_attractions(
    attractions: list[dict[str, Any]],
    *,
    radius_km: float = DEFAULT_CLUSTER_RADIUS_KM,
    default_city: str = "",
) -> list[dict[str, Any]]:
    """Group attractions geographically per city using greedy centroid clustering."""
    by_city: dict[str, list[dict[str, Any]]] = {}
    for attr in attractions or []:
        city = str(attr.get("city") or default_city or "Destination").strip()
        by_city.setdefault(city, []).append(attr)

    clusters: list[dict[str, Any]] = []
    cluster_counter = 0

    for city, city_attrs in by_city.items():
        located: list[dict[str, Any]] = []
        unlocated: list[dict[str, Any]] = []
        for a in city_attrs:
            coords = a.get("coordinates") or {}
            if coords.get("latitude") is not None and coords.get("longitude") is not None:
                located.append(a)
            else:
                unlocated.append(a)

        city_clusters: list[dict[str, Any]] = []
        for attr in located:
            c_lat = float(attr["coordinates"]["latitude"])
            c_lon = float(attr["coordinates"]["longitude"])
            best_cluster = None
            best_dist = float("inf")
            for cl in city_clusters:
                cen = cl["centroid"]
                d = haversine_km(c_lat, c_lon, cen["latitude"], cen["longitude"])
                if d <= radius_km and d < best_dist:
                    best_dist = d
                    best_cluster = cl

            if best_cluster is not None:
                best_cluster["attractions"].append(attr)
                pts = [a["coordinates"] for a in best_cluster["attractions"]]
                best_cluster["centroid"] = _centroid(pts)
            else:
                cluster_counter += 1
                city_clusters.append(
                    {
                        "cluster_id": f"cluster_{cluster_counter}",
                        "city": city,
                        "centroid": {"latitude": c_lat, "longitude": c_lon},
                        "attractions": [attr],
                    }
                )

        if unlocated:
            if city_clusters:
                city_clusters[0]["attractions"].extend(unlocated)
            else:
                cluster_counter += 1
                city_clusters.append(
                    {
                        "cluster_id": f"cluster_{cluster_counter}",
                        "city": city,
                        "centroid": None,
                        "attractions": list(unlocated),
                    }
                )

        for cl in city_clusters:
            names = [str(a.get("name") or "").strip() for a in cl["attractions"] if a.get("name")]
            area_hint = str(cl["attractions"][0].get("area") or "").strip() if cl["attractions"] else ""
            if not area_hint and names:
                area_hint = names[0] if len(names) == 1 else f"{names[0]} area"
            cl["area_label"] = area_hint or city
            cl["attraction_names"] = names
            cl["attraction_count"] = len(cl["attractions"])
            clusters.append(cl)

    clusters.sort(key=lambda c: (-c["attraction_count"], c["city"]))
    return clusters


def identify_hotel_areas(
    clusters: list[dict[str, Any]],
    city_segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Select practical hotel search areas per city segment from attraction clusters."""
    areas: list[dict[str, Any]] = []
    if not city_segments:
        return areas

    for seg in city_segments:
        city = seg["city"]
        city_lower = city.lower()
        matching = [c for c in clusters if c.get("city", "").strip().lower() == city_lower]
        if not matching and len(city_segments) == 1:
            matching = list(clusters)

        if not matching:
            areas.append(
                {
                    "area_id": f"{seg['segment_id']}_central",
                    "segment_id": seg["segment_id"],
                    "city": city,
                    "area_name": f"{city} Central",
                    "query_location": city,
                    "check_in_date": seg.get("check_in_date", ""),
                    "check_out_date": seg.get("check_out_date", ""),
                    "nights": seg.get("nights", 1),
                    "centroid": None,
                    "attractions_covered": [],
                    "reason": f"Central stay in {city} covering your trip dates.",
                }
            )
            continue

        matching.sort(key=lambda c: -c["attraction_count"])
        selected_clusters = matching[:MAX_AREAS_PER_CITY]
        for idx, cl in enumerate(selected_clusters):
            attr_names = cl.get("attraction_names") or []
            area_name = cl.get("area_label") or city
            areas.append(
                {
                    "area_id": f"{seg['segment_id']}_{cl['cluster_id']}",
                    "segment_id": seg["segment_id"],
                    "city": city,
                    "area_name": area_name if idx > 0 or len(matching) > 1 else f"Near {area_name}",
                    "query_location": area_name,
                    "check_in_date": seg.get("check_in_date", ""),
                    "check_out_date": seg.get("check_out_date", ""),
                    "nights": seg.get("nights", 1),
                    "centroid": cl.get("centroid"),
                    "attractions_covered": attr_names,
                    "reason": (
                        f"Convenient access to {len(attr_names)} selected attraction(s): "
                        + ", ".join(attr_names[:3])
                    ),
                }
            )
    return areas


def evaluate_hotel_routes(
    hotels: list[dict[str, Any]],
    attractions: list[dict[str, Any]],
    *,
    airport_coords: dict[str, float] | None = None,
    travel_mode: str = "drive",
    route_matrix_fn: Any = None,
) -> list[dict[str, Any]]:
    """Compute hotel-to-attraction and hotel-to-airport travel metrics via Geoapify Route Matrix or distance estimate."""
    matrix_fn = route_matrix_fn or resolve_dep("compute_geoapify_route_matrix", compute_geoapify_route_matrix)

    located_attrs = [
        a for a in (attractions or [])
        if (a.get("coordinates") or {}).get("latitude") is not None
        and (a.get("coordinates") or {}).get("longitude") is not None
    ]
    destinations: list[dict[str, float]] = [
        {
            "latitude": float(a["coordinates"]["latitude"]),
            "longitude": float(a["coordinates"]["longitude"]),
        }
        for a in located_attrs
    ]
    airport_idx: int | None = None
    if airport_coords and airport_coords.get("latitude") is not None and airport_coords.get("longitude") is not None:
        airport_idx = len(destinations)
        destinations.append(
            {
                "latitude": float(airport_coords["latitude"]),
                "longitude": float(airport_coords["longitude"]),
            }
        )

    located_hotel_indices: list[int] = []
    hotel_origins: list[dict[str, float]] = []
    for idx, h in enumerate(hotels):
        coords = h.get("coordinates") or {}
        if coords.get("latitude") is not None and coords.get("longitude") is not None:
            located_hotel_indices.append(idx)
            hotel_origins.append(
                {
                    "latitude": float(coords["latitude"]),
                    "longitude": float(coords["longitude"]),
                }
            )

    matrix_lookup: dict[tuple[int, int], dict[str, Any]] = {}
    if hotel_origins and destinations:
        batch_size = max(1, min(10, 50 // max(1, len(destinations))))
        for start in range(0, len(hotel_origins), batch_size):
            batch_origins = hotel_origins[start : start + batch_size]
            res = matrix_fn(batch_origins, destinations, mode=travel_mode)
            if res.get("available"):
                for r in res.get("routes") or []:
                    o_local = int(r.get("origin_index", 0))
                    d_idx = int(r.get("destination_index", 0))
                    hotel_orig_idx = located_hotel_indices[start + o_local]
                    matrix_lookup[(hotel_orig_idx, d_idx)] = r

    enriched_hotels: list[dict[str, Any]] = []
    for h_idx, hotel in enumerate(hotels):
        h_coords = hotel.get("coordinates")
        legs: list[dict[str, Any]] = []

        for a_idx, attr in enumerate(located_attrs):
            attr_name = str(attr.get("name") or "Attraction")
            live_leg = matrix_lookup.get((h_idx, a_idx))
            if live_leg:
                legs.append(
                    {
                        "attraction": attr_name,
                        "city": attr.get("city", ""),
                        "distance_km": live_leg.get("distance_km"),
                        "duration_minutes": live_leg.get("duration_minutes"),
                        "travel_mode": live_leg.get("travel_mode", travel_mode.upper()),
                        "status": "provider_returned",
                        "provider": "geoapify_routes",
                    }
                )
            elif h_coords and h_coords.get("latitude") is not None and h_coords.get("longitude") is not None:
                dist_km = haversine_km(
                    float(h_coords["latitude"]),
                    float(h_coords["longitude"]),
                    float(attr["coordinates"]["latitude"]),
                    float(attr["coordinates"]["longitude"]),
                )
                legs.append(
                    {
                        "attraction": attr_name,
                        "city": attr.get("city", ""),
                        "distance_km": dist_km,
                        "duration_minutes": None,
                        "travel_mode": travel_mode.upper(),
                        "status": "estimated_straight_line",
                        "provider": "haversine_estimate",
                    }
                )
            else:
                legs.append(
                    {
                        "attraction": attr_name,
                        "city": attr.get("city", ""),
                        "distance_km": None,
                        "duration_minutes": None,
                        "travel_mode": travel_mode.upper(),
                        "status": "unavailable",
                        "provider": "none",
                    }
                )

        for attr in attractions or []:
            c = attr.get("coordinates") or {}
            if c.get("latitude") is None or c.get("longitude") is None:
                legs.append(
                    {
                        "attraction": str(attr.get("name") or "Attraction"),
                        "city": attr.get("city", ""),
                        "distance_km": None,
                        "duration_minutes": None,
                        "travel_mode": travel_mode.upper(),
                        "status": "unavailable",
                        "provider": "none",
                    }
                )

        airport_access: dict[str, Any] | None = None
        if airport_idx is not None:
            air_leg = matrix_lookup.get((h_idx, airport_idx))
            if air_leg:
                airport_access = {
                    "distance_km": air_leg.get("distance_km"),
                    "duration_minutes": air_leg.get("duration_minutes"),
                    "travel_mode": air_leg.get("travel_mode", travel_mode.upper()),
                    "status": "provider_returned",
                    "provider": "geoapify_routes",
                }
            elif h_coords and h_coords.get("latitude") is not None and h_coords.get("longitude") is not None:
                air_km = haversine_km(
                    float(h_coords["latitude"]),
                    float(h_coords["longitude"]),
                    float(airport_coords["latitude"]),
                    float(airport_coords["longitude"]),
                )
                airport_access = {
                    "distance_km": air_km,
                    "duration_minutes": None,
                    "travel_mode": travel_mode,
                    "status": "estimated_straight_line",
                    "provider": "haversine_estimate",
                }

        enriched_hotels.append(
            {
                **hotel,
                "travel_to_attractions": legs,
                "airport_access": airport_access,
            }
        )

    return enriched_hotels


def _coords_dict(item: dict[str, Any] | None) -> dict[str, float] | None:
    if not isinstance(item, dict):
        return None
    nested = item.get("coordinates") if isinstance(item.get("coordinates"), dict) else {}
    lat = nested.get("latitude") if nested.get("latitude") is not None else item.get("latitude")
    lon = nested.get("longitude") if nested.get("longitude") is not None else item.get("longitude")
    if lat is None or lon is None:
        return None
    try:
        return {"latitude": float(lat), "longitude": float(lon)}
    except (TypeError, ValueError):
        return None


def compute_route_network(
    *,
    hotel: dict[str, Any] | None,
    airport_coords: dict[str, float] | None,
    attractions: list[dict[str, Any]],
    travel_mode: str = "drive",
    route_matrix_fn: Any = None,
) -> dict[str, Any]:
    """Compute verified road distances/times via Geoapify Route Matrix (never fabricating straight-line road distances)."""
    matrix_fn = route_matrix_fn or resolve_dep("compute_geoapify_route_matrix", compute_geoapify_route_matrix)
    retrieved_at = utc_now_iso()
    notes: list[str] = []
    legs: list[RouteLegSchema] = []
    hotel_to_attractions: list[dict[str, Any]] = []
    attraction_to_attractions: list[dict[str, Any]] = []
    airport_to_hotel: dict[str, Any] | None = None

    hotel_coords = _coords_dict(hotel)
    hotel_name = str((hotel or {}).get("name") or "Selected Hotel")
    located_attrs = [a for a in (attractions or [])[:8] if _coords_dict(a) is not None]

    # 1. Airport -> Hotel leg
    if airport_coords and hotel_coords:
        res = matrix_fn([airport_coords], [hotel_coords], mode=travel_mode)
        row = (res.get("routes") or [None])[0] if res.get("available") else None
        if row:
            airport_to_hotel = {
                "origin_name": "Arrival Airport",
                "destination_name": hotel_name,
                "distance_km": row.get("distance_km"),
                "duration_minutes": row.get("duration_minutes"),
                "travel_mode": row.get("travel_mode", travel_mode.upper()),
                "status": "provider_returned",
                "provider": "geoapify_routes",
                "retrieved_at": retrieved_at,
            }
            legs.append(RouteLegSchema(leg_type="airport_to_hotel", **airport_to_hotel))
        else:
            airport_to_hotel = {
                "origin_name": "Arrival Airport",
                "destination_name": hotel_name,
                "distance_km": None,
                "duration_minutes": None,
                "travel_mode": travel_mode.upper(),
                "status": "unavailable",
                "provider": "geoapify_routes",
                "retrieved_at": retrieved_at,
            }
            legs.append(RouteLegSchema(leg_type="airport_to_hotel", **airport_to_hotel))
            notes.append("Airport-to-hotel road route unavailable from Geoapify Route Matrix.")

    # 2. Hotel -> Attraction matrix
    if hotel_coords and located_attrs:
        dests = [_coords_dict(a) for a in located_attrs]
        res = matrix_fn([hotel_coords], dests, mode=travel_mode)
        by_dest = {int(r.get("destination_index", -1)): r for r in (res.get("routes") or [])} if res.get("available") else {}
        for idx, attr in enumerate(located_attrs):
            r = by_dest.get(idx)
            a_name = str(attr.get("name") or "Attraction")
            entry = {
                "origin_name": hotel_name,
                "destination_name": a_name,
                "attraction": a_name,
                "distance_km": r.get("distance_km") if r else None,
                "duration_minutes": r.get("duration_minutes") if r else None,
                "travel_mode": (r or {}).get("travel_mode", travel_mode.upper()),
                "status": "provider_returned" if r else "unavailable",
                "provider": "geoapify_routes",
                "retrieved_at": retrieved_at,
            }
            hotel_to_attractions.append(entry)
            legs.append(
                RouteLegSchema(
                    leg_type="hotel_to_attraction",
                    origin_name=hotel_name,
                    destination_name=a_name,
                    distance_km=entry["distance_km"],
                    duration_minutes=entry["duration_minutes"],
                    travel_mode=entry["travel_mode"],
                    status=entry["status"],
                    provider="geoapify_routes",
                    retrieved_at=retrieved_at,
                )
            )
        if not by_dest:
            notes.append("Hotel-to-attraction road routes unavailable from Geoapify Route Matrix.")

    # 3. Attraction -> Attraction sequential / pairwise legs (up to 6 attractions)
    pair_attrs = located_attrs[:6]
    if len(pair_attrs) >= 2:
        pts = [_coords_dict(a) for a in pair_attrs]
        res = matrix_fn(pts, pts, mode=travel_mode)
        by_pair = {
            (int(r.get("origin_index", -1)), int(r.get("destination_index", -1))): r
            for r in (res.get("routes") or [])
        } if res.get("available") else {}
        for i in range(len(pair_attrs)):
            for j in range(i + 1, len(pair_attrs)):
                r = by_pair.get((i, j))
                o_name = str(pair_attrs[i].get("name") or f"Attraction {i+1}")
                d_name = str(pair_attrs[j].get("name") or f"Attraction {j+1}")
                entry = {
                    "origin_name": o_name,
                    "destination_name": d_name,
                    "distance_km": r.get("distance_km") if r else None,
                    "duration_minutes": r.get("duration_minutes") if r else None,
                    "travel_mode": (r or {}).get("travel_mode", travel_mode.upper()),
                    "status": "provider_returned" if r else "unavailable",
                    "provider": "geoapify_routes",
                    "retrieved_at": retrieved_at,
                }
                attraction_to_attractions.append(entry)
                legs.append(RouteLegSchema(leg_type="attraction_to_attraction", **entry))
        if not by_pair:
            notes.append("Attraction-to-attraction road matrix unavailable from Geoapify Route Matrix.")

    available_legs = sum(1 for leg in legs if leg.status == "provider_returned")
    if legs and available_legs == len(legs):
        status = "success"
    elif available_legs > 0:
        status = "partial"
    else:
        status = "unavailable"
        if not notes:
            notes.append("No verified road routes available (missing coordinates or routing API unavailable).")

    return {
        "status": status,
        "legs": legs,
        "hotel_to_attractions": hotel_to_attractions,
        "attraction_to_attractions": attraction_to_attractions,
        "airport_to_hotel": airport_to_hotel,
        "notes": notes,
        "retrieved_at": retrieved_at,
    }


def route_planner_node(state: TravelState) -> dict[str, Any]:
    """Route Agent (Agent 5): cluster attractions, identify stay areas, and compute verified road route matrix."""
    norm = state.get("normalized_constraints") or state.get("trip_constraints") or {}
    default_city = str(norm.get("destination") or "").strip()
    city_segments = list(state.get("city_segments") or [])
    if not city_segments and default_city:
        cities = list(norm.get("cities") or []) or [default_city]
        city_segments = allocate_city_segments(
            cities,
            norm.get("departure_date"),
            norm.get("return_date"),
            norm.get("nights"),
        )

    active_attrs = list(state.get("selected_attractions") or state.get("attraction_options") or state.get("discovered_attractions") or [])
    clusters = cluster_attractions(active_attrs, default_city=default_city)
    areas = identify_hotel_areas(clusters, city_segments)

    selected_hotel = state.get("selected_hotel") or {}
    if not selected_hotel and (state.get("hotel_options") or []):
        selected_hotel = state["hotel_options"][0]
    airport_coords = get_airport_coordinates(str(norm.get("destination_iata") or "").strip().upper())

    network = compute_route_network(
        hotel=selected_hotel,
        airport_coords=airport_coords,
        attractions=active_attrs,
    )
    route_out = RouteAgentOutput(
        status=network["status"],
        legs=network["legs"],
        hotel_to_attractions=network["hotel_to_attractions"],
        attraction_to_attractions=network["attraction_to_attractions"],
        airport_to_hotel=network["airport_to_hotel"],
        clusters=clusters,
        recommended_hotel_areas=areas,
        provider="geoapify_routes",
        retrieved_at=network["retrieved_at"],
        notes=network["notes"],
    ).model_dump()

    logger.info(
        "[route_agent] status=%s segments=%d attractions=%d clusters=%d legs=%d",
        network["status"],
        len(city_segments),
        len(active_attrs),
        len(clusters),
        len(network["legs"]),
    )
    return {
        "city_segments": city_segments,
        "attraction_clusters": clusters,
        "recommended_hotel_areas": areas,
        "route_results": route_out,
        "agent_statuses": {"route_agent": "completed" if network["status"] == "success" else ("partial" if network["status"] == "partial" else "failed")},
        "messages": [
            AIMessage(
                content=(
                    f"Route Agent grouped {len(active_attrs)} attraction(s) into "
                    f"{len(clusters)} cluster(s) (route status={network['status']})."
                )
            )
        ],
    }
