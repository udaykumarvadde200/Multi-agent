"""Deterministic geographic validation to prevent cross-country or out-of-region place mismatches."""

from __future__ import annotations

import math
from typing import Any

from src.route_planner import haversine_km

_COUNTRY_ALIASES = {
    "in": "india",
    "ind": "india",
    "bharat": "india",
    "us": "united states",
    "usa": "united states",
    "united states of america": "united states",
    "uk": "united kingdom",
    "gb": "united kingdom",
    "great britain": "united kingdom",
    "uae": "united arab emirates",
    "ae": "united arab emirates",
    "jp": "japan",
    "jpn": "japan",
    "th": "thailand",
    "sg": "singapore",
    "fr": "france",
    "de": "germany",
    "it": "italy",
    "es": "spain",
    "ph": "philippines",
    "id": "indonesia",
    "bd": "bangladesh",
}


def normalize_country_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    return _COUNTRY_ALIASES.get(text, text)


def _coords_from_item(item: dict[str, Any]) -> tuple[float, float] | None:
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


def validate_place_in_destination(
    place: dict[str, Any],
    destination_coords: dict[str, Any] | None,
    *,
    expected_city: str = "",
    max_radius_km: float = 80.0,
) -> tuple[bool, str]:
    """Deterministically verify a place belongs to the target destination country, region, and radius."""
    if not isinstance(place, dict):
        return False, "invalid_place_record"

    place_coords = _coords_from_item(place)
    if place_coords is None:
        return False, "missing_coordinates"

    dest = destination_coords or {}
    expected_country = normalize_country_name(dest.get("country") or dest.get("country_code"))
    place_country = normalize_country_name(place.get("country") or place.get("country_code"))
    if expected_country and place_country and expected_country != place_country:
        return False, f"country_mismatch:{place_country}!={expected_country}"

    # Check formatted address suffix for explicit conflicting foreign country markers when place.country is empty
    if expected_country and not place_country:
        addr = str(place.get("formatted_address") or place.get("address") or "").strip().lower()
        if addr:
            parts = [p.strip() for p in addr.split(",") if p.strip()]
            if parts:
                tail = normalize_country_name(parts[-1])
                known_countries = set(_COUNTRY_ALIASES.values())
                if tail in known_countries and tail != expected_country:
                    return False, f"address_country_mismatch:{tail}!={expected_country}"

    dest_coords = _coords_from_item(dest)
    if dest_coords is not None:
        dist_km = haversine_km(dest_coords[0], dest_coords[1], place_coords[0], place_coords[1])
        if dist_km > max_radius_km:
            return False, f"out_of_bounds:{dist_km:.1f}km>{max_radius_km:.0f}km"

    # Optional state check only if far from center (> 35 km) to avoid rejecting valid border attractions
    expected_state = str(dest.get("state") or "").strip().lower()
    place_state = str(place.get("state") or "").strip().lower()
    if expected_state and place_state and expected_state != place_state:
        if dest_coords is not None:
            dist_km = haversine_km(dest_coords[0], dest_coords[1], place_coords[0], place_coords[1])
            if dist_km > 35.0:
                return False, f"state_mismatch:{place_state}!={expected_state}"

    return True, "ok"


def partition_places_by_destination(
    places: list[dict[str, Any]],
    destination_coords: dict[str, Any] | None,
    *,
    expected_city: str = "",
    max_radius_km: float = 80.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split candidate places into (valid_places, rejected_places) with rejection reasons."""
    valid: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for place in places or []:
        ok, reason = validate_place_in_destination(
            place,
            destination_coords,
            expected_city=expected_city,
            max_radius_km=max_radius_km,
        )
        if ok:
            valid.append(place)
        else:
            rejected.append(
                {
                    "name": place.get("name", ""),
                    "place_id": place.get("place_id", ""),
                    "country": place.get("country", ""),
                    "formatted_address": place.get("formatted_address") or place.get("address") or "",
                    "reason": reason,
                }
            )
    return valid, rejected
