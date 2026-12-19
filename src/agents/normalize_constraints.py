"""Deterministic constraint normalization node with IATA city resolution."""

from __future__ import annotations

from functools import lru_cache
import time
from typing import Any

from langchain_core.messages import AIMessage

from src.budget_engine import normalize_constraints_data
from src.llm import logger
from src.state import TravelState

# Major city/country-hub aliases where city name differs from airport city or has multiple airports.
CITY_PRIMARY_IATA = {
    "goa": "GOI",
    "delhi": "DEL",
    "new delhi": "DEL",
    "mumbai": "BOM",
    "bombay": "BOM",
    "bangalore": "BLR",
    "bengaluru": "BLR",
    "hyderabad": "HYD",
    "chennai": "MAA",
    "kolkata": "CCU",
    "kadapa": "CDP",
    "dhaka": "DAC",
    "bangladesh": "DAC",
    "dubai": "DXB",
    "tokyo": "NRT",
    "japan": "NRT",
    "osaka": "KIX",
    "bangkok": "BKK",
    "thailand": "BKK",
    "singapore": "SIN",
    "jaipur": "JAI",
    "kochi": "COK",
    "kerala": "COK",
    "munnar": "COK",
    "london": "LHR",
    "paris": "CDG",
    "new york": "JFK",
    "bali": "DPS",
}


@lru_cache(maxsize=1)
def _city_iata_index() -> dict[str, str]:
    index = dict(CITY_PRIMARY_IATA)
    try:
        import airportsdata

        for code, info in airportsdata.load("IATA").items():
            city = str(info.get("city") or "").strip().lower()
            if city and city not in index:
                index[city] = code
    except Exception:
        pass
    return index


def resolve_city_iata(place_name: str, existing_iata: str = "") -> str:
    """Resolve a 3-letter IATA code cleanly when the LLM did not supply one."""
    code = (existing_iata or "").strip().upper()
    if len(code) == 3 and code.isalpha():
        return code
    place = (place_name or "").strip().lower()
    if not place:
        return ""
    idx = _city_iata_index()
    if place in idx:
        return idx[place]
    for token in place.replace(",", " ").split():
        if token in idx:
            return idx[token]
    return ""


def normalize_constraints_node(state: TravelState) -> dict[str, Any]:
    """Validate and normalize dates, nights, travelers, budget, currency, and IATA codes."""
    started = time.perf_counter()
    normalized = normalize_constraints_data(
        user_query=state.get("user_query", ""),
        raw_constraints=state.get("trip_constraints"),
    )
    if not normalized.get("origin_iata"):
        normalized["origin_iata"] = resolve_city_iata(normalized.get("origin", ""))
    if not normalized.get("destination_iata"):
        cities = normalized.get("cities") or []
        dest_for_iata = cities[0] if cities else normalized.get("destination", "")
        normalized["destination_iata"] = resolve_city_iata(dest_for_iata)

    logger.info(
        "[normalize_constraints] nights=%s days=%s travelers=%s budget=%s %s iata=%s->%s in %.2fs",
        normalized.get("nights"),
        normalized.get("calendar_days"),
        normalized.get("travelers_count"),
        normalized.get("budget_amount"),
        normalized.get("currency"),
        normalized.get("origin_iata") or "-",
        normalized.get("destination_iata") or "-",
        time.perf_counter() - started,
    )
    return {
        "normalized_constraints": normalized,
        "messages": [AIMessage(content="Trip constraints normalized.")],
    }
