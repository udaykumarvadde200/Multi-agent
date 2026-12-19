"""Weather specialist agent: date-aware live 5-day forecast vs. seasonal climate search."""

from __future__ import annotations

import asyncio
from datetime import date, datetime
import time
from typing import Any

from langchain_core.messages import AIMessage

from src.llm import logger, register_default, resolve_dep
from src.mcp_client import extract_destination, forecast_mcp_search, tavily_mcp_search, weather_mcp_search
from src.state import TravelState
from src.travel_apis import get_openweather_current, get_openweather_forecast, search_tavily

register_default("extract_destination", extract_destination)
register_default("weather_mcp_search", weather_mcp_search)
register_default("forecast_mcp_search", forecast_mcp_search)
register_default("get_openweather_current", get_openweather_current)
register_default("get_openweather_forecast", get_openweather_forecast)


def _days_until_departure(departure_date: str) -> tuple[int | None, str]:
    """Return (days_away, month_name) for a YYYY-MM-DD departure date, or (None, '')."""
    raw = (departure_date or "").strip()
    if not raw:
        return None, ""
    try:
        dep = datetime.strptime(raw, "%Y-%m-%d").date()
        return (dep - date.today()).days, dep.strftime("%B")
    except ValueError:
        return None, ""


def weather_agent(state: TravelState) -> dict[str, Any]:
    """Fetch live OpenWeather forecast (<=5 days) or seasonal guidance via Tavily (>5 days)."""
    started = time.perf_counter()
    constraints = state.get("normalized_constraints") or state.get("trip_constraints") or {}
    city = (constraints.get("destination") or "").strip() or "the destination"
    days_away, month_name = _days_until_departure(constraints.get("departure_date", ""))
    llm_calls = 0

    extract_fn = resolve_dep("extract_destination", extract_destination)
    tav_sdk_fn = resolve_dep("search_tavily", search_tavily)
    tav_mcp_fn = resolve_dep("tavily_mcp_search", tavily_mcp_search)
    w_mcp_fn = resolve_dep("weather_mcp_search", weather_mcp_search)
    f_mcp_fn = resolve_dep("forecast_mcp_search", forecast_mcp_search)
    ow_cur_fn = resolve_dep("get_openweather_current", get_openweather_current)
    ow_fc_fn = resolve_dep("get_openweather_forecast", get_openweather_forecast)

    try:
        if city == "the destination":
            city = extract_fn(state["user_query"])
            llm_calls = 1

        if days_away is not None and days_away > 5:
            climate_query = (
                f"{city} weather climate average temperature rainfall in {month_name}"
            )
            tavily_climate = tav_sdk_fn(climate_query, max_results=5)
            seasonal_data = (
                tavily_climate["results"]
                if tavily_climate.get("available")
                else asyncio.run(tav_mcp_fn(climate_query))
            )
            weather_results = (
                f"Seasonal Climate Guidance for {city} in {month_name} "
                f"(departure is {days_away} days away; live short-term forecasts "
                f"are only available within 5 days of departure):\n"
                f"{seasonal_data}"
            )
            logger.info(
                "[weather_agent] seasonal mode (%s, +%dd) in %.2fs",
                month_name,
                days_away,
                time.perf_counter() - started,
            )
        else:
            try:
                async def _fetch_weather_and_forecast():
                    return await asyncio.gather(
                        w_mcp_fn(city),
                        f_mcp_fn(city),
                    )

                weather_data, forecast_data = asyncio.run(_fetch_weather_and_forecast())
            except Exception:
                curr_res = ow_cur_fn(city)
                fc_res = ow_fc_fn(city)
                if not curr_res.get("available") and not fc_res.get("available"):
                    raise RuntimeError("OpenWeatherMap current and forecast lookups failed.")
                weather_data = curr_res.get("weather") or curr_res
                forecast_data = fc_res.get("entries", [])[:8] or fc_res
            weather_results = f"""
Current Weather:
{weather_data}

Forecast:
{forecast_data}
"""
            logger.info(
                "[weather_agent] live forecast mode in %.2fs",
                time.perf_counter() - started,
            )

    except Exception as exc:
        logger.warning("[weather_agent] fallback used: %s", type(exc).__name__)
        weather_results = (
            f"Live weather information for {city} "
            "is temporarily unavailable. Give general "
            f"{month_name + ' ' if month_name else ''}seasonal guidance and advise the traveler "
            "to verify the forecast before departure."
        )

    return {
        "weather_results": weather_results,
        "messages": [AIMessage(content="Weather information processed.")],
        "llm_calls": llm_calls,
    }
