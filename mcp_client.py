from datetime import datetime, timezone
import asyncio
import logging
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import certifi
import requests
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient


# =========================================================
# Environment setup
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Support both environment-variable names.
AVIATION_STACK_API_KEY = (
    os.getenv("AVIATION_STACK_API_KEY")
    or os.getenv("AVIATIONSTACK_API_KEY")
)

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")

WEATHER_SERVER_PATH = BASE_DIR / "custom_weather_mcp_server.py"
MCP_TIMEOUT_SECONDS = float(os.getenv("MCP_TIMEOUT_SECONDS", "30"))


def _resolve_uvx_command() -> str:
    """Find uvx in PATH or alongside the active Python executable."""
    found = shutil.which("uvx")
    if found:
        return found
    for name in ("uvx.exe", "uvx"):
        candidate = Path(sys.executable).with_name(name)
        if candidate.is_file():
            return str(candidate)
    return "uvx"


UVX_COMMAND = _resolve_uvx_command()


logger = logging.getLogger("tripmate.mcp")


def _sanitize_error_message(message: str) -> str:
    """Redact API keys and passwords from URLs or error strings before surfacing them."""
    return re.sub(
        r"((?:tavilyApiKey|appid|access_key|api_key|apikey|password)=)[^&\s'\"]+",
        r"\1***",
        message,
        flags=re.IGNORECASE,
    )


def _require_env(name: str, value: str | None) -> str:
    """Return an environment value or raise a readable setup error."""

    if not value:
        raise RuntimeError(
            f"{name} is missing. "
            f"Add {name}=your_key to the project .env file."
        )

    return value


def _subprocess_env(**updates: str | None) -> dict[str, str]:
    """
    Preserve the current Windows/Conda environment and add MCP API keys.
    """

    env = os.environ.copy()

    for key, value in updates.items():
        if value:
            env[key] = value

    return env


# =========================================================
# LLM
# =========================================================

llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=_require_env("GROQ_API_KEY", GROQ_API_KEY),
)


# =========================================================
# MCP client
# =========================================================

client = MultiServerMCPClient(
    {
        "tavily": {
            "transport": "streamable_http",
            "url": (
                "https://mcp.tavily.com/mcp/"
                f"?tavilyApiKey={TAVILY_API_KEY or ''}"
            ),
        },

        "aviationstack": {
            "transport": "stdio",
            "command": UVX_COMMAND,
            "args": [
                "aviationstack-mcp",
            ],
            "env": _subprocess_env(
                AVIATION_STACK_API_KEY=AVIATION_STACK_API_KEY,
            ),
        },

        "weather": {
            "transport": "stdio",

            # Uses the Python executable from the active Conda environment.
            "command": sys.executable,

            # Uses the weather server inside the current project folder.
            "args": [
                str(WEATHER_SERVER_PATH),
            ],

            "env": _subprocess_env(
                OPENWEATHER_API_KEY=OPENWEATHER_API_KEY,
            ),
        },
    }
)


async def _get_server_tool(
    server_name: str,
    tool_name: str,
):
    """
    Load one tool from one MCP server.

    This prevents a broken weather or AviationStack server from
    crashing an unrelated Tavily request.
    """

    if server_name == "tavily":
        _require_env(
            "TAVILY_API_KEY",
            TAVILY_API_KEY,
        )

    elif server_name == "aviationstack":
        _require_env(
            "AVIATION_STACK_API_KEY",
            AVIATION_STACK_API_KEY,
        )

        if not Path(UVX_COMMAND).is_file() and shutil.which(UVX_COMMAND) is None:
            raise RuntimeError(
                "uvx was not found. Install uv, reopen the terminal, "
                "activate the travel environment, and run "
                "`uvx --version`."
            )

    elif server_name == "weather":
        _require_env(
            "OPENWEATHER_API_KEY",
            OPENWEATHER_API_KEY,
        )

        if not WEATHER_SERVER_PATH.is_file():
            raise FileNotFoundError(
                f"Weather MCP server not found: "
                f"{WEATHER_SERVER_PATH}"
            )

    # Important: load only the requested MCP server.
    try:
        tools = await asyncio.wait_for(
            client.get_tools(server_name=server_name),
            timeout=MCP_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        raise RuntimeError(
            f"MCP server '{server_name}' timed out after {MCP_TIMEOUT_SECONDS}s."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"MCP server '{server_name}' failed: "
            f"{_sanitize_error_message(str(exc))}"
        ) from exc

    tool = next(
        (
            item
            for item in tools
            if item.name == tool_name
        ),
        None,
    )

    if tool is None:
        available_tools = (
            ", ".join(
                sorted(item.name for item in tools)
            )
            or "none"
        )

        raise RuntimeError(
            f"MCP tool '{tool_name}' was not found "
            f"on server '{server_name}'. "
            f"Available tools: {available_tools}"
        )

    return tool


# =========================================================
# MCP connection test
# =========================================================

async def get_all_tools() -> None:
    """
    Test every MCP server independently.

    One failed server will not stop the remaining tests.
    """

    for server_name in (
        "tavily",
        "aviationstack",
        "weather",
    ):
        try:
            tools = await client.get_tools(
                server_name=server_name,
            )

            tool_names = (
                ", ".join(
                    tool.name
                    for tool in tools
                )
                or "no tools"
            )

            print(
                f"{server_name}: OK -> {tool_names}"
            )

        except Exception as exc:
            print(
                f"{server_name}: FAILED -> "
                f"{type(exc).__name__}: {_sanitize_error_message(str(exc))}"
            )


async def _invoke_tool(tool, args: dict[str, Any], server_name: str):
    """Invoke an MCP tool with a bounded timeout, latency logging, and sanitized errors."""
    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            tool.ainvoke(args),
            timeout=MCP_TIMEOUT_SECONDS,
        )
        elapsed = time.perf_counter() - started
        logger.info("MCP [%s.%s] completed in %.2fs", server_name, tool.name, elapsed)
        return result
    except asyncio.TimeoutError as exc:
        elapsed = time.perf_counter() - started
        logger.warning("MCP [%s.%s] timed out after %.2fs", server_name, tool.name, elapsed)
        raise RuntimeError(
            f"MCP tool '{tool.name}' on '{server_name}' timed out after {MCP_TIMEOUT_SECONDS}s."
        ) from exc
    except Exception as exc:
        elapsed = time.perf_counter() - started
        safe_err = _sanitize_error_message(str(exc))
        logger.warning("MCP [%s.%s] failed in %.2fs: %s", server_name, tool.name, elapsed, safe_err)
        raise RuntimeError(
            f"MCP tool '{tool.name}' on '{server_name}' failed: {safe_err}"
        ) from exc


# =========================================================
# Tavily MCP
# =========================================================

async def tavily_mcp_search(query: str):
    search_tool = await _get_server_tool(
        "tavily",
        "tavily_search",
    )

    return await _invoke_tool(
        search_tool,
        {"query": query},
        "tavily",
    )


# =========================================================
# AviationStack MCP
# =========================================================

async def aviation_mcp_call(
    tool_name: str,
    tool_args: dict[str, Any] | None = None,
):
    aviation_tool = await _get_server_tool(
        "aviationstack",
        tool_name,
    )

    return await _invoke_tool(
        aviation_tool,
        tool_args or {},
        "aviationstack",
    )


# =========================================================
# Weather MCP
# =========================================================

async def weather_mcp_search(city: str):
    weather_tool = await _get_server_tool(
        "weather",
        "get_current_weather",
    )

    return await _invoke_tool(
        weather_tool,
        {"city": city},
        "weather",
    )


async def forecast_mcp_search(city: str):
    forecast_tool = await _get_server_tool(
        "weather",
        "get_forecast",
    )

    return await _invoke_tool(
        forecast_tool,
        {"city": city},
        "weather",
    )


# =========================================================
# Destination extractor
# =========================================================

def extract_destination(query: str) -> str:
    prompt = f"""
Extract only the destination city or country from the travel request.

Travel request:
{query}

Return only the destination name.
Do not add any explanation.
"""

    response = llm.invoke(prompt)

    destination = str(
        response.content
    ).strip()

    if not destination:
        raise ValueError(
            "The destination could not be extracted."
        )

    return destination


# =========================================================
# Live Flight Pricing (SerpApi Google Flights) + Deep Links
# =========================================================

def build_booking_links(
    origin: str,
    destination: str,
    departure_date: str = "",
    return_date: str = "",
) -> dict[str, str]:
    """Build pre-filled search links for Google Flights and Booking.com."""
    dest_q = quote_plus(destination or "travel")
    origin_q = quote_plus(origin or "")
    flight_query = f"Flights from {origin_q} to {dest_q}" if origin_q else f"Flights to {dest_q}"
    if departure_date:
        flight_query += f" on {departure_date}"
    if return_date:
        flight_query += f" returning {return_date}"

    return {
        "google_flights": f"https://www.google.com/travel/flights?q={quote_plus(flight_query)}",
        "booking_hotels": f"https://www.booking.com/searchresults.html?ss={dest_q}",
    }


def search_live_flight_prices(
    origin_iata: str,
    destination_iata: str,
    departure_date: str,
    return_date: str = "",
    currency: str = "USD",
) -> dict[str, Any]:
    """Fetch live Google Flights fares via SerpApi when configured."""
    if not SERPAPI_API_KEY:
        return {
            "available": False,
            "reason": "SERPAPI_API_KEY is not configured.",
            "flights": [],
        }

    origin_code = (origin_iata or "").strip().upper()
    dest_code = (destination_iata or "").strip().upper()
    dep_date = (departure_date or "").strip()
    ret_date = (return_date or "").strip()
    curr = (currency or "USD").strip().upper()

    if len(origin_code) != 3 or len(dest_code) != 3 or not dep_date:
        return {
            "available": False,
            "reason": "Origin/destination IATA codes and departure_date (YYYY-MM-DD) are required for live fares.",
            "flights": [],
        }

    params: dict[str, Any] = {
        "engine": "google_flights",
        "departure_id": origin_code,
        "arrival_id": dest_code,
        "outbound_date": dep_date,
        "currency": curr,
        "hl": "en",
        "api_key": SERPAPI_API_KEY,
    }
    if ret_date:
        params["return_date"] = ret_date
    else:
        params["type"] = "2"  # One-way

    started = time.perf_counter()
    try:
        resp = requests.get(
            "https://serpapi.com/search.json",
            params=params,
            timeout=MCP_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        logger.warning(
            "Live flight price lookup failed in %.2fs: %s",
            time.perf_counter() - started,
            _sanitize_error_message(str(exc)),
        )
        return {
            "available": False,
            "reason": "Live flight price lookup failed.",
            "flights": [],
        }

    raw_flights = (data.get("best_flights") or []) + (data.get("other_flights") or [])
    summarized = []
    for item in raw_flights[:5]:
        legs = item.get("flights") or []
        airlines = sorted({leg.get("airline", "") for leg in legs if leg.get("airline")})
        flight_numbers = [leg.get("flight_number", "") for leg in legs if leg.get("flight_number")]
        dep_time = legs[0].get("departure_airport", {}).get("time", "") if legs else ""
        arr_time = legs[-1].get("arrival_airport", {}).get("time", "") if legs else ""
        summarized.append(
            {
                "price": item.get("price"),
                "currency": curr,
                "trip_type": "round_trip" if ret_date else "one_way",
                "total_duration_min": item.get("total_duration"),
                "stops": max(0, len(legs) - 1),
                "airlines": airlines,
                "flight_numbers": flight_numbers,
                "departure_time": dep_time,
                "arrival_time": arr_time,
            }
        )

    logger.info(
        "SerpApi Google Flights (%s->%s, %s) returned %d options in %.2fs",
        origin_code,
        dest_code,
        curr,
        len(summarized),
        time.perf_counter() - started,
    )
    return {
        "available": bool(summarized),
        "source": "serpapi_google_flights",
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "route": f"{origin_code} -> {dest_code}",
        "currency": curr,
        "departure_date": dep_date,
        "return_date": ret_date,
        "flights": summarized,
    }


def search_live_hotel_prices(
    destination: str,
    check_in_date: str,
    check_out_date: str,
    adults: int = 2,
    currency: str = "USD",
) -> dict[str, Any]:
    """Fetch live Google Hotels rates via SerpApi when configured."""
    if not SERPAPI_API_KEY:
        return {
            "available": False,
            "reason": "SERPAPI_API_KEY is not configured.",
            "hotels": [],
        }

    dest = (destination or "").strip()
    in_date = (check_in_date or "").strip()
    out_date = (check_out_date or "").strip()
    curr = (currency or "USD").strip().upper()

    if not dest or not in_date or not out_date:
        return {
            "available": False,
            "reason": "Destination, check_in_date, and check_out_date are required for live hotel prices.",
            "hotels": [],
        }

    params: dict[str, Any] = {
        "engine": "google_hotels",
        "q": f"Hotels in {dest}",
        "check_in_date": in_date,
        "check_out_date": out_date,
        "adults": max(1, int(adults or 2)),
        "currency": curr,
        "hl": "en",
        "api_key": SERPAPI_API_KEY,
    }

    started = time.perf_counter()
    try:
        resp = requests.get(
            "https://serpapi.com/search.json",
            params=params,
            timeout=MCP_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        logger.warning(
            "Live hotel price lookup failed in %.2fs: %s",
            time.perf_counter() - started,
            _sanitize_error_message(str(exc)),
        )
        return {
            "available": False,
            "reason": "Live hotel price lookup failed.",
            "hotels": [],
        }

    props = data.get("properties") or []
    summarized = []
    for prop in props[:5]:
        rate_info = prop.get("rate_per_night") or {}
        total_info = prop.get("total_rate") or {}
        summarized.append(
            {
                "name": prop.get("name"),
                "type": prop.get("type"),
                "rate_per_night": rate_info.get("extracted_lowest") or rate_info.get("lowest"),
                "total_rate": total_info.get("extracted_lowest") or total_info.get("lowest"),
                "currency": curr,
                "rating": prop.get("overall_rating"),
                "reviews": prop.get("reviews"),
                "link": prop.get("link"),
            }
        )

    logger.info(
        "SerpApi Google Hotels (%s, %s->%s, %s) returned %d options in %.2fs",
        dest,
        in_date,
        out_date,
        curr,
        len(summarized),
        time.perf_counter() - started,
    )
    return {
        "available": bool(summarized),
        "source": "serpapi_google_hotels",
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "destination": dest,
        "check_in_date": in_date,
        "check_out_date": out_date,
        "adults": max(1, int(adults or 2)),
        "currency": curr,
        "hotels": summarized,
    }