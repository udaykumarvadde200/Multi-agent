from datetime import datetime, timezone
import asyncio
import logging
import os
import random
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

BASE_DIR = Path(__file__).resolve().parent.parent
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
PARALLEL_API_KEY = os.getenv("PARALLEL_API_KEY")

WEATHER_SERVER_PATH = Path(__file__).resolve().parent / "custom_weather_mcp_server.py"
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

MAX_RETRY_ATTEMPTS = 3
RETRYABLE_HTTP_STATUSES = {429, 500, 502, 503, 504}
NON_RETRYABLE_HTTP_STATUSES = {400, 401, 403, 404}
MAX_RETRY_AFTER_SECONDS = 5.0


def _retry_delay(attempt: int, retry_after: str | None = None) -> float:
    """Compute bounded exponential backoff with jitter, respecting Retry-After when valid."""
    if retry_after:
        try:
            parsed = float(retry_after.strip())
            if parsed >= 0:
                return min(parsed, MAX_RETRY_AFTER_SECONDS)
        except ValueError:
            pass
    base = 0.4 * (2 ** attempt)
    return min(base + random.uniform(0.0, 0.2), MAX_RETRY_AFTER_SECONDS)


def _is_transient_mcp_error(exc: Exception) -> bool:
    """Return True only for transient MCP transport/timeout/rate-limit errors."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError, OSError)):
        return True
    msg = str(exc).lower()
    if "openweather request failed" in msg:
        return False
    if any(f" {code}" in msg or f"status {code}" in msg for code in NON_RETRYABLE_HTTP_STATUSES):
        return False
    return any(token in msg for token in ("429", "502", "503", "504", "timed out", "timeout", "temporarily unavailable", "connection"))


def _request_json_with_retry(
    url: str,
    params: dict[str, Any] | None = None,
    timeout_seconds: float = 30.0,
    service_name: str = "HTTP",
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Perform a read-only HTTP JSON request with bounded retries on transient errors."""
    last_exc: Exception | None = None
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
            last_exc = exc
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
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"{service_name} request failed unexpectedly.")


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


_SAFE_SUBPROCESS_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "PYTHONIOENCODING",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
)


def _subprocess_env(**updates: str | None) -> dict[str, str]:
    """Pass only minimal runtime env vars and the server's own API key to MCP subprocesses."""
    env = {
        key: os.environ[key]
        for key in _SAFE_SUBPROCESS_ENV_KEYS
        if key in os.environ and os.environ[key]
    }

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

    # Important: load only the requested MCP server (with bounded transient retries).
    tools = None
    for attempt in range(MAX_RETRY_ATTEMPTS):
        try:
            tools = await asyncio.wait_for(
                client.get_tools(server_name=server_name),
                timeout=MCP_TIMEOUT_SECONDS,
            )
            break
        except Exception as exc:
            if _is_transient_mcp_error(exc) and attempt < MAX_RETRY_ATTEMPTS - 1:
                delay = _retry_delay(attempt)
                logger.warning(
                    "MCP [%s] get_tools transient error (%s); retrying in %.2fs (attempt %d/%d)",
                    server_name,
                    type(exc).__name__,
                    delay,
                    attempt + 1,
                    MAX_RETRY_ATTEMPTS,
                )
                await asyncio.sleep(delay)
                continue
            if isinstance(exc, asyncio.TimeoutError):
                raise RuntimeError(
                    f"MCP server '{server_name}' timed out after {MCP_TIMEOUT_SECONDS}s."
                ) from exc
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


async def _invoke_tool(
    tool,
    args: dict[str, Any],
    server_name: str,
    idempotent: bool = True,
):
    """Invoke an MCP tool with bounded timeout, optional idempotent retries, and sanitized errors."""
    started = time.perf_counter()
    max_attempts = MAX_RETRY_ATTEMPTS if idempotent else 1

    for attempt in range(max_attempts):
        try:
            result = await asyncio.wait_for(
                tool.ainvoke(args),
                timeout=MCP_TIMEOUT_SECONDS,
            )
            elapsed = time.perf_counter() - started
            logger.info("MCP [%s.%s] completed in %.2fs", server_name, tool.name, elapsed)
            return result
        except Exception as exc:
            if idempotent and _is_transient_mcp_error(exc) and attempt < max_attempts - 1:
                delay = _retry_delay(attempt)
                logger.warning(
                    "MCP [%s.%s] transient error (%s); retrying in %.2fs (attempt %d/%d)",
                    server_name,
                    tool.name,
                    type(exc).__name__,
                    delay,
                    attempt + 1,
                    max_attempts,
                )
                await asyncio.sleep(delay)
                continue

            elapsed = time.perf_counter() - started
            if isinstance(exc, asyncio.TimeoutError):
                logger.warning("MCP [%s.%s] timed out after %.2fs", server_name, tool.name, elapsed)
                raise RuntimeError(
                    f"MCP tool '{tool.name}' on '{server_name}' timed out after {MCP_TIMEOUT_SECONDS}s."
                ) from exc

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


DEFAULT_USD_INR_RATE = float(os.getenv("USD_INR_RATE", "85"))


def _normalize_price_currency(
    amount: Any,
    source_currency: str,
    target_currency: str,
) -> tuple[Any, str]:
    """Convert numeric amount between USD and INR when tool currency differs from target."""
    if amount is None:
        return None, target_currency
    src = (source_currency or target_currency or "INR").strip().upper()
    tgt = (target_currency or src or "INR").strip().upper()
    if src == tgt:
        return amount, tgt
    try:
        numeric = float(str(amount).replace(",", "").strip())
    except (TypeError, ValueError):
        return amount, src
    if src == "USD" and tgt == "INR":
        return round(numeric * DEFAULT_USD_INR_RATE, 2), "INR"
    if src == "INR" and tgt == "USD":
        return round(numeric / DEFAULT_USD_INR_RATE, 2), "USD"
    return amount, src


def search_live_flight_prices(
    origin_iata: str,
    destination_iata: str,
    departure_date: str,
    return_date: str = "",
    currency: str = "INR",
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
        data = _request_json_with_retry(
            "https://serpapi.com/search.json",
            params=params,
            timeout_seconds=MCP_TIMEOUT_SECONDS,
            service_name="SerpApi Google Flights",
        )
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
    resp_currency = (
        (data.get("search_parameters") or {}).get("currency") or curr
    ).strip().upper()
    summarized = []
    for item in raw_flights[:5]:
        legs = item.get("flights") or []
        airlines = sorted({leg.get("airline", "") for leg in legs if leg.get("airline")})
        flight_numbers = [leg.get("flight_number", "") for leg in legs if leg.get("flight_number")]
        dep_time = legs[0].get("departure_airport", {}).get("time", "") if legs else ""
        arr_time = legs[-1].get("arrival_airport", {}).get("time", "") if legs else ""
        norm_price, norm_curr = _normalize_price_currency(item.get("price"), resp_currency, curr)
        summarized.append(
            {
                "price": norm_price,
                "currency": norm_curr,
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


def search_parallel_flight_prices(
    origin: str,
    destination: str,
    departure_date: str = "",
    return_date: str = "",
    currency: str = "INR",
) -> dict[str, Any]:
    """Search live web pages for current flight prices via Parallel Search (/v1/search)."""
    if not PARALLEL_API_KEY:
        return {
            "available": False,
            "reason": "PARALLEL_API_KEY is not configured.",
            "results": [],
        }

    orig = (origin or "").strip()
    dest = (destination or "").strip()
    if not dest:
        return {
            "available": False,
            "reason": "Destination is required for Parallel flight price search.",
            "results": [],
        }

    dep = (departure_date or "").strip()
    ret = (return_date or "").strip()
    curr = (currency or "INR").strip().upper()
    route = f"{orig} to {dest}" if orig else dest
    date_part = f"on {dep}" if dep else "current prices"
    trip_part = f"round trip returning {ret}" if ret else "flight ticket prices"

    objective = (
        f"Find current {curr} airfare and airline ticket prices for flights {route} "
        f"{date_part} {trip_part}."
    ).strip()
    queries = [
        f"flights {route} ticket price {curr}",
        f"{route} airfare {dep or 'cheapest airlines'}".strip(),
    ]

    started = time.perf_counter()
    try:
        data = _request_json_with_retry(
            "https://api.parallel.ai/v1/search",
            timeout_seconds=MCP_TIMEOUT_SECONDS,
            service_name="Parallel Search Flights",
            method="POST",
            headers={
                "x-api-key": PARALLEL_API_KEY,
                "Content-Type": "application/json",
            },
            json_body={
                "objective": objective,
                "search_queries": queries,
                "mode": "fast",
            },
        )
    except requests.RequestException as exc:
        logger.warning(
            "Parallel flight price search failed in %.2fs: %s",
            time.perf_counter() - started,
            _sanitize_error_message(str(exc)),
        )
        return {
            "available": False,
            "reason": "Parallel flight price search failed.",
            "results": [],
        }

    raw_results = data.get("results") or []
    results = [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "publish_date": r.get("publish_date"),
            "excerpts": r.get("excerpts") or [],
        }
        for r in raw_results[:5]
    ]
    logger.info(
        "Parallel Search Flights (%s, %s) returned %d results in %.2fs",
        route,
        curr,
        len(results),
        time.perf_counter() - started,
    )
    return {
        "available": bool(results),
        "source": "parallel_search",
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "route": route,
        "currency": curr,
        "results": results,
        "warnings": data.get("warnings") or [],
    }


def search_live_hotel_prices(
    destination: str,
    check_in_date: str,
    check_out_date: str,
    adults: int = 2,
    currency: str = "INR",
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
        data = _request_json_with_retry(
            "https://serpapi.com/search.json",
            params=params,
            timeout_seconds=MCP_TIMEOUT_SECONDS,
            service_name="SerpApi Google Hotels",
        )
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
    resp_currency = (
        (data.get("search_parameters") or {}).get("currency") or curr
    ).strip().upper()
    summarized = []
    for prop in props[:5]:
        rate_info = prop.get("rate_per_night") or {}
        total_info = prop.get("total_rate") or {}
        raw_rate = rate_info.get("extracted_lowest") or rate_info.get("lowest")
        raw_total = total_info.get("extracted_lowest") or total_info.get("lowest")
        norm_rate, norm_curr = _normalize_price_currency(raw_rate, resp_currency, curr)
        norm_total, _ = _normalize_price_currency(raw_total, resp_currency, curr)
        summarized.append(
            {
                "name": prop.get("name"),
                "type": prop.get("type"),
                "rate_per_night": norm_rate,
                "total_rate": norm_total,
                "currency": norm_curr,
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