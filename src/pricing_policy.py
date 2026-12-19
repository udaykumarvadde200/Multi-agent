"""Currency-agnostic pricing sanity limits, FX conversion cache, and statistical outlier filtering."""

from __future__ import annotations

import os
import statistics
from typing import Any

from src.repositories import travel_cache
from src.travel_apis import get_exchange_rate

# Reference fallback USD conversion factors ONLY used when live FX lookup is offline.
# Override any rate or limit via environment variables in production.
_STATIC_USD_REF: dict[str, float] = {
    "USD": 1.0,
    "EUR": 0.92,
    "GBP": 0.79,
    "INR": 85.0,
    "AED": 3.67,
    "SGD": 1.34,
    "THB": 35.0,
    "JPY": 152.0,
    "BDT": 120.0,
    "AUD": 1.53,
    "CAD": 1.38,
    "MYR": 4.45,
}

# Single configurable USD-equivalent baseline policies (never duplicated per currency).
_ITEM_LIMITS_USD: dict[str, tuple[float, float]] = {
    "attraction_entry_fees": (
        float(os.getenv("MIN_SINGLE_ATTRACTION_FEE_USD", "0.10")),
        float(os.getenv("MAX_SINGLE_ATTRACTION_FEE_USD", "25.0")),
    ),
    "average_meal_cost": (
        float(os.getenv("MIN_DAILY_MEAL_COST_USD", "1.0")),
        float(os.getenv("MAX_DAILY_MEAL_COST_USD", "120.0")),
    ),
    "airport_to_hotel_taxi": (
        float(os.getenv("MIN_AIRPORT_TAXI_USD", "1.5")),
        float(os.getenv("MAX_AIRPORT_TAXI_USD", "180.0")),
    ),
    "daily_local_transport": (
        float(os.getenv("MIN_DAILY_TRANSPORT_USD", "1.5")),
        float(os.getenv("MAX_DAILY_TRANSPORT_USD", "200.0")),
    ),
}

MAX_ACTIVITIES_PER_PERSON_DAY_USD = float(os.getenv("MAX_ACTIVITIES_PER_PERSON_DAY_USD", "65.0"))
MAX_ACTIVITIES_CORE_RATIO = float(os.getenv("MAX_ACTIVITIES_CORE_RATIO", "2.5"))


def usd_to_currency_rate(target_currency: str, *, allow_live_fx: bool = False) -> tuple[float | None, str]:
    """Return USD -> target_currency rate via cache / optional live FX / static reference table."""
    curr = (target_currency or "INR").strip().upper()
    if curr == "USD":
        return 1.0, "identity"

    cache_key = f"fx:USD:{curr}"
    cached = travel_cache.get(cache_key)
    if isinstance(cached, dict) and cached.get("rate"):
        return float(cached["rate"]), str(cached.get("source") or "cache")

    if allow_live_fx:
        res = get_exchange_rate("USD", curr)
        if res.get("rate"):
            rate = float(res["rate"])
            travel_cache.set(cache_key, {"rate": rate, "source": res.get("source", "open_er_api")}, ttl_seconds=3600)
            return rate, str(res.get("source") or "open_er_api")

    if curr == "INR" and os.getenv("USD_INR_RATE"):
        try:
            env_r = float(os.getenv("USD_INR_RATE", "85"))
            if env_r > 0:
                return env_r, "env_usd_inr"
        except ValueError:
            pass

    if curr in _STATIC_USD_REF:
        return _STATIC_USD_REF[curr], "reference_fx"
    return None, "unknown_currency"


def item_bounds_in_currency(
    item_name: str,
    currency: str,
    *,
    allow_live_fx: bool = False,
) -> tuple[float, float] | None:
    """Convert configured USD-equivalent bounds for an item into target currency; return None if currency unknown."""
    usd_bounds = _ITEM_LIMITS_USD.get(item_name)
    if not usd_bounds:
        return None
    rate, _ = usd_to_currency_rate(currency, allow_live_fx=allow_live_fx)
    if rate is None or rate <= 0:
        return None
    return (round(usd_bounds[0] * rate, 2), round(usd_bounds[1] * rate, 2))


def max_single_attraction_fee(currency: str, *, allow_live_fx: bool = False) -> float | None:
    """Return max plausible single general-admission attraction fee in target currency."""
    bounds = item_bounds_in_currency("attraction_entry_fees", currency, allow_live_fx=allow_live_fx)
    return bounds[1] if bounds else None


def max_activities_per_person_day(currency: str, *, allow_live_fx: bool = False) -> float | None:
    """Return max plausible daily activities spend per traveler before flagging an outlier."""
    rate, _ = usd_to_currency_rate(currency, allow_live_fx=allow_live_fx)
    if rate is None or rate <= 0:
        return None
    return round(MAX_ACTIVITIES_PER_PERSON_DAY_USD * rate, 2)


def reject_price_outliers(
    values: list[float],
    *,
    modified_z_threshold: float = 3.5,
) -> tuple[list[float], list[float]]:
    """Filter extreme statistical outliers using Iglewicz-Hoaglin Modified Z-score (MAD) when >=4 observations exist.

    Unlike Tukey hinges on small samples (n=4 or n=5), MAD has a 50% breakdown point so a single
    extreme tour-package price cannot inflate Q3 and mask itself.
    """
    clean = sorted(float(v) for v in values if v is not None and v > 0)
    if len(clean) < 4:
        return clean, []

    med = statistics.median(clean)
    abs_devs = [abs(v - med) for v in clean]
    mad = statistics.median(abs_devs)
    scale = max(mad, abs(med) * 0.15)  # Prevent zero-MAD collapse on identical quotes
    if scale <= 0:
        return clean, []

    kept: list[float] = []
    dropped: list[float] = []
    for v in clean:
        mod_z = 0.6745 * abs(v - med) / scale
        if mod_z <= modified_z_threshold:
            kept.append(v)
        else:
            dropped.append(v)
    return (kept if kept else clean), dropped
