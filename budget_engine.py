from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re
from typing import Any


SUPPORTED_CURRENCIES = {
    "INR",
    "USD",
    "EUR",
    "GBP",
    "JPY",
    "BDT",
    "SGD",
    "AED",
    "THB",
    "AUD",
    "CAD",
}

OUTDATED_AIRLINES = {
    "goair",
    "go first",
    "kingfisher",
    "jet airways",
    "air sahara",
}

CURRENCY_ALIASES = {
    "₹": "INR",
    "RS": "INR",
    "RS.": "INR",
    "INR": "INR",
    "RUPEES": "INR",
    "$": "USD",
    "USD": "USD",
    "€": "EUR",
    "EUR": "EUR",
    "£": "GBP",
    "GBP": "GBP",
    "¥": "JPY",
    "JPY": "JPY",
    "৳": "BDT",
    "BDT": "BDT",
    "TAKA": "BDT",
    "SGD": "SGD",
    "AED": "AED",
    "THB": "THB",
    "AUD": "AUD",
    "CAD": "CAD",
}


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value
    cleaned = re.sub(r"[,\s]", "", str(value).strip())
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _quantize_money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _format_decimal(value: Decimal | None) -> str | None:
    if value is None:
        return None
    q = _quantize_money(value)
    if q == q.to_integral_value():
        return str(int(q))
    return str(q)


def normalize_currency(raw_currency: str | None, fallback_text: str = "") -> str | None:
    """Return a recognized ISO currency code or None if unrecognized/absent."""
    for candidate in (raw_currency or "", fallback_text or ""):
        text = candidate.strip()
        if not text:
            continue
        upper = text.upper()
        for code in SUPPORTED_CURRENCIES:
            if re.search(rf"\b{code}\b", upper):
                return code
        for symbol, code in CURRENCY_ALIASES.items():
            if symbol in text or re.search(rf"\b{re.escape(symbol)}\b", upper):
                return code
    return None


def parse_budget_amount_and_currency(
    raw_budget: Any,
    user_query: str = "",
) -> tuple[Decimal | None, str | None]:
    """Parse budget amount and currency from structured constraints or query text."""
    sources = [str(raw_budget or ""), user_query or ""]
    for src in sources:
        if not src.strip():
            continue
        # Match patterns like "150000 INR", "₹1,50,000", "2 lakhs", "$1500", "under 1500 USD"
        lakh_match = re.search(
            r"(?:₹|INR|BDT|৳)?\s*(\d+(?:[.,]\d+)?)\s*(?:lakhs?|lacs?)\b",
            src,
            re.IGNORECASE,
        )
        if lakh_match:
            num = _to_decimal(lakh_match.group(1))
            if num is not None and num >= 0:
                curr = normalize_currency(src)
                return num * Decimal("100000"), curr

        k_match = re.search(
            r"(?:(?:₹|\$|€|£|¥|INR|USD|EUR|GBP|BDT)\s*(\d+(?:[.,]\d+)?)\s*k\b"
            r"|(?:under|budget|cap|max|within|limit|around)\s+(?:₹|\$|€|£|¥|৳)?\s*(\d+(?:[.,]\d+)?)\s*k\b"
            r"|(\d+(?:[.,]\d+)?)\s*k\s*(?:INR|USD|EUR|GBP|BDT|rupees|taka)\b)"
            r"(?!\s*(?:days?|nights?|weeks?|months?|hours?|friends?|travelers?|travellers?|people|persons?|adults?|guests?|pax|races?|km|miles?)\b)",
            src,
            re.IGNORECASE,
        )
        if k_match:
            raw_k = next((g for g in k_match.groups() if g is not None), "")
            num = _to_decimal(raw_k)
            if num is not None and num >= 0:
                curr = normalize_currency(k_match.group(0), src)
                return num * Decimal("1000"), curr

        for num_match in re.finditer(
            r"(?:(?:₹|\$|€|£|¥|৳|INR|USD|EUR|GBP|JPY|BDT|SGD|AED|THB)\s*(\d[\d,]*(?:\.\d+)?)"
            r"|(\d[\d,]*(?:\.\d+)?)\s*(?:INR|USD|EUR|GBP|JPY|BDT|SGD|AED|THB|rupees|taka)\b"
            r"|(?:under|budget|cap|max|within|limit|around)\s+(?:₹|\$|€|£|¥|৳)?\s*(\d[\d,]*(?:\.\d+)?))"
            r"(?!\s*(?:days?|nights?|weeks?|months?|hours?|friends?|travelers?|travellers?|people|persons?|adults?|guests?|pax|races?|km|miles?)\b)",
            src,
            re.IGNORECASE,
        ):
            raw_num = next((g for g in num_match.groups() if g is not None), "")
            num = _to_decimal(raw_num)
            if num is not None and num >= 0 and not re.match(r"^20\d{2}$", raw_num):
                return num, normalize_currency(num_match.group(0), src)

        if src == str(raw_budget or ""):
            plain_match = re.fullmatch(r"\s*(\d[\d,]*(?:\.\d+)?)\s*", src)
            if plain_match:
                num = _to_decimal(plain_match.group(1))
                if num is not None and num >= 0:
                    return num, normalize_currency(user_query)

    return None, normalize_currency(str(raw_budget or ""), user_query)


def parse_travelers_count(raw_count: Any, user_query: str = "") -> int | None:
    """Extract positive integer traveler count without silently defaulting ambiguous queries to 1."""
    if raw_count is not None and not isinstance(raw_count, bool):
        try:
            val = int(str(raw_count).strip())
            if val > 0:
                return val
        except ValueError:
            pass

    text = user_query or ""
    match = re.search(
        r"\b(\d+)\s+(?:friends?|travelers?|travellers?|people|persons?|adults?|guests?|pax)\b",
        text,
        re.IGNORECASE,
    )
    if match:
        val = int(match.group(1))
        if val > 0:
            return val

    if re.search(r"\b(?:solo\s+trip|just\s+me|myself\s+only|1\s+person)\b", text, re.IGNORECASE):
        return 1

    return None


def _parse_iso_date(raw_date: Any) -> date | None:
    text = str(raw_date or "").strip()
    if not text:
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        return None


def normalize_constraints_data(
    user_query: str,
    raw_constraints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically normalize and validate trip constraints."""
    raw = dict(raw_constraints or {})
    errors: list[str] = []

    dep_str = str(raw.get("departure_date") or "").strip() or None
    ret_str = str(raw.get("return_date") or "").strip() or None
    dep_date = _parse_iso_date(dep_str)
    ret_date = _parse_iso_date(ret_str)

    if dep_str and dep_date is None:
        errors.append(f"Invalid departure_date format: '{dep_str}' (expected YYYY-MM-DD).")
    if ret_str and ret_date is None:
        errors.append(f"Invalid return_date format: '{ret_str}' (expected YYYY-MM-DD).")

    nights: int | None = None
    calendar_days: int | None = None

    if dep_date and ret_date:
        delta = (ret_date - dep_date).days
        if delta <= 0:
            errors.append("return_date must be after departure_date.")
        else:
            nights = delta
            calendar_days = delta + 1
    elif not dep_date and not ret_date:
        dur_text = f"{raw.get('duration', '')} {user_query}"
        nights_m = re.search(r"\b(\d+)\s+nights?\b", dur_text, re.IGNORECASE)
        days_m = re.search(r"\b(\d+)[\s-]+days?\b", dur_text, re.IGNORECASE)
        if nights_m:
            n = int(nights_m.group(1))
            if n > 0:
                nights = n
                calendar_days = n + 1
        elif days_m:
            d = int(days_m.group(1))
            if d > 0:
                calendar_days = d
                nights = max(0, d - 1)

    travelers_count = parse_travelers_count(raw.get("travelers_count"), user_query)
    budget_amount, currency = parse_budget_amount_and_currency(raw.get("budget"), user_query)

    if budget_amount is not None and budget_amount < 0:
        errors.append("budget_amount must be non-negative.")
        budget_amount = None

    return {
        "destination": str(raw.get("destination") or "").strip(),
        "origin": str(raw.get("origin") or "").strip(),
        "origin_iata": str(raw.get("origin_iata") or "").strip().upper(),
        "destination_iata": str(raw.get("destination_iata") or "").strip().upper(),
        "departure_date": dep_date.isoformat() if dep_date else None,
        "return_date": ret_date.isoformat() if ret_date else None,
        "nights": nights,
        "calendar_days": calendar_days,
        "travelers_count": travelers_count,
        "budget_amount": _format_decimal(budget_amount),
        "currency": currency,
        "travel_style": str(raw.get("travel_style") or "").strip(),
        "special_preferences": list(raw.get("special_preferences") or []),
        "validation_errors": errors,
    }


def calculate_budget(
    cost_inputs: dict[str, Any],
    constraints: dict[str, Any],
    exchange_rates: dict[str, Decimal | str | float] | None = None,
) -> dict[str, Any]:
    """Deterministically calculate travel budget line items using Decimal arithmetic."""
    errors: list[str] = list(constraints.get("validation_errors") or [])
    missing: list[str] = []

    travelers = constraints.get("travelers_count")
    nights = constraints.get("nights")
    calendar_days = constraints.get("calendar_days")
    budget_cap = _to_decimal(constraints.get("budget_amount"))
    target_currency = constraints.get("currency") or normalize_currency(cost_inputs.get("currency"))
    cost_currency = normalize_currency(cost_inputs.get("currency")) or target_currency

    if travelers is None or int(travelers) <= 0:
        missing.append("travelers_count")
    if nights is None or int(nights) < 0:
        missing.append("nights")
    if calendar_days is None or int(calendar_days) <= 0:
        missing.append("calendar_days")

    flight_trip_type = str(cost_inputs.get("flight_trip_type") or "").strip().lower()
    if not flight_trip_type:
        missing.append("flight_trip_type")
    elif flight_trip_type == "one_way":
        errors.append("One-way flight cost supplied; round-trip flight cost is required.")
    elif flight_trip_type not in {"round_trip", "outbound_plus_return"}:
        errors.append(f"Unsupported flight_trip_type: '{flight_trip_type}'.")

    accommodation_basis = str(
        cost_inputs.get("accommodation_pricing_basis") or "per_room_per_night"
    ).strip().lower()

    flight_per_person = _to_decimal(cost_inputs.get("flight_per_person"))
    if flight_trip_type == "outbound_plus_return":
        outbound = _to_decimal(cost_inputs.get("outbound_flight_per_person"))
        ret_fare = _to_decimal(cost_inputs.get("return_flight_per_person"))
        if outbound is not None and outbound > 0 and ret_fare is not None and ret_fare > 0:
            flight_per_person = outbound + ret_fare
        else:
            missing.append("outbound_and_return_flight_per_person")

    hotel_rate = _to_decimal(cost_inputs.get("hotel_per_room_per_night"))
    rooms_needed = cost_inputs.get("rooms_needed")
    food_per_person_per_day = _to_decimal(cost_inputs.get("food_per_person_per_day"))
    local_transport_per_day = _to_decimal(cost_inputs.get("local_transport_per_day"))
    activities_total = _to_decimal(cost_inputs.get("activities_total"))

    if flight_per_person is None or flight_per_person <= 0:
        if "outbound_and_return_flight_per_person" not in missing:
            missing.append("flight_per_person")
    if hotel_rate is None or hotel_rate <= 0:
        missing.append("hotel_per_room_per_night")
    if accommodation_basis == "per_room_per_night" and (rooms_needed is None or int(rooms_needed) <= 0):
        missing.append("rooms_needed")
    if food_per_person_per_day is None or food_per_person_per_day <= 0:
        missing.append("food_per_person_per_day")
    if local_transport_per_day is None or local_transport_per_day <= 0:
        missing.append("local_transport_per_day")

    # Currency conversion check
    fx_rate = Decimal("1")
    if target_currency and cost_currency and target_currency != cost_currency:
        rate_key = f"{cost_currency}_{target_currency}"
        rates_map = exchange_rates or {}
        raw_rate = rates_map.get(rate_key)
        parsed_rate = _to_decimal(raw_rate)
        if parsed_rate is None or parsed_rate <= 0:
            errors.append(
                f"Currency mismatch: cost currency '{cost_currency}' cannot be compared to budget currency '{target_currency}' without an explicit exchange rate."
            )
        else:
            fx_rate = parsed_rate

    # Compute whatever known costs exist so we can flag immediate cap overruns even if incomplete.
    t_dec = Decimal(int(travelers)) if travelers and int(travelers) > 0 else None
    n_dec = Decimal(int(nights)) if nights is not None and int(nights) >= 0 else None
    d_dec = Decimal(int(calendar_days)) if calendar_days and int(calendar_days) > 0 else None
    r_dec = Decimal(int(rooms_needed)) if rooms_needed and int(rooms_needed) > 0 else None

    flight_total = (
        _quantize_money(flight_per_person * fx_rate * t_dec)
        if (flight_per_person is not None and flight_per_person > 0 and t_dec is not None)
        else None
    )
    if hotel_rate is not None and hotel_rate > 0 and n_dec is not None:
        if accommodation_basis == "total_property_per_night":
            hotel_total = _quantize_money(hotel_rate * fx_rate * n_dec)
        elif r_dec is not None:
            hotel_total = _quantize_money(hotel_rate * fx_rate * r_dec * n_dec)
        else:
            hotel_total = None
    else:
        hotel_total = None

    food_total = (
        _quantize_money(food_per_person_per_day * fx_rate * t_dec * d_dec)
        if (food_per_person_per_day is not None and food_per_person_per_day > 0 and t_dec is not None and d_dec is not None)
        else None
    )
    transport_total = (
        _quantize_money(local_transport_per_day * fx_rate * d_dec)
        if (local_transport_per_day is not None and local_transport_per_day > 0 and d_dec is not None)
        else None
    )
    act_total = _quantize_money((activities_total or Decimal("0")) * fx_rate)

    known_parts = [p for p in (flight_total, hotel_total, food_total, transport_total, act_total) if p is not None]
    known_subtotal = _quantize_money(sum(known_parts, Decimal("0"))) if known_parts else None

    if errors or missing:
        deficit = None
        remaining_buffer = None
        if budget_cap is not None and known_subtotal is not None:
            remaining_buffer = _quantize_money(budget_cap - known_subtotal)
            if known_subtotal > budget_cap:
                deficit = _quantize_money(known_subtotal - budget_cap)
        return {
            "currency": target_currency or cost_currency or "",
            "budget_cap": _format_decimal(budget_cap),
            "flight_total": _format_decimal(flight_total),
            "hotel_total": _format_decimal(hotel_total),
            "food_total": _format_decimal(food_total),
            "transport_total": _format_decimal(transport_total),
            "activities_total": _format_decimal(act_total),
            "grand_total": _format_decimal(known_subtotal),
            "per_person_total": _format_decimal(_quantize_money(known_subtotal / t_dec)) if (known_subtotal is not None and t_dec is not None) else None,
            "remaining_buffer": _format_decimal(remaining_buffer),
            "deficit": _format_decimal(deficit),
            "evidence_status": str(cost_inputs.get("evidence_status") or "estimated"),
            "missing_inputs": missing,
            "validation_errors": errors,
        }

    grand_total = _quantize_money(
        flight_total + hotel_total + food_total + transport_total + act_total
    )
    per_person_total = _quantize_money(grand_total / t_dec)

    remaining_buffer: Decimal | None = None
    deficit: Decimal | None = None
    if budget_cap is not None:
        remaining_buffer = _quantize_money(budget_cap - grand_total)
        if grand_total > budget_cap:
            deficit = _quantize_money(grand_total - budget_cap)

    return {
        "currency": target_currency or cost_currency or "",
        "budget_cap": _format_decimal(budget_cap),
        "flight_total": _format_decimal(flight_total),
        "hotel_total": _format_decimal(hotel_total),
        "food_total": _format_decimal(food_total),
        "transport_total": _format_decimal(transport_total),
        "activities_total": _format_decimal(act_total),
        "grand_total": _format_decimal(grand_total),
        "per_person_total": _format_decimal(per_person_total),
        "remaining_buffer": _format_decimal(remaining_buffer),
        "deficit": _format_decimal(deficit),
        "evidence_status": str(cost_inputs.get("evidence_status") or "estimated"),
        "missing_inputs": [],
        "validation_errors": [],
    }


def validate_budget(
    calc_result: dict[str, Any],
    constraints: dict[str, Any],
) -> dict[str, Any]:
    """Enforce budget constraints and return WITHIN_BUDGET, OVER_BUDGET, or INCOMPLETE."""
    errors = list(calc_result.get("validation_errors") or [])
    missing = list(calc_result.get("missing_inputs") or [])
    grand_total = _to_decimal(calc_result.get("grand_total"))
    budget_cap = _to_decimal(constraints.get("budget_amount") or calc_result.get("budget_cap"))

    if budget_cap is not None and grand_total is not None and grand_total > budget_cap and not errors:
        status = "OVER_BUDGET"
    elif errors or missing or grand_total is None:
        status = "INCOMPLETE"
    else:
        status = "WITHIN_BUDGET"

    return {
        **calc_result,
        "budget_status": status,
        "nights": constraints.get("nights"),
        "calendar_days": constraints.get("calendar_days"),
        "travelers_count": constraints.get("travelers_count"),
    }


def validate_airline_recommendations(text: str) -> list[str]:
    """Flag defunct/outdated airlines if recommended."""
    lower = (text or "").lower()
    issues: list[str] = []
    for airline in sorted(OUTDATED_AIRLINES):
        if re.search(rf"\b{re.escape(airline)}\b", lower):
            issues.append(f"Outdated/defunct airline referenced: '{airline}'.")
    return issues


def validate_arrival_schedule_conflict(
    arrival_hhmm: str,
    scheduled_activities: list[tuple[str, str]],
) -> list[str]:
    """Detect Day 1 activities scheduled before the flight's arrival time."""
    arr_m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", arrival_hhmm or "")
    if not arr_m:
        return []
    arr_minutes = int(arr_m.group(1)) * 60 + int(arr_m.group(2))
    conflicts: list[str] = []
    for activity_name, start_hhmm in scheduled_activities:
        act_m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", start_hhmm or "")
        if not act_m:
            continue
        act_minutes = int(act_m.group(1)) * 60 + int(act_m.group(2))
        if act_minutes < arr_minutes:
            conflicts.append(
                f"Schedule conflict: '{activity_name}' at {start_hhmm} is before flight arrival at {arrival_hhmm}."
            )
    return conflicts


def validate_market_verification(text: str) -> list[str]:
    """Flag market recommendations that lack verified operating-day confirmation."""
    lower = (text or "").lower()
    issues: list[str] = []
    if ("flea market" in lower or "night market" in lower) and "unverified" not in lower:
        issues.append("Market operating day/hours are unverified.")
    return issues


def validate_budget_line_items_sum(summary: dict[str, Any]) -> list[str]:
    """Verify that grand_total equals the exact Decimal sum of its line items."""
    grand_total = _to_decimal(summary.get("grand_total"))
    if grand_total is None:
        return []

    parts = [
        _to_decimal(summary.get("flight_total")) or Decimal("0"),
        _to_decimal(summary.get("hotel_total")) or Decimal("0"),
        _to_decimal(summary.get("food_total")) or Decimal("0"),
        _to_decimal(summary.get("transport_total")) or Decimal("0"),
        _to_decimal(summary.get("activities_total")) or Decimal("0"),
    ]
    expected = _quantize_money(sum(parts, Decimal("0")))
    if expected != _quantize_money(grand_total):
        return [
            f"Budget mismatch: grand_total ({grand_total}) != sum of line items ({expected})."
        ]
    return []


def validate_final_response_consistency(
    final_text: str,
    budget_summary: dict[str, Any] | None,
) -> list[str]:
    """Check that final LLM prose does not contradict deterministic budget status, totals, or airline validity."""
    issues: list[str] = []
    issues.extend(validate_airline_recommendations(final_text))

    if not budget_summary:
        return issues

    status = budget_summary.get("budget_status")
    text_lower = (final_text or "").lower()

    if status == "OVER_BUDGET":
        false_claims = (
            "within budget",
            "under budget",
            "stays comfortably under",
            "within your budget",
        )
        if any(phrase in text_lower for phrase in false_claims):
            issues.append("Final response claims plan is within budget despite OVER_BUDGET status.")

    grand_total = budget_summary.get("grand_total")
    if grand_total and status in {"OVER_BUDGET", "WITHIN_BUDGET"}:
        normalized_digits = re.sub(r"[, \u202f]", "", final_text or "")
        if str(grand_total) not in normalized_digits:
            issues.append(f"Final response omitted Python-calculated grand_total ({grand_total}).")

    return issues
