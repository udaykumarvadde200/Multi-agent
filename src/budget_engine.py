from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re
from typing import Any


SUPPORTED_CURRENCIES = (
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
)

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
    """Deterministically return the first recognized ISO currency code or None."""
    ordered_aliases = (
        ("₹", "INR"),
        ("RS.", "INR"),
        ("RS", "INR"),
        ("INR", "INR"),
        ("RUPEES", "INR"),
        ("$", "USD"),
        ("USD", "USD"),
        ("€", "EUR"),
        ("EUR", "EUR"),
        ("£", "GBP"),
        ("GBP", "GBP"),
        ("¥", "JPY"),
        ("JPY", "JPY"),
        ("৳", "BDT"),
        ("BDT", "BDT"),
        ("TAKA", "BDT"),
        ("SGD", "SGD"),
        ("AED", "AED"),
        ("THB", "THB"),
        ("AUD", "AUD"),
        ("CAD", "CAD"),
    )
    for candidate in (raw_currency or "", fallback_text or ""):
        text = candidate.strip()
        if not text:
            continue
        upper = text.upper()
        best_pos: int | None = None
        best_code: str | None = None
        for token, code in ordered_aliases:
            if token in {"₹", "$", "€", "£", "¥", "৳"}:
                idx = text.find(token)
            else:
                m = re.search(rf"\b{re.escape(token)}\b", upper)
                idx = m.start() if m else -1
            if idx != -1 and (best_pos is None or idx < best_pos):
                best_pos = idx
                best_code = code
        if best_code is not None:
            return best_code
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
            r"|(?:under|budget(?:\s*(?:of|is|:|=))?|cap(?:\s*(?:of|is|:|=))?|max(?:\s*(?:of|is|:|=))?|within|limit(?:\s*(?:of|is|:|=))?|around)\s+(?:₹|\$|€|£|¥|৳)?\s*(\d+(?:[.,]\d+)?)\s*k\b"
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
            r"|(?:under|budget(?:\s*(?:of|is|:|=))?|cap(?:\s*(?:of|is|:|=))?|max(?:\s*(?:of|is|:|=))?|within|limit(?:\s*(?:of|is|:|=))?|around)\s+(?:₹|\$|€|£|¥|৳)?\s*(\d[\d,]*(?:\.\d+)?))"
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


def parse_children_count(raw_count: Any, user_query: str = "") -> int:
    """Extract non-negative children count from structured constraints or query text."""
    if raw_count is not None and not isinstance(raw_count, bool):
        try:
            val = int(str(raw_count).strip())
            if val >= 0:
                return val
        except ValueError:
            pass
    m = re.search(r"\b(\d+)\s+(?:child|children|kids?)\b", user_query or "", re.IGNORECASE)
    if m:
        return max(0, int(m.group(1)))
    return 0


def parse_cities_list(raw_cities: Any, destination: str = "") -> tuple[str, list[str]]:
    """Normalize single or multi-city destination routes (e.g. 'Tokyo -> Kyoto -> Osaka')."""
    cities: list[str] = []
    if isinstance(raw_cities, list):
        for entry in raw_cities:
            c = str(entry.get("city") if isinstance(entry, dict) else entry or "").strip()
            if c and c.lower() not in {x.lower() for x in cities}:
                cities.append(c)

    raw_dest = (destination or "").strip()
    if not cities and raw_dest:
        parts = [p.strip() for p in re.split(r"\s*(?:->|→|–>|=>|/|;|\band\b)\s*", raw_dest) if p.strip()]
        if len(parts) > 1:
            for p in parts:
                if p.lower() not in {x.lower() for x in cities}:
                    cities.append(p)
        else:
            cities = [raw_dest]

    primary = cities[0] if cities else raw_dest
    return primary, cities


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
    today: date | None = None,
) -> dict[str, Any]:
    """Deterministically normalize and validate trip constraints."""
    raw = dict(raw_constraints or {})
    errors: list[str] = []
    ref_today = today or date.today()

    dep_str = str(raw.get("departure_date") or "").strip() or None
    ret_str = str(raw.get("return_date") or "").strip() or None
    dep_date = _parse_iso_date(dep_str)
    ret_date = _parse_iso_date(ret_str)

    if dep_str and dep_date is None:
        errors.append(f"Invalid departure_date format: '{dep_str}' (expected YYYY-MM-DD).")
    if ret_str and ret_date is None:
        errors.append(f"Invalid return_date format: '{ret_str}' (expected YYYY-MM-DD).")
    if dep_date is not None and dep_date < ref_today:
        errors.append(
            f"departure_date '{dep_date.isoformat()}' is in the past (today is {ref_today.isoformat()})."
        )

    nights: int | None = None
    calendar_days: int | None = None
    duration_conflict = ""
    dur_text = f"{raw.get('duration', '')} {user_query}"
    nights_m = re.search(r"\b(\d+)\s*[- ]?\s*nights?\b", dur_text, re.IGNORECASE)
    days_m = re.search(r"\b(\d+)[\s-]+days?\b", dur_text, re.IGNORECASE)

    if dep_date and ret_date:
        delta = (ret_date - dep_date).days
        if delta <= 0:
            errors.append("return_date must be after departure_date.")
        else:
            nights = delta
            calendar_days = delta + 1
            if nights_m:
                req_n = int(nights_m.group(1))
                if req_n != nights:
                    duration_conflict = (
                        f"Requested '{req_n} nights' conflicts with dates {dep_date.isoformat()} "
                        f"to {ret_date.isoformat()} (actual hotel stay = {nights} nights / "
                        f"{calendar_days} calendar days). Using {nights} hotel nights."
                    )
            elif days_m:
                req_d = int(days_m.group(1))
                if req_d not in {nights, calendar_days}:
                    duration_conflict = (
                        f"Requested '{req_d} days' conflicts with dates {dep_date.isoformat()} "
                        f"to {ret_date.isoformat()} ({calendar_days} calendar days / "
                        f"{nights} nights). Using {nights} hotel nights and {calendar_days} calendar days."
                    )
    elif not ret_date:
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
        if dep_date and nights is not None and nights > 0:
            ret_date = dep_date + timedelta(days=nights)

    travelers_count = parse_travelers_count(raw.get("travelers_count"), user_query)
    children_count = parse_children_count(raw.get("children_count"), user_query)
    primary_dest, cities_list = parse_cities_list(raw.get("cities"), str(raw.get("destination") or ""))
    budget_amount, currency = parse_budget_amount_and_currency(raw.get("budget"), user_query)
    currency = currency or "INR"

    if budget_amount is not None and budget_amount < 0:
        errors.append("budget_amount must be non-negative.")
        budget_amount = None

    return {
        "destination": primary_dest,
        "cities": cities_list,
        "origin": str(raw.get("origin") or "").strip(),
        "origin_iata": str(raw.get("origin_iata") or "").strip().upper(),
        "destination_iata": str(raw.get("destination_iata") or "").strip().upper(),
        "departure_date": dep_date.isoformat() if dep_date else None,
        "return_date": ret_date.isoformat() if ret_date else None,
        "nights": nights,
        "calendar_days": calendar_days,
        "travelers_count": travelers_count,
        "children_count": children_count,
        "budget_amount": _format_decimal(budget_amount),
        "currency": currency,
        "travel_style": str(raw.get("travel_style") or "").strip(),
        "special_preferences": list(raw.get("special_preferences") or []),
        "duration_conflict": duration_conflict,
        "validation_errors": errors,
    }


def _to_positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(str(value).strip())
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def calculate_budget(
    cost_inputs: dict[str, Any],
    constraints: dict[str, Any],
    exchange_rates: dict[str, Decimal | str | float] | None = None,
) -> dict[str, Any]:
    """Deterministically calculate travel budget line items using Decimal arithmetic."""
    errors: list[str] = list(constraints.get("validation_errors") or [])
    missing: list[str] = []

    travelers = _to_positive_int(constraints.get("travelers_count"))
    raw_nights = constraints.get("nights")
    try:
        nights = int(str(raw_nights).strip()) if raw_nights is not None and not isinstance(raw_nights, bool) else None
    except (TypeError, ValueError):
        nights = None
    calendar_days = _to_positive_int(constraints.get("calendar_days"))
    budget_cap = _to_decimal(constraints.get("budget_amount"))
    target_currency = constraints.get("currency") or normalize_currency(cost_inputs.get("currency"))
    cost_currency = normalize_currency(cost_inputs.get("currency")) or target_currency

    if travelers is None or travelers <= 0:
        missing.append("travelers_count")
    if nights is None or nights < 0:
        missing.append("nights")
    if calendar_days is None or calendar_days <= 0:
        missing.append("calendar_days")

    flight_trip_type = str(cost_inputs.get("flight_trip_type") or "").strip().lower()
    raw_flight_legs = cost_inputs.get("flight_legs")
    flight_legs = 1
    if not flight_trip_type:
        missing.append("flight_trip_type")
    elif flight_trip_type == "one_way":
        if raw_flight_legs is not None:
            try:
                parsed_legs = int(raw_flight_legs)
                if parsed_legs <= 0:
                    raise ValueError("flight_legs must be positive")
                flight_legs = parsed_legs
            except (TypeError, ValueError):
                errors.append(f"Invalid flight_legs: '{raw_flight_legs}'.")
        else:
            errors.append("One-way flight cost supplied; round-trip flight cost is required.")
    elif flight_trip_type in {"round_trip", "outbound_plus_return"}:
        if raw_flight_legs is not None:
            try:
                parsed_legs = int(raw_flight_legs)
                if parsed_legs <= 0:
                    raise ValueError("flight_legs must be positive")
                flight_legs = parsed_legs
            except (TypeError, ValueError):
                errors.append(f"Invalid flight_legs: '{raw_flight_legs}'.")
    else:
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
    rooms_needed = _to_positive_int(cost_inputs.get("rooms_needed"))
    food_per_person_per_day = _to_decimal(cost_inputs.get("food_per_person_per_day"))
    local_transport_per_day = _to_decimal(cost_inputs.get("local_transport_per_day"))
    activities_total = _to_decimal(cost_inputs.get("activities_total"))
    miscellaneous_total = _to_decimal(cost_inputs.get("miscellaneous_total"))
    upper_estimated_override = _to_decimal(cost_inputs.get("estimated_upper_delta")) or Decimal("0")

    if flight_per_person is None or flight_per_person <= 0:
        if "outbound_and_return_flight_per_person" not in missing:
            missing.append("flight_per_person")
    if hotel_rate is None or hotel_rate <= 0:
        missing.append("hotel_per_room_per_night")
    if accommodation_basis == "per_room_per_night" and (rooms_needed is None or rooms_needed <= 0):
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
    legs_dec = Decimal(flight_legs)

    flight_total = (
        _quantize_money(flight_per_person * fx_rate * t_dec * legs_dec)
        if (flight_per_person is not None and flight_per_person > 0 and t_dec is not None)
        else None
    )
    hotel_segments = cost_inputs.get("hotel_segments")
    if isinstance(hotel_segments, list) and hotel_segments:
        seg_sum = Decimal("0")
        valid_segments = True
        for seg in hotel_segments:
            if not isinstance(seg, dict):
                valid_segments = False
                break
            seg_rate = _to_decimal(seg.get("hotel_per_room_per_night") or seg.get("rate_per_night"))
            seg_total_direct = _to_decimal(seg.get("hotel_total") or seg.get("total_rate"))
            seg_nights = _to_positive_int(seg.get("nights"))
            seg_rooms = _to_positive_int(seg.get("rooms_needed") or 1)
            seg_basis = str(seg.get("accommodation_pricing_basis") or "per_room_per_night").lower()
            if seg_total_direct is not None and seg_total_direct > 0:
                seg_sum += seg_total_direct * fx_rate
            elif seg_rate is not None and seg_rate > 0 and seg_nights is not None:
                mult = Decimal("1") if seg_basis == "total_property_per_night" else Decimal(seg_rooms or 1)
                seg_sum += seg_rate * fx_rate * mult * Decimal(seg_nights)
            else:
                valid_segments = False
                break
        if valid_segments and seg_sum > 0:
            hotel_total = _quantize_money(seg_sum)
            if "hotel_per_room_per_night" in missing:
                missing.remove("hotel_per_room_per_night")
            if "rooms_needed" in missing:
                missing.remove("rooms_needed")
        else:
            hotel_total = None
    elif hotel_rate is not None and hotel_rate > 0 and n_dec is not None:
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
    misc_total = _quantize_money((miscellaneous_total or Decimal("0")) * fx_rate)
    outbound_flight_total: Decimal | None = None
    return_flight_total: Decimal | None = None
    if flight_trip_type == "outbound_plus_return" and t_dec is not None:
        out_pp = _to_decimal(cost_inputs.get("outbound_flight_per_person"))
        ret_pp = _to_decimal(cost_inputs.get("return_flight_per_person"))
        if out_pp is not None and out_pp > 0:
            outbound_flight_total = _quantize_money(out_pp * fx_rate * t_dec)
        if ret_pp is not None and ret_pp > 0:
            return_flight_total = _quantize_money(ret_pp * fx_rate * t_dec)

    # Track actual vs estimated totals (Section 7 formula)
    cat_types = cost_inputs.get("category_price_types") or {}
    actual_buckets = Decimal("0")
    est_buckets = Decimal("0")
    for cname, cval in (
        ("flights", flight_total),
        ("hotels", hotel_total),
        ("food", food_total),
        ("transport", transport_total),
        ("activities", act_total),
        ("miscellaneous", misc_total),
    ):
        if cval is None:
            continue
        ctype = str(cat_types.get(cname) or ("estimated" if cname in {"food", "transport", "activities", "miscellaneous"} else cost_inputs.get("evidence_status") or "estimated")).lower()
        if ctype in {"actual_quote", "published_price", "user_provided", "live", "live_selected"}:
            actual_buckets += cval
        else:
            est_buckets += cval
    actual_total = _quantize_money(actual_buckets)
    estimated_expected_total = _quantize_money(est_buckets)

    known_parts = [p for p in (flight_total, hotel_total, food_total, transport_total, act_total, misc_total) if p is not None]
    known_subtotal = _quantize_money(sum(known_parts, Decimal("0"))) if known_parts else None
    upper_known_total = _quantize_money(known_subtotal + max(Decimal("0"), upper_estimated_override * fx_rate)) if known_subtotal is not None else None
    upper_exceeds = bool(budget_cap is not None and upper_known_total is not None and upper_known_total > budget_cap)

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
            "outbound_flight_total": _format_decimal(outbound_flight_total),
            "return_flight_total": _format_decimal(return_flight_total),
            "flight_total": _format_decimal(flight_total),
            "hotel_total": _format_decimal(hotel_total),
            "food_total": _format_decimal(food_total),
            "transport_total": _format_decimal(transport_total),
            "activities_total": _format_decimal(act_total),
            "miscellaneous_total": _format_decimal(misc_total),
            "actual_total": _format_decimal(actual_total),
            "estimated_expected_total": _format_decimal(estimated_expected_total),
            "upper_estimated_total": _format_decimal(upper_known_total),
            "upper_exceeds_budget": upper_exceeds,
            "grand_total": _format_decimal(known_subtotal),
            "per_person_total": _format_decimal(_quantize_money(known_subtotal / t_dec)) if (known_subtotal is not None and t_dec is not None) else None,
            "remaining_buffer": _format_decimal(remaining_buffer),
            "deficit": _format_decimal(deficit),
            "evidence_status": str(cost_inputs.get("evidence_status") or "estimated"),
            "missing_inputs": missing,
            "validation_errors": errors,
        }

    grand_total = _quantize_money(
        flight_total + hotel_total + food_total + transport_total + act_total + misc_total
    )
    upper_estimated_total = _quantize_money(grand_total + max(Decimal("0"), upper_estimated_override * fx_rate))
    upper_exceeds_full = bool(budget_cap is not None and upper_estimated_total > budget_cap)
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
        "outbound_flight_total": _format_decimal(outbound_flight_total),
        "return_flight_total": _format_decimal(return_flight_total),
        "flight_total": _format_decimal(flight_total),
        "hotel_total": _format_decimal(hotel_total),
        "food_total": _format_decimal(food_total),
        "transport_total": _format_decimal(transport_total),
        "activities_total": _format_decimal(act_total),
        "miscellaneous_total": _format_decimal(misc_total),
        "actual_total": _format_decimal(actual_total),
        "estimated_expected_total": _format_decimal(estimated_expected_total),
        "upper_estimated_total": _format_decimal(upper_estimated_total),
        "upper_exceeds_budget": upper_exceeds_full,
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
        _to_decimal(summary.get("miscellaneous_total")) or Decimal("0"),
    ]
    expected = _quantize_money(sum(parts, Decimal("0")))
    if expected != _quantize_money(grand_total):
        return [
            f"Budget mismatch: grand_total ({grand_total}) != sum of line items ({expected})."
        ]
    return []


def validate_hotel_nights_consistency(
    final_text: str,
    nights: int | None,
    calendar_days: int | None = None,
) -> list[str]:
    """Detect hotel-night counts in generated prose that disagree with check-in/check-out nights."""
    if nights is None or isinstance(nights, bool):
        return []
    try:
        exact_nights = int(nights)
    except (TypeError, ValueError):
        return []
    if exact_nights < 0:
        return []

    text = final_text or ""
    issues: list[str] = []
    seen_wrong: set[int] = set()
    stay_context_re = re.compile(r"(?:total|duration|stay|hotels?|nights?|trip|summary|verified)\s*[:(\-]?\s*$", re.IGNORECASE)
    for match in re.finditer(
        r"\b(\d+)(?:\s*nights\b|\s*-\s*nights?\b|\s+night\s+(?:stay|hotel|booking|package)\b)",
        text,
        re.IGNORECASE,
    ):
        claimed = int(match.group(1))
        if claimed == exact_nights or claimed in seen_wrong:
            continue
        prefix = text[max(0, match.start() - 32):match.start()]
        if re.search(r"(?:not|instead of|rather than|vs\.?)\s+$", prefix.lower()):
            continue
        is_over_stay = claimed > exact_nights or (calendar_days is not None and claimed == calendar_days)
        is_total_mismatch = bool(stay_context_re.search(prefix))
        if not (is_over_stay or is_total_mismatch):
            continue
        seen_wrong.add(claimed)
        note = (
            f" (likely confused with {calendar_days} calendar days)"
            if (calendar_days is not None and claimed == calendar_days)
            else ""
        )
        issues.append(
            f"Hotel stay discrepancy: text mentions '{match.group(0)}' instead of {exact_nights} nights{note}."
        )
    return issues


def validate_final_response_consistency(
    final_text: str,
    budget_summary: dict[str, Any] | None,
    constraints: dict[str, Any] | None = None,
) -> list[str]:
    """Check that final LLM prose does not contradict deterministic budget status, nights, or airline validity."""
    issues: list[str] = []
    issues.extend(validate_airline_recommendations(final_text))

    resolved_nights = (constraints or {}).get("nights")
    if resolved_nights is None and budget_summary:
        resolved_nights = budget_summary.get("nights")
    resolved_days = (constraints or {}).get("calendar_days")
    if resolved_days is None and budget_summary:
        resolved_days = budget_summary.get("calendar_days")
    issues.extend(validate_hotel_nights_consistency(final_text, resolved_nights, resolved_days))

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
