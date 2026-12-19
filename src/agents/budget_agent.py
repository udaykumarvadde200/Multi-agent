"""Budget assessment agent: extracts unit costs via LLM, computes totals in Decimal."""

from __future__ import annotations

import os
import re
import time
from typing import Any

from langchain_core.messages import AIMessage

from src.budget_engine import calculate_budget, normalize_constraints_data, validate_budget
from src.llm import _clip_text, _json_from_llm, _llm_text, logger, register_default, resolve_dep
from src.pricing_policy import max_single_attraction_fee
from src.schemas import BudgetBreakdownSchema, BudgetCategoryItem, utc_now_iso
from src.state import TravelState

MAX_BUDGET_RESELECTION_ATTEMPTS = 1

register_default("calculate_budget", calculate_budget)
register_default("validate_budget", validate_budget)


def _format_budget_summary(summary: dict[str, Any]) -> str:
    curr = summary.get("currency") or ""
    status = summary.get("budget_status", "INCOMPLETE")
    lines = [
        f"Budget Status: {status}",
        f"Travelers: {summary.get('travelers_count')} | Nights: {summary.get('nights')} | Calendar Days: {summary.get('calendar_days')}",
        f"Evidence Status: {summary.get('evidence_status', 'estimated')}",
    ]
    if summary.get("budget_cap") is not None:
        lines.append(f"Budget Cap: {summary['budget_cap']} {curr}".strip())

    if summary.get("missing_inputs"):
        lines.append(f"Missing Inputs: {', '.join(summary['missing_inputs'])}")
    if summary.get("validation_errors"):
        lines.append(f"Validation Errors: {'; '.join(summary['validation_errors'])}")

    for label, key in (
        ("Flight Total", "flight_total"),
        ("Hotel Total", "hotel_total"),
        ("Food Total", "food_total"),
        ("Transport Total", "transport_total"),
        ("Activities Total", "activities_total"),
        ("Miscellaneous Total", "miscellaneous_total"),
        ("Actual Quoted Total", "actual_total"),
        ("Estimated Expected Total", "estimated_expected_total"),
        ("Upper Estimated Total", "upper_estimated_total"),
        ("Grand Total (Known)", "grand_total"),
        ("Per Person Total", "per_person_total"),
    ):
        if summary.get(key) is not None:
            lines.append(f"{label}: {summary[key]} {curr}".strip())
    if summary.get("upper_exceeds_budget"):
        lines.append("Warning: Upper estimated total exceeds your budget cap even if expected total fits.")

    if summary.get("deficit") is not None:
        lines.append(f"Over Budget Deficit: {summary['deficit']} {curr}".strip())
    elif summary.get("remaining_buffer") is not None:
        lines.append(f"Remaining Buffer: {summary['remaining_buffer']} {curr}".strip())
    return "\n".join(lines)


def _render_verified_budget_markdown(
    summary: dict[str, Any],
    norm: dict[str, Any] | None = None,
) -> str:
    """Render the Estimated Budget section strictly from Python-computed budget_summary."""
    if not summary:
        return ""
    norm = norm or {}
    curr = summary.get("currency") or norm.get("currency") or "INR"
    nights = summary.get("nights") if summary.get("nights") is not None else norm.get("nights")
    cal_days = summary.get("calendar_days") if summary.get("calendar_days") is not None else norm.get("calendar_days")
    travelers = summary.get("travelers_count") if summary.get("travelers_count") is not None else norm.get("travelers_count")
    dep = norm.get("departure_date")
    ret = norm.get("return_date")

    hotel_label = f"Hotels ({nights} nights)" if nights is not None else "Hotels"
    food_label = f"Food ({cal_days} days)" if cal_days is not None else "Food"
    transport_label = f"Local Transport ({cal_days} days)" if cal_days is not None else "Local Transport"
    rows = [
        ("Flights", summary.get("flight_total")),
        (hotel_label, summary.get("hotel_total")),
        (food_label, summary.get("food_total")),
        (transport_label, summary.get("transport_total")),
        ("Activities", summary.get("activities_total")),
        ("Miscellaneous", summary.get("miscellaneous_total")),
    ]
    lines = ["## 6. Estimated Budget (Python-Verified)", ""]
    stay_bits: list[str] = []
    if dep and ret:
        stay_bits.append(f"Check-in `{dep}` -> Check-out `{ret}`")
    if nights is not None:
        stay_bits.append(f"**{nights} hotel nights**")
    if cal_days is not None:
        stay_bits.append(f"**{cal_days} calendar days**")
    if travelers is not None:
        stay_bits.append(f"**{travelers} travelers**")
    if stay_bits:
        lines.extend([f"**Verified Stay & Count:** {' · '.join(stay_bits)}", ""])
    if norm.get("duration_conflict"):
        lines.extend([f"**Date Note:** {norm['duration_conflict']}", ""])

    lines.extend([
        f"| Category | Amount ({curr}) |",
        "|---|---:|",
    ])
    for label, val in rows:
        lines.append(f"| {label} | {val if val is not None else 'Missing'} |")

    lines.append(f"| **Grand Total** | **{summary.get('grand_total', 'Missing')}** |")
    if summary.get("actual_total") is not None:
        lines.append(f"| Actual Quoted Subtotal (Flights + Hotels) | {summary['actual_total']} |")
    if summary.get("estimated_expected_total") is not None:
        lines.append(f"| Estimated Subtotal (Food + Transport + Activities + Misc) | {summary['estimated_expected_total']} |")
    if summary.get("per_person_total") is not None:
        lines.append(f"| **Per-Person Total** | **{summary['per_person_total']}** |")
    if summary.get("budget_cap") is not None:
        lines.append(f"| Budget Cap | {summary['budget_cap']} |")
    if summary.get("deficit") is not None:
        lines.append(f"| Over-Budget Deficit | {summary['deficit']} |")
    elif summary.get("remaining_buffer") is not None:
        lines.append(f"| Remaining Buffer | {summary['remaining_buffer']} |")
    lines.append(f"\n**Budget Status:** `{summary.get('budget_status', 'INCOMPLETE')}`")
    if summary.get("missing_inputs"):
        lines.append(f"**Missing Inputs:** {', '.join(summary['missing_inputs'])}")
    if summary.get("budget_optimization"):
        lines.append("**Recommended Ways to Reduce Budget:**")
        for rec in summary["budget_optimization"]:
            lines.append(f"- {rec}")
    if summary.get("cheapest_fallback_warning"):
        lines.append(f"**Warning:** {summary['cheapest_fallback_warning']}")
    return "\n".join(lines)


def _replace_or_append_verified_budget(
    final_text: str,
    summary: dict[str, Any],
    norm: dict[str, Any] | None = None,
) -> str:
    """Replace any LLM-generated Section 6 Estimated Budget with Python-verified numbers."""
    verified_block = _render_verified_budget_markdown(summary, norm)
    if not verified_block:
        return final_text

    pattern = re.compile(
        r"(?ms)^(?:#{1,3}\s*)?6\.\s*Estimated Budget\b.*?(?=^(?:#{1,3}\s*)?7\.\s*|\Z)"
    )
    if pattern.search(final_text):
        return pattern.sub(verified_block + "\n\n", final_text, count=1).strip()
    return f"{final_text.rstrip()}\n\n{verified_block}"


def budget_agent(state: TravelState) -> dict[str, Any]:
    """Extract missing unit costs via LLM, inject live selected prices, and compute budget."""
    started = time.perf_counter()
    constraints = state.get("normalized_constraints") or normalize_constraints_data(
        state.get("user_query", ""),
        state.get("trip_constraints"),
    )
    target_currency = constraints.get("currency") or "INR"

    prompt = f"""
Extract realistic UNIT COSTS ONLY for this trip in strict JSON. Do NOT compute totals.
Use {target_currency} for all unit costs.
If a round-trip flight cost is unknown, set "flight_per_person": null.
If hotel cost is unknown, set "hotel_per_room_per_night": null.
Always provide realistic non-zero estimates for "food_per_person_per_day" and "local_transport_per_day" (or null if unknown).
Never recommend defunct airlines (GoAir, Go First, Kingfisher, Jet Airways).

User Query:
{state['user_query']}

Normalized Constraints:
{constraints}

Flight Results:
{_clip_text(state.get('flight_results', ''), 1800)}

Hotel Results:
{_clip_text(state.get('hotel_results', ''), 1800)}

Weather Results:
{_clip_text(state.get('weather_results', ''), 1200)}

Return strict JSON only:
{{
  "flight_per_person": 0,
  "flight_trip_type": "round_trip",
  "hotel_per_room_per_night": 0,
  "rooms_needed": 1,
  "accommodation_pricing_basis": "per_room_per_night",
  "food_per_person_per_day": 0,
  "local_transport_per_day": 0,
  "activities_total": 0,
  "currency": "{target_currency}",
  "evidence_status": "estimated",
  "notes": ""
}}
"""

    llm_calls = 0
    llm_text_fn = resolve_dep("_llm_text", _llm_text)
    json_fn = resolve_dep("_json_from_llm", _json_from_llm)
    calc_fn = resolve_dep("calculate_budget", calculate_budget)
    val_fn = resolve_dep("validate_budget", validate_budget)

    try:
        raw = llm_text_fn(
            "You extract travel unit costs into strict JSON. Return JSON only.",
            prompt,
        )
        cost_inputs = json_fn(raw)
        llm_calls = 1
    except Exception as exc:
        logger.warning("[budget_agent] JSON extraction failed: %s", type(exc).__name__)
        cost_inputs = {"currency": target_currency, "evidence_status": "estimated"}

    usd_inr = os.getenv("USD_INR_RATE", "85").strip() or "85"
    try:
        usd_inr_val = float(usd_inr)
        inr_usd = f"{1.0 / usd_inr_val:.8f}" if usd_inr_val > 0 else "0.01176471"
    except ValueError:
        usd_inr = "85"
        usd_inr_val = 85.0
        inr_usd = "0.01176471"

    def _to_target_curr(val: Any, src_curr: str) -> Any:
        if val is None:
            return None
        s = (src_curr or target_currency).strip().upper()
        t = target_currency.strip().upper()
        if s == t:
            return val
        try:
            num = float(str(val).replace(",", "").strip())
        except (TypeError, ValueError):
            return val
        if s == "USD" and t == "INR":
            return round(num * usd_inr_val, 2)
        if s == "INR" and t == "USD":
            return round(num / usd_inr_val, 2)
        return val

    selected_flight = state.get("selected_flight") or {}
    selected_hotel = state.get("selected_hotel") or {}
    selected_hotels = state.get("selected_hotels") or {}
    if selected_flight:
        f_curr = selected_flight.get("currency", target_currency)
        cost_inputs["flight_per_person"] = _to_target_curr(selected_flight.get("price"), f_curr)
        cost_inputs["flight_trip_type"] = selected_flight.get("trip_type", "round_trip")
        cost_inputs["currency"] = target_currency
        if selected_flight.get("trip_type") == "outbound_plus_return":
            cost_inputs["outbound_flight_per_person"] = _to_target_curr(
                selected_flight.get("outbound_price") or selected_flight.get("price"), f_curr
            )
            cost_inputs["return_flight_per_person"] = _to_target_curr(selected_flight.get("return_price"), f_curr)
        if selected_flight.get("legs") is not None:
            cost_inputs["flight_legs"] = selected_flight.get("legs")

    # Wire researched transport / food / activity estimates and min/max upper-bound delta
    transport_data = state.get("transport_results") or {}
    price_research = state.get("price_research_results") or {}
    upper_delta = 0.0
    category_price_types: dict[str, str] = {
        "flights": str(selected_flight.get("price_type") or ("actual_quote" if selected_flight else "unavailable")),
        "hotels": str((selected_hotel.get("price") or {}).get("status") == "provider_returned" and "actual_quote" or ("actual_quote" if selected_hotel else "unavailable")),
        "food": "estimated",
        "transport": "estimated",
        "activities": "estimated",
        "miscellaneous": "estimated",
    }
    if transport_data.get("estimated_daily_cost") is not None:
        cost_inputs["local_transport_per_day"] = transport_data["estimated_daily_cost"]
        category_price_types["transport"] = str(transport_data.get("price_type") or "estimated")
        if transport_data.get("estimated_max_total") is not None and transport_data.get("estimated_total_cost") is not None:
            upper_delta += max(0.0, float(transport_data["estimated_max_total"]) - float(transport_data["estimated_total_cost"]))
    for pr_item in (price_research.get("items") or []):
        if not isinstance(pr_item, dict) or pr_item.get("price_type") == "unavailable":
            continue
        rec_val = pr_item.get("recommended_budget")
        max_val = pr_item.get("estimated_max")
        if pr_item.get("item") == "average_meal_cost" and rec_val is not None:
            cost_inputs["food_per_person_per_day"] = rec_val
            category_price_types["food"] = "estimated"
            if max_val is not None:
                t_n = max(1, int(constraints.get("travelers_count") or 1))
                d_n = max(1, int(constraints.get("calendar_days") or 1))
                upper_delta += max(0.0, (float(max_val) - float(rec_val)) * t_n * d_n)
        elif pr_item.get("item") == "attraction_entry_fees" and rec_val is not None:
            t_n = max(1, int(constraints.get("travelers_count") or 1))
            d_n = max(1, int(constraints.get("calendar_days") or 1))
            conf = str(pr_item.get("confidence") or "low").lower()
            rec_f = float(rec_val)
            # Only apply researched single-attraction ticket fee if confidence is medium/high and FX-scaled sane
            # (never multiply a low-confidence or tour-package outlier across all discovered places!).
            curr_up = str(pr_item.get("currency") or target_currency).upper()
            max_sane_entry = max_single_attraction_fee(curr_up)
            if conf == "low" or (max_sane_entry is not None and rec_f > max_sane_entry):
                logger.warning(
                    "[budget_agent] ignoring outlier/low-confidence entry fee scrape (%.2f %s, max=%s, confidence=%s)",
                    rec_f,
                    curr_up,
                    max_sane_entry,
                    conf,
                )
                continue
            # Prefer only explicitly selected attractions; on unselected drafts count scheduled sightseeing stops
            selected_attrs = state.get("selected_attractions") or []
            sched_days = (state.get("itinerary_results") or {}).get("days") or []
            sched_count = sum(
                1 for d in sched_days for a in (d.get("activities") or []) if a.get("activity_type") == "sightseeing"
            )
            if selected_attrs:
                candidate_attrs = selected_attrs
            elif sched_count > 0:
                candidate_attrs = (state.get("attraction_options") or [])[:sched_count]
            else:
                candidate_attrs = (state.get("attraction_options") or [])[: d_n * 2]
            paid_attrs = [
                a for a in candidate_attrs
                if str(a.get("entry_fee") or "").strip().lower() not in {"no", "free", "0"}
            ]
            attr_cnt = len(paid_attrs)
            if attr_cnt <= 0:
                cost_inputs["activities_total"] = 0
                category_price_types["activities"] = "estimated"
                continue
            cost_inputs["activities_total"] = round(rec_f * t_n * attr_cnt, 2)
            category_price_types["activities"] = "estimated"
            if max_val is not None and (max_sane_entry is None or float(max_val) <= max_sane_entry * 2):
                upper_delta += max(0.0, (float(max_val) - rec_f) * t_n * attr_cnt)
    cost_inputs.setdefault("miscellaneous_total", 0)
    cost_inputs["category_price_types"] = category_price_types
    cost_inputs["estimated_upper_delta"] = round(upper_delta, 2)
    if isinstance(selected_hotels, dict) and len(selected_hotels) > 1:
        seg_inputs: list[dict[str, Any]] = []
        for seg_opt in selected_hotels.values():
            if not isinstance(seg_opt, dict):
                continue
            s_curr = seg_opt.get("currency", target_currency)
            seg_inputs.append(
                {
                    "hotel_per_room_per_night": _to_target_curr(seg_opt.get("rate_per_night"), s_curr),
                    "hotel_total": _to_target_curr(seg_opt.get("stay_total"), s_curr),
                    "rooms_needed": seg_opt.get("rooms_needed", 1),
                    "nights": seg_opt.get("nights"),
                    "accommodation_pricing_basis": seg_opt.get("accommodation_pricing_basis", "per_room_per_night"),
                    "currency": target_currency,
                }
            )
        cost_inputs["hotel_segments"] = seg_inputs
        cost_inputs["currency"] = target_currency
        if selected_flight:
            cost_inputs["evidence_status"] = "live_selected"
    elif selected_hotel:
        h_curr = selected_hotel.get("currency", target_currency)
        cost_inputs["hotel_per_room_per_night"] = _to_target_curr(selected_hotel.get("rate_per_night"), h_curr)
        cost_inputs["rooms_needed"] = selected_hotel.get("rooms_needed", 1)
        cost_inputs["accommodation_pricing_basis"] = selected_hotel.get(
            "accommodation_pricing_basis", "per_room_per_night"
        )
        cost_inputs["currency"] = target_currency
    if selected_flight and (selected_hotel or selected_hotels):
        cost_inputs["evidence_status"] = "live_selected"

    if (
        str(cost_inputs.get("flight_trip_type") or "").strip().lower() == "one_way"
        and cost_inputs.get("flight_legs") is None
    ):
        cost_inputs["flight_legs"] = 2 if constraints.get("return_date") else 1

    calc = calc_fn(
        cost_inputs,
        constraints,
        exchange_rates={"USD_INR": usd_inr, "INR_USD": inr_usd},
    )
    summary = val_fn(calc, constraints)
    if summary.get("budget_status") == "OVER_BUDGET":
        curr = summary.get("currency") or target_currency
        flight_opts = state.get("flight_options") or []
        hotel_opts = state.get("hotel_options") or []
        travelers_n = max(1, int(constraints.get("travelers_count") or 1))
        nights_n = max(1, int(constraints.get("nights") or 1))

        def _num(v: Any) -> float | None:
            try:
                return float(str(v).replace(",", "").strip())
            except (TypeError, ValueError):
                return None

        recs: list[str] = []
        cheapest_flight_used = True
        if flight_opts and selected_flight:
            cheapest_f = min(flight_opts, key=lambda o: _num(o.get("price")) or float("inf"))
            sel_fp = _num(cost_inputs.get("flight_per_person"))
            ch_fp = _num(_to_target_curr(cheapest_f.get("price"), cheapest_f.get("currency", target_currency)))
            legs_n = max(1, int(cost_inputs.get("flight_legs") or 1))
            if sel_fp is not None and ch_fp is not None and sel_fp > ch_fp:
                cheapest_flight_used = False
                f_save = round((sel_fp - ch_fp) * travelers_n * legs_n, 2)
                recs.append(f"Switch flight to '{cheapest_f.get('label')}' to save ~{f_save:g} {curr}.")

        cheapest_hotel_used = True
        if hotel_opts and selected_hotel:
            def _h_nightly(o: dict[str, Any]) -> float:
                r = _num(_to_target_curr(o.get("rate_per_night"), o.get("currency", target_currency)))
                if r is None:
                    return float("inf")
                basis = o.get("accommodation_pricing_basis", "per_room_per_night")
                rooms = 1 if basis == "total_property_per_night" else max(1, int(o.get("rooms_needed") or 1))
                return r * rooms

            cheapest_h = min(hotel_opts, key=_h_nightly)
            sel_hn = _h_nightly(selected_hotel)
            ch_hn = _h_nightly(cheapest_h)
            if sel_hn < float("inf") and ch_hn < float("inf") and sel_hn > ch_hn:
                cheapest_hotel_used = False
                h_save = round((sel_hn - ch_hn) * nights_n, 2)
                recs.append(f"Switch hotel/room-sharing to '{cheapest_h.get('label')}' to save ~{h_save:g} {curr}.")

        already_cheapest = (
            cheapest_flight_used
            and cheapest_hotel_used
            and (
                bool(selected_flight or selected_hotel)
                or int(state.get("reselection_attempts") or 0) >= MAX_BUDGET_RESELECTION_ATTEMPTS
            )
        )
        summary["already_cheapest_selected"] = already_cheapest
        if recs:
            summary["budget_optimization"] = recs
        if already_cheapest:
            deficit = summary.get("deficit") or "the overage"
            summary["cheapest_fallback_warning"] = (
                f"You have already selected the cheapest available flight and hotel options, "
                f"and the overall total ({summary.get('grand_total')} {curr}) still exceeds your budget cap "
                f"({summary.get('budget_cap')} {curr}) by {deficit} {curr}. "
                f"Please increase your budget by at least {deficit} {curr} (or reduce trip days/travelers)."
            )

    formatted = _format_budget_summary(summary)
    if summary.get("budget_optimization"):
        formatted += "\nBudget Optimization Options:\n" + "\n".join(f"- {r}" for r in summary["budget_optimization"])
    if summary.get("cheapest_fallback_warning"):
        formatted += f"\nWarning: {summary['cheapest_fallback_warning']}"
    if cost_inputs.get("notes"):
        formatted += f"\nNotes: {cost_inputs['notes']}"

    def _fval(v: Any) -> float | None:
        try:
            return float(str(v).replace(",", "").strip()) if v is not None else None
        except (TypeError, ValueError):
            return None

    retrieved_ts = utc_now_iso()
    cat_items = [
        BudgetCategoryItem(category="flights", amount=_fval(summary.get("flight_total")), currency=summary.get("currency") or target_currency, price_type=category_price_types["flights"] if category_price_types["flights"] in {"actual_quote", "published_price", "estimated", "user_provided", "unavailable"} else "estimated", source=(selected_flight.get("provider") or "parallel_flights") if selected_flight else "llm_estimate", retrieved_at=retrieved_ts),
        BudgetCategoryItem(category="hotels", amount=_fval(summary.get("hotel_total")), currency=summary.get("currency") or target_currency, price_type=category_price_types["hotels"] if category_price_types["hotels"] in {"actual_quote", "published_price", "estimated", "user_provided", "unavailable"} else "estimated", source="serpapi_google_hotels" if (selected_hotel or selected_hotels) else "llm_estimate", retrieved_at=retrieved_ts),
        BudgetCategoryItem(category="food", amount=_fval(summary.get("food_total")), currency=summary.get("currency") or target_currency, price_type="estimated", source="price_research_agent" if any(i.get("item") == "average_meal_cost" and i.get("price_type") != "unavailable" for i in (price_research.get("items") or [])) else "llm_estimate", retrieved_at=retrieved_ts),
        BudgetCategoryItem(category="transport", amount=_fval(summary.get("transport_total")), currency=summary.get("currency") or target_currency, price_type="estimated", source="transport_agent" if transport_data.get("estimated_daily_cost") is not None else "llm_estimate", retrieved_at=retrieved_ts),
        BudgetCategoryItem(category="activities", amount=_fval(summary.get("activities_total")), currency=summary.get("currency") or target_currency, price_type="estimated", source="price_research_agent" if any(i.get("item") == "attraction_entry_fees" and i.get("price_type") != "unavailable" for i in (price_research.get("items") or [])) else "llm_estimate", retrieved_at=retrieved_ts),
        BudgetCategoryItem(category="miscellaneous", amount=_fval(summary.get("miscellaneous_total")), currency=summary.get("currency") or target_currency, price_type="estimated", source="budget_engine", retrieved_at=retrieved_ts),
    ]
    b_warnings = list(summary.get("validation_errors") or [])
    if summary.get("upper_exceeds_budget"):
        b_warnings.append(
            f"Upper estimated total ({summary.get('upper_estimated_total')} {summary.get('currency') or target_currency}) exceeds budget cap ({summary.get('budget_cap')})."
        )
    budget_data = BudgetBreakdownSchema(
        currency=summary.get("currency") or target_currency,
        budget_cap=_fval(summary.get("budget_cap")),
        outbound_flight_total=_fval(summary.get("outbound_flight_total")),
        return_flight_total=_fval(summary.get("return_flight_total")),
        flight_total=_fval(summary.get("flight_total")),
        hotel_total=_fval(summary.get("hotel_total")),
        food_total=_fval(summary.get("food_total")),
        transport_total=_fval(summary.get("transport_total")),
        activities_total=_fval(summary.get("activities_total")),
        miscellaneous_total=_fval(summary.get("miscellaneous_total")),
        actual_total=_fval(summary.get("actual_total")),
        estimated_expected_total=_fval(summary.get("estimated_expected_total")),
        expected_total=_fval(summary.get("grand_total")),
        upper_estimated_total=_fval(summary.get("upper_estimated_total")),
        per_person_total=_fval(summary.get("per_person_total")),
        remaining_budget=_fval(summary.get("remaining_buffer")),
        deficit=_fval(summary.get("deficit")),
        upper_exceeds_budget=bool(summary.get("upper_exceeds_budget", False)),
        budget_status=summary.get("budget_status", "INCOMPLETE"),
        categories=cat_items,
        missing_inputs=list(summary.get("missing_inputs") or []),
        warnings=b_warnings,
    ).model_dump()

    logger.info(
        "[budget_agent] status=%s total=%s upper=%s cap=%s in %.2fs",
        summary.get("budget_status"),
        summary.get("grand_total"),
        summary.get("upper_estimated_total"),
        summary.get("budget_cap"),
        time.perf_counter() - started,
    )
    return {
        "budget_results": formatted,
        "budget_results_data": budget_data,
        "budget_summary": summary,
        "agent_statuses": {"budget_agent": "completed"},
        "messages": [AIMessage(content="Budget assessment generated.")],
        "llm_calls": llm_calls,
    }
