"""Itinerary draft agent and shared response presentation rules."""

from __future__ import annotations

from datetime import date
import re
import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.budget_agent import _replace_or_append_verified_budget
from src.budget_engine import validate_hotel_nights_consistency
from src.itinerary_optimizer import build_daily_schedule
from src.llm import _clip_text, llm, logger, resolve_dep
from src.schemas import ItineraryOutput
from src.state import TravelState


def _enforce_exact_nights(
    text: str,
    norm: dict[str, Any],
    active_llm: Any = None,
) -> tuple[str, int]:
    """Ensure generated prose matches Python-calculated check-in/check-out hotel nights."""
    nights = (norm or {}).get("nights")
    cal_days = (norm or {}).get("calendar_days")
    if nights is None or isinstance(nights, bool):
        return text, 0
    try:
        exact_nights = int(nights)
    except (TypeError, ValueError):
        return text, 0

    issues = validate_hotel_nights_consistency(text, exact_nights, cal_days)
    if not issues:
        return text, 0

    dep = (norm or {}).get("departure_date") or "check-in"
    ret = (norm or {}).get("return_date") or "check-out"
    extra_calls = 0
    updated = text

    if active_llm is not None:
        try:
            fix_prompt = (
                f"Correct ONLY the hotel-night count discrepancy in this travel draft without changing prices, airlines, or hotels.\n"
                f"Exact facts: Check-in = {dep}, Check-out = {ret}, Hotel Stay = {exact_nights} nights, "
                f"Calendar Span = {cal_days if cal_days is not None else exact_nights + 1} calendar days. "
                f"The final return/check-out day ({ret}) has 0 hotel nights.\n"
                f"Issues detected: {issues}\n\n"
                f"Return the corrected full markdown only:\n{text}"
            )
            repaired = active_llm.invoke(
                [
                    SystemMessage(content="Fix hotel night count and checkout-day errors strictly and concisely."),
                    HumanMessage(content=fix_prompt),
                ]
            )
            candidate = str(getattr(repaired, "content", "") or "").strip()
            if candidate:
                updated = candidate
                extra_calls = 1
        except Exception as exc:
            logger.warning("[itinerary_agent] nights repair call failed: %s", type(exc).__name__)

    # Deterministic safety net if prose still uses calendar_days (e.g. "6 nights") as hotel nights.
    if cal_days is not None and int(cal_days) != exact_nights:
        wrong_cal = int(cal_days)
        pattern = re.compile(
            rf"(?<!not\s)(?<!for\s)(?<!vs\.\s)(?<!vs\s)\b{wrong_cal}(\s*[- ]?\s*)(nights?)\b",
            re.IGNORECASE,
        )
        updated = pattern.sub(
            lambda m: f"{exact_nights}{m.group(1)}{'night' if exact_nights == 1 else 'nights'}",
            updated,
        )

    return updated, extra_calls


def _build_presentation_rules(
    norm: dict[str, Any],
    budget_summary: dict[str, Any],
) -> str:
    """Shared presentation rules for itinerary_agent and final_agent."""
    norm = norm or {}
    currency = (budget_summary or {}).get("currency") or norm.get("currency") or "INR"
    fallback_warning = (budget_summary or {}).get("cheapest_fallback_warning", "")
    already_cheapest = bool((budget_summary or {}).get("already_cheapest_selected", False))
    opt_recs = (budget_summary or {}).get("budget_optimization") or []
    opt_line = (
        f"\n- Available Cheaper Switch Options: {' | '.join(opt_recs)}"
        if opt_recs
        else ""
    )
    fallback_rule = (
        f"\n- Cheapest-Option Recommendation (Budget Increase Required): {fallback_warning} Since the user already selected the cheapest available flight and hotel, explicitly recommend increasing the budget by the deficit amount rather than pretending cheaper live bookings exist."
        if (fallback_warning or already_cheapest)
        else ""
    )

    nights = norm.get("nights")
    cal_days = norm.get("calendar_days")
    dep = norm.get("departure_date") or ""
    ret = norm.get("return_date") or ""
    stay_rule = ""
    if nights is not None and cal_days is not None:
        date_span = f"Check-in {dep} to Check-out {ret}: " if (dep and ret) else ""
        stay_rule = (
            f"\n- Hotel Nights vs Calendar Days (CRITICAL): {date_span}EXACT Hotel Stay = {nights} nights "
            f"(check-out minus check-in); EXACT Calendar Span = {cal_days} calendar days (Day 1 through Day {cal_days}). "
            f"Day {cal_days} is check-out/departure day with 0 hotel nights. NEVER write '{cal_days} nights' or charge a hotel night on Day {cal_days}."
        )
    conflict_note = norm.get("duration_conflict")
    conflict_rule = (
        f"\n- Date Conflict Disclosure: {conflict_note}"
        if conflict_note
        else ""
    )
    return f"""Presentation Rules:
- Today's Date & Date Validation: Today is {date.today().isoformat()}. Check Validated Constraints for validation_errors (such as departure_date in the past) and flag any past-date issue immediately. Never advise booking "2-3 months ahead" when departure is in the past or less than 60 days away.{stay_rule}{conflict_rule}
- Currency: Use ONLY the single normalized currency ({currency}) for all prices, estimates, and totals; never mix or switch currencies.
- Budget Figures & Traveler Count Consistency: Use ONLY the figures provided by the budget step (budget_summary / Budget Breakdown). Never invent prices or alter Python-calculated totals, budget_status, deficit, or remaining_buffer. Do NOT claim you "assumed 1 traveler" while also marking travelers_count missing/INCOMPLETE; if budget_status is INCOMPLETE due to missing travelers_count, explicitly ask the user for the traveler count instead of contradicting yourself.
- Over-Budget Handling: If budget_status is OVER_BUDGET, clearly state the overall budget and deficit, identify which cost category (flights, hotel, food, local transport, or activities) causes the gap, and if cheaper switches or reductions are possible, offer 2-3 specific cost-saving alternatives with estimated savings in {currency}; if already at the cheapest flight and cheapest hotel, explicitly advise increasing the budget.{opt_line}{fallback_rule}
- Weather Data Integrity: Report ONLY temperatures, conditions, and precipitation/rainfall figures that actually appear in Weather Results. Never invent or guess rainfall numbers (e.g., 2-5 mm) not returned by the weather/search tool.
- Realistic Daily Pacing: Keep each day's schedule realistic; never pack a full-day theme park (e.g., Universal Studios or Disney) together with multiple major city sights (e.g., Osaka Castle and Dotonbori) on the same day.
- Explicit Assumptions & Conflicts: Explicitly state any assumptions made (for example, how vague group sizes such as "a few friends" were resolved to travelers_count, or any conflict/adjustment between a requested duration like "3-day" and the given dates or validation_errors).
- Match calendar_days and nights exactly as given in Validated Constraints, and never present unverified estimates as confirmed live bookings.
- Human Selection Integrity: When selected_flight or selected_hotel is provided in Flight/Hotel Results, use ONLY the exact flight/cabin and hotel/bed-sharing option chosen by the human; never pick or substitute a different plane or hotel on your own."""


def itinerary_agent(state: TravelState) -> dict[str, Any]:
    """Generate a draft itinerary (or revised draft) and inject Python-verified budget numbers."""
    started = time.perf_counter()
    norm = state.get("normalized_constraints") or {}
    budget_summary = state.get("budget_summary") or {}
    presentation_rules = _build_presentation_rules(norm, budget_summary)
    human_feedback = str(state.get("human_feedback") or "").strip()
    prev_draft = str(state.get("itinerary") or "").strip()
    revision_block = ""
    if human_feedback:
        prev_section = (
            f"\nPrevious Draft Itinerary (revise this carefully to satisfy all feedback):\n{_clip_text(prev_draft, 5000)}\n"
            if prev_draft
            else ""
        )
        revision_block = (
            f"\nUser Revision Feedback (MUST address every requested change explicitly in this revised draft; "
            f"if the feedback contradicts the default day skeleton below, prioritize the user's feedback while keeping verified nights/prices accurate):\n{human_feedback}\n"
            f"{prev_section}"
        )
    selected_attrs = [a.get("name") for a in (state.get("selected_attractions") or []) if a.get("name")]
    active_attr_objs = list(state.get("selected_attractions") or state.get("attraction_options") or [])
    structured_days, sched_warnings = build_daily_schedule(
        attractions=active_attr_objs,
        hotel=state.get("selected_hotel") or {},
        route_results=state.get("route_results") or {},
        constraints=norm,
        selected_flight=state.get("selected_flight") or {},
    )
    sched_preview = "\n".join(
        f"Day {d.day} ({d.date or 'TBD'}) — {d.theme} | hotel_night={d.hotel_night}: "
        + "; ".join(f"{a.time_slot}: {a.title}" + (f" [{a.travel_from_prev_minutes} min]" if a.travel_from_prev_minutes is not None else "") for a in d.activities)
        for d in structured_days
    )
    stay_areas = [
        f"{a.get('city', '')}: {a.get('area_name', '')} ({a.get('check_in_date', '')} to {a.get('check_out_date', '')})"
        for a in (state.get("recommended_hotel_areas") or [])
    ]
    location_context = ""
    if selected_attrs or stay_areas or sched_preview:
        location_context = (
            f"\nSelected Attractions: {', '.join(selected_attrs) or 'None'}"
            f"\nRecommended Stay Areas / City Segments: {'; '.join(stay_areas) or 'None'}"
            f"\nOptimized Day Skeleton (DO NOT invent travel durations or opening hours):\n{sched_preview}\n"
        )

    prompt = f"""
Create a complete travel itinerary.

User Query:
{state['user_query']}
{revision_block}{location_context}
Validated Constraints (MUST follow exact nights, calendar_days, travelers_count):
{norm}

Deterministic Budget Status (DO NOT alter these numbers or claim OVER_BUDGET/INCOMPLETE is budget-compliant):
{budget_summary}

Flight Results:
{_clip_text(state.get('flight_results', ''), 1800)}

Hotel Results:
{_clip_text(state.get('hotel_results', ''), 1800)}

Weather Results:
{_clip_text(state.get('weather_results', ''), 1200)}

Budget Breakdown:
{_clip_text(state.get('budget_results', ''), 1800)}

{presentation_rules}
Create a clear draft that is ready for human review.
"""

    active_llm = resolve_dep("llm", llm)
    try:
        response = active_llm.invoke(
            [
                SystemMessage(content="You are an expert travel planner."),
                HumanMessage(content=prompt),
            ]
        )
        draft_text = str(response.content)
        llm_calls = 1
    except Exception as exc:
        logger.warning("[itinerary_agent] LLM failed (%s); returning structured fallback", type(exc).__name__)
        draft_text = (
            "## Draft Travel Summary (Degraded Mode)\n"
            "The itinerary generator encountered a temporary model error. "
            "Below are the verified specialist and budget details.\n\n"
            f"### Flights\n{_clip_text(state.get('flight_results', ''), 1200)}\n\n"
            f"### Hotels\n{_clip_text(state.get('hotel_results', ''), 1200)}\n\n"
            f"### Weather\n{_clip_text(state.get('weather_results', ''), 800)}"
        )
        llm_calls = 0

    if norm.get("nights") is not None and llm_calls:
        draft_text, repair_calls = _enforce_exact_nights(draft_text, norm, active_llm)
        llm_calls += repair_calls

    if budget_summary:
        draft_text = _replace_or_append_verified_budget(draft_text, budget_summary, norm)

    approval_request = (
        "Please review the generated draft itinerary. Approve it to create the "
        "final polished plan, or provide feedback for revision."
    )

    itin_out = ItineraryOutput(
        status="success" if llm_calls else "fallback",
        days=structured_days,
        markdown=draft_text,
        warnings=sched_warnings,
    ).model_dump()

    logger.info("[itinerary_agent] draft ready (%d day(s)) in %.2fs", len(structured_days), time.perf_counter() - started)
    return {
        "itinerary": draft_text,
        "itinerary_results": itin_out,
        "approval_request": approval_request,
        "agent_statuses": {"itinerary_agent": "completed" if llm_calls else "partial"},
        "messages": [AIMessage(content="Draft itinerary created for human review.")],
        "llm_calls": llm_calls,
    }
