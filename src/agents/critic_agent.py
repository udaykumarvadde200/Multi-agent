"""Critic / Validation Agent (Agent 10): deterministic + structural QA before human approval."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import AIMessage

from src.budget_engine import validate_budget_line_items_sum, validate_hotel_nights_consistency
from src.geo_validator import validate_place_in_destination
from src.llm import logger
from src.pricing_policy import MAX_ACTIVITIES_CORE_RATIO, max_activities_per_person_day
from src.schemas import ValidationIssue, ValidationReport, utc_now_iso
from src.state import TravelState


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(str(val).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def validate_trip_plan(state: TravelState) -> ValidationReport:
    """Run all 7 deterministic verification suites against the generated travel plan."""
    issues: list[ValidationIssue] = []
    checks_run: list[str] = []
    checks_skipped: list[str] = []

    norm = state.get("normalized_constraints") or state.get("trip_constraints") or {}
    selected_agents = set(state.get("selected_agents") or [])
    dest_coords = state.get("destination_coordinates") or {}
    attractions = list(state.get("selected_attractions") or state.get("attraction_options") or [])
    flight_data = state.get("flight_results_data") or {}
    selected_flight = state.get("selected_flight") or {}
    selected_hotel = state.get("selected_hotel") or {}
    hotel_options = state.get("hotel_options") or []
    route_data = state.get("route_results") or {}
    transport_data = state.get("transport_results") or {}
    budget_summary = state.get("budget_summary") or {}
    budget_data = state.get("budget_results_data") or {}
    itinerary_data = state.get("itinerary_results") or {}
    itinerary_md = str(state.get("itinerary") or "")

    # 1. Geographical validation
    if attractions and dest_coords:
        checks_run.append("geographical_validation")
        for attr in attractions:
            ok, reason = validate_place_in_destination(attr, dest_coords, max_radius_km=80.0)
            if not ok:
                issues.append(
                    ValidationIssue(
                        agent="destination_agent",
                        type="geographical_mismatch",
                        severity="critical",
                        message=f"Attraction '{attr.get('name', 'unknown')}' failed geographic validation ({reason}).",
                        field="attraction_options",
                    )
                )
    else:
        checks_skipped.append("geographical_validation")

    # 2. Flight validation
    if "flight_agent" in selected_agents or flight_data or selected_flight:
        checks_run.append("flight_validation")
        travelers = norm.get("travelers_count")
        if travelers is None or int(travelers or 0) <= 0:
            issues.append(
                ValidationIssue(
                    agent="flight_agent",
                    type="missing_passenger_count",
                    severity="critical",
                    message="Passenger count is missing or invalid for flight fare calculation.",
                    field="travelers_count",
                )
            )
        ret_date = str(norm.get("return_date") or "").strip()
        if ret_date and selected_flight:
            tt = str(selected_flight.get("trip_type") or "").lower()
            legs = int(selected_flight.get("legs") or 1)
            ret_opts = flight_data.get("return_options") or state.get("return_flight_options") or []
            if tt == "one_way" and legs < 2 and not ret_opts:
                issues.append(
                    ValidationIssue(
                        agent="flight_agent",
                        type="missing_return_flight",
                        severity="critical",
                        message="Return date is specified, but only a 1-leg one-way flight was included.",
                        field="flight_results_data",
                    )
                )
            elif tt == "one_way" and not ret_opts and flight_data.get("price_type") == "estimated":
                issues.append(
                    ValidationIssue(
                        agent="flight_agent",
                        type="estimated_return_leg",
                        severity="warning",
                        message="Return flight quote was unavailable; round-trip fare is estimated using 2× outbound price.",
                        field="return_flight_options",
                    )
                )
    else:
        checks_skipped.append("flight_validation")

    # 3. Hotel validation
    if "hotel_agent" in selected_agents or selected_hotel or hotel_options:
        checks_run.append("hotel_validation")
        nights = norm.get("nights")
        if not selected_hotel and not hotel_options:
            issues.append(
                ValidationIssue(
                    agent="hotel_agent",
                    type="no_available_hotel",
                    severity="warning",
                    message="No live hotel options were returned for the requested dates and occupancy.",
                    field="hotel_options",
                )
            )
        elif selected_hotel:
            rate = _to_float(selected_hotel.get("rate_per_night"))
            stay = _to_float(selected_hotel.get("stay_total"))
            rooms = int(selected_hotel.get("rooms_needed") or 1)
            basis = str(selected_hotel.get("accommodation_pricing_basis") or "per_room_per_night").lower()
            if nights is not None and int(nights) > 0 and rate is not None and stay is not None:
                mult = 1 if basis == "total_property_per_night" else rooms
                expected_stay = round(rate * mult * int(nights), 2)
                if abs(expected_stay - stay) > max(2.0, expected_stay * 0.02):
                    issues.append(
                        ValidationIssue(
                            agent="hotel_agent",
                            type="hotel_price_inconsistency",
                            severity="critical",
                            message=(
                                f"Hotel stay_total ({stay}) does not match rate_per_night ({rate}) "
                                f"× {mult} room factor × {nights} nights ({expected_stay})."
                            ),
                            field="selected_hotel",
                        )
                    )
            if selected_hotel.get("rooms_needed") is not None and norm.get("travelers_count"):
                if int(norm["travelers_count"]) > 0 and int(selected_hotel["rooms_needed"]) <= 0:
                    issues.append(
                        ValidationIssue(
                            agent="hotel_agent",
                            type="invalid_room_count",
                            severity="critical",
                            message="Hotel rooms_needed must be a positive integer.",
                            field="selected_hotel.rooms_needed",
                        )
                    )
    else:
        checks_skipped.append("hotel_validation")

    # 4. Transport & route validation
    if route_data or transport_data:
        checks_run.append("transport_validation")
        if route_data.get("status") == "unavailable":
            issues.append(
                ValidationIssue(
                    agent="route_agent",
                    type="route_unavailable",
                    severity="warning",
                    message="Road distances/durations could not be verified from Geoapify Route Matrix.",
                    field="route_results",
                )
            )
        for leg in (route_data.get("legs") or []):
            if isinstance(leg, dict) and leg.get("provider") == "haversine_estimate":
                issues.append(
                    ValidationIssue(
                        agent="route_agent",
                        type="straight_line_used_as_road_distance",
                        severity="critical",
                        message="Straight-line Haversine distance cannot be labeled as a road distance.",
                        field="route_results.legs",
                    )
                )
        if transport_data.get("status") == "unavailable":
            issues.append(
                ValidationIssue(
                    agent="transport_agent",
                    type="missing_transport_prices",
                    severity="warning",
                    message="Local transportation pricing is unavailable; confirm fares locally.",
                    field="transport_results",
                )
            )
    else:
        checks_skipped.append("transport_validation")

    # 5. Budget validation
    if budget_summary:
        checks_run.append("budget_validation")
        for err in validate_budget_line_items_sum(budget_summary):
            issues.append(
                ValidationIssue(
                    agent="budget_agent",
                    type="budget_sum_mismatch",
                    severity="critical",
                    message=err,
                    field="budget_summary.grand_total",
                )
            )
        if budget_summary.get("budget_status") == "OVER_BUDGET":
            issues.append(
                ValidationIssue(
                    agent="budget_agent",
                    type="budget_exceeded",
                    severity="warning",
                    message=(
                        f"Expected total ({budget_summary.get('grand_total')} {budget_summary.get('currency')}) "
                        f"exceeds budget cap ({budget_summary.get('budget_cap')}) by {budget_summary.get('deficit')}."
                    ),
                    field="budget_summary",
                )
            )
        elif budget_summary.get("upper_exceeds_budget"):
            issues.append(
                ValidationIssue(
                    agent="budget_agent",
                    type="upper_budget_exceeded",
                    severity="warning",
                    message=(
                        f"Upper estimated total ({budget_summary.get('upper_estimated_total')} {budget_summary.get('currency')}) "
                        f"exceeds budget cap ({budget_summary.get('budget_cap')})."
                    ),
                    field="budget_summary.upper_estimated_total",
                )
            )
        if budget_summary.get("budget_status") == "INCOMPLETE":
            issues.append(
                ValidationIssue(
                    agent="budget_agent",
                    type="incomplete_budget",
                    severity="warning",
                    message=f"Budget is INCOMPLETE due to missing inputs: {budget_summary.get('missing_inputs')}.",
                    field="budget_summary.missing_inputs",
                )
            )
        # Sanity check: catch absurdly inflated activities / entry fee estimates (e.g., package prices multiplied across all places)
        act_tot = _to_float(budget_summary.get("activities_total")) or 0.0
        f_tot = _to_float(budget_summary.get("flight_total")) or 0.0
        h_tot = _to_float(budget_summary.get("hotel_total")) or 0.0
        curr_b = str(budget_summary.get("currency") or "INR").upper()
        t_cnt = max(1, int(norm.get("travelers_count") or 1))
        d_cnt = max(1, int(norm.get("calendar_days") or 1))
        per_p_day_cap = max_activities_per_person_day(curr_b)
        cap_exceeded = per_p_day_cap is not None and act_tot > per_p_day_cap * t_cnt * d_cnt
        ratio_exceeded = (f_tot + h_tot) > 0 and act_tot > MAX_ACTIVITIES_CORE_RATIO * (f_tot + h_tot)
        if act_tot > 0 and (cap_exceeded or ratio_exceeded):
            issues.append(
                ValidationIssue(
                    agent="budget_agent",
                    type="outlier_activities_cost",
                    severity="warning",
                    message=(
                        f"Activities total ({act_tot:g} {curr_b}) looks unusually high relative to trip duration/core costs "
                        "(check for tour-package prices applied per attraction)."
                    ),
                    field="budget_summary.activities_total",
                )
            )
    else:
        checks_skipped.append("budget_validation")

    # 6. Itinerary validation
    if itinerary_md or itinerary_data:
        checks_run.append("itinerary_validation")
        nights_val = norm.get("nights")
        cal_days_val = norm.get("calendar_days")
        if itinerary_md and nights_val is not None:
            for msg in validate_hotel_nights_consistency(itinerary_md, nights_val, cal_days_val):
                issues.append(
                    ValidationIssue(
                        agent="itinerary_agent",
                        type="night_count_mismatch",
                        severity="critical",
                        message=msg,
                        field="itinerary",
                    )
                )
        for day in (itinerary_data.get("days") or []):
            acts = [a for a in (day.get("activities") or []) if a.get("activity_type") == "sightseeing"]
            has_full_day = any((a.get("duration_minutes") or 0) >= 300 for a in acts)
            if has_full_day and len(acts) > 1:
                issues.append(
                    ValidationIssue(
                        agent="itinerary_agent",
                        type="impossible_daily_schedule",
                        severity="critical",
                        message=f"Day {day.get('day')} schedules a full-day park alongside {len(acts) - 1} other attraction(s).",
                        field="itinerary_results.days",
                    )
                )
            elif len(acts) > 4:
                issues.append(
                    ValidationIssue(
                        agent="itinerary_agent",
                        type="overpacked_day",
                        severity="warning",
                        message=f"Day {day.get('day')} has {len(acts)} sightseeing stops; schedule may be rushed.",
                        field="itinerary_results.days",
                    )
                )
    else:
        checks_skipped.append("itinerary_validation")

    # 7. Evidence validation
    if budget_data or flight_data or transport_data:
        checks_run.append("evidence_validation")
        for cat in (budget_data.get("categories") or []):
            if isinstance(cat, dict) and cat.get("price_type") == "actual_quote" and not cat.get("source"):
                issues.append(
                    ValidationIssue(
                        agent="budget_agent",
                        type="missing_price_evidence",
                        severity="critical",
                        message=f"Category '{cat.get('category')}' is marked actual_quote without a provider source.",
                        field="budget_results_data.categories",
                    )
                )
        if flight_data.get("price_type") == "actual_quote" and not flight_data.get("source"):
            issues.append(
                ValidationIssue(
                    agent="flight_agent",
                    type="missing_flight_source",
                    severity="critical",
                    message="Flight fare is marked actual_quote without a source provider.",
                    field="flight_results_data.source",
                )
            )
    else:
        checks_skipped.append("evidence_validation")

    critical_targets = sorted({i.agent for i in issues if i.severity == "critical"})
    if critical_targets:
        status = "revision_required"
    elif issues or checks_skipped:
        status = "passed_with_warnings"
    else:
        status = "passed"

    return ValidationReport(
        status=status,
        issues=issues,
        checks_run=checks_run,
        checks_skipped=checks_skipped,
        revision_targets=critical_targets,
        retrieved_at=utc_now_iso(),
    )


def critic_agent(state: TravelState) -> dict[str, Any]:
    """LangGraph Critic node (Agent 10): validate complete draft plan and emit structured report."""
    started = time.perf_counter()
    report = validate_trip_plan(state)
    rev_count = int(state.get("revision_count") or 0)
    if report.status == "revision_required":
        rev_count += 1

    logger.info(
        "[critic_agent] status=%s issues=%d critical_targets=%s rev_count=%d in %.2fs",
        report.status,
        len(report.issues),
        report.revision_targets,
        rev_count,
        time.perf_counter() - started,
    )
    return {
        "validation_results": report.model_dump(),
        "revision_targets": report.revision_targets,
        "revision_count": rev_count,
        "agent_statuses": {
            "critic_agent": "completed" if report.status in {"passed", "passed_with_warnings"} else "partial"
        },
        "messages": [
            AIMessage(
                content=(
                    f"Critic validation status={report.status} "
                    f"({len(report.issues)} issue(s), {len(report.checks_run)} checks run, "
                    f"{len(report.checks_skipped)} skipped)."
                )
            )
        ],
        "llm_calls": 0,
    }
