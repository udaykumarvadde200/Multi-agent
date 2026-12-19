"""Human-in-the-Loop interrupt nodes (flight selection, hotel selection, draft approval)."""

from __future__ import annotations

from datetime import date, datetime
import re
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import interrupt

from src.agents.destination_discovery_agent import enrich_missing_attraction_coordinates
from src.state import TravelState

MAX_CLARIFY_ATTEMPTS = 2


def _has_past_dep_date(constraints: dict[str, Any]) -> bool:
    dep = str(constraints.get("departure_date") or "").strip()
    if dep:
        try:
            if datetime.strptime(dep, "%Y-%m-%d").date() < date.today():
                return True
        except ValueError:
            pass
    return any("in the past" in str(e).lower() for e in (constraints.get("validation_errors") or []))


def get_missing_detail_fields(state: TravelState) -> tuple[list[dict[str, Any]], list[str]]:
    """Return missing or invalid trip detail fields needed before calling live booking APIs."""
    selected = set(state.get("selected_agents") or [])
    norm = state.get("normalized_constraints") or state.get("trip_constraints") or {}
    validation_errors = [str(e) for e in (norm.get("validation_errors") or []) if str(e).strip()]

    needs_flight = "flight_agent" in selected
    needs_hotel = "hotel_agent" in selected
    needs_budget = "budget_agent" in selected
    if not (needs_flight or needs_hotel or needs_budget):
        return [], []

    dep_str = str(norm.get("departure_date") or "").strip()
    ret_str = str(norm.get("return_date") or "").strip()
    has_dep_err = _has_past_dep_date(norm) or any("departure_date" in e.lower() for e in validation_errors)
    has_ret_err = any("return_date" in e.lower() for e in validation_errors)

    fields: list[dict[str, Any]] = []
    if (needs_flight or needs_hotel) and not (norm.get("destination") or norm.get("destination_iata")):
        fields.append(
            {
                "key": "destination",
                "label": "Destination City or Airport (IATA)",
                "type": "text",
                "placeholder": "e.g. Goa or GOI",
                "value": str(norm.get("destination") or ""),
                "required": True,
            }
        )
    if needs_flight and not (norm.get("origin") or norm.get("origin_iata")):
        fields.append(
            {
                "key": "origin",
                "label": "Origin City or Airport (IATA)",
                "type": "text",
                "placeholder": "e.g. Hyderabad or HYD",
                "value": str(norm.get("origin") or ""),
                "required": True,
            }
        )
    if (needs_flight or needs_hotel) and (not dep_str or has_dep_err):
        fields.append(
            {
                "key": "departure_date",
                "label": "Departure Date",
                "type": "date",
                "placeholder": "YYYY-MM-DD",
                "value": "" if has_dep_err else dep_str,
                "required": True,
            }
        )
    if (needs_hotel and (not ret_str or has_dep_err or has_ret_err)) or (
        needs_flight and needs_budget and not ret_str and not norm.get("nights")
    ):
        fields.append(
            {
                "key": "return_date",
                "label": "Return Date",
                "type": "date",
                "placeholder": "YYYY-MM-DD",
                "value": "" if has_ret_err else ret_str,
                "required": True,
            }
        )
    if (needs_hotel or needs_budget) and not norm.get("travelers_count"):
        fields.append(
            {
                "key": "travelers_count",
                "label": "Number of Travelers",
                "type": "number",
                "placeholder": "e.g. 2",
                "value": "",
                "required": True,
            }
        )
    if fields and needs_budget and norm.get("budget_amount") is None:
        fields.append(
            {
                "key": "budget",
                "label": "Total Budget Cap (optional, with currency)",
                "type": "text",
                "placeholder": "e.g. 80000 INR",
                "value": "",
                "required": False,
            }
        )
    return fields, validation_errors


def should_clarify_details(state: TravelState) -> bool:
    """Pause for human clarification only while required trip details are missing/invalid."""
    if int(state.get("clarify_attempts") or 0) >= MAX_CLARIFY_ATTEMPTS:
        return False
    fields, _ = get_missing_detail_fields(state)
    return bool(fields)


def clarify_details_node(state: TravelState) -> dict[str, Any]:
    """Pause mid-workflow to ask the human for missing/invalid trip details, then continue."""
    fields, validation_errors = get_missing_detail_fields(state)
    if not fields:
        return {}

    reply = interrupt(
        {
            "step": "clarify_details",
            "question": "Please provide these missing trip details so I can fetch live options and continue:",
            "fields": fields,
            "validation_errors": validation_errors,
        }
    )

    if isinstance(reply, dict) and isinstance(reply.get("details"), dict):
        details = reply["details"]
    elif isinstance(reply, dict):
        details = reply
    else:
        details = {}

    constraints = dict(state.get("trip_constraints") or {})
    clarified_parts: list[str] = []

    for key in ("origin", "destination", "departure_date", "return_date", "travelers_count", "budget"):
        raw_val = details.get(key)
        text = str(raw_val).strip() if raw_val is not None else ""
        if not text:
            continue
        if key in {"origin", "destination"}:
            constraints[key] = text
            constraints[f"{key}_iata"] = text.upper() if (len(text) == 3 and text.isalpha()) else ""
            clarified_parts.append(f"{'from' if key == 'origin' else 'to'} {text}")
        elif key == "travelers_count":
            try:
                count = int(text)
                if count > 0:
                    constraints["travelers_count"] = count
                    clarified_parts.append(f"for {count} travelers")
            except ValueError:
                pass
        elif key == "departure_date":
            constraints["departure_date"] = text
            clarified_parts.append(f"departure {text}")
        elif key == "return_date":
            constraints["return_date"] = text
            clarified_parts.append(f"return {text}")
        elif key == "budget":
            constraints["budget"] = text
            clarified_parts.append(f"budget {text}")

    base_query = re.sub(r"\n?\[Clarified details:[^\]]*\]$", "", str(state.get("user_query") or "")).strip()
    new_query = (
        f"{base_query}\n[Clarified details: {', '.join(clarified_parts)}]"
        if clarified_parts
        else base_query
    )
    attempts = int(state.get("clarify_attempts") or 0) + 1
    return {
        "trip_constraints": constraints,
        "user_query": new_query,
        "clarify_attempts": attempts,
        "messages": [AIMessage(content="Trip details updated by human; continuing workflow.")],
    }


def _numeric_cost(value: Any, default: float = float("inf")) -> float:
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return default


def select_flight_node(state: TravelState) -> dict[str, Any]:
    """Pause so the human manually selects their preferred flight & cabin class."""
    options = state.get("flight_options") or []
    if not options:
        return {}

    choice = interrupt(
        {
            "step": "select_flight",
            "question": f"Choose your preferred flight & cabin class ({len(options)} options, cheapest to highest):",
            "options": options,
        }
    )
    choice_id = str((choice or {}).get("choice_id", "")).strip()
    selected = next((opt for opt in options if opt["id"] == choice_id), None)
    if selected is None:
        raise ValueError(f"Unknown flight choice_id '{choice_id}'.")
    selected = {**selected, "user_selected": True}
    return {
        "selected_flight": selected,
        "flight_results": f"User-Selected Live Flight: {selected['label']}\nDetails: {selected}",
        "messages": [AIMessage(content=f"Selected flight: {selected['label']}")],
    }


def select_attractions_node(state: TravelState) -> dict[str, Any]:
    """Pause so the human selects which discovered attractions to include in the trip."""
    discovered = state.get("attraction_options") or state.get("discovered_attractions") or []
    existing_selected = state.get("selected_attractions") or []
    if existing_selected:
        enriched = enrich_missing_attraction_coordinates(existing_selected)
        return {"selected_attractions": enriched}
    if not discovered:
        return {"selected_attractions": []}

    choice = interrupt(
        {
            "step": "select_attractions",
            "multi_select": True,
            "question": f"Select the attractions you want to visit ({len(discovered)} discovered):",
            "options": discovered,
            "city_segments": state.get("city_segments", []),
        }
    )

    choice_ids: list[str] = []
    if isinstance(choice, dict):
        if isinstance(choice.get("choice_ids"), list):
            choice_ids = [str(c).strip() for c in choice["choice_ids"] if str(c).strip()]
        elif choice.get("choice_id"):
            choice_ids = [str(choice["choice_id"]).strip()]
    elif isinstance(choice, list):
        choice_ids = [str(c).strip() for c in choice if str(c).strip()]

    id_set = set(choice_ids)
    chosen = [a for a in discovered if a.get("id") in id_set or a.get("name") in id_set]
    if not chosen:
        if choice_ids:
            raise ValueError(f"Unknown attraction selection '{choice_ids}'.")
        raise ValueError("Please select at least one attraction to continue.")

    enriched = enrich_missing_attraction_coordinates(chosen)
    names = [a["name"] for a in enriched]
    return {
        "selected_attractions": enriched,
        "selected_hotel": {},
        "selected_hotels": {},
        "hotel_options": [],
        "hotel_segments": [],
        "hotel_search_signature": "",
        "messages": [AIMessage(content=f"Selected attractions: {', '.join(names)}")],
    }


def select_hotel_node(state: TravelState) -> dict[str, Any]:
    """Pause so the human manually selects their hotel and bed-sharing option (per city segment when multi-city)."""
    hotel_segments = state.get("hotel_segments") or []
    selected_hotels = dict(state.get("selected_hotels") or {})

    active_seg: dict[str, Any] | None = None
    if len(hotel_segments) > 1:
        for seg in hotel_segments:
            seg_id = str(seg.get("segment_id") or "")
            if seg_id and seg_id not in selected_hotels and (seg.get("options") or []):
                active_seg = seg
                break
        if active_seg is None:
            return {}
        options = active_seg.get("options") or []
    else:
        options = state.get("hotel_options") or []
        if not options:
            return {}
        if hotel_segments:
            active_seg = hotel_segments[0]

    norm = state.get("normalized_constraints") or state.get("trip_constraints") or {}
    travelers = int(norm.get("travelers_count") or 1)
    if active_seg and len(hotel_segments) > 1:
        hotel_question = (
            f"Segment {len(selected_hotels) + 1}/{len(hotel_segments)} — {active_seg.get('city')} "
            f"({active_seg.get('check_in_date')} to {active_seg.get('check_out_date')}, "
            f"{active_seg.get('nights')} nights): choose your preferred hotel & room ({len(options)} options):"
        )
    elif travelers > 1:
        hotel_question = (
            f"For {travelers} travelers, choose your preferred hotel & room-sharing option "
            f"({len(options)} options, ranked by location, stay price, and rating):"
        )
    else:
        hotel_question = f"Choose your preferred hotel option ({len(options)} options, ranked by location & value):"

    payload: dict[str, Any] = {
        "step": "select_hotel",
        "question": hotel_question,
        "options": options,
    }
    if active_seg:
        payload["segment_id"] = active_seg.get("segment_id", "")
        payload["city"] = active_seg.get("city", "")
        payload["check_in_date"] = active_seg.get("check_in_date", "")
        payload["check_out_date"] = active_seg.get("check_out_date", "")
        payload["nights"] = active_seg.get("nights")

    choice = interrupt(payload)
    choice_id = str((choice or {}).get("choice_id", "")).strip()
    selected = next((opt for opt in options if opt["id"] == choice_id), None)
    if selected is None:
        raise ValueError(f"Unknown hotel choice_id '{choice_id}'.")

    seg_id = (active_seg or {}).get("segment_id") or selected.get("segment_id") or "seg_0_default"
    selected = {**selected, "user_selected": True}
    selected_hotels[seg_id] = selected
    if len(hotel_segments) > 1:
        summary_lines = [
            f"- {opt.get('city') or sid} ({opt.get('check_in_date')} to {opt.get('check_out_date')}): {opt['label']}"
            for sid, opt in selected_hotels.items()
        ]
        hotel_results = "User-Selected Live Hotels (Multi-City):\n" + "\n".join(summary_lines)
    else:
        hotel_results = f"User-Selected Live Hotel: {selected['label']}\nDetails: {selected}"

    return {
        "selected_hotel": selected,
        "selected_hotels": selected_hotels,
        "hotel_results": hotel_results,
        "messages": [AIMessage(content=f"Selected hotel: {selected['label']}")],
    }


def human_approval_agent(state: TravelState) -> dict[str, Any]:
    """Pause execution for human review of the draft itinerary or switching selections."""
    # Do not wrap interrupt() in try/except. LangGraph uses it to pause execution.
    review = interrupt(
        {
            "step": "approve_itinerary",
            "question": "Do you approve this itinerary, want revisions, or wish to change attractions/flight/hotel?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "selected_agents": state.get("selected_agents", []),
            "supervisor_reasoning": state.get("supervisor_reasoning", ""),
            "can_change_flight": bool(state.get("flight_options")),
            "can_change_attractions": bool(state.get("attraction_options") or state.get("discovered_attractions")),
            "can_change_hotel": bool(state.get("hotel_options") or state.get("hotel_segments")),
            "budget_status": (state.get("budget_summary") or {}).get("budget_status"),
            "validation_results": state.get("validation_results") or {},
            "agent_statuses": state.get("agent_statuses") or {},
            "revision_attempts": int(state.get("revision_attempts") or 0),
            "expected_response": {
                "approved": True,
                "action": "approve | revise | change_flight | change_attractions | change_hotel",
                "feedback": "Optional revision feedback",
            },
        }
    )

    review_data = review if isinstance(review, dict) else {}
    raw_action = str(review_data.get("action") or "").strip().lower()
    if raw_action not in {"approve", "revise", "change_flight", "change_attractions", "change_hotel"}:
        raw_action = "approve" if bool(review_data.get("approved", False)) else "revise"

    human_feedback = str(review_data.get("feedback", "")).strip()
    attempts = int(state.get("revision_attempts") or 0)

    if raw_action == "change_flight":
        return {
            "approved": False,
            "approval_action": "change_flight",
            "selected_flight": {},
            "human_feedback": human_feedback,
            "messages": [AIMessage(content="Human chose to re-select flight.")],
        }
    if raw_action == "change_attractions":
        return {
            "approved": False,
            "approval_action": "change_attractions",
            "selected_attractions": [],
            "human_feedback": human_feedback,
            "messages": [AIMessage(content="Human chose to update selected attractions.")],
        }
    if raw_action == "change_hotel":
        return {
            "approved": False,
            "approval_action": "change_hotel",
            "selected_hotel": {},
            "selected_hotels": {},
            "human_feedback": human_feedback,
            "messages": [AIMessage(content="Human chose to re-select hotel & room.")],
        }
    if raw_action == "approve":
        return {
            "approved": True,
            "approval_action": "approve",
            "human_feedback": human_feedback,
            "revision_attempts": attempts,
            "messages": [AIMessage(content="Human approval step completed.")],
        }

    attempts += 1
    return {
        "approved": False,
        "approval_action": "revise",
        "human_feedback": human_feedback,
        "revision_attempts": attempts,
        "messages": [AIMessage(content="Human requested itinerary revisions.")],
    }
