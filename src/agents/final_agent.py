"""Final response agent: polishes the approved itinerary and enforces verified budgets."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.budget_agent import _replace_or_append_verified_budget
from src.agents.itinerary_agent import _build_presentation_rules, _enforce_exact_nights
from src.budget_engine import validate_final_response_consistency
from src.llm import _clip_text, llm, logger, resolve_dep
from src.state import TravelState


def final_agent(state: TravelState) -> dict[str, Any]:
    """Produce the final polished response with Python-verified Section 6 budget numbers."""
    started = time.perf_counter()
    if state.get("approved", False):
        review_instruction = (
            "The user approved the draft. Preserve its decisions while polishing it."
        )
    else:
        review_instruction = f"""
The user requested a revision. Apply this feedback carefully:
{state.get('human_feedback', '') or 'Improve the draft before finalizing it.'}
"""

    norm = state.get("normalized_constraints") or {}
    budget_summary = state.get("budget_summary") or {}
    presentation_rules = _build_presentation_rules(norm, budget_summary)

    selected_attrs = [a.get("name") for a in (state.get("selected_attractions") or []) if a.get("name")]
    city_segs = state.get("city_segments") or []
    attr_line = f"\nSelected Attractions: {', '.join(selected_attrs)}" if selected_attrs else ""
    seg_line = (
        "\nCity Stay Segments: "
        + "; ".join(
            f"{s.get('city')} ({s.get('check_in_date')} to {s.get('check_out_date')}, {s.get('nights')} nights)"
            for s in city_segs
        )
        if city_segs
        else ""
    )

    final_prompt = f"""
Generate the final travel response for the user.

Human Review:
{review_instruction}

User Request:
{state['user_query']}{attr_line}{seg_line}

Validated Constraints (MUST match exact nights, calendar_days, travelers_count):
{norm}

Deterministic Budget Summary (DO NOT alter Python-calculated totals or budget_status):
{budget_summary}

Flights:
{_clip_text(state.get('flight_results', ''), 1500)}

Hotels:
{_clip_text(state.get('hotel_results', ''), 1500)}

Weather:
{_clip_text(state.get('weather_results', ''), 1000)}

Budget Breakdown:
{_clip_text(state.get('budget_results', ''), 1500)}

Draft Itinerary:
{_clip_text(state.get('itinerary', ''), 6000)}

Format the final answer beautifully using these sections:
1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations

Important:
- If budget_status is OVER_BUDGET, lead with the budget result before the rest of the sections.
{presentation_rules}
- Include weather-based travel advice and incorporate human feedback when revision was requested.
"""

    active_llm = resolve_dep("llm", llm)
    try:
        response = active_llm.invoke(
            [
                SystemMessage(content="You are a professional AI travel booking assistant."),
                HumanMessage(content=final_prompt),
            ]
        )
        final_text = str(response.content)
        llm_calls = 1
    except Exception as exc:
        logger.warning("[final_agent] LLM failed (%s); returning fallback summary", type(exc).__name__)
        final_text = (
            str(state.get("itinerary") or "").strip()
            or "Your travel draft could not be polished due to a temporary model error."
        )
        llm_calls = 0

    if norm.get("nights") is not None:
        final_text, repair_calls = _enforce_exact_nights(final_text, norm, active_llm if llm_calls else None)
        llm_calls += repair_calls

    if budget_summary:
        final_text = _replace_or_append_verified_budget(final_text, budget_summary, norm)

    consistency_issues = validate_final_response_consistency(final_text, budget_summary, norm)
    if consistency_issues:
        logger.warning("[final_agent] consistency warning: %s", consistency_issues)

    logger.info("[final_agent] completed in %.2fs", time.perf_counter() - started)
    return {
        "final_response": final_text,
        "messages": [AIMessage(content=final_text)],
        "llm_calls": llm_calls,
    }
