"""Comprehensive 15-scenario test suite for the 10-agent parallel Travel Planner specification."""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import requests
from langgraph.checkpoint.memory import MemorySaver


class TestMultiAgentSpec15Scenarios(unittest.TestCase):
    def test_01_normal_domestic_trip_parallel_workflow_and_critic_pass(self):
        """Scenario 1: Full parallel fan-out [flight, hotel, destination, weather] -> route -> transport -> budget -> itinerary -> critic -> approval."""
        import src.backend as backend
        import src.graph as graph_mod

        compiled = graph_mod.graph.compile(checkpointer=MemorySaver())

        def fake_llm_text(sys_p, user_p):
            if "guardrail" in sys_p.lower():
                return '{"allowed": true, "reason": ""}'
            if "route work" in sys_p.lower():
                return (
                    '{"selected_agents":["flight_agent","hotel_agent","destination_agent","weather_agent","budget_agent","itinerary_agent"],'
                    '"trip_constraints":{"destination":"Goa","cities":["Goa"],"origin":"Hyderabad","origin_iata":"HYD","destination_iata":"GOI",'
                    '"departure_date":"2027-02-10","return_date":"2027-02-13","travelers_count":2,"budget":"80000 INR"},"reasoning":"Full trip"}'
                )
            if "unit costs" in sys_p.lower():
                return '{"food_per_person_per_day": 800, "local_transport_per_day": 1000, "activities_total": 1000, "miscellaneous_total": 500, "currency": "INR"}'
            return '{"observations":[]}'

        def fake_json(raw):
            import json
            return json.loads(raw)

        fake_pf_res = {
            "status": "success",
            "available": True,
            "source": "parallel_flights",
            "flights": [{"price": 5000, "currency": "INR", "airlines": ["IndiGo"], "flight_numbers": ["6E101"], "stops": 0, "trip_type": "one_way"}],
        }
        fake_hotel_res = {
            "status": "success",
            "available": True,
            "source": "serpapi_google_hotels",
            "checked_at_utc": "2026-12-19 08:00 UTC",
            "hotels": [
                {
                    "hotel_id": "h_goa_1",
                    "name": "Baga Stay",
                    "rate_per_night": 3000,
                    "currency": "INR",
                    "rating": 4.3,
                    "review_count": 200,
                    "coordinates": {"latitude": 15.5553, "longitude": 73.7517},
                }
            ],
        }
        fake_geo_res = {
            "status": "success",
            "available": True,
            "location": {
                "latitude": 15.4909,
                "longitude": 73.8278,
                "city": "Goa",
                "state": "Goa",
                "country": "India",
                "country_code": "in",
                "formatted": "Goa, India",
                "coordinates": {"latitude": 15.4909, "longitude": 73.8278},
            },
        }
        fake_places_res = {
            "status": "success",
            "available": True,
            "places": [
                {
                    "place_id": "p_baga",
                    "name": "Baga Beach",
                    "formatted_address": "Baga, Goa, India",
                    "city": "Goa",
                    "state": "Goa",
                    "country": "India",
                    "country_code": "in",
                    "latitude": 15.5553,
                    "longitude": 73.7517,
                    "coordinates": {"latitude": 15.5553, "longitude": 73.7517},
                    "categories": ["natural", "tourism.attraction"],
                    "distance_from_destination_m": 8000,
                }
            ],
        }
        fake_matrix = {
            "status": "success",
            "available": True,
            "routes": [{"origin_index": 0, "destination_index": 0, "distance_km": 4.5, "duration_minutes": 14.0, "travel_mode": "DRIVE", "provider": "geoapify_routes"}],
        }
        fake_serp_search = {
            "status": "success",
            "available": True,
            "results": [
                {"title": "Goa Taxi Tariff", "url": "https://goatourism.gov.in/taxi", "domain": "goatourism.gov.in", "snippet": "Airport taxi INR 1200."},
                {"title": "Goa Guide", "url": "https://travelguide.example.com/goa", "domain": "travelguide.example.com", "snippet": "Taxi costs INR 1400."},
            ],
        }
        fake_jina = {"status": "success", "available": True, "content": "Standard prepaid taxi fare is INR 1200."}

        with (
            patch.object(graph_mod, "get_travel_graph", return_value=compiled),
            patch.object(backend, "_llm_text", side_effect=fake_llm_text),
            patch.object(backend, "_json_from_llm", side_effect=fake_json),
            patch.object(backend, "llm", SimpleNamespace(invoke=lambda *a, **kw: SimpleNamespace(content="Plan ready (3 nights)."))),
            patch.object(backend, "search_parallel_flights", return_value=fake_pf_res),
            patch.object(backend, "search_aviationstack_routes", return_value={"available": True, "flights": [{"airline": "IndiGo"}]}),
            patch.object(backend, "search_serpapi_hotels", return_value=fake_hotel_res),
            patch.object(backend, "geocode_geoapify", return_value=fake_geo_res),
            patch.object(backend, "search_geoapify_places", return_value=fake_places_res),
            patch.object(backend, "compute_geoapify_route_matrix", return_value=fake_matrix),
            patch.object(backend, "search_serpapi_google_search", return_value=fake_serp_search),
            patch.object(backend, "fetch_webpage_jina", return_value=fake_jina),
            patch.object(backend, "search_tavily", return_value={"available": True, "results": [{"title": "Sunny Feb"}]}),
        ):
            out = graph_mod.run_travel_agent("Plan a Goa trip from Hyderabad 2027-02-10 to 2027-02-13 for 2 travelers under 80000 INR")

        self.assertTrue(out["requires_approval"])
        self.assertEqual(out["interrupt_step"], "approve_itinerary")
        statuses = out["agent_statuses"]
        for key in ("supervisor", "flight_agent", "hotel_agent", "destination_agent", "route_agent", "transport_agent", "budget_agent", "itinerary_agent", "critic_agent"):
            self.assertIn(key, statuses)
        self.assertEqual(out["flight_results_data"]["price_type"], "actual_quote")
        self.assertTrue(len(out["flight_results_data"]["return_options"]) >= 1)
        self.assertIn(out["validation_results"]["status"], {"passed", "passed_with_warnings"})

    def test_02_international_currency_exchange_rate_lookup(self):
        """Scenario 2: International trip currency conversion via free open.er-api.com + env fallback."""
        from src.travel_apis import get_exchange_rate

        mock_ok = MagicMock()
        mock_ok.status_code = 200
        mock_ok.json.return_value = {"rates": {"INR": 86.25}}
        with patch("src.travel_apis.requests.get", return_value=mock_ok):
            res = get_exchange_rate("USD", "INR")
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["rate"], 86.25)
        self.assertEqual(res["source"], "open_er_api")

        with patch("src.travel_apis.requests.get", side_effect=requests.Timeout("timeout")):
            fb = get_exchange_rate("USD", "INR")
        self.assertEqual(fb["status"], "fallback")
        self.assertEqual(fb["source"], "env_usd_inr_fallback")

    def test_03_and_05_and_06_group_trip_hotel_inconsistency_and_passenger_count(self):
        """Scenarios 3, 5, 6: Five-person budget math, hotel stay_total mismatch, and missing passenger count."""
        from src.agents.critic_agent import validate_trip_plan
        from src.budget_engine import calculate_budget

        calc = calculate_budget(
            {
                "flight_per_person": 4000,
                "flight_trip_type": "round_trip",
                "hotel_per_room_per_night": 3000,
                "rooms_needed": 3,
                "food_per_person_per_day": 700,
                "local_transport_per_day": 1500,
                "activities_total": 2500,
                "miscellaneous_total": 1000,
                "currency": "INR",
                "category_price_types": {"flights": "actual_quote", "hotels": "actual_quote"},
                "estimated_upper_delta": 3000,
            },
            {"travelers_count": 5, "nights": 3, "calendar_days": 4, "budget_amount": 80000, "currency": "INR"},
        )
        # Flights: 4000*5=20000, Hotel: 3000*3*3=27000, Food: 700*5*4=14000, Trans: 1500*4=6000, Act: 2500, Misc: 1000 -> 70500
        self.assertEqual(calc["grand_total"], "70500")
        self.assertEqual(calc["actual_total"], "47000")
        self.assertEqual(calc["estimated_expected_total"], "23500")
        self.assertEqual(calc["upper_estimated_total"], "73500")
        self.assertEqual(calc["per_person_total"], "14100")

        report = validate_trip_plan(
            {
                "selected_agents": ["flight_agent", "hotel_agent"],
                "normalized_constraints": {"travelers_count": None, "nights": 3, "return_date": "2027-02-13"},
                "selected_hotel": {"rate_per_night": 3000, "rooms_needed": 2, "stay_total": 9000},  # Should be 18000!
                "selected_flight": {"trip_type": "one_way", "legs": 1},
            }
        )
        types = {i.type for i in report.issues}
        self.assertEqual(report.status, "revision_required")
        self.assertIn("missing_passenger_count", types)
        self.assertIn("hotel_price_inconsistency", types)
        self.assertIn("missing_return_flight", types)

    def test_04_missing_return_flight_detected_by_critic(self):
        """Scenario 4: Missing return flight when return_date is set."""
        from src.agents.critic_agent import validate_trip_plan

        report = validate_trip_plan(
            {
                "selected_agents": ["flight_agent"],
                "normalized_constraints": {"travelers_count": 2, "return_date": "2027-02-13"},
                "selected_flight": {"trip_type": "one_way", "legs": 1},
                "flight_results_data": {"return_options": []},
            }
        )
        self.assertIn("missing_return_flight", {i.type for i in report.issues})
        self.assertIn("flight_agent", report.revision_targets)

    def test_07_wrong_country_attraction_rejected_deterministically(self):
        """Scenario 7: Goa, Philippines (Camarines Sur) rejected for destination Goa, India."""
        from src.agents.critic_agent import validate_trip_plan
        from src.geo_validator import partition_places_by_destination

        goa_india = {"latitude": 15.4909, "longitude": 73.8278, "country": "India", "country_code": "in", "state": "Goa"}
        valid, rejected = partition_places_by_destination(
            [
                {"name": "Baga Beach", "latitude": 15.5553, "longitude": 73.7517, "country": "India", "state": "Goa"},
                {"name": "Goa Plaza", "latitude": 13.6978, "longitude": 123.4912, "country": "Philippines", "formatted_address": "Goa, Camarines Sur, Philippines"},
            ],
            goa_india,
        )
        self.assertEqual([v["name"] for v in valid], ["Baga Beach"])
        self.assertEqual(len(rejected), 1)
        self.assertIn("country_mismatch", rejected[0]["reason"])

        crit = validate_trip_plan(
            {
                "destination_coordinates": goa_india,
                "attraction_options": [{"name": "Goa Plaza", "latitude": 13.6978, "longitude": 123.4912, "country": "Philippines"}],
            }
        )
        self.assertEqual(crit.status, "revision_required")
        self.assertIn("geographical_mismatch", {i.type for i in crit.issues})

    def test_08_and_09_and_15_transport_price_research_conflicts_and_no_results(self):
        """Scenarios 8, 9, 15: Missing transport prices trigger research; conflicting sources yield range; empty yields unavailable."""
        from src.agents.price_research_agent import research_missing_price
        from src.agents.transport_agent import transport_agent
        from src.travel_apis import is_safe_public_url

        # SSRF safety check on Jina Reader URL validator
        self.assertFalse(is_safe_public_url("http://127.0.0.1:8000/secret"))
        self.assertFalse(is_safe_public_url("http://localhost/admin"))
        self.assertFalse(is_safe_public_url("file:///etc/passwd"))
        self.assertTrue(is_safe_public_url("https://goatourism.gov.in/taxi"))

        t_out = transport_agent(
            {
                "normalized_constraints": {"destination": "Goa", "currency": "INR", "travelers_count": 2, "calendar_days": 3},
                "route_results": {"status": "unavailable", "airport_to_hotel": {}, "hotel_to_attractions": []},
            }
        )
        self.assertTrue(t_out["transport_results"]["needs_price_research"])
        self.assertGreaterEqual(len(t_out["pending_price_requests"]), 2)

        # Conflicting independent prices -> range + medium confidence; incompatible unit excluded!
        item_res, s_cnt, _, _ = research_missing_price(
            t_out["pending_price_requests"][0],
            search_fn=lambda q, num=5: {
                "status": "success",
                "available": True,
                "results": [
                    {"title": "Official", "url": "https://official.example.com/a", "domain": "official.example.com", "snippet": "INR 1000"},
                    {"title": "Blog", "url": "https://blog.example.org/b", "domain": "blog.example.org", "snippet": "INR 2000"},
                ],
            },
            extract_fn=lambda u, max_chars=2500: {"available": True, "content": ""},
            llm_text_fn=lambda s, p: (
                '{"observations":['
                '{"amount":1000,"currency":"INR","unit":"per_journey","source_url":"https://official.example.com/a"},'
                '{"amount":2000,"currency":"INR","unit":"per_journey","source_url":"https://blog.example.org/b"},'
                '{"amount":5000,"currency":"INR","unit":"total_stay","source_url":"https://blog.example.org/b"}]}'
            ),
            json_fn=__import__("json").loads,
        )
        self.assertEqual(s_cnt, 2)
        self.assertEqual(item_res.price_type, "estimated")
        self.assertEqual(item_res.estimated_min, 1000.0)
        self.assertEqual(item_res.estimated_max, 2000.0)
        self.assertEqual(item_res.recommended_budget, 1500.0)
        self.assertEqual(item_res.confidence, "medium")

        # Empty results -> unavailable, never fabricated!
        empty_res, _, _, _ = research_missing_price(
            t_out["pending_price_requests"][0],
            search_fn=lambda q, num=5: {"status": "no_results", "available": False, "results": []},
        )
        self.assertEqual(empty_res.price_type, "unavailable")
        self.assertIsNone(empty_res.recommended_budget)

    def test_10_and_14_api_timeout_and_incomplete_route_matrix_never_fabricates_road_distance(self):
        """Scenarios 10 & 14: Route Matrix failure yields unavailable (NOT straight-line road distance)."""
        from src.route_planner import compute_route_network
        from src.travel_apis import parse_serpapi_google_search_response, search_serpapi_google_search

        net = compute_route_network(
            hotel={"name": "Test Hotel", "latitude": 15.55, "longitude": 73.75},
            airport_coords={"latitude": 15.38, "longitude": 73.83},
            attractions=[{"name": "Baga Beach", "latitude": 15.56, "longitude": 73.75}],
            route_matrix_fn=lambda *a, **kw: {"status": "api_error", "available": False, "routes": []},
        )
        self.assertEqual(net["status"], "unavailable")
        self.assertIsNone(net["airport_to_hotel"]["distance_km"])
        self.assertEqual(net["airport_to_hotel"]["status"], "unavailable")

        with patch.dict(os.environ, {"SERPAPI_API_KEY": "secret_serp"}), patch(
            "src.travel_apis.requests.get", side_effect=requests.Timeout("api_key=secret_serp timed out")
        ), patch("src.travel_apis.time.sleep", return_value=None):
            res = search_serpapi_google_search("goa taxi tariff")
        self.assertEqual(res["status"], "api_error")
        self.assertEqual(res["results"], [])

        incomplete = parse_serpapi_google_search_response({"organic_results": [{"title": "No link"}]}, query="x")
        self.assertEqual(incomplete["status"], "no_results")

    def test_11_and_12_and_13_upper_budget_exceeded_impossible_schedule_and_no_hotels(self):
        """Scenarios 11, 12, 13: Upper-bound budget overrun, theme park pacing, and no available hotel."""
        from src.agents.critic_agent import validate_trip_plan
        from src.budget_engine import calculate_budget
        from src.itinerary_optimizer import build_daily_schedule

        # Scenario 11: expected fits cap (50000), upper exceeds cap (55000 > 52000)
        calc = calculate_budget(
            {
                "flight_per_person": 10000,
                "flight_trip_type": "round_trip",
                "hotel_per_room_per_night": 5000,
                "rooms_needed": 1,
                "food_per_person_per_day": 1000,
                "local_transport_per_day": 1000,
                "activities_total": 3000,
                "currency": "INR",
                "estimated_upper_delta": 5000,
            },
            {"travelers_count": 2, "nights": 3, "calendar_days": 4, "budget_amount": 52000, "currency": "INR"},
        )
        self.assertEqual(calc["grand_total"], "50000")
        self.assertTrue(calc["upper_exceeds_budget"])

        # Scenario 12: Optimizer isolates full-day theme park; Critic flags impossible packed day
        days, warns = build_daily_schedule(
            attractions=[
                {"name": "Universal Studios Japan", "categories": ["entertainment.theme_park"], "latitude": 34.6654, "longitude": 135.4323},
                {"name": "Osaka Castle", "categories": ["heritage"], "latitude": 34.6873, "longitude": 135.5262},
                {"name": "Dotonbori", "categories": ["tourism.attraction"], "latitude": 34.6687, "longitude": 135.5013},
            ],
            hotel={"name": "Osaka Stay", "latitude": 34.69, "longitude": 135.50},
            route_results={},
            constraints={"destination": "Osaka", "calendar_days": 3, "nights": 2, "departure_date": "2027-03-01"},
        )
        park_day = next(d for d in days if any(a.title == "Universal Studios Japan" for a in d.activities))
        self.assertEqual(len([a for a in park_day.activities if a.activity_type == "sightseeing"]), 1)

        bad_sched = validate_trip_plan(
            {
                "selected_agents": ["hotel_agent"],
                "hotel_options": [],
                "selected_hotel": {},
                "budget_summary": {**calc, "budget_status": "WITHIN_BUDGET"},
                "itinerary_results": {
                    "days": [
                        {
                            "day": 2,
                            "activities": [
                                {"activity_type": "sightseeing", "title": "Universal Studios", "duration_minutes": 360},
                                {"activity_type": "sightseeing", "title": "Osaka Castle", "duration_minutes": 120},
                            ],
                        }
                    ]
                },
            }
        )
        issue_types = {i.type for i in bad_sched.issues}
        self.assertIn("upper_budget_exceeded", issue_types)
        self.assertIn("impossible_daily_schedule", issue_types)
        self.assertIn("no_available_hotel", issue_types)

    def test_ttl_cache_and_persistence_noop_when_pool_none(self):
        """Phase 6: TTLCache works cleanly without Redis and DB helpers fail safe when pool is None."""
        from src.repositories import TTLCache, ensure_domain_tables, persist_approval_record, persist_trip_snapshot

        cache = TTLCache(default_ttl_seconds=60)
        cache.set("k1", {"fare": 1234})
        self.assertEqual(cache.get("k1"), {"fare": 1234})
        self.assertIsNone(cache.get("missing"))
        self.assertFalse(ensure_domain_tables(None))
        self.assertFalse(persist_trip_snapshot(None, {"thread_id": "t1"}))
        self.assertFalse(persist_approval_record(None, "t1", action="approve", approved=True))

    def test_revise_using_feedback_skips_critic_hijack_and_includes_previous_draft(self):
        """Regression: action='revise' passes previous draft to itinerary_agent and returns straight to human_approval even if Critic flags a critical issue."""
        import src.backend as backend
        import src.graph as graph_mod
        from src.schemas import ValidationIssue, ValidationReport

        # 1. route_after_critic never hijacks user-initiated feedback revisions
        self.assertEqual(
            graph_mod.route_after_critic(
                {
                    "approval_action": "revise",
                    "validation_results": {"status": "revision_required", "revision_targets": ["destination_agent"]},
                    "revision_count": 1,
                }
            ),
            "human_approval",
        )

        # 2. itinerary_agent includes Previous Draft Itinerary & feedback in prompt
        captured = {}

        def fake_invoke(msgs):
            captured["prompt"] = msgs[-1].content
            return SimpleNamespace(content="Revised draft (3 nights).")

        with patch.object(backend, "llm", SimpleNamespace(invoke=fake_invoke)):
            res = backend.itinerary_agent(
                {
                    "user_query": "Goa trip",
                    "itinerary": "Day 1: Arrive in Goa. Day 2: Baga Beach.",
                    "human_feedback": "Replace Baga Beach on Day 2 with Fontainhas walk.",
                    "normalized_constraints": {"destination": "Goa", "nights": 3, "calendar_days": 4, "currency": "INR"},
                }
            )
        self.assertIn("Previous Draft Itinerary", captured["prompt"])
        self.assertIn("Day 2: Baga Beach.", captured["prompt"])
        self.assertIn("Replace Baga Beach on Day 2 with Fontainhas walk.", captured["prompt"])
        self.assertIn("Revised draft", res["itinerary"])

        # 3. _serialize_result exposes revision_attempts and max_revisions for UI counter
        ser = graph_mod._serialize_result(
            {"revision_attempts": 1, "itinerary": "v2", "messages": []},
            "thread_12345678",
        )
        self.assertEqual(ser["revision_attempts"], 1)
        self.assertEqual(ser["max_revisions"], graph_mod.MAX_ITINERARY_REVISIONS)

    def test_outlier_activity_entry_fee_405k_bug_prevented(self):
        """Regression: ₹9,000 tour package scrape must NOT become ₹9,000 × 3 × 15 = ₹405,000 activities total."""
        import src.backend as backend
        from src.agents.critic_agent import validate_trip_plan
        from src.agents.price_research_agent import _regex_extract_prices

        # Regex rejects tour package & hotel prices when extracting attraction_entry_fees
        hits = _regex_extract_prices(
            "Book our Hyderabad tour package for ₹9,000 per person. Hotel stay ₹4,500 per night. Museum entry ticket ₹50.",
            "INR",
            "per_person",
            "attraction_entry_fees",
        )
        self.assertEqual([h["amount"] for h in hits], [50.0])

        # budget_agent rejects ₹9,000 outlier scrape and does not multiply by all 15 discovered places
        with (
            patch.object(backend, "_llm_text", return_value='{"food_per_person_per_day":800,"local_transport_per_day":800,"activities_total":1500,"currency":"INR"}'),
            patch.object(backend, "_json_from_llm", side_effect=__import__("json").loads),
        ):
            out = backend.budget_agent(
                {
                    "user_query": "Hyderabad trip 3 travelers 3 days under 100000 INR",
                    "normalized_constraints": {"destination": "Hyderabad", "travelers_count": 3, "nights": 3, "calendar_days": 3, "budget_amount": 100000, "currency": "INR"},
                    "selected_flight": {"price": 21513, "currency": "INR", "trip_type": "round_trip", "legs": 1, "price_type": "actual_quote"},
                    "selected_hotel": {"rate_per_night": 1502, "rooms_needed": 1, "currency": "INR", "price": {"status": "provider_returned"}},
                    "attraction_options": [{"name": f"Place {i}"} for i in range(15)],
                    "price_research_results": {
                        "items": [
                            {"item": "attraction_entry_fees", "price_type": "estimated", "currency": "INR", "recommended_budget": 9000, "estimated_max": 9000, "confidence": "medium"}
                        ]
                    },
                }
            )
        self.assertEqual(out["budget_summary"]["activities_total"], "1500")
        self.assertNotEqual(out["budget_summary"]["activities_total"], "405000")

        # Critic flags outlier_activities_cost if absurd value ever enters summary
        report = validate_trip_plan(
            {
                "normalized_constraints": {"travelers_count": 3, "calendar_days": 3},
                "budget_summary": {"currency": "INR", "flight_total": "64539", "hotel_total": "4506", "activities_total": "405000", "grand_total": "482045", "budget_cap": "100000", "budget_status": "OVER_BUDGET", "deficit": "382045"},
            }
        )
        self.assertIn("outlier_activities_cost", {i.type for i in report.issues})

    def test_day1_and_final_day_chronological_time_slots(self):
        """Regression: Day 1 sightseeing after check-in must NOT be labeled 09:30."""
        import re
        from src.itinerary_optimizer import build_daily_schedule

        days, _ = build_daily_schedule(
            attractions=[
                {"name": "Salar Jung Museum", "latitude": 17.3713, "longitude": 78.4804},
                {"name": "Charminar", "latitude": 17.3616, "longitude": 78.4747},
                {"name": "Golconda Fort", "latitude": 17.3833, "longitude": 78.4011},
                {"name": "Hussain Sagar", "latitude": 17.4239, "longitude": 78.4738},
                {"name": "Birla Mandir", "latitude": 17.4062, "longitude": 78.4691},
                {"name": "Necklace Road", "latitude": 17.4250, "longitude": 78.4600},
            ],
            hotel={"name": "Test Hotel", "latitude": 17.3850, "longitude": 78.4867},
            route_results={},
            constraints={"destination": "Hyderabad", "calendar_days": 3, "nights": 2, "departure_date": "2026-12-25"},
        )
        for day in days:
            start_minutes = []
            for act in day.activities:
                m = re.search(r"(\d{2}):(\d{2})", act.time_slot)
                if m:
                    start_minutes.append(int(m.group(1)) * 60 + int(m.group(2)))
            self.assertEqual(start_minutes, sorted(start_minutes), f"Day {day.day} out of order: {[a.time_slot for a in day.activities]}")
        day1_sights = [a.time_slot for a in days[0].activities if a.activity_type == "sightseeing"]
        self.assertTrue(all("09:30" not in s for s in day1_sights))
        checkin_end_m = next(
            int(m.group(1)) * 60 + int(m.group(2))
            for a in days[0].activities if a.activity_type == "checkin"
            for m in [re.search(r"-\s*(\d{2}):(\d{2})", a.time_slot)] if m
        )
        first_sight_start_m = int(re.search(r"(\d{2}):(\d{2})", day1_sights[0]).group(1)) * 60 + int(re.search(r"(\d{2}):(\d{2})", day1_sights[0]).group(2))
        self.assertGreaterEqual(first_sight_start_m, checkin_end_m)

    def test_clock_driven_scheduler_respects_late_arrival_early_return_and_fx_policy(self):
        """Production checks: flight arrival/return times dynamically drive day windows; FX/IQR pricing works across INR/USD/JPY."""
        from src.agents.critic_agent import validate_trip_plan
        from src.itinerary_optimizer import build_daily_schedule
        from src.pricing_policy import max_activities_per_person_day, reject_price_outliers

        # 1. Flight arrives at 18:30 on Day 1 and return departs at 11:00 on Day 3 -> NO sightseeing crammed into Day 1 evening or Day 3 morning!
        days, warns = build_daily_schedule(
            attractions=[
                {"name": "National Museum", "categories": ["entertainment.museum"], "latitude": 12.97, "longitude": 77.59},
                {"name": "City Palace", "categories": ["heritage"], "latitude": 12.98, "longitude": 77.60},
            ],
            hotel={"name": "Central Hotel", "latitude": 12.975, "longitude": 77.595},
            route_results={"airport_to_hotel": {"status": "provider_returned", "duration_minutes": 30, "distance_km": 18}},
            constraints={"destination": "DemoCity", "calendar_days": 3, "nights": 2, "departure_date": "2027-03-01"},
            selected_flight={
                "arrival_time": "2027-03-01 18:30",
                "return_flight": {"departure_time": "2027-03-03 11:00"},
            },
        )
        self.assertEqual([a for a in days[0].activities if a.activity_type == "sightseeing"], [])
        self.assertEqual(len([a for a in days[1].activities if a.activity_type == "sightseeing"]), 2)
        self.assertEqual([a for a in days[2].activities if a.activity_type == "sightseeing"], [])

        # 2. FX-scaled Critic threshold works cleanly for JPY (no false positive on normal ¥6,000/day vs old 200 bug!)
        self.assertGreater(max_activities_per_person_day("JPY"), 5000.0)
        jpy_report = validate_trip_plan(
            {
                "normalized_constraints": {"travelers_count": 2, "calendar_days": 3},
                "budget_summary": {"currency": "JPY", "flight_total": "120000", "hotel_total": "90000", "activities_total": "18000", "grand_total": "240000", "budget_cap": "300000", "budget_status": "WITHIN_BUDGET"},
            }
        )
        self.assertNotIn("outlier_activities_cost", {i.type for i in jpy_report.issues})

        # 3. Robust MAD modified Z-score filter drops extreme tour-package spike while preserving normal tickets
        kept, dropped = reject_price_outliers([50.0, 60.0, 75.0, 100.0, 9000.0])
        self.assertEqual(dropped, [9000.0])
        self.assertNotIn(9000.0, kept)
        # Also verify legitimate price spread is NOT erroneously dropped
        kept_wide, dropped_wide = reject_price_outliers([1000.0, 1500.0, 2000.0, 2500.0])
        self.assertEqual(dropped_wide, [])
        self.assertEqual(len(kept_wide), 4)
        # And identical quotes with one extreme spike still catch the outlier
        kept_flat, dropped_flat = reject_price_outliers([100.0, 100.0, 100.0, 9000.0])
        self.assertEqual(dropped_flat, [9000.0])
        self.assertEqual(kept_flat, [100.0, 100.0, 100.0])


if __name__ == "__main__":
    unittest.main()
