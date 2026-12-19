import asyncio
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
import requests

import app
import src.custom_weather_mcp_server as weather_server
import src.mcp_client as mcp_client


def _fake_response(status_code: int, json_data=None, headers=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.text = f"status={status_code}"
    resp.json.return_value = json_data or {}
    if status_code >= 400:
        err = requests.HTTPError(f"HTTP {status_code}", response=resp)
        resp.raise_for_status.side_effect = err
    else:
        resp.raise_for_status.return_value = None
    return resp


class TestMCPRetriesAndExceptions(unittest.TestCase):
    def test_transient_timeout_then_success_sync_http(self):
        calls = []

        def fake_get(*_args, **_kwargs):
            calls.append(1)
            if len(calls) < 2:
                raise requests.Timeout("timed out")
            return _fake_response(200, {"ok": True})

        with patch("src.mcp_client.requests.get", side_effect=fake_get), patch("src.mcp_client.time.sleep") as mock_sleep:
            data = mcp_client._request_json_with_retry("https://example.com", {}, 5.0, "TestSvc")
        self.assertEqual(data, {"ok": True})
        self.assertEqual(len(calls), 2)
        self.assertEqual(mock_sleep.call_count, 1)

    def test_exhausts_max_3_attempts_on_persistent_timeout(self):
        calls = []

        def fake_get(*_args, **_kwargs):
            calls.append(1)
            raise requests.Timeout("always times out")

        with patch("src.mcp_client.requests.get", side_effect=fake_get), patch("src.mcp_client.time.sleep") as mock_sleep:
            with self.assertRaises(requests.Timeout):
                mcp_client._request_json_with_retry("https://example.com", {}, 5.0, "TestSvc")
        self.assertEqual(len(calls), 3)
        self.assertEqual(mock_sleep.call_count, 2)

    def test_immediate_failure_for_http_400_and_401_no_retry(self):
        for code in (400, 401):
            calls = []

            def fake_get(*_args, _code=code, **_kwargs):
                calls.append(1)
                return _fake_response(_code)

            with patch("src.mcp_client.requests.get", side_effect=fake_get), patch("src.mcp_client.time.sleep") as mock_sleep:
                with self.assertRaises(requests.HTTPError):
                    mcp_client._request_json_with_retry("https://example.com", {}, 5.0, "TestSvc")
            self.assertEqual(len(calls), 1, f"HTTP {code} should not be retried")
            self.assertEqual(mock_sleep.call_count, 0)

    def test_http_429_respects_retry_after_and_503_retries(self):
        calls = []

        def fake_get(*_args, **_kwargs):
            calls.append(1)
            if len(calls) == 1:
                return _fake_response(429, headers={"Retry-After": "2"})
            if len(calls) == 2:
                return _fake_response(503)
            return _fake_response(200, {"recovered": True})

        with patch("src.mcp_client.requests.get", side_effect=fake_get), patch("src.mcp_client.time.sleep") as mock_sleep:
            data = mcp_client._request_json_with_retry("https://example.com", {}, 5.0, "TestSvc")

        self.assertEqual(data, {"recovered": True})
        self.assertEqual(len(calls), 3)
        self.assertEqual(mock_sleep.call_args_list[0].args[0], 2.0)

    def test_weather_server_401_fails_immediately_and_503_retries(self):
        calls_401 = []
        with patch("src.custom_weather_mcp_server.requests.get", side_effect=lambda *a, **k: (calls_401.append(1) or _fake_response(401))), \
             patch("src.custom_weather_mcp_server.time.sleep"):
            with self.assertRaises(RuntimeError):
                weather_server._request_json("https://api.openweathermap.org/data/2.5/weather", {"q": "Goa"})
        self.assertEqual(len(calls_401), 1)

        calls_503 = []

        def fake_weather(*_a, **_k):
            calls_503.append(1)
            if len(calls_503) == 1:
                return _fake_response(503)
            return _fake_response(200, {"name": "Goa"})

        with patch("src.custom_weather_mcp_server.requests.get", side_effect=fake_weather), \
             patch("src.custom_weather_mcp_server.time.sleep"):
            res = weather_server._request_json("https://api.openweathermap.org/data/2.5/weather", {"q": "Goa"})
        self.assertEqual(res, {"name": "Goa"})
        self.assertEqual(len(calls_503), 2)

    def test_async_mcp_invoke_retries_transient_and_skips_non_idempotent(self):
        calls_idemp = []

        class FlakyTool:
            name = "tavily_search"

            async def ainvoke(self, _args):
                calls_idemp.append(1)
                if len(calls_idemp) == 1:
                    raise asyncio.TimeoutError("transient timeout")
                return "ok"

        async def _run_idemp():
            with patch("src.mcp_client.asyncio.sleep"):
                return await mcp_client._invoke_tool(FlakyTool(), {"query": "Goa"}, "tavily", idempotent=True)

        self.assertEqual(asyncio.run(_run_idemp()), "ok")
        self.assertEqual(len(calls_idemp), 2)

        calls_non_idemp = []

        class NonIdempotentTool:
            name = "create_booking"

            async def ainvoke(self, _args):
                calls_non_idemp.append(1)
                raise asyncio.TimeoutError("timeout")

        async def _run_non_idemp():
            with patch("src.mcp_client.asyncio.sleep"):
                return await mcp_client._invoke_tool(NonIdempotentTool(), {}, "booking", idempotent=False)

        with self.assertRaises(RuntimeError):
            asyncio.run(_run_non_idemp())
        self.assertEqual(len(calls_non_idemp), 1)

    def test_fastapi_http_exception_propagation(self):
        client = TestClient(app.app)
        with patch.object(app, "AUTH_ENABLED", False):
            with patch.object(app, "run_travel_agent", side_effect=HTTPException(status_code=403, detail="Forbidden thread")):
                res = client.post("/api/travel", json={"message": "Plan a Goa trip"})
            self.assertEqual(res.status_code, 403)
            self.assertEqual(res.json(), {"detail": "Forbidden thread"})

            with patch.object(app, "resume_travel_agent", side_effect=HTTPException(status_code=403, detail="Forbidden thread")):
                res2 = client.post("/api/travel/approve", json={"thread_id": "user_12345678", "approved": True, "feedback": ""})
            self.assertEqual(res2.status_code, 403)
            self.assertEqual(res2.json(), {"detail": "Forbidden thread"})


class TestBudgetAndReselectionFixes(unittest.TestCase):
    def test_one_way_flight_with_explicit_legs_computes_price_times_travelers_times_legs(self):
        from src.budget_engine import calculate_budget

        constraints = {
            "travelers_count": 2,
            "nights": 2,
            "calendar_days": 3,
            "budget_amount": "50000.00",
            "currency": "INR",
            "validation_errors": [],
        }
        cost_inputs = {
            "flight_per_person": 4000,
            "flight_trip_type": "one_way",
            "flight_legs": 2,
            "hotel_per_room_per_night": 3000,
            "rooms_needed": 1,
            "accommodation_pricing_basis": "per_room_per_night",
            "food_per_person_per_day": 1000,
            "local_transport_per_day": 500,
            "activities_total": 0,
            "currency": "INR",
        }
        calc = calculate_budget(cost_inputs, constraints)
        self.assertEqual(calc["validation_errors"], [])
        self.assertEqual(calc["flight_total"], "16000")
        self.assertEqual(calc["hotel_total"], "6000")

    def test_mcp_live_prices_normalize_usd_to_inr(self):
        sample_flight_payload = {
            "search_parameters": {"currency": "USD"},
            "best_flights": [
                {
                    "price": 100,
                    "total_duration": 120,
                    "flights": [
                        {
                            "airline": "IndiGo",
                            "flight_number": "6E 101",
                            "departure_airport": {"time": "2026-10-01 08:00"},
                            "arrival_airport": {"time": "2026-10-01 10:00"},
                        }
                    ],
                }
            ],
        }
        with patch.object(mcp_client, "SERPAPI_API_KEY", "test-key"), patch.object(
            mcp_client, "_request_json_with_retry", return_value=sample_flight_payload
        ):
            res = mcp_client.search_live_flight_prices("HYD", "GOI", "2026-10-01", currency="INR")
        self.assertTrue(res["available"])
        self.assertEqual(res["flights"][0]["currency"], "INR")
        self.assertEqual(res["flights"][0]["price"], round(100 * mcp_client.DEFAULT_USD_INR_RATE, 2))

    def test_human_selection_preserved_when_over_budget_no_llm_override(self):
        from langgraph.errors import GraphInterrupt
        import src.backend as backend

        # Even if choose_cheapest were in state, select_flight_node and select_hotel_node
        # ALWAYS pause via interrupt() for human choice instead of silently overriding.
        state = {
            "choose_cheapest": True,
            "flight_options": [
                {"id": "flight_0", "label": "[Economy] IndiGo · 8000 INR/person", "price": 8000},
                {"id": "flight_1", "label": "[Business] Air India · 20000 INR/person", "price": 20000},
            ],
            "hotel_options": [
                {"id": "hotel_0", "label": "Budget (3-Sharing Bed)", "rate_per_night": 2500, "rooms_needed": 1},
                {"id": "hotel_1", "label": "Luxury (1-Sharing Bed)", "rate_per_night": 10000, "rooms_needed": 1},
            ],
            "normalized_constraints": {"travelers_count": 2},
        }
        with self.assertRaises((GraphInterrupt, RuntimeError)):
            backend.select_flight_node(state)
        with self.assertRaises((GraphInterrupt, RuntimeError)):
            backend.select_hotel_node(state)
        self.assertNotIn("reselect_cheapest", backend.graph.nodes)
        self.assertGreaterEqual(backend.GRAPH_RECURSION_LIMIT, 10)

    def test_presentation_rules_include_over_budget_assumptions_and_currency(self):
        import src.backend as backend

        rules = backend._build_presentation_rules(
            {"currency": "INR"},
            {
                "currency": "INR",
                "budget_status": "OVER_BUDGET",
                "cheapest_fallback_warning": "Even the cheapest available flight and hotel options exceed the stated budget.",
            },
        )
        self.assertIn("INR", rules)
        self.assertIn("OVER_BUDGET", rules)
        self.assertIn("2-3 specific cost-saving alternatives", rules)
        self.assertIn("Never invent prices", rules)
        self.assertIn("a few friends", rules)
        self.assertIn("Cheapest-Option Recommendation", rules)
        self.assertIn("increasing the budget", rules)

    def test_human_approval_rejection_loops_with_bound(self):
        import src.backend as backend

        self.assertEqual(backend.route_after_human_approval({"approved": True, "revision_attempts": 0}), "final_agent")
        self.assertEqual(
            backend.route_after_human_approval({"approved": False, "revision_attempts": 1}),
            "itinerary_agent",
        )
        self.assertEqual(
            backend.route_after_human_approval(
                {"approved": False, "revision_attempts": backend.MAX_ITINERARY_REVISIONS}
            ),
            "itinerary_agent",
        )
        self.assertEqual(
            backend.route_after_human_approval(
                {"approved": False, "revision_attempts": backend.MAX_ITINERARY_REVISIONS + 1}
            ),
            "final_agent",
        )

    def test_direct_to_itinerary_routing_edges_and_specialist_bypass(self):
        from types import SimpleNamespace
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.types import Command
        import src.backend as backend

        # 1. normalize_constraints -> itinerary_agent (no specialists, no budget_agent)
        self.assertEqual(
            backend.route_after_normalize({"selected_agents": ["itinerary_agent"]}),
            "itinerary_agent",
        )
        self.assertEqual(
            backend.route_after_normalize({"selected_agents": []}),
            "itinerary_agent",
        )
        # Budget-only still goes to budget_agent, not directly to itinerary_agent
        self.assertEqual(
            backend.route_after_normalize({"selected_agents": ["budget_agent", "itinerary_agent"]}),
            "budget_agent",
        )
        # Specialist queries fan out to specialists instead of bypassing them
        self.assertEqual(
            backend.route_after_normalize({"selected_agents": ["weather_agent", "itinerary_agent"]}),
            ["weather_agent"],
        )

        # 2. select_hotel -> itinerary_agent (specialists ran, no budget_agent) vs budget_agent
        self.assertEqual(
            backend.route_after_specialists({"selected_agents": ["weather_agent", "itinerary_agent"]}),
            "itinerary_agent",
        )
        self.assertEqual(
            backend.route_after_specialists({"selected_agents": ["flight_agent", "budget_agent", "itinerary_agent"]}),
            "budget_agent",
        )

        # 3. Compiled graph execution for direct itinerary-only path (bypasses specialists & budget)
        compiled = backend.graph.compile(checkpointer=InMemorySaver())
        cfg = {"configurable": {"thread_id": "test-direct-itinerary"}}
        with (
            patch.object(
                backend,
                "llm",
                SimpleNamespace(invoke=lambda *a, **kw: SimpleNamespace(content="Draft 2-day Goa plan")),
            ),
            patch.object(
                backend,
                "_json_from_llm",
                return_value={
                    "allowed": True,
                    "guardrail_allowed": True,
                    "selected_agents": ["itinerary_agent"],
                    "trip_constraints": backend._empty_constraints(),
                    "reasoning": "Itinerary-only query.",
                },
            ),
        ):
            paused = compiled.invoke(
                {
                    "messages": [],
                    "user_query": "Give me a 2-day Goa sightseeing itinerary.",
                    "guardrail_allowed": True,
                    "selected_agents": [],
                    "trip_constraints": backend._empty_constraints(),
                    "normalized_constraints": {},
                    "flight_options": [],
                    "hotel_options": [],
                    "choose_cheapest": False,
                    "reselection_attempts": 0,
                    "reselection_attempted": False,
                    "revision_attempts": 0,
                    "llm_calls": 0,
                },
                config=cfg,
            )
            self.assertIn("__interrupt__", paused)
            self.assertEqual(paused["selected_agents"], ["itinerary_agent"])
            self.assertEqual(paused.get("flight_results", ""), "")
            self.assertEqual(paused.get("hotel_results", ""), "")
            self.assertEqual(paused.get("budget_results", ""), "")

            final_state = compiled.invoke(
                Command(resume={"approved": True, "feedback": ""}),
                config=cfg,
            )
            self.assertTrue(final_state["approved"])
            self.assertIn("Draft 2-day Goa plan", final_state["final_response"])

    def test_partial_specialist_subset_join_and_budget_only_route(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from langgraph.checkpoint.memory import InMemorySaver
        import src.backend as backend

        # 1. Weather-only subset: flight_agent and hotel_agent are NOT scheduled;
        # specialist_join must still fire without hanging.
        compiled = backend.graph.compile(checkpointer=InMemorySaver())
        cfg = {"configurable": {"thread_id": "test-weather-subset-join"}}
        with (
            patch.object(
                backend,
                "llm",
                SimpleNamespace(invoke=lambda *a, **kw: SimpleNamespace(content="Weather itinerary draft")),
            ),
            patch.object(
                backend,
                "_json_from_llm",
                return_value={
                    "allowed": True,
                    "guardrail_allowed": True,
                    "selected_agents": ["weather_agent", "itinerary_agent"],
                    "trip_constraints": {**backend._empty_constraints(), "destination": "Goa"},
                    "reasoning": "Weather-only subset.",
                },
            ),
            patch.object(backend, "weather_mcp_search", AsyncMock(return_value="Sunny 30C")),
            patch.object(backend, "forecast_mcp_search", AsyncMock(return_value="Clear skies")),
        ):
            paused = compiled.invoke(
                {
                    "messages": [],
                    "user_query": "What is the weather in Goa next week?",
                    "guardrail_allowed": True,
                    "selected_agents": [],
                    "trip_constraints": backend._empty_constraints(),
                    "normalized_constraints": {},
                    "flight_options": [],
                    "hotel_options": [],
                    "choose_cheapest": False,
                    "reselection_attempts": 0,
                    "reselection_attempted": False,
                    "revision_attempts": 0,
                    "llm_calls": 0,
                },
                config=cfg,
            )
            self.assertIn("__interrupt__", paused)
            self.assertIn("Sunny 30C", paused["weather_results"])
            self.assertEqual(paused.get("flight_results", ""), "")
            self.assertEqual(paused.get("hotel_results", ""), "")

        # 2. Budget-only route (no specialists): normalize_constraints -> budget_agent
        self.assertEqual(
            backend.route_after_normalize({"selected_agents": ["budget_agent", "itinerary_agent"]}),
            "budget_agent",
        )
        # 3. Specialist + budget route: budget_agent is NOT in initial parallel fan-out
        self.assertEqual(
            backend.route_after_normalize(
                {"selected_agents": ["flight_agent", "budget_agent", "itinerary_agent"]}
            ),
            ["flight_agent"],
        )

    def test_parallel_flight_price_search_sends_v1_search_with_x_api_key(self):
        sample_resp = {
            "results": [
                {
                    "title": "Hyderabad to Goa Flights - IndiGo",
                    "url": "https://www.goindigo.in/",
                    "publish_date": "2026-12-18",
                    "excerpts": ["Fares starting at 4,200 INR one-way."],
                }
            ],
            "warnings": [],
        }
        with (
            patch.object(mcp_client, "PARALLEL_API_KEY", "test-parallel-key"),
            patch.object(mcp_client, "_request_json_with_retry", return_value=sample_resp) as mock_req,
        ):
            res = mcp_client.search_parallel_flight_prices("Hyderabad", "Goa", "2026-12-20", currency="INR")

        self.assertTrue(res["available"])
        self.assertEqual(res["source"], "parallel_search")
        self.assertEqual(res["results"][0]["url"], "https://www.goindigo.in/")
        call_kwargs = mock_req.call_args.kwargs
        self.assertEqual(call_kwargs["method"], "POST")
        self.assertEqual(call_kwargs["headers"]["x-api-key"], "test-parallel-key")
        self.assertEqual(call_kwargs["json_body"]["mode"], "fast")
        self.assertGreaterEqual(len(call_kwargs["json_body"]["search_queries"]), 1)

    def test_travel_apis_five_integrations_parsers_and_states(self):
        import os
        import src.travel_apis as ta

        # 1. Parallel Flights parser + endpoint/headers
        pf_payload = {
            "search_id": "search_123",
            "results": [
                {
                    "price": 11137,
                    "url": "https://example.com/book",
                    "outbound": {
                        "departure_airport": "CDP",
                        "arrival_airport": "DEL",
                        "departure_time": "2026-12-25T10:00",
                        "arrival_time": "2026-12-25T13:00",
                        "duration_minutes": 180,
                        "stops": 1,
                        "segments": [{"airline": "IndiGo", "flight_number": "6E 101"}],
                    },
                }
            ],
        }
        with patch.dict(os.environ, {"PARALLEL_API_KEY": "p-key"}), patch.object(
            ta, "_request_json", return_value=pf_payload
        ) as mock_pf:
            pf_res = ta.search_parallel_flights("CDP", "DEL", "2026-12-25", adults=1, currency="INR")
        self.assertEqual(pf_res["status"], "success")
        self.assertEqual(pf_res["flights"][0]["price"], 11137.0)
        self.assertEqual(mock_pf.call_args.args[1], ta.PARALLEL_FLIGHTS_URL)
        self.assertEqual(mock_pf.call_args.kwargs["headers"]["x-api-key"], "p-key")

        # 2. SerpApi Hotels: respects exact occupancy and distinguishes no_results vs api_error
        with patch.dict(os.environ, {"SERPAPI_API_KEY": "s-key"}), patch.object(
            ta, "_request_json", return_value={"properties": []}
        ) as mock_sh:
            sh_empty = ta.search_serpapi_hotels("Goa, India", "2026-12-25", "2026-12-30", adults=6, currency="INR")
        self.assertEqual(sh_empty["status"], "no_results")
        self.assertEqual(mock_sh.call_args.kwargs["params"]["adults"], 6)

        with patch.dict(os.environ, {"SERPAPI_API_KEY": "s-key"}), patch.object(
            ta, "_request_json", return_value={"error": "Invalid API key"}
        ):
            sh_err = ta.search_serpapi_hotels("Goa, India", "2026-12-25", "2026-12-30", adults=1, currency="INR")
        self.assertEqual(sh_err["status"], "api_error")

        # 3. Aviationstack: deduplicates codeshares and distinguishes no_results
        av_payload = {
            "pagination": {"total": 2},
            "data": [
                {
                    "airline": {"name": "IndiGo"},
                    "flight": {"iata": "6E101"},
                    "flight_status": "scheduled",
                    "departure": {"iata": "HYD", "scheduled": "2026-12-25T08:00:00+00:00"},
                    "arrival": {"iata": "DEL", "scheduled": "2026-12-25T10:15:00+00:00"},
                },
                {
                    "airline": {"name": "Codeshare Partner"},
                    "flight": {"iata": "XX999", "codeshared": {"flight_iata": "6E101"}},
                    "flight_status": "scheduled",
                    "departure": {"iata": "HYD", "scheduled": "2026-12-25T08:00:00+00:00"},
                    "arrival": {"iata": "DEL", "scheduled": "2026-12-25T10:15:00+00:00"},
                },
            ],
        }
        with patch.dict(os.environ, {"AVIATIONSTACK_API_KEY": "a-key"}), patch.object(
            ta, "_request_json", return_value=av_payload
        ):
            av_res = ta.search_aviationstack_routes("HYD", "DEL")
        self.assertEqual(av_res["status"], "success")
        self.assertEqual(len(av_res["flights"]), 1)

        # 4. OpenWeatherMap current + forecast
        ow_cur = {"cod": 200, "name": "Hyderabad", "main": {"temp": 30.2, "feels_like": 30.1, "humidity": 42}, "weather": [{"description": "haze"}], "wind": {"speed": 2.06}}
        ow_fc = {"cod": "200", "city": {"name": "Hyderabad", "country": "IN"}, "list": [{"dt_txt": "2026-12-18 15:00:00", "main": {"temp": 29.0}, "weather": [{"description": "clear"}], "wind": {"speed": 1.5}}]}
        with patch.dict(os.environ, {"OPENWEATHER_API_KEY": "w-key"}), patch.object(
            ta, "_request_json", side_effect=[ow_cur, ow_fc]
        ):
            w1 = ta.get_openweather_current("Hyderabad,IN")
            w2 = ta.get_openweather_forecast("Hyderabad,IN")
        self.assertEqual(w1["status"], "success")
        self.assertEqual(w1["weather"]["temp_c"], 30.2)
        self.assertEqual(w2["status"], "success")
        self.assertEqual(len(w2["entries"]), 1)

        # 5. Tavily parser handles raw_content=None safely
        tav_parsed = ta.parse_tavily_response(
            {"results": [{"title": "LangGraph", "url": "https://example.com", "score": 0.9, "content": "Graph agents", "raw_content": None}]}
        )
        self.assertEqual(tav_parsed["status"], "success")
        self.assertIsNone(tav_parsed["results"][0]["raw_content"])

    def test_past_departure_date_currency_lock_max_tokens_and_prompt_rules(self):
        from datetime import date
        from src.budget_engine import normalize_constraints_data
        import src.backend as backend

        norm = normalize_constraints_data(
            "Plan a Japan trip from Bangladesh 17 Dec 2026 to 24 Dec 2026 budget 200000",
            {"departure_date": "2026-12-17", "return_date": "2026-12-24", "budget": "200000"},
            today=date(2026, 12, 18),
        )
        self.assertTrue(any("in the past" in e for e in norm["validation_errors"]))
        self.assertEqual(norm["currency"], "INR")
        self.assertGreaterEqual(backend.GROQ_MAX_TOKENS, 4096)

        rules = backend._build_presentation_rules(norm, {"currency": "INR"})
        self.assertIn("2-3 months ahead", rules)
        self.assertIn("Weather Data Integrity", rules)
        self.assertIn("Realistic Daily Pacing", rules)
        self.assertIn("INCOMPLETE", rules)

    def test_final_agent_replaces_llm_budget_table_with_python_verified_totals(self):
        import src.backend as backend

        summary = {
            "currency": "INR",
            "flight_total": "120000",
            "hotel_total": "30000",
            "food_total": "50400",
            "transport_total": "8000",
            "activities_total": "0",
            "grand_total": "208400",
            "per_person_total": "52100",
            "budget_cap": "250000",
            "remaining_buffer": "41600",
            "deficit": None,
            "budget_status": "WITHIN_BUDGET",
            "missing_inputs": [],
        }
        llm_text = (
            "## 5. Day-by-Day Itinerary\nDay 1: Arrive\n\n"
            "## 6. Estimated Budget\nPer person: 54,200 INR\nTotal: 217,800 INR\n\n"
            "## 7. Final Recommendations\nEnjoy your trip!"
        )
        cleaned = backend._replace_or_append_verified_budget(llm_text, summary, {"currency": "INR"})
        self.assertNotIn("54,200", cleaned)
        self.assertNotIn("217,800", cleaned)
        self.assertIn("**Grand Total** | **208400**", cleaned)
        self.assertIn("**Per-Person Total** | **52100**", cleaned)
        self.assertIn("## 7. Final Recommendations", cleaned)

    def test_budget_agent_mixed_flight_usd_and_hotel_inr_normalizes_independently(self):
        from types import SimpleNamespace
        import src.backend as backend
        import src.travel_apis as ta

        self.assertLessEqual(ta.DEFAULT_TIMEOUT_SECONDS, 30.0)

        state = {
            "user_query": "Plan 3-day Goa trip for 2 people from 2026-12-25 to 2026-12-27 budget 100000 INR",
            "normalized_constraints": {
                "destination": "Goa",
                "origin": "Hyderabad",
                "departure_date": "2026-12-25",
                "return_date": "2026-12-27",
                "nights": 2,
                "calendar_days": 3,
                "travelers_count": 2,
                "budget_amount": "100000",
                "currency": "INR",
                "validation_errors": [],
            },
            "selected_flight": {"price": 100, "currency": "USD", "trip_type": "round_trip"},
            "selected_hotel": {
                "rate_per_night": 3000,
                "rooms_needed": 1,
                "accommodation_pricing_basis": "per_room_per_night",
                "currency": "INR",
            },
        }
        llm_json = {
            "food_per_person_per_day": 1000,
            "local_transport_per_day": 500,
            "activities_total": 0,
            "currency": "INR",
        }
        with (
            patch.object(backend, "_llm_text", return_value="{}"),
            patch.object(backend, "_json_from_llm", return_value=llm_json),
        ):
            out = backend.budget_agent(state)

        summary = out["budget_summary"]
        self.assertEqual(summary["currency"], "INR")
        # 100 USD * 85 * 2 travelers = 17000 INR (not multiplying hotel/food/transport by 85)
        self.assertEqual(summary["flight_total"], "17000")
        self.assertEqual(summary["hotel_total"], "6000")
        self.assertEqual(summary["food_total"], "6000")
        self.assertEqual(summary["transport_total"], "1500")
        self.assertEqual(summary["grand_total"], "30500")
        self.assertEqual(summary["budget_status"], "WITHIN_BUDGET")

    def test_security_parsing_hitl_and_guardrail_bugfixes(self):
        from datetime import date
        import os
        from types import SimpleNamespace
        from fastapi.testclient import TestClient
        import app
        import src.backend as backend
        from src.budget_engine import calculate_budget, normalize_constraints_data, normalize_currency

        # 1. String "false" guardrail flag must not be treated as True
        self.assertFalse(backend._parse_bool_flag("false"))
        self.assertFalse(backend._parse_bool_flag("False"))
        self.assertTrue(backend._parse_bool_flag("true"))

        # 2. Date + duration populates return_date, nights, calendar_days
        norm = normalize_constraints_data(
            "Goa on 2027-01-17 for 3 nights",
            {"departure_date": "2027-01-17"},
            today=date(2026, 12, 18),
        )
        self.assertEqual(norm["nights"], 3)
        self.assertEqual(norm["calendar_days"], 4)
        self.assertEqual(norm["return_date"], "2027-01-20")

        # 3. "budget of 50000" and "budget: 50000" parse cleanly
        self.assertEqual(
            normalize_constraints_data("Trip with budget of 50000", {}, today=date(2026, 12, 18))["budget_amount"],
            "50000",
        )
        self.assertEqual(
            normalize_constraints_data("Trip budget: 50000", {}, today=date(2026, 12, 18))["budget_amount"],
            "50000",
        )

        # 4. Bad LLM output rooms_needed="N/A" returns INCOMPLETE instead of crashing
        calc = calculate_budget(
            {
                "flight_per_person": 5000,
                "flight_trip_type": "round_trip",
                "hotel_per_room_per_night": 2000,
                "rooms_needed": "N/A",
                "food_per_person_per_day": 500,
                "local_transport_per_day": 300,
                "currency": "INR",
            },
            {
                "travelers_count": 2,
                "nights": 2,
                "calendar_days": 3,
                "budget_amount": "50000",
                "currency": "INR",
                "validation_errors": [],
            },
        )
        self.assertIn("rooms_needed", calc["missing_inputs"])

        # 5. Deterministic currency normalization
        self.assertEqual(normalize_currency("EUR 500 or USD 600"), "EUR")
        self.assertEqual(normalize_currency("USD 600 or EUR 500"), "USD")

        # 6. Subprocess env must not leak DATABASE_URL, GROQ_API_KEY, or SUPABASE_JWT_SECRET
        with patch.dict(
            os.environ,
            {
                "DATABASE_URL": "postgres://secret",
                "GROQ_API_KEY": "gsk_secret",
                "SUPABASE_JWT_SECRET": "jwt_secret",
                "PATH": os.environ.get("PATH", ""),
            },
            clear=False,
        ):
            sub_env = mcp_client._subprocess_env(AVIATION_STACK_API_KEY="av_key")
        self.assertNotIn("DATABASE_URL", sub_env)
        self.assertNotIn("GROQ_API_KEY", sub_env)
        self.assertNotIn("SUPABASE_JWT_SECRET", sub_env)
        self.assertEqual(sub_env["AVIATION_STACK_API_KEY"], "av_key")

        # 7. Step mismatch returns 409 on /api/travel/select and /api/travel/approve
        with (
            patch.object(app, "init_checkpointer"),
            patch.object(app, "close_checkpointer"),
            patch.object(app, "AUTH_ENABLED", False),
            TestClient(app.app) as client,
        ):
            with patch.object(
                app,
                "resume_travel_selection",
                side_effect=ValueError("Thread is not waiting on ['select_flight', 'select_hotel'] (current step: approve_itinerary)."),
            ):
                res = client.post("/api/travel/select", json={"thread_id": "user_12345678", "choice_id": "flight_0"})
            self.assertEqual(res.status_code, 409)

        # 8. Past-dated trip skips paid flight & hotel APIs
        past_state = {
            "user_query": "Goa on 2026-12-10",
            "normalized_constraints": {
                "departure_date": "2026-12-10",
                "validation_errors": ["departure_date '2026-12-10' is in the past"],
            },
        }
        with patch.object(backend, "search_parallel_flights") as mock_pf, patch.object(
            backend, "search_serpapi_hotels"
        ) as mock_sh:
            f_out = backend.flight_agent(past_state)
            h_out = backend.hotel_agent(past_state)
        mock_pf.assert_not_called()
        mock_sh.assert_not_called()
        self.assertIn("in the past", f_out["flight_results"])
        self.assertIn("in the past", h_out["hotel_results"])

        # 9. itinerary_agent degrades gracefully on LLM error without 500
        with patch.object(
            backend,
            "llm",
            SimpleNamespace(invoke=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("429 rate limit"))),
        ):
            it_out = backend.itinerary_agent(
                {
                    "user_query": "Plan Goa",
                    "normalized_constraints": {"currency": "INR"},
                    "budget_summary": {"currency": "INR", "grand_total": "10000", "budget_status": "WITHIN_BUDGET"},
                }
            )
        self.assertIn("Degraded Mode", it_out["itinerary"])
        self.assertIn("WITHIN_BUDGET", it_out["itinerary"])

    def test_sorted_flight_cabins_hotel_sharing_tiers_and_over_budget_advice(self):
        from src.agents.flight_agent import _build_sorted_flight_options
        import src.backend as backend

        # 1. Flight options sorted cheapest-to-highest across Economy & Business cabins
        raw_flights = [
            {"price": 24000, "cabin": "business", "airlines": ["Air India"], "flight_numbers": ["AI 501"], "stops": 0, "currency": "INR"},
            {"price": 8500, "cabin": "economy", "airlines": ["IndiGo"], "flight_numbers": ["6E 202"], "stops": 0, "currency": "INR"},
            {"price": 11200, "cabin": "economy", "airlines": ["Akasa"], "flight_numbers": ["QP 101"], "stops": 1, "currency": "INR"},
        ]
        f_opts = _build_sorted_flight_options(raw_flights, ret_date="2026-12-28", target_currency="INR")
        self.assertEqual([o["price"] for o in f_opts], [8500, 11200, 24000])
        self.assertIn("[Economy]", f_opts[0]["label"])
        self.assertIn("[Business]", f_opts[2]["label"])

        # 2. Hotel options sorted cheapest-to-highest with 3-sharing, 2-sharing, and 1-sharing for >1 travelers
        raw_hotels = [
            {"name": "Luxury Stay", "type": "hotel", "rate_per_night": 8000, "currency": "INR"},
            {"name": "Budget Stay", "type": "hotel", "rate_per_night": 3000, "currency": "INR"},
        ]
        h_opts = backend._build_hotel_sharing_options(raw_hotels, travelers=3, currency="INR", nights=2)
        sharing_codes = [o["sharing"] for o in h_opts]
        self.assertIn("3_share", sharing_codes)
        self.assertIn("2_share", sharing_codes)
        self.assertIn("single_share", sharing_codes)
        self.assertEqual(h_opts[0]["name"], "Budget Stay")
        self.assertEqual(h_opts[0]["sharing"], "3_share")
        self.assertEqual(h_opts[0]["nightly_total"], 3000.0)
        self.assertIn("3-Sharing Bed", h_opts[0]["label"])
        self.assertIn("Stay (2 nights): 6000 INR", h_opts[0]["label"])
        # Verify strictly sorted ascending by nightly_total
        totals = [o["nightly_total"] for o in h_opts]
        self.assertEqual(totals, sorted(totals))

        # 3. OVER_BUDGET when expensive option selected -> recommends exact cheaper switch savings
        base_constraints = {
            "travelers_count": 3,
            "nights": 2,
            "calendar_days": 3,
            "budget_amount": "40000",
            "currency": "INR",
            "validation_errors": [],
        }
        llm_costs = {"food_per_person_per_day": 800, "local_transport_per_day": 400, "activities_total": 0, "currency": "INR"}
        with (
            patch.object(backend, "_llm_text", return_value="{}"),
            patch.object(backend, "_json_from_llm", return_value=llm_costs),
        ):
            over_exp = backend.budget_agent(
                {
                    "user_query": "Goa trip",
                    "normalized_constraints": base_constraints,
                    "flight_options": f_opts,
                    "hotel_options": h_opts,
                    "selected_flight": f_opts[2],  # Business 24000
                    "selected_hotel": h_opts[-1],  # Expensive
                }
            )
        s_exp = over_exp["budget_summary"]
        self.assertEqual(s_exp["budget_status"], "OVER_BUDGET")
        self.assertFalse(s_exp["already_cheapest_selected"])
        self.assertTrue(len(s_exp["budget_optimization"]) == 2)

        # 4. OVER_BUDGET when already cheapest flight & cheapest hotel -> recommends increasing budget
        with (
            patch.object(backend, "_llm_text", return_value="{}"),
            patch.object(backend, "_json_from_llm", return_value=llm_costs),
        ):
            over_min = backend.budget_agent(
                {
                    "user_query": "Goa trip",
                    "normalized_constraints": {**base_constraints, "budget_amount": "20000"},
                    "flight_options": f_opts,
                    "hotel_options": h_opts,
                    "selected_flight": f_opts[0],  # Cheapest flight
                    "selected_hotel": h_opts[0],   # Cheapest hotel & 3-sharing
                }
            )
        s_min = over_min["budget_summary"]
        self.assertEqual(s_min["budget_status"], "OVER_BUDGET")
        self.assertTrue(s_min["already_cheapest_selected"])
        self.assertIn("increase your budget", s_min["cheapest_fallback_warning"])

    def test_full_three_step_hitl_and_revision_loop_with_status_restore(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from fastapi.testclient import TestClient
        from langgraph.checkpoint.memory import InMemorySaver
        import app
        import src.backend as backend
        from src.agents.normalize_constraints import resolve_city_iata

        self.assertEqual(resolve_city_iata("Hyderabad"), "HYD")
        self.assertEqual(resolve_city_iata("Goa"), "GOI")
        self.assertEqual(resolve_city_iata("Dhaka"), "DAC")
        self.assertEqual(resolve_city_iata("Dubai"), "DXB")

        compiled = backend.graph.compile(checkpointer=InMemorySaver())

        def fake_json(raw_text: str):
            text = str(raw_text)
            if "SUPERVISOR_ALLOW" in text:
                return {"allowed": True, "reason": ""}
            if "SUPERVISOR_ROUTE" in text:
                return {
                    "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
                    "trip_constraints": {
                        "origin": "Hyderabad",
                        "destination": "Goa",
                        "departure_date": "2026-12-25",
                        "return_date": "2026-12-28",
                        "travelers_count": 3,
                        "budget": "80000 INR",
                    },
                    "reasoning": "Full trip",
                }
            return {
                "food_per_person_per_day": 1000,
                "local_transport_per_day": 500,
                "activities_total": 0,
                "currency": "INR",
            }

        def fake_llm_text(system_prompt: str, user_prompt: str) -> str:
            if "input guardrail" in system_prompt.lower():
                return "SUPERVISOR_ALLOW"
            if "route work" in system_prompt.lower():
                return "SUPERVISOR_ROUTE"
            return "BUDGET_JSON"

        def fake_pf(*_a, cabin="economy", **_k):
            if cabin == "business":
                return {
                    "status": "success",
                    "available": True,
                    "flights": [{"price": 18000, "cabin": "business", "airlines": ["Air India"], "flight_numbers": ["AI 501"], "stops": 0, "currency": "INR"}],
                }
            return {
                "status": "success",
                "available": True,
                "flights": [{"price": 6000, "cabin": "economy", "airlines": ["IndiGo"], "flight_numbers": ["6E 101"], "stops": 0, "currency": "INR"}],
            }

        fake_hotels = {
            "status": "success",
            "available": True,
            "checked_at_utc": "2026-12-18 12:00 UTC",
            "hotels": [
                {"name": "Palm Stay", "type": "hotel", "rate_per_night": 3000, "currency": "INR"},
                {"name": "Royal Resort", "type": "hotel", "rate_per_night": 7000, "currency": "INR"},
            ],
        }

        with (
            patch.object(app, "init_checkpointer"),
            patch.object(app, "close_checkpointer"),
            patch.object(app, "AUTH_ENABLED", False),
            patch("src.database.get_travel_graph", return_value=compiled),
            patch("src.graph.get_travel_graph", return_value=compiled),
            patch.object(backend, "_llm_text", side_effect=fake_llm_text),
            patch.object(backend, "_json_from_llm", side_effect=fake_json),
            patch.object(backend, "llm", SimpleNamespace(invoke=lambda *a, **kw: SimpleNamespace(content="Plan text"))),
            patch.object(backend, "search_parallel_flights", side_effect=fake_pf),
            patch.object(backend, "search_aviationstack_routes", return_value={"available": True, "flights": [{"airline": "IndiGo"}]}),
            patch.object(backend, "search_serpapi_hotels", return_value=fake_hotels),
            patch.object(backend, "search_tavily", return_value={"available": True, "results": [{"title": "Sunny Dec"}]}),
            TestClient(app.app) as client,
        ):
            # Step 1 (Option 2 Parallel Workflow): runs specialists in parallel and pauses at approve_itinerary
            r1 = client.post("/api/travel", json={"message": "Goa from Hyderabad 3 travelers 2026-12-25 to 2026-12-28 80000 INR"})
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            tid = d1["thread_id"]
            self.assertTrue(d1["requires_approval"])
            self.assertEqual(d1["interrupt_step"], "approve_itinerary")
            self.assertTrue(d1["can_change_flight"])
            self.assertTrue(d1["can_change_hotel"])

            # Status endpoint restores pending HITL step mid-flow
            rs = client.get(f"/api/travel/status/{tid}")
            self.assertEqual(rs.status_code, 200)
            self.assertEqual(rs.json()["interrupt_step"], "approve_itinerary")

            # Human switches flight to Business class (flight_1) via change_flight
            cf = client.post("/api/travel/approve", json={"thread_id": tid, "approved": False, "action": "change_flight", "feedback": ""})
            self.assertEqual(cf.status_code, 200)
            self.assertEqual(cf.json()["interrupt_step"], "select_flight")
            self.assertEqual(cf.json()["interrupt_options"][0]["cabin"], "Economy")
            self.assertEqual(cf.json()["interrupt_options"][1]["cabin"], "Business")

            r2 = client.post("/api/travel/select", json={"thread_id": tid, "choice_id": "flight_1"})
            self.assertEqual(r2.status_code, 200)
            d2 = r2.json()
            self.assertEqual(d2["interrupt_step"], "approve_itinerary")
            self.assertEqual(d2["selected_flight"]["cabin"], "Business")

            # Human switches hotel to 2-sharing via change_hotel
            ch = client.post("/api/travel/approve", json={"thread_id": tid, "approved": False, "action": "change_hotel", "feedback": ""})
            self.assertEqual(ch.status_code, 200)
            self.assertEqual(ch.json()["interrupt_step"], "select_hotel")
            self.assertTrue(any(o["sharing"] == "3_share" for o in ch.json()["interrupt_options"]))
            self.assertTrue(any(o["sharing"] == "2_share" for o in ch.json()["interrupt_options"]))
            self.assertTrue(any(o["sharing"] == "single_share" for o in ch.json()["interrupt_options"]))
            two_share_id = next(o["id"] for o in ch.json()["interrupt_options"] if o["sharing"] == "2_share")

            r3 = client.post("/api/travel/select", json={"thread_id": tid, "choice_id": two_share_id})
            self.assertEqual(r3.status_code, 200)
            d3 = r3.json()
            self.assertTrue(d3["requires_approval"])
            self.assertEqual(d3["interrupt_step"], "approve_itinerary")
            # Human Business flight choice MUST NOT be overwritten even though OVER_BUDGET
            self.assertEqual(d3["selected_flight"]["cabin"], "Business")
            self.assertEqual(d3["budget_summary"]["budget_status"], "OVER_BUDGET")
            self.assertTrue(d3["budget_summary"].get("budget_optimization"))

            # Step 3a: Human rejects draft with feedback -> stays paused at approve_itinerary for re-review
            r4 = client.post("/api/travel/approve", json={"thread_id": tid, "approved": False, "feedback": "Keep Business class, reduce sightseeing."})
            self.assertEqual(r4.status_code, 200)
            d4 = r4.json()
            self.assertTrue(d4["requires_approval"])
            self.assertEqual(d4["interrupt_step"], "approve_itinerary")

            # Step 3b: Human approves revised draft -> final plan complete
            r5 = client.post("/api/travel/approve", json={"thread_id": tid, "approved": True, "feedback": ""})
            self.assertEqual(r5.status_code, 200)
            d5 = r5.json()
            self.assertFalse(d5["requires_approval"])
            self.assertFalse(d5["requires_selection"])
            self.assertTrue(d5["approved"])
            self.assertEqual(d5["selected_flight"]["cabin"], "Business")

    def test_all_flight_and_hotel_options_returned_uncapped_with_total_rate_fallback(self):
        from src.agents.flight_agent import _build_sorted_flight_options
        from src.agents.hotel_agent import _build_hotel_sharing_options

        raw_flights = [
            {
                "price": 12000 - i * 400,
                "currency": "INR",
                "airlines": [f"Airline-{i}"],
                "flight_numbers": [f"AI{100 + i}"],
                "cabin": "business" if i % 3 == 0 else "economy",
                "stops": i % 2,
                "departure_time": f"0{i % 9}:00",
                "arrival_time": f"1{i % 9}:30",
            }
            for i in range(12)
        ]
        flight_opts = _build_sorted_flight_options(raw_flights, ret_date="2027-02-20", target_currency="INR")
        self.assertEqual(len(flight_opts), 12)
        prices = [float(o["price"]) for o in flight_opts]
        self.assertEqual(prices, sorted(prices))

        hotels = [
            {"name": f"Hotel-{i}", "rate_per_night": 2000 + i * 500, "currency": "INR", "type": "hotel"}
            for i in range(4)
        ] + [
            {"name": "StayTotalHotel", "rate_per_night": None, "total_rate": 6000, "currency": "INR", "type": "hotel"}
        ]
        hotel_opts = _build_hotel_sharing_options(hotels, travelers=4, currency="INR", nights=4)
        # StayTotalHotel derives 6000 / 4 = 1500/night -> cheapest; 5 hotels * 3 sharing tiers = 15 options
        self.assertEqual(len(hotel_opts), 15)
        self.assertEqual(hotel_opts[0]["name"], "StayTotalHotel")
        self.assertEqual(hotel_opts[0]["rate_per_night"], 1500.0)
        self.assertEqual(hotel_opts[0]["nights"], 4)
        self.assertEqual(hotel_opts[0]["stay_total"], 12000.0)
        self.assertEqual(hotel_opts[0]["sharing_label"], "3-Sharing Bed")
        self.assertIn("Stay (4 nights):", hotel_opts[0]["label"])

    def test_in_loop_clarify_details_and_change_flight_or_hotel_loop(self):
        from types import SimpleNamespace
        from fastapi.testclient import TestClient
        from langgraph.checkpoint.memory import InMemorySaver
        import app
        import src.backend as backend

        compiled = backend.graph.compile(checkpointer=InMemorySaver())

        def fake_json(raw_text: str):
            text = str(raw_text)
            if "SUPERVISOR_ALLOW" in text:
                return {"allowed": True, "reason": ""}
            if "SUPERVISOR_ROUTE" in text:
                return {
                    "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
                    "trip_constraints": {
                        "destination": "Goa",
                    },
                    "reasoning": "Full trip needs details mid-flow",
                }
            return {
                "food_per_person_per_day": 1000,
                "local_transport_per_day": 500,
                "activities_total": 0,
                "currency": "INR",
            }

        def fake_llm_text(system_prompt: str, user_prompt: str) -> str:
            if "input guardrail" in system_prompt.lower():
                return "SUPERVISOR_ALLOW"
            if "route work" in system_prompt.lower():
                return "SUPERVISOR_ROUTE"
            return "BUDGET_JSON"

        def fake_pf(*_a, cabin="economy", **_k):
            if cabin == "business":
                return {
                    "status": "success",
                    "available": True,
                    "flights": [{"price": 18000, "cabin": "business", "airlines": ["Air India"], "flight_numbers": ["AI 501"], "stops": 0, "currency": "INR"}],
                }
            return {
                "status": "success",
                "available": True,
                "flights": [{"price": 6000, "cabin": "economy", "airlines": ["IndiGo"], "flight_numbers": ["6E 101"], "stops": 0, "currency": "INR"}],
            }

        fake_hotels = {
            "status": "success",
            "available": True,
            "checked_at_utc": "2026-12-18 12:00 UTC",
            "hotels": [
                {"name": "Palm Stay", "type": "hotel", "rate_per_night": 3000, "currency": "INR"},
                {"name": "Royal Resort", "type": "hotel", "rate_per_night": 8000, "currency": "INR"},
            ],
        }

        with (
            patch.object(app, "init_checkpointer"),
            patch.object(app, "close_checkpointer"),
            patch.object(app, "AUTH_ENABLED", False),
            patch("src.database.get_travel_graph", return_value=compiled),
            patch("src.graph.get_travel_graph", return_value=compiled),
            patch.object(backend, "_llm_text", side_effect=fake_llm_text),
            patch.object(backend, "_json_from_llm", side_effect=fake_json),
            patch.object(backend, "llm", SimpleNamespace(invoke=lambda *a, **kw: SimpleNamespace(content="Plan text"))),
            patch.object(backend, "search_parallel_flights", side_effect=fake_pf),
            patch.object(backend, "search_aviationstack_routes", return_value={"available": True, "flights": [{"airline": "IndiGo"}]}),
            patch.object(backend, "search_serpapi_hotels", return_value=fake_hotels),
            patch.object(backend, "search_tavily", return_value={"available": True, "results": [{"title": "Sunny Dec"}]}),
            TestClient(app.app) as client,
        ):
            # 1. Partial prompt starts workflow -> pauses mid-run at clarify_details
            r1 = client.post("/api/travel", json={"message": "Plan a Goa trip"})
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            tid = d1["thread_id"]
            self.assertTrue(d1["requires_clarification"])
            self.assertFalse(d1["requires_selection"])
            self.assertFalse(d1["requires_approval"])
            self.assertEqual(d1["interrupt_step"], "clarify_details")
            keys = [f["key"] for f in d1["interrupt_fields"]]
            self.assertEqual(keys, ["origin", "departure_date", "return_date", "travelers_count", "budget"])

            # Status endpoint also restores clarify_details cleanly
            rs = client.get(f"/api/travel/status/{tid}")
            self.assertEqual(rs.status_code, 200)
            self.assertTrue(rs.json()["requires_clarification"])
            self.assertEqual(rs.json()["interrupt_step"], "clarify_details")

            # 2a. Past date in clarify_details loops back cleanly with validation_errors
            r2_past = client.post(
                "/api/travel/clarify",
                json={
                    "thread_id": tid,
                    "details": {
                        "origin": "Hyderabad",
                        "departure_date": "2020-01-10",
                        "return_date": "2020-01-13",
                        "travelers_count": "3",
                        "budget": "80000 INR",
                    },
                },
            )
            self.assertEqual(r2_past.status_code, 200)
            d2_past = r2_past.json()
            self.assertTrue(d2_past["requires_clarification"])
            self.assertTrue(any("in the past" in e for e in d2_past["interrupt_validation_errors"]))

            # 2b. Valid future dates -> continues directly into live flight search and pauses at select_flight
            r2 = client.post(
                "/api/travel/clarify",
                json={
                    "thread_id": tid,
                    "details": {
                        "origin": "Hyderabad",
                        "departure_date": "2027-01-15",
                        "return_date": "2027-01-18",
                        "travelers_count": "3",
                        "budget": "80000 INR",
                    },
                },
            )
            self.assertEqual(r2.status_code, 200)
            d2 = r2.json()
            self.assertTrue(d2["requires_approval"])
            self.assertEqual(d2["interrupt_step"], "approve_itinerary")
            self.assertTrue(d2["can_change_flight"])
            self.assertTrue(d2["can_change_hotel"])

            # Wrong-step clarify call returns 409 Conflict
            bad_clarify = client.post("/api/travel/clarify", json={"thread_id": tid, "details": {"origin": "DEL"}})
            self.assertEqual(bad_clarify.status_code, 409)

            # 3. User clicks Change Flight -> pauses directly at select_flight, picks Business flight
            r3 = client.post("/api/travel/approve", json={"thread_id": tid, "approved": False, "action": "change_flight", "feedback": ""})
            self.assertEqual(r3.status_code, 200)
            self.assertEqual(r3.json()["interrupt_step"], "select_flight")

            r4 = client.post("/api/travel/select", json={"thread_id": tid, "choice_id": "flight_1"})
            self.assertEqual(r4.status_code, 200)
            self.assertEqual(r4.json()["selected_flight"]["cabin"], "Business")

            # 4. User clicks Change Flight back to Economy -> recalculates budget
            r5 = client.post("/api/travel/approve", json={"thread_id": tid, "approved": False, "action": "change_flight", "feedback": ""})
            self.assertEqual(r5.status_code, 200)
            self.assertEqual(r5.json()["interrupt_step"], "select_flight")

            r6 = client.post("/api/travel/select", json={"thread_id": tid, "choice_id": "flight_0"})
            self.assertEqual(r6.status_code, 200)
            d6 = r6.json()
            self.assertTrue(d6["requires_approval"])
            self.assertEqual(d6["selected_flight"]["cabin"], "Economy")

            # 5. User clicks Change Hotel -> pauses at select_hotel, picks cheapest, now WITHIN_BUDGET
            r7 = client.post("/api/travel/approve", json={"thread_id": tid, "approved": False, "action": "change_hotel", "feedback": ""})
            self.assertEqual(r7.status_code, 200)
            self.assertEqual(r7.json()["interrupt_step"], "select_hotel")

            r8 = client.post("/api/travel/select", json={"thread_id": tid, "choice_id": "hotel_0"})
            self.assertEqual(r8.status_code, 200)
            d8 = r8.json()
            self.assertTrue(d8["requires_approval"])
            self.assertEqual(d8["selected_hotel"]["name"], "Palm Stay")
            self.assertEqual(d8["budget_summary"]["budget_status"], "WITHIN_BUDGET")

            # 6. Final approval completes cleanly
            r9 = client.post("/api/travel/approve", json={"thread_id": tid, "approved": True, "action": "approve", "feedback": ""})
            self.assertEqual(r9.status_code, 200)
            d9 = r9.json()
            self.assertFalse(d9["requires_approval"])
            self.assertTrue(d9["approved"])
            self.assertEqual(d9["selected_flight"]["cabin"], "Economy")
            self.assertEqual(d9["selected_hotel"]["name"], "Palm Stay")

    def test_hotel_nights_vs_checkout_date_consistency_dec26_to_dec31(self):
        from datetime import date
        from types import SimpleNamespace
        from src.budget_engine import (
            calculate_budget,
            normalize_constraints_data,
            validate_budget,
            validate_final_response_consistency,
            validate_hotel_nights_consistency,
        )
        import src.backend as backend

        # Check-in 2026-12-26 -> Check-out 2026-12-31 is strictly 5 nights (6 calendar days), not 6 nights
        norm = normalize_constraints_data(
            "Plan a 6-day Goa trip from Hyderabad 2026-12-26 to 2026-12-31 for 3 travelers budget 80000 INR",
            {"departure_date": "2026-12-26", "return_date": "2026-12-31", "travelers_count": 3, "budget": "80000 INR"},
            today=date(2026, 12, 18),
        )
        self.assertEqual(norm["nights"], 5)
        self.assertEqual(norm["calendar_days"], 6)
        self.assertEqual(norm["duration_conflict"], "")

        # Conflicting explicit "6 nights" with Dec 26 -> Dec 31 records clear conflict while keeping 5 nights
        conflict_norm = normalize_constraints_data(
            "Plan a 6 nights Goa trip from 2026-12-26 to 2026-12-31 for 3 travelers",
            {"departure_date": "2026-12-26", "return_date": "2026-12-31", "travelers_count": 3},
            today=date(2026, 12, 18),
        )
        self.assertEqual(conflict_norm["nights"], 5)
        self.assertIn("actual hotel stay = 5 nights", conflict_norm["duration_conflict"])

        # Detector flags wrong "6 nights" in LLM prose, without false-positives on sub-stays like "2 nights in North Goa"
        bad_issues = validate_hotel_nights_consistency("Hotel stay: 6 nights (Dec 26 - Dec 31)", 5, 6)
        self.assertEqual(len(bad_issues), 1)
        self.assertIn("confused with 6 calendar days", bad_issues[0])
        self.assertEqual(
            validate_hotel_nights_consistency("Split: 2 nights in North Goa and 3 nights in South Goa (5 nights total).", 5, 6),
            [],
        )

        #final_agent repairs wrong "6 nights" output and renders verified 5 nights / 6 days budget section
        calc = calculate_budget(
            {
                "flight_per_person": 6000,
                "flight_trip_type": "round_trip",
                "hotel_per_room_per_night": 3000,
                "rooms_needed": 1,
                "food_per_person_per_day": 800,
                "local_transport_per_day": 400,
                "currency": "INR",
            },
            norm,
        )
        summary = validate_budget(calc, norm)
        self.assertEqual(summary["hotel_total"], "15000")  # 3000 * 1 * 5 nights (NOT 6)

        calls = {"count": 0}

        def fake_invoke(*_args, **_kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                return SimpleNamespace(content="## 1. Trip Summary\nStay: 6 nights (Dec 26 - Dec 31).\nTotal: 52800 INR")
            return SimpleNamespace(content="## 1. Trip Summary\nCheck-in 2026-12-26, Check-out 2026-12-31: 5 nights (6 calendar days).\nTotal: 52800 INR")

        with patch.object(backend, "llm", SimpleNamespace(invoke=fake_invoke)):
            res = backend.final_agent(
                {
                    "user_query": "Plan Goa trip 2026-12-26 to 2026-12-31 for 3 travelers",
                    "approved": True,
                    "normalized_constraints": norm,
                    "budget_summary": summary,
                    "itinerary": "Draft",
                }
            )
        final_text = res["final_response"]
        self.assertEqual(calls["count"], 2)
        self.assertNotIn("6 nights", final_text)
        self.assertIn("5 nights", final_text)
        self.assertIn("Hotels (5 nights)", final_text)
        self.assertIn("Food (6 days)", final_text)
        self.assertEqual(validate_final_response_consistency(final_text, summary, norm), [])


if __name__ == "__main__":
    unittest.main()
