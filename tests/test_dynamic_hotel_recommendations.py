"""Tests for dynamic attraction-based hotel recommendations, multi-city segments, and dependency-aware HITL."""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class TestDynamicHotelRecommendations(unittest.TestCase):
    def tearDown(self):
        import app

        app._rate_limit_buckets.clear()

    def test_1_and_2_distant_bangalore_attractions_clustering_routing_and_ranking(self):
        from src.hotel_ranker import rank_hotels
        from src.route_planner import allocate_city_segments, cluster_attractions, evaluate_hotel_routes, identify_hotel_areas

        # Exact Bangalore scenario with central + distant clusters:
        # Lalbagh + Bangalore Palace (~6km apart) vs Wonderla (~28km SW) vs Nandi Hills (~55km N)
        bangalore_attrs = [
            {"id": "a1", "name": "Lalbagh Botanical Garden", "city": "Bangalore", "coordinates": {"latitude": 12.9507, "longitude": 77.5848}},
            {"id": "a2", "name": "Bangalore Palace", "city": "Bangalore", "coordinates": {"latitude": 12.9988, "longitude": 77.5921}},
            {"id": "a3", "name": "Wonderla", "city": "Bangalore", "coordinates": {"latitude": 12.8343, "longitude": 77.4010}},
            {"id": "a4", "name": "Nandi Hills", "city": "Bangalore", "coordinates": {"latitude": 13.3702, "longitude": 77.6835}},
        ]

        clusters = cluster_attractions(bangalore_attrs, radius_km=15.0)
        self.assertEqual(len(clusters), 3)
        self.assertEqual(clusters[0]["attraction_count"], 2)  # Lalbagh + Bangalore Palace grouped together

        segments = allocate_city_segments(["Bangalore"], "2027-02-10", "2027-02-14", 4)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["nights"], 4)

        areas = identify_hotel_areas(clusters, segments)
        self.assertEqual(len(areas), 3)
        self.assertTrue(any("Lalbagh" in a["query_location"] for a in areas))
        self.assertTrue(any("Wonderla" in a["query_location"] for a in areas))
        self.assertTrue(any("Nandi Hills" in a["query_location"] for a in areas))

        # Mock Google Routes matrix: Hotel A has convenient 12-18 min average travel despite not being cheapest;
        # Hotel B is slightly cheaper but 55-80 min far from attractions with low rating & no amenities.
        hotels = [
            {
                "hotel_id": "h_far_cheap",
                "name": "Far Budget Inn",
                "address": "Outer Ring Road, Bangalore",
                "coordinates": {"latitude": 12.80, "longitude": 77.70},
                "rate_per_night": 2500,
                "total_rate": 10000,
                "currency": "INR",
                "rating": 3.4,
                "review_count": 20,
                "amenities": [],
                "provider": "serpapi_google_hotels",
                "retrieved_at": "2026-12-18 12:00 UTC",
            },
            {
                "hotel_id": "h_well_located",
                "name": "Central Heritage Suites",
                "address": "MG Road, Bangalore",
                "coordinates": {"latitude": 12.975, "longitude": 77.60},
                "rate_per_night": 3500,
                "total_rate": 14000,
                "currency": "INR",
                "rating": 4.7,
                "review_count": 1500,
                "amenities": ["Free Wi-Fi", "Breakfast", "Airport shuttle", "Air conditioning"],
                "booking_url": "https://example.com/central-heritage",
                "image_url": "https://example.com/central.jpg",
                "provider": "serpapi_google_hotels",
                "retrieved_at": "2026-12-18 12:00 UTC",
            },
        ]

        def fake_matrix(origins, destinations, mode="drive"):
            routes = []
            for o_i, _ in enumerate(origins):
                is_well_located = (o_i == 1)
                for d_i, _ in enumerate(destinations):
                    dur_min = 18.0 if is_well_located else 72.0
                    dist_km = 6.5 if is_well_located else 38.0
                    routes.append(
                        {
                            "origin_index": o_i,
                            "destination_index": d_i,
                            "distance_km": dist_km,
                            "duration_minutes": dur_min,
                            "travel_mode": mode.upper(),
                            "provider": "geoapify_routes",
                        }
                    )
            return {"status": "success", "available": True, "routes": routes}

        routed = evaluate_hotel_routes(
            hotels,
            bangalore_attrs,
            airport_coords={"latitude": 13.1986, "longitude": 77.7066},
            route_matrix_fn=fake_matrix,
        )
        ranked = rank_hotels(routed, nights=4, rooms_needed=1, adults=2, children=0)
        self.assertEqual(ranked[0]["hotel_id"], "h_well_located")
        self.assertGreater(ranked[0]["ranking_score"], ranked[1]["ranking_score"])
        self.assertEqual(ranked[0]["price"]["price_type"], "total_stay")
        self.assertEqual(ranked[0]["price"]["amount"], 14000.0)
        self.assertEqual(len(ranked[0]["travel_to_attractions"]), 4)
        self.assertTrue(any("drive to selected attractions" in r for r in ranked[0]["recommendation_reasons"]))

    def test_3_multi_city_tokyo_kyoto_osaka_segments_and_budget(self):
        from datetime import date
        from src.agents.hotel_agent import hotel_agent
        from src.budget_engine import calculate_budget, normalize_constraints_data
        from src.route_planner import allocate_city_segments

        norm = normalize_constraints_data(
            "Plan 7 nights trip to Tokyo -> Kyoto -> Osaka from 2027-04-01 to 2027-04-08 for 2 adults 1 child",
            {"destination": "Tokyo -> Kyoto -> Osaka", "departure_date": "2027-04-01", "return_date": "2027-04-08", "travelers_count": 3, "children_count": 1},
            today=date(2026, 12, 18),
        )
        self.assertEqual(norm["cities"], ["Tokyo", "Kyoto", "Osaka"])
        self.assertEqual(norm["children_count"], 1)

        segs = allocate_city_segments(norm["cities"], norm["departure_date"], norm["return_date"], norm["nights"])
        self.assertEqual(len(segs), 3)
        self.assertEqual([s["nights"] for s in segs], [3, 2, 2])
        self.assertEqual(segs[0]["check_in_date"], "2027-04-01")
        self.assertEqual(segs[0]["check_out_date"], "2027-04-04")
        self.assertEqual(segs[1]["check_in_date"], "2027-04-04")
        self.assertEqual(segs[1]["check_out_date"], "2027-04-06")
        self.assertEqual(segs[2]["check_in_date"], "2027-04-06")
        self.assertEqual(segs[2]["check_out_date"], "2027-04-08")

        serpapi_calls = []

        def fake_serp(destination, check_in_date, check_out_date, *, adults, children=0, currency="INR", area_query="", **_k):
            serpapi_calls.append((destination, check_in_date, check_out_date, adults, children, area_query))
            return {
                "status": "success",
                "available": True,
                "checked_at_utc": "2026-12-18 12:00 UTC",
                "hotels": [
                    {
                        "hotel_id": f"{destination}_h1",
                        "name": f"{destination} Central Hotel",
                        "type": "hotel",
                        "address": f"Station Road, {destination}",
                        "coordinates": {"latitude": 35.0, "longitude": 135.0},
                        "rate_per_night": 5000,
                        "total_rate": None,
                        "currency": currency,
                        "rating": 4.4,
                        "review_count": 300,
                        "amenities": ["Free Wi-Fi"],
                        "provider": "serpapi_google_hotels",
                        "retrieved_at": "2026-12-18 12:00 UTC",
                    }
                ],
            }

        def fake_geo_attr(text, limit=1, place_type=None, **_k):
            return {
                "status": "success",
                "available": True,
                "location": {"name": text, "formatted": text, "coordinates": {"latitude": 35.0, "longitude": 135.0}, "latitude": 35.0, "longitude": 135.0},
                "results": [],
            }

        import src.backend as backend
        with (
            patch.object(backend, "search_serpapi_hotels", side_effect=fake_serp),
            patch.object(backend, "geocode_geoapify", side_effect=fake_geo_attr),
            patch.object(backend, "compute_geoapify_route_matrix", return_value={"status": "success", "available": True, "routes": [{"origin_index": 0, "destination_index": 0, "distance_km": 2.0, "duration_minutes": 8.0, "travel_mode": "DRIVE", "provider": "geoapify_routes"}]}),
        ):
            out = hotel_agent(
                {
                    "user_query": "Tokyo -> Kyoto -> Osaka",
                    "normalized_constraints": norm,
                    "city_segments": segs,
                    "selected_attractions": [
                        {"name": "Senso-ji", "city": "Tokyo", "coordinates": {"latitude": 35.7148, "longitude": 139.7967}},
                        {"name": "Fushimi Inari", "city": "Kyoto", "coordinates": {"latitude": 34.9671, "longitude": 135.7727}},
                        {"name": "Osaka Castle", "city": "Osaka", "coordinates": {"latitude": 34.6873, "longitude": 135.5262}},
                    ],
                    "recommended_hotel_areas": [
                        {"segment_id": segs[0]["segment_id"], "city": "Tokyo", "query_location": "Asakusa"},
                        {"segment_id": segs[1]["segment_id"], "city": "Kyoto", "query_location": "Kyoto Station"},
                        {"segment_id": segs[2]["segment_id"], "city": "Osaka", "query_location": "Namba"},
                    ],
                }
            )

        self.assertEqual(len(out["hotel_segments"]), 3)
        self.assertEqual(serpapi_calls[0][:5], ("Tokyo", "2027-04-01", "2027-04-04", 3, 1))
        self.assertEqual(serpapi_calls[1][:5], ("Kyoto", "2027-04-04", "2027-04-06", 3, 1))
        self.assertEqual(serpapi_calls[2][:5], ("Osaka", "2027-04-06", "2027-04-08", 3, 1))

        # Verify budget engine sums all 3 hotel segments accurately: (5000 * 3) + (5000 * 2) + (5000 * 2) = 35000
        calc = calculate_budget(
            {
                "flight_per_person": 25000,
                "flight_trip_type": "round_trip",
                "hotel_segments": [
                    {"rate_per_night": 5000, "rooms_needed": 1, "nights": 3},
                    {"rate_per_night": 5000, "rooms_needed": 1, "nights": 2},
                    {"rate_per_night": 5000, "rooms_needed": 1, "nights": 2},
                ],
                "food_per_person_per_day": 1000,
                "local_transport_per_day": 500,
                "currency": "INR",
            },
            norm,
        )
        self.assertEqual(calc["hotel_total"], "35000")

    def test_4_5_6_7_and_10_dates_occupancy_missing_prices_api_errors_and_incomplete_coords(self):
        from src.agents.hotel_agent import hotel_agent
        from src.hotel_ranker import rank_hotels
        from src.travel_apis import parse_serpapi_hotels_response
        import src.backend as backend

        # 6. Missing hotel prices must NEVER be treated as zero and rank after priced hotels
        ranked = rank_hotels(
            [
                {"hotel_id": "unpriced", "name": "No Price Hotel", "rate_per_night": None, "total_rate": None, "currency": "INR", "rating": 4.9, "review_count": 900},
                {"hotel_id": "priced", "name": "Priced Hotel", "rate_per_night": 4000, "total_rate": 8000, "currency": "INR", "rating": 4.1, "review_count": 100},
            ],
            nights=2,
            rooms_needed=1,
        )
        self.assertEqual(ranked[0]["hotel_id"], "priced")
        self.assertEqual(ranked[1]["hotel_id"], "unpriced")
        self.assertEqual(ranked[1]["price"]["status"], "unavailable")
        self.assertIsNone(ranked[1]["price"]["amount"])

        # 10. SerpAPI response with missing coordinates/metadata + Geoapify coordinate enrichment fallback
        parsed = parse_serpapi_hotels_response(
            {
                "search_parameters": {"currency": "USD"},
                "properties": [
                    {
                        "name": "Missing Coords Hotel",
                        "type": "hotel",
                        "rate_per_night": {"extracted_lowest": 100},
                        "amenities": ["Pool"],
                    }
                ],
            },
            destination="Goa",
            check_in_date="2027-02-01",
            check_out_date="2027-02-03",
            adults=4,
            children=2,
            currency="INR",
        )
        self.assertIsNone(parsed["hotels"][0]["coordinates"])
        self.assertTrue(parsed["hotels"][0]["currency_converted"])
        self.assertEqual(parsed["hotels"][0]["original_currency"], "USD")
        self.assertEqual(parsed["hotels"][0]["currency"], "INR")

        # Missing coordinates triggers Geoapify Forward Geocoding fallback cleanly, while dates & adults/children propagate
        geo_queries = []

        def fake_geo_hotel(q, limit=1, **_k):
            geo_queries.append(q)
            return {
                "status": "success",
                "available": True,
                "location": {
                    "name": "Missing Coords Hotel",
                    "formatted": "Calangute, Goa, India",
                    "coordinates": {"latitude": 15.54, "longitude": 73.75},
                },
            }

        with (
            patch.object(backend, "search_serpapi_hotels", return_value=parsed),
            patch.object(backend, "geocode_geoapify", side_effect=fake_geo_hotel),
            patch.object(backend, "compute_geoapify_route_matrix", return_value={"status": "success", "available": True, "routes": [{"origin_index": 0, "destination_index": 0, "distance_km": 1.5, "duration_minutes": 6.0, "travel_mode": "DRIVE", "provider": "geoapify_routes"}]}),
        ):
            res_ok = hotel_agent(
                {
                    "user_query": "Goa",
                    "normalized_constraints": {
                        "destination": "Goa",
                        "departure_date": "2027-02-01",
                        "return_date": "2027-02-03",
                        "nights": 2,
                        "travelers_count": 4,
                        "children_count": 2,
                        "currency": "INR",
                    },
                    "selected_attractions": [{"name": "Baga Beach", "city": "Goa", "coordinates": {"latitude": 15.55, "longitude": 73.75}}],
                }
            )
        self.assertEqual(geo_queries, ["Missing Coords Hotel, Goa"])
        self.assertIsNotNone(res_ok["hotel_options"][0]["coordinates"])

        # 7. API error vs no_results produce honest distinct messages without fabricating hotels
        with (
            patch.object(backend, "search_serpapi_hotels", return_value={"status": "no_results", "available": False, "hotels": []}),
        ):
            res_none = hotel_agent(
                {
                    "user_query": "Goa",
                    "normalized_constraints": {"destination": "Goa", "departure_date": "2027-02-01", "return_date": "2027-02-03", "nights": 2, "travelers_count": 2, "currency": "INR"},
                }
            )
        self.assertEqual(res_none["hotel_options"], [])
        self.assertIn("No live hotel pricing offers", res_none["hotel_results"])

        with (
            patch.object(backend, "search_serpapi_hotels", return_value={"status": "api_error", "available": False, "hotels": []}),
            patch.object(backend, "search_tavily", return_value={"status": "api_error", "available": False, "results": []}),
        ):
            res_err = hotel_agent(
                {
                    "user_query": "Goa",
                    "normalized_constraints": {"destination": "Goa", "departure_date": "2027-02-01", "return_date": "2027-02-03", "nights": 2, "travelers_count": 2, "currency": "INR"},
                }
            )
        self.assertEqual(res_err["hotel_options"], [])
        self.assertIn("non-live advice", res_err["hotel_results"])

    def test_8_and_9_workflow_order_attraction_change_and_hotel_change_skip_flight_search(self):
        from fastapi.testclient import TestClient
        from langgraph.checkpoint.memory import InMemorySaver
        import app
        import src.backend as backend

        compiled = backend.graph.compile(checkpointer=InMemorySaver())
        counters = {"flight_calls": 0, "hotel_calls": 0, "places_calls": 0}

        def fake_json(raw_text: str):
            text = str(raw_text)
            if "SUPERVISOR_ALLOW" in text:
                return {"allowed": True, "reason": ""}
            if "SUPERVISOR_ROUTE" in text:
                return {
                    "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
                    "trip_constraints": {
                        "origin": "Hyderabad",
                        "destination": "Bangalore",
                        "departure_date": "2027-02-10",
                        "return_date": "2027-02-13",
                        "travelers_count": 2,
                        "budget": "80000 INR",
                    },
                    "reasoning": "Full Bangalore trip",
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
            if cabin == "economy":
                counters["flight_calls"] += 1
            return {
                "status": "success",
                "available": True,
                "flights": [{"price": 6000 if cabin == "economy" else 14000, "cabin": cabin, "airlines": ["IndiGo"], "flight_numbers": ["6E 101"], "stops": 0, "currency": "INR"}],
            }

        def fake_geocode(text, limit=1, place_type=None, **_k):
            counters["places_calls"] += 1
            return {
                "status": "success",
                "available": True,
                "location": {
                    "name": "Bangalore",
                    "formatted": "Bengaluru, Karnataka, India",
                    "city": "Bengaluru",
                    "country": "India",
                    "latitude": 12.9767936,
                    "longitude": 77.590082,
                    "coordinates": {"latitude": 12.9767936, "longitude": 77.590082},
                },
            }

        def fake_geoapify_places(lat, lon, radius_meters=10000, limit=25, city="", **_k):
            counters["places_calls"] += 1
            return {
                "status": "success",
                "available": True,
                "places": [
                    {
                        "place_id": "geo_1",
                        "name": "Lalbagh Botanical Garden",
                        "address": "Mavalli, Bengaluru, India",
                        "formatted_address": "Lalbagh Botanical Garden, Mavalli, Bengaluru, India",
                        "city": "Bengaluru",
                        "area": "Mavalli",
                        "coordinates": {"latitude": 12.9507, "longitude": 77.5848},
                        "categories": ["leisure", "leisure.park", "tourism.attraction"],
                        "distance_meters": 2950,
                        "distance_km": 2.95,
                        "datasource": {"sourcename": "openstreetmap", "wikidata": "Q1786557"},
                        "provider": "geoapify_places",
                    },
                    {
                        "place_id": "geo_dup",
                        "name": "Lalbagh Botanical Garden",  # duplicate filtered out cleanly
                        "address": "Mavalli, Bengaluru",
                        "formatted_address": "Mavalli, Bengaluru",
                        "city": "Bengaluru",
                        "coordinates": {"latitude": 12.9507, "longitude": 77.5848},
                        "categories": ["leisure.park"],
                        "distance_meters": 3000,
                        "datasource": {"sourcename": "openstreetmap"},
                        "provider": "geoapify_places",
                    },
                    {
                        "place_id": "geo_unnamed",
                        "name": "",  # unnamed entry filtered out cleanly
                        "city": "Bengaluru",
                        "coordinates": {"latitude": 12.96, "longitude": 77.59},
                        "categories": ["tourism"],
                    },
                    {
                        "place_id": "geo_2",
                        "name": "Bangalore Palace",
                        "address": "Vasanth Nagar, Bengaluru, India",
                        "formatted_address": "Bangalore Palace, Vasanth Nagar, Bengaluru, India",
                        "city": "Bengaluru",
                        "area": "Vasanth Nagar",
                        "coordinates": {"latitude": 12.9988, "longitude": 77.5921},
                        "categories": ["tourism", "tourism.sights", "heritage"],
                        "distance_meters": 2450,
                        "distance_km": 2.45,
                        "datasource": {"sourcename": "openstreetmap", "wikipedia": "en:Bangalore Palace"},
                        "provider": "geoapify_places",
                    },
                ],
            }

        def fake_hotels(*_a, area_query="", **_k):
            counters["hotel_calls"] += 1
            return {
                "status": "success",
                "available": True,
                "checked_at_utc": "2026-12-18 12:00 UTC",
                "hotels": [
                    {
                        "hotel_id": f"bh_{area_query or 'central'}_1",
                        "name": f"{area_query or 'Central'} Stay",
                        "type": "hotel",
                        "address": f"{area_query or 'MG Road'}, Bangalore",
                        "coordinates": {"latitude": 12.96, "longitude": 77.59},
                        "rate_per_night": 3000,
                        "total_rate": 9000,
                        "currency": "INR",
                        "rating": 4.5,
                        "review_count": 500,
                        "amenities": ["Free Wi-Fi", "Breakfast"],
                        "booking_url": "https://example.com/hotel1",
                        "provider": "serpapi_google_hotels",
                        "retrieved_at": "2026-12-18 12:00 UTC",
                    },
                    {
                        "hotel_id": f"bh_{area_query or 'central'}_2",
                        "name": f"{area_query or 'Central'} Grand",
                        "type": "hotel",
                        "address": f"{area_query or 'Indiranagar'}, Bangalore",
                        "coordinates": {"latitude": 12.97, "longitude": 77.64},
                        "rate_per_night": 5000,
                        "total_rate": 15000,
                        "currency": "INR",
                        "rating": 4.8,
                        "review_count": 1200,
                        "amenities": ["Free Wi-Fi", "Pool"],
                        "booking_url": "https://example.com/hotel2",
                        "provider": "serpapi_google_hotels",
                        "retrieved_at": "2026-12-18 12:00 UTC",
                    },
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
            patch.object(backend, "geocode_geoapify", side_effect=fake_geocode),
            patch.object(backend, "search_geoapify_places", side_effect=fake_geoapify_places),
            patch.object(backend, "compute_geoapify_route_matrix", return_value={"status": "success", "available": True, "routes": [{"origin_index": 0, "destination_index": 0, "distance_km": 3.2, "duration_minutes": 11.0, "travel_mode": "DRIVE", "provider": "geoapify_routes"}, {"origin_index": 1, "destination_index": 0, "distance_km": 5.5, "duration_minutes": 18.0, "travel_mode": "DRIVE", "provider": "geoapify_routes"}]}),
            patch.object(backend, "search_serpapi_hotels", side_effect=fake_hotels),
            patch.object(backend, "search_tavily", return_value={"available": True, "results": [{"title": "Pleasant Feb"}]}),
            TestClient(app.app) as client,
        ):
            # Step 1 (Option 2 Parallel Workflow): flight + hotel + destination + weather run in parallel -> route -> transport -> price_research -> budget -> itinerary -> critic -> approve_itinerary
            r1 = client.post("/api/travel", json={"message": "Bangalore trip from Hyderabad 2027-02-10 to 2027-02-13 2 travelers 80000 INR"})
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            tid = d1["thread_id"]
            self.assertEqual(d1["interrupt_step"], "approve_itinerary")
            self.assertTrue(d1["can_change_flight"])
            self.assertTrue(d1["can_change_attractions"])
            self.assertTrue(d1["can_change_hotel"])
            initial_flight_calls = counters["flight_calls"]
            self.assertGreaterEqual(initial_flight_calls, 1)
            self.assertGreaterEqual(counters["hotel_calls"], 1)
            self.assertIn("validation_results", d1)

            # Step 2 (Req 9): Change selected hotel -> re-picks hotel WITHOUT repeating flight_agent or SerpApi hotel search!
            hotel_calls_before_swap = counters["hotel_calls"]
            r2 = client.post("/api/travel/approve", json={"thread_id": tid, "approved": False, "action": "change_hotel", "feedback": ""})
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["interrupt_step"], "select_hotel")
            self.assertEqual(counters["flight_calls"], initial_flight_calls)
            self.assertEqual(counters["hotel_calls"], hotel_calls_before_swap)
            hotel_opts_1 = r2.json()["interrupt_options"]

            r3 = client.post("/api/travel/select", json={"thread_id": tid, "choice_id": hotel_opts_1[-1]["id"]})
            self.assertEqual(r3.status_code, 200)
            self.assertEqual(r3.json()["interrupt_step"], "approve_itinerary")
            self.assertTrue(r3.json()["selected_hotel"]["user_selected"])

            # Step 3 (Req 8): Change attractions -> re-routes & updates draft WITHOUT repeating flight_agent!
            r4 = client.post("/api/travel/approve", json={"thread_id": tid, "approved": False, "action": "change_attractions", "feedback": ""})
            self.assertEqual(r4.status_code, 200)
            self.assertEqual(r4.json()["interrupt_step"], "select_attractions")
            attr_ids = [o["id"] for o in r4.json()["interrupt_options"]]
            self.assertEqual(len(attr_ids), 2)

            r5 = client.post("/api/travel/select", json={"thread_id": tid, "choice_ids": attr_ids})
            self.assertEqual(r5.status_code, 200)
            self.assertEqual(r5.json()["interrupt_step"], "approve_itinerary")
            self.assertEqual(counters["flight_calls"], initial_flight_calls)  # Flight search NOT repeated!
            self.assertEqual(len(r5.json()["selected_attractions"]), 2)

            r6 = client.post("/api/travel/approve", json={"thread_id": tid, "approved": True, "action": "approve", "feedback": ""})
            self.assertEqual(r6.status_code, 200)
            self.assertTrue(r6.json()["approved"])


    def test_11_geoapify_geocoding_places_filter_dedup_and_key_redaction(self):
        from src.agents.destination_discovery_agent import filter_and_rank_attractions
        from src.travel_apis import (
            parse_geoapify_geocode_response,
            parse_geoapify_places_response,
            parse_geoapify_route_matrix_response,
            sanitize_error_message,
        )

        self.assertNotIn("secret123", sanitize_error_message("https://api.geoapify.com/v2/places?apiKey=secret123&limit=5"))

        geo = parse_geoapify_geocode_response(
            {
                "features": [
                    {
                        "properties": {
                            "lat": 12.9767936,
                            "lon": 77.590082,
                            "city": "Bengaluru",
                            "country": "India",
                            "formatted": "Bengaluru, KA, India",
                            "place_id": "geo_blr",
                            "datasource": {"sourcename": "openstreetmap"},
                        }
                    }
                ]
            },
            query="Bengaluru, India",
        )
        self.assertEqual(geo["status"], "success")
        self.assertEqual(geo["location"]["city"], "Bengaluru")
        self.assertAlmostEqual(geo["location"]["latitude"], 12.9767936)

        places = parse_geoapify_places_response(
            {
                "features": [
                    {"properties": {"name": "", "lat": 12.97, "lon": 77.59, "categories": ["tourism"], "distance": 200}},
                    {
                        "properties": {
                            "name": "Cubbon Park",
                            "lat": 12.9742,
                            "lon": 77.5921,
                            "formatted": "Cubbon Park, Bengaluru, India",
                            "categories": ["leisure", "leisure.park"],
                            "distance": 420,
                            "place_id": "p_cubbon",
                            "datasource": {"sourcename": "openstreetmap", "raw": {"osm_id": 22895320}},
                        }
                    },
                    {
                        "properties": {
                            "name": "Cubbon Park",
                            "lat": 12.9742,
                            "lon": 77.5921,
                            "formatted": "Cubbon Park, Bengaluru",
                            "categories": ["leisure.park"],
                            "distance": 430,
                            "place_id": "p_cubbon_dup",
                        }
                    },
                    {
                        "properties": {
                            "name": "Tipu Sultan's Summer Palace",
                            "lat": 12.9593,
                            "lon": 77.5736,
                            "formatted": "Tipu Palace, Bengaluru, India",
                            "categories": ["tourism", "tourism.sights", "heritage"],
                            "distance": 2600,
                            "place_id": "p_tipu",
                            "datasource": {"sourcename": "openstreetmap", "raw": {"wikipedia": "en:Tipu"}},
                        }
                    },
                ]
            },
            city="Bengaluru",
            radius_meters=10000,
        )
        ranked = filter_and_rank_attractions(places["places"], city="Bengaluru")
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["name"], "Tipu Sultan's Summer Palace")
        self.assertEqual(ranked[1]["name"], "Cubbon Park")
        self.assertEqual(ranked[1]["distance_meters"], 420)
        self.assertEqual(ranked[1]["datasource"]["sourcename"], "openstreetmap")

        rm = parse_geoapify_route_matrix_response(
            {"sources_to_targets": [[{"distance": 5486, "time": 409, "source_index": 0, "target_index": 0}]]}
        )
        self.assertEqual(rm["status"], "success")
        self.assertEqual(rm["routes"][0]["distance_km"], 5.49)
        self.assertEqual(rm["routes"][0]["duration_minutes"], 6.8)
        self.assertEqual(rm["routes"][0]["provider"], "geoapify_routes")


@unittest.skipUnless(os.getenv("RUN_LIVE_API_SMOKE") == "1", "Live API smoke test only runs when RUN_LIVE_API_SMOKE=1")
class TestDynamicHotelLiveSmoke(unittest.TestCase):
    def test_live_geoapify_and_serpapi_smoke(self):
        from dotenv import load_dotenv

        load_dotenv()
        from src.travel_apis import compute_geoapify_route_matrix, geocode_geoapify, search_geoapify_places, search_serpapi_hotels

        geo = geocode_geoapify("Bengaluru, India", limit=1, place_type="city")
        self.assertEqual(geo["status"], "success")
        lat, lon = geo["location"]["latitude"], geo["location"]["longitude"]
        places = search_geoapify_places(lat, lon, radius_meters=10000, limit=10, city="Bengaluru")
        self.assertEqual(places["status"], "success")
        rm = compute_geoapify_route_matrix(
            [{"latitude": lat, "longitude": lon}],
            [{"latitude": lat + 0.02, "longitude": lon + 0.02}],
        )
        self.assertEqual(rm["status"], "success")
        hotels = search_serpapi_hotels("Bengaluru", "2027-02-10", "2027-02-13", adults=2, currency="INR", area_query="MG Road")
        self.assertIn(hotels["status"], {"success", "no_results"})


if __name__ == "__main__":
    unittest.main()
