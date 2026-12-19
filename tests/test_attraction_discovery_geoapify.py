"""Tests for Dynamic Destination Attraction Discovery Using Geoapify (mocked Bengaluru fixtures)."""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

import requests


BENGALURU_GEOCODE_FIXTURE = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {
                "name": "Bengaluru",
                "city": "Bengaluru",
                "state": "Karnataka",
                "country": "India",
                "country_code": "in",
                "formatted": "Bengaluru, Karnataka, India",
                "lat": 12.9767936,
                "lon": 77.590082,
                "result_type": "city",
                "place_id": "5119a6e82b4b655340595f2f963dc5f42940f00101f9018f5c1a0000000000c00208",
                "datasource": {
                    "sourcename": "openstreetmap",
                    "attribution": "© OpenStreetMap contributors",
                    "url": "https://www.openstreetmap.org/copyright",
                    "raw": {"osm_id": 7902476},
                },
            },
        }
    ],
}


BENGALURU_PLACES_FIXTURE = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {
                "name": "Traffic Police Museum",
                "formatted": "Queen's Road, Bengaluru, Karnataka, India",
                "city": "Bengaluru",
                "suburb": "Shivajinagar",
                "country": "India",
                "lat": 12.9830719,
                "lon": 77.5969133,
                "distance": 1294,
                "categories": ["entertainment", "entertainment.museum"],
                "place_id": "place_traffic_museum",
                "datasource": {"sourcename": "openstreetmap", "raw": {"osm_id": 1001}},
            },
        },
        {
            "type": "Feature",
            "properties": {
                "name": "Lalbagh Botanical Garden",
                "formatted": "Mavalli, Bengaluru, Karnataka, India",
                "city": "Bengaluru",
                "suburb": "Mavalli",
                "country": "India",
                "lat": 12.9507432,
                "lon": 77.5847773,
                "distance": 2950,
                "categories": ["leisure", "leisure.park", "tourism.attraction"],
                "details": ["details.wiki_and_media"],
                "place_id": "place_lalbagh",
                "datasource": {"sourcename": "openstreetmap", "raw": {"wikipedia": "en:Lal_Bagh"}},
            },
        },
        {
            "type": "Feature",
            "properties": {
                "name": "Kempegowda Tower Statue",
                "formatted": "Lalbagh Road, Bengaluru, India",
                "city": "Bengaluru",
                "lat": 12.9520,
                "lon": 77.5860,
                "distance": 900,
                "categories": ["tourism", "tourism.sights", "tourism.sights.artwork"],
                "place_id": "place_statue_small",
                "datasource": {"sourcename": "openstreetmap", "raw": {"osm_id": 1003}},
            },
        },
        {
            "type": "Feature",
            "properties": {
                "name": "ISKCON Temple Bengaluru",
                "formatted": "Hare Krishna Hill, Rajajinagar, Bengaluru, India",
                "city": "Bengaluru",
                "lat": 13.0098,
                "lon": 77.5511,
                "distance": 5600,
                "categories": ["religion", "religion.place_of_worship", "tourism.sights"],
                "place_id": "place_iskcon",
                "datasource": {"sourcename": "openstreetmap", "raw": {"wikidata": "Q3520521"}},
            },
        },
        {
            "type": "Feature",
            "properties": {
                "name": "Ranga Shankara Theatre",
                "formatted": "JP Nagar, Bengaluru, India",
                "city": "Bengaluru",
                "lat": 12.9091,
                "lon": 77.5869,
                "distance": 7500,
                "categories": ["entertainment", "entertainment.culture"],
                "place_id": "place_ranga_shankara",
                "datasource": {"sourcename": "openstreetmap", "raw": {"osm_id": 1005}},
            },
        },
    ],
}


class TestAttractionDiscoveryGeoapify(unittest.TestCase):
    def test_1_successful_destination_geocoding(self):
        from src.travel_apis import geocode_geoapify

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = BENGALURU_GEOCODE_FIXTURE

        with patch.dict(os.environ, {"GEOAPIFY_API_KEY": "test_geo_key"}), patch(
            "src.travel_apis.requests.get", return_value=mock_resp
        ) as mock_get:
            res = geocode_geoapify("Bengaluru, India", limit=1, place_type="city")

        self.assertEqual(res["status"], "success")
        self.assertTrue(res["available"])
        loc = res["location"]
        self.assertAlmostEqual(loc["latitude"], 12.9767936)
        self.assertAlmostEqual(loc["longitude"], 77.590082)
        self.assertEqual(loc["city"], "Bengaluru")
        self.assertEqual(loc["country"], "India")
        self.assertEqual(loc["formatted"], "Bengaluru, Karnataka, India")
        _, kwargs = mock_get.call_args
        self.assertEqual(kwargs["params"]["text"], "Bengaluru, India")
        self.assertEqual(kwargs["params"]["apiKey"], "test_geo_key")

    def test_2_places_api_request_params_and_response_parsing(self):
        from src.travel_apis import search_geoapify_places

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = BENGALURU_PLACES_FIXTURE

        with patch.dict(os.environ, {"GEOAPIFY_API_KEY": "test_geo_key"}), patch(
            "src.travel_apis.requests.get", return_value=mock_resp
        ) as mock_get:
            res = search_geoapify_places(
                12.9716,
                77.5946,
                radius_meters=10000,
                limit=100,
                lang="en",
                city="Bengaluru",
            )

        self.assertEqual(res["status"], "success")
        self.assertTrue(res["available"])
        _, kwargs = mock_get.call_args
        params = kwargs["params"]
        self.assertEqual(params["filter"], "circle:77.5946,12.9716,10000")
        self.assertEqual(params["bias"], "proximity:77.5946,12.9716")
        self.assertEqual(params["limit"], 100)
        self.assertEqual(params["lang"], "en")
        self.assertIn("tourism.attraction", params["categories"])
        self.assertEqual(params["apiKey"], "test_geo_key")

        museum = res["places"][0]
        self.assertEqual(museum["place_id"], "place_traffic_museum")
        self.assertEqual(museum["name"], "Traffic Police Museum")
        self.assertEqual(museum["formatted_address"], "Queen's Road, Bengaluru, Karnataka, India")
        self.assertAlmostEqual(museum["latitude"], 12.9830719)
        self.assertAlmostEqual(museum["longitude"], 77.5969133)
        self.assertEqual(museum["distance_from_destination_m"], 1294)
        self.assertEqual(museum["categories"], ["entertainment", "entertainment.museum"])
        self.assertEqual(museum["source"], "geoapify_openstreetmap")

    def test_3_and_4_missing_name_and_missing_or_invalid_coordinates_excluded(self):
        from src.agents.destination_discovery_agent import filter_and_rank_attractions
        from src.travel_apis import parse_geoapify_places_response

        raw = {
            "features": [
                {"properties": {"name": "", "lat": 12.97, "lon": 77.59, "categories": ["tourism.sights"], "place_id": "bad1"}},
                {"properties": {"name": "Unnamed", "lat": 12.97, "lon": 77.59, "categories": ["tourism.sights"], "place_id": "bad2"}},
                {"properties": {"name": "No Coords Museum", "categories": ["entertainment.museum"], "place_id": "bad3"}},
                {"properties": {"name": "Out Of Range", "lat": 95.0, "lon": 77.59, "categories": ["tourism.sights"], "place_id": "bad4"}},
                BENGALURU_PLACES_FIXTURE["features"][0],
            ]
        }
        parsed = parse_geoapify_places_response(raw, city="Bengaluru")
        filtered = filter_and_rank_attractions(parsed["places"], city="Bengaluru")
        self.assertEqual([a["name"] for a in filtered], ["Traffic Police Museum"])

    def test_5_and_6_duplicate_place_id_and_fallback_name_coord_dedup(self):
        from src.agents.destination_discovery_agent import filter_and_rank_attractions

        places = [
            {
                "place_id": "dup_same_id",
                "name": "Bangalore Palace",
                "formatted_address": "Vasanth Nagar, Bengaluru",
                "latitude": 12.9987,
                "longitude": 77.5921,
                "distance_from_destination_m": 2500,
                "categories": ["heritage", "tourism.attraction"],
                "datasource": {"sourcename": "openstreetmap"},
            },
            {
                "place_id": "dup_same_id",
                "name": "Bangalore Palace (Entrance)",
                "formatted_address": "Palace Road, Bengaluru",
                "latitude": 12.9989,
                "longitude": 77.5922,
                "distance_from_destination_m": 2510,
                "categories": ["tourism.attraction"],
                "datasource": {"sourcename": "openstreetmap", "wikipedia": "en:Bangalore_Palace"},
            },
            {
                "place_id": "",
                "name": "Cubbon Park",
                "formatted_address": "Kasturba Road, Bengaluru",
                "latitude": 12.9764,
                "longitude": 77.5929,
                "distance_from_destination_m": 350,
                "categories": ["leisure.park"],
            },
            {
                "place_id": "",
                "name": "Cubbon Park",
                "formatted_address": "Cubbon Park, Bengaluru, India",
                "latitude": 12.9764,
                "longitude": 77.5929,
                "distance_from_destination_m": 360,
                "categories": ["leisure.park", "tourism.attraction"],
                "datasource": {"wikipedia": "en:Cubbon_Park"},
            },
        ]
        ranked = filter_and_rank_attractions(places, city="Bengaluru")
        self.assertEqual(len(ranked), 2)
        names = [a["name"] for a in ranked]
        self.assertIn("Cubbon Park", names)
        self.assertTrue(any("Bangalore Palace" in n for n in names))

    def test_7_category_ranking_prioritizes_major_sights_over_low_value_statues(self):
        from src.agents.destination_discovery_agent import filter_and_rank_attractions
        from src.travel_apis import parse_geoapify_places_response

        parsed = parse_geoapify_places_response(BENGALURU_PLACES_FIXTURE, city="Bengaluru")
        ranked = filter_and_rank_attractions(parsed["places"], city="Bengaluru")
        names = [a["name"] for a in ranked]

        # High-priority museum/park/religious sights must rank above cultural theatre (medium) and small statue (low)
        self.assertIn("Kempegowda Tower Statue", names)  # Not dropped outright
        self.assertLess(names.index("Lalbagh Botanical Garden"), names.index("Ranga Shankara Theatre"))
        self.assertLess(names.index("Traffic Police Museum"), names.index("Kempegowda Tower Statue"))
        self.assertLess(names.index("Ranga Shankara Theatre"), names.index("Kempegowda Tower Statue"))

    def test_8_empty_api_response_returns_no_results_without_fake_places(self):
        from src.agents.destination_discovery_agent import destination_discovery_agent
        from src.travel_apis import parse_geoapify_places_response

        empty = parse_geoapify_places_response({"type": "FeatureCollection", "features": []}, city="Bengaluru")
        self.assertEqual(empty["status"], "no_results")
        self.assertFalse(empty["available"])
        self.assertEqual(empty["places"], [])

        with patch(
            "src.agents.destination_discovery_agent.resolve_dep",
            side_effect=lambda name, default=None: (
                (lambda *a, **kw: {"status": "success", "available": True, "location": {"latitude": 12.9768, "longitude": 77.5901, "city": "Bengaluru", "country": "India", "formatted": "Bengaluru, India", "coordinates": {"latitude": 12.9768, "longitude": 77.5901}}})
                if name == "geocode_geoapify"
                else (lambda *a, **kw: {"status": "no_results", "available": False, "places": []})
            ),
        ):
            out = destination_discovery_agent({"normalized_constraints": {"destination": "Bengaluru", "cities": ["Bengaluru"]}})

        self.assertEqual(out["attraction_options"], [])
        self.assertEqual(out["attraction_search_status"], "no_results")

    def test_9_timeout_http_error_invalid_json_and_geocoding_failure_never_leak_key_or_fake_data(self):
        from src.agents.destination_discovery_agent import destination_discovery_agent
        from src.travel_apis import geocode_geoapify, search_geoapify_places

        with patch.dict(os.environ, {"GEOAPIFY_API_KEY": "super_secret_geo_key"}), patch(
            "src.travel_apis.requests.get",
            side_effect=requests.Timeout("https://api.geoapify.com/v2/places?apiKey=super_secret_geo_key timed out"),
        ), patch("src.travel_apis.time.sleep", return_value=None):
            with self.assertLogs("tripmate.apis", level="WARNING") as cm:
                timeout_res = search_geoapify_places(12.97, 77.59, city="Bengaluru")

        self.assertEqual(timeout_res["status"], "api_error")
        self.assertEqual(timeout_res["places"], [])
        self.assertFalse(any("super_secret_geo_key" in line for line in cm.output))

        bad_http = MagicMock()
        bad_http.status_code = 401
        bad_http.raise_for_status.side_effect = requests.HTTPError("401 Unauthorized")
        with patch.dict(os.environ, {"GEOAPIFY_API_KEY": "super_secret_geo_key"}), patch(
            "src.travel_apis.requests.get", return_value=bad_http
        ):
            http_res = geocode_geoapify("Bengaluru")
        self.assertEqual(http_res["status"], "api_error")
        self.assertIsNone(http_res["location"])

        bad_json = MagicMock()
        bad_json.status_code = 200
        bad_json.json.side_effect = ValueError("Invalid JSON")
        with patch.dict(os.environ, {"GEOAPIFY_API_KEY": "super_secret_geo_key"}), patch(
            "src.travel_apis.requests.get", return_value=bad_json
        ):
            json_res = search_geoapify_places(12.97, 77.59)
        self.assertEqual(json_res["status"], "api_error")
        self.assertEqual(json_res["places"], [])

        # Geocoding failure in agent returns clear error instead of guessing coordinates
        with patch(
            "src.agents.destination_discovery_agent.resolve_dep",
            side_effect=lambda name, default=None: (
                (lambda *a, **kw: {"status": "api_error", "available": False, "location": None, "reason": "Geoapify Geocoding request failed."})
                if name == "geocode_geoapify"
                else (lambda *a, **kw: {"status": "success", "available": True, "places": []})
            ),
        ):
            fail_state = destination_discovery_agent({"normalized_constraints": {"destination": "Atlantis", "cities": ["Atlantis"]}})

        self.assertEqual(fail_state["destination_coordinates"], {})
        self.assertEqual(fail_state["attraction_options"], [])
        self.assertEqual(fail_state["attraction_search_status"], "api_error")
        self.assertIn("Geocoding", fail_state["attraction_search_error"])

    def test_10_save_selected_attractions_and_coordinates_in_travel_state(self):
        from src.agents.destination_discovery_agent import destination_discovery_agent
        from src.agents.hitl_agent import select_attractions_node
        from src.travel_apis import parse_geoapify_geocode_response, parse_geoapify_places_response

        geo_parsed = parse_geoapify_geocode_response(BENGALURU_GEOCODE_FIXTURE, query="Bengaluru, India")
        places_parsed = parse_geoapify_places_response(BENGALURU_PLACES_FIXTURE, city="Bengaluru")

        with patch(
            "src.agents.destination_discovery_agent.resolve_dep",
            side_effect=lambda name, default=None: (
                (lambda *a, **kw: geo_parsed)
                if name == "geocode_geoapify"
                else (lambda *a, **kw: places_parsed)
            ),
        ):
            state_update = destination_discovery_agent(
                {"normalized_constraints": {"destination": "Bengaluru", "cities": ["Bengaluru"], "departure_date": "2027-02-10", "return_date": "2027-02-13", "nights": 3}}
            )

        self.assertEqual(state_update["attraction_search_status"], "success")
        self.assertAlmostEqual(state_update["destination_coordinates"]["latitude"], 12.9767936)
        self.assertAlmostEqual(state_update["destination_coordinates"]["longitude"], 77.590082)
        options = state_update["attraction_options"]
        self.assertEqual(len(options), 5)
        self.assertNotIn("selected_attractions", state_update)  # Never auto-selected!

        chosen_two = [options[0]["id"], options[2]["id"]]
        with patch("src.agents.hitl_agent.interrupt", return_value={"choice_ids": chosen_two}):
            selection_update = select_attractions_node(
                {
                    "destination_coordinates": state_update["destination_coordinates"],
                    "attraction_options": options,
                    "discovered_attractions": options,
                    "city_segments": state_update["city_segments"],
                }
            )

        selected = selection_update["selected_attractions"]
        self.assertEqual(len(selected), 2)
        self.assertEqual({s["id"] for s in selected}, set(chosen_two))
        for item in selected:
            self.assertIn("place_id", item)
            self.assertIsNotNone(item["latitude"])
            self.assertIsNotNone(item["longitude"])


if __name__ == "__main__":
    unittest.main()
