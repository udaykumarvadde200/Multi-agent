from decimal import Decimal
import unittest

from src.budget_engine import (
    calculate_budget,
    normalize_constraints_data,
    validate_airline_recommendations,
    validate_arrival_schedule_conflict,
    validate_budget,
    validate_budget_line_items_sum,
    validate_final_response_consistency,
    validate_market_verification,
)


class TestBudgetEngine(unittest.TestCase):
    def test_goa_dates_nights_and_calendar_days(self):
        norm = normalize_constraints_data(
            "Plan a Goa trip for 6 friends under 150000 INR",
            {
                "departure_date": "2026-12-25",
                "return_date": "2026-12-30",
            },
        )
        self.assertEqual(norm["nights"], 5)
        self.assertEqual(norm["calendar_days"], 6)
        self.assertEqual(norm["travelers_count"], 6)
        self.assertEqual(norm["budget_amount"], "150000")
        self.assertEqual(norm["currency"], "INR")
        self.assertEqual(norm["validation_errors"], [])

    def test_ambiguous_travelers_not_defaulted_to_one(self):
        norm = normalize_constraints_data(
            "Plan a trip to Goa under 50000 INR",
            {"departure_date": "2026-12-25", "return_date": "2026-12-30"},
        )
        self.assertIsNone(norm["travelers_count"])

    def test_return_date_must_be_after_departure(self):
        norm = normalize_constraints_data(
            "Plan a Goa trip",
            {"departure_date": "2026-12-30", "return_date": "2026-12-25"},
        )
        self.assertIsNone(norm["nights"])
        self.assertTrue(any("return_date" in e for e in norm["validation_errors"]))

    def test_six_travelers_and_three_rooms_over_budget(self):
        constraints = normalize_constraints_data(
            "Plan a Goa trip for 6 friends under 150000 INR",
            {"departure_date": "2026-12-25", "return_date": "2026-12-30"},
        )
        costs = {
            "flight_per_person": 16500,
            "flight_trip_type": "round_trip",
            "hotel_per_room_per_night": 3200,
            "rooms_needed": 3,
            "accommodation_pricing_basis": "per_room_per_night",
            "food_per_person_per_day": 600,
            "local_transport_per_day": 3500,
            "activities_total": 21000,
            "currency": "INR",
            "evidence_status": "estimated",
        }
        calc = calculate_budget(costs, constraints)
        summary = validate_budget(calc, constraints)

        # 6 * 16500 = 99000
        self.assertEqual(summary["flight_total"], "99000")
        # 3 * 3200 * 5 = 48000
        self.assertEqual(summary["hotel_total"], "48000")
        # 600 * 6 * 6 = 21600
        self.assertEqual(summary["food_total"], "21600")
        # 3500 * 6 = 21000
        self.assertEqual(summary["transport_total"], "21000")
        # 99000 + 48000 + 21600 + 21000 + 21000 = 210600
        self.assertEqual(summary["grand_total"], "210600")
        self.assertEqual(summary["budget_status"], "OVER_BUDGET")
        self.assertEqual(summary["deficit"], "60600")

    def test_missing_flight_price_returns_incomplete(self):
        constraints = normalize_constraints_data(
            "Plan a Goa trip for 6 friends under 150000 INR",
            {"departure_date": "2026-12-25", "return_date": "2026-12-30"},
        )
        costs = {
            "flight_per_person": None,
            "flight_trip_type": "round_trip",
            "hotel_per_room_per_night": 3200,
            "rooms_needed": 3,
            "food_per_person_per_day": 600,
            "local_transport_per_day": 1500,
            "currency": "INR",
        }
        summary = validate_budget(calculate_budget(costs, constraints), constraints)
        self.assertEqual(summary["budget_status"], "INCOMPLETE")
        self.assertIn("flight_per_person", summary["missing_inputs"])

    def test_missing_flight_trip_type_or_food_or_transport_returns_incomplete(self):
        constraints = normalize_constraints_data(
            "Plan a Goa trip for 2 friends under 50000 INR",
            {"departure_date": "2026-12-25", "return_date": "2026-12-27"},
        )
        costs = {
            "flight_per_person": 5000,
            "hotel_per_room_per_night": 2000,
            "rooms_needed": 1,
            "food_per_person_per_day": 0,
            "local_transport_per_day": None,
            "currency": "INR",
        }
        summary = validate_budget(calculate_budget(costs, constraints), constraints)
        self.assertEqual(summary["budget_status"], "INCOMPLETE")
        self.assertIn("flight_trip_type", summary["missing_inputs"])
        self.assertIn("food_per_person_per_day", summary["missing_inputs"])
        self.assertIn("local_transport_per_day", summary["missing_inputs"])

    def test_outbound_plus_return_and_total_property_per_night(self):
        constraints = normalize_constraints_data(
            "Plan a Goa trip for 6 friends under 150000 INR",
            {"departure_date": "2026-12-25", "return_date": "2026-12-30"},
        )
        costs = {
            "flight_trip_type": "outbound_plus_return",
            "outbound_flight_per_person": 8000,
            "return_flight_per_person": 8500,
            "hotel_per_room_per_night": 8400,
            "accommodation_pricing_basis": "total_property_per_night",
            "food_per_person_per_day": 500,
            "local_transport_per_day": 1000,
            "currency": "INR",
        }
        summary = validate_budget(calculate_budget(costs, constraints), constraints)
        # 6 * 16500 = 99000; hotel 8400 * 5 = 42000; food 500*6*6=18000; trans 1000*6=6000 -> 165000
        self.assertEqual(summary["flight_total"], "99000")
        self.assertEqual(summary["hotel_total"], "42000")
        self.assertEqual(summary["grand_total"], "165000")
        self.assertEqual(summary["budget_status"], "OVER_BUDGET")

    def test_one_way_flight_cost_rejected(self):
        constraints = normalize_constraints_data(
            "Plan a Goa trip for 2 friends under 50000 INR",
            {"departure_date": "2026-12-25", "return_date": "2026-12-28"},
        )
        costs = {
            "flight_per_person": 5000,
            "flight_trip_type": "one_way",
            "hotel_per_room_per_night": 2500,
            "rooms_needed": 1,
            "food_per_person_per_day": 500,
            "local_transport_per_day": 1000,
            "currency": "INR",
        }
        summary = validate_budget(calculate_budget(costs, constraints), constraints)
        self.assertEqual(summary["budget_status"], "INCOMPLETE")
        self.assertTrue(any("One-way" in e for e in summary["validation_errors"]))

    def test_currency_mismatch_rejected_or_converted_explicitly(self):
        constraints = normalize_constraints_data(
            "Plan a Goa trip for 2 friends under 50000 INR",
            {"departure_date": "2026-12-25", "return_date": "2026-12-27"},
        )
        costs = {
            "flight_per_person": 100,
            "flight_trip_type": "round_trip",
            "hotel_per_room_per_night": 50,
            "rooms_needed": 1,
            "food_per_person_per_day": 10,
            "local_transport_per_day": 10,
            "currency": "USD",
        }
        no_fx = validate_budget(calculate_budget(costs, constraints), constraints)
        self.assertEqual(no_fx["budget_status"], "INCOMPLETE")
        self.assertTrue(any("Currency mismatch" in e for e in no_fx["validation_errors"]))

        with_fx = validate_budget(
            calculate_budget(costs, constraints, exchange_rates={"USD_INR": Decimal("85")}),
            constraints,
        )
        self.assertEqual(with_fx["budget_status"], "WITHIN_BUDGET")
        # flights: 100*85*2=17000, hotel: 50*85*1*2=8500, food: 10*85*2*3=5100, trans: 10*85*3=2550 -> 33150
        self.assertEqual(with_fx["grand_total"], "33150")

    def test_goa_baseline_catches_over_budget_missing_expenses_goair_and_day1_conflict(self):
        constraints = normalize_constraints_data(
            "Plan a 5-day Goa trip for 6 friends from Delhi (DEL) to Goa (GOI), departing 2026-12-25 and returning 2026-12-30, under 150000 INR.",
            {"departure_date": "2026-12-25", "return_date": "2026-12-30"},
        )
        baseline_costs = {
            "flight_per_person": 18806,
            "flight_trip_type": "round_trip",
            "hotel_per_room_per_night": 8400,
            "accommodation_pricing_basis": "total_property_per_night",
            "food_per_person_per_day": 0,
            "local_transport_per_day": 0,
            "activities_total": 0,
            "currency": "INR",
        }
        summary = validate_budget(calculate_budget(baseline_costs, constraints), constraints)
        # Known costs (112836 + 42000 = 154836) exceed 150000 -> OVER_BUDGET immediately, AND missing food/transport flagged!
        self.assertEqual(summary["budget_status"], "OVER_BUDGET")
        self.assertEqual(summary["deficit"], "4836")
        self.assertIn("food_per_person_per_day", summary["missing_inputs"])
        self.assertIn("local_transport_per_day", summary["missing_inputs"])

        # Outdated airline GoAir caught
        self.assertTrue(validate_airline_recommendations("Search for cheaper carriers (IndiGo, GoAir, SpiceJet)"))
        # Day 1 arrival at 22:25 conflicts with 18:00 sunset at Calangute
        conflicts = validate_arrival_schedule_conflict("22:25", [("Sunset at Calangute", "18:00")])
        self.assertEqual(len(conflicts), 1)
        # Unverified market operating day flagged
        self.assertEqual(len(validate_market_verification("Afternoon: Anjuna Flea Market")), 1)

    def test_case1_flight_price_per_segment_vs_round_trip(self):
        constraints = normalize_constraints_data(
            "Plan a Goa trip for 6 friends under 150000 INR",
            {"departure_date": "2026-12-25", "return_date": "2026-12-30"},
        )
        per_segment = validate_budget(
            calculate_budget(
                {
                    "flight_trip_type": "outbound_plus_return",
                    "outbound_flight_per_person": 17800,
                    "return_flight_per_person": 17800,
                    "hotel_per_room_per_night": 2200,
                    "rooms_needed": 3,
                    "food_per_person_per_day": 500,
                    "local_transport_per_day": 1000,
                    "currency": "INR",
                },
                constraints,
            ),
            constraints,
        )
        round_trip = validate_budget(
            calculate_budget(
                {
                    "flight_trip_type": "round_trip",
                    "flight_per_person": 17800,
                    "hotel_per_room_per_night": 2200,
                    "rooms_needed": 3,
                    "food_per_person_per_day": 500,
                    "local_transport_per_day": 1000,
                    "currency": "INR",
                },
                constraints,
            ),
            constraints,
        )
        self.assertEqual(per_segment["flight_total"], "213600")
        self.assertEqual(round_trip["flight_total"], "106800")

    def test_case2_hotel_price_per_room_vs_per_property(self):
        constraints = normalize_constraints_data(
            "Plan a Goa trip for 6 friends under 150000 INR",
            {"departure_date": "2026-12-25", "return_date": "2026-12-30"},
        )
        per_room = calculate_budget(
            {
                "flight_trip_type": "round_trip",
                "flight_per_person": 10000,
                "hotel_per_room_per_night": 2200,
                "rooms_needed": 3,
                "accommodation_pricing_basis": "per_room_per_night",
                "food_per_person_per_day": 500,
                "local_transport_per_day": 1000,
                "currency": "INR",
            },
            constraints,
        )
        per_property = calculate_budget(
            {
                "flight_trip_type": "round_trip",
                "flight_per_person": 10000,
                "hotel_per_room_per_night": 2200,
                "accommodation_pricing_basis": "total_property_per_night",
                "food_per_person_per_day": 500,
                "local_transport_per_day": 1000,
                "currency": "INR",
            },
            constraints,
        )
        self.assertEqual(per_room["hotel_total"], "33000")
        self.assertEqual(per_property["hotel_total"], "11000")

    def test_case3_multiple_properties_vs_one_property(self):
        constraints = normalize_constraints_data(
            "Plan a Goa trip for 6 friends under 150000 INR",
            {"departure_date": "2026-12-25", "return_date": "2026-12-30"},
        )
        three_units = calculate_budget(
            {
                "flight_trip_type": "round_trip",
                "flight_per_person": 10000,
                "hotel_per_room_per_night": 2200,
                "rooms_needed": 3,
                "accommodation_pricing_basis": "per_room_per_night",
                "food_per_person_per_day": 500,
                "local_transport_per_day": 1000,
                "currency": "INR",
            },
            constraints,
        )
        one_unit = calculate_budget(
            {
                "flight_trip_type": "round_trip",
                "flight_per_person": 10000,
                "hotel_per_room_per_night": 2200,
                "rooms_needed": 1,
                "accommodation_pricing_basis": "per_room_per_night",
                "food_per_person_per_day": 500,
                "local_transport_per_day": 1000,
                "currency": "INR",
            },
            constraints,
        )
        self.assertEqual(three_units["hotel_total"], "33000")
        self.assertEqual(one_unit["hotel_total"], "11000")

    def test_case4_missing_expenses_vs_zero_expenses(self):
        constraints = normalize_constraints_data(
            "Plan a Goa trip for 6 friends under 150000 INR",
            {"departure_date": "2026-12-25", "return_date": "2026-12-30"},
        )
        missing_exp = validate_budget(
            calculate_budget(
                {
                    "flight_trip_type": "round_trip",
                    "flight_per_person": 10000,
                    "hotel_per_room_per_night": 2000,
                    "rooms_needed": 2,
                    "food_per_person_per_day": None,
                    "local_transport_per_day": None,
                    "currency": "INR",
                },
                constraints,
            ),
            constraints,
        )
        zero_food_trans = validate_budget(
            calculate_budget(
                {
                    "flight_trip_type": "round_trip",
                    "flight_per_person": 10000,
                    "hotel_per_room_per_night": 2000,
                    "rooms_needed": 2,
                    "food_per_person_per_day": 0,
                    "local_transport_per_day": 0,
                    "activities_total": 0,
                    "currency": "INR",
                },
                constraints,
            ),
            constraints,
        )
        self.assertEqual(missing_exp["budget_status"], "INCOMPLETE")
        self.assertEqual(zero_food_trans["budget_status"], "INCOMPLETE")
        self.assertEqual(zero_food_trans["activities_total"], "0")

    def test_case5_final_budget_differs_from_sum_of_line_items(self):
        corrupted_summary = {
            "flight_total": "106800",
            "hotel_total": "33000",
            "food_total": "18000",
            "transport_total": "6000",
            "activities_total": "0",
            "grand_total": "187800",  # Sum is actually 163800
        }
        issues = validate_budget_line_items_sum(corrupted_summary)
        self.assertEqual(len(issues), 1)
        self.assertIn("163800", issues[0])

    def test_llm_contradicting_over_budget_fails_consistency_check(self):
        summary = {
            "budget_status": "OVER_BUDGET",
            "grand_total": "164500",
            "currency": "INR",
        }
        issues = validate_final_response_consistency(
            "This plan stays comfortably under budget at ₹140,000.",
            summary,
        )
        self.assertEqual(len(issues), 2)


if __name__ == "__main__":
    unittest.main()
