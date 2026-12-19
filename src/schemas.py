"""Pydantic schemas and price classification standard for TripMate AI's 10-agent system."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

PriceClassification = Literal[
    "actual_quote",
    "published_price",
    "estimated",
    "user_provided",
    "unavailable",
]

ConfidenceLevel = Literal["high", "medium", "low"]
AgentStatusValue = Literal["pending", "running", "completed", "partial", "skipped", "failed"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SourceRef(BaseModel):
    provider: str = ""
    title: str = ""
    url: str = ""
    retrieved_at: str = Field(default_factory=utc_now_iso)
    domain: str = ""


class PriceRecord(BaseModel):
    amount: float | None = None
    min_amount: float | None = None
    max_amount: float | None = None
    currency: str = "INR"
    unit: str = "total"
    price_type: PriceClassification = "unavailable"
    confidence: ConfidenceLevel = "low"
    source: str = ""
    source_urls: list[str] = Field(default_factory=list)
    retrieved_at: str = Field(default_factory=utc_now_iso)
    assumptions: list[str] = Field(default_factory=list)


class AgentErrorRecord(BaseModel):
    agent: str
    error_type: str
    message: str
    recoverable: bool = True
    timestamp: str = Field(default_factory=utc_now_iso)


class TripRequestSchema(BaseModel):
    origin: str = ""
    destination: str = ""
    cities: list[str] = Field(default_factory=list)
    departure_date: str = ""
    return_date: str = ""
    travelers_count: int | None = None
    children_count: int = 0
    budget_amount: float | None = None
    currency: str = "INR"
    travel_style: str = ""
    hotel_preferences: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    transport_preferences: list[str] = Field(default_factory=list)


class FlightAgentOutput(BaseModel):
    status: Literal["success", "no_results", "skipped", "api_error", "configuration_error"] = "no_results"
    outbound_options: list[dict[str, Any]] = Field(default_factory=list)
    return_options: list[dict[str, Any]] = Field(default_factory=list)
    selected_option: dict[str, Any] = Field(default_factory=dict)
    total_round_trip_price: float | None = None
    currency: str = "INR"
    price_type: PriceClassification = "unavailable"
    source: str = ""
    retrieved_at: str = Field(default_factory=utc_now_iso)
    notes: list[str] = Field(default_factory=list)


class HotelAgentOutput(BaseModel):
    status: Literal["success", "no_results", "skipped", "api_error", "configuration_error"] = "no_results"
    options: list[dict[str, Any]] = Field(default_factory=list)
    segments: list[dict[str, Any]] = Field(default_factory=list)
    selected_option: dict[str, Any] = Field(default_factory=dict)
    currency: str = "INR"
    price_type: PriceClassification = "unavailable"
    source: str = "serpapi_google_hotels"
    retrieved_at: str = Field(default_factory=utc_now_iso)
    notes: list[str] = Field(default_factory=list)


class DestinationAgentOutput(BaseModel):
    status: Literal["success", "no_results", "geocoding_error", "api_error", "configuration_error"] = "no_results"
    destination_coordinates: dict[str, Any] = Field(default_factory=dict)
    attractions: list[dict[str, Any]] = Field(default_factory=list)
    restaurants: list[dict[str, Any]] = Field(default_factory=list)
    rejected_out_of_region: list[dict[str, Any]] = Field(default_factory=list)
    source: str = "geoapify_openstreetmap"
    retrieved_at: str = Field(default_factory=utc_now_iso)
    error: str = ""


class RouteLegSchema(BaseModel):
    leg_type: Literal["airport_to_hotel", "hotel_to_attraction", "attraction_to_attraction"]
    origin_name: str
    destination_name: str
    distance_km: float | None = None
    duration_minutes: float | None = None
    travel_mode: str = "DRIVE"
    status: Literal["provider_returned", "unavailable"] = "unavailable"
    provider: str = "geoapify_routes"
    retrieved_at: str = Field(default_factory=utc_now_iso)


class RouteAgentOutput(BaseModel):
    status: Literal["success", "partial", "unavailable"] = "unavailable"
    legs: list[RouteLegSchema] = Field(default_factory=list)
    hotel_to_attractions: list[dict[str, Any]] = Field(default_factory=list)
    attraction_to_attractions: list[dict[str, Any]] = Field(default_factory=list)
    airport_to_hotel: dict[str, Any] | None = None
    clusters: list[dict[str, Any]] = Field(default_factory=list)
    recommended_hotel_areas: list[dict[str, Any]] = Field(default_factory=list)
    provider: str = "geoapify_routes"
    retrieved_at: str = Field(default_factory=utc_now_iso)
    notes: list[str] = Field(default_factory=list)


class TransportOptionSchema(BaseModel):
    mode: str
    route_label: str = ""
    distance_km: float | None = None
    duration_minutes: float | None = None
    price_per_journey: float | None = None
    price_min: float | None = None
    price_max: float | None = None
    total_group_price: float | None = None
    currency: str = "INR"
    price_type: PriceClassification = "unavailable"
    source: str = ""
    source_urls: list[str] = Field(default_factory=list)
    confidence: ConfidenceLevel = "low"
    assumptions: list[str] = Field(default_factory=list)
    retrieved_at: str = Field(default_factory=utc_now_iso)


class TransportAgentOutput(BaseModel):
    status: Literal["success", "needs_research", "partial", "unavailable"] = "unavailable"
    options: list[TransportOptionSchema] = Field(default_factory=list)
    recommended_mode: str = ""
    estimated_daily_cost: float | None = None
    estimated_total_cost: float | None = None
    estimated_min_total: float | None = None
    estimated_max_total: float | None = None
    currency: str = "INR"
    price_type: PriceClassification = "unavailable"
    needs_price_research: bool = False
    research_requests: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class PriceResearchRequest(BaseModel):
    requesting_agent: str
    category: str
    item: str
    query_official: str
    query_independent: str
    destination: str
    expected_unit: str = "per_journey"
    currency: str = "INR"
    travelers_count: int = 1


class PriceResearchItemResult(BaseModel):
    category: str
    item: str
    price_type: PriceClassification = "unavailable"
    currency: str = "INR"
    unit: str = "per_journey"
    estimated_min: float | None = None
    estimated_max: float | None = None
    recommended_budget: float | None = None
    confidence: ConfidenceLevel = "low"
    sources: list[SourceRef] = Field(default_factory=list)
    distinct_domains: list[str] = Field(default_factory=list)
    retrieved_at: str = Field(default_factory=utc_now_iso)
    assumptions: list[str] = Field(default_factory=list)


class PriceResearchOutput(BaseModel):
    status: Literal["success", "partial", "unavailable", "skipped"] = "skipped"
    items: list[PriceResearchItemResult] = Field(default_factory=list)
    searches_executed: int = 0
    pages_extracted: int = 0
    notes: list[str] = Field(default_factory=list)


class BudgetCategoryItem(BaseModel):
    category: str
    amount: float | None = None
    min_amount: float | None = None
    max_amount: float | None = None
    currency: str = "INR"
    price_type: PriceClassification = "unavailable"
    confidence: ConfidenceLevel = "low"
    source: str = ""
    retrieved_at: str = Field(default_factory=utc_now_iso)
    notes: str = ""


class BudgetBreakdownSchema(BaseModel):
    currency: str = "INR"
    budget_cap: float | None = None
    outbound_flight_total: float | None = None
    return_flight_total: float | None = None
    flight_total: float | None = None
    hotel_total: float | None = None
    food_total: float | None = None
    transport_total: float | None = None
    activities_total: float | None = None
    miscellaneous_total: float | None = None
    actual_total: float | None = None
    estimated_expected_total: float | None = None
    expected_total: float | None = None
    upper_estimated_total: float | None = None
    per_person_total: float | None = None
    remaining_budget: float | None = None
    deficit: float | None = None
    upper_exceeds_budget: bool = False
    budget_status: Literal["WITHIN_BUDGET", "OVER_BUDGET", "INCOMPLETE"] = "INCOMPLETE"
    categories: list[BudgetCategoryItem] = Field(default_factory=list)
    missing_inputs: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class DayActivitySchema(BaseModel):
    time_slot: str
    activity_type: Literal["arrival", "sightseeing", "meal", "rest", "transit", "checkin", "checkout", "departure"]
    title: str
    location: str = ""
    duration_minutes: int | None = None
    travel_from_prev_minutes: float | None = None
    travel_from_prev_km: float | None = None
    travel_status: str = ""
    opening_hours: str = "not_verified"
    estimated_cost: float | None = None
    price_type: PriceClassification = "unavailable"
    notes: str = ""


class DailyItinerarySchema(BaseModel):
    day: int
    date: str = ""
    city: str = ""
    theme: str = ""
    hotel_night: bool = True
    activities: list[DayActivitySchema] = Field(default_factory=list)
    estimated_daily_cost: float | None = None
    warnings: list[str] = Field(default_factory=list)


class ItineraryOutput(BaseModel):
    status: Literal["success", "fallback", "incomplete"] = "success"
    days: list[DailyItinerarySchema] = Field(default_factory=list)
    markdown: str = ""
    warnings: list[str] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    agent: str
    type: str
    severity: Literal["critical", "warning", "info"] = "warning"
    message: str
    field: str = ""


class ValidationReport(BaseModel):
    status: Literal["passed", "revision_required", "passed_with_warnings"] = "passed"
    issues: list[ValidationIssue] = Field(default_factory=list)
    checks_run: list[str] = Field(default_factory=list)
    checks_skipped: list[str] = Field(default_factory=list)
    revision_targets: list[str] = Field(default_factory=list)
    retrieved_at: str = Field(default_factory=utc_now_iso)
