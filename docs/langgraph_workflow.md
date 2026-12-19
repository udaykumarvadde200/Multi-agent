# TripMate AI — 10-Agent Parallel LangGraph Workflow

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	normalize_constraints(normalize_constraints)
	clarify_details(clarify_details)
	guardrail_blocked(guardrail_blocked)
	flight_agent(flight_agent)
	hotel_agent(hotel_agent)
	destination_agent(destination_agent)
	weather_agent(weather_agent)
	specialist_join(specialist_join)
	route_agent(route_agent)
	transport_agent(transport_agent)
	price_research_agent(price_research_agent)
	budget_agent(budget_agent)
	itinerary_agent(itinerary_agent)
	critic_agent(critic_agent)
	select_flight(select_flight)
	select_attractions(select_attractions)
	select_hotel(select_hotel)
	human_approval(human_approval)
	final_agent(final_agent)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	budget_agent --> itinerary_agent;
	clarify_details --> normalize_constraints;
	critic_agent -.-> budget_agent;
	critic_agent -.-> destination_agent;
	critic_agent -.-> flight_agent;
	critic_agent -.-> hotel_agent;
	critic_agent -.-> human_approval;
	critic_agent -.-> itinerary_agent;
	critic_agent -.-> route_agent;
	critic_agent -.-> transport_agent;
	destination_agent --> specialist_join;
	flight_agent --> specialist_join;
	hotel_agent --> specialist_join;
	human_approval -.-> final_agent;
	human_approval -.-> itinerary_agent;
	human_approval -.-> select_attractions;
	human_approval -.-> select_flight;
	human_approval -.-> select_hotel;
	itinerary_agent --> critic_agent;
	normalize_constraints -.-> budget_agent;
	normalize_constraints -.-> clarify_details;
	normalize_constraints -.-> destination_agent;
	normalize_constraints -.-> flight_agent;
	normalize_constraints -.-> guardrail_blocked;
	normalize_constraints -.-> hotel_agent;
	normalize_constraints -.-> itinerary_agent;
	normalize_constraints -.-> weather_agent;
	price_research_agent --> budget_agent;
	route_agent --> transport_agent;
	select_attractions --> route_agent;
	select_flight -.-> budget_agent;
	select_flight -.-> itinerary_agent;
	select_hotel -.-> route_agent;
	specialist_join -.-> budget_agent;
	specialist_join -.-> itinerary_agent;
	specialist_join -.-> route_agent;
	supervisor -.-> guardrail_blocked;
	supervisor -.-> normalize_constraints;
	transport_agent -.-> budget_agent;
	transport_agent -.-> itinerary_agent;
	transport_agent -.-> price_research_agent;
	weather_agent --> specialist_join;
	final_agent --> __end__;
	guardrail_blocked --> __end__;
	select_hotel -.-> select_hotel;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
