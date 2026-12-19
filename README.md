# Multi-Agent-System-using-LangGraph-MCP-Supervisor-Guardrails-HITL

A demo multi-agent system that uses LangGraph and MCP to implement a travel-planning assistant with a Supervisor, input Guardrails, and Human-In-The-Loop (HITL) approval flows. The project includes a FastAPI frontend, example MCP server, and client helpers to demonstrate how agents, supervisors, and guardrails can be composed into a safe, reviewable planning pipeline.

Key ideas:
- Multi-agent coordination using LangGraph and MCP
- Supervisor agent to manage complex workflows
- Input guardrails to validate user requests
- Human-in-the-loop approval for generated plans

Contents
- `app.py`: FastAPI web frontend, Supabase JWT auth (`ES256`/`HS256`), rate limiting, and API endpoints
- `src/graph.py`: LangGraph `StateGraph` assembly, routing edges, and FastAPI runner entrypoints
- `src/agents/`: one dedicated module per agent (`supervisor_agent.py`, `normalize_constraints.py`, `flight_agent.py`, `hotel_agent.py`, `weather_agent.py`, `budget_agent.py`, `itinerary_agent.py`, `hitl_agent.py`, `final_agent.py`)
- `src/state.py`, `src/llm.py`, `src/database.py`: shared `TravelState`, Groq LLM helpers, and `PostgresSaver` lifecycle
- `src/backend.py`: backwards-compatible facade re-exporting all backend symbols
- `src/budget_engine.py`: deterministic constraint normalizer, `Decimal` budget calculator, and consistency validators
- `src/travel_apis.py`: separated REST/SDK clients and parsers (Parallel Flights, SerpApi Hotels, Aviationstack schedules, OpenWeather, Tavily)
- `src/mcp_client.py`: MCP client helpers (Tavily, AviationStack, OpenWeather) and live search helpers
- `src/custom_weather_mcp_server.py`: custom `FastMCP` stdio server for OpenWeather checks
- `templates/`, `static/`: frontend UI assets (HTML, JS, CSS with `DOMPurify` + Supabase login)
- `tests/`: deterministic `unittest` regression suite
- `docs/`: architecture diagrams and API integration notes
- `exports/`: generated project zip archives

## Architecture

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
	guardrail_blocked(guardrail_blocked)
	flight_agent(flight_agent)
	hotel_agent(hotel_agent)
	weather_agent(weather_agent)
	specialist_join(specialist_join)
	select_flight(select_flight)
	select_hotel(select_hotel)
	budget_agent(budget_agent)
	itinerary_agent(itinerary_agent)
	human_approval(human_approval)
	final_agent(final_agent)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	budget_agent --> itinerary_agent;
	flight_agent --> specialist_join;
	hotel_agent --> specialist_join;
	human_approval -.-> final_agent;
	human_approval -.-> itinerary_agent;
	itinerary_agent --> human_approval;
	normalize_constraints -.-> budget_agent;
	normalize_constraints -.-> flight_agent;
	normalize_constraints -.-> guardrail_blocked;
	normalize_constraints -.-> hotel_agent;
	normalize_constraints -.-> itinerary_agent;
	normalize_constraints -.-> weather_agent;
	reselect_cheapest --> select_flight;
	select_flight --> select_hotel;
	select_hotel -.-> budget_agent;
	select_hotel -.-> itinerary_agent;
	specialist_join --> select_flight;
	supervisor -.-> guardrail_blocked;
	supervisor -.-> normalize_constraints;
	weather_agent --> specialist_join;
	final_agent --> __end__;
	guardrail_blocked --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### Key Architectural Layers
1. **API & Auth (`app.py`):** Verifies Supabase JWTs (`ES256` via JWKS or `HS256`), scopes `thread_id` per user, and runs graph invocations in worker threads (`asyncio.to_thread`).
2. **Guardrail & Deterministic Normalization (`src/backend.py`, `src/budget_engine.py`):** `supervisor_agent` filters non-travel/unsafe queries and selects needed specialists; `normalize_constraints` computes `nights`, `calendar_days`, `travelers_count`, and `budget_amount` in Python.
3. **Parallel Specialists & MCP Tools (`src/backend.py`, `src/mcp_client.py`, `src/travel_apis.py`):** `flight_agent`, `hotel_agent`, and `weather_agent` execute concurrently using Parallel Flights, SerpApi Google Hotels, Tavily, AviationStack schedules (`uvx` / REST), and OpenWeather (`src/custom_weather_mcp_server.py`).
4. **Multi-Step HITL & Deterministic Budget (`src/backend.py`, `src/budget_engine.py`):** Users pick live flights (`select_flight`) and hotel room-sharing (`select_hotel`), `budget_agent` computes totals with `Decimal` (`WITHIN_BUDGET` / `OVER_BUDGET` / `INCOMPLETE`), and `human_approval` pauses before `final_agent` generates the final plan.

### Request Flow

```mermaid
sequenceDiagram
    participant U as User (Browser)
    participant S as Supabase Auth
    participant A as FastAPI (app.py)
    participant G as LangGraph + Specialists
    participant P as PostgreSQL (PostgresSaver)

    U->>S: Sign in (Email / Password)
    S-->>U: Access JWT (ES256)

    U->>A: POST /api/travel (Bearer JWT + prompt)
    A->>A: Verify JWT (JWKS) & scope thread_id
    A->>G: run_travel_agent() via asyncio.to_thread
    G->>G: supervisor_agent -> normalize_constraints
    G->>G: Parallel: flight_agent + hotel_agent + weather_agent
    G->>P: Save checkpoint & interrupt (select_flight)
    G-->>U: Return live flight options

    U->>A: POST /api/travel/select (flight choice_id)
    A->>G: resume_travel_selection()
    G->>P: Save checkpoint & interrupt (select_hotel)
    G-->>U: Return hotel + room-sharing options

    U->>A: POST /api/travel/select (hotel choice_id)
    A->>G: resume_travel_selection()
    G->>G: budget_agent (Decimal) -> itinerary_agent
    G->>P: Save checkpoint & interrupt (human_approval)
    G-->>U: Return draft itinerary + budget status

    U->>A: POST /api/travel/approve (approved / feedback)
    A->>G: resume_travel_agent()
    G->>G: final_agent + consistency check
    G->>P: Save final checkpoint
    G-->>U: Return final travel plan
```

Features
- Interactive web UI for sending travel planning prompts
- Endpoint for drafting travel plans and separate approval endpoint
- Example MCP server demonstrating domain adapters (weather, checkpoints)

Prerequisites
- Python 3.10+ (recommended)
- Git (to clone the repo)
- A virtual environment tool (venv) or similar

Quick start (Windows)

1. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1    # PowerShell
```

2. Install dependencies

```powershell
pip install -r requirements.txt
```

3. Run the FastAPI app (development)

```powershell
# option A (run module)
python app.py

# option B (uvicorn)
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

4. Open the web UI

Visit http://127.0.0.1:8000 in your browser to use the TripMate frontend.

### Running the MCP server (example)
- The repository includes `src/custom_weather_mcp_server.py` as an example MCP server. Run it in a separate terminal if you want to experiment with custom adapters used by the demo.

```powershell
# start example MCP server (if needed)
python src/custom_weather_mcp_server.py
```

API Endpoints
- `POST /api/travel` — create or resume a travel planning thread. JSON: `{ "message": "<user prompt>", "thread_id": "optional-thread-id" }`
- `POST /api/travel/approve` — approve or request revisions for a draft. JSON: `{ "thread_id": "<id>", "approved": true|false, "feedback": "optional" }`
- `GET /health` — basic health check and features list

Configuration & environment
- Secrets and API keys are not included in the repo. Use environment variables or a `.env` file for any required keys consumed by `langgraph`, `langchain`, or other adapters.

Development notes
- The project keeps synchronous convenience wrappers in `backend.py` while running an async FastAPI server — `nest_asyncio` is applied in `app.py` to allow the sync helpers to call async MCP helpers.
- Tests are not included; to experiment, interact with the web UI or call the API endpoints directly.

Contributing
- Contributions are welcome. Please open issues or pull requests for bug fixes, documentation improvements, or new adapter examples.

License
- This repository follows the license in the `LICENSE` file.

Acknowledgements
- Built as a demonstration of LangGraph + MCP patterns with supervisor and guardrail concepts.

Contact
- For questions or suggestions, open an issue or contact the repository owner.
