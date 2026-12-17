# Multi-Agent-System-using-LangGraph-MCP-Supervisor-Guardrails-HITL

A demo multi-agent system that uses LangGraph and MCP to implement a travel-planning assistant with a Supervisor, input Guardrails, and Human-In-The-Loop (HITL) approval flows. The project includes a FastAPI frontend, example MCP server, and client helpers to demonstrate how agents, supervisors, and guardrails can be composed into a safe, reviewable planning pipeline.

Key ideas:
- Multi-agent coordination using LangGraph and MCP
- Supervisor agent to manage complex workflows
- Input guardrails to validate user requests
- Human-in-the-loop approval for generated plans

Contents
- `app.py`: FastAPI web frontend, Supabase JWT auth (`ES256`/`HS256`), and API endpoints
- `backend.py`: LangGraph orchestration (`StateGraph`, supervisor, parallel specialists, HITL, `PostgresSaver`)
- `budget_engine.py`: deterministic constraint normalizer, `Decimal` budget calculator, and consistency validators
- `mcp_client.py`: MCP client helpers (Tavily, AviationStack, OpenWeather) and SerpApi live flight/hotel lookups
- `custom_weather_mcp_server.py`: custom `FastMCP` stdio server for OpenWeather checks
- `templates/`, `static/`: frontend UI assets (HTML, JS, CSS with `DOMPurify` + Supabase login)
- `tests/`: deterministic `unittest` regression suite for `budget_engine.py`
- `evals/`: DeepEval golden evaluation suite and automatic result logs

## Architecture

```mermaid
flowchart TD
    UI["Web UI (HTML/JS + Supabase Auth)"] -->|"Bearer JWT + Request"| API["FastAPI (app.py)"]
    API -->|"asyncio.to_thread"| SUP["supervisor_agent (Input Guardrail + Router)"]

    SUP -->|"Blocked"| BLK["guardrail_blocked"] --> END1["END"]
    SUP -->|"Allowed"| NORM["normalize_constraints (Dates, Nights, Travelers, Budget)"]

    NORM -->|"Parallel Fan-Out"| FLT["flight_agent (SerpApi Flights + AviationStack MCP)"]
    NORM -->|"Parallel Fan-Out"| HTL["hotel_agent (SerpApi Hotels / Tavily MCP)"]
    NORM -->|"Parallel Fan-Out"| WTH["weather_agent (OpenWeather <=5d / Tavily >5d)"]

    FLT --> JOIN["specialist_join"]
    HTL --> JOIN
    WTH --> JOIN

    JOIN --> SFLT["select_flight (HITL interrupt)"]
    SFLT --> SHTL["select_hotel (HITL interrupt + Room Sharing)"]
    SHTL --> BDG["budget_agent (LLM Unit Costs + Python Decimal Engine)"]
    BDG --> ITN["itinerary_agent (Draft Plan)"]
    ITN --> HITL["human_approval (HITL interrupt)"]
    HITL --> FIN["final_agent (Polished Plan + Consistency Check)"]
    FIN --> END2["END"]

    PG[("PostgreSQL (PostgresSaver Checkpoints)")] --- API
```

### Key Architectural Layers
1. **API & Auth (`app.py`):** Verifies Supabase JWTs (`ES256` via JWKS or `HS256`), scopes `thread_id` per user, and runs graph invocations in worker threads (`asyncio.to_thread`).
2. **Guardrail & Deterministic Normalization (`backend.py`, `budget_engine.py`):** `supervisor_agent` filters non-travel/unsafe queries and selects needed specialists; `normalize_constraints` computes `nights`, `calendar_days`, `travelers_count`, and `budget_amount` in Python.
3. **Parallel Specialists & MCP Tools (`backend.py`, `mcp_client.py`):** `flight_agent`, `hotel_agent`, and `weather_agent` execute concurrently using SerpApi (live INR/USD fares & hotels), Tavily MCP, AviationStack MCP (`uvx`), and OpenWeather MCP (`custom_weather_mcp_server.py`).
4. **Multi-Step HITL & Deterministic Budget (`backend.py`, `budget_engine.py`):** Users pick live flights (`select_flight`) and hotel room-sharing (`select_hotel`), `budget_agent` computes totals with `Decimal` (`WITHIN_BUDGET` / `OVER_BUDGET` / `INCOMPLETE`), and `human_approval` pauses before `final_agent` generates the final plan.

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

Running the MCP server (example)
- The repository includes `custom_weather_mcp_server.py` as an example MCP server. Run it in a separate terminal if you want to experiment with custom adapters used by the demo.

```powershell
# start example MCP server (if needed)
python custom_weather_mcp_server.py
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
