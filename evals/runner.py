import json, os, re, sys, uuid, contextlib
from datetime import date, timedelta
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("GROQ_API_KEY", "dummy-for-offline-tests")

import backend, budget_engine, custom_weather_mcp_server as weather_server
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

OFFLINE = {"normalizer", "budget_engine", "hotel", "weather", "forecast_tool", "flow"}

def resolve(obj):
    today = date.today()
    s = json.dumps(obj, ensure_ascii=False)
    s = re.sub(r"\{\{today\+(-?\d+)\}\}", lambda m: str(today + timedelta(int(m[1]))), s)
    s = s.replace("{{next_friday}}", str(today + timedelta((4 - today.weekday()) % 7 or 7)))
    return json.loads(s)

def load():
    return [{**c, "component": p.stem} for p in sorted((Path(__file__).parent / "goldens").glob("*.json"))
            for c in resolve(json.loads(p.read_text(encoding="utf-8")))]

@contextlib.contextmanager
def patched(obj, **values):
    old = {k: getattr(obj, k) for k in values}
    for k, v in values.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)

def fakes(fx, calls):
    """Replace every external tool so only the agent under test varies."""
    def tool(name, value, err=None):
        async def f(*a, **k):
            calls.append(name)
            if fx.get(err):
                raise RuntimeError("simulated outage")
            return value
        return f
    def sync(value):
        return lambda **k: value
    return dict(
        tavily_mcp_search=tool("tavily", fx.get("tavily", "No results."), "tavily_error"),
        weather_mcp_search=tool("weather", "31C, sunny", "weather_error"),
        forecast_mcp_search=tool("forecast", "31C, sunny", "weather_error"),
        aviation_mcp_call=tool("aviation", "[]", "aviation_error"),
        search_live_flight_prices=sync(fx.get("flights", {"available": False, "flights": []})),
        search_live_hotel_prices=sync(fx.get("hotels", {"available": False, "hotels": []})),
    )

class ScriptedLLM:
    """Offline stand-in used to test graph wiring, not model quality."""
    def invoke(self, messages):
        s = messages[0].content
        if "guardrail" in s:
            return AIMessage(content='{"allowed": true}')
        if "route work" in s:
            return AIMessage(content=json.dumps({"selected_agents": ["budget_agent", "itinerary_agent"]}))
        if "unit costs" in s:
            return AIMessage(content="{}")
        return AIMessage(content="draft")

def run_flow(case):
    graph = backend.graph.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}
    runs = []
    with patched(backend, llm=ScriptedLLM()):
        def drive(x):
            paused = False
            for update in graph.stream(x, cfg, stream_mode="updates"):
                runs.extend(update)
                paused = paused or "__interrupt__" in update
            return paused
        paused = drive({"user_query": case["input"], "messages": [], "llm_calls": 0})
        if "resume" in case:
            paused = drive(Command(resume=case["resume"]))
    return {"paused": paused, "budget_runs": runs.count("budget_agent")}

def run(case):
    """Returns (output dict, list of tool names called)."""
    comp, q, calls = case["component"], case["input"], []
    cons = case.get("constraints", {})
    state = {"user_query": q, "normalized_constraints": cons, "trip_constraints": cons,
             "budget_summary": case.get("summary", {}), "approved": case.get("approved"),
             "human_feedback": case.get("feedback", ""), **case.get("results", {})}
    if comp == "normalizer":
        return budget_engine.normalize_constraints_data(q, case["raw"]), calls
    if comp == "budget_engine":
        c = case["constraints"]
        return budget_engine.validate_budget(budget_engine.calculate_budget(case["cost"], c), c), calls
    if comp == "flow":
        return run_flow(case), calls
    if comp == "forecast_tool":
        # OpenWeather returns 40 three-hour slots covering 5 days
        data = {"list": [{"dt_txt": f"day-{i // 8 + 1} slot-{i % 8}", "main": {"temp": 30}, "weather": [{"description": "clear"}]} for i in range(40)]}
        with patched(weather_server, _request_json=lambda *a: data, _get_api_key=lambda: "x"):
            return {"last_datetime": weather_server.get_forecast(q)["forecast"][-1]["datetime"]}, calls
    if comp == "extractor":
        return {"destination": backend.extract_destination(q).rstrip(".")}, calls
    with patched(backend, **fakes(case.get("fixtures", {}), calls)):
        if comp in {"guardrail", "supervisor"}:
            return backend.supervisor_agent({"user_query": q}), calls
        if comp == "budget_agent":
            captured = {}
            original = backend.calculate_budget
            def spy(costs, c):
                captured.update(costs)
                return original(costs, c)
            with patched(backend, calculate_budget=spy):
                out = backend.budget_agent(state)
            return {**out, "cost_inputs": captured}, calls
        node = {"flight": backend.flight_agent, "hotel": backend.hotel_agent, "weather": backend.weather_agent,
                "itinerary": backend.itinerary_agent, "final": backend.final_agent}[comp]
        return node(state), calls
