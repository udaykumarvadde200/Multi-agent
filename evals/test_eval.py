import json, os, pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from runner import OFFLINE, load, run
from metrics import Checks, judge_metrics

CASES = load()
OUTPUT_KEY = {"flight": "flight_results", "itinerary": "itinerary", "final": "final_response"}
LIVE = os.getenv("EVAL_LIVE") == "1"
JUDGE = os.getenv("EVAL_JUDGE") == "1"

@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(case):
    if case["component"] not in OFFLINE and not LIVE:
        pytest.skip("needs a real model: set EVAL_LIVE=1 and GROQ_API_KEY")
    out, calls = run(case)
    key = OUTPUT_KEY.get(case["component"])
    actual = str(out.get(key)) if key else json.dumps(out, default=str, ensure_ascii=False)
    context = [json.dumps({k: case[k] for k in ("constraints", "summary", "results", "fixtures", "feedback") if k in case})]
    tc = LLMTestCase(input=case["input"], actual_output=actual, context=context, retrieval_context=context)
    metrics = [Checks(case["checks"], out, calls)] + (judge_metrics(case) if JUDGE else [])
    assert_test(tc, metrics, run_async=False)
