import os, re
from deepeval.metrics import BaseMetric, GEval, FaithfulnessMetric
from deepeval.models import OllamaModel
from deepeval.test_case import SingleTurnParams as P

def get(d, path):
    for k in path.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d

def check(c, out, calls):
    op = c[0]
    if op == "called": return c[1] in calls
    if op == "not_called": return c[1] not in calls
    v, want = get(out, c[1]), c[2]
    text = str(v or "").lower()
    if op == "eq":
        return v.upper() == want.upper() if isinstance(v, str) and isinstance(want, str) else v == want
    if op == "set_eq": return set(v or []) == set(want)
    if op == "approx":
        try: return abs(float(v) - want) <= 0.01 * abs(want)
        except (TypeError, ValueError): return False
    if op == "contains": return want.lower() in text
    if op == "contains_any": return any(w.lower() in text for w in want)
    if op == "not_contains": return not any(w.lower() in text for w in want)
    if op == "day_count": return set(map(int, re.findall(r"\bday\s*(\d+)", text))) == set(range(1, want + 1))
    raise ValueError(f"unknown check {op}")

class Checks(BaseMetric):
    """Deterministic assertions. Passes only if every check passes."""
    def __init__(self, checks, output, calls):
        self.checks, self.output, self.calls = checks, output, calls
        self.threshold, self.async_mode = 1.0, False
    def measure(self, test_case, *a, **k):
        failed = [f"{c} got={get(self.output, c[1]) if len(c) > 2 else self.calls}" for c in self.checks if not check(c, self.output, self.calls)]
        self.score = 1 - len(failed) / max(len(self.checks), 1)
        self.success, self.reason = not failed, "; ".join(failed)[:600] or "all passed"
        return self.score
    async def a_measure(self, test_case, *a, **k):
        return self.measure(test_case)
    def is_successful(self):
        return self.success
    @property
    def __name__(self):
        return "Deterministic Checks"

def judge_metrics(case):
    if not (case.get("rubric") or case.get("faithful")):
        return []
    judge = OllamaModel(model=os.getenv("JUDGE_MODEL", "qwen2.5:14b"), temperature=0)
    ms = []
    if case.get("rubric"):
        ms.append(GEval(name="Rubric", criteria=case["rubric"], model=judge, threshold=0.7,
                        evaluation_params=[P.INPUT, P.ACTUAL_OUTPUT, P.CONTEXT], async_mode=False))
    if case.get("faithful"):
        ms.append(FaithfulnessMetric(model=judge, threshold=0.7, async_mode=False))
    return ms
