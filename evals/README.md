# TripMate golden evals (DeepEval)

Copy this `evals/` folder into the repo root, then:

    pip install -r requirements.txt deepeval pytest ollama
    deepeval test run evals/test_eval.py            # offline tier, no keys needed

Live tier (real Groq model, tools mocked). PowerShell:

    $env:GROQ_API_KEY="..."; $env:EVAL_LIVE="1"
    deepeval test run evals/test_eval.py

Add the judge (local Ollama, `ollama pull qwen2.5:14b`):

    $env:EVAL_JUDGE="1"

Run one component: add `-k supervisor`.

- Edit cases in `build_goldens.py`, then run it to regenerate `goldens/`.
- Labels describe correct behaviour, so a failure means a bug or a label to dispute.
- The set is hand-written and synthetic. Review the labels, and add real user queries over time.
- Report pass rate per component. Run live cases 3 times, since outputs vary.
- Tools are mocked: this does not test SerpApi, Tavily, AviationStack, auth or Postgres.
- Keep a few new phrasings out of your fixes as a held-out set.
