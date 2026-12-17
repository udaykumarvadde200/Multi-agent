from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
_records: list[tuple[str, str, str]] = []


def pytest_runtest_logreport(report):
    if report.when == "call":
        status = "PASSED" if report.passed else "FAILED"
        reason = ""
        if report.failed and report.longreprtext:
            reason = report.longreprtext.splitlines()[-1][:300]
        _records.append((report.nodeid, status, reason))


def pytest_sessionfinish(session, exitstatus):
    if not _records:
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    passed = sum(1 for _, s, _ in _records if s == "PASSED")
    failed = sum(1 for _, s, _ in _records if s == "FAILED")
    total = len(_records)
    rate = (passed / total * 100.0) if total else 0.0

    lines = [
        f"TripMate AI Eval Report ({datetime.now().isoformat(timespec='seconds')})",
        f"Total: {total} | Passed: {passed} | Failed: {failed} | Pass Rate: {rate:.2f}%",
        "-" * 72,
    ]
    for nodeid, status, reason in _records:
        line = f"[{status}] {nodeid}"
        if reason:
            line += f" -> {reason}"
        lines.append(line)

    report_text = "\n".join(lines) + "\n"
    (RESULTS_DIR / f"eval_{ts}.log").write_text(report_text, encoding="utf-8")
    (RESULTS_DIR / "latest_results.log").write_text(report_text, encoding="utf-8")
