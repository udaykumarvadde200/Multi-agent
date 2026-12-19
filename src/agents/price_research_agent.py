"""Price Research Agent (Agent 7): 2-search + Jina Reader + unit-normalized range estimator."""

from __future__ import annotations

import re
import statistics
import time
from typing import Any
from urllib.parse import urlparse

from langchain_core.messages import AIMessage

from src.llm import _clip_text, _json_from_llm, _llm_text, logger, register_default, resolve_dep
from src.pricing_policy import item_bounds_in_currency, reject_price_outliers
from src.schemas import (
    PriceResearchItemResult,
    PriceResearchOutput,
    PriceResearchRequest,
    SourceRef,
    utc_now_iso,
)
from src.state import TravelState
from src.travel_apis import fetch_webpage_jina, search_serpapi_google_search, search_tavily

register_default("search_serpapi_google_search", search_serpapi_google_search)
register_default("fetch_webpage_jina", fetch_webpage_jina)
register_default("search_tavily", search_tavily)

MAX_PAGES_EXTRACTED_PER_ITEM = 2


def _domain_of(url: str) -> str:
    host = (urlparse(url or "").hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _dedup_search_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_urls: set[str] = set()
    out: list[dict[str, Any]] = []
    for item in results:
        url = str(item.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        out.append({**item, "domain": item.get("domain") or _domain_of(url)})
    return out


def _normalize_price_to_unit(
    amount: float,
    found_unit: str,
    expected_unit: str,
    travelers_count: int,
) -> float | None:
    """Only normalize compatible units; return None rather than averaging unrelated pricing bases."""
    src = (found_unit or expected_unit).strip().lower()
    dst = (expected_unit or "per_journey").strip().lower()
    if amount <= 0:
        return None
    if src == dst:
        return round(amount, 2)
    t = max(1, int(travelers_count or 1))

    # Safe explicit conversions only
    if src == "per_person" and dst == "per_group":
        return round(amount * t, 2)
    if src == "per_group" and dst == "per_person":
        return round(amount / t, 2)
    if src == "per_person_per_day" and dst == "per_group_per_day":
        return round(amount * t, 2)
    if src == "per_group_per_day" and dst == "per_person_per_day":
        return round(amount / t, 2)
    # Never mix hotel per_night with total_stay or meal per_person with group lump-sum silently
    return None


_REGEX_CONTEXT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "attraction_entry_fees": ("entry", "ticket", "admission", "fee", "adult", "pass", "darshan"),
    "average_meal_cost": ("meal", "food", "lunch", "dinner", "breakfast", "restaurant", "thali", "per day"),
    "airport_to_hotel_taxi": ("taxi", "cab", "uber", "ola", "prepaid", "airport", "fare", "transfer"),
    "daily_local_transport": ("taxi", "cab", "scooter", "bike", "rental", "bus", "metro", "fare", "per day"),
}


def _regex_extract_prices(
    text: str,
    currency: str,
    expected_unit: str,
    item_name: str = "",
) -> list[dict[str, Any]]:
    """Context-aware, FX-scaled fallback extractor for explicit currency amounts."""
    patterns = {
        "INR": r"(?:₹|INR|Rs\.?)\s*([0-9]{1,3}(?:,[0-9]{2,3})+|[0-9]+(?:\.[0-9]+)?)",
        "USD": r"(?:\$|USD)\s*([0-9,]+(?:\.[0-9]+)?)",
        "EUR": r"(?:€|EUR)\s*([0-9,]+(?:\.[0-9]+)?)",
        "GBP": r"(?:£|GBP)\s*([0-9,]+(?:\.[0-9]+)?)",
        "JPY": r"(?:¥|JPY)\s*([0-9,]+(?:\.[0-9]+)?)",
    }
    curr = currency.upper()
    pat = patterns.get(curr, patterns["INR"])
    bounds = item_bounds_in_currency(item_name, curr)
    lo, hi = bounds if bounds is not None else (0.01, float("inf"))
    keywords = _REGEX_CONTEXT_KEYWORDS.get(item_name, ())
    found: list[dict[str, Any]] = []
    raw_text = text or ""
    for m in re.finditer(pat, raw_text, re.IGNORECASE):
        try:
            val = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if not (lo <= val <= hi):
            continue
        # Require relevant nearby context within the same clause/sentence (do not bleed across sentences)
        left_raw = raw_text[max(0, m.start() - 70) : m.start()]
        right_raw = raw_text[m.end() : min(len(raw_text), m.end() + 70)]
        left_clause = re.split(r"[.;!\n]", left_raw)[-1]
        right_clause = re.split(r"[.;!\n]", right_raw)[0]
        window = f"{left_clause} {right_clause}".lower()
        if item_name == "attraction_entry_fees" and any(
            bad in window for bad in ("tour package", "day tour", "holiday package", "per night", "hotel", "resort", "flight")
        ):
            continue
        if keywords and not any(k in window for k in keywords):
            continue
        found.append({"amount": val, "currency": curr, "unit": expected_unit})
    return found[:8]


def _extract_observations(
    req: PriceResearchRequest,
    evidence_blocks: list[dict[str, Any]],
    *,
    llm_text_fn: Any,
    json_fn: Any,
) -> tuple[list[dict[str, Any]], int]:
    """Extract structured, source-linked price observations without fabricating missing values."""
    if not evidence_blocks:
        return [], 0
    combined = "\n\n".join(
        f"Source URL: {b['url']}\nDomain: {b['domain']}\nTitle: {b.get('title', '')}\n"
        f"Text: {_clip_text(b.get('text', ''), 1200)}"
        for b in evidence_blocks[:4]
    )
    prompt = f"""
Extract ONLY explicitly stated prices from the evidence below for:
Item: {req.item}
Category: {req.category}
Destination: {req.destination}
Target Currency: {req.currency}
Expected Pricing Unit: {req.expected_unit}

Do NOT invent or guess prices. If a source does not contain a concrete price for this item, omit it.
Do NOT extract tour package prices, holiday combos, hotel nightly rates, flight fares, fines, or VIP private charters when looking for a single attraction's general entry ticket or local fare.
Include the exact unit stated by the source (e.g., per_journey, per_person, per_group, per_day, per_person_per_day, per_night, total_stay, per_km).

Evidence:
{combined}

Return strict JSON only:
{{
  "observations": [
    {{
      "amount": 0,
      "currency": "{req.currency}",
      "unit": "{req.expected_unit}",
      "source_url": "",
      "date_note": "",
      "conditions": ""
    }}
  ]
}}
"""
    observations: list[dict[str, Any]] = []
    llm_calls = 0
    try:
        raw = llm_text_fn("Extract explicit published/quoted prices into strict JSON only. Never fabricate.", prompt)
        llm_calls = 1
        parsed = json_fn(raw)
        valid_urls = {b["url"] for b in evidence_blocks}
        for obs in parsed.get("observations") or []:
            if not isinstance(obs, dict):
                continue
            amt = obs.get("amount")
            url = str(obs.get("source_url") or "").strip()
            try:
                amt_f = float(str(amt).replace(",", "").strip())
            except (TypeError, ValueError):
                continue
            if amt_f <= 0 or (url and url not in valid_urls):
                continue
            observations.append(
                {
                    "amount": amt_f,
                    "currency": str(obs.get("currency") or req.currency).strip().upper(),
                    "unit": str(obs.get("unit") or req.expected_unit).strip().lower(),
                    "source_url": url or evidence_blocks[0]["url"],
                    "domain": _domain_of(url or evidence_blocks[0]["url"]),
                    "date_note": str(obs.get("date_note") or "").strip(),
                    "conditions": str(obs.get("conditions") or "").strip(),
                }
            )
    except Exception as exc:
        logger.warning("[price_research] LLM extraction failed (%s); using regex fallback", type(exc).__name__)
        for block in evidence_blocks[:3]:
            for hit in _regex_extract_prices(block.get("text", ""), req.currency, req.expected_unit, req.item):
                observations.append(
                    {
                        **hit,
                        "source_url": block["url"],
                        "domain": block["domain"],
                        "date_note": "",
                        "conditions": "regex_extracted",
                    }
                )
    return observations, llm_calls


def research_missing_price(
    request: PriceResearchRequest | dict[str, Any],
    *,
    search_fn: Any = None,
    tavily_fn: Any = None,
    extract_fn: Any = None,
    llm_text_fn: Any = None,
    json_fn: Any = None,
    extract_pages: bool = True,
) -> tuple[PriceResearchItemResult, int, int, int]:
    """Execute 2 distinct searches + webpage extraction + unit normalization for one price item."""
    req = request if isinstance(request, PriceResearchRequest) else PriceResearchRequest(**request)
    s_fn = search_fn or resolve_dep("search_serpapi_google_search", search_serpapi_google_search)
    t_fn = tavily_fn or resolve_dep("search_tavily", search_tavily)
    e_fn = extract_fn or resolve_dep("fetch_webpage_jina", fetch_webpage_jina)
    l_fn = llm_text_fn or resolve_dep("_llm_text", _llm_text)
    j_fn = json_fn or resolve_dep("_json_from_llm", _json_from_llm)

    searches_executed = 0
    pages_extracted = 0
    raw_results: list[dict[str, Any]] = []

    for q in (req.query_official, req.query_independent):
        if not q.strip():
            continue
        res = s_fn(q, num=5)
        searches_executed += 1
        if res.get("available"):
            raw_results.extend(res.get("results") or [])
        elif res.get("status") in {"configuration_error", "api_error"}:
            tres = t_fn(q, max_results=4)
            if tres.get("available"):
                for r in tres.get("results") or []:
                    raw_results.append(
                        {
                            "title": r.get("title", ""),
                            "url": r.get("url", ""),
                            "domain": _domain_of(r.get("url", "")),
                            "snippet": r.get("content") or r.get("snippet") or "",
                        }
                    )

    deduped = _dedup_search_results(raw_results)
    if not deduped:
        return (
            PriceResearchItemResult(
                category=req.category,
                item=req.item,
                price_type="unavailable",
                currency=req.currency,
                unit=req.expected_unit,
                confidence="low",
                retrieved_at=utc_now_iso(),
                assumptions=["No reliable web search results returned from official or independent queries."],
            ),
            searches_executed,
            pages_extracted,
            0,
        )

    evidence_blocks: list[dict[str, Any]] = []
    seen_domains_extracted: set[str] = set()
    for item in deduped:
        text = str(item.get("snippet") or "")
        dom = item.get("domain") or _domain_of(item["url"])
        if extract_pages and pages_extracted < MAX_PAGES_EXTRACTED_PER_ITEM and dom not in seen_domains_extracted:
            ext = e_fn(item["url"], max_chars=2500)
            pages_extracted += 1
            seen_domains_extracted.add(dom)
            if ext.get("available") and ext.get("content"):
                text = f"{text}\n{ext['content']}"
        evidence_blocks.append(
            {
                "url": item["url"],
                "domain": dom,
                "title": item.get("title", ""),
                "text": text,
            }
        )

    observations, llm_calls = _extract_observations(
        req,
        evidence_blocks,
        llm_text_fn=l_fn,
        json_fn=j_fn,
    )

    normalized_vals: list[float] = []
    rejected_unit_count = 0
    matched_sources: list[SourceRef] = []
    matched_domains: set[str] = set()
    assumptions: list[str] = []

    for obs in observations:
        if obs["currency"] != req.currency.upper():
            assumptions.append(f"Skipped observation in different currency ({obs['currency']}).")
            continue
        norm_amt = _normalize_price_to_unit(
            obs["amount"], obs["unit"], req.expected_unit, req.travelers_count
        )
        if norm_amt is None:
            rejected_unit_count += 1
            continue
        normalized_vals.append(norm_amt)
        matched_domains.add(obs["domain"])
        if not any(s.url == obs["source_url"] for s in matched_sources):
            matched_sources.append(
                SourceRef(
                    provider="serpapi_google_search+jina_reader",
                    url=obs["source_url"],
                    domain=obs["domain"],
                    retrieved_at=utc_now_iso(),
                )
            )

    if rejected_unit_count:
        assumptions.append(f"Excluded {rejected_unit_count} observation(s) with incompatible pricing units.")

    if not normalized_vals:
        return (
            PriceResearchItemResult(
                category=req.category,
                item=req.item,
                price_type="unavailable",
                currency=req.currency,
                unit=req.expected_unit,
                confidence="low",
                sources=matched_sources,
                distinct_domains=sorted(matched_domains),
                retrieved_at=utc_now_iso(),
                assumptions=assumptions + ["No unit-compatible price values found in retrieved pages."],
            ),
            searches_executed,
            pages_extracted,
            llm_calls,
        )

    kept_vals, dropped_outliers = reject_price_outliers(normalized_vals)
    if dropped_outliers:
        assumptions.append(f"Removed {len(dropped_outliers)} statistical outlier price observation(s) via MAD modified Z-score filter.")
        normalized_vals = kept_vals

    est_min = round(min(normalized_vals), 2)
    est_max = round(max(normalized_vals), 2)
    recommended = round(float(statistics.median(normalized_vals)), 2)

    distinct_count = len(matched_domains)
    spread_ratio = (est_max - est_min) / recommended if recommended > 0 else 0.0
    if distinct_count >= 2 and spread_ratio <= 0.45:
        confidence = "high"
    elif distinct_count >= 2:
        confidence = "medium"
        assumptions.append("Independent sources showed wide price variance; returning full range.")
    else:
        confidence = "low"
        assumptions.append("Only one independent source domain yielded a compatible price.")

    return (
        PriceResearchItemResult(
            category=req.category,
            item=req.item,
            price_type="estimated",
            currency=req.currency,
            unit=req.expected_unit,
            estimated_min=est_min,
            estimated_max=est_max,
            recommended_budget=recommended,
            confidence=confidence,
            sources=matched_sources,
            distinct_domains=sorted(matched_domains),
            retrieved_at=utc_now_iso(),
            assumptions=assumptions,
        ),
        searches_executed,
        pages_extracted,
        llm_calls,
    )


def price_research_agent(state: TravelState) -> dict[str, Any]:
    """Conditional agent node: research missing local fares, food, and attraction fees."""
    started = time.perf_counter()
    requests_list = list(state.get("pending_price_requests") or [])
    if not requests_list:
        out = PriceResearchOutput(status="skipped", notes=["No missing prices required web research."]).model_dump()
        return {
            "price_research_results": out,
            "agent_statuses": {"price_research_agent": "skipped"},
            "messages": [AIMessage(content="Price research skipped; no missing price requests.")],
            "llm_calls": 0,
        }

    items: list[PriceResearchItemResult] = []
    total_searches = 0
    total_pages = 0
    total_llm_calls = 0

    for req_dict in requests_list[:4]:
        item_res, s_cnt, p_cnt, l_cnt = research_missing_price(req_dict)
        items.append(item_res)
        total_searches += s_cnt
        total_pages += p_cnt
        total_llm_calls += l_cnt

    available_items = sum(1 for i in items if i.price_type != "unavailable")
    if available_items == len(items):
        status = "success"
    elif available_items > 0:
        status = "partial"
    else:
        status = "unavailable"

    output = PriceResearchOutput(
        status=status,
        items=items,
        searches_executed=total_searches,
        pages_extracted=total_pages,
        notes=[f"Researched {len(items)} item(s) across {total_searches} search(es) and {total_pages} extracted page(s)."],
    ).model_dump()

    logger.info(
        "[price_research_agent] status=%s items=%d available=%d searches=%d pages=%d in %.2fs",
        status,
        len(items),
        available_items,
        total_searches,
        total_pages,
        time.perf_counter() - started,
    )
    return {
        "price_research_results": output,
        "agent_statuses": {"price_research_agent": "completed" if status == "success" else ("partial" if status == "partial" else "failed")},
        "messages": [AIMessage(content=f"Price research finished ({available_items}/{len(items)} items backed by evidence).")],
        "llm_calls": total_llm_calls,
    }
