"""Measure intent-parsing accuracy, latency and token usage for every configured LLM provider.

    python -m scripts.benchmark_llm            # writes benchmarks/llm_results.md

Accuracy = share of the 5 assessment queries where city, country code, interest and
business-audience flag all match the expected values. These are *measured* numbers;
README estimates are labelled separately.
"""
from __future__ import annotations

import asyncio
import os
import statistics
import time
from dataclasses import replace

from app.config import get_settings
from app.schemas import ParsedQuery
from app.services.llm_service import LLMService
from app.services.query_service import SYSTEM_PROMPT

CASES = [
    ("Football lovers in Washington DC in USA", "washington", "US", "football", False),
    ("Digital marketing agency owners in New York USA", "new york", "US", "marketing", True),
    ("Startup founders in London UK", "london", "GB", "startup", True),
    ("Cricket lovers in Ahmedabad India", "ahmedabad", "IN", "cricket", False),
    ("Restaurant owners in Dubai UAE", "dubai", "AE", "restaurant", True),
]


async def bench(provider: str) -> dict:
    s = replace(get_settings(), llm_provider=provider)
    llm = LLMService(s)
    llm.providers = [provider]  # no fallback while benchmarking
    ok, lat, tin, tout = 0, [], 0, 0
    for q, city, cc, interest, business in CASES:
        t = time.perf_counter()
        res = await llm.complete_json(SYSTEM_PROMPT, f"Request: {q}", max_tokens=400)
        lat.append((time.perf_counter() - t) * 1000)
        if not res:
            continue
        tin += res.input_tokens
        tout += res.output_tokens
        try:
            p = ParsedQuery.model_validate(res.data)
        except Exception:
            continue
        if ((p.location.city or "").lower().startswith(city) and p.country_code == cc
                and interest in (p.interest or "").lower() and p.is_business_audience == business):
            ok += 1
    return {"provider": provider, "model": llm.model_name(provider), "accuracy": f"{ok}/{len(CASES)}",
            "median_ms": int(statistics.median(lat)), "avg_in": tin // len(CASES), "avg_out": tout // len(CASES)}


async def main() -> None:
    s = get_settings()
    providers = [p for p, k in (("anthropic", s.anthropic_api_key), ("gemini", s.gemini_api_key), ("openai", s.openai_api_key)) if k]
    if not providers:
        print("No LLM keys configured.")
        return
    rows = [await bench(p) for p in providers]
    os.makedirs("benchmarks", exist_ok=True)
    lines = ["| Provider | Model | Intent accuracy | Median latency (ms) | Avg input tok | Avg output tok |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r['provider']} | {r['model']} | {r['accuracy']} | {r['median_ms']} | {r['avg_in']} | {r['avg_out']} |" for r in rows]
    out = "\n".join(lines)
    with open("benchmarks/llm_results.md", "w", encoding="utf-8") as fh:
        fh.write(f"Measured {time.strftime('%Y-%m-%d %H:%M')} on 5 assessment queries\n\n{out}\n")
    print(out)


if __name__ == "__main__":
    asyncio.run(main())
