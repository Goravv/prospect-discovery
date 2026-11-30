"""Authorised web-search backends (Google results via Serper.dev, Google Programmable Search, or Brave).

Google is used purely as a *discovery* source: every hit is re-parsed by a platform module and only
URLs that match a real public profile pattern become candidates. Includes caching, a concurrency
limit, timeouts and retry-with-backoff for 429/5xx.
"""
from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass
from typing import Optional

import httpx

from app.config import Settings, get_settings
from app.utils.cache import TTLCache

log = logging.getLogger("search")


@dataclass(frozen=True)
class SearchHit:
    title: str
    link: str
    snippet: str
    query: str
    engine: str


class SearchError(Exception):
    pass


class SearchService:
    def __init__(self, settings: Settings | None = None, client: httpx.AsyncClient | None = None) -> None:
        self.s = settings or get_settings()
        self.client = client or httpx.AsyncClient(timeout=self.s.http_timeout)
        self.cache = TTLCache(self.s.cache_ttl_seconds)
        self.sem = asyncio.Semaphore(self.s.max_concurrency)
        self.backend = self._pick_backend()
        self.calls = 0  # upstream calls made (for cost logging)

    def _pick_backend(self) -> Optional[str]:
        avail = {
            "serper": bool(self.s.serper_api_key),
            "google_cse": bool(self.s.google_cse_api_key and self.s.google_cse_cx),
            "brave": bool(self.s.brave_api_key),
        }
        if self.s.search_provider in avail and avail[self.s.search_provider]:
            return self.s.search_provider
        return next((b for b in ("serper", "google_cse", "brave") if avail[b]), None)

    @property
    def available(self) -> bool:
        return self.backend is not None

    async def search(self, query: str, country_code: Optional[str] = None, num: Optional[int] = None) -> list[SearchHit]:
        if not self.backend:
            raise SearchError("No search API configured (set SERPER_API_KEY, GOOGLE_CSE_API_KEY+GOOGLE_CSE_CX or BRAVE_API_KEY).")
        num = num or self.s.results_per_query
        key = (self.backend, query, country_code, num)
        return await self.cache.get_or_set(key, lambda: self._search_with_retry(query, country_code, num))

    async def _search_with_retry(self, query: str, cc: Optional[str], num: int) -> list[SearchHit]:
        delay = 0.8
        for attempt in range(3):
            try:
                async with self.sem:
                    self.calls += 1
                    return await getattr(self, f"_{self.backend}")(query, cc, num)
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                if code in (429, 500, 502, 503, 504) and attempt < 2:
                    retry_after = exc.response.headers.get("retry-after")
                    wait = float(retry_after) if retry_after and retry_after.isdigit() else delay + random.random() * 0.3
                    log.warning("search %s -> HTTP %s, retrying in %.1fs", self.backend, code, wait)
                    await asyncio.sleep(min(wait, 5))
                    delay *= 2
                    continue
                if code == 400 and '"' in query:
                    simplified = " ".join(query.replace('"', " ").split())
                    log.warning("search %s rejected query (400: %s); retrying simplified: %s",
                                self.backend, exc.response.text[:120], simplified)
                    query = simplified
                    continue
                raise SearchError(f"{self.backend} HTTP {code}: {exc.response.text[:120]}") from exc
            except httpx.TransportError as exc:
                if attempt < 2:
                    await asyncio.sleep(delay)
                    delay *= 2
                    continue
                raise SearchError(f"{self.backend} network error: {exc}") from exc
        return []

    async def _serper(self, q: str, cc: Optional[str], num: int) -> list[SearchHit]:
        payload = {"q": q, "num": num}
        if cc:
            payload["gl"] = cc.lower()
        r = await self.client.post("https://google.serper.dev/search", json=payload, headers={"X-API-KEY": self.s.serper_api_key})
        r.raise_for_status()
        return [SearchHit(i.get("title", ""), i.get("link", ""), i.get("snippet", ""), q, "google/serper")
                for i in r.json().get("organic", []) if i.get("link")]

    async def _google_cse(self, q: str, cc: Optional[str], num: int) -> list[SearchHit]:
        params = {"cx": self.s.google_cse_cx, "q": q, "num": min(num, 10)}
        if cc:
            params["gl"] = cc.lower()
        r = await self.client.get("https://www.googleapis.com/customsearch/v1", params=params,
                                  headers={"x-goog-api-key": self.s.google_cse_api_key})
        r.raise_for_status()
        return [SearchHit(i.get("title", ""), i.get("link", ""), i.get("snippet", ""), q, "google/cse")
                for i in r.json().get("items", []) if i.get("link")]

    async def _brave(self, q: str, cc: Optional[str], num: int) -> list[SearchHit]:
        params = {"q": q, "count": min(num, 20)}
        if cc:
            params["country"] = cc.upper()
        r = await self.client.get("https://api.search.brave.com/res/v1/web/search", params=params,
                                  headers={"X-Subscription-Token": self.s.brave_api_key, "Accept": "application/json"})
        r.raise_for_status()
        results = r.json().get("web", {}).get("results", [])
        return [SearchHit(i.get("title", ""), i.get("url", ""), i.get("description", ""), q, "brave")
                for i in results if i.get("url")]
