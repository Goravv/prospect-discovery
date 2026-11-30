"""Orchestrator: parse -> discover (parallel, per-platform isolation) -> enrich -> score -> consolidate
-> LLM verify -> validated response."""
from __future__ import annotations

import asyncio
import logging
import time

from app.config import Settings, get_settings
from app.platforms.registry import build_platforms
from app.schemas import (Candidate, DiscoveryResponse, Evidence, ParsedQuery, PlatformStatus, Prospect, SocialLink)
from app.services.dedup_service import consolidate
from app.services.llm_service import LLMService
from app.services.profile_extraction import WebsiteEnricher
from app.services.query_service import QueryService
from app.services.relevance_service import is_rejected, llm_verify, score_candidate
from app.services.search_service import SearchService
from app.utils.cache import TTLCache
from app.utils.validators import dedupe

log = logging.getLogger("prospects")

NAME_PRIORITY = ["LinkedIn", "YouTube", "X", "Instagram", "Facebook", "Threads", "Email", "WhatsApp"]
LINK_ORDER = ["LinkedIn", "X", "YouTube", "Instagram", "Facebook", "Threads", "Email", "WhatsApp", "Phone"]
PLATFORM_TIMEOUT = 25.0


class ProspectService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        self.llm = LLMService(self.s)
        self.search = SearchService(self.s)
        self.queries = QueryService(self.llm)
        self.enricher = WebsiteEnricher(self.s)
        self.platforms = build_platforms(self.search, self.s)
        self.result_cache = TTLCache(self.s.cache_ttl_seconds, max_items=200)

    async def discover(self, query: str, debug: bool = False) -> DiscoveryResponse:
        key = (" ".join(query.lower().split()), debug)
        cached = self.result_cache.get(key)
        if cached:
            return cached
        resp = await self._discover(query, debug)
        # Never cache a degraded answer (LLM verification incomplete) - retry fresh next time.
        if resp.success and resp.total_prospects and getattr(self, "_last_fully_verified", True):
            self.result_cache.set(key, resp)
        return resp

    async def _discover(self, query: str, debug: bool) -> DiscoveryResponse:
        t0 = time.perf_counter()
        parsed = await self.queries.parse(query)
        if not parsed.valid:
            return DiscoveryResponse(success=False, query=query, total_prospects=0, prospects=[],
                                     error=f"Invalid query: {parsed.reason or 'could not understand the request'}",
                                     parsed_query=parsed.model_dump() if debug else None)

        statuses, candidates, hub_hits = await self._run_platforms(parsed)
        if not any(s.status == "ok" for s in statuses):
            return DiscoveryResponse(success=False, query=query, total_prospects=0, prospects=[],
                                     error="No discovery source is available right now (all platforms failed or are unconfigured).",
                                     parsed_query=parsed.model_dump() if debug else None, platforms=statuses if debug else None)

        candidates += await self.enricher.enrich(hub_hits)
        for c in candidates:
            score_candidate(c, parsed)

        all_clusters = consolidate(candidates)
        clusters = [g for g in all_clusters if max(c.score for c in g) >= self.s.min_relevance]
        funnel: dict = {
            "candidates": len(candidates),
            "candidates_by_platform": {pl: sum(1 for c in candidates if c.platform == pl) for pl in sorted({c.platform for c in candidates})},
            "entities_after_dedup": len(all_clusters),
            "passed_deterministic": len(clusters),
            "failed_deterministic_sample": [
                {"name": g[0].name, "platform": g[0].platform, "score": max(c.score for c in g),
                 "interest": bool(any(c.matched_interest for c in g)), "location": bool(any(c.matched_location for c in g)),
                 "text": g[0].text[:140]}
                for g in sorted((g for g in all_clusters if max(c.score for c in g) < self.s.min_relevance),
                                key=lambda g: -max(c.score for c in g))[:12]],
            "llm_rejected": [],
        }
        clusters.sort(key=lambda g: (-max(c.score for c in g), -len({c.platform for c in g})))
        clusters = clusters[: self.s.max_prospects * 2]

        if self.s.llm_relevance_enabled:
            verdicts = await llm_verify(self.llm, parsed, clusters) if self.llm.available else {}
            coverage = len(verdicts) / len(clusters) if clusters else 1.0
            funnel["llm_coverage"] = round(coverage, 2)
            fully_verified = coverage == 1.0 or not self.llm.available
            kept = []
            for i, g in enumerate(clusters):
                v = verdicts.get(i)
                if v:
                    if is_rejected(v, parsed):
                        funnel["llm_rejected"].append({"name": g[0].name, "platform": g[0].platform, "kind": v.get("kind"),
                                                       "confidence": v.get("confidence"), "reason": v.get("reason")})
                        continue
                    for c in g:
                        c.llm_verdict = f"{v.get('kind', 'unclear')}: {v.get('reason', '')}".strip()
                elif parsed.target_type == "individual" and self.llm.available:
                    # Unverified while the LLM is configured: fail closed for individual audiences.
                    # Partial outage -> drop it; full outage -> keep only non-website (social) candidates.
                    if coverage > 0 or any(c.website for c in g):
                        funnel["llm_rejected"].append({"name": g[0].name, "platform": g[0].platform, "kind": "unverified",
                                                       "confidence": None, "reason": "LLM verification unavailable"})
                        continue
                kept.append(g)
            clusters = kept
            self._last_fully_verified = fully_verified
        funnel["after_llm"] = len(clusters)

        prospects = [self._to_prospect(g, parsed, debug) for g in clusters[: self.s.max_prospects]]
        prospects = [p for p in prospects if p.social_link]
        log.info("query=%r prospects=%d candidates=%d search_calls=%d took_ms=%d", query, len(prospects), len(candidates),
                 self.search.calls, int((time.perf_counter() - t0) * 1000))
        return DiscoveryResponse(success=True, query=query, total_prospects=len(prospects), prospects=prospects,
                                 parsed_query=parsed.model_dump() if debug else None, platforms=statuses if debug else None,
                                 funnel=funnel if debug else None)

    async def _run_platforms(self, parsed: ParsedQuery):
        async def run(pl):
            ok, why = pl.is_configured()
            if not ok:
                return PlatformStatus(platform=pl.name, status="skipped", detail=why), None
            try:
                out = await asyncio.wait_for(pl.discover(parsed), PLATFORM_TIMEOUT)
                return PlatformStatus(platform=pl.name, status="ok", candidates=len(out.candidates) + len(out.hub_hits),
                                      detail=out.detail), out
            except asyncio.TimeoutError:
                return PlatformStatus(platform=pl.name, status="error", detail="timeout"), None
            except Exception as exc:  # isolate failures per platform
                log.warning("platform %s failed: %s", pl.name, exc)
                return PlatformStatus(platform=pl.name, status="error", detail=str(exc)[:200]), None

        results = await asyncio.gather(*(run(pl) for pl in self.platforms))
        statuses, candidates, hubs = [], [], []
        for status, out in results:
            statuses.append(status)
            if out:
                candidates.extend(out.candidates)
                hubs.extend(out.hub_hits)
        return statuses, candidates, hubs

    def _to_prospect(self, group: list[Candidate], p: ParsedQuery, debug: bool) -> Prospect:
        best = sorted(group, key=lambda c: (NAME_PRIORITY.index(c.platform) if c.platform in NAME_PRIORITY else 99, -c.score))[0]
        links: dict[str, list[str]] = {}
        for c in group:
            if c.platform not in ("Email", "WhatsApp"):
                links.setdefault(c.platform, []).append(c.url)
        emails = dedupe(e for c in group for e in c.emails)
        was = dedupe(w for c in group for w in c.whatsapp)
        phones = dedupe(ph for c in group for ph in c.phones) if self.s.include_phone_links else []
        wa_numbers = {w.rsplit("/", 1)[-1] for w in was}
        phones = [ph for ph in phones if ph[1:] not in wa_numbers]  # already represented by the WhatsApp link

        social: list[SocialLink] = []
        for platform in LINK_ORDER:
            if platform == "Email":
                social += [SocialLink(platform="Email", link=f"mailto:{e}") for e in emails]
            elif platform == "WhatsApp":
                social += [SocialLink(platform="WhatsApp", link=w) for w in was]
            elif platform == "Phone":
                social += [SocialLink(platform="Phone", link=f"tel:{ph}") for ph in phones]
            else:
                social += [SocialLink(platform=platform, link=u) for u in dedupe(links.get(platform, []))]

        city_match = any(c.matched_location for c in group)
        verified = next((c.verified_location for c in group if c.verified_location), None)
        if city_match:
            location, basis = p.location.label(), "inferred_from_public_text"
        elif verified:
            location, basis = verified, "verified_profile_field"
        else:
            location, basis = None, None

        evidence = None
        if debug:
            evidence = Evidence(
                relevance_score=max(c.score for c in group),
                matched_interest=dedupe(k for c in group for k in c.matched_interest),
                matched_location=dedupe(k for c in group for k in c.matched_location),
                matched_audience=dedupe(k for c in group for k in c.matched_audience),
                location_basis=basis, llm_verdict=next((c.llm_verdict for c in group if c.llm_verdict), None),
                source_urls=dedupe(c.source_url for c in group),
            )
        return Prospect(name=best.name, location=location, social_link=social, evidence=evidence)
