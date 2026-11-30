"""Platform plug-in contract.

Adding a platform = one new module with a subclass of `Platform` registered in `registry.py`.
A platform either (a) builds search-engine queries scoped to its domain (default behaviour), or
(b) overrides `discover()` to call its own official API (see YouTube).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import ClassVar, Optional

from app.schemas import Candidate, ParsedQuery
from app.services.query_service import primary_interest_phrase, role_phrase, search_location_phrase
from app.services.search_service import SearchHit, SearchService
from app.utils.normalizers import clean_url, match_profile, name_from_title
from app.utils.validators import extract_emails, extract_phones, extract_whatsapp

TAG_RE = re.compile(r"<[^>]+>")


@dataclass
class DiscoveryOutput:
    candidates: list[Candidate] = field(default_factory=list)
    hub_hits: list[SearchHit] = field(default_factory=list)  # non-profile pages worth enriching (websites)
    detail: Optional[str] = None


class Platform:
    name: ClassVar[str]                  # canonical platform name ("LinkedIn", "Google", ...)
    site_filter: ClassVar[Optional[str]] = None  # e.g. "site:linkedin.com/in"
    produces_profiles: ClassVar[bool] = True

    def __init__(self, search: SearchService) -> None:
        self.search = search

    # ---- query generation (deterministic, from LLM-parsed intent) ----
    def build_queries(self, p: ParsedQuery) -> list[str]:
        loc = search_location_phrase(p)
        kw = primary_interest_phrase(p)
        role = role_phrase(p)
        site = self.site_filter or ""
        queries = []
        if p.is_business_audience and role:
            queries.append(f'{site} "{role}" "{kw}" {loc}')
        else:
            queries.append(f'{site} "{kw}" {loc} {role or "fan"}')
        if len(p.interest_keywords) > 1:
            alt = p.interest_keywords[1]
            queries.append(f'{site} "{alt}" {loc}' + (f' "{role}"' if p.is_business_audience and role else ""))
        return [" ".join(q.split()) for q in queries]

    def is_configured(self) -> tuple[bool, Optional[str]]:
        return (self.search.available, None if self.search.available else "no search API key configured")

    # ---- discovery ----
    async def discover(self, p: ParsedQuery) -> DiscoveryOutput:
        out = DiscoveryOutput()
        seen: set[str] = set()
        for q in self.build_queries(p):
            for hit in await self.search.search(q, p.country_code):
                cand = hit_to_candidate(hit)
                if cand and cand.platform == self.name and cand.url not in seen:
                    seen.add(cand.url)
                    out.candidates.append(cand)
                elif cand is None and not self.produces_profiles:
                    out.hub_hits.append(hit)
        return out


def hit_to_candidate(hit: SearchHit) -> Optional[Candidate]:
    """Turn a search hit into a profile Candidate if (and only if) its URL is a real profile URL."""
    matched = match_profile(hit.link)
    if not matched:
        return None
    platform, handle = matched
    title = TAG_RE.sub("", hit.title)
    snippet = TAG_RE.sub("", hit.snippet)
    name = name_from_title(title, platform)
    if not name:
        return None
    text = f"{title}. {snippet}"
    return Candidate(
        platform=platform, url=clean_url(hit.link), name=name, handle=handle, text=text, source_url=hit.link,
        emails=extract_emails(snippet), phones=extract_phones(snippet), whatsapp=extract_whatsapp(snippet),
    )
