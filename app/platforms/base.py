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
from app.utils.normalizers import clean_url, match_post_author, match_profile, name_from_title
from app.utils.validators import extract_emails, extract_phones, extract_whatsapp


def local_alias(p: ParsedQuery):
    """A second, local way of writing the place (e.g. 'amdavad', 'dmv', 'nyc'), if the parser found one."""
    city = (p.location.city or "").lower()
    skip = {(p.location.state or "").lower(), (p.location.country or "").lower()}
    for a in p.location_aliases:
        a = a.lower().strip()
        if len(a) >= 3 and a not in skip and (not city or city not in a) and "," not in a:
            return a
    return None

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
        """2-4 complementary queries per platform.

        Only the location is quoted (it is the hard requirement); interest terms stay unquoted so
        Google can match natural bio wording ("cricket crazy", "die-hard IPL fan").
        """
        site = self.site_filter or ""
        loc = search_location_phrase(p)
        kws = [k for k in (p.interest_keywords or [p.interest]) if k]
        main = kws[0]
        alt = next((k for k in kws[1:] if k != main and len(k) > 2 and main not in k), None)
        role = role_phrase(p)
        qs: list[str] = []
        if p.is_business_audience and role:
            qs.append(f"{site} {role} {main} {loc}")
            qs.append(f'{site} "{role}" "{alt or main}" {loc}')
            if p.target_type == "business":
                qs.append(f"{site} {main} owner OR founder {loc}")
        else:
            qs.append(f"{site} {main} {loc}")
            qs.append(f"{site} {main} (fan OR lover OR enthusiast OR crazy) {loc}")
            if alt:
                qs.append(f'{site} "{alt}" {loc}')
            alias = local_alias(p)
            if alias:
                qs.append(f'{site} {main} "{alias}"')
        out: list[str] = []
        for q in qs:
            q = " ".join(q.split())
            if q not in out:
                out.append(q)
        return out[:4]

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
    if matched:
        platform, handle = matched
        url = clean_url(hit.link)
    else:
        author = match_post_author(hit.link)
        if not author:
            return None
        platform, handle, url = author  # author of a public post; the post stays as source evidence
        # Only trust the display name when the title attributes the post ("Name on X: ...", "Name (@h) on Threads").
        if not re.search(r"\bon (?:X|Twitter|Threads|Instagram)\b|\(@", TAG_RE.sub("", hit.title)):
            return None
    title = TAG_RE.sub("", hit.title)
    snippet = TAG_RE.sub("", hit.snippet)
    name = name_from_title(title, platform)
    if not name:
        return None
    text = f"{title}. {snippet}"
    return Candidate(
        platform=platform, url=url, name=name, handle=handle, text=text, source_url=hit.link,
        emails=extract_emails(snippet), phones=extract_phones(snippet), whatsapp=extract_whatsapp(snippet),
    )
