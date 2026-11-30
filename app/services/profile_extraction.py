"""Website enrichment: fetch a *public* page (respecting robots.txt) and extract the profiles and
contacts it publishes about itself.

A page is treated as a single-entity "hub" only if it links at most one profile per platform -
directory/listing pages that link many people are discarded, so we never attach one person's
contact details to someone else.
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Optional
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from app.config import Settings, get_settings
from app.schemas import Candidate
from app.services.search_service import SearchHit
from app.utils.cache import TTLCache
from app.utils.normalizers import clean_url, match_profile
from app.utils.validators import dedupe, extract_emails, extract_phones, normalize_phone, valid_email, whatsapp_from_href

log = logging.getLogger("enrich")
TAG_RE = re.compile(r"<[^>]+>")


class WebsiteEnricher:
    def __init__(self, settings: Settings | None = None, client: httpx.AsyncClient | None = None) -> None:
        self.s = settings or get_settings()
        self.client = client or httpx.AsyncClient(timeout=self.s.http_timeout, follow_redirects=True)
        self.robots = TTLCache(self.s.cache_ttl_seconds)
        self.pages = TTLCache(self.s.cache_ttl_seconds)
        self.sem = asyncio.Semaphore(self.s.max_concurrency)

    async def _allowed(self, url: str) -> bool:
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"

        async def load() -> RobotFileParser:
            rp = RobotFileParser()
            try:
                r = await self.client.get(base + "/robots.txt", headers={"User-Agent": self.s.user_agent})
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except httpx.HTTPError:
                rp.parse([])
            return rp

        rp = await self.robots.get_or_set(base, load)
        return rp.can_fetch(self.s.user_agent, url)

    async def enrich(self, hits: list[SearchHit]) -> list[Candidate]:
        if not self.s.enrich_websites:
            return []
        unique: dict[str, SearchHit] = {}
        for h in hits:
            host = urlparse(h.link).netloc.lower()
            unique.setdefault(host, h)  # one page per site
        targets = list(unique.values())[: self.s.max_website_fetches]
        results = await asyncio.gather(*(self._enrich_one(h) for h in targets), return_exceptions=True)
        out: list[Candidate] = []
        for r in results:
            if isinstance(r, list):
                out.extend(r)
        return out

    async def _enrich_one(self, hit: SearchHit) -> list[Candidate]:
        url = hit.link
        try:
            async with self.sem:
                if not await self._allowed(url):
                    log.info("robots.txt disallows %s", url)
                    return []
                r = await self.client.get(url, headers={"User-Agent": self.s.user_agent, "Accept": "text/html"})
            if r.status_code != 200 or "html" not in r.headers.get("content-type", ""):
                return []
        except httpx.HTTPError as exc:
            log.info("fetch failed %s: %s", url, exc)
            return []
        return parse_hub(r.text[:1_500_000], str(r.url), hit, self.s.include_phone_links)


def parse_hub(html: str, page_url: str, hit: Optional[SearchHit] = None, include_phones: bool = True) -> list[Candidate]:
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "noscript"]):
        t.decompose()

    profiles: dict[str, set[str]] = {}
    emails, phones, was = [], [], []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        low = href.lower()
        if low.startswith("mailto:"):
            e = low[7:].split("?")[0].strip()
            if valid_email(e):
                emails.append(e)
        elif low.startswith("tel:"):
            p = normalize_phone(href[4:])
            if p:
                phones.append(p)
        elif "wa.me/" in low or "whatsapp.com/send" in low or "chat.whatsapp.com" in low:
            w = whatsapp_from_href(href)
            if w:
                was.append(w)
        else:
            m = match_profile(urljoin(page_url, href))
            if m:
                profiles.setdefault(m[0], set()).add(clean_url(urljoin(page_url, href)))

    # Listing/directory pages link many profiles per platform -> not a single entity, skip.
    if any(len(v) > 1 for v in profiles.values()) or len(set(emails)) > 3:
        return []

    text = " ".join(soup.get_text(" ").split())[:4000]
    emails = dedupe(emails + extract_emails(text))[:2]
    phones = dedupe(phones + extract_phones(text))[:2] if include_phones else []
    was = dedupe(was)[:2]
    if not profiles and not emails and not was:
        return []

    name = _site_name(soup, hit)
    if not name:
        return []
    meta = soup.find("meta", attrs={"name": "description"})
    evidence = " ".join(filter(None, [name, TAG_RE.sub("", hit.snippet) if hit else "", meta.get("content", "") if meta else "", text[:800]]))
    links = [u for v in profiles.values() for u in v]

    def cand(platform: str, url: str, handle: Optional[str]) -> Candidate:
        return Candidate(platform=platform, url=url, name=name, handle=handle, text=evidence, source_url=page_url,
                         emails=emails, phones=phones, whatsapp=was, linked_profiles=links, website=page_url)

    out = [cand(pl, u, (match_profile(u) or ("", ""))[1]) for pl, urls in profiles.items() for u in urls]
    if not out:  # contacts only -> represent the entity by its published email / WhatsApp
        if emails:
            out.append(cand("Email", f"mailto:{emails[0]}", None))
        else:
            out.append(cand("WhatsApp", was[0], None))
    return out


def _site_name(soup: BeautifulSoup, hit: Optional[SearchHit]) -> str:
    for attrs in ({"property": "og:site_name"}, {"property": "og:title"}):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            return _trim(tag["content"])
    if soup.title and soup.title.string:
        return _trim(soup.title.string)
    return _trim(hit.title) if hit else ""


def _trim(title: str) -> str:
    first = re.split(r"\s+[|\-–—:•]\s+", title.strip())[0].strip()
    if first.lower() in {"home", "homepage", "welcome", "index", "contact", "contact us", "about", "about us"}:
        parts = re.split(r"\s+[|\-–—:•]\s+", title.strip())
        first = parts[1].strip() if len(parts) > 1 else ""
    return first if 2 <= len(first) <= 80 else ""
