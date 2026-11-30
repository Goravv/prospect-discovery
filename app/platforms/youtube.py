"""YouTube: official YouTube Data API v3 (search.list type=channel + channels.list).

Quota: search.list = 100 units, channels.list = 1 unit; default free quota is 10,000 units/day.
`snippet.country` is a creator-declared structured field, so it counts as a *verified profile field*
for country. Falls back to search-engine discovery when no YOUTUBE_API_KEY is configured.
"""
from __future__ import annotations

import re

from app.platforms.base import DiscoveryOutput, Platform
from app.schemas import Candidate, ParsedQuery
from app.services.query_service import primary_interest_phrase
from app.utils.validators import extract_emails, extract_whatsapp

COUNTRY_NAMES = {"US": "United States", "GB": "United Kingdom", "IN": "India", "AE": "United Arab Emirates", "CA": "Canada", "AU": "Australia"}


class YouTubePlatform(Platform):
    name = "YouTube"
    site_filter = "site:youtube.com"

    def __init__(self, search, api_key: str = "") -> None:
        super().__init__(search)
        self.api_key = api_key

    def is_configured(self):
        if self.api_key:
            return True, None
        return super().is_configured()

    async def discover(self, p: ParsedQuery) -> DiscoveryOutput:
        if not self.api_key:
            out = await super().discover(p)
            out.detail = "YouTube Data API key not set; used search-engine discovery"
            return out
        client = self.search.client
        loc = p.location.city or p.location.country or ""
        q = f"{primary_interest_phrase(p)} {loc}".strip()
        params = {"part": "snippet", "type": "channel", "q": q, "maxResults": 15}
        if p.country_code:
            params["regionCode"] = p.country_code
        headers = {"x-goog-api-key": self.api_key}  # header, not URL: keeps the key out of logs/proxies
        r = await client.get("https://www.googleapis.com/youtube/v3/search", params=params, headers=headers)
        r.raise_for_status()
        ids = [i["id"]["channelId"] for i in r.json().get("items", []) if i.get("id", {}).get("channelId")]
        out = DiscoveryOutput()
        if not ids:
            return out
        r = await client.get("https://www.googleapis.com/youtube/v3/channels",
                             params={"part": "snippet", "id": ",".join(ids)}, headers=headers)
        r.raise_for_status()
        for ch in r.json().get("items", []):
            sn = ch.get("snippet", {})
            handle = sn.get("customUrl") or ""
            url = f"https://www.youtube.com/{handle}" if handle.startswith("@") else f"https://www.youtube.com/channel/{ch['id']}"
            desc = sn.get("description", "")
            country = sn.get("country")
            out.candidates.append(Candidate(
                platform="YouTube", url=url, name=sn.get("title", "").strip(), handle=handle or ch["id"],
                text=f"{sn.get('title', '')}. {desc}", source_url=url,
                verified_location=COUNTRY_NAMES.get(country, country) if country else None,
                emails=extract_emails(desc), whatsapp=extract_whatsapp(desc),
                linked_profiles=re.findall(r"https?://(?:www\.)?(?:instagram\.com|x\.com|twitter\.com|linkedin\.com/in|facebook\.com|threads\.net)/[^\s)\]]+", desc),
            ))
        return out
