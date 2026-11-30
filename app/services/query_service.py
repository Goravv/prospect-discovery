"""Natural-language query understanding.

Primary path: one small LLM call that returns a strict JSON intent (validated with Pydantic).
Fallback path: deterministic rule-based parser, so the API still works when no LLM key is set
or the provider is down. Results are cached per normalised query.
"""
from __future__ import annotations

import logging
import re
from typing import Optional

from pydantic import ValidationError

from app.config import get_settings
from app.schemas import Location, ParsedQuery
from app.services.llm_service import LLMService
from app.utils.cache import TTLCache

log = logging.getLogger("query")

SYSTEM_PROMPT = """You convert a prospect-search request into structured search intent.
Return JSON with exactly these keys:
{
 "valid": bool,                      // false if there is no identifiable interest/role OR no location, or it is not a people search
 "reason": string|null,              // why invalid
 "audience": string,                 // who: "fans", "agency owners", "founders", "restaurant owners"
 "interest": string,                 // the topic/industry: "football", "digital marketing", "startups", "cricket", "restaurants"
 "interest_keywords": [string],      // 3-8 lowercase terms people would literally write in a bio/post about this interest, region-aware
                                     //   (e.g. US "football" -> "football","nfl", local team names). No generic words.
 "audience_keywords": [string],      // 2-6 lowercase role words seen in bios ("owner","founder","ceo","fan","lover"). [] for pure-interest audiences
 "target_type": "individual"|"business", // "business" when the business itself is a valid prospect (e.g. restaurant owners,
                                     //   agency owners); "individual" for people (fans, founders, professionals)
 "is_business_audience": bool,       // true for owners/founders/executives/professionals
 "location": {"city": string|null, "state": string|null, "country": string|null},  // full names, e.g. "District of Columbia", "United States"
 "location_aliases": [string],       // 2-6 ways the place is written in bios: "Washington DC","Washington, D.C.","DC", "DMV"
 "country_code": string|null         // ISO 3166-1 alpha-2, e.g. "US","GB","IN","AE"
}
Never invent a location that is not in the request. Do not include people names."""

# ---------- deterministic fallback ----------

COUNTRIES = {
    "usa": ("United States", "US"), "us": ("United States", "US"), "united states": ("United States", "US"),
    "america": ("United States", "US"), "uk": ("United Kingdom", "GB"), "united kingdom": ("United Kingdom", "GB"),
    "england": ("United Kingdom", "GB"), "india": ("India", "IN"), "uae": ("United Arab Emirates", "AE"),
    "united arab emirates": ("United Arab Emirates", "AE"), "canada": ("Canada", "CA"), "australia": ("Australia", "AU"),
    "germany": ("Germany", "DE"), "france": ("France", "FR"), "singapore": ("Singapore", "SG"), "pakistan": ("Pakistan", "PK"),
    "saudi arabia": ("Saudi Arabia", "SA"), "ksa": ("Saudi Arabia", "SA"), "nigeria": ("Nigeria", "NG"),
}
US_STATES = {
    "dc": "District of Columbia", "d.c.": "District of Columbia", "ny": "New York", "ca": "California", "tx": "Texas",
    "fl": "Florida", "il": "Illinois", "wa": "Washington", "ma": "Massachusetts", "ga": "Georgia", "nj": "New Jersey",
}
CITY_ALIASES = {
    "washington dc": ["washington dc", "washington, dc", "washington d.c.", "washington, d.c.", "dc area", "dmv"],
    "new york": ["new york", "nyc", "new york city", "manhattan", "brooklyn", "ny"],
    "london": ["london", "london uk", "london, england"],
    "ahmedabad": ["ahmedabad", "amdavad"],
    "dubai": ["dubai", "dxb"],
}
AUDIENCE_WORDS = {
    "lovers": ("fans", ["fan", "lover", "fanatic", "supporter", "enthusiast"]),
    "lover": ("fans", ["fan", "lover", "fanatic", "supporter", "enthusiast"]),
    "fans": ("fans", ["fan", "lover", "supporter", "enthusiast"]),
    "enthusiasts": ("fans", ["enthusiast", "fan", "lover"]),
    "owners": ("owners", ["owner", "founder", "co-founder", "ceo", "managing director", "proprietor"]),
    "owner": ("owners", ["owner", "founder", "co-founder", "ceo", "proprietor"]),
    "founders": ("founders", ["founder", "co-founder", "cofounder", "ceo"]),
    "ceos": ("executives", ["ceo", "chief executive", "founder"]),
    "managers": ("managers", ["manager", "head of", "director"]),
    "developers": ("developers", ["developer", "engineer"]),
}
INTEREST_SYNONYMS = {
    "football": ["football", "nfl", "soccer"],
    "cricket": ["cricket", "ipl", "bcci", "gujarat titans"],
    "digital marketing agency": ["digital marketing", "marketing agency", "seo", "social media marketing", "performance marketing"],
    "startup": ["startup", "start-up", "founder", "venture", "seed"],
    "restaurant": ["restaurant", "cafe", "dining", "f&b", "restaurateur", "kitchen"],
}


def rule_parse(query: str) -> ParsedQuery:
    q = " ".join(query.lower().replace(",", " , ").split())
    if " in " not in f" {q} ":
        return ParsedQuery(valid=False, reason="Could not find a location (expected '... in <city> <country>').")
    head, _, loc_text = q.partition(" in ")
    loc_parts = [p.strip(" ,") for p in re.split(r"\s+in\s+|,", loc_text) if p.strip(" ,")]

    country = code = state = None
    tokens = " ".join(loc_parts).split()
    # country = longest suffix match
    for n in (3, 2, 1):
        cand = " ".join(tokens[-n:]) if len(tokens) >= n else ""
        if cand in COUNTRIES:
            country, code = COUNTRIES[cand]
            tokens = tokens[:-n]
            break
    if tokens and tokens[-1] in US_STATES and (code in (None, "US")):
        state = US_STATES[tokens[-1]]
        code = code or "US"
        country = country or "United States"
        city_tokens = tokens[:-1]
        if tokens[-1] in ("dc", "d.c."):
            city_tokens = tokens  # "washington dc" is the city
    else:
        city_tokens = tokens
    city_key = " ".join(city_tokens).strip()
    city = city_key.title() if city_key else None
    if city_key == "washington dc":
        city, state = "Washington", "District of Columbia"

    head_words = head.split()
    audience, audience_kw = "people", []
    if head_words and head_words[-1] in AUDIENCE_WORDS:
        audience, audience_kw = AUDIENCE_WORDS[head_words[-1]]
        head_words = head_words[:-1]
    interest = " ".join(w for w in head_words if w not in {"the", "of", "all", "people", "who", "love", "like"}).strip()
    if not interest or not (city or country):
        return ParsedQuery(valid=False, reason="Query must name an interest/role and a location.")

    keywords = INTEREST_SYNONYMS.get(interest, [interest] + ([interest.split()[0]] if " " in interest else []))
    aliases = CITY_ALIASES.get(city_key, [city_key] if city_key else [])
    if country:
        aliases = aliases + ([country.lower()] if not city else [])
    return ParsedQuery(
        valid=True, audience=audience, interest=interest, interest_keywords=keywords, audience_keywords=audience_kw,
        target_type="business" if audience == "owners" else "individual",
        is_business_audience=audience in {"owners", "founders", "executives", "managers"},
        location=Location(city=city, state=state, country=country), location_aliases=aliases,
        country_code=code, parser="rules",
    )


class QueryService:
    def __init__(self, llm: LLMService) -> None:
        self.llm = llm
        self.cache = TTLCache(get_settings().cache_ttl_seconds)

    async def parse(self, query: str) -> ParsedQuery:
        key = " ".join(query.lower().split())
        return await self.cache.get_or_set(key, lambda: self._parse(query))

    async def _parse(self, query: str) -> ParsedQuery:
        fallback = rule_parse(query)
        if not self.llm.available:
            return fallback
        res = await self.llm.complete_json(SYSTEM_PROMPT, f"Request: {query}", max_tokens=400)
        if not res:
            return fallback
        try:
            parsed = ParsedQuery.model_validate({**res.data, "parser": f"llm:{res.model}"})
        except ValidationError as exc:
            log.warning("LLM intent failed validation, using rules: %s", exc)
            return fallback
        return _sanitize(parsed, fallback, query)


def _sanitize(p: ParsedQuery, fallback: ParsedQuery, query: str) -> ParsedQuery:
    """Guard against LLM drift: lowercase keywords, cap list sizes, never accept a location absent from the query."""
    p.interest_keywords = [k.lower().strip() for k in p.interest_keywords if k.strip()][:8] or fallback.interest_keywords
    p.audience_keywords = [k.lower().strip() for k in p.audience_keywords if k.strip()][:6]
    p.location_aliases = [a.lower().strip() for a in p.location_aliases if a.strip()][:6] or fallback.location_aliases
    q = query.lower()
    loc = p.location
    mentioned = any(x and (x.lower() in q or any(x.lower() in a for a in p.location_aliases)) for x in (loc.city, loc.state, loc.country))
    if p.valid and not mentioned and fallback.valid:
        p.location = fallback.location
    if p.valid and not (p.interest or p.audience):
        p.valid, p.reason = False, "No interest or audience could be identified."
    return p


def search_location_phrase(p: ParsedQuery) -> str:
    """Short location phrase used inside search queries, e.g. '"Washington DC"'."""
    loc = p.location
    if loc.city and loc.city.lower() == "washington" and (loc.state or "").startswith("District"):
        return '"Washington DC"'
    if loc.city:
        return f'"{loc.city}"'
    return f'"{loc.country}"' if loc.country else ""


def primary_interest_phrase(p: ParsedQuery) -> str:
    return p.interest_keywords[0] if p.interest_keywords else p.interest


def role_phrase(p: ParsedQuery) -> Optional[str]:
    return p.audience_keywords[0] if p.audience_keywords else None
