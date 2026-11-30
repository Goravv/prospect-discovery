"""Pydantic models: request, response, and internal data structures."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

# Canonical platform names used in every `social_link.platform` value.
PlatformName = Literal[
    "LinkedIn", "X", "YouTube", "Instagram", "WhatsApp", "Facebook", "Email", "Threads", "Phone"
]
# "Phone" (tel: links) is only emitted for numbers that are *published* on a public page and
# pass E.164 validation; disable with INCLUDE_PHONE_LINKS=false. Google is a discovery source only.


# ---------- API request / response ----------

class DiscoveryRequest(BaseModel):
    query: str = Field(..., description="Natural-language audience query", examples=["Football lovers in Washington DC in USA"])

    @field_validator("query")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = " ".join(v.split())
        if len(v) < 5:
            raise ValueError("query is too short")
        if len(v) > 300:
            raise ValueError("query is too long (max 300 characters)")
        return v


class SocialLink(BaseModel):
    platform: PlatformName
    link: str


class Evidence(BaseModel):
    """Only returned when ?debug=true. Separates verified facts from inferred ones."""
    relevance_score: float
    matched_interest: list[str] = []
    matched_location: list[str] = []
    matched_audience: list[str] = []
    location_basis: Optional[Literal["verified_profile_field", "inferred_from_public_text"]] = None
    llm_verdict: Optional[str] = None
    source_urls: list[str] = []


class Prospect(BaseModel):
    name: str
    location: Optional[str] = None
    social_link: list[SocialLink]
    evidence: Optional[Evidence] = None


class PlatformStatus(BaseModel):
    platform: str
    status: Literal["ok", "skipped", "error"]
    candidates: int = 0
    detail: Optional[str] = None


class DiscoveryResponse(BaseModel):
    success: bool
    query: str
    total_prospects: int
    prospects: list[Prospect]
    error: Optional[str] = None
    # debug-only extras
    parsed_query: Optional[dict] = None
    platforms: Optional[list[PlatformStatus]] = None
    funnel: Optional[dict] = None  # debug: counts per pipeline stage + sample rejections


# ---------- internal ----------

class Location(BaseModel):
    city: Optional[str] = None
    state: Optional[str] = None
    country: Optional[str] = None

    def label(self) -> Optional[str]:
        parts = [p for p in (self.city, self.state, self.country) if p]
        # Avoid "Dubai, Dubai, UAE"
        dedup: list[str] = []
        for p in parts:
            if not dedup or dedup[-1].lower() != p.lower():
                dedup.append(p)
        return ", ".join(dedup) or None


class ParsedQuery(BaseModel):
    valid: bool = True
    reason: Optional[str] = None
    audience: str = ""                 # e.g. "fans", "agency owners", "founders"
    interest: str = ""                 # e.g. "football", "digital marketing"
    interest_keywords: list[str] = []  # synonyms used for search + scoring
    audience_keywords: list[str] = []  # role words used for scoring (owner, founder, ceo...)
    location: Location = Location()
    location_aliases: list[str] = []   # e.g. ["Washington DC", "Washington, D.C.", "DC"]
    country_code: Optional[str] = None  # ISO-3166 alpha-2, used for search localisation
    target_type: Literal["individual", "business"] = "individual"  # who a prospect record represents
    is_business_audience: bool = False  # owners / founders -> LinkedIn heavy
    parser: str = "rules"              # "llm:<model>" or "rules"

    @field_validator("target_type", mode="before")
    @classmethod
    def _coerce_target_type(cls, v):
        v = str(v or "individual").strip().lower()
        return "business" if v in {"business", "businesses", "company", "companies", "organization", "organisation"} else "individual"


class Candidate(BaseModel):
    """A single profile found on one platform, before consolidation."""
    platform: PlatformName
    url: str
    name: str

    @field_validator("name", mode="before")
    @classmethod
    def _clean_name(cls, v):
        from app.utils.normalizers import clean_display_name
        return clean_display_name(str(v or ""))
    handle: Optional[str] = None
    text: str = ""                     # title + snippet / bio used as evidence
    source_url: str                    # where we saw it (search result / API)
    verified_location: Optional[str] = None  # from a structured profile field (e.g. YouTube country)
    emails: list[str] = []
    phones: list[str] = []
    whatsapp: list[str] = []
    linked_profiles: list[str] = []    # other profile URLs published by the same entity (hub pages)
    website: Optional[str] = None
    # filled by relevance service
    score: float = 0.0
    matched_interest: list[str] = []
    matched_location: list[str] = []
    matched_audience: list[str] = []
    llm_verdict: Optional[str] = None
