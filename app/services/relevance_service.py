"""Relevance scoring.

Stage 1 (deterministic, free): keyword evidence for interest, location and audience in the public
text we actually saw. Interest AND location evidence are hard gates - a matching name is never enough.
Stage 2 (LLM, batched, optional): one call classifies the surviving, consolidated prospects
(person/business vs media/brand, real interest fit). Only that small batch is sent, truncated.
"""
from __future__ import annotations

import json
import logging
import re

from app.schemas import Candidate, ParsedQuery
from app.services.llm_service import LLMService
from app.utils.normalizers import norm_text

log = logging.getLogger("relevance")

# Accounts that are clearly media/brands/teams rather than individual fans.
NON_PERSON = re.compile(r"\b(news|tv|radio|magazine|podcast|league|federation|association|official|tickets|store|shop|"
                        r"highlights|live score|fan ?page|updates|media|network|hashtag)\b", re.I)


def _contains(text: str, term: str) -> bool:
    term = norm_text(term)
    if not term:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None


def score_candidate(c: Candidate, p: ParsedQuery) -> Candidate:
    text = norm_text(c.text + " " + (c.verified_location or ""))
    c.matched_interest = [k for k in p.interest_keywords if _contains(text, k)]
    if not c.matched_interest and p.interest and _contains(text, p.interest):
        c.matched_interest = [p.interest]

    loc_terms = list(dict.fromkeys(p.location_aliases + [x for x in (p.location.city, p.location.state) if x]))
    c.matched_location = [t for t in loc_terms if _contains(text, t)]
    country_hit = bool(p.location.country and (_contains(text, p.location.country) or
                       (c.verified_location and c.verified_location.lower() == p.location.country.lower())))

    c.matched_audience = [k for k in p.audience_keywords if _contains(text, k)]

    interest = 1.0 if c.matched_interest else 0.0
    if len(c.matched_interest) >= 2:
        interest = 1.0
    location = 1.0 if c.matched_location else (0.5 if country_hit else 0.0)
    if p.is_business_audience:
        audience = 1.0 if c.matched_audience else 0.3
    else:
        audience = 1.0 if c.matched_audience else 0.6  # interest mention on a personal profile implies fandom
    authenticity = 1.0
    if p.target_type == "individual" and not p.is_business_audience and NON_PERSON.search(c.name):
        authenticity = 0.4

    score = (0.4 * interest + 0.35 * location + 0.25 * audience) * authenticity
    if interest == 0 or location == 0:  # hard gates
        score = min(score, 0.3)
    c.score = round(score, 3)
    return c


LLM_SYSTEM = """You verify prospect relevance from public profile evidence. Be strict: if the evidence does not
show the interest/role AND the location, mark relevant=false. Media outlets, teams, leagues and generic hashtag/fan pages are
not individual prospects for fan audiences; businesses ARE valid for owner/founder audiences.
Return JSON: {"results":[{"id":int,"relevant":bool,"kind":"person|business|media_or_org|unclear","confidence":0..1,"reason":"<=12 words"}]}"""


async def llm_verify(llm: LLMService, p: ParsedQuery, groups: list[list[Candidate]]) -> dict[int, dict]:
    """Batch-classify consolidated prospects. Returns {index: verdict}. Empty dict if LLM unavailable."""
    if not llm.available or not groups:
        return {}
    items = []
    for i, g in enumerate(groups):
        evidence = " | ".join(dict.fromkeys(c.text[:220] for c in g))[:500]
        items.append({"id": i, "name": g[0].name, "platforms": sorted({c.platform for c in g}), "evidence": evidence})
    user = (f"Target audience: {p.audience} (target_type={p.target_type}) | interest: {p.interest} | location: {p.location.label()}\n"
            f"Prospects:\n{json.dumps(items, ensure_ascii=False)}")
    res = await llm.complete_json(LLM_SYSTEM, user, max_tokens=60 + 40 * len(items))
    if not res:
        return {}
    verdicts = {}
    for r in res.data.get("results", []):
        try:
            verdicts[int(r["id"])] = r
        except (KeyError, TypeError, ValueError):
            continue
    return verdicts
