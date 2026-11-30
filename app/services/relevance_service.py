"""Relevance scoring.

Stage 1 (deterministic, free): keyword evidence for interest, location and audience in the public
text we actually saw. Interest AND location evidence are hard gates - a matching name is never enough.
Stage 2 (LLM, batched, optional): one call classifies the surviving, consolidated prospects
(person/business vs media/brand, real interest fit). Only that small batch is sent, truncated.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re

from app.schemas import Candidate, ParsedQuery
from app.services.llm_service import LLMService
from app.utils.normalizers import norm_text

log = logging.getLogger("relevance")

# Accounts that are clearly media/brands/teams rather than individual fans.
NON_PERSON = re.compile(r"\b(news|tv|radio|magazine|podcast|league|federation|association|official|tickets|store|shop|"
                        r"highlights|live|fan ?page|fan ?club|updates|media|network|hashtag|club|academy|group|events?|"
                        r"sports|team|fc|foundation|school|institute|pvt|ltd|llc|inc|company|brand|army|festival|roadshow|summit|"
                        r"conference|expo|awards|show|community|hub|accelerator|incubator|ventures|capital|startups)\b", re.I)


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
    if p.target_type == "individual" and NON_PERSON.search(c.name):
        authenticity = 0.4

    score = (0.4 * interest + 0.35 * location + 0.25 * audience) * authenticity
    if interest == 0 or location == 0:  # hard gates
        score = min(score, 0.3)
    c.score = round(score, 3)
    return c


LLM_SYSTEM = """You verify prospect relevance from public profile evidence. Be strict.
Rules:
- relevant=true only if the evidence shows the interest/role AND that the prospect is based in (not merely mentions) the target location.
- target_type=individual: ONLY individual humans can be relevant. Companies, brands, academies, clubs, fan clubs, groups,
  event organisers, media/news/live-stream channels -> relevant=false.
- target_type=business: the business itself or its owner/founder/executive is relevant; media and directories are not.
- Handles or bios pointing to a different city/country are evidence against the location.
Return JSON: {"results":[{"id":int,"relevant":bool,"kind":"person|business|media_or_org|unclear","confidence":0..1,"reason":"<=6 words"}]}"""

VERIFY_BATCH = 10


async def llm_verify(llm: LLMService, p: ParsedQuery, groups: list[list[Candidate]]) -> dict[int, dict]:
    """Classify consolidated prospects in small concurrent batches. Returns {index: verdict}.

    Small batches keep every JSON response short (no truncation) and let one failed batch degrade
    gracefully instead of silently skipping verification for everyone.
    """
    if not llm.available or not groups:
        return {}
    items = []
    for i, g in enumerate(groups):
        evidence = " | ".join(dict.fromkeys(c.text[:220] for c in g))[:450]
        items.append({"id": i, "name": g[0].name, "handles": [c.handle for c in g if c.handle][:3],
                      "platforms": sorted({c.platform for c in g}), "evidence": evidence})
    header = (f"Target audience: {p.audience} | target_type={p.target_type} | interest: {p.interest} | "
              f"location: {p.location.label()}\nProspects:\n")

    async def run(batch: list[dict]) -> dict[int, dict]:
        res = await llm.complete_json(LLM_SYSTEM, header + json.dumps(batch, ensure_ascii=False), max_tokens=300 + 90 * len(batch))
        out: dict[int, dict] = {}
        for r in (res.data.get("results", []) if res else []):
            try:
                out[int(r["id"])] = r
            except (KeyError, TypeError, ValueError):
                continue
        return out

    batches = [items[i:i + VERIFY_BATCH] for i in range(0, len(items), VERIFY_BATCH)]
    verdicts: dict[int, dict] = {}
    for part in await asyncio.gather(*(run(b) for b in batches)):
        verdicts.update(part)
    missing = [it for it in items if it["id"] not in verdicts]
    if missing:  # one retry for items whose batch failed or was truncated
        for part in await asyncio.gather(*(run(missing[i:i + VERIFY_BATCH]) for i in range(0, len(missing), VERIFY_BATCH))):
            verdicts.update(part)
    if len(verdicts) < len(items):
        log.warning("LLM verified %d/%d prospects; unverified ones fall back to deterministic score", len(verdicts), len(items))
    return verdicts


def is_rejected(verdict: dict, p: ParsedQuery) -> bool:
    kind = str(verdict.get("kind", "unclear")).lower()
    try:
        conf = float(verdict.get("confidence", 0))
    except (TypeError, ValueError):
        conf = 0.0
    if not verdict.get("relevant") and conf >= 0.5:
        return True
    if p.target_type == "individual" and kind in {"business", "media_or_org"}:
        return True
    return kind == "media_or_org"
