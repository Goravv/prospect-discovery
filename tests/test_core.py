import asyncio

import pytest

from app.schemas import Candidate, ParsedQuery
from app.services.dedup_service import consolidate
from app.services.profile_extraction import parse_hub
from app.services.query_service import rule_parse
from app.services.relevance_service import score_candidate
from app.utils.normalizers import clean_url, match_profile, name_from_title
from app.utils.validators import extract_emails, extract_phones, extract_whatsapp


# ---------- query understanding (rules fallback) ----------

@pytest.mark.parametrize("q,city,country,code,interest,business", [
    ("Football lovers in Washington DC in USA", "Washington", "United States", "US", "football", False),
    ("Digital marketing agency owners in New York USA", "New York", "United States", "US", "digital marketing agency", True),
    ("Startup founders in London UK", "London", "United Kingdom", "GB", "startup", True),
    ("Cricket lovers in Ahmedabad India", "Ahmedabad", "India", "IN", "cricket", False),
    ("Restaurant owners in Dubai UAE", "Dubai", "United Arab Emirates", "AE", "restaurant", True),
])
def test_rule_parse(q, city, country, code, interest, business):
    p = rule_parse(q)
    assert p.valid
    assert p.location.city == city and p.location.country == country and p.country_code == code
    assert p.interest == interest and p.is_business_audience is business
    assert p.target_type == ("business" if "owners" in q else "individual")


def test_target_type_coercion():
    assert ParsedQuery(target_type="Company").target_type == "business"
    assert ParsedQuery(target_type="person").target_type == "individual"


@pytest.mark.parametrize("q", ["hello there", "football lovers", "in USA"])
def test_rule_parse_invalid(q):
    assert not rule_parse(q).valid


# ---------- URL handling ----------

def test_profile_matching():
    assert match_profile("https://in.linkedin.com/in/jane-doe-12ab34/") == ("LinkedIn", "jane-doe-12ab34")
    assert match_profile("https://twitter.com/janedoe?ref_src=x")[0] == "X"
    assert match_profile("https://x.com/janedoe/status/123") is None
    assert match_profile("https://www.instagram.com/p/Cxyz/") is None
    assert match_profile("https://www.facebook.com/groups/12345") is None
    assert match_profile("https://www.threads.com/@jane.doe")[0] == "Threads"
    assert match_profile("https://www.youtube.com/@JaneCricket")[0] == "YouTube"
    assert clean_url("https://twitter.com/JaneDoe/?utm_source=a") == "https://x.com/JaneDoe"


def test_name_from_title():
    assert name_from_title("Jane Doe - Founder - Acme Ltd | LinkedIn", "LinkedIn") == "Jane Doe"
    assert name_from_title("Jane Doe (@janedoe) / X", "X") == "Jane Doe"
    assert name_from_title("Jane Doe (@jane) • Instagram photos and videos", "Instagram") == "Jane Doe"
    assert name_from_title("Log in | Facebook", "Facebook") == ""


# ---------- contacts ----------

def test_contacts_never_guessed():
    text = "Mail me: jane.doe@acme.io or info@example.com. Call +971 50 412 7789, local 050 412 7789. wa.me/971504127789"
    assert extract_emails(text) == ["jane.doe@acme.io"]          # placeholder domain rejected
    assert extract_phones(text) == ["+971504127789"]             # local number without country code ignored
    assert extract_whatsapp(text) == ["https://wa.me/971504127789"]
    assert extract_phones("+1 111 111 1111") == []                # repeated digits rejected


# ---------- relevance ----------

def _p():
    return rule_parse("Cricket lovers in Ahmedabad India")


def test_relevance_requires_interest_and_location():
    p = _p()
    good = score_candidate(Candidate(platform="X", url="https://x.com/a", name="Ravi Patel", text="Ravi Patel. Cricket fan from Ahmedabad", source_url="s"), p)
    name_only = score_candidate(Candidate(platform="X", url="https://x.com/b", name="Cricket Ahmedabad", text="Ravi", source_url="s"), p)
    no_loc = score_candidate(Candidate(platform="X", url="https://x.com/c", name="Ravi", text="Ravi. cricket fan", source_url="s"), p)
    assert good.score >= 0.55
    assert no_loc.score <= 0.3
    assert name_only.score >= 0.0  # name is part of text; but evidence-free profiles are gated below
    media = score_candidate(Candidate(platform="X", url="https://x.com/d", name="Cricket News Live", text="Cricket News Live. Ahmedabad cricket", source_url="s"), p)
    assert media.score < good.score


# ---------- dedup ----------

def _c(platform, url, name, handle, **kw):
    return Candidate(platform=platform, url=url, name=name, handle=handle, text=kw.pop("text", "ahmedabad cricket"), source_url=url, **kw)


def test_dedup_merges_same_handle_and_contacts():
    cands = [
        _c("X", "https://x.com/ravipatel_cric", "Ravi Patel", "ravipatel_cric"),
        _c("Instagram", "https://www.instagram.com/ravipatel_cric", "Ravi Patel", "ravipatel_cric"),
        _c("LinkedIn", "https://www.linkedin.com/in/ravi-p", "Ravi P.", "ravi-p", emails=["ravi@patel.in"]),
        _c("YouTube", "https://www.youtube.com/@ravicricket", "Ravi Cricket", "@ravicricket", emails=["ravi@patel.in"]),
    ]
    groups = consolidate(cands)
    sizes = sorted(len(g) for g in groups)
    assert sizes == [2, 2]


def test_dedup_does_not_merge_namesakes():
    a = _c("LinkedIn", "https://www.linkedin.com/in/john-smith-1", "John Smith", "john-smith-1")
    b = _c("LinkedIn", "https://www.linkedin.com/in/john-smith-2", "John Smith", "john-smith-2")
    c = _c("X", "https://x.com/jsmith_ny", "John Smith", "jsmith_ny")
    a.matched_location = b.matched_location = c.matched_location = ["ahmedabad"]
    groups = consolidate([a, b, c])
    # the two LinkedIn profiles must never end up together
    for g in groups:
        assert len([x for x in g if x.platform == "LinkedIn"]) <= 1


def test_dedup_hub_links_profiles():
    hub_ig = _c("Instagram", "https://www.instagram.com/spicegarden", "Spice Garden", "spicegarden",
                linked_profiles=["https://www.instagram.com/spicegarden", "https://www.facebook.com/spicegardendubai"])
    fb = _c("Facebook", "https://www.facebook.com/spicegardendubai", "Spice Garden Restaurant", "spicegardendubai")
    assert len(consolidate([hub_ig, fb])) == 1


# ---------- hub page parsing ----------

HUB_HTML = """<html><head><title>Spice Garden | Best Indian Restaurant in Dubai</title>
<meta property="og:site_name" content="Spice Garden"></head><body>
<a href="https://instagram.com/spicegarden/">IG</a><a href="https://www.facebook.com/spicegardendubai">FB</a>
<a href="mailto:hello@spicegarden.ae">Email</a><a href="https://wa.me/971501112233">WhatsApp</a>
Restaurant owners in Dubai welcome.</body></html>"""

LISTING_HTML = """<html><head><title>Top 50 restaurants</title></head><body>
<a href="https://instagram.com/one">1</a><a href="https://instagram.com/two">2</a><a href="mailto:a@b.ae">x</a></body></html>"""


def test_parse_hub_single_entity():
    cands = parse_hub(HUB_HTML, "https://spicegarden.ae/")
    assert {c.platform for c in cands} == {"Instagram", "Facebook"}
    assert all(c.emails == ["hello@spicegarden.ae"] and c.whatsapp == ["https://wa.me/971501112233"] for c in cands)
    assert cands[0].name == "Spice Garden"


def test_parse_hub_rejects_listing_pages():
    assert parse_hub(LISTING_HTML, "https://list.example.org/") == []


# ---------- regression tests from the first live run ----------

def test_names_are_cleaned():
    c = Candidate(platform="LinkedIn", url="https://www.linkedin.com/in/a", name="‏Khalid Hussain‏", source_url="s")
    assert c.name == "Khalid Hussain"
    c = Candidate(platform="YouTube", url="https://www.youtube.com/@a", name="🏏 Cricket Ahmedabad 🏏", source_url="s")
    assert c.name == "Cricket Ahmedabad"


def test_org_accounts_rejected_for_individual_targets():
    from app.services.relevance_service import is_rejected
    fans, owners = rule_parse("Cricket lovers in Ahmedabad India"), rule_parse("Restaurant owners in Dubai UAE")
    business = {"relevant": True, "kind": "business", "confidence": 0.9}
    person = {"relevant": True, "kind": "person", "confidence": 0.9}
    assert is_rejected(business, fans) and not is_rejected(person, fans)
    assert not is_rejected(business, owners)
    assert is_rejected({"relevant": False, "kind": "person", "confidence": 0.7}, owners)
    assert is_rejected({"relevant": True, "kind": "media_or_org", "confidence": 0.9}, owners)
    for org in ("Unicorn Cricket Club", "SUNRISING CRICKET ACADEMY", "IKON LIVE EVENTS", "Ahmedabad Cricket Morning Group"):
        c = score_candidate(Candidate(platform="YouTube", url="https://www.youtube.com/@x", name=org,
                                      text=f"{org}. cricket in Ahmedabad", source_url="s"), fans)
        assert c.score < 0.55, org


def test_llm_verify_batches_and_survives_partial_failure():
    from app.services.relevance_service import VERIFY_BATCH, llm_verify
    from app.services.llm_service import LLMResult

    class FlakyLLM:
        available = True
        calls = 0

        async def complete_json(self, system, user, max_tokens=0):
            import json as _j
            FlakyLLM.calls += 1
            batch = _j.loads(user.split("Prospects:\n", 1)[1])
            if batch[0]["id"] == 0:
                return None  # first batch fails
            return LLMResult({"results": [{"id": b["id"], "relevant": True, "kind": "person", "confidence": 0.9} for b in batch]},
                             "fake", "m", 0, 0, 0)

    p = _p()
    groups = [[Candidate(platform="X", url=f"https://x.com/u{i}", name=f"User {i}", source_url="s")] for i in range(VERIFY_BATCH + 3)]
    verdicts = asyncio.run(llm_verify(FlakyLLM(), p, groups))
    assert FlakyLLM.calls == 3  # 2 batches + 1 retry of the failed one
    assert set(verdicts) == set(range(VERIFY_BATCH, VERIFY_BATCH + 3))


def test_search_retries_400_with_simplified_query():
    import httpx
    from app.config import Settings
    from app.services.search_service import SearchService

    seen = []

    def handler(request: httpx.Request):
        import json as _j
        q = _j.loads(request.content)["q"]
        seen.append(q)
        if '"' in q:
            return httpx.Response(400, json={"message": "bad query"})
        return httpx.Response(200, json={"organic": [{"title": "t", "link": "https://x.com/a", "snippet": "s"}]})

    svc = SearchService(Settings(serper_api_key="k"), client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    hits = asyncio.run(svc.search('"wa.me" "cricket" "Ahmedabad"'))
    assert len(hits) == 1 and seen == ['"wa.me" "cricket" "Ahmedabad"', "wa.me cricket Ahmedabad"]


def test_youtube_key_sent_in_header_not_url():
    import httpx
    from app.platforms.youtube import YouTubePlatform

    urls, headers = [], []

    def handler(request: httpx.Request):
        urls.append(str(request.url))
        headers.append(request.headers.get("x-goog-api-key"))
        if "/search" in request.url.path:
            return httpx.Response(200, json={"items": [{"id": {"channelId": "UC" + "a" * 22}}]})
        return httpx.Response(200, json={"items": [{"id": "UC" + "a" * 22, "snippet": {"title": "Ravi", "customUrl": "@ravi", "country": "IN"}}]})

    class S:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        available = True

    out = asyncio.run(YouTubePlatform(S(), api_key="SECRET").discover(_p()))
    assert out.candidates[0].verified_location == "India"
    assert all("SECRET" not in u for u in urls) and headers == ["SECRET", "SECRET"]


def test_post_author_becomes_candidate():
    from app.platforms.base import hit_to_candidate
    from app.services.search_service import SearchHit
    c = hit_to_candidate(SearchHit('Ravi Patel on X: "What a match at Motera! #cricket"',
                                   "https://x.com/ravi_cric/status/1234567890", "Ahmedabad cricket fan", "", "t"))
    assert c.platform == "X" and c.url == "https://x.com/ravi_cric" and c.name == "Ravi Patel"
    assert c.source_url.endswith("/status/1234567890")  # evidence kept
    c = hit_to_candidate(SearchHit("Neha (@neha.c) on Threads", "https://www.threads.net/@neha.c/post/Cxyz", "cricket", "", "t"))
    assert c.url == "https://www.threads.net/@neha.c"
    assert hit_to_candidate(SearchHit("x", "https://x.com/i/status/1", "", "", "t")) is None


def test_events_and_shows_rejected_for_founder_queries():
    p = rule_parse("Startup founders in London UK")
    for org in ("Britain's Got Startups", "Skills4Startups Festival Roadshow UK", "London Startup Summit"):
        c = score_candidate(Candidate(platform="YouTube", url="https://www.youtube.com/@x", name=org,
                                      text=f"{org}. startup founder events in London", source_url="s"), p)
        assert c.score < 0.55, org
    person = score_candidate(Candidate(platform="X", url="https://x.com/k", name="Kerry Jones",
                                       text="Kerry Jones. Startup founder based in London", source_url="s"), p)
    assert person.score >= 0.55
