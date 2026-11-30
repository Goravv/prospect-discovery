"""End-to-end API tests with the search backend mocked (no network, no keys)."""
from fastapi.testclient import TestClient

import app.main as main
from app.config import Settings
from app.services.prospect_service import ProspectService
from app.services.search_service import SearchHit

FIXTURES = {
    "site:linkedin.com/in": [
        SearchHit("Aarav Shah - Cricket Coach - Ahmedabad | LinkedIn", "https://in.linkedin.com/in/aarav-shah-cric",
                  "Ahmedabad, Gujarat, India · Cricket coach and lifelong cricket fan. aarav.shah@cricmail.in", "", "test"),
        SearchHit("Priya Mehta - Accountant | LinkedIn", "https://in.linkedin.com/in/priya-mehta", "Mumbai · Accountant", "", "test"),
    ],
    "site:x.com": [
        SearchHit("Aarav Shah (@aaravshah_cric) / X", "https://x.com/aaravshah_cric", "Cricket fan | Ahmedabad | aarav.shah@cricmail.in", "", "test"),
        SearchHit("Cricket News Live (@cricnewslive) / X", "https://x.com/cricnewslive", "Live cricket news from Ahmedabad", "", "test"),
        SearchHit("A tweet", "https://x.com/someone/status/123", "cricket ahmedabad", "", "test"),
    ],
    "site:instagram.com": [
        SearchHit("Neha Patel (@neha.cricketlover) • Instagram photos and videos", "https://www.instagram.com/neha.cricketlover/",
                  "Cricket lover 🏏 Amdavad. DM for collabs", "", "test"),
    ],
}


class FakeSearch:
    available = True
    backend = "fake"
    calls = 0

    def __init__(self):
        import httpx
        self.client = httpx.AsyncClient()

    async def search(self, q, country_code=None, num=None):
        for prefix, hits in FIXTURES.items():
            if q.startswith(prefix):
                return hits
        return []


def make_client():
    s = Settings(llm_provider="none", enrich_websites=False, serper_api_key="x")
    svc = ProspectService(s)
    fake = FakeSearch()
    svc.search = fake
    for pl in svc.platforms:
        pl.search = fake
    main._service = svc
    return TestClient(main.app)


def test_discovery_end_to_end():
    client = make_client()
    r = client.post("/prospect-discovery", json={"query": "Cricket lovers in Ahmedabad India"})
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True and set(body) >= {"success", "query", "total_prospects", "prospects"}
    names = [p["name"] for p in body["prospects"]]
    assert "Aarav Shah" in names and "Neha Patel" in names
    assert "Priya Mehta" not in names            # wrong interest/location
    assert "Cricket News Live" not in names      # media account for a fan audience
    aarav = next(p for p in body["prospects"] if p["name"] == "Aarav Shah")
    platforms = [l["platform"] for l in aarav["social_link"]]
    assert platforms.count("LinkedIn") == 1 and platforms.count("X") == 1   # merged via shared published email
    assert {"platform": "Email", "link": "mailto:aarav.shah@cricmail.in"} in aarav["social_link"]
    assert body["total_prospects"] == len(body["prospects"])


def test_invalid_query():
    client = make_client()
    r = client.post("/prospect-discovery", json={"query": "hello"})
    assert r.status_code == 422 and r.json()["success"] is False
    r = client.post("/prospect-discovery", json={"query": "something random without place"})
    assert r.status_code == 422 and r.json()["success"] is False


def test_debug_mode_exposes_evidence():
    client = make_client()
    r = client.post("/prospect-discovery?debug=true", json={"query": "Cricket lovers in Ahmedabad India"})
    body = r.json()
    assert body["parsed_query"]["location"]["city"] == "Ahmedabad"
    assert all("evidence" in p for p in body["prospects"])
    assert any(s["platform"] == "YouTube" for s in body["platforms"])
