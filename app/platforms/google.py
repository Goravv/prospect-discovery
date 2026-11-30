"""Google: open-web *discovery* only. Never a source of final records by itself.

Profile URLs it surfaces are routed to the owning platform parser; other pages (personal sites,
business "about/contact" pages) are queued for website enrichment, which can link several
profiles + published contacts to one entity.
"""
from app.platforms.base import DiscoveryOutput, Platform, hit_to_candidate
from app.schemas import ParsedQuery
from app.services.query_service import primary_interest_phrase, role_phrase, search_location_phrase

NOISY_DOMAINS = (
    "wikipedia.org", "youtube.com/watch", "reddit.com", "quora.com", "yelp.", "tripadvisor.", "indeed.", "glassdoor.",
    "news", "espn.", "nytimes.", "washingtonpost.", "bbc.", "timesofindia.", "clutch.co", "upcity.", "crunchbase.com",
    "zomato.", "justdial.", "amazon.", "eventbrite.", "meetup.com", "tiktok.com", "pinterest.", "linkedin.com/pulse",
    "linkedin.com/company", "linkedin.com/posts", "facebook.com/groups", "maps.google", "google.com",
)


class GooglePlatform(Platform):
    name = "Google"
    produces_profiles = False

    def build_queries(self, p: ParsedQuery) -> list[str]:
        role = role_phrase(p) or ""
        kw = primary_interest_phrase(p)
        loc = search_location_phrase(p)
        qs = [f'"{kw}" {role} {loc}']
        if p.is_business_audience:
            qs.append(f'"{kw}" {loc} "about us" {role}')
        return [" ".join(q.split()) for q in qs]

    async def discover(self, p: ParsedQuery) -> DiscoveryOutput:
        out = DiscoveryOutput()
        for q in self.build_queries(p):
            for hit in await self.search.search(q, p.country_code):
                cand = hit_to_candidate(hit)
                if cand:
                    out.candidates.append(cand)  # routed: its platform field is LinkedIn/X/...
                elif not any(d in hit.link.lower() for d in NOISY_DOMAINS):
                    out.hub_hits.append(hit)
        return out
