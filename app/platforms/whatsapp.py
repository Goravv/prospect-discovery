"""WhatsApp: only *publicly published* click-to-chat links (wa.me / api.whatsapp.com) are used.

There is no WhatsApp directory API. We search for pages that publish a wa.me link for the target
interest + location; the pages are handed to the website enricher which extracts the link from the
HTML and ties it to the business/person that published it. Numbers are never guessed.
"""
from app.platforms.base import Platform
from app.schemas import ParsedQuery
from app.services.query_service import primary_interest_phrase, role_phrase, search_location_phrase


class WhatsAppPlatform(Platform):
    name = "WhatsApp"
    produces_profiles = False

    def build_queries(self, p: ParsedQuery) -> list[str]:
        role = role_phrase(p) if p.is_business_audience else None
        q = f'{primary_interest_phrase(p)} {search_location_phrase(p)} whatsapp "chat with us"' + (f' {role}' if role else "")
        return [q]
