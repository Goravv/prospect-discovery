"""Email: only addresses *published* on public pages (bios, contact/about pages).

Addresses are extracted with a strict regex + validation from search snippets and from fetched
public pages (see profile_extraction). We never generate addresses from name patterns.
"""
from app.platforms.base import Platform
from app.schemas import ParsedQuery
from app.services.query_service import primary_interest_phrase, role_phrase, search_location_phrase


class EmailPlatform(Platform):
    name = "Email"
    produces_profiles = False

    def build_queries(self, p: ParsedQuery) -> list[str]:
        role = role_phrase(p) or ""
        kw = primary_interest_phrase(p)
        loc = search_location_phrase(p)
        return [" ".join(f'"{kw}" {role} {loc} "email" "contact"'.split())]
