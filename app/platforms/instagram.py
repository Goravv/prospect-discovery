"""Instagram: public profiles via search API (Instagram Graph API only exposes accounts you manage,
and Business Discovery needs a known username, so it can't be used for open discovery)."""
from app.platforms.base import Platform
from app.schemas import ParsedQuery


class InstagramPlatform(Platform):
    name = "Instagram"
    site_filter = "site:instagram.com"

    def build_queries(self, p: ParsedQuery) -> list[str]:
        return [q + " -inurl:/p/ -inurl:/reel/" for q in super().build_queries(p)]
