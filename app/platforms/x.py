"""X (Twitter): public profile pages found via search API.

The official X API v2 can look up users, but full-archive/user search requires a paid tier
(Basic/Pro). If X_BEARER_TOKEN support is added later, override `discover()` here.
"""
from app.platforms.base import Platform
from app.schemas import ParsedQuery


class XPlatform(Platform):
    name = "X"
    site_filter = "site:x.com"

    def build_queries(self, p: ParsedQuery) -> list[str]:
        # Exclude tweet permalinks so the engine favours profile pages.
        return [q + " -inurl:status" for q in super().build_queries(p)]
