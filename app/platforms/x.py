"""X (Twitter): public profile pages found via search API.

The official X API v2 can look up users, but full-archive/user search requires a paid tier
(Basic/Pro). If X_BEARER_TOKEN support is added later, override `discover()` here.
"""
from app.platforms.base import Platform


class XPlatform(Platform):
    name = "X"
    site_filter = "site:x.com"

    # Tweet permalinks are kept: x.com/<handle>/status/<id> identifies the author, whose profile
    # becomes the candidate (see match_post_author). Search engines index far more posts than profiles.
