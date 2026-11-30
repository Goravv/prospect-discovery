"""Facebook: public Pages / profiles via search API (the Graph API Pages Search endpoint is restricted
to approved apps). Groups, events, posts and photos are filtered out by URL pattern."""
from app.platforms.base import Platform


class FacebookPlatform(Platform):
    name = "Facebook"
    site_filter = "site:facebook.com"
