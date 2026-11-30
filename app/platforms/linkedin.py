"""LinkedIn: public /in/ profiles discovered through an authorised search API.

LinkedIn's official APIs do not offer people search to third parties and scraping logged-in pages
violates its User Agreement, so we only use title/snippet data that the search engine indexed
from *public* profiles. We never fetch linkedin.com pages directly.
"""
from app.platforms.base import Platform


class LinkedInPlatform(Platform):
    name = "LinkedIn"
    site_filter = "site:linkedin.com/in"
