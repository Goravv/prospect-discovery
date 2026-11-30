"""Platform registry: the single place to plug in a new platform."""
from __future__ import annotations

from app.config import Settings
from app.platforms.base import Platform
from app.platforms.email import EmailPlatform
from app.platforms.facebook import FacebookPlatform
from app.platforms.google import GooglePlatform
from app.platforms.instagram import InstagramPlatform
from app.platforms.linkedin import LinkedInPlatform
from app.platforms.threads import ThreadsPlatform
from app.platforms.whatsapp import WhatsAppPlatform
from app.platforms.x import XPlatform
from app.platforms.youtube import YouTubePlatform
from app.services.search_service import SearchService


def build_platforms(search: SearchService, s: Settings) -> list[Platform]:
    platforms: list[Platform] = [
        GooglePlatform(search), LinkedInPlatform(search), XPlatform(search), InstagramPlatform(search),
        FacebookPlatform(search), ThreadsPlatform(search), YouTubePlatform(search, s.youtube_api_key),
        WhatsAppPlatform(search), EmailPlatform(search),
    ]
    if s.enabled_platforms:
        platforms = [pl for pl in platforms if pl.name.lower() in s.enabled_platforms]
    return platforms
