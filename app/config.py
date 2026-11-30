"""Application settings, loaded from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache


def _load_dotenv(path: str = ".env") -> None:
    """Tiny .env loader so we don't need python-dotenv. Existing env vars win."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            value = value.split(" #", 1)[0]  # allow inline comments
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- LLM ---
    llm_provider: str = "auto"  # auto | anthropic | gemini | openai | none
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-haiku-5-5"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    openai_api_key: str = ""
    openai_model: str = "gpt-5-mini"
    llm_timeout: float = 20.0
    llm_relevance_enabled: bool = True

    # --- Search / platform APIs ---
    search_provider: str = "auto"  # auto | serper | brave | google_cse
    serper_api_key: str = ""
    brave_api_key: str = ""
    google_cse_api_key: str = ""
    google_cse_cx: str = ""
    youtube_api_key: str = ""

    # --- Behaviour ---
    results_per_query: int = 10
    max_prospects: int = 25
    min_relevance: float = 0.55
    http_timeout: float = 10.0
    max_concurrency: int = 6
    cache_ttl_seconds: int = 3600
    enrich_websites: bool = True
    max_website_fetches: int = 6
    include_phone_links: bool = True
    enabled_platforms: tuple[str, ...] = field(default_factory=tuple)
    user_agent: str = "ProspectDiscoveryBot/1.0 (+https://github.com/; contact: admin@example.com)"


@lru_cache
def get_settings() -> Settings:
    _load_dotenv()
    env = os.getenv
    platforms = tuple(p.strip().lower() for p in env("ENABLED_PLATFORMS", "").split(",") if p.strip())
    return Settings(
        llm_provider=env("LLM_PROVIDER", "auto").lower(),
        anthropic_api_key=env("ANTHROPIC_API_KEY", ""),
        anthropic_model=env("ANTHROPIC_MODEL", "claude-haiku-5-5"),
        gemini_api_key=env("GEMINI_API_KEY", ""),
        gemini_model=env("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        openai_api_key=env("OPENAI_API_KEY", ""),
        openai_model=env("OPENAI_MODEL", "gpt-5-mini"),
        llm_timeout=float(env("LLM_TIMEOUT", "20")),
        llm_relevance_enabled=_bool("LLM_RELEVANCE_ENABLED", True),
        search_provider=env("SEARCH_PROVIDER", "auto").lower(),
        serper_api_key=env("SERPER_API_KEY", ""),
        brave_api_key=env("BRAVE_API_KEY", ""),
        google_cse_api_key=env("GOOGLE_CSE_API_KEY", ""),
        google_cse_cx=env("GOOGLE_CSE_CX", ""),
        youtube_api_key=env("YOUTUBE_API_KEY", ""),
        results_per_query=int(env("RESULTS_PER_QUERY", "10")),
        max_prospects=int(env("MAX_PROSPECTS", "25")),
        min_relevance=float(env("MIN_RELEVANCE", "0.55")),
        http_timeout=float(env("HTTP_TIMEOUT", "10")),
        max_concurrency=int(env("MAX_CONCURRENCY", "6")),
        cache_ttl_seconds=int(env("CACHE_TTL_SECONDS", "3600")),
        enrich_websites=_bool("ENRICH_WEBSITES", True),
        max_website_fetches=int(env("MAX_WEBSITE_FETCHES", "6")),
        include_phone_links=_bool("INCLUDE_PHONE_LINKS", True),
        enabled_platforms=platforms,
        user_agent=env("USER_AGENT", Settings.user_agent),
    )
