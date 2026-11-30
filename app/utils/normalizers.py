"""URL / name / text normalisation helpers. Pure functions, no I/O."""
from __future__ import annotations

import re
import unicodedata
from typing import Optional
from urllib.parse import parse_qs, unquote, urlparse, urlunparse

# Profile URL patterns per platform. Group "h" captures the handle / slug.
PROFILE_PATTERNS: dict[str, re.Pattern] = {
    "LinkedIn": re.compile(r"^https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/(?P<h>[A-Za-z0-9\-_%]{3,100})/?$", re.I),
    "X": re.compile(r"^https?://(?:www\.|mobile\.)?(?:x|twitter)\.com/(?P<h>[A-Za-z0-9_]{1,15})/?$", re.I),
    "Instagram": re.compile(r"^https?://(?:www\.)?instagram\.com/(?P<h>[A-Za-z0-9_.]{1,30})/?$", re.I),
    "Threads": re.compile(r"^https?://(?:www\.)?threads\.(?:net|com)/@(?P<h>[A-Za-z0-9_.]{1,30})/?$", re.I),
    "Facebook": re.compile(r"^https?://(?:www\.|m\.|web\.)?facebook\.com/(?P<h>[A-Za-z0-9.\-]{5,80})/?$", re.I),
    "YouTube": re.compile(r"^https?://(?:www\.|m\.)?youtube\.com/(?:(?P<h>@[A-Za-z0-9_.\-]{3,30})|channel/(?P<cid>UC[A-Za-z0-9_\-]{22}))/?$", re.I),
}

# Path segments that look like handles but are not profiles.
RESERVED = {
    "X": {"home", "explore", "search", "i", "hashtag", "intent", "share", "settings", "login", "signup", "tos", "privacy", "messages", "notifications"},
    "Instagram": {"p", "reel", "reels", "explore", "stories", "accounts", "about", "developer", "tv", "direct", "legal"},
    "Facebook": {"groups", "events", "pages", "watch", "marketplace", "login", "sharer", "share", "story.php", "photo.php", "profile.php",
                 "permalink.php", "help", "policies", "gaming", "hashtag", "public", "people", "search", "reel", "videos"},
    "LinkedIn": set(),
    "Threads": set(),
    "YouTube": set(),
}

# Post URLs that carry the author's handle in the path. The author profile is derived from the
# URL itself (not guessed); the post URL is kept as source evidence.
POST_PATTERNS: dict[str, tuple[re.Pattern, str]] = {
    "X": (re.compile(r"^https?://(?:www\.|mobile\.)?(?:x|twitter)\.com/(?P<h>[A-Za-z0-9_]{1,15})/status/\d+", re.I), "https://x.com/{h}"),
    "Threads": (re.compile(r"^https?://(?:www\.)?threads\.(?:net|com)/@(?P<h>[A-Za-z0-9_.]{1,30})/post/", re.I), "https://www.threads.net/@{h}"),
    "Instagram": (re.compile(r"^https?://(?:www\.)?instagram\.com/(?P<h>[A-Za-z0-9_.]{1,30})/(?:p|reel)/", re.I), "https://www.instagram.com/{h}"),
}

TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "igshid", "fbclid", "gclid", "ref", "ref_src", "s", "t", "hl"}


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def norm_text(text: str) -> str:
    """Lower-case, accent-free, single-spaced text for keyword matching."""
    text = strip_accents(text or "").lower()
    text = re.sub(r"[^\w@.+#\- ]+", " ", text)
    return " ".join(text.split())


def clean_url(url: str) -> str:
    """Canonicalise a URL: https, no tracking params, no fragment, no trailing slash, lower host."""
    url = url.strip()
    if url.startswith("//"):
        url = "https:" + url
    p = urlparse(url)
    if not p.scheme:
        p = urlparse("https://" + url)
    host = p.netloc.lower()
    if host.startswith("m.") and ("facebook" in host or "youtube" in host):
        host = "www." + host[2:]
    if host in {"twitter.com", "www.twitter.com", "mobile.twitter.com", "www.x.com", "mobile.x.com"}:
        host = "x.com"
    if host.endswith("linkedin.com"):
        host = "www.linkedin.com"  # collapse country subdomains (in.linkedin.com, uk.linkedin.com)
    if host == "threads.com" or host == "www.threads.com":
        host = "www.threads.net"
    query = "&".join(
        f"{k}={v[0]}" for k, v in parse_qs(p.query).items() if k.lower() not in TRACKING_PARAMS
    )
    path = unquote(p.path).rstrip("/") or "/"
    return urlunparse(("https", host, path, "", query, ""))


def match_profile(url: str) -> Optional[tuple[str, str]]:
    """Return (platform, handle) if url is a person/brand *profile* URL, else None."""
    url = clean_url(url)
    for platform, pat in PROFILE_PATTERNS.items():
        m = pat.match(url)
        if not m:
            continue
        handle = m.groupdict().get("h") or m.groupdict().get("cid") or ""
        if handle.lower().lstrip("@") in RESERVED.get(platform, set()):
            return None
        return platform, handle
    return None


def match_post_author(url: str) -> Optional[tuple[str, str, str]]:
    """For a post URL that embeds its author's handle, return (platform, handle, author_profile_url)."""
    for platform, (pat, template) in POST_PATTERNS.items():
        m = pat.match(url.strip())
        if m:
            h = m.group("h")
            if h.lower() in RESERVED.get(platform, set()):
                return None
            return platform, h, template.format(h=h)
    return None


def norm_handle(handle: Optional[str]) -> str:
    if not handle:
        return ""
    h = handle.lower().lstrip("@")
    h = re.sub(r"-[0-9a-f]{6,}$", "", h)  # linkedin slug suffix "john-doe-4a7b1c22"
    return re.sub(r"[^a-z0-9]", "", h)


def norm_name(name: str) -> str:
    name = strip_accents(name or "").lower()
    name = re.sub(r"\(.*?\)|\[.*?\]", " ", name)
    name = re.sub(r"\b(mr|mrs|ms|dr|prof|official|the)\b\.?", " ", name)
    name = re.sub(r"[^a-z ]", " ", name)
    return " ".join(name.split())


# Separators used in search result titles: "Jane Doe - Founder - Acme | LinkedIn"
_TITLE_SPLIT = re.compile(r"\s+[\-|–—•·:/]\s+|\s+\|\s*|\s+on\s+(?:Instagram|Threads|X|Twitter)\b", re.I)


def name_from_title(title: str, platform: str) -> str:
    """Best-effort display name from a search-result title. Returns '' if it looks generic."""
    t = (title or "").strip()
    t = re.sub(r"\s*\(@[^)]*\)", "", t)                      # "Jane (@jane)"
    t = re.sub(r"\s*@\w[\w.]*", "", t)
    first = _TITLE_SPLIT.split(t)[0].strip(" -|•·")
    first = re.sub(r"\s*(Instagram photos and videos|LinkedIn|Facebook|YouTube|on X|Threads)$", "", first, flags=re.I).strip()
    generic = {"", "login", "log in", "sign up", "facebook", "instagram", "linkedin", "x", "youtube", "threads", "home", "profile"}
    if first.lower() in generic or len(first) > 80 or len(first) < 2:
        return ""
    return first


def clean_display_name(name: str) -> str:
    """Drop invisible format chars (RLM/LRM/zero-width), emoji/symbols and stray punctuation at the edges."""
    name = "".join(ch for ch in name if unicodedata.category(ch) not in {"Cf", "Cc", "Co", "Cs"})
    name = "".join(ch if unicodedata.category(ch) not in {"So", "Sk", "Sm"} else " " for ch in name)
    name = " ".join(name.split()).strip(" -|•·,.:;_(")
    return name
