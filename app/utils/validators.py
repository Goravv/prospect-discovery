"""Deterministic contact extraction + validation (no LLM, no guessing).

Everything returned here was literally present in public text. We never construct an email
from a name, never "complete" a partial number, and reject obvious placeholders.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional
from urllib.parse import parse_qs, unquote, urlparse

EMAIL_RE = re.compile(r"(?<![\w.+-])([A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24})(?![\w-])")
# International-looking phone numbers: must start with + and country code to avoid guessing.
PHONE_RE = re.compile(r"(?<![\w+])(\+\d{1,3}[\s.\-]?(?:\(?\d{1,4}\)?[\s.\-]?){2,5}\d{2,4})(?!\d)")
WA_RE = re.compile(r"(?:https?://)?(?:wa\.me/|api\.whatsapp\.com/send\?phone=|chat\.whatsapp\.com/)([A-Za-z0-9+%]{6,40})", re.I)

PLACEHOLDER_EMAIL_PARTS = {"example.com", "example.org", "domain.com", "email.com", "yourname", "youremail", "test@", "sentry.io",
                           "wixpress.com", "@2x", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", "noreply", "no-reply"}
FAKE_PHONE_PATTERNS = (re.compile(r"(\d)\1{6,}"), re.compile(r"1234567"))


def valid_email(email: str) -> bool:
    e = email.strip().lower()
    if len(e) > 254 or e.count("@") != 1:
        return False
    local, domain = e.split("@")
    if not local or ".." in e or domain.startswith(".") or domain.endswith(".") or local.endswith("."):
        return False
    if any(p in e for p in PLACEHOLDER_EMAIL_PARTS):
        return False
    tld = domain.rsplit(".", 1)[-1]
    return tld.isalpha() and 2 <= len(tld) <= 24


def extract_emails(text: str) -> list[str]:
    out: list[str] = []
    for m in EMAIL_RE.findall(text or ""):
        e = m.strip(".").lower()
        if valid_email(e) and e not in out:
            out.append(e)
    return out


def normalize_phone(raw: str) -> Optional[str]:
    """Return E.164 (+<digits>) or None. Requires an explicit +country code."""
    raw = unquote(raw).strip()
    has_plus = raw.startswith("+")
    digits = re.sub(r"\D", "", raw)
    if not has_plus and not raw.isdigit():
        return None
    # wa.me numbers are written without '+', but always include the country code.
    if len(digits) < 8 or len(digits) > 15 or digits.startswith("0"):
        return None
    if any(p.search(digits) for p in FAKE_PHONE_PATTERNS):
        return None
    return "+" + digits


def extract_phones(text: str) -> list[str]:
    out: list[str] = []
    for m in PHONE_RE.findall(text or ""):
        p = normalize_phone(m)
        if p and p not in out:
            out.append(p)
    return out


def extract_whatsapp(text: str) -> list[str]:
    """Return canonical WhatsApp links (https://wa.me/<E164 digits> or group invite links)."""
    out: list[str] = []
    for m in WA_RE.finditer(text or ""):
        full = m.group(0).lower()
        token = m.group(1)
        if "chat.whatsapp.com" in full:
            link = f"https://chat.whatsapp.com/{token}"
        else:
            phone = normalize_phone(token)
            if not phone:
                continue
            link = f"https://wa.me/{phone[1:]}"
        if link not in out:
            out.append(link)
    return out


def whatsapp_from_href(href: str) -> Optional[str]:
    href = href.strip()
    if "api.whatsapp.com/send" in href or "whatsapp://send" in href:
        phone = parse_qs(urlparse(href).query).get("phone", [""])[0]
        p = normalize_phone(phone)
        return f"https://wa.me/{p[1:]}" if p else None
    links = extract_whatsapp(href)
    return links[0] if links else None


def dedupe(items: Iterable[str]) -> list[str]:
    seen: list[str] = []
    for i in items:
        if i and i not in seen:
            seen.append(i)
    return seen
