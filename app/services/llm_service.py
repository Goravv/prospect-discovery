"""Provider-agnostic JSON-mode LLM client (Anthropic, Gemini, OpenAI) over plain HTTPX.

* One primary provider + automatic fallback to any other configured provider.
* Every call asks for strict JSON and is parsed/validated by the caller with Pydantic.
* Token usage is logged so per-request cost can be measured, not just estimated.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

import httpx

from app.config import Settings, get_settings

log = logging.getLogger("llm")


@dataclass
class LLMResult:
    data: dict
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int


def _extract_json(text: str) -> Optional[dict]:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        val = json.loads(text)
        return val if isinstance(val, dict) else {"items": val}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


class LLMService:
    def __init__(self, settings: Settings | None = None, client: httpx.AsyncClient | None = None) -> None:
        self.s = settings or get_settings()
        self.client = client or httpx.AsyncClient(timeout=self.s.llm_timeout)
        self.providers = self._provider_order()

    def _provider_order(self) -> list[str]:
        keys = {
            "anthropic": self.s.anthropic_api_key,
            "gemini": self.s.gemini_api_key,
            "openai": self.s.openai_api_key,
        }
        if self.s.llm_provider == "none":
            return []
        configured = [p for p in ("anthropic", "gemini", "openai") if keys[p]]
        if self.s.llm_provider in keys and keys[self.s.llm_provider]:
            configured.remove(self.s.llm_provider)
            configured.insert(0, self.s.llm_provider)
        return configured

    @property
    def available(self) -> bool:
        return bool(self.providers)

    def model_name(self, provider: str) -> str:
        return {"anthropic": self.s.anthropic_model, "gemini": self.s.gemini_model, "openai": self.s.openai_model}[provider]

    async def complete_json(self, system: str, user: str, max_tokens: int = 800) -> Optional[LLMResult]:
        for provider in self.providers:
            start = time.perf_counter()
            data = None
            for attempt in range(3):
                try:
                    data, tin, tout = await getattr(self, f"_{provider}")(system, user, max_tokens)
                    break
                except httpx.HTTPStatusError as exc:
                    code = exc.response.status_code
                    if code in (429, 500, 502, 503, 504) and attempt < 2:
                        ra = exc.response.headers.get("retry-after", "")
                        wait = min(float(ra), 8.0) if ra.replace(".", "", 1).isdigit() else 1.5 * (attempt + 1)
                        log.warning("LLM provider %s HTTP %s, retrying in %.1fs", provider, code, wait)
                        await asyncio.sleep(wait)
                        continue
                    log.warning("LLM provider %s failed: HTTP %s", provider, code)
                    break
                except Exception as exc:  # network, bad payload -> next provider
                    log.warning("LLM provider %s failed: %s", provider, type(exc).__name__)
                    break
            else:
                continue
            if data is None:
                log.warning("LLM provider %s returned non-JSON output", provider)
                continue
            res = LLMResult(data, provider, self.model_name(provider), tin, tout, int((time.perf_counter() - start) * 1000))
            log.info("llm provider=%s model=%s in=%d out=%d latency_ms=%d", res.provider, res.model, tin, tout, res.latency_ms)
            return res
        return None

    # ---- providers -------------------------------------------------------

    async def _anthropic(self, system: str, user: str, max_tokens: int):
        r = await self.client.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.s.anthropic_api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={
                "model": self.s.anthropic_model,
                "max_tokens": max_tokens,
                "system": system + "\nRespond with a single JSON object only. No prose, no markdown.",
                "messages": [{"role": "user", "content": user}],
            },
        )
        r.raise_for_status()
        body = r.json()
        text = "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text")
        usage = body.get("usage", {})
        return _extract_json(text), usage.get("input_tokens", 0), usage.get("output_tokens", 0)

    async def _gemini(self, system: str, user: str, max_tokens: int):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.s.gemini_model}:generateContent"
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "maxOutputTokens": max_tokens,
                "thinkingConfig": {"thinkingLevel": "minimal"},
            },
        }
        headers = {"x-goog-api-key": self.s.gemini_api_key}
        r = await self.client.post(url, headers=headers, json=payload)
        if r.status_code == 400:  # older models don't accept thinkingLevel
            payload["generationConfig"].pop("thinkingConfig", None)
            r = await self.client.post(url, headers=headers, json=payload)
        r.raise_for_status()
        body = r.json()
        parts = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = body.get("usageMetadata", {})
        out_tokens = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        return _extract_json(text), usage.get("promptTokenCount", 0), out_tokens

    async def _openai(self, system: str, user: str, max_tokens: int):
        payload: dict[str, Any] = {
            "model": self.s.openai_model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},
            "max_completion_tokens": max_tokens * 2,
            "reasoning_effort": "minimal",
        }
        headers = {"Authorization": f"Bearer {self.s.openai_api_key}"}
        url = "https://api.openai.com/v1/chat/completions"
        r = await self.client.post(url, headers=headers, json=payload)
        if r.status_code == 400:  # non-reasoning models reject reasoning_effort
            payload.pop("reasoning_effort", None)
            r = await self.client.post(url, headers=headers, json=payload)
        r.raise_for_status()
        body = r.json()
        text = body["choices"][0]["message"].get("content") or ""
        usage = body.get("usage", {})
        return _extract_json(text), usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
