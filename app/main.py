"""FastAPI entrypoint.  Run:  uvicorn app.main:app --host 0.0.0.0 --port 4000"""
from __future__ import annotations

import logging

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.schemas import DiscoveryRequest, DiscoveryResponse
from app.services.prospect_service import ProspectService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
# httpx logs full request URLs at INFO; keep them quiet so no credential can ever reach the logs.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)

app = FastAPI(
    title="AI-Powered Multi-Platform Prospect Discovery API",
    version="1.0.0",
    description="Natural-language query -> public, verified prospect profiles across LinkedIn, X, YouTube, Instagram, "
                "Facebook, Threads, WhatsApp (public links) and published emails. Google is used for discovery only.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_service: ProspectService | None = None


def service() -> ProspectService:
    global _service
    if _service is None:
        _service = ProspectService(get_settings())
    return _service


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    body = await request.body()
    query = ""
    try:
        import json
        query = (json.loads(body or b"{}") or {}).get("query", "") or ""
    except Exception:
        pass
    msg = "; ".join(e.get("msg", "invalid input").replace("Value error, ", "") for e in exc.errors())
    return JSONResponse(status_code=422, content=DiscoveryResponse(
        success=False, query=str(query), total_prospects=0, prospects=[], error=f"Invalid request: {msg}").model_dump(exclude_none=True))


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    logging.getLogger("api").exception("unhandled error")
    return JSONResponse(status_code=500, content={"success": False, "query": "", "total_prospects": 0, "prospects": [],
                                                  "error": "Internal error while discovering prospects."})


@app.post("/prospect-discovery", response_model=DiscoveryResponse, response_model_exclude_none=True)
async def prospect_discovery(req: DiscoveryRequest, debug: bool = Query(False, description="Include evidence, parsed intent and per-platform status")):
    resp = await service().discover(req.query, debug=debug)
    status = 200 if resp.success else (422 if resp.error and resp.error.startswith("Invalid query") else 503)
    return JSONResponse(status_code=status, content=resp.model_dump(exclude_none=True))


@app.get("/health")
async def health():
    s = service()
    return {"status": "ok", "llm_providers": s.llm.providers, "search_backend": s.search.backend,
            "youtube_api": bool(get_settings().youtube_api_key), "platforms": [p.name for p in s.platforms]}


@app.get("/")
async def root():
    return {"name": app.title, "docs": "/docs", "endpoint": "POST /prospect-discovery"}
