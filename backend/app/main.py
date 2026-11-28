"""
main.py

Application entry point for the ZentraX AI backend.
Run locally:
    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager

current_dir = os.path.dirname(os.path.abspath(__file__))
app_dir = os.path.dirname(current_dir)
backend_dir = os.path.dirname(app_dir)

for p in (backend_dir, current_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.api import Admin, auth, chat, toolkit, users

logger = logging.getLogger("zentrax.main")
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("startup env=%s", settings.environment)
    try:
        from app.core.feature_generator import FeatureGenerator
        app.state.feature_generator = FeatureGenerator()
    except Exception as exc:
        logger.warning("FeatureGenerator init skipped: %s", exc)

    try:
        from app.services.external_agent import ExternalAgentService
        app.state.external_agent = ExternalAgentService()
        if hasattr(app.state.external_agent, "startup"):
            await app.state.external_agent.startup()
    except Exception as exc:
        logger.warning("ExternalAgentService init skipped: %s", exc)
        app.state.external_agent = None

    yield

    logger.info("shutdown")
    if getattr(app.state, "external_agent", None) and hasattr(app.state.external_agent, "shutdown"):
        await app.state.external_agent.shutdown()


app = FastAPI(
    title="ZentraX AI API",
    description=(
        "Backend API for ZentraX AI — a privacy-first AI platform. "
        "Handles conversation orchestration, authentication, and modular AI tooling."
    ),
    version="1.0.0",
    docs_url="/docs" if str(settings.environment).lower() != "production" else None,
    redoc_url="/redoc" if str(settings.environment).lower() != "production" else None,
    openapi_url="/openapi.json" if str(settings.environment).lower() != "production" else None,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=getattr(settings, "allowed_origins", ["http://localhost:3000"]),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
    max_age=600,
)

# Optional security/compliance middleware — wrapped safely so missing optional
# submodules never prevent the API server from booting.
for mod_path, cls_name, kwargs in [
    ("app.core.sentinel_core", "SentinelCoreMiddleware", {"self_healing": True}),
    ("app.core.compliance_guard", "ComplianceGuardMiddleware", {"regimes": ("gdpr", "ccpa")}),
]:
    try:
        mod = __import__(mod_path, fromlist=[cls_name])
        mw = getattr(mod, cls_name)
        app.add_middleware(mw, **kwargs)
    except Exception as exc:
        logger.warning("Optional middleware %s.%s skipped: %s", mod_path, cls_name, exc)

API_PREFIX = "/api/v1"
app.include_router(auth.router, prefix=API_PREFIX)
app.include_router(chat.router, prefix=API_PREFIX)
app.include_router(users.router, prefix=API_PREFIX)
app.include_router(toolkit.router, prefix=API_PREFIX)
app.include_router(Admin.router, prefix=API_PREFIX)


@app.get("/", tags=["Health"], summary="Root health check")
async def root() -> dict:
    return {"status": "ok", "service": "ZentraX AI API", "version": app.version}


@app.get("/health", tags=["Health"], summary="Liveness/readiness probe")
async def health() -> dict:
    return {"status": "healthy"}


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "unhandled_exception path=%s method=%s error_type=%s",
        request.url.path, request.method, type(exc).__name__,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An unexpected error occurred. Please try again later."},
    )
