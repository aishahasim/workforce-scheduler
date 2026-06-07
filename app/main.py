"""
Main FastAPI application.
"""

import logging
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes.routes import router
from app.core.config import get_settings
from app.core.database import create_tables

settings = get_settings()

# ── Structured logging ────────────────────────────────────────────────────────
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer() if settings.debug else structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(settings.log_level)),
    logger_factory=structlog.PrintLoggerFactory(),
)

logger = structlog.get_logger()


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting workforce scheduler", version=settings.app_version)
    if settings.environment == "development":
        await create_tables()
        logger.info("Database tables verified")
    yield
    logger.info("Shutting down")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="""
## Responsible AI Workforce Scheduling System

This API powers an AI-driven workforce scheduler that:
- Parses natural-language scheduling constraints (NLP)
- Solves scheduling problems using a hybrid OR-Tools + LLM engine
- Audits every schedule for demographic bias (Responsible AI)
- Generates plain-English explanations for every assignment (XAI)

### Key endpoints
- `POST /api/v1/schedules` — create and solve a schedule
- `GET /api/v1/schedules/{id}/audit` — view fairness audit report
- `POST /api/v1/constraints/parse` — preview how a constraint will be parsed
    """,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ────────────────────────────────────────────────────────────────────
app.include_router(router, prefix=settings.api_prefix)


# ── Exception handlers ────────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error("Unhandled exception", error=str(exc), path=str(request.url))
    return JSONResponse(
        status_code=500,
        content={"success": False, "message": "Internal server error", "data": None},
    )
