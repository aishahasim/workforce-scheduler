# ── Base ──────────────────────────────────────────────────────────────────────
FROM python:3.11-slim as base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System dependencies for psycopg2, OR-Tools, and Plotly
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*


# ── Development ───────────────────────────────────────────────────────────────
FROM base as development

COPY pyproject.toml .
RUN pip install -e ".[dev]" && pip install asyncpg

COPY . .

EXPOSE 8000 8050


# ── Production build ──────────────────────────────────────────────────────────
FROM base as builder

COPY pyproject.toml .
RUN pip install --upgrade pip && pip install .


# ── Production runtime ────────────────────────────────────────────────────────
FROM python:3.11-slim as production

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENVIRONMENT=production

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd --create-home --shell /bin/bash scheduler
WORKDIR /app
RUN chown scheduler:scheduler /app

COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --chown=scheduler:scheduler . .

USER scheduler

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
