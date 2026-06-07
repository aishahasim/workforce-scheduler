# Workforce Scheduling Optimization System

> **Responsible AI · NLP Constraint Parsing · OR-Tools + LLM Hybrid · Fairness Auditing · XAI**

[![CI/CD](https://github.com/YOUR_USERNAME/workforce-scheduler/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/workforce-scheduler/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg)](https://fastapi.tiangolo.com)
[![OR-Tools](https://img.shields.io/badge/OR--Tools-9.10-orange.svg)](https://developers.google.com/optimization)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end workforce scheduling system built as a **Responsible AI portfolio project**, demonstrating:

- **NLP constraint parsing** — users describe scheduling rules in plain English, parsed into solver-ready JSON by Claude via LangChain
- **Hybrid optimization** — OR-Tools CP-SAT solver + LLM warm-start hint layer
- **Responsible AI / Fairness auditing** — every schedule is automatically audited for demographic bias (gender, age group, department)
- **Explainable AI** — every assignment comes with a natural-language justification
- **Interactive dashboard** — Plotly Dash visualizing schedule quality, fairness metrics, and utilization
- **Production-ready** — FastAPI backend, PostgreSQL, Docker Compose, GitHub Actions CI/CD, deployed on GCP Cloud Run

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Plotly Dash Dashboard  │  FastAPI (Swagger at /docs)    │
└──────────────────────────────────────┬──────────────────┘
                                       │
              ┌────────────────────────▼────────────────────────┐
              │                 FastAPI Gateway                   │
              │  POST /schedule · GET /audit · POST /constraints  │
              └──┬─────────────┬──────────────┬─────────────────┘
                 │             │              │
        ┌────────▼──┐  ┌───────▼──┐  ┌──────▼──────┐
        │ NLP Parser│  │ Optimizer │  │   RAI Layer  │
        │LangChain  │  │ OR-Tools  │  │Fairness+XAI │
        │ + Claude  │  │ + LLM hint│  │             │
        └─────────┬─┘  └────┬─────┘  └──────┬──────┘
                  └─────────┴───────────────┘
                                │
                    ┌───────────▼───────────┐
                    │   PostgreSQL + Redis   │
                    └───────────────────────┘
```

## Quick Start

### Prerequisites
- Python 3.11+
- Docker + Docker Compose
- An Anthropic API key (get one at [console.anthropic.com](https://console.anthropic.com))

### 1. Clone and configure

```bash
git clone https://github.com/YOUR_USERNAME/workforce-scheduler.git
cd workforce-scheduler
cp .env.example .env
# Edit .env — set ANTHROPIC_API_KEY
```

### 2. Start with Docker Compose

```bash
docker compose up -d
```

Services will be available at:
- **API + Swagger**: http://localhost:8000/docs
- **Dashboard**: http://localhost:8050
- **pgAdmin**: http://localhost:5050 (with `--profile tools`)

### 3. Seed sample data

```bash
docker compose exec api python scripts/seed_data.py
```

### 4. Create your first schedule

```bash
curl -X POST http://localhost:8000/api/v1/schedules \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Week of Feb 5",
    "period_start": "2024-02-05",
    "period_end": "2024-02-11",
    "constraint_texts": [
      "Engineers cannot work two consecutive night shifts",
      "Night shifts must be distributed equally across genders",
      "Every employee needs at least 11 hours rest between shifts"
    ]
  }'
```

### 5. View the fairness audit

```bash
curl http://localhost:8000/api/v1/schedules/{schedule_id}/audit
```

---

## Responsible AI Features

### Fairness Auditing

Every generated schedule is automatically audited for demographic bias across protected attributes (gender, age group, department).

**Metrics computed:**
- Demographic parity: equal share of desirable shifts across groups
- Disparity score: max pairwise gap in average shift desirability
- Night/weekend shift burden distribution
- Overall fairness score (0–1)

**Bias flags** are raised when any group's disparity exceeds the configurable threshold (default 10%).

### Explainable AI (XAI)

Every shift assignment includes a natural-language explanation:

> *"Priya was assigned the Monday morning shift because she holds the required Engineer role, indicated a preference for morning shifts, and the fairness auditor confirmed this distribution is consistent with equitable scheduling across the team."*

Explanations cite:
- Active constraints that influenced the decision
- Role and preference matching
- Fairness considerations

### Design Principles

1. **Protected attributes are audit-only** — never used as solver inputs
2. **Full audit trail** — every constraint, assignment, and fairness metric is persisted
3. **Reproducibility** — constraint snapshots allow replay of any historical schedule
4. **Transparency** — all decisions are justified, all metrics are surfaced

---

## API Reference

Full Swagger docs: http://localhost:8000/docs

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | System health + LLM availability |
| `POST` | `/api/v1/constraints/parse` | Preview NLP constraint parsing |
| `POST` | `/api/v1/employees` | Create an employee |
| `GET` | `/api/v1/employees` | List all employees |
| `POST` | `/api/v1/shifts` | Create a shift |
| `POST` | `/api/v1/schedules` | **Create + solve a schedule** |
| `GET` | `/api/v1/schedules/{id}` | Get schedule + assignments |
| `GET` | `/api/v1/schedules/{id}/audit` | **Fairness audit report** |
| `GET` | `/api/v1/audit/summary` | Aggregate fairness stats |

---

## Development

### Local setup (without Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env  # configure DATABASE_URL for SQLite
uvicorn app.main:app --reload
```

### Running tests

```bash
pytest tests/ -v --cov=app
```

### Project structure

```
workforce-scheduler/
├── app/
│   ├── api/routes/       # FastAPI route handlers
│   ├── core/             # Config, database, logging
│   ├── models/           # SQLAlchemy models
│   ├── schemas/          # Pydantic request/response schemas
│   └── services/
│       ├── nlp/          # LangChain constraint parser
│       ├── optimizer/    # OR-Tools + LLM hybrid solver
│       ├── fairness/     # Responsible AI auditor
│       └── xai/          # Explainability engine
├── dashboard/            # Plotly Dash visualization
├── tests/                # pytest test suite
├── scripts/              # Seed data, utilities
├── migrations/           # Alembic database migrations
└── .github/workflows/    # GitHub Actions CI/CD
```

---

## Deployment

The application deploys to **GCP Cloud Run** (free tier) via GitHub Actions:

1. Push to `main` → CI runs lint + tests
2. Docker image built and pushed to GitHub Container Registry
3. Cloud Run deployment to `asia-southeast1` (Singapore)

Required GitHub secrets:
- `GCP_SA_KEY` — GCP service account JSON
- `ANTHROPIC_API_KEY` — stored in GCP Secret Manager

---

## Technology Stack

| Layer | Technology |
|-------|-----------|
| API | FastAPI 0.111, Uvicorn, Pydantic v2 |
| NLP | LangChain, Claude (Anthropic) |
| Optimization | OR-Tools CP-SAT 9.10 |
| Responsible AI | Custom fairness auditor, Pandas, NumPy |
| Database | PostgreSQL 16, SQLAlchemy 2.0 (async), Alembic |
| Cache/Queue | Redis 7, Celery |
| Visualization | Plotly Dash, dash-bootstrap-components |
| Testing | pytest-asyncio, factory-boy, pytest-cov |
| CI/CD | GitHub Actions, Docker, GCP Cloud Run |

---

## Ethical Considerations

This system was designed with the following responsible AI principles:

- **No automated decisions without human review** — the system surfaces bias flags and explanations; a human approves the final schedule
- **Transparency over accuracy** — when explanation quality degrades (large schedules), the system falls back to deterministic template explanations rather than low-confidence LLM output
- **Minimal data collection** — protected attributes are collected only with consent and used only for audit purposes
- **Auditability** — complete decision logs are retained for regulatory compliance

---

## License

MIT — see [LICENSE](LICENSE)
