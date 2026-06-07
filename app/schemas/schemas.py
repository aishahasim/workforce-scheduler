"""
Pydantic v2 schemas for API request/response validation.
Kept separate from SQLAlchemy models to maintain clean separation of concerns.
"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ── Base ──────────────────────────────────────────────────────────────────────

class APIResponse(BaseModel):
    """Standard envelope for all API responses."""
    success: bool = True
    message: str = "OK"
    data: Any = None


# ── Employee ──────────────────────────────────────────────────────────────────

class EmployeeCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    employee_code: str = Field(..., min_length=1, max_length=64)
    role: str
    department: str
    gender: str | None = None
    age_group: str | None = None
    preferred_shifts: list[str] = Field(default_factory=list)
    unavailable_dates: list[str] = Field(default_factory=list)
    max_hours_per_week: int = Field(default=40, ge=0, le=80)
    min_hours_per_week: int = Field(default=0, ge=0)


class EmployeeRead(EmployeeCreate):
    model_config = ConfigDict(from_attributes=True)
    id: str
    is_active: bool
    created_at: datetime


# ── Shift ─────────────────────────────────────────────────────────────────────

class ShiftCreate(BaseModel):
    name: str
    shift_type: str = Field(..., pattern="^(morning|afternoon|night|on_call)$")
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    start_time: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    end_time: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    duration_hours: float = Field(..., gt=0, le=24)
    required_role: str
    required_headcount: int = Field(default=1, ge=1)
    desirability_score: float = Field(default=0.7, ge=0.0, le=1.0)


class ShiftRead(ShiftCreate):
    model_config = ConfigDict(from_attributes=True)
    id: str


# ── Constraints ───────────────────────────────────────────────────────────────

class ConstraintCreate(BaseModel):
    """Sent by the user when they type a natural-language rule."""
    raw_text: str = Field(..., min_length=3, max_length=1000)


class ConstraintRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    raw_text: str
    parsed_summary: str
    constraint_type: str
    is_hard: bool
    parameters: dict[str, Any]
    parse_confidence: float
    created_at: datetime


# ── Schedule ──────────────────────────────────────────────────────────────────

class ScheduleRequest(BaseModel):
    """
    The main input to the scheduling system.
    Users describe their problem in natural language — constraints get parsed by the NLP layer.
    """
    name: str = Field(..., min_length=1, max_length=255)
    period_start: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    period_end: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    # Free-text constraints (each will be parsed by the NLP service)
    constraint_texts: list[str] = Field(default_factory=list)
    # IDs of employees and shifts to include (if not provided, uses all active)
    employee_ids: list[str] | None = None
    shift_ids: list[str] | None = None
    # Optional: additional free-text context for the solver
    additional_context: str | None = None

    @field_validator("period_end")
    @classmethod
    def end_after_start(cls, v: str, info: Any) -> str:
        start = info.data.get("period_start")
        if start and v < start:
            raise ValueError("period_end must be after period_start")
        return v


class AssignmentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    employee_id: str
    shift_id: str
    explanation: str | None


class ScheduleRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    period_start: str
    period_end: str
    status: str
    solver_status: str | None
    objective_value: float | None
    solve_time_seconds: float | None
    created_at: datetime
    solved_at: datetime | None
    assignments: list[AssignmentRead] = Field(default_factory=list)
    constraints: list[ConstraintRead] = Field(default_factory=list)


# ── Audit ─────────────────────────────────────────────────────────────────────

class AuditLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    schedule_id: str
    overall_fairness_score: float | None
    disparity_scores: dict[str, float]
    bias_flags: list[str]
    night_shift_distribution: dict[str, Any]
    weekend_shift_distribution: dict[str, Any]
    avg_desirability_by_group: dict[str, Any]
    audit_narrative: str | None
    constraint_tension_report: list[Any]
    audited_at: datetime
    auditor_version: str


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    environment: str
    db_connected: bool
    llm_available: bool
