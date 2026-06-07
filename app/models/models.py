"""
Core data models.

Design decisions for Responsible AI:
- Employee stores protected attributes (gender, age_group, department) so the
  fairness auditor can compute group-level disparity metrics.
- Every Schedule has a corresponding AuditLog entry that records fairness scores
  and per-decision XAI explanations as structured JSON.
- Constraint rows are versioned so we can replay exactly what rules produced a
  given schedule — essential for explainability audits.
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def _uuid() -> str:
    return str(uuid.uuid4())


# ── Employee ──────────────────────────────────────────────────────────────────

class Employee(Base):
    __tablename__ = "employees"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    employee_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    role: Mapped[str] = mapped_column(String(128), nullable=False)
    department: Mapped[str] = mapped_column(String(128), nullable=False)

    # Protected attributes — used only for fairness auditing, NOT as optimiser inputs
    gender: Mapped[str | None] = mapped_column(String(64), nullable=True)
    age_group: Mapped[str | None] = mapped_column(String(32), nullable=True)  # e.g. "25-34"

    # Availability / preferences (stored as JSON for flexibility)
    preferred_shifts: Mapped[list[str]] = mapped_column(JSON, default=list)
    unavailable_dates: Mapped[list[str]] = mapped_column(JSON, default=list)

    max_hours_per_week: Mapped[int] = mapped_column(Integer, default=40)
    min_hours_per_week: Mapped[int] = mapped_column(Integer, default=0)

    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    # Relationships
    assignments: Mapped[list["ShiftAssignment"]] = relationship(back_populates="employee")

    def __repr__(self) -> str:
        return f"<Employee {self.employee_code}: {self.name} ({self.role})>"


# ── Shift ─────────────────────────────────────────────────────────────────────

class Shift(Base):
    __tablename__ = "shifts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(128), nullable=False)  # e.g. "Night Shift Mon"
    shift_type: Mapped[str] = mapped_column(
        Enum("morning", "afternoon", "night", "on_call", name="shift_type_enum"),
        nullable=False,
    )
    date: Mapped[str] = mapped_column(String(10), nullable=False)   # ISO: YYYY-MM-DD
    start_time: Mapped[str] = mapped_column(String(5), nullable=False)   # HH:MM
    end_time: Mapped[str] = mapped_column(String(5), nullable=False)
    duration_hours: Mapped[float] = mapped_column(Float, nullable=False)
    required_role: Mapped[str] = mapped_column(String(128), nullable=False)
    required_headcount: Mapped[int] = mapped_column(Integer, default=1)

    # Quality score used in fairness analysis — higher = better shift
    # (e.g. morning weekday = 1.0, night/weekend = 0.4)
    desirability_score: Mapped[float] = mapped_column(Float, default=0.7)

    assignments: Mapped[list["ShiftAssignment"]] = relationship(back_populates="shift")

    def __repr__(self) -> str:
        return f"<Shift {self.name} on {self.date} ({self.shift_type})>"


# ── Schedule ──────────────────────────────────────────────────────────────────

class Schedule(Base):
    __tablename__ = "schedules"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    period_start: Mapped[str] = mapped_column(String(10), nullable=False)
    period_end: Mapped[str] = mapped_column(String(10), nullable=False)

    status: Mapped[str] = mapped_column(
        Enum("pending", "solving", "solved", "failed", "archived", name="schedule_status_enum"),
        default="pending",
    )
    solver_status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    objective_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    solve_time_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Serialised request — what the user originally asked for
    raw_request: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Parsed constraints snapshot at solve time (for auditability)
    constraint_snapshot: Mapped[Any] = mapped_column(JSON, default=dict)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    solved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    assignments: Mapped[list["ShiftAssignment"]] = relationship(back_populates="schedule")
    audit_log: Mapped["AuditLog | None"] = relationship(back_populates="schedule", uselist=False)
    constraints: Mapped[list["ScheduleConstraint"]] = relationship(back_populates="schedule")

    def __repr__(self) -> str:
        return f"<Schedule {self.name} [{self.period_start}→{self.period_end}] {self.status}>"


# ── ShiftAssignment ───────────────────────────────────────────────────────────

class ShiftAssignment(Base):
    """Junction table: which employee is assigned to which shift in which schedule."""
    __tablename__ = "shift_assignments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    schedule_id: Mapped[str] = mapped_column(ForeignKey("schedules.id"), nullable=False)
    employee_id: Mapped[str] = mapped_column(ForeignKey("employees.id"), nullable=False)
    shift_id: Mapped[str] = mapped_column(ForeignKey("shifts.id"), nullable=False)

    # XAI: the explanation for *why* this person was assigned this shift
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    # SHAP-style constraint contribution scores (JSON dict: constraint_id → weight)
    constraint_contributions: Mapped[Any] = mapped_column(JSON, default=dict)

    schedule: Mapped["Schedule"] = relationship(back_populates="assignments")
    employee: Mapped["Employee"] = relationship(back_populates="assignments")
    shift: Mapped["Shift"] = relationship(back_populates="assignments")


# ── Constraint ────────────────────────────────────────────────────────────────

class ScheduleConstraint(Base):
    """
    A parsed scheduling rule. Created by the NLP parser from free-text input.
    The 'parameters' JSON field holds the structured, solver-ready representation.
    """
    __tablename__ = "schedule_constraints"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    schedule_id: Mapped[str] = mapped_column(ForeignKey("schedules.id"), nullable=False)

    # Original natural-language text from the user
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    # Human-readable parsed summary (LLM confirms its interpretation)
    parsed_summary: Mapped[str] = mapped_column(Text, nullable=False)

    constraint_type: Mapped[str] = mapped_column(
        Enum(
            "no_consecutive_shifts",
            "min_rest_hours",
            "max_shifts_per_week",
            "role_requirement",
            "preference",
            "fairness",
            "custom",
            name="constraint_type_enum",
        ),
        nullable=False,
    )
    is_hard: Mapped[bool] = mapped_column(Boolean, default=True)
    # Structured parameters for the solver
    parameters: Mapped[Any] = mapped_column(JSON, default=dict)

    # Confidence of the NLP parser (0–1)
    parse_confidence: Mapped[float] = mapped_column(Float, default=1.0)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    schedule: Mapped["Schedule"] = relationship(back_populates="constraints")


# ── AuditLog ──────────────────────────────────────────────────────────────────

class AuditLog(Base):
    """
    Responsible AI audit record for a completed schedule.
    Stores fairness metrics, bias flags, and the overall RAI assessment.
    This table is the primary deliverable for the 'Responsible AI' component.
    """
    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    schedule_id: Mapped[str] = mapped_column(
        ForeignKey("schedules.id"), unique=True, nullable=False
    )

    # ── Fairness metrics ─────────────────────────────────────────────────────
    # Overall score 0–1 (1 = perfectly fair)
    overall_fairness_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Per-attribute disparity dict: {"gender": 0.03, "age_group": 0.12, ...}
    disparity_scores: Mapped[Any] = mapped_column(JSON, default=dict)
    # Which attributes exceed the fairness threshold
    bias_flags: Mapped[list[str]] = mapped_column(JSON, default=list)

    # ── Distribution metrics ──────────────────────────────────────────────────
    night_shift_distribution: Mapped[Any] = mapped_column(JSON, default=dict)
    weekend_shift_distribution: Mapped[Any] = mapped_column(JSON, default=dict)
    avg_desirability_by_group: Mapped[Any] = mapped_column(JSON, default=dict)

    # ── XAI summary ───────────────────────────────────────────────────────────
    # LLM-generated plain-English audit narrative
    audit_narrative: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Top constraint violations or tensions
    constraint_tension_report: Mapped[Any] = mapped_column(JSON, default=list)

    # ── Meta ──────────────────────────────────────────────────────────────────
    audited_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    auditor_version: Mapped[str] = mapped_column(String(32), default="1.0.0")

    schedule: Mapped["Schedule"] = relationship(back_populates="audit_log")

    def __repr__(self) -> str:
        return (
            f"<AuditLog schedule={self.schedule_id} "
            f"fairness={self.overall_fairness_score:.2f} "
            f"flags={self.bias_flags}>"
        )
