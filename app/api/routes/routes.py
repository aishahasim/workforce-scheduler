"""
FastAPI route handlers.
All endpoints follow REST conventions and return the standard APIResponse envelope.
"""

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.database import get_db
from app.models.models import (
    AuditLog, Employee, Schedule, ScheduleConstraint, Shift, ShiftAssignment
)
from app.schemas.schemas import (
    APIResponse, AuditLogRead, ConstraintCreate, ConstraintRead,
    EmployeeCreate, EmployeeRead, ScheduleRead, ScheduleRequest, ShiftCreate, ShiftRead,
)
from app.services.fairness.auditor import FairnessAuditor, get_fairness_auditor
from app.services.nlp.constraint_parser import ConstraintParser, get_constraint_parser
from app.services.optimizer.hybrid_optimizer import (
    EmployeeProfile, HybridOptimizer, ShiftSlot, get_optimizer,
)
from app.services.xai.explainer import XAIEngine, get_xai_engine

logger = logging.getLogger(__name__)

router = APIRouter()


# ── Health ────────────────────────────────────────────────────────────────────

@router.get("/health", tags=["system"])
async def health_check(db: AsyncSession = Depends(get_db)):
    from app.core.config import get_settings
    settings = get_settings()
    db_ok = True
    try:
        await db.execute(select(Employee).limit(1))
    except Exception:
        db_ok = False

    return {
        "status": "ok",
        "version": settings.app_version,
        "environment": settings.environment,
        "db_connected": db_ok,
        "llm_available": bool(settings.anthropic_api_key),
    }


# ── Employees ─────────────────────────────────────────────────────────────────

@router.post("/employees", response_model=APIResponse, status_code=status.HTTP_201_CREATED, tags=["employees"])
async def create_employee(payload: EmployeeCreate, db: AsyncSession = Depends(get_db)):
    emp = Employee(**payload.model_dump())
    db.add(emp)
    await db.flush()
    await db.refresh(emp)
    return APIResponse(message="Employee created", data=EmployeeRead.model_validate(emp))


@router.get("/employees", response_model=APIResponse, tags=["employees"])
async def list_employees(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Employee).where(Employee.is_active == True))
    employees = result.scalars().all()
    return APIResponse(data=[EmployeeRead.model_validate(e) for e in employees])


@router.get("/employees/{employee_id}", response_model=APIResponse, tags=["employees"])
async def get_employee(employee_id: str, db: AsyncSession = Depends(get_db)):
    emp = await db.get(Employee, employee_id)
    if not emp:
        raise HTTPException(status_code=404, detail="Employee not found")
    return APIResponse(data=EmployeeRead.model_validate(emp))


# ── Shifts ────────────────────────────────────────────────────────────────────

@router.post("/shifts", response_model=APIResponse, status_code=status.HTTP_201_CREATED, tags=["shifts"])
async def create_shift(payload: ShiftCreate, db: AsyncSession = Depends(get_db)):
    shift = Shift(**payload.model_dump())
    db.add(shift)
    await db.flush()
    await db.refresh(shift)
    return APIResponse(message="Shift created", data=ShiftRead.model_validate(shift))


@router.get("/shifts", response_model=APIResponse, tags=["shifts"])
async def list_shifts(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Shift))
    shifts = result.scalars().all()
    return APIResponse(data=[ShiftRead.model_validate(s) for s in shifts])


# ── Constraints ───────────────────────────────────────────────────────────────

@router.post("/constraints/parse", response_model=APIResponse, tags=["constraints"])
async def parse_constraint(
    payload: ConstraintCreate,
    parser: ConstraintParser = Depends(get_constraint_parser),
):
    """
    Parse a single natural-language constraint and return the structured result.
    Useful for previewing how the system interprets a rule before creating a schedule.
    """
    parsed = await parser.parse(payload.raw_text)
    return APIResponse(
        message="Constraint parsed",
        data={
            "constraint_type": parsed.constraint_type,
            "is_hard": parsed.is_hard,
            "parsed_summary": parsed.parsed_summary,
            "parameters": parsed.parameters,
            "confidence": parsed.confidence,
            "ambiguities": parsed.ambiguities,
        },
    )


# ── Schedules ─────────────────────────────────────────────────────────────────

@router.post("/schedules", response_model=APIResponse, status_code=status.HTTP_201_CREATED, tags=["schedules"])
async def create_schedule(
    payload: ScheduleRequest,
    db: AsyncSession = Depends(get_db),
    parser: ConstraintParser = Depends(get_constraint_parser),
    optimizer: HybridOptimizer = Depends(get_optimizer),
    auditor: FairnessAuditor = Depends(get_fairness_auditor),
    xai: XAIEngine = Depends(get_xai_engine),
):
    """
    The main scheduling endpoint. Accepts a natural-language schedule request and:
    1. Parses constraints via NLP
    2. Runs the hybrid optimizer
    3. Generates XAI explanations per assignment
    4. Runs the fairness audit
    5. Persists everything to the database
    """
    # ── 1. Create schedule record ─────────────────────────────────────────────
    schedule = Schedule(
        name=payload.name,
        period_start=payload.period_start,
        period_end=payload.period_end,
        status="pending",
        raw_request=payload.model_dump_json(),
    )
    db.add(schedule)
    await db.flush()

    # ── 2. Parse constraints ──────────────────────────────────────────────────
    schedule.status = "solving"
    parsed_constraints = []
    if payload.constraint_texts:
        parsed = await parser.parse_batch(payload.constraint_texts)
        for raw_text, p in zip(payload.constraint_texts, parsed):
            constraint = ScheduleConstraint(
                schedule_id=schedule.id,
                raw_text=raw_text,
                parsed_summary=p.parsed_summary,
                constraint_type=p.constraint_type,
                is_hard=p.is_hard,
                parameters=p.parameters,
                parse_confidence=p.confidence,
            )
            db.add(constraint)
            parsed_constraints.append(p)

    await db.flush()

    # ── 3. Load employees and shifts ──────────────────────────────────────────
    emp_query = select(Employee).where(Employee.is_active == True)
    if payload.employee_ids:
        emp_query = emp_query.where(Employee.id.in_(payload.employee_ids))
    employees_db = (await db.execute(emp_query)).scalars().all()

    shift_query = select(Shift)
    if payload.shift_ids:
        shift_query = shift_query.where(Shift.id.in_(payload.shift_ids))
    else:
        # Filter shifts within the schedule period
        shift_query = shift_query.where(
            Shift.date >= payload.period_start,
            Shift.date <= payload.period_end,
        )
    shifts_db = (await db.execute(shift_query)).scalars().all()

    if not employees_db:
        raise HTTPException(status_code=422, detail="No active employees found")
    if not shifts_db:
        raise HTTPException(status_code=422, detail="No shifts found for the given period")

    # Convert to solver types
    employees = [
        EmployeeProfile(
            id=e.id,
            role=e.role,
            department=e.department,
            preferred_shifts=e.preferred_shifts or [],
            unavailable_dates=e.unavailable_dates or [],
            max_hours_per_week=e.max_hours_per_week,
            min_hours_per_week=e.min_hours_per_week,
        )
        for e in employees_db
    ]
    shifts = [
        ShiftSlot(
            id=s.id,
            shift_type=s.shift_type,
            date=s.date,
            start_time=s.start_time,
            duration_hours=s.duration_hours,
            required_role=s.required_role,
            required_headcount=s.required_headcount,
            desirability_score=s.desirability_score,
        )
        for s in shifts_db
    ]

    # ── 4. Solve ───────────────────────────────────────────────────────────────
    try:
        result = await optimizer.solve(employees, shifts, parsed_constraints)
    except Exception as e:
        schedule.status = "failed"
        logger.exception("Solver failed")
        raise HTTPException(status_code=500, detail=f"Solver error: {e}")

    schedule.status = "solved" if result.status in ("OPTIMAL", "FEASIBLE", "FEASIBLE_MOCK") else "failed"
    schedule.solver_status = result.status
    schedule.objective_value = result.objective_value
    schedule.solve_time_seconds = result.solve_time_seconds
    schedule.solved_at = datetime.utcnow()

    # ── 5. XAI explanations ───────────────────────────────────────────────────
    explanations = await xai.explain_all(result.assignments, employees, shifts, parsed_constraints)
    expl_map = {(e.employee_id, e.shift_id): e for e in explanations}

    for emp_id, shift_id in result.assignments:
        expl = expl_map.get((emp_id, shift_id))
        assignment = ShiftAssignment(
            schedule_id=schedule.id,
            employee_id=emp_id,
            shift_id=shift_id,
            explanation=expl.explanation if expl else None,
            constraint_contributions={c: 1 for c in (expl.contributing_constraints if expl else [])},
        )
        db.add(assignment)

    await db.flush()

    # ── 6. Fairness audit ─────────────────────────────────────────────────────
    employee_attributes = {
        e.id: {
            "gender": e.gender,
            "age_group": e.age_group,
            "department": e.department,
        }
        for e in employees_db
    }
    try:
        fairness_report = await auditor.audit(
            result.assignments, employees, shifts, employee_attributes
        )
        audit_log = AuditLog(
            schedule_id=schedule.id,
            overall_fairness_score=fairness_report.overall_fairness_score,
            disparity_scores=fairness_report.disparity_scores,
            bias_flags=fairness_report.bias_flags,
            night_shift_distribution=fairness_report.night_shift_distribution,
            weekend_shift_distribution=fairness_report.weekend_shift_distribution,
            avg_desirability_by_group=fairness_report.avg_desirability_by_group,
            audit_narrative=fairness_report.audit_narrative,
            constraint_tension_report=fairness_report.constraint_tension_report,
        )
        db.add(audit_log)
    except Exception as e:
        logger.warning(f"Fairness audit failed (non-critical): {e}")

    await db.flush()

    return APIResponse(
        message=f"Schedule created with status: {result.status}",
        data={
            "schedule_id": schedule.id,
            "status": schedule.status,
            "solver_status": result.status,
            "assignments_count": len(result.assignments),
            "solve_time_seconds": result.solve_time_seconds,
            "objective_value": result.objective_value,
        },
    )


@router.get("/schedules", response_model=APIResponse, tags=["schedules"])
async def list_schedules(db: AsyncSession = Depends(get_db)):
    from sqlalchemy.orm import selectinload
    result = await db.execute(
        select(Schedule)
        .options(
            selectinload(Schedule.assignments),
            selectinload(Schedule.constraints),
        )
        .order_by(Schedule.created_at.desc())
        .limit(50)
    )
    schedules = result.scalars().all()
    return APIResponse(data=[ScheduleRead.model_validate(s) for s in schedules])


@router.get("/schedules/{schedule_id}", response_model=APIResponse, tags=["schedules"])
async def get_schedule(schedule_id: str, db: AsyncSession = Depends(get_db)):
    from sqlalchemy.orm import selectinload
    result = await db.execute(
        select(Schedule)
        .options(
            selectinload(Schedule.assignments),
            selectinload(Schedule.constraints),
        )
        .where(Schedule.id == schedule_id)
    )
    schedule = result.scalar_one_or_none()
    if not schedule:
        raise HTTPException(status_code=404, detail="Schedule not found")
    return APIResponse(data=ScheduleRead.model_validate(schedule))


# ── Audit ─────────────────────────────────────────────────────────────────────

@router.get("/schedules/{schedule_id}/audit", response_model=APIResponse, tags=["audit"])
async def get_audit(schedule_id: str, db: AsyncSession = Depends(get_db)):
    """
    Return the full fairness audit report for a completed schedule.
    This is the core Responsible AI output.
    """
    result = await db.execute(
        select(AuditLog).where(AuditLog.schedule_id == schedule_id)
    )
    audit = result.scalar_one_or_none()
    if not audit:
        raise HTTPException(status_code=404, detail="Audit log not found for this schedule")
    return APIResponse(data=AuditLogRead.model_validate(audit))


@router.get("/audit/summary", response_model=APIResponse, tags=["audit"])
async def audit_summary(db: AsyncSession = Depends(get_db)):
    """Aggregate fairness statistics across all completed schedules."""
    result = await db.execute(select(AuditLog).order_by(AuditLog.audited_at.desc()).limit(20))
    logs = result.scalars().all()

    if not logs:
        return APIResponse(data={"message": "No audit logs found"})

    import statistics
    scores = [l.overall_fairness_score for l in logs if l.overall_fairness_score is not None]
    flagged = sum(1 for l in logs if l.bias_flags)

    return APIResponse(data={
        "total_audits": len(logs),
        "avg_fairness_score": round(statistics.mean(scores), 4) if scores else None,
        "min_fairness_score": round(min(scores), 4) if scores else None,
        "schedules_with_bias_flags": flagged,
        "flag_rate": round(flagged / len(logs), 4) if logs else 0,
        "recent_audits": [
            {
                "schedule_id": l.schedule_id,
                "fairness_score": l.overall_fairness_score,
                "bias_flags": l.bias_flags,
                "audited_at": l.audited_at.isoformat(),
            }
            for l in logs[:5]
        ],
    })
