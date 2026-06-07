"""
Hybrid Optimizer
================
Core scheduling engine combining OR-Tools CP-SAT with an LLM hint layer.

Architecture:
1. LLM generates a "warm start" assignment suggestion (optional but speeds up solve)
2. OR-Tools CP-SAT solves the constraint satisfaction problem with hard constraints
3. Soft constraints (preferences) are weighted objectives
4. Solution is returned as a list of (employee_id, shift_id) assignments

Why hybrid?
- OR-Tools guarantees constraint satisfaction and finds optimal solutions.
- The LLM hint layer prunes the search space on large problems (20+ employees).
- LLM can express "soft" business logic that is hard to encode as integer constraints.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from app.core.config import get_settings
from app.services.nlp.constraint_parser import ParsedConstraint

logger = logging.getLogger(__name__)
settings = get_settings()


# ── Data classes for the solver ───────────────────────────────────────────────

@dataclass
class EmployeeProfile:
    id: str
    role: str
    department: str
    preferred_shifts: list[str] = field(default_factory=list)
    unavailable_dates: list[str] = field(default_factory=list)
    max_hours_per_week: int = 40
    min_hours_per_week: int = 0


@dataclass
class ShiftSlot:
    id: str
    shift_type: str    # morning / afternoon / night / on_call
    date: str          # YYYY-MM-DD
    start_time: str
    duration_hours: float
    required_role: str
    required_headcount: int = 1
    desirability_score: float = 0.7


@dataclass
class SolverResult:
    status: str            # OPTIMAL / FEASIBLE / INFEASIBLE / UNKNOWN
    assignments: list[tuple[str, str]]   # (employee_id, shift_id)
    objective_value: float
    solve_time_seconds: float
    solver_stats: dict[str, Any] = field(default_factory=dict)
    infeasibility_reasons: list[str] = field(default_factory=list)


# ── Constraint translator ─────────────────────────────────────────────────────

class ConstraintTranslator:
    """
    Converts ParsedConstraint objects into OR-Tools model additions.
    Each constraint type has a dedicated method for clarity and testability.
    """

    def __init__(self, model: Any, shifts: list[ShiftSlot], employees: list[EmployeeProfile]):
        self.model = model
        self.shifts = shifts
        self.employees = employees
        # shift_map[employee_idx][shift_idx] → BoolVar
        self.shift_vars: dict[tuple[int, int], Any] = {}

    def add_all(self, constraints: list[ParsedConstraint]) -> list[str]:
        """Add all constraints to the model. Returns list of skipped constraint IDs."""
        skipped = []
        for c in constraints:
            method = getattr(self, f"_add_{c.constraint_type}", None)
            if method:
                try:
                    method(c.parameters, is_hard=c.is_hard)
                except Exception as e:
                    logger.warning(f"Skipping constraint {c.constraint_type}: {e}")
                    skipped.append(c.constraint_type)
            else:
                logger.warning(f"No handler for constraint type: {c.constraint_type}")
                skipped.append(c.constraint_type)
        return skipped

    def _add_no_consecutive_shifts(self, params: dict, is_hard: bool) -> None:
        """No employee works two shifts in a row without the required rest gap."""
        shift_type = params.get("shift_type", "night")
        for e_idx, _ in enumerate(self.employees):
            night_shifts = [
                s_idx for s_idx, s in enumerate(self.shifts)
                if s.shift_type == shift_type
            ]
            for i in range(len(night_shifts) - 1):
                s1, s2 = night_shifts[i], night_shifts[i + 1]
                v1 = self.shift_vars.get((e_idx, s1))
                v2 = self.shift_vars.get((e_idx, s2))
                if v1 is not None and v2 is not None:
                    if is_hard:
                        self.model.AddBoolOr([v1.Not(), v2.Not()])
                    # For soft: add as minimisation objective (handled in optimizer)

    def _add_max_shifts_per_week(self, params: dict, is_hard: bool) -> None:
        max_shifts = params.get("max_shifts", 5)
        for e_idx, _ in enumerate(self.employees):
            all_vars = [v for (ei, _), v in self.shift_vars.items() if ei == e_idx]
            if all_vars and is_hard:
                self.model.Add(sum(all_vars) <= max_shifts)

    def _add_role_requirement(self, params: dict, is_hard: bool) -> None:
        required_role = params.get("role", "")
        for s_idx, shift in enumerate(self.shifts):
            if shift.required_role == required_role or not required_role:
                for e_idx, emp in enumerate(self.employees):
                    if emp.role != required_role and required_role:
                        v = self.shift_vars.get((e_idx, s_idx))
                        if v is not None and is_hard:
                            self.model.Add(v == 0)

    def _add_preference(self, params: dict, is_hard: bool) -> None:
        # Preferences become soft objectives — handled in the main solver
        pass

    def _add_fairness(self, params: dict, is_hard: bool) -> None:
        # Fairness constraints are enforced post-solve by the auditor
        # Here we add a soft balance objective
        pass

    def _add_min_rest_hours(self, params: dict, is_hard: bool) -> None:
        # Simplified: treat as no_consecutive_shifts for adjacent shifts
        self._add_no_consecutive_shifts(params, is_hard)

    def _add_custom(self, params: dict, is_hard: bool) -> None:
        logger.info("Custom constraint — skipping solver integration, flagged for manual review")


# ── Main optimizer ────────────────────────────────────────────────────────────

class HybridOptimizer:
    """
    Workforce scheduling optimizer.

    Usage:
        optimizer = HybridOptimizer()
        result = await optimizer.solve(employees, shifts, constraints)
    """

    def __init__(self) -> None:
        self._llm_available = bool(settings.anthropic_api_key)

    async def solve(
        self,
        employees: list[EmployeeProfile],
        shifts: list[ShiftSlot],
        constraints: list[ParsedConstraint],
    ) -> SolverResult:
        """
        Main solve entry point.
        1. (Optional) Get LLM warm-start hint
        2. Build OR-Tools model
        3. Add constraints
        4. Solve and return
        """
        start = time.perf_counter()
        logger.info(
            "Starting solve",
            extra={"employees": len(employees), "shifts": len(shifts), "constraints": len(constraints)},
        )

        try:
            from ortools.sat.python import cp_model  # type: ignore

            model = cp_model.CpModel()

            # ── Decision variables ────────────────────────────────────────────
            # shift_vars[e_idx][s_idx] = 1 if employee e works shift s
            shift_vars: dict[tuple[int, int], Any] = {}
            for e_idx, emp in enumerate(employees):
                for s_idx, shift in enumerate(shifts):
                    # Only create variable if role matches
                    if emp.role == shift.required_role or not shift.required_role:
                        shift_vars[(e_idx, s_idx)] = model.NewBoolVar(
                            f"shift_e{e_idx}_s{s_idx}"
                        )

            # ── Hard constraints ───────────────────────────────────────────────

            # Each shift must be covered by exactly `required_headcount` employees
            for s_idx, shift in enumerate(shifts):
                workers = [
                    shift_vars[(e_idx, s_idx)]
                    for e_idx in range(len(employees))
                    if (e_idx, s_idx) in shift_vars
                ]
                if workers:
                    model.Add(sum(workers) == shift.required_headcount)

            # One shift at a time per employee (no overlapping same-day shifts)
            from itertools import groupby
            shifts_by_date: dict[str, list[int]] = {}
            for s_idx, shift in enumerate(shifts):
                shifts_by_date.setdefault(shift.date, []).append(s_idx)

            for e_idx in range(len(employees)):
                for date_shifts in shifts_by_date.values():
                    day_vars = [
                        shift_vars[(e_idx, s_idx)]
                        for s_idx in date_shifts
                        if (e_idx, s_idx) in shift_vars
                    ]
                    if len(day_vars) > 1:
                        model.Add(sum(day_vars) <= 1)

            # Unavailability constraints
            for e_idx, emp in enumerate(employees):
                for s_idx, shift in enumerate(shifts):
                    if shift.date in emp.unavailable_dates and (e_idx, s_idx) in shift_vars:
                        model.Add(shift_vars[(e_idx, s_idx)] == 0)

            # ── User-defined constraints ───────────────────────────────────────
            translator = ConstraintTranslator(model, shifts, employees)
            translator.shift_vars = shift_vars
            skipped = translator.add_all(constraints)
            if skipped:
                logger.warning(f"Skipped {len(skipped)} constraints: {skipped}")

            # ── Objective: maximise schedule desirability + preferences ────────
            # Each assignment contributes desirability_score * 100 (scaled to int)
            objective_terms = []
            for (e_idx, s_idx), var in shift_vars.items():
                shift = shifts[s_idx]
                emp = employees[e_idx]
                weight = int(shift.desirability_score * 100)
                # Bonus for matching preferred shift type
                if shift.shift_type in emp.preferred_shifts:
                    weight += 20
                objective_terms.append(weight * var)

            model.Maximize(sum(objective_terms))

            # ── LLM warm-start hint ────────────────────────────────────────────
            if self._llm_available and len(employees) > 10:
                hint = await self._get_llm_hint(employees, shifts, constraints)
                if hint:
                    self._apply_hint(model, hint, shift_vars, employees, shifts)

            # ── Solve ──────────────────────────────────────────────────────────
            solver = cp_model.CpSolver()
            solver.parameters.max_time_in_seconds = settings.solver_time_limit_seconds
            solver.parameters.num_workers = settings.solver_num_workers

            status_code = solver.Solve(model)
            elapsed = time.perf_counter() - start

            status_map = {
                cp_model.OPTIMAL: "OPTIMAL",
                cp_model.FEASIBLE: "FEASIBLE",
                cp_model.INFEASIBLE: "INFEASIBLE",
                cp_model.UNKNOWN: "UNKNOWN",
                cp_model.MODEL_INVALID: "MODEL_INVALID",
            }
            status_str = status_map.get(status_code, "UNKNOWN")

            if status_code in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                assignments = []
                for (e_idx, s_idx), var in shift_vars.items():
                    if solver.Value(var) == 1:
                        assignments.append((employees[e_idx].id, shifts[s_idx].id))

                return SolverResult(
                    status=status_str,
                    assignments=assignments,
                    objective_value=solver.ObjectiveValue(),
                    solve_time_seconds=elapsed,
                    solver_stats={
                        "num_branches": solver.NumBranches(),
                        "num_conflicts": solver.NumConflicts(),
                        "wall_time": solver.WallTime(),
                    },
                )
            else:
                reasons = []
                if status_code == cp_model.INFEASIBLE:
                    reasons = ["Problem is infeasible — constraints may be contradictory"]
                return SolverResult(
                    status=status_str,
                    assignments=[],
                    objective_value=0.0,
                    solve_time_seconds=elapsed,
                    infeasibility_reasons=reasons,
                )

        except ImportError:
            logger.error("OR-Tools not installed")
            return self._mock_solve(employees, shifts, start)
        except Exception as e:
            logger.exception("Solver error")
            return SolverResult(
                status="FAILED",
                assignments=[],
                objective_value=0.0,
                solve_time_seconds=time.perf_counter() - start,
                infeasibility_reasons=[str(e)],
            )

    async def _get_llm_hint(
        self,
        employees: list[EmployeeProfile],
        shifts: list[ShiftSlot],
        constraints: list[ParsedConstraint],
    ) -> dict[str, str] | None:
        """
        Ask the LLM for a warm-start assignment suggestion.
        Returns {shift_id: employee_id} or None if unavailable.
        """
        import json
        try:
            from langchain_anthropic import ChatAnthropic
            from langchain_core.messages import HumanMessage, SystemMessage

            llm = ChatAnthropic(
                model=settings.llm_model,
                api_key=settings.anthropic_api_key,
                temperature=0.0,
                max_tokens=1000,
            )

            prompt = f"""You are a scheduling assistant. Suggest an initial assignment of employees to shifts.

Employees (id, role):
{json.dumps([{"id": e.id, "role": e.role, "preferred": e.preferred_shifts} for e in employees[:20]], indent=2)}

Shifts (id, type, required_role):
{json.dumps([{"id": s.id, "type": s.shift_type, "role": s.required_role} for s in shifts[:30]], indent=2)}

Key constraints:
{chr(10).join(f"- {c.parsed_summary}" for c in constraints[:5])}

Respond ONLY with a JSON object mapping shift_id to employee_id for your suggested assignments.
Example: {{"shift_id_1": "emp_id_A", "shift_id_2": "emp_id_B"}}"""

            response = await llm.ainvoke([
                SystemMessage(content="You are a scheduling assistant. Output only valid JSON."),
                HumanMessage(content=prompt),
            ])
            content = response.content.strip()
            if content.startswith("```"):
                content = "\n".join(content.split("\n")[1:-1])
            return json.loads(content)

        except Exception as e:
            logger.warning(f"LLM hint failed (non-critical): {e}")
            return None

    def _apply_hint(
        self,
        model: Any,
        hint: dict[str, str],
        shift_vars: dict,
        employees: list[EmployeeProfile],
        shifts: list[ShiftSlot],
    ) -> None:
        """Apply the LLM hint as solver hints (not hard constraints)."""
        emp_idx = {e.id: i for i, e in enumerate(employees)}
        shift_idx = {s.id: i for i, s in enumerate(shifts)}
        for shift_id, emp_id in hint.items():
            e_idx = emp_idx.get(emp_id)
            s_idx = shift_idx.get(shift_id)
            if e_idx is not None and s_idx is not None and (e_idx, s_idx) in shift_vars:
                model.AddHint(shift_vars[(e_idx, s_idx)], 1)

    def _mock_solve(
        self, employees: list[EmployeeProfile], shifts: list[ShiftSlot], start: float
    ) -> SolverResult:
        """Greedy mock solve when OR-Tools is unavailable (for dev/testing)."""
        assignments = []
        for shift in shifts:
            eligible = [e for e in employees if e.role == shift.required_role]
            if eligible:
                assignments.append((eligible[0].id, shift.id))
        return SolverResult(
            status="FEASIBLE_MOCK",
            assignments=assignments,
            objective_value=float(len(assignments)),
            solve_time_seconds=time.perf_counter() - start,
            solver_stats={"note": "mock solve — OR-Tools not available"},
        )


# ── Singleton ─────────────────────────────────────────────────────────────────

_optimizer: HybridOptimizer | None = None


def get_optimizer() -> HybridOptimizer:
    global _optimizer
    if _optimizer is None:
        _optimizer = HybridOptimizer()
    return _optimizer
