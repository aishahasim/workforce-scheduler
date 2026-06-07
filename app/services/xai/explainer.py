"""
XAI (Explainable AI) Engine
============================
Generates natural-language justifications for each scheduling decision.

For every shift assignment the system produces a 1–2 sentence explanation
like: "Alex was assigned the Monday morning shift because they have the required
Engineer role, indicated a preference for morning shifts, and no other eligible
employee was available that day."

Two explanation modes:
1. LLM-based: Rich, context-aware explanations using Claude
2. Template-based: Rule-driven fallback (always available, deterministic)

Design notes:
- Explanations cite specific, active constraints — not generic filler.
- The system tracks which constraints contributed to each decision (for SHAP-style attribution).
- All explanations are stored in the DB for audit trail.
"""

import logging
from dataclasses import dataclass
from typing import Any

from app.core.config import get_settings
from app.services.nlp.constraint_parser import ParsedConstraint
from app.services.optimizer.hybrid_optimizer import EmployeeProfile, ShiftSlot

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class AssignmentExplanation:
    employee_id: str
    shift_id: str
    explanation: str
    contributing_constraints: list[str]    # constraint IDs that influenced this assignment
    confidence: float                       # 0–1, how confident the explainer is


class XAIEngine:
    """
    Generates explanations for schedule assignments.

    Usage:
        xai = XAIEngine()
        explanations = await xai.explain_all(assignments, employees, shifts, constraints)
    """

    def __init__(self) -> None:
        self._llm_available = bool(settings.anthropic_api_key)

    async def explain_all(
        self,
        assignments: list[tuple[str, str]],
        employees: list[EmployeeProfile],
        shifts: list[ShiftSlot],
        constraints: list[ParsedConstraint],
    ) -> list[AssignmentExplanation]:
        """Generate explanations for all assignments."""
        emp_map = {e.id: e for e in employees}
        shift_map = {s.id: s for s in shifts}

        if self._llm_available and len(assignments) <= 50:
            # Batch LLM call for up to 50 assignments
            return await self._llm_explain_batch(
                assignments, emp_map, shift_map, constraints
            )
        else:
            # Template-based for large schedules or no API key
            return [
                self._template_explain(emp_id, shift_id, emp_map, shift_map, constraints)
                for emp_id, shift_id in assignments
            ]

    async def _llm_explain_batch(
        self,
        assignments: list[tuple[str, str]],
        emp_map: dict[str, EmployeeProfile],
        shift_map: dict[str, ShiftSlot],
        constraints: list[ParsedConstraint],
    ) -> list[AssignmentExplanation]:
        """
        Single LLM call that explains all assignments at once.
        Returns per-assignment explanations in JSON.
        """
        import json

        try:
            from langchain_anthropic import ChatAnthropic
            from langchain_core.messages import HumanMessage, SystemMessage

            llm = ChatAnthropic(
                model=settings.llm_model,
                api_key=settings.anthropic_api_key,
                temperature=0.1,
                max_tokens=2000,
            )

            # Build concise assignment list for the prompt
            assignment_list = []
            for emp_id, shift_id in assignments[:50]:
                emp = emp_map.get(emp_id)
                shift = shift_map.get(shift_id)
                if emp and shift:
                    assignment_list.append({
                        "employee_id": emp_id,
                        "employee_name": getattr(emp, "name", emp_id),
                        "role": emp.role,
                        "preferred_shifts": emp.preferred_shifts,
                        "shift_id": shift_id,
                        "shift_type": shift.shift_type,
                        "date": shift.date,
                        "desirability": shift.desirability_score,
                    })

            constraint_summary = [
                {"type": c.constraint_type, "summary": c.parsed_summary, "hard": c.is_hard}
                for c in constraints[:10]
            ]

            prompt = f"""Explain each scheduling assignment in 1-2 plain English sentences.
Reference specific constraints where relevant.

Active constraints:
{json.dumps(constraint_summary, indent=2)}

Assignments to explain:
{json.dumps(assignment_list, indent=2)}

Respond with a JSON array. Each element:
{{
  "employee_id": "...",
  "shift_id": "...",
  "explanation": "1-2 sentences explaining why this person got this shift",
  "contributing_constraints": ["list", "of", "relevant", "constraint", "types"]
}}

Be specific and factual. Mention role requirements, preferences, or constraint reasons.
Output ONLY the JSON array, no prose."""

            response = await llm.ainvoke([
                SystemMessage(content="You explain scheduling decisions concisely and factually."),
                HumanMessage(content=prompt),
            ])

            content = response.content.strip()
            if content.startswith("```"):
                content = "\n".join(content.split("\n")[1:-1])

            data = json.loads(content)
            results = []
            for item in data:
                results.append(AssignmentExplanation(
                    employee_id=item["employee_id"],
                    shift_id=item["shift_id"],
                    explanation=item["explanation"],
                    contributing_constraints=item.get("contributing_constraints", []),
                    confidence=0.85,
                ))
            return results

        except Exception as e:
            logger.warning(f"LLM batch explanation failed, falling back to templates: {e}")
            return [
                self._template_explain(emp_id, shift_id, emp_map, shift_map, constraints)
                for emp_id, shift_id in assignments
            ]

    def _template_explain(
        self,
        emp_id: str,
        shift_id: str,
        emp_map: dict[str, EmployeeProfile],
        shift_map: dict[str, ShiftSlot],
        constraints: list[ParsedConstraint],
    ) -> AssignmentExplanation:
        """
        Rule-based explanation — always available, deterministic.
        Used as fallback and for very large schedules.
        """
        emp = emp_map.get(emp_id)
        shift = shift_map.get(shift_id)
        contributing = []

        if emp is None or shift is None:
            return AssignmentExplanation(
                employee_id=emp_id,
                shift_id=shift_id,
                explanation="Assignment details unavailable.",
                contributing_constraints=[],
                confidence=0.0,
            )

        parts = []
        name = getattr(emp, "name", emp_id)

        # Role match reason
        if shift.required_role:
            parts.append(
                f"{name} was assigned the {shift.shift_type} shift on {shift.date} "
                f"because they hold the required {shift.required_role} role."
            )
            contributing.append("role_requirement")
        else:
            parts.append(f"{name} was assigned the {shift.shift_type} shift on {shift.date}.")

        # Preference reason
        if shift.shift_type in emp.preferred_shifts:
            parts.append(f"This aligns with their stated preference for {shift.shift_type} shifts.")
            contributing.append("preference")

        # Desirability note for night/weekend
        if shift.desirability_score < 0.5:
            parts.append(
                "This shift has lower desirability — the fairness auditor will verify "
                "equitable distribution of such shifts across the team."
            )
            contributing.append("fairness")

        # Active hard constraints
        hard_constraints = [c for c in constraints if c.is_hard]
        if hard_constraints:
            contributing.append(f"{len(hard_constraints)} hard constraints satisfied")

        explanation = " ".join(parts)

        return AssignmentExplanation(
            employee_id=emp_id,
            shift_id=shift_id,
            explanation=explanation,
            contributing_constraints=contributing,
            confidence=0.7,
        )


# ── Singleton ─────────────────────────────────────────────────────────────────

_xai_engine: XAIEngine | None = None


def get_xai_engine() -> XAIEngine:
    global _xai_engine
    if _xai_engine is None:
        _xai_engine = XAIEngine()
    return _xai_engine
