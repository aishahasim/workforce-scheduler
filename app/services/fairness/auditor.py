"""
Fairness Auditor
================
The core Responsible AI component. Analyses completed schedules for demographic
bias and produces structured audit reports.

Metrics computed:
- Demographic parity: do all groups get equal share of desirable shifts?
- Equalized distribution: is night/weekend shift burden distributed fairly?
- Disparity score per protected attribute (gender, age_group, department)
- Overall fairness score (0–1)

Design principles:
- Protected attributes are used ONLY for post-hoc auditing, never as solver inputs.
- All metrics are computed and stored — even when no bias is detected.
- Bias flags are raised when any group's disparity exceeds the configured threshold.
- The audit narrative (LLM-generated) explains findings in plain English.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import numpy as np

from app.core.config import get_settings
from app.services.optimizer.hybrid_optimizer import EmployeeProfile, ShiftSlot

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class FairnessReport:
    """Complete audit report for a schedule."""
    overall_fairness_score: float
    disparity_scores: dict[str, float]      # attribute → max disparity
    bias_flags: list[str]                    # attributes that exceeded threshold
    night_shift_distribution: dict[str, Any]
    weekend_shift_distribution: dict[str, Any]
    avg_desirability_by_group: dict[str, Any]
    audit_narrative: str
    constraint_tension_report: list[dict[str, Any]] = field(default_factory=list)
    raw_metrics: dict[str, Any] = field(default_factory=dict)


class FairnessAuditor:
    """
    Audits a completed schedule for demographic bias.

    Usage:
        auditor = FairnessAuditor()
        report = await auditor.audit(assignments, employees, shifts)
    """

    def __init__(self) -> None:
        self._threshold = settings.fairness_disparity_threshold
        self._protected_attrs = settings.protected_attributes

    async def audit(
        self,
        assignments: list[tuple[str, str]],          # (employee_id, shift_id)
        employees: list[EmployeeProfile],
        shifts: list[ShiftSlot],
        employee_attributes: dict[str, dict[str, str]],  # employee_id → {attr: value}
    ) -> FairnessReport:
        """
        Run the full fairness audit.

        employee_attributes: maps employee_id to their protected attribute values
        e.g. {"emp_001": {"gender": "F", "age_group": "25-34"}}
        """
        if not assignments:
            return self._empty_report("No assignments to audit")

        # ── Build analysis dataframe ──────────────────────────────────────────
        df = self._build_dataframe(assignments, employees, shifts, employee_attributes)

        # ── Compute metrics ───────────────────────────────────────────────────
        disparity_scores: dict[str, float] = {}
        bias_flags: list[str] = []
        raw_metrics: dict[str, Any] = {}

        available_attrs = [
            a for a in self._protected_attrs
            if a in df.columns and df[a].notna().any()
        ]

        for attr in available_attrs:
            metrics = self._compute_group_metrics(df, attr)
            raw_metrics[attr] = metrics
            disparity = self._max_disparity(metrics)
            disparity_scores[attr] = round(disparity, 4)
            if disparity > self._threshold:
                bias_flags.append(attr)
                logger.warning(
                    f"Bias flag raised",
                    extra={"attribute": attr, "disparity": disparity, "threshold": self._threshold},
                )

        # ── Distribution tables ────────────────────────────────────────────────
        night_dist = self._shift_type_distribution(df, "night", available_attrs)
        weekend_dist = self._weekend_distribution(df, available_attrs)
        desirability_dist = self._desirability_by_group(df, available_attrs)

        # ── Overall fairness score ─────────────────────────────────────────────
        overall = self._compute_overall_score(disparity_scores)

        # ── Audit narrative (LLM) ──────────────────────────────────────────────
        narrative = await self._generate_narrative(
            disparity_scores=disparity_scores,
            bias_flags=bias_flags,
            overall_score=overall,
            raw_metrics=raw_metrics,
        )

        return FairnessReport(
            overall_fairness_score=overall,
            disparity_scores=disparity_scores,
            bias_flags=bias_flags,
            night_shift_distribution=night_dist,
            weekend_shift_distribution=weekend_dist,
            avg_desirability_by_group=desirability_dist,
            audit_narrative=narrative,
            raw_metrics=raw_metrics,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_dataframe(
        self,
        assignments: list[tuple[str, str]],
        employees: list[EmployeeProfile],
        shifts: list[ShiftSlot],
        employee_attributes: dict[str, dict[str, str]],
    ) -> pd.DataFrame:
        emp_map = {e.id: e for e in employees}
        shift_map = {s.id: s for s in shifts}

        rows = []
        for emp_id, shift_id in assignments:
            emp = emp_map.get(emp_id)
            shift = shift_map.get(shift_id)
            if emp is None or shift is None:
                continue

            attrs = employee_attributes.get(emp_id, {})
            row: dict[str, Any] = {
                "employee_id": emp_id,
                "shift_id": shift_id,
                "shift_type": shift.shift_type,
                "date": shift.date,
                "desirability_score": shift.desirability_score,
                "duration_hours": shift.duration_hours,
                "is_night": shift.shift_type == "night",
                "is_weekend": self._is_weekend(shift.date),
                "role": emp.role,
                "department": emp.department,
            }
            for attr in self._protected_attrs:
                row[attr] = attrs.get(attr)
            rows.append(row)

        return pd.DataFrame(rows)

    def _compute_group_metrics(self, df: pd.DataFrame, attr: str) -> dict[str, Any]:
        """Compute fairness metrics broken down by a protected attribute."""
        groups = df.groupby(attr)
        metrics: dict[str, Any] = {}

        for name, group in groups:
            metrics[str(name)] = {
                "count": len(group),
                "avg_desirability": round(float(group["desirability_score"].mean()), 4),
                "night_shift_pct": round(float(group["is_night"].mean()), 4),
                "weekend_pct": round(float(group["is_weekend"].mean()), 4),
                "total_hours": round(float(group["duration_hours"].sum()), 2),
            }
        return metrics

    def _max_disparity(self, metrics: dict[str, Any]) -> float:
        """
        Max pairwise absolute difference in avg_desirability across groups.
        This is the primary fairness signal.
        """
        if len(metrics) < 2:
            return 0.0
        scores = [v["avg_desirability"] for v in metrics.values()]
        return float(max(scores) - min(scores))

    def _shift_type_distribution(
        self, df: pd.DataFrame, shift_type: str, attrs: list[str]
    ) -> dict[str, Any]:
        col = f"is_{shift_type}"
        if col not in df.columns:
            return {}
        result: dict[str, Any] = {"overall_pct": round(float(df[col].mean()), 4)}
        for attr in attrs:
            if attr in df.columns:
                result[attr] = (
                    df.groupby(attr)[col].mean()
                    .round(4)
                    .to_dict()
                )
        return result

    def _weekend_distribution(self, df: pd.DataFrame, attrs: list[str]) -> dict[str, Any]:
        return self._shift_type_distribution(df, "weekend", attrs)

    def _desirability_by_group(self, df: pd.DataFrame, attrs: list[str]) -> dict[str, Any]:
        result: dict[str, Any] = {"overall_avg": round(float(df["desirability_score"].mean()), 4)}
        for attr in attrs:
            if attr in df.columns:
                result[attr] = (
                    df.groupby(attr)["desirability_score"].mean()
                    .round(4)
                    .to_dict()
                )
        return result

    def _compute_overall_score(self, disparity_scores: dict[str, float]) -> float:
        """
        Overall fairness score: 1 - (weighted average of disparities).
        Higher = fairer.
        """
        if not disparity_scores:
            return 1.0
        avg_disparity = np.mean(list(disparity_scores.values()))
        # Normalise: a 10%+ disparity = 0 score
        score = max(0.0, 1.0 - (avg_disparity / self._threshold))
        return round(float(min(1.0, score)), 4)

    def _is_weekend(self, date_str: str) -> bool:
        """Returns True if the date falls on Saturday or Sunday."""
        import datetime
        try:
            d = datetime.date.fromisoformat(date_str)
            return d.weekday() >= 5
        except ValueError:
            return False

    async def _generate_narrative(
        self,
        disparity_scores: dict[str, float],
        bias_flags: list[str],
        overall_score: float,
        raw_metrics: dict[str, Any],
    ) -> str:
        """
        Generate a plain-English audit summary using the LLM.
        Falls back to a template-based summary if LLM is unavailable.
        """
        if not settings.anthropic_api_key:
            return self._template_narrative(disparity_scores, bias_flags, overall_score)

        try:
            import json
            from langchain_anthropic import ChatAnthropic
            from langchain_core.messages import HumanMessage, SystemMessage

            llm = ChatAnthropic(
                model=settings.llm_model,
                api_key=settings.anthropic_api_key,
                temperature=0.3,
                max_tokens=500,
            )

            prompt = f"""You are a Responsible AI auditor. Write a clear, professional 3-4 sentence audit summary.

Overall fairness score: {overall_score:.2f} / 1.0
Bias flags raised: {bias_flags if bias_flags else "None"}
Disparity scores by attribute: {json.dumps(disparity_scores)}

Metrics breakdown: {json.dumps(raw_metrics, indent=2)[:1500]}

Write the summary in plain English for a manager. Be specific about which groups are affected and by how much.
Do not use jargon. If no bias flags were raised, confirm the schedule appears equitable."""

            response = await llm.ainvoke([
                SystemMessage(content="You write concise, factual audit reports for scheduling systems."),
                HumanMessage(content=prompt),
            ])
            return response.content.strip()

        except Exception as e:
            logger.warning(f"Narrative generation failed: {e}")
            return self._template_narrative(disparity_scores, bias_flags, overall_score)

    def _template_narrative(
        self,
        disparity_scores: dict[str, float],
        bias_flags: list[str],
        overall_score: float,
    ) -> str:
        if not bias_flags:
            return (
                f"The schedule achieved an overall fairness score of {overall_score:.2f}/1.0. "
                "No demographic groups exceeded the disparity threshold. "
                "Shift desirability appears to be distributed equitably across all protected attributes."
            )
        flags_str = ", ".join(bias_flags)
        return (
            f"The schedule achieved an overall fairness score of {overall_score:.2f}/1.0. "
            f"Bias flags were raised for: {flags_str}. "
            f"Maximum observed disparities: "
            + ", ".join(f"{a}={v:.1%}" for a, v in disparity_scores.items() if a in bias_flags)
            + ". Review the distribution charts for details."
        )

    def _empty_report(self, reason: str) -> FairnessReport:
        return FairnessReport(
            overall_fairness_score=1.0,
            disparity_scores={},
            bias_flags=[],
            night_shift_distribution={},
            weekend_shift_distribution={},
            avg_desirability_by_group={},
            audit_narrative=reason,
        )


# ── Singleton ─────────────────────────────────────────────────────────────────

_auditor: FairnessAuditor | None = None


def get_fairness_auditor() -> FairnessAuditor:
    global _auditor
    if _auditor is None:
        _auditor = FairnessAuditor()
    return _auditor
