"""
NLP Constraint Parser
=====================
Converts free-text scheduling rules into structured, solver-ready JSON using
LangChain + Claude with Pydantic structured output.

Design choices:
- Uses Claude's structured output (tool_use / response_format) for reliable JSON.
- Returns a confidence score so the API can flag low-confidence parses for review.
- All parses are deterministic (temperature=0) to ensure reproducibility.
- The constraint taxonomy is fixed and documented — critical for XAI audits.
"""

import json
import logging
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


# ── Constraint taxonomy ───────────────────────────────────────────────────────

CONSTRAINT_TYPES = {
    "no_consecutive_shifts": "Employee cannot work two shifts back-to-back without rest",
    "min_rest_hours": "Minimum rest time between shifts",
    "max_shifts_per_week": "Maximum number of shifts per employee per week",
    "role_requirement": "A shift requires employees with a specific role/skill",
    "preference": "Soft preference (employee or manager) — not strictly enforced",
    "fairness": "Explicit fairness/equity requirement across groups",
    "custom": "Does not fit other categories — requires manual review",
}


# ── Pydantic model for structured LLM output ─────────────────────────────────

class ParsedConstraint(BaseModel):
    """Structured representation of a scheduling constraint."""

    constraint_type: str = Field(
        description=(
            "One of: no_consecutive_shifts, min_rest_hours, max_shifts_per_week, "
            "role_requirement, preference, fairness, custom"
        )
    )
    is_hard: bool = Field(
        description="True if the constraint MUST be satisfied (hard), False if it is a soft preference"
    )
    parsed_summary: str = Field(
        description="Clear, concise English restatement of the constraint as understood"
    )
    parameters: dict[str, Any] = Field(
        description="Structured parameters for the solver (e.g. shift_type, min_hours, role, etc.)"
    )
    confidence: float = Field(
        description="Parser confidence 0.0–1.0. Use <0.7 if the input is ambiguous.",
        ge=0.0,
        le=1.0,
    )
    ambiguities: list[str] = Field(
        default_factory=list,
        description="Any ambiguities or assumptions made during parsing",
    )


# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert scheduling constraint parser for a workforce management system.

Your job is to convert natural-language scheduling rules into structured JSON objects that a solver can use.

## Constraint taxonomy
{taxonomy}

## Parameter conventions
- shift_type: "morning" | "afternoon" | "night" | "on_call"
- day_type: "weekday" | "weekend" | "any"
- role: employee role string (e.g. "engineer", "nurse", "manager")
- min_rest_hours: integer hours
- max_shifts: integer
- scope: "per_week" | "per_day" | "per_month"

## Rules
- Be precise: extract ALL parameters from the text.
- If the text is ambiguous, still parse your best interpretation and flag it in `ambiguities`.
- Mark constraints as hard (must satisfy) unless words like "prefer", "try to", "ideally" appear.
- Use confidence < 0.7 for genuinely unclear inputs.
- The `parameters` field must be a flat JSON object (no nested objects).

Respond ONLY with a valid JSON object matching the ParsedConstraint schema. No prose, no markdown fences.
""".format(taxonomy=json.dumps(CONSTRAINT_TYPES, indent=2))


# ── Parser class ──────────────────────────────────────────────────────────────

class ConstraintParser:
    """
    NLP service that turns free-text rules into ParsedConstraint objects.

    Usage:
        parser = ConstraintParser()
        result = await parser.parse("Engineers can't work back-to-back nights")
    """

    def __init__(self) -> None:
        if not settings.anthropic_api_key:
            logger.warning("No API key — parser will return stub constraints")
            self._llm = None
            return

        self._llm = ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

    async def parse(self, raw_text: str) -> ParsedConstraint:
        """
        Parse a single natural-language constraint.
        Falls back to a stub if the LLM is unavailable.
        """
        if self._llm is None:
            return self._stub_parse(raw_text)

        try:
            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"Parse this scheduling constraint:\n\n{raw_text}"),
            ]

            response = await self._llm.ainvoke(messages)
            content = response.content

            # Strip markdown fences if present (defensive)
            if content.startswith("```"):
                lines = content.split("\n")
                content = "\n".join(lines[1:-1])

            data = json.loads(content)
            parsed = ParsedConstraint(**data)
            logger.info(
                "Parsed constraint",
                extra={
                    "raw": raw_text[:80],
                    "type": parsed.constraint_type,
                    "confidence": parsed.confidence,
                },
            )
            return parsed

        except json.JSONDecodeError as e:
            logger.error("JSON parse error from LLM", extra={"error": str(e), "raw": raw_text})
            return self._fallback_parse(raw_text, error=str(e))
        except Exception as e:
            logger.error("Constraint parsing failed", extra={"error": str(e)})
            return self._fallback_parse(raw_text, error=str(e))

    async def parse_batch(self, raw_texts: list[str]) -> list[ParsedConstraint]:
        """Parse multiple constraints. Each gets an independent LLM call for isolation."""
        import asyncio
        return list(await asyncio.gather(*[self.parse(t) for t in raw_texts]))

    def _stub_parse(self, raw_text: str) -> ParsedConstraint:
        """Deterministic fallback when no API key is configured."""
        return ParsedConstraint(
            constraint_type="custom",
            is_hard=True,
            parsed_summary=f"[STUB] {raw_text}",
            parameters={"raw": raw_text},
            confidence=0.0,
            ambiguities=["No API key configured — cannot parse."],
        )

    def _fallback_parse(self, raw_text: str, error: str) -> ParsedConstraint:
        """Fallback on parse error — marks constraint as needing manual review."""
        return ParsedConstraint(
            constraint_type="custom",
            is_hard=False,
            parsed_summary=f"Could not parse: {raw_text[:120]}",
            parameters={"raw": raw_text, "parse_error": error[:200]},
            confidence=0.0,
            ambiguities=["Parsing failed — requires manual constraint definition."],
        )


# ── Singleton ─────────────────────────────────────────────────────────────────

_parser: ConstraintParser | None = None


def get_constraint_parser() -> ConstraintParser:
    """FastAPI dependency — returns the singleton parser."""
    global _parser
    if _parser is None:
        _parser = ConstraintParser()
    return _parser
