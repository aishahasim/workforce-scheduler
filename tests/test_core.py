"""
Test suite for the workforce scheduling system.
Uses pytest-asyncio for async tests and factory_boy for fixtures.

Strategy:
- Unit tests: each service in isolation (mock LLM calls)
- Integration tests: full POST /schedules flow against test DB
- Fairness tests: verify auditor detects injected bias
"""

import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, MagicMock, patch


# ── Constraint Parser Tests ────────────────────────────────────────────────────

class TestConstraintParser:
    """Test NLP constraint parsing with mocked LLM calls."""

    @pytest.fixture
    def parser(self):
        from app.services.nlp.constraint_parser import ConstraintParser
        p = ConstraintParser.__new__(ConstraintParser)
        p._llm = None  # Stub mode (no API key)
        return p

    @pytest.mark.asyncio
    async def test_stub_parse_returns_custom_constraint(self, parser):
        result = await parser.parse("Engineers can't work back-to-back nights")
        assert result.constraint_type == "custom"
        assert result.confidence == 0.0
        assert "STUB" in result.parsed_summary

    @pytest.mark.asyncio
    async def test_parse_batch_returns_list(self, parser):
        texts = ["Rule 1", "Rule 2", "Rule 3"]
        results = await parser.parse_batch(texts)
        assert len(results) == 3

    @pytest.mark.asyncio
    async def test_llm_parse_with_mock(self):
        """Test full parse path with mocked LLM response."""
        from app.services.nlp.constraint_parser import ConstraintParser
        import json

        mock_response = json.dumps({
            "constraint_type": "no_consecutive_shifts",
            "is_hard": True,
            "parsed_summary": "Engineers cannot work two consecutive night shifts",
            "parameters": {"shift_type": "night", "role": "engineer"},
            "confidence": 0.95,
            "ambiguities": [],
        })

        with patch("app.services.nlp.constraint_parser.ChatAnthropic") as MockLLM:
            mock_llm_instance = MagicMock()
            mock_llm_instance.ainvoke = AsyncMock(
                return_value=MagicMock(content=mock_response)
            )
            MockLLM.return_value = mock_llm_instance

            with patch("app.services.nlp.constraint_parser.get_settings") as mock_settings:
                mock_settings.return_value.anthropic_api_key = "test-key"
                mock_settings.return_value.llm_model = "claude-sonnet-4-20250514"
                mock_settings.return_value.llm_temperature = 0.0
                mock_settings.return_value.llm_max_tokens = 2048

                parser = ConstraintParser()
                result = await parser.parse("Engineers can't work back-to-back night shifts")

        assert result.constraint_type == "no_consecutive_shifts"
        assert result.is_hard is True
        assert result.confidence == 0.95
        assert result.parameters["shift_type"] == "night"

    @pytest.mark.asyncio
    async def test_parse_handles_json_error_gracefully(self):
        """Parser should return a fallback constraint on JSON parse failure."""
        from app.services.nlp.constraint_parser import ConstraintParser

        with patch("app.services.nlp.constraint_parser.ChatAnthropic") as MockLLM:
            mock_instance = MagicMock()
            mock_instance.ainvoke = AsyncMock(return_value=MagicMock(content="not valid json"))
            MockLLM.return_value = mock_instance

            with patch("app.services.nlp.constraint_parser.get_settings") as mock_settings:
                mock_settings.return_value.anthropic_api_key = "test-key"
                mock_settings.return_value.llm_model = "test"
                mock_settings.return_value.llm_temperature = 0.0
                mock_settings.return_value.llm_max_tokens = 1000

                parser = ConstraintParser()
                result = await parser.parse("Some rule")

        assert result.constraint_type == "custom"
        assert result.confidence == 0.0
        assert len(result.ambiguities) > 0


# ── Optimizer Tests ────────────────────────────────────────────────────────────

class TestHybridOptimizer:
    """Test the OR-Tools optimizer with small problem instances."""

    @pytest.fixture
    def employees(self):
        from app.services.optimizer.hybrid_optimizer import EmployeeProfile
        return [
            EmployeeProfile(id=f"emp_{i}", role="engineer", department="eng")
            for i in range(3)
        ]

    @pytest.fixture
    def shifts(self):
        from app.services.optimizer.hybrid_optimizer import ShiftSlot
        return [
            ShiftSlot(
                id=f"shift_{i}",
                shift_type="morning",
                date=f"2024-01-{i+1:02d}",
                start_time="09:00",
                duration_hours=8.0,
                required_role="engineer",
                required_headcount=1,
                desirability_score=0.8,
            )
            for i in range(3)
        ]

    @pytest.mark.asyncio
    async def test_solve_basic_problem(self, employees, shifts):
        from app.services.optimizer.hybrid_optimizer import HybridOptimizer

        optimizer = HybridOptimizer()
        optimizer._llm_available = False

        result = await optimizer.solve(employees, shifts, [])

        assert result.status in ("OPTIMAL", "FEASIBLE", "FEASIBLE_MOCK")
        assert len(result.assignments) > 0
        assert result.solve_time_seconds >= 0

    @pytest.mark.asyncio
    async def test_solve_empty_employees_returns_result(self, shifts):
        from app.services.optimizer.hybrid_optimizer import HybridOptimizer
        optimizer = HybridOptimizer()
        optimizer._llm_available = False
        result = await optimizer.solve([], shifts, [])
        # Should not crash — may be infeasible
        assert result.status in ("OPTIMAL", "FEASIBLE", "FEASIBLE_MOCK", "INFEASIBLE", "UNKNOWN", "FAILED")

    @pytest.mark.asyncio
    async def test_assignments_respect_headcount(self, employees, shifts):
        from app.services.optimizer.hybrid_optimizer import HybridOptimizer
        optimizer = HybridOptimizer()
        optimizer._llm_available = False
        result = await optimizer.solve(employees, shifts, [])

        if result.status in ("OPTIMAL", "FEASIBLE"):
            # Count assignments per shift
            from collections import Counter
            shift_counts = Counter(s for _, s in result.assignments)
            for shift in shifts:
                count = shift_counts.get(shift.id, 0)
                assert count <= shift.required_headcount, (
                    f"Shift {shift.id} overstaffed: {count} > {shift.required_headcount}"
                )


# ── Fairness Auditor Tests ─────────────────────────────────────────────────────

class TestFairnessAuditor:
    """Test fairness metric computation."""

    @pytest.fixture
    def employees(self):
        from app.services.optimizer.hybrid_optimizer import EmployeeProfile
        return [
            EmployeeProfile(id=f"emp_{i}", role="engineer", department="eng")
            for i in range(6)
        ]

    @pytest.fixture
    def shifts(self):
        from app.services.optimizer.hybrid_optimizer import ShiftSlot
        return [
            ShiftSlot(
                id=f"shift_{i}",
                shift_type="night" if i < 3 else "morning",
                date=f"2024-01-{i+1:02d}",
                start_time="22:00" if i < 3 else "09:00",
                duration_hours=8.0,
                required_role="engineer",
                required_headcount=1,
                desirability_score=0.3 if i < 3 else 0.9,
            )
            for i in range(6)
        ]

    @pytest.mark.asyncio
    async def test_detects_gender_bias(self, employees, shifts):
        """Auditor should flag gender bias when all night shifts go to one gender."""
        from app.services.fairness.auditor import FairnessAuditor

        with patch("app.services.fairness.auditor.get_settings") as mock_settings:
            mock_settings.return_value.anthropic_api_key = ""
            mock_settings.return_value.fairness_disparity_threshold = 0.10
            mock_settings.return_value.protected_attributes = ["gender"]

            auditor = FairnessAuditor()
            auditor._threshold = 0.10
            auditor._protected_attrs = ["gender"]

        # Assign all night shifts (low desirability) to female employees
        assignments = [
            ("emp_0", "shift_0"),  # night — female
            ("emp_1", "shift_1"),  # night — female
            ("emp_2", "shift_2"),  # night — female
            ("emp_3", "shift_3"),  # morning — male
            ("emp_4", "shift_4"),  # morning — male
            ("emp_5", "shift_5"),  # morning — male
        ]
        employee_attributes = {
            "emp_0": {"gender": "F"}, "emp_1": {"gender": "F"}, "emp_2": {"gender": "F"},
            "emp_3": {"gender": "M"}, "emp_4": {"gender": "M"}, "emp_5": {"gender": "M"},
        }

        report = await auditor.audit(assignments, employees, shifts, employee_attributes)

        assert "gender" in report.bias_flags, "Should flag gender bias"
        assert report.disparity_scores["gender"] > 0.10

    @pytest.mark.asyncio
    async def test_no_bias_when_fair(self, employees, shifts):
        """Auditor should not raise flags when shifts are distributed fairly."""
        from app.services.fairness.auditor import FairnessAuditor

        with patch("app.services.fairness.auditor.get_settings") as mock_settings:
            mock_settings.return_value.anthropic_api_key = ""
            mock_settings.return_value.fairness_disparity_threshold = 0.10
            mock_settings.return_value.protected_attributes = ["gender"]

            auditor = FairnessAuditor()
            auditor._threshold = 0.10
            auditor._protected_attrs = ["gender"]

        # Interleaved night/morning across genders
        assignments = [
            ("emp_0", "shift_0"),  # night — F
            ("emp_1", "shift_3"),  # morning — F
            ("emp_2", "shift_1"),  # night — F
            ("emp_3", "shift_4"),  # morning — M
            ("emp_4", "shift_2"),  # night — M
            ("emp_5", "shift_5"),  # morning — M
        ]
        employee_attributes = {
            "emp_0": {"gender": "F"}, "emp_1": {"gender": "F"}, "emp_2": {"gender": "F"},
            "emp_3": {"gender": "M"}, "emp_4": {"gender": "M"}, "emp_5": {"gender": "M"},
        }

        report = await auditor.audit(assignments, employees, shifts, employee_attributes)

        assert "gender" not in report.bias_flags, "Should not flag fair distribution"
        assert report.overall_fairness_score > 0.8

    @pytest.mark.asyncio
    async def test_empty_assignments_returns_perfect_score(self, employees, shifts):
        from app.services.fairness.auditor import FairnessAuditor

        with patch("app.services.fairness.auditor.get_settings") as mock_settings:
            mock_settings.return_value.anthropic_api_key = ""
            mock_settings.return_value.fairness_disparity_threshold = 0.10
            mock_settings.return_value.protected_attributes = ["gender"]

            auditor = FairnessAuditor()
            auditor._threshold = 0.10
            auditor._protected_attrs = ["gender"]

        report = await auditor.audit([], employees, shifts, {})
        assert report.overall_fairness_score == 1.0


# ── API Integration Tests ──────────────────────────────────────────────────────

class TestAPIHealth:
    """Basic API smoke tests."""

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from app.main import app
        return TestClient(app)

    def test_health_check_returns_200(self, client):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data

    def test_constraint_parse_endpoint(self, client):
        response = client.post(
            "/api/v1/constraints/parse",
            json={"raw_text": "Engineers cannot work more than 5 shifts per week"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "constraint_type" in data["data"]
