"""Tests for the models module."""

import pytest
from pydantic import ValidationError

from src.rag_agent.models import (
    CitedAnswer,
    Claim,
    EvidenceGapAnalysis,
    QueryPlan,
    RetrievalTask,
    SubQuestion,
)


class TestClaim:
    """Tests for Claim model."""

    @pytest.mark.unit
    def test_create_claim_with_citations(self):
        """Test creating a Claim with citations."""
        claim = Claim(claim_text="RAG is a technique", citation_ids=["chunk_1", "chunk_2"])
        assert claim.claim_text == "RAG is a technique"
        assert claim.citation_ids == ["chunk_1", "chunk_2"]

    @pytest.mark.unit
    def test_create_claim_without_citations(self):
        """Test creating a Claim without citations (default empty list)."""
        claim = Claim(claim_text="RAG is a technique")
        assert claim.claim_text == "RAG is a technique"
        assert claim.citation_ids == []

    @pytest.mark.unit
    def test_claim_missing_text(self):
        """Test that missing claim_text raises validation error."""
        with pytest.raises(ValidationError):
            Claim()


class TestCitedAnswer:
    """Tests for CitedAnswer model."""

    @pytest.mark.unit
    def test_create_cited_answer(self):
        """Test creating a CitedAnswer with claims."""
        claim = Claim(claim_text="RAG is a technique", citation_ids=["chunk_1"])
        answer = CitedAnswer(
            claims=[claim],
            final_answer_markdown="RAG is a technique [Source 1]",
            missing_evidence_claims=[],
        )
        assert len(answer.claims) == 1
        assert answer.final_answer_markdown == "RAG is a technique [Source 1]"
        assert answer.missing_evidence_claims == []

    @pytest.mark.unit
    def test_create_cited_answer_with_defaults(self):
        """Test creating a CitedAnswer with default empty lists."""
        answer = CitedAnswer(final_answer_markdown="Answer")
        assert answer.claims == []
        assert answer.missing_evidence_claims == []
        assert answer.final_answer_markdown == "Answer"

    @pytest.mark.unit
    def test_cited_answer_missing_final_answer(self):
        """Test that missing final_answer_markdown raises validation error."""
        with pytest.raises(ValidationError):
            CitedAnswer()


class TestRetrievalTask:
    """Tests for RetrievalTask model."""

    @pytest.mark.unit
    def test_create_retrieval_task(self):
        """Test creating a RetrievalTask."""
        task = RetrievalTask(query="What is RAG?", focus="Definition of RAG")
        assert task.query == "What is RAG?"
        assert task.focus == "Definition of RAG"

    @pytest.mark.unit
    def test_retrieval_task_missing_fields(self):
        """Test that missing required fields raise validation errors."""
        with pytest.raises(ValidationError):
            RetrievalTask(query="What is RAG?")
        with pytest.raises(ValidationError):
            RetrievalTask(focus="Definition")


class TestEvidenceGapAnalysis:
    """Tests for EvidenceGapAnalysis model."""

    @pytest.mark.unit
    def test_create_evidence_gap_analysis_sufficient(self):
        """Test creating EvidenceGapAnalysis with sufficient evidence."""
        analysis = EvidenceGapAnalysis(
            is_sufficient=True,
            missing_points=[],
            unsupported_claims=[],
            next_retrieval_tasks=[],
            confidence="high",
        )
        assert analysis.is_sufficient is True
        assert analysis.confidence == "high"
        assert analysis.missing_points == []
        assert analysis.unsupported_claims == []
        assert analysis.next_retrieval_tasks == []

    @pytest.mark.unit
    def test_create_evidence_gap_analysis_insufficient(self):
        """Test creating EvidenceGapAnalysis with insufficient evidence."""
        task = RetrievalTask(query="What is RAG?", focus="Definition")
        analysis = EvidenceGapAnalysis(
            is_sufficient=False,
            missing_points=["Definition of RAG"],
            unsupported_claims=["claim_1"],
            next_retrieval_tasks=[task],
            confidence="low",
        )
        assert analysis.is_sufficient is False
        assert len(analysis.missing_points) == 1
        assert len(analysis.unsupported_claims) == 1
        assert len(analysis.next_retrieval_tasks) == 1
        assert analysis.confidence == "low"

    @pytest.mark.unit
    def test_evidence_gap_analysis_defaults(self):
        """Test EvidenceGapAnalysis with default values."""
        analysis = EvidenceGapAnalysis(is_sufficient=True)
        assert analysis.is_sufficient is True
        assert analysis.missing_points == []
        assert analysis.unsupported_claims == []
        assert analysis.next_retrieval_tasks == []
        assert analysis.confidence == "medium"

    @pytest.mark.unit
    def test_evidence_gap_analysis_missing_is_sufficient(self):
        """Test that missing is_sufficient raises validation error."""
        with pytest.raises(ValidationError):
            EvidenceGapAnalysis()


class TestSubQuestion:
    """Tests for SubQuestion model."""

    @pytest.mark.unit
    def test_create_subquestion(self):
        """Test creating a SubQuestion."""
        subq = SubQuestion(
            id="sq1",
            question="What is RAG?",
            must_have_constraints=["time_range: 2020-2024"],
            expected_answer_type="factual",
            priority="high",
        )
        assert subq.id == "sq1"
        assert subq.question == "What is RAG?"
        assert len(subq.must_have_constraints) == 1
        assert subq.expected_answer_type == "factual"
        assert subq.priority == "high"

    @pytest.mark.unit
    def test_subquestion_defaults(self):
        """Test SubQuestion with default values."""
        subq = SubQuestion(id="sq1", question="What is RAG?")
        assert subq.id == "sq1"
        assert subq.question == "What is RAG?"
        assert subq.must_have_constraints == []
        assert subq.expected_answer_type == "factual"
        assert subq.priority == "normal"

    @pytest.mark.unit
    def test_subquestion_missing_required_fields(self):
        """Test that missing required fields raise validation errors."""
        with pytest.raises(ValidationError):
            SubQuestion(question="What is RAG?")
        with pytest.raises(ValidationError):
            SubQuestion(id="sq1")


class TestQueryPlan:
    """Tests for QueryPlan model."""

    @pytest.mark.unit
    def test_create_query_plan_no_decomposition(self):
        """Test creating a QueryPlan that doesn't need decomposition."""
        plan = QueryPlan(
            needs_decomposition=False,
            subquestions=[],
            global_constraints=[],
            stop_condition="all_subquestions_answered",
            reasoning="Simple question",
        )
        assert plan.needs_decomposition is False
        assert plan.subquestions == []
        assert plan.global_constraints == []
        assert plan.reasoning == "Simple question"

    @pytest.mark.unit
    def test_create_query_plan_with_decomposition(self):
        """Test creating a QueryPlan that needs decomposition."""
        subq1 = SubQuestion(id="sq1", question="What is RAG?")
        subq2 = SubQuestion(id="sq2", question="What is fine-tuning?")
        plan = QueryPlan(
            needs_decomposition=True,
            subquestions=[subq1, subq2],
            global_constraints=["time_range: 2020-2024"],
            stop_condition="all_subquestions_answered",
            reasoning="Complex comparison question",
        )
        assert plan.needs_decomposition is True
        assert len(plan.subquestions) == 2
        assert len(plan.global_constraints) == 1
        assert plan.reasoning == "Complex comparison question"

    @pytest.mark.unit
    def test_query_plan_defaults(self):
        """Test QueryPlan with default values."""
        plan = QueryPlan(needs_decomposition=False)
        assert plan.needs_decomposition is False
        assert plan.subquestions == []
        assert plan.global_constraints == []
        assert plan.stop_condition == "all_subquestions_answered"
        assert plan.reasoning == ""

    @pytest.mark.unit
    def test_query_plan_missing_needs_decomposition(self):
        """Test that missing needs_decomposition raises validation error."""
        with pytest.raises(ValidationError):
            QueryPlan()

    @pytest.mark.unit
    def test_query_plan_handles_none_values(self):
        """Test that QueryPlan converts None to empty lists for list fields."""
        # Simulate LLM returning None for list fields
        plan = QueryPlan(
            needs_decomposition=True,
            subquestions=[
                SubQuestion(id="sq1", question="Test?", must_have_constraints=None),
                SubQuestion(id="sq2", question="Test2?", must_have_constraints=None),
            ],
            global_constraints=None,
        )
        # None values should be converted to empty lists
        assert plan.global_constraints == []
        assert plan.subquestions[0].must_have_constraints == []
        assert plan.subquestions[1].must_have_constraints == []
