"""Tests for the state module type definitions."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from rag_agent.state import (
    EvidenceGapAnalysisDict,
    QueryPlanDict,
    RAGAgentState,
    State,
    SubQueryResultDict,
    SubQuestionDict,
)


@pytest.mark.unit
class TestStateTypes:
    """Tests for state type definitions."""

    def test_evidence_gap_analysis_dict_structure(self):
        """Test EvidenceGapAnalysisDict accepts valid structure."""
        analysis: EvidenceGapAnalysisDict = {
            "is_sufficient": True,
            "missing_points": [],
            "unsupported_claims": [],
            "confidence": 0.95,
            "should_generate": True,
            "next_retrieval_tasks": [],
        }
        assert analysis["is_sufficient"] is True
        assert analysis["confidence"] == 0.95

    def test_subquestion_dict_structure(self):
        """Test SubQuestionDict accepts valid structure."""
        sq: SubQuestionDict = {
            "id": "sq_1",
            "question": "What is X?",
            "must_have_constraints": ["must mention A"],
            "expected_answer_type": "definition",
            "priority": "high",
        }
        assert sq["id"] == "sq_1"
        assert sq["priority"] == "high"

    def test_query_plan_dict_structure(self):
        """Test QueryPlanDict accepts valid structure."""
        plan: QueryPlanDict = {
            "needs_decomposition": True,
            "subquestions": [
                {"id": "sq_1", "question": "What is X?", "priority": "high"},
            ],
            "global_constraints": ["Compare both"],
            "stop_condition": "all answered",
            "reasoning": "Complex comparison question",
        }
        assert plan["needs_decomposition"] is True
        assert len(plan["subquestions"]) == 1

    def test_subquery_result_dict_structure(self):
        """Test SubQueryResultDict accepts valid structure."""
        result: SubQueryResultDict = {
            "question": "What is X?",
            "context": "X is defined as...",
        }
        assert result["question"] == "What is X?"

        # Also test with error
        error_result: SubQueryResultDict = {
            "question": "What is Y?",
            "error": "Retrieval failed",
        }
        assert "error" in error_result

    def test_rag_agent_state_structure(self):
        """Test RAGAgentState accepts valid structure."""
        state: RAGAgentState = {
            "messages": [HumanMessage(content="What is RAG?")],
            "__retrieval_attempts__": 0,
        }
        assert len(state["messages"]) == 1
        assert state["__retrieval_attempts__"] == 0

    def test_rag_agent_state_with_all_fields(self):
        """Test RAGAgentState with all optional fields."""
        state: RAGAgentState = {
            "messages": [
                HumanMessage(content="What is RAG?"),
                AIMessage(content="RAG is..."),
            ],
            "__execution_trace__": None,
            "__evidence_gap_analysis__": {
                "is_sufficient": True,
                "should_generate": True,
            },
            "__retrieval_attempts__": 1,
            "__query_plan__": {
                "needs_decomposition": False,
                "subquestions": [],
            },
            "__subquery_results__": {},
            "__rewrite_attempts__": 0,
            "__relevance_grade__": "relevant",
        }
        assert state["__relevance_grade__"] == "relevant"
        assert state["__retrieval_attempts__"] == 1

    def test_state_alias_accepts_dict(self):
        """Test State type alias accepts plain dict."""
        # State is a union type that accepts both RAGAgentState and dict[str, Any]
        state: State = {"messages": [HumanMessage(content="test")], "custom_field": 123}
        assert state["custom_field"] == 123

    def test_state_alias_accepts_typed_state(self):
        """Test State type alias accepts RAGAgentState."""
        state: State = {
            "messages": [HumanMessage(content="test")],
            "__retrieval_attempts__": 0,
        }
        assert "__retrieval_attempts__" in state
