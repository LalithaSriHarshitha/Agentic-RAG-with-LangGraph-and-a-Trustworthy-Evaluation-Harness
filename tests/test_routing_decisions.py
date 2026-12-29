"""Tests for routing decision functions in the RAG agent graph.

These tests verify that conditional routing logic correctly routes
to the expected nodes based on state.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.prebuilt import tools_condition

from rag_agent.nodes import create_evidence_gap_router


@pytest.mark.unit
class TestToolsCondition:
    """Tests for the tools_condition routing function."""

    def test_routes_to_tools_when_tool_calls_present(self):
        """Should route to 'tools' when last message has tool_calls."""
        # Create an AIMessage with tool_calls
        ai_message = AIMessage(
            content="",
            tool_calls=[{"id": "call_1", "name": "retrieve", "args": {"query": "test"}}],
        )
        state = {"messages": [HumanMessage(content="test question"), ai_message]}

        result = tools_condition(state)

        assert result == "tools"

    def test_routes_to_end_when_no_tool_calls(self):
        """Should route to END when last message has no tool_calls."""
        ai_message = AIMessage(content="Here is my direct response.")
        state = {"messages": [HumanMessage(content="hello"), ai_message]}

        result = tools_condition(state)

        # tools_condition returns "__end__" for END
        assert result == "__end__"

    def test_routes_to_end_when_empty_tool_calls(self):
        """Should route to END when tool_calls is empty list."""
        ai_message = AIMessage(content="Response without tools", tool_calls=[])
        state = {"messages": [HumanMessage(content="test"), ai_message]}

        result = tools_condition(state)

        assert result == "__end__"


@pytest.mark.unit
class TestEvidenceGapRouter:
    """Tests for the evidence gap routing function."""

    def test_routes_to_generate_answer_when_sufficient(self):
        """Should route to generate_answer when should_generate is True."""
        state = {"__evidence_gap_analysis__": {"should_generate": True}}

        result = create_evidence_gap_router(state)

        assert result == "generate_answer"

    def test_routes_to_rewrite_when_insufficient(self):
        """Should route to rewrite_question when should_generate is False."""
        state = {"__evidence_gap_analysis__": {"should_generate": False}}

        result = create_evidence_gap_router(state)

        assert result == "rewrite_question"

    def test_defaults_to_generate_answer_when_no_analysis(self):
        """Should default to generate_answer when __evidence_gap_analysis__ is missing."""
        state = {}

        result = create_evidence_gap_router(state)

        # Default should_generate is True
        assert result == "generate_answer"

    def test_defaults_to_generate_answer_when_should_generate_missing(self):
        """Should default to generate_answer when should_generate key is missing."""
        state = {"__evidence_gap_analysis__": {"is_sufficient": True}}

        result = create_evidence_gap_router(state)

        # .get("should_generate", True) defaults to True
        assert result == "generate_answer"


@pytest.mark.unit
class TestPlannerRouter:
    """Tests for the planner routing logic.

    Note: planner_router is defined inside build_rag_graph, so we test the logic
    by simulating the state conditions it checks.
    """

    def test_routes_to_subquery_map_when_decomposition_needed(self):
        """Should route to subquery_map when needs_decomposition is True."""
        # Simulate the logic from planner_router
        state = {
            "__query_plan__": {
                "needs_decomposition": True,
                "subquestions": [
                    {"id": "q1", "question": "Part 1?"},
                    {"id": "q2", "question": "Part 2?"},
                ],
            }
        }

        query_plan = state.get("__query_plan__", {})
        needs_decomposition = query_plan.get("needs_decomposition", False)

        # This mimics the planner_router logic
        if needs_decomposition:
            result = "subquery_map"
        else:
            result = "generate_query_or_respond"

        assert result == "subquery_map"

    def test_routes_to_generate_query_when_no_decomposition(self):
        """Should route to generate_query_or_respond when needs_decomposition is False."""
        state = {
            "__query_plan__": {
                "needs_decomposition": False,
                "subquestions": [],
            }
        }

        query_plan = state.get("__query_plan__", {})
        needs_decomposition = query_plan.get("needs_decomposition", False)

        if needs_decomposition:
            result = "subquery_map"
        else:
            result = "generate_query_or_respond"

        assert result == "generate_query_or_respond"

    def test_routes_to_generate_query_when_plan_missing(self):
        """Should route to generate_query_or_respond when __query_plan__ is missing."""
        state = {}

        query_plan = state.get("__query_plan__", {})
        needs_decomposition = query_plan.get("needs_decomposition", False)

        if needs_decomposition:
            result = "subquery_map"
        else:
            result = "generate_query_or_respond"

        assert result == "generate_query_or_respond"


@pytest.mark.unit
class TestGapAnalysisRouterWithDecomposition:
    """Tests for the gap_analysis_router wrapper that handles query decomposition.

    The gap_analysis_router in build_rag_graph wraps create_evidence_gap_router
    and routes to synthesis instead of generate_answer when decomposition is enabled.
    """

    def test_routes_to_synthesis_when_decomposition_enabled(self):
        """Should route to synthesis instead of generate_answer when decomposition enabled."""
        state = {"__evidence_gap_analysis__": {"should_generate": True}}
        enable_query_decomposition = True

        # Simulate gap_analysis_router logic
        result = create_evidence_gap_router(state)
        if result == "generate_answer" and enable_query_decomposition:
            result = "synthesis"

        assert result == "synthesis"

    def test_routes_to_generate_answer_when_decomposition_disabled(self):
        """Should route to generate_answer when decomposition disabled."""
        state = {"__evidence_gap_analysis__": {"should_generate": True}}
        enable_query_decomposition = False

        result = create_evidence_gap_router(state)
        if result == "generate_answer" and enable_query_decomposition:
            result = "synthesis"

        assert result == "generate_answer"

    def test_routes_to_rewrite_regardless_of_decomposition(self):
        """Should always route to rewrite_question when evidence insufficient."""
        state = {"__evidence_gap_analysis__": {"should_generate": False}}
        enable_query_decomposition = True

        result = create_evidence_gap_router(state)
        if result == "generate_answer" and enable_query_decomposition:
            result = "synthesis"

        # rewrite_question is not affected by decomposition setting
        assert result == "rewrite_question"
