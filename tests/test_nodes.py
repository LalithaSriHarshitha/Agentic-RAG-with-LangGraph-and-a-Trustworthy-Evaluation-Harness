"""Tests for the graph nodes module."""

from datetime import datetime
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.rag_agent.instrumentation import ExecutionTrace, RetrievalCall
from src.rag_agent.nodes import (
    _extract_citation_ids,
    _validate_citations,
    create_evidence_gap_analysis_node,
    create_generate_answer_node,
    create_generate_query_or_respond_node,
    create_planner_node,
    create_rewrite_question_node,
    create_subquery_map_node,
    create_synthesis_node,
)


class TestGenerateQueryOrRespondNode:
    """Tests for generate_query_or_respond node."""

    @pytest.mark.unit
    def test_create_node_returns_callable(self):
        """Test that create function returns a callable."""
        mock_model = MagicMock()
        mock_model.bind_tools.return_value = mock_model
        mock_tool = MagicMock()

        node = create_generate_query_or_respond_node(mock_model, mock_tool)

        assert callable(node)

    @pytest.mark.unit
    def test_node_invokes_model_with_messages(self):
        """Test that node invokes model with state messages."""
        mock_model = MagicMock()
        mock_bound_model = MagicMock()
        mock_model.bind_tools.return_value = mock_bound_model

        mock_response = AIMessage(content="Test response")
        mock_bound_model.invoke.return_value = mock_response

        mock_tool = MagicMock()
        mock_tool.name = "retrieve"  # Must be a string for forced retrieval logic
        node = create_generate_query_or_respond_node(mock_model, mock_tool)

        state = {"messages": [HumanMessage(content="What is RAG?")]}
        result = node(state)

        # On first pass, forced retrieval happens, so model is not invoked
        # Instead, we get an AIMessage with tool_calls for forced retrieval
        assert "messages" in result
        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], AIMessage)
        # First pass should have tool_calls for forced retrieval
        assert hasattr(result["messages"][0], "tool_calls")
        assert result["messages"][0].tool_calls is not None


class TestRewriteQuestionNode:
    """Tests for rewrite_question node."""

    @pytest.mark.unit
    def test_create_node_returns_callable(self):
        """Test that create function returns a callable."""
        mock_model = MagicMock()

        node = create_rewrite_question_node(mock_model)

        assert callable(node)

    @pytest.mark.unit
    def test_node_returns_human_message(self):
        """Test that node returns a HumanMessage with rewritten question."""
        mock_model = MagicMock()
        mock_model.invoke.return_value = AIMessage(
            content="What is retrieval-augmented generation?"
        )

        node = create_rewrite_question_node(mock_model)

        state = {"messages": [HumanMessage(content="What is RAG?")]}
        result = node(state)

        assert "messages" in result
        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], HumanMessage)
        assert result["messages"][0].content == "What is retrieval-augmented generation?"


class TestGenerateAnswerNode:
    """Tests for generate_answer node."""

    @pytest.mark.unit
    def test_create_node_returns_callable(self):
        """Test that create function returns a callable."""
        mock_model = MagicMock()

        node = create_generate_answer_node(mock_model)

        assert callable(node)

    @pytest.mark.unit
    def test_node_generates_answer(self):
        """Test that node generates an answer from context."""
        mock_model = MagicMock()
        mock_response = AIMessage(content="RAG stands for Retrieval-Augmented Generation...")
        mock_model.invoke.return_value = mock_response

        node = create_generate_answer_node(mock_model)

        state = {
            "messages": [
                HumanMessage(content="What is RAG?"),
                ToolMessage(
                    content="RAG is a technique that combines retrieval with generation...",
                    tool_call_id="123",
                ),
            ]
        }
        result = node(state)

        assert "messages" in result
        # Node returns all existing messages plus the new response
        # Original: HumanMessage + ToolMessage (2 messages)
        # Result: HumanMessage + ToolMessage + AIMessage (3 messages)
        assert len(result["messages"]) == 3
        assert isinstance(result["messages"][-1], AIMessage)
        mock_model.invoke.assert_called_once()


class TestSubqueryMapNode:
    """Tests for subquery_map node.

    These tests verify the fix for the type bug where trace.retrieval_calls += 1
    was attempted on a list instead of an integer. The fix uses ctx.record_retrieval()
    which properly appends to the list.
    """

    @pytest.mark.unit
    def test_create_node_returns_callable(self):
        """Test that create function returns a callable."""
        mock_tool = MagicMock()
        mock_tool.name = "retrieve"

        node = create_subquery_map_node(mock_tool)

        assert callable(node)

    @pytest.mark.unit
    def test_node_single_query_mode_records_retrieval_correctly(self):
        """Test that single query mode records retrieval without type errors.

        This test verifies the fix for the bug at nodes.py:731 where
        trace.retrieval_calls += 1 was attempted on a list.
        The fix uses ctx.record_retrieval() which properly appends to the list.
        """
        mock_tool = MagicMock()
        mock_tool.name = "retrieve"
        mock_tool.invoke.return_value = "Retrieved context for the question."

        node = create_subquery_map_node(mock_tool)

        # State without query plan (single query mode)
        state = {
            "messages": [HumanMessage(content="What is RAG?")],
        }

        # This should NOT raise TypeError: can only concatenate list (not "int") to list
        result = node(state)

        assert "messages" in result
        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], ToolMessage)
        # Verify retrieval was invoked
        mock_tool.invoke.assert_called_once_with("What is RAG?")

    @pytest.mark.unit
    def test_node_decomposition_mode_records_retrieval_correctly(self):
        """Test that decomposition mode records retrieval without type errors.

        This test verifies the fix for the bug at nodes.py:700 where
        trace.retrieval_calls += 1 was attempted on a list during
        subquery processing.
        """
        mock_tool = MagicMock()
        mock_tool.name = "retrieve"
        mock_tool.invoke.return_value = "Retrieved context for subquestion."

        node = create_subquery_map_node(mock_tool)

        # State with query plan that needs decomposition
        state = {
            "messages": [HumanMessage(content="Compare X and Y")],
            "__query_plan__": {
                "needs_decomposition": True,
                "subquestions": [
                    {"id": "sq_1", "question": "What is X?", "priority": 1},
                    {"id": "sq_2", "question": "What is Y?", "priority": 2},
                ],
            },
        }

        # This should NOT raise TypeError: can only concatenate list (not "int") to list
        result = node(state)

        assert "messages" in result
        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], ToolMessage)
        # Verify retrieval was invoked for each subquestion
        assert mock_tool.invoke.call_count == 2

    @pytest.mark.unit
    def test_node_stores_subquery_results(self):
        """Test that subquery results are stored in state."""
        mock_tool = MagicMock()
        mock_tool.name = "retrieve"
        # Use return_value for consistent mock behavior
        mock_tool.invoke.return_value = "Retrieved context"

        node = create_subquery_map_node(mock_tool)

        state = {
            "messages": [HumanMessage(content="Compare X and Y")],
            "__query_plan__": {
                "needs_decomposition": True,
                "subquestions": [
                    {"id": "sq_1", "question": "What is X?"},
                    {"id": "sq_2", "question": "What is Y?"},
                ],
            },
        }

        result = node(state)

        # Verify the subquery results structure exists
        assert "__subquery_results__" in result
        assert "sq_1" in result["__subquery_results__"]
        assert "sq_2" in result["__subquery_results__"]
        # Verify each subquery has the expected structure
        assert "question" in result["__subquery_results__"]["sq_1"]
        assert "context" in result["__subquery_results__"]["sq_1"]
        assert result["__subquery_results__"]["sq_1"]["question"] == "What is X?"
        assert result["__subquery_results__"]["sq_2"]["question"] == "What is Y?"


class TestEvidenceGapAnalysisNode:
    """Tests for evidence_gap_analysis node."""

    @pytest.mark.unit
    def test_create_node_returns_callable(self):
        """Test that create function returns a callable."""
        mock_model = MagicMock()
        mock_model.with_structured_output.return_value = mock_model

        node = create_evidence_gap_analysis_node(mock_model)

        assert callable(node)

    @pytest.mark.unit
    def test_node_analyzes_sufficient_evidence(self):
        """Test that node correctly identifies sufficient evidence."""
        mock_model = MagicMock()
        mock_critic = MagicMock()
        mock_model.with_structured_output.return_value = mock_critic

        # Mock the analysis response with sufficient evidence
        mock_analysis = MagicMock()
        mock_analysis.is_sufficient = True
        mock_analysis.missing_points = []
        mock_analysis.unsupported_claims = []
        mock_analysis.next_retrieval_tasks = []
        mock_analysis.confidence = 0.9
        mock_critic.invoke.return_value = mock_analysis

        node = create_evidence_gap_analysis_node(mock_model)

        state = {
            "messages": [
                HumanMessage(content="What is RAG?"),
                ToolMessage(
                    content="RAG is retrieval-augmented generation...",
                    tool_call_id="123",
                ),
            ]
        }
        result = node(state)

        # Check state updates
        assert "__evidence_gap_analysis__" in result
        assert result["__evidence_gap_analysis__"]["is_sufficient"] is True
        assert result["__evidence_gap_analysis__"]["should_generate"] is True
        assert result["__retrieval_attempts__"] == 0  # Reset on completion

    @pytest.mark.unit
    def test_node_identifies_insufficient_evidence(self):
        """Test that node correctly identifies insufficient evidence."""
        mock_model = MagicMock()
        mock_critic = MagicMock()
        mock_model.with_structured_output.return_value = mock_critic

        # Mock the analysis response with insufficient evidence
        mock_analysis = MagicMock()
        mock_analysis.is_sufficient = False
        mock_analysis.missing_points = ["Missing definition", "Missing examples"]
        mock_analysis.unsupported_claims = ["Claim about performance"]
        mock_task = MagicMock()
        mock_task.query = "What are examples of RAG?"
        mock_task.focus = "examples"
        mock_analysis.next_retrieval_tasks = [mock_task]
        mock_analysis.confidence = 0.3
        mock_critic.invoke.return_value = mock_analysis

        node = create_evidence_gap_analysis_node(mock_model, max_retrieval_attempts=2)

        state = {
            "messages": [
                HumanMessage(content="What is RAG?"),
                ToolMessage(content="Partial info...", tool_call_id="123"),
            ],
            "__retrieval_attempts__": 0,
        }
        result = node(state)

        # Check state updates
        assert "__evidence_gap_analysis__" in result
        assert result["__evidence_gap_analysis__"]["is_sufficient"] is False
        assert result["__evidence_gap_analysis__"]["should_generate"] is False
        assert result["__retrieval_attempts__"] == 1  # Incremented

    @pytest.mark.unit
    def test_node_respects_max_retrieval_attempts(self):
        """Test that node generates answer after max attempts reached."""
        mock_model = MagicMock()
        mock_critic = MagicMock()
        mock_model.with_structured_output.return_value = mock_critic

        # Evidence is insufficient but we've hit max attempts
        mock_analysis = MagicMock()
        mock_analysis.is_sufficient = False
        mock_analysis.missing_points = ["Still missing info"]
        mock_analysis.unsupported_claims = []
        mock_analysis.next_retrieval_tasks = []
        mock_analysis.confidence = 0.4
        mock_critic.invoke.return_value = mock_analysis

        node = create_evidence_gap_analysis_node(mock_model, max_retrieval_attempts=2)

        state = {
            "messages": [
                HumanMessage(content="What is RAG?"),
                ToolMessage(content="Still partial...", tool_call_id="123"),
            ],
            "__retrieval_attempts__": 2,  # Already at max
        }
        result = node(state)

        # Should generate despite insufficient evidence
        assert result["__evidence_gap_analysis__"]["should_generate"] is True
        assert result["__retrieval_attempts__"] == 0  # Reset

    @pytest.mark.unit
    def test_node_initializes_trace_before_use(self):
        """Test that trace is initialized before being used (fixes bug where trace was used before definition).

        This test ensures that when trace is not in state, it's initialized before
        being used to update retrieval call document counts.
        """
        mock_model = MagicMock()
        mock_critic = MagicMock()
        mock_model.with_structured_output.return_value = mock_critic

        mock_analysis = MagicMock()
        mock_analysis.is_sufficient = True
        mock_analysis.missing_points = []
        mock_analysis.unsupported_claims = []
        mock_analysis.next_retrieval_tasks = []
        mock_analysis.confidence = "high"
        mock_critic.invoke.return_value = mock_analysis

        node = create_evidence_gap_analysis_node(mock_model)

        # State without trace - this is the bug scenario
        # ToolMessage with multiple documents (separated by "\n\n---\n\n")
        tool_content = "Source 1 [chunk_id: chunk1] [source: doc1.pdf] [page: 1]\nContent 1\n\n---\n\nSource 2 [chunk_id: chunk2] [source: doc2.pdf] [page: 2]\nContent 2\n\n---\n\nSource 3 [chunk_id: chunk3] [source: doc3.pdf] [page: 3]\nContent 3"

        state = {
            "messages": [
                HumanMessage(content="What is RAG?"),
                ToolMessage(content=tool_content, tool_call_id="123"),
            ],
            # No __execution_trace__ in state - this would cause the bug
        }

        # This should not raise "cannot access local variable 'trace'"
        result = node(state)

        # Verify trace was created
        assert "__execution_trace__" in result
        trace = result["__execution_trace__"]
        assert trace is not None
        assert trace.question == "What is RAG?"

    @pytest.mark.unit
    def test_node_updates_document_count_in_trace(self):
        """Test that node updates retrieval call document count after retrieval."""
        mock_model = MagicMock()
        mock_critic = MagicMock()
        mock_model.with_structured_output.return_value = mock_critic

        mock_analysis = MagicMock()
        mock_analysis.is_sufficient = True
        mock_analysis.missing_points = []
        mock_analysis.unsupported_claims = []
        mock_analysis.next_retrieval_tasks = []
        mock_analysis.confidence = "high"
        mock_critic.invoke.return_value = mock_analysis

        node = create_evidence_gap_analysis_node(mock_model)

        # Create a trace with a retrieval call that has 0 documents
        trace = ExecutionTrace(question="What is RAG?", answer="")
        retrieval_call = RetrievalCall(
            query="What is RAG?",
            timestamp=datetime.now(),
            documents_retrieved=0,  # Initially 0
            metadata={},
        )
        trace.retrieval_calls.append(retrieval_call)

        # ToolMessage with 3 documents (separated by "\n\n---\n\n")
        tool_content = "Source 1 [chunk_id: chunk1] [source: doc1.pdf] [page: 1]\nContent 1\n\n---\n\nSource 2 [chunk_id: chunk2] [source: doc2.pdf] [page: 2]\nContent 2\n\n---\n\nSource 3 [chunk_id: chunk3] [source: doc3.pdf] [page: 3]\nContent 3"

        state = {
            "messages": [
                HumanMessage(content="What is RAG?"),
                ToolMessage(content=tool_content, tool_call_id="123"),
            ],
            "__execution_trace__": trace,
        }

        result = node(state)

        # Verify document count was updated
        updated_trace = result["__execution_trace__"]
        assert updated_trace.retrieval_calls[0].documents_retrieved == 3
        assert updated_trace.retrieval_calls[0].metadata.get("documents_retrieved_updated") is True

    @pytest.mark.unit
    def test_node_uses_latest_question_in_multiturn_conversation(self):
        """Test that node uses the latest HumanMessage, not the first one."""
        mock_model = MagicMock()
        mock_critic = MagicMock()
        mock_model.with_structured_output.return_value = mock_critic

        mock_analysis = MagicMock()
        mock_analysis.is_sufficient = True
        mock_analysis.missing_points = []
        mock_analysis.unsupported_claims = []
        mock_analysis.next_retrieval_tasks = []
        mock_analysis.confidence = "high"
        mock_critic.invoke.return_value = mock_analysis

        node = create_evidence_gap_analysis_node(mock_model)

        # Multiturn conversation: first question, then answer, then second question
        state = {
            "messages": [
                HumanMessage(content="What is the most conductive element?"),
                AIMessage(content="Silver is the most conductive element."),
                HumanMessage(content="What are the phases of matter?"),  # Latest question
                ToolMessage(content="Solid, liquid, gas, plasma...", tool_call_id="123"),
            ],
        }

        result = node(state)

        # Verify trace was initialized with the LATEST question, not the first
        trace = result["__execution_trace__"]
        assert trace.question == "What are the phases of matter?"

        # Verify the critic was called with the latest question
        call_args = mock_critic.invoke.call_args[0][0]
        prompt = call_args[0]["content"]
        assert "What are the phases of matter?" in prompt
        assert "What is the most conductive element?" not in prompt


class TestPlannerNode:
    """Tests for planner node."""

    @pytest.mark.unit
    def test_create_node_returns_callable(self):
        """Test that create function returns a callable."""
        mock_model = MagicMock()
        mock_model.with_structured_output.return_value = mock_model

        node = create_planner_node(mock_model)

        assert callable(node)

    @pytest.mark.unit
    def test_node_creates_decomposition_plan(self):
        """Test that node creates decomposition plan for complex queries."""
        mock_model = MagicMock()
        mock_planner = MagicMock()
        mock_model.with_structured_output.return_value = mock_planner

        # Mock a query plan with subquestions
        mock_plan = MagicMock()
        mock_plan.needs_decomposition = True
        mock_plan.reasoning = "This is a comparison question"
        mock_plan.global_constraints = ["Must compare both"]

        mock_sq1 = MagicMock()
        mock_sq1.id = "sq_1"
        mock_sq1.question = "What is X?"
        mock_sq1.must_have_constraints = []
        mock_sq1.expected_answer_type = "definition"
        mock_sq1.priority = 1

        mock_sq2 = MagicMock()
        mock_sq2.id = "sq_2"
        mock_sq2.question = "What is Y?"
        mock_sq2.must_have_constraints = []
        mock_sq2.expected_answer_type = "definition"
        mock_sq2.priority = 2

        mock_plan.subquestions = [mock_sq1, mock_sq2]
        mock_plan.stop_condition = "all answered"
        mock_planner.invoke.return_value = mock_plan

        node = create_planner_node(mock_model)

        state = {"messages": [HumanMessage(content="Compare X and Y")]}
        result = node(state)

        # Check query plan in state
        assert "__query_plan__" in result
        assert result["__query_plan__"]["needs_decomposition"] is True
        assert len(result["__query_plan__"]["subquestions"]) == 2
        assert result["__query_plan__"]["subquestions"][0]["question"] == "What is X?"
        assert result["__query_plan__"]["subquestions"][1]["question"] == "What is Y?"

    @pytest.mark.unit
    def test_node_skips_decomposition_for_simple_queries(self):
        """Test that node skips decomposition for simple queries."""
        mock_model = MagicMock()
        mock_planner = MagicMock()
        mock_model.with_structured_output.return_value = mock_planner

        # Mock a simple query that doesn't need decomposition
        mock_plan = MagicMock()
        mock_plan.needs_decomposition = False
        mock_plan.subquestions = []
        mock_plan.global_constraints = []
        mock_plan.stop_condition = ""
        mock_plan.reasoning = "Simple factual question"
        mock_planner.invoke.return_value = mock_plan

        node = create_planner_node(mock_model)

        state = {"messages": [HumanMessage(content="What is RAG?")]}
        result = node(state)

        # Check query plan indicates no decomposition needed
        assert "__query_plan__" in result
        assert result["__query_plan__"]["needs_decomposition"] is False
        assert len(result["__query_plan__"]["subquestions"]) == 0


class TestSynthesisNode:
    """Tests for synthesis node."""

    @pytest.mark.unit
    def test_create_node_returns_callable(self):
        """Test that create function returns a callable."""
        mock_model = MagicMock()

        node = create_synthesis_node(mock_model)

        assert callable(node)

    @pytest.mark.unit
    def test_node_synthesizes_single_query_answer(self):
        """Test synthesis in single query mode (no decomposition)."""
        mock_model = MagicMock()
        mock_response = AIMessage(content="RAG combines retrieval with generation [Source 1].")
        mock_model.invoke.return_value = mock_response

        node = create_synthesis_node(mock_model)

        state = {
            "messages": [
                HumanMessage(content="What is RAG?"),
                ToolMessage(
                    content="[Source 1] RAG is a technique...",
                    tool_call_id="123",
                ),
            ]
        }
        result = node(state)

        assert "messages" in result
        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], AIMessage)
        mock_model.invoke.assert_called_once()

    @pytest.mark.unit
    def test_node_synthesizes_multi_subquestion_answer(self):
        """Test synthesis with multiple subquestions."""
        mock_model = MagicMock()
        mock_response = AIMessage(
            content="X is A [Source 1] while Y is B [Source 2]. They differ in C."
        )
        mock_model.invoke.return_value = mock_response

        node = create_synthesis_node(mock_model)

        state = {
            "messages": [
                HumanMessage(content="Compare X and Y"),
                ToolMessage(
                    content="[Source 1] X is A... [Source 2] Y is B...",
                    tool_call_id="123",
                ),
            ],
            "__query_plan__": {
                "needs_decomposition": True,
                "subquestions": [
                    {"question": "What is X?"},
                    {"question": "What is Y?"},
                ],
                "global_constraints": ["Must compare both"],
            },
        }
        result = node(state)

        assert "messages" in result
        assert isinstance(result["messages"][0], AIMessage)
        # Verify the prompt included subquestions (model was invoked)
        mock_model.invoke.assert_called_once()

    @pytest.mark.unit
    def test_node_cleans_integrated_answer_headers(self):
        """Test that node removes INTEGRATED ANSWER headers from response."""
        mock_model = MagicMock()
        # Simulate LLM adding headers despite instructions
        mock_response = AIMessage(
            content="SUBQUESTIONS:\n1. Answer 1\n2. Answer 2\n\nINTEGRATED ANSWER: Final answer here."
        )
        mock_model.invoke.return_value = mock_response

        node = create_synthesis_node(mock_model)

        state = {
            "messages": [
                HumanMessage(content="Compare X and Y"),
                ToolMessage(content="Context...", tool_call_id="123"),
            ],
            "__query_plan__": {
                "needs_decomposition": True,
                "subquestions": [{"question": "Q1"}, {"question": "Q2"}],
                "global_constraints": [],
            },
        }
        result = node(state)

        # The integrated answer should be extracted
        answer = result["messages"][0].content
        assert "INTEGRATED ANSWER:" not in answer
        assert "Final answer here" in answer

    @pytest.mark.unit
    def test_node_handles_missing_tool_message(self):
        """Test node handles state without ToolMessage gracefully."""
        mock_model = MagicMock()
        mock_response = AIMessage(content="I don't have enough context to answer.")
        mock_model.invoke.return_value = mock_response

        node = create_synthesis_node(mock_model)

        # State without ToolMessage
        state = {
            "messages": [HumanMessage(content="What is RAG?")],
        }
        result = node(state)

        # Should still return a response
        assert "messages" in result
        assert isinstance(result["messages"][0], AIMessage)


class TestGenerateAnswerNodeEdgeCases:
    """Additional tests for generate_answer node edge cases."""

    @pytest.mark.unit
    def test_node_handles_empty_context(self):
        """Test node handles empty context gracefully."""
        mock_model = MagicMock()
        mock_response = AIMessage(content="I don't have enough information to answer.")
        mock_model.invoke.return_value = mock_response

        node = create_generate_answer_node(mock_model)

        state = {
            "messages": [
                HumanMessage(content="What is X?"),
                ToolMessage(content="", tool_call_id="123"),
            ]
        }
        result = node(state)

        assert "messages" in result
        assert isinstance(result["messages"][-1], AIMessage)

    @pytest.mark.unit
    def test_node_finds_tool_message_not_at_end(self):
        """Test node finds ToolMessage when it's not the last message."""
        mock_model = MagicMock()
        mock_response = AIMessage(content="The answer is X [Source 1].")
        mock_model.invoke.return_value = mock_response

        node = create_generate_answer_node(mock_model)

        state = {
            "messages": [
                HumanMessage(content="What is X?"),
                ToolMessage(content="[Source 1] X is defined as...", tool_call_id="123"),
                AIMessage(content="Let me check that."),  # Extra message after tool
            ]
        }
        result = node(state)

        # Should still find and use the ToolMessage
        assert "messages" in result
        mock_model.invoke.assert_called_once()

    @pytest.mark.unit
    def test_node_preserves_execution_trace(self):
        """Test that node preserves execution trace in result."""
        mock_model = MagicMock()
        mock_response = AIMessage(content="Answer with trace.")
        mock_model.invoke.return_value = mock_response

        node = create_generate_answer_node(mock_model)

        # Create a mock trace
        trace = ExecutionTrace(question="Test question", answer="")

        state = {
            "messages": [
                HumanMessage(content="Test question"),
                ToolMessage(content="Context...", tool_call_id="123"),
            ],
            "__execution_trace__": trace,
        }
        result = node(state)

        # Trace should be preserved and updated
        assert "__execution_trace__" in result
        assert result["__execution_trace__"].answer == "Answer with trace."


class TestCitationHelpers:
    """Tests for citation validation helper functions."""

    @pytest.mark.unit
    def test_extract_citation_ids_source_format(self):
        """Test extracting Source N format citations."""
        answer = "This is true [Source 1] and also [Source 2]."
        citations = _extract_citation_ids(answer)
        assert "Source 1" in citations
        assert "Source 2" in citations

    @pytest.mark.unit
    def test_extract_citation_ids_chunk_format(self):
        """Test extracting chunk_id format citations."""
        answer = "This is from [^chunk_abc] and [^chunk_xyz]."
        citations = _extract_citation_ids(answer)
        assert "chunk_abc" in citations
        assert "chunk_xyz" in citations

    @pytest.mark.unit
    def test_extract_citation_ids_mixed_format(self):
        """Test extracting mixed citation formats."""
        answer = "From [Source 1] and [^chunk_abc]."
        citations = _extract_citation_ids(answer)
        assert "Source 1" in citations
        assert "chunk_abc" in citations

    @pytest.mark.unit
    def test_extract_citation_ids_no_citations(self):
        """Test extracting from text with no citations."""
        answer = "This text has no citations."
        citations = _extract_citation_ids(answer)
        assert len(citations) == 0

    @pytest.mark.unit
    def test_validate_citations_all_valid(self):
        """Test citation validation when all are valid."""
        answer = "This is true [Source 1]."
        context = "Source 1: This is true."
        cleaned, all_valid = _validate_citations(answer, context)
        assert all_valid is True
        assert cleaned == answer

    @pytest.mark.unit
    def test_validate_citations_removes_invalid(self):
        """Test that invalid citations are removed."""
        answer = "This is true [Source 1] and false [Source 99]."
        context = "Source 1: This is true."
        cleaned, all_valid = _validate_citations(answer, context)
        assert all_valid is False
        assert "[Source 1]" in cleaned
        assert "[Source 99]" not in cleaned

    @pytest.mark.unit
    def test_validate_citations_no_citations(self):
        """Test validation with no citations returns as-is."""
        answer = "No citations here."
        context = "Some context."
        cleaned, all_valid = _validate_citations(answer, context)
        assert all_valid is True
        assert cleaned == answer

    @pytest.mark.unit
    def test_validate_citations_chunk_id_format(self):
        """Test validation of chunk_id format citations."""
        answer = "This is from [^chunk_abc]."
        context = "[chunk_id: chunk_abc] Some content."
        cleaned, all_valid = _validate_citations(answer, context)
        assert all_valid is True
        assert cleaned == answer


class TestGenerateQueryOrRespondNodeHyDE:
    """Tests for HyDE-related functionality in generate_query_or_respond node."""

    @pytest.mark.unit
    def test_node_with_hyde_expander(self):
        """Test node with HyDE expander enabled."""
        mock_model = MagicMock()
        mock_bound_model = MagicMock()
        mock_model.bind_tools.return_value = mock_bound_model

        mock_response = AIMessage(content="Response")
        mock_bound_model.invoke.return_value = mock_response

        mock_tool = MagicMock()
        mock_tool.name = "retrieve"

        # Create mock HyDE expander
        mock_hyde_expander = MagicMock()
        mock_hyde_expander.expand.return_value = "Hypothetical document about RAG"

        node = create_generate_query_or_respond_node(
            mock_model, mock_tool, hyde_expander=mock_hyde_expander, enable_hyde=True
        )

        state = {"messages": [HumanMessage(content="What is RAG?")]}
        result = node(state)

        # Should have invoked HyDE expander
        mock_hyde_expander.expand.assert_called_once_with("What is RAG?")
        assert "messages" in result

    @pytest.mark.unit
    def test_node_with_hyde_router_decides_no_hyde(self):
        """Test node when HyDE router decides not to use HyDE."""
        mock_model = MagicMock()
        mock_bound_model = MagicMock()
        mock_model.bind_tools.return_value = mock_bound_model

        mock_response = AIMessage(content="Response")
        mock_bound_model.invoke.return_value = mock_response

        mock_tool = MagicMock()
        mock_tool.name = "retrieve"

        mock_hyde_expander = MagicMock()
        mock_hyde_router = MagicMock()
        mock_hyde_router.should_use_hyde.return_value = (False, "factual", {})

        node = create_generate_query_or_respond_node(
            mock_model,
            mock_tool,
            hyde_expander=mock_hyde_expander,
            hyde_router=mock_hyde_router,
            enable_hyde=True,
        )

        state = {"messages": [HumanMessage(content="What is RAG?")]}
        result = node(state)

        # Router should be called but expander should NOT
        mock_hyde_router.should_use_hyde.assert_called_once()
        mock_hyde_expander.expand.assert_not_called()
        assert "messages" in result

    @pytest.mark.unit
    def test_node_with_hyde_expander_exception_handling(self):
        """Test node handles HyDE expander exceptions gracefully."""
        mock_model = MagicMock()
        mock_bound_model = MagicMock()
        mock_model.bind_tools.return_value = mock_bound_model

        mock_response = AIMessage(content="Response")
        mock_bound_model.invoke.return_value = mock_response

        mock_tool = MagicMock()
        mock_tool.name = "retrieve"

        # HyDE expander that raises exception
        mock_hyde_expander = MagicMock()
        mock_hyde_expander.expand.side_effect = Exception("HyDE expansion failed")

        node = create_generate_query_or_respond_node(
            mock_model, mock_tool, hyde_expander=mock_hyde_expander, enable_hyde=True
        )

        state = {"messages": [HumanMessage(content="What is RAG?")]}
        result = node(state)

        # Should still complete without error
        assert "messages" in result


class TestSynthesisNodeEdgeCases:
    """Additional edge case tests for synthesis node."""

    @pytest.mark.unit
    def test_node_extracts_from_subquestions_format(self):
        """Test extraction when response has SUBQUESTIONS format."""
        mock_model = MagicMock()
        # Simulate LLM returning with SUBQUESTIONS but no INTEGRATED ANSWER
        mock_response = AIMessage(
            content="SUBQUESTIONS:\n1. First answer\n2. Second answer\n\nThe final summary is that X and Y are related."
        )
        mock_model.invoke.return_value = mock_response

        node = create_synthesis_node(mock_model)

        state = {
            "messages": [
                HumanMessage(content="Compare X and Y"),
                ToolMessage(content="Source 1: X info\n\nSource 2: Y info", tool_call_id="123"),
            ],
            "__query_plan__": {
                "needs_decomposition": True,
                "subquestions": [{"question": "What is X?"}, {"question": "What is Y?"}],
                "global_constraints": [],
            },
        }
        result = node(state)

        # Should extract the final paragraph
        answer = result["messages"][0].content
        assert "final summary" in answer.lower() or "X and Y" in answer

    @pytest.mark.unit
    def test_node_validates_and_cleans_citations(self):
        """Test that synthesis validates and cleans invalid citations."""
        mock_model = MagicMock()
        # Response with a citation that doesn't exist in context
        mock_response = AIMessage(content="This is true [Source 1] and also [Source 99].")
        mock_model.invoke.return_value = mock_response

        node = create_synthesis_node(mock_model)

        state = {
            "messages": [
                HumanMessage(content="What is X?"),
                ToolMessage(content="Source 1: X is defined as...", tool_call_id="123"),
            ],
        }
        result = node(state)

        # Invalid citation [Source 99] should be removed
        answer = result["messages"][0].content
        assert "[Source 1]" in answer
        assert "[Source 99]" not in answer


class TestRewriteQuestionNodeGapAnalysis:
    """Tests for rewrite_question node with gap analysis."""

    @pytest.mark.unit
    def test_node_uses_gap_analysis_retrieval_tasks(self):
        """Test that node uses retrieval tasks from gap analysis."""
        mock_model = MagicMock()

        node = create_rewrite_question_node(mock_model)

        state = {
            "messages": [HumanMessage(content="What is RAG?")],
            "__evidence_gap_analysis__": {
                "next_retrieval_tasks": [{"query": "RAG examples use cases", "focus": "examples"}],
                "missing_points": ["Missing examples"],
            },
            "__retrieval_attempts__": 1,
        }
        result = node(state)

        # Should use the gap analysis query, NOT invoke the model
        assert "messages" in result
        assert isinstance(result["messages"][0], HumanMessage)
        # The rewritten query should be from gap analysis
        assert result["messages"][0].content == "RAG examples use cases"
        # Model should NOT be invoked when using gap analysis task
        mock_model.invoke.assert_not_called()

    @pytest.mark.unit
    def test_node_uses_missing_points_when_no_tasks(self):
        """Test that node uses missing points when no retrieval tasks."""
        mock_model = MagicMock()
        mock_model.invoke.return_value = AIMessage(content="What are RAG examples?")

        node = create_rewrite_question_node(mock_model)

        state = {
            "messages": [HumanMessage(content="What is RAG?")],
            "__evidence_gap_analysis__": {
                "next_retrieval_tasks": [],
                "missing_points": ["Missing examples", "Missing use cases"],
            },
            "__retrieval_attempts__": 1,
        }
        result = node(state)

        # Should invoke model to generate query from missing points
        mock_model.invoke.assert_called_once()
        assert "messages" in result
        assert isinstance(result["messages"][0], HumanMessage)

    @pytest.mark.unit
    def test_node_standard_rewrite_without_gap_analysis(self):
        """Test standard rewriting when no gap analysis available."""
        mock_model = MagicMock()
        mock_model.invoke.return_value = AIMessage(
            content="What is retrieval-augmented generation?"
        )

        node = create_rewrite_question_node(mock_model)

        state = {
            "messages": [HumanMessage(content="What is RAG?")],
            # No gap analysis in state
        }
        result = node(state)

        # Should use standard rewriting
        mock_model.invoke.assert_called_once()
        assert "messages" in result
        assert result["messages"][0].content == "What is retrieval-augmented generation?"
