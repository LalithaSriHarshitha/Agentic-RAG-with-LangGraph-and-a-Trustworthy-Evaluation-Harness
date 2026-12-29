"""Integration tests for RAG agent graph execution paths.

These tests verify end-to-end graph execution using controlled LLM responses
to deterministically test different execution paths.
"""

from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from rag_agent.graph import build_rag_graph, create_retriever_tool
from rag_agent.models import EvidenceGapAnalysis, QueryPlan, RetrievalTask, SubQuestion


class SequentialMockLLM:
    """Mock LLM that returns responses in sequence, supporting LangGraph patterns.

    This mock properly handles bind_tools and with_structured_output calls
    by returning instances that still use the shared response queue and index.
    Uses a shared mutable container for the call index to synchronize across
    all instances created via bind_tools/with_structured_output.
    """

    def __init__(self, responses: list[Any], _shared_state: dict | None = None):
        if _shared_state is None:
            # Root instance - create shared state
            self._shared_state = {"responses": list(responses), "call_index": 0}
        else:
            # Child instance - use shared state
            self._shared_state = _shared_state
        self._bound_tools: list[Any] = []

    @property
    def responses(self) -> list[Any]:
        return self._shared_state["responses"]

    @property
    def call_index(self) -> int:
        return self._shared_state["call_index"]

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        """Return next response in sequence."""
        idx = self._shared_state["call_index"]
        if idx >= len(self.responses):
            return AIMessage(content="No more responses configured")
        response = self.responses[idx]
        self._shared_state["call_index"] = idx + 1
        return response

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> "SequentialMockLLM":
        """Return a bound copy that shares the response queue."""
        bound = SequentialMockLLM([], _shared_state=self._shared_state)
        bound._bound_tools = tools
        return bound

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "SequentialMockLLM":
        """Return a structured output copy that shares the response queue."""
        structured = SequentialMockLLM([], _shared_state=self._shared_state)
        structured._bound_tools = getattr(self, "_bound_tools", [])
        return structured


@pytest.fixture
def sequential_llm():
    """Factory fixture for creating SequentialMockLLM instances."""

    def _factory(responses: list[Any]) -> SequentialMockLLM:
        return SequentialMockLLM(responses)

    return _factory


@pytest.fixture
def simple_retriever():
    """Create a simple retriever that returns test documents."""
    docs = [
        Document(
            page_content="Python is a programming language created by Guido van Rossum.",
            metadata={"chunk_id": "python_1", "source_path": "/docs/python.md"},
        ),
        Document(
            page_content="Python emphasizes code readability and simplicity.",
            metadata={"chunk_id": "python_2", "source_path": "/docs/python.md"},
        ),
    ]
    retriever = MagicMock()
    retriever.invoke.return_value = docs
    return retriever


@pytest.fixture
def retriever_tool(simple_retriever):
    """Create retriever tool from the simple retriever."""
    return create_retriever_tool(simple_retriever)


@pytest.mark.integration
class TestSimplePathExecution:
    """Tests for simple execution paths (no query decomposition).

    Note: The generate_query_or_respond node ALWAYS forces retrieval on the first pass
    (when no ToolMessages exist in state). The LLM only decides whether to retrieve
    on subsequent passes (after a rewrite). This is by design for the RAG agent.
    """

    def test_first_pass_always_retrieves(self, retriever_tool, sequential_llm):
        """Test that first pass always forces retrieval regardless of LLM decision.

        The generate_query_or_respond node forces retrieval on the first pass,
        ignoring the LLM response. This test verifies this behavior.

        Path: START -> generate_query_or_respond (forced retrieve) -> retrieve ->
              evidence_gap_analysis -> generate_answer -> END
        """
        # Setup: Even though LLM would return direct response, node forces retrieval
        # Responses needed:
        # 1. evidence_gap_analysis: Evidence is sufficient
        gap_analysis = EvidenceGapAnalysis(
            is_sufficient=True,
            missing_points=[],
            next_retrieval_tasks=[],
        )
        # 2. generate_answer: Final answer
        final_answer = AIMessage(
            content="Python is a programming language created by Guido van Rossum."
        )

        llm = sequential_llm([gap_analysis, final_answer])

        graph = build_rag_graph(
            retriever_tool=retriever_tool,
            model=llm,
            enable_query_decomposition=False,
            enable_hyde=False,
        )

        result = graph.invoke({"messages": [HumanMessage(content="What is Python?")]})

        # Verify: Retrieval happened (forced) and answer was generated
        assert "Python" in result["messages"][-1].content
        # Verify: Evidence gap analysis was run and marked as sufficient
        assert result.get("__evidence_gap_analysis__", {}).get("should_generate", False)

    def test_single_retrieval_success(self, retriever_tool, sequential_llm):
        """Test successful retrieval with sufficient evidence.

        Path: START -> generate_query_or_respond (forced) -> retrieve ->
              evidence_gap_analysis -> generate_answer -> END
        """
        # On first pass, retrieval is forced (LLM not called for tool decision)
        # Responses needed:
        # 1. evidence_gap_analysis: Evidence is sufficient
        gap_analysis = EvidenceGapAnalysis(
            is_sufficient=True,
            missing_points=[],
            next_retrieval_tasks=[],
        )
        # 2. generate_answer: Final answer
        final_answer = AIMessage(
            content="Python is a programming language created by Guido van Rossum."
        )

        llm = sequential_llm([gap_analysis, final_answer])

        graph = build_rag_graph(
            retriever_tool=retriever_tool,
            model=llm,
            enable_query_decomposition=False,
            enable_hyde=False,
        )

        result = graph.invoke({"messages": [HumanMessage(content="What is Python?")]})

        # Verify: Answer was generated
        assert "Python" in result["messages"][-1].content
        # Verify: Evidence gap analysis marked as sufficient
        assert result.get("__evidence_gap_analysis__", {}).get("should_generate", False)

    def test_retrieval_with_rewrite(self, retriever_tool, sequential_llm):
        """Test retrieval with query rewrite when evidence is insufficient.

        Path: START -> generate_query_or_respond (forced) -> retrieve ->
              evidence_gap_analysis -> rewrite_question ->
              generate_query_or_respond (LLM decides) -> retrieve ->
              evidence_gap_analysis -> generate_answer -> END

        Note: When gap analysis provides next_retrieval_tasks, rewrite_question
        uses those directly without calling the LLM.
        """
        # Responses needed:
        # 1. First gap analysis: Not sufficient (triggers rewrite)
        first_gap = EvidenceGapAnalysis(
            is_sufficient=False,
            missing_points=["Who created Python"],
            next_retrieval_tasks=[
                RetrievalTask(query="Python history creator", focus="Who created Python")
            ],
        )
        # 2. After rewrite, generate_query_or_respond calls LLM to decide
        second_retrieve = AIMessage(
            content="",
            tool_calls=[
                {"id": "call_2", "name": "retrieve", "args": {"query": "Python creator Guido"}}
            ],
        )
        # 3. Second gap analysis: Sufficient
        second_gap = EvidenceGapAnalysis(
            is_sufficient=True,
            missing_points=[],
            next_retrieval_tasks=[],
        )
        # 4. Final answer
        final_answer = AIMessage(content="Python was created by Guido van Rossum.")

        llm = sequential_llm([first_gap, second_retrieve, second_gap, final_answer])

        graph = build_rag_graph(
            retriever_tool=retriever_tool,
            model=llm,
            enable_query_decomposition=False,
            enable_hyde=False,
            max_retrieval_attempts=2,
        )

        result = graph.invoke({"messages": [HumanMessage(content="Who made Python?")]})

        # Verify final answer
        assert "Guido" in result["messages"][-1].content

    def test_max_retrieval_attempts_reached(self, retriever_tool, sequential_llm):
        """Test that graph exits gracefully when max retrieval attempts reached.

        After max_retrieval_attempts, should generate best-effort answer.
        """
        # Responses needed:
        # 1. First gap analysis: Not sufficient (triggers max attempts logic)
        insufficient_gap = EvidenceGapAnalysis(
            is_sufficient=False,
            missing_points=["Cannot find relevant information"],
            next_retrieval_tasks=[
                RetrievalTask(query="different search terms", focus="Find relevant info")
            ],
        )
        # 2. Final answer (after max attempts reached)
        final_answer = AIMessage(content="I could not find sufficient information.")

        # With max_retrieval_attempts=1, after first retrieval fails it should generate
        llm = sequential_llm([insufficient_gap, final_answer])

        graph = build_rag_graph(
            retriever_tool=retriever_tool,
            model=llm,
            enable_query_decomposition=False,
            enable_hyde=False,
            max_retrieval_attempts=1,  # Only 1 attempt allowed
        )

        result = graph.invoke({"messages": [HumanMessage(content="Very obscure question")]})

        # Should still get an answer (best effort)
        assert len(result["messages"]) > 1


@pytest.mark.integration
class TestMapReducePathExecution:
    """Tests for map-reduce execution paths (with query decomposition)."""

    def test_query_decomposition_creates_subquestions(self, retriever_tool, sequential_llm):
        """Test that complex queries trigger decomposition.

        Path: START -> planner -> subquery_map -> synthesis -> END
        """
        # Setup responses:
        # 1. Planner: Decompose into subquestions
        query_plan = QueryPlan(
            needs_decomposition=True,
            subquestions=[
                SubQuestion(id="q1", question="What is Python?", priority="high"),
                SubQuestion(id="q2", question="Who created Python?", priority="normal"),
            ],
            global_constraints=["Provide factual answers"],
        )
        # 2. Synthesis: Combine answers (subquery_map uses the retriever directly, not LLM)
        synthesis_answer = AIMessage(
            content="Python is a programming language created by Guido van Rossum."
        )

        llm = sequential_llm([query_plan, synthesis_answer])

        graph = build_rag_graph(
            retriever_tool=retriever_tool,
            model=llm,
            enable_query_decomposition=True,
            enable_hyde=False,
        )

        result = graph.invoke(
            {"messages": [HumanMessage(content="What is Python and who created it?")]}
        )

        # Verify: Query plan was created
        assert result.get("__query_plan__") is not None
        assert result["__query_plan__"].get("needs_decomposition") is True

    def test_simple_query_skips_decomposition(self, retriever_tool, sequential_llm):
        """Test that simple queries skip decomposition even when enabled.

        When planner decides no decomposition, flow goes to generate_query_or_respond,
        which forces retrieval on first pass, then evidence_gap_analysis, then answer.

        Path: START -> planner -> generate_query_or_respond (forced) ->
              retrieve -> evidence_gap_analysis -> generate_answer -> END
        """
        # Setup:
        # 1. Planner: No decomposition needed
        simple_plan = QueryPlan(
            needs_decomposition=False,
            subquestions=[],
            global_constraints=[],
        )
        # 2. evidence_gap_analysis: Evidence is sufficient
        gap_analysis = EvidenceGapAnalysis(
            is_sufficient=True,
            missing_points=[],
            next_retrieval_tasks=[],
        )
        # 3. generate_answer (goes to synthesis when decomposition enabled)
        final_answer = AIMessage(content="Hello! How can I help?")

        llm = sequential_llm([simple_plan, gap_analysis, final_answer])

        graph = build_rag_graph(
            retriever_tool=retriever_tool,
            model=llm,
            enable_query_decomposition=True,  # Enabled but not used for simple query
            enable_hyde=False,
        )

        result = graph.invoke({"messages": [HumanMessage(content="Hi")]})

        # Verify: No decomposition
        assert result.get("__query_plan__", {}).get("needs_decomposition") is False
        # Got a response
        assert len(result["messages"]) > 1


@pytest.mark.integration
class TestStateAccumulation:
    """Tests for state field accumulation through graph execution."""

    def test_messages_accumulate_through_nodes(self, retriever_tool, sequential_llm):
        """Test that messages list grows as execution progresses.

        First pass forces retrieval, then evidence_gap_analysis, then answer.
        """
        # Responses needed (first pass forces retrieval, LLM not called for that):
        # 1. evidence_gap_analysis: Evidence is sufficient
        gap_analysis = EvidenceGapAnalysis(
            is_sufficient=True, missing_points=[], next_retrieval_tasks=[]
        )
        # 2. generate_answer: Final answer
        final_answer = AIMessage(content="Final answer")

        llm = sequential_llm([gap_analysis, final_answer])

        graph = build_rag_graph(
            retriever_tool=retriever_tool,
            model=llm,
            enable_query_decomposition=False,
            enable_hyde=False,
        )

        result = graph.invoke({"messages": [HumanMessage(content="Test question")]})

        # Messages should include: user question, forced retrieve request, tool result, final answer
        messages = result["messages"]
        assert len(messages) >= 3

        # First message is always user question
        assert isinstance(messages[0], HumanMessage)

    def test_multiple_retrievals_with_rewrite(self, retriever_tool, sequential_llm):
        """Test that multiple retrieval attempts occur when first retrieval is insufficient.

        First retrieval is forced, second is after rewrite when LLM decides.
        Note: rewrite_question doesn't call LLM when gap analysis provides tasks.
        Note: __retrieval_attempts__ is reset to 0 when evidence is sufficient.
        """
        from langchain_core.messages import ToolMessage

        # Responses needed:
        # 1. First gap analysis: Not sufficient
        gap_insufficient = EvidenceGapAnalysis(
            is_sufficient=False,
            missing_points=["Need more"],
            next_retrieval_tasks=[
                RetrievalTask(query="more specific query", focus="Get more information")
            ],
        )
        # 2. generate_query_or_respond (second pass): LLM decides to retrieve again
        second_retrieve = AIMessage(
            content="",
            tool_calls=[{"id": "call_2", "name": "retrieve", "args": {"query": "rewritten"}}],
        )
        # 3. Second gap analysis: Sufficient
        gap_sufficient = EvidenceGapAnalysis(
            is_sufficient=True, missing_points=[], next_retrieval_tasks=[]
        )
        # 4. Final answer
        final = AIMessage(content="Done")

        llm = sequential_llm([gap_insufficient, second_retrieve, gap_sufficient, final])

        graph = build_rag_graph(
            retriever_tool=retriever_tool,
            model=llm,
            enable_query_decomposition=False,
            enable_hyde=False,
            max_retrieval_attempts=3,
        )

        result = graph.invoke({"messages": [HumanMessage(content="Test")]})

        # Verify: Two ToolMessages (one per retrieval) should be in the messages
        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 2, f"Expected 2 ToolMessages, got {len(tool_messages)}"

        # Verify: Final answer was generated
        assert result["messages"][-1].content == "Done"
