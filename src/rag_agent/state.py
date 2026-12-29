"""Type definitions for the RAG agent graph state.

This module defines TypedDict structures for the graph state,
providing better type safety and IDE support.
"""

from typing import Any

from langchain_core.messages import AnyMessage

# typing.NotRequired only exists on Python 3.11+; the project supports 3.10
from typing_extensions import NotRequired, TypedDict

from .instrumentation import ExecutionTrace


class EvidenceGapAnalysisDict(TypedDict, total=False):
    """Evidence gap analysis results stored in state."""

    is_sufficient: bool
    missing_points: list[str]
    unsupported_claims: list[str]
    confidence: float
    should_generate: bool
    next_retrieval_tasks: list[dict[str, str]]


class SubQuestionDict(TypedDict, total=False):
    """Subquestion structure in query plan."""

    id: str
    question: str
    must_have_constraints: list[str]
    expected_answer_type: str
    priority: str  # "high", "normal", "low"


class QueryPlanDict(TypedDict, total=False):
    """Query decomposition plan stored in state."""

    needs_decomposition: bool
    subquestions: list[SubQuestionDict]
    global_constraints: list[str]
    stop_condition: str
    reasoning: str


class SubQueryResultDict(TypedDict, total=False):
    """Result for a single subquery."""

    question: str
    context: str
    error: str


class RAGAgentState(TypedDict, total=False):
    """Complete state structure for the RAG agent graph.

    This TypedDict defines all possible keys in the graph state.
    Keys prefixed with __ are internal state used for graph execution.

    Attributes:
        messages: List of conversation messages (required).
        __execution_trace__: Trace object for debugging and evaluation.
        __evidence_gap_analysis__: Results from evidence gap analysis node.
        __retrieval_attempts__: Counter for retrieval retries.
        __query_plan__: Query decomposition plan from planner node.
        __subquery_results__: Results from subquery retrieval.
        __rewrite_attempts__: Counter for query rewrite attempts.
        __relevance_grade__: Grade from document relevance evaluation.
    """

    # Required - the message history
    messages: list[AnyMessage]

    # Internal state fields
    __execution_trace__: NotRequired[ExecutionTrace | None]
    __evidence_gap_analysis__: NotRequired[EvidenceGapAnalysisDict | None]
    __retrieval_attempts__: NotRequired[int]
    __query_plan__: NotRequired[QueryPlanDict | None]
    __subquery_results__: NotRequired[dict[str, SubQueryResultDict]]
    __rewrite_attempts__: NotRequired[int]
    __relevance_grade__: NotRequired[str]


# Type alias for backwards compatibility
State = RAGAgentState | dict[str, Any]
