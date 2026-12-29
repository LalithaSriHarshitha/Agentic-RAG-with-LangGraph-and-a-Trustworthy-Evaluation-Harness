"""Instrumentation utilities for tracking agent execution.

This module provides utilities for tracking node execution, decisions,
and metadata throughout the agent's workflow.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class NodeExecution:
    """Represents a single node execution."""

    node_name: str
    timestamp: datetime
    input_state: dict[str, Any] | None = None
    output_state: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalCall:
    """Represents a retrieval call."""

    query: str
    timestamp: datetime
    documents_retrieved: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentGrade:
    """Represents a document grading decision."""

    question: str
    context: str
    grade: str  # "yes" or "no"
    timestamp: datetime
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryRewrite:
    """Represents a query rewrite event."""

    original_query: str
    rewritten_query: str
    timestamp: datetime
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionTrace:
    """Complete execution trace for a single query."""

    question: str
    answer: str
    node_executions: list[NodeExecution] = field(default_factory=list)
    retrieval_calls: list[RetrievalCall] = field(default_factory=list)
    document_grades: list[DocumentGrade] = field(default_factory=list)
    query_rewrites: list[QueryRewrite] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert trace to dictionary."""
        return {
            "question": self.question,
            "answer": self.answer,
            "node_executions": [
                {
                    "node_name": ne.node_name,
                    "timestamp": ne.timestamp.isoformat(),
                    "metadata": ne.metadata,
                }
                for ne in self.node_executions
            ],
            "retrieval_calls": [
                {
                    "query": rc.query,
                    "timestamp": rc.timestamp.isoformat(),
                    "documents_retrieved": rc.documents_retrieved,
                    "metadata": rc.metadata,
                }
                for rc in self.retrieval_calls
            ],
            "document_grades": [
                {
                    "question": dg.question,
                    "grade": dg.grade,
                    "timestamp": dg.timestamp.isoformat(),
                    "metadata": dg.metadata,
                }
                for dg in self.document_grades
            ],
            "query_rewrites": [
                {
                    "original_query": qr.original_query,
                    "rewritten_query": qr.rewritten_query,
                    "timestamp": qr.timestamp.isoformat(),
                    "metadata": qr.metadata,
                }
                for qr in self.query_rewrites
            ],
            "metadata": self.metadata,
        }


class InstrumentationContext:
    """Context manager for tracking execution within a node."""

    def __init__(self, trace: ExecutionTrace, node_name: str):
        """Initialize instrumentation context.

        Args:
            trace: The execution trace to update.
            node_name: Name of the node being executed.
        """
        self.trace = trace
        self.node_name = node_name
        self.execution: NodeExecution | None = None

    def __enter__(self):
        """Enter context - record node entry."""
        self.execution = NodeExecution(
            node_name=self.node_name,
            timestamp=datetime.now(),
            metadata={},
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context - record node exit."""
        if self.execution:
            self.execution.timestamp = datetime.now()
            if exc_type:
                self.execution.metadata["error"] = str(exc_val)
            self.trace.node_executions.append(self.execution)

    def record_retrieval(self, query: str, documents_retrieved: int = 0, **metadata):
        """Record a retrieval call."""
        retrieval = RetrievalCall(
            query=query,
            timestamp=datetime.now(),
            documents_retrieved=documents_retrieved,
            metadata=metadata,
        )
        self.trace.retrieval_calls.append(retrieval)
        if self.execution:
            self.execution.metadata["retrieval_call"] = len(self.trace.retrieval_calls) - 1

    def record_document_grade(self, question: str, context: str, grade: str, **metadata):
        """Record a document grading decision."""
        doc_grade = DocumentGrade(
            question=question,
            context=context,
            grade=grade,
            timestamp=datetime.now(),
            metadata=metadata,
        )
        self.trace.document_grades.append(doc_grade)
        if self.execution:
            self.execution.metadata["document_grade"] = len(self.trace.document_grades) - 1

    def record_query_rewrite(self, original_query: str, rewritten_query: str, **metadata):
        """Record a query rewrite event."""
        rewrite = QueryRewrite(
            original_query=original_query,
            rewritten_query=rewritten_query,
            timestamp=datetime.now(),
            metadata=metadata,
        )
        self.trace.query_rewrites.append(rewrite)
        if self.execution:
            self.execution.metadata["query_rewrite"] = len(self.trace.query_rewrites) - 1

    def add_metadata(self, **metadata):
        """Add metadata to the current node execution."""
        if self.execution:
            self.execution.metadata.update(metadata)


def extract_trace_from_state(state: dict[str, Any]) -> ExecutionTrace | None:
    """Extract execution trace from graph state.

    Args:
        state: The graph state dictionary.

    Returns:
        ExecutionTrace if found, None otherwise.
    """
    if "__execution_trace__" in state:
        return state["__execution_trace__"]
    return None


def initialize_trace_in_state(state: dict[str, Any], question: str) -> ExecutionTrace:
    """Initialize execution trace in graph state.

    Args:
        state: The graph state dictionary.
        question: The original question.

    Returns:
        The initialized ExecutionTrace.
    """
    trace = ExecutionTrace(question=question, answer="")
    state["__execution_trace__"] = trace
    return trace
