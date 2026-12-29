"""Unit tests for instrumentation utilities."""

import pytest

from rag_agent.instrumentation import (
    DocumentGrade,
    ExecutionTrace,
    InstrumentationContext,
    NodeExecution,
    QueryRewrite,
    RetrievalCall,
    extract_trace_from_state,
    initialize_trace_in_state,
)


@pytest.mark.unit
class TestExecutionTrace:
    """Test ExecutionTrace dataclass."""

    def test_initialization(self):
        """Test ExecutionTrace initialization."""
        trace = ExecutionTrace(question="What is RAG?", answer="")
        assert trace.question == "What is RAG?"
        assert trace.answer == ""
        assert len(trace.node_executions) == 0
        assert len(trace.retrieval_calls) == 0
        assert len(trace.document_grades) == 0
        assert len(trace.query_rewrites) == 0

    def test_to_dict(self):
        """Test ExecutionTrace.to_dict()."""
        trace = ExecutionTrace(question="Test?", answer="Answer")
        trace_dict = trace.to_dict()
        assert trace_dict["question"] == "Test?"
        assert trace_dict["answer"] == "Answer"
        assert "node_executions" in trace_dict


@pytest.mark.unit
class TestNodeExecution:
    """Test NodeExecution dataclass."""

    def test_initialization(self):
        """Test NodeExecution initialization."""
        from datetime import datetime

        timestamp = datetime.now()
        execution = NodeExecution(node_name="test_node", timestamp=timestamp)
        assert execution.node_name == "test_node"
        assert execution.timestamp == timestamp
        assert execution.metadata == {}


@pytest.mark.unit
class TestRetrievalCall:
    """Test RetrievalCall dataclass."""

    def test_initialization(self):
        """Test RetrievalCall initialization."""
        from datetime import datetime

        timestamp = datetime.now()
        call = RetrievalCall(query="test query", documents_retrieved=5, timestamp=timestamp)
        assert call.query == "test query"
        assert call.documents_retrieved == 5
        assert call.timestamp == timestamp


@pytest.mark.unit
class TestDocumentGrade:
    """Test DocumentGrade dataclass."""

    def test_initialization(self):
        """Test DocumentGrade initialization."""
        from datetime import datetime

        timestamp = datetime.now()
        grade = DocumentGrade(question="test?", context="context", grade="yes", timestamp=timestamp)
        assert grade.question == "test?"
        assert grade.context == "context"
        assert grade.grade == "yes"
        assert grade.timestamp == timestamp


@pytest.mark.unit
class TestQueryRewrite:
    """Test QueryRewrite dataclass."""

    def test_initialization(self):
        """Test QueryRewrite initialization."""
        from datetime import datetime

        timestamp = datetime.now()
        rewrite = QueryRewrite(original_query="old", rewritten_query="new", timestamp=timestamp)
        assert rewrite.original_query == "old"
        assert rewrite.rewritten_query == "new"
        assert rewrite.timestamp == timestamp


@pytest.mark.unit
class TestInstrumentationContext:
    """Test InstrumentationContext context manager."""

    def test_context_manager(self):
        """Test InstrumentationContext as context manager."""
        trace = ExecutionTrace(question="Test?", answer="")
        with InstrumentationContext(trace, "test_node") as ctx:
            assert ctx.trace == trace
            assert ctx.node_name == "test_node"
            assert ctx.execution is not None

        # Check that execution was added to trace
        assert len(trace.node_executions) == 1
        assert trace.node_executions[0].node_name == "test_node"

    def test_add_metadata(self):
        """Test adding metadata to context."""
        trace = ExecutionTrace(question="Test?", answer="")
        with InstrumentationContext(trace, "test_node") as ctx:
            ctx.add_metadata(key1="value1", key2=42)
            assert ctx.execution.metadata["key1"] == "value1"
            assert ctx.execution.metadata["key2"] == 42

    def test_record_retrieval(self):
        """Test recording retrieval call."""
        trace = ExecutionTrace(question="Test?", answer="")
        with InstrumentationContext(trace, "test_node") as ctx:
            ctx.record_retrieval(query="test query", documents_retrieved=3)

        assert len(trace.retrieval_calls) == 1
        assert trace.retrieval_calls[0].query == "test query"
        assert trace.retrieval_calls[0].documents_retrieved == 3

    def test_record_document_grade(self):
        """Test recording document grade."""
        trace = ExecutionTrace(question="Test?", answer="")
        with InstrumentationContext(trace, "test_node") as ctx:
            ctx.record_document_grade(question="test?", context="ctx", grade="yes")

        assert len(trace.document_grades) == 1
        assert trace.document_grades[0].grade == "yes"

    def test_record_query_rewrite(self):
        """Test recording query rewrite."""
        trace = ExecutionTrace(question="Test?", answer="")
        with InstrumentationContext(trace, "test_node") as ctx:
            ctx.record_query_rewrite(original_query="old", rewritten_query="new")

        assert len(trace.query_rewrites) == 1
        assert trace.query_rewrites[0].original_query == "old"
        assert trace.query_rewrites[0].rewritten_query == "new"


@pytest.mark.unit
class TestTraceHelpers:
    """Test trace helper functions."""

    def test_extract_trace_from_state(self):
        """Test extracting trace from state."""
        trace = ExecutionTrace(question="Test?", answer="")
        state = {"__execution_trace__": trace}
        extracted = extract_trace_from_state(state)
        assert extracted == trace

    def test_extract_trace_from_state_none(self):
        """Test extracting trace when not present."""
        state = {}
        extracted = extract_trace_from_state(state)
        assert extracted is None

    def test_initialize_trace_in_state(self):
        """Test initializing trace in state."""
        state = {}
        trace = initialize_trace_in_state(state, "Test?")
        assert trace.question == "Test?"
        assert state["__execution_trace__"] == trace
