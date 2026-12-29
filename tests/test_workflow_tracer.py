"""Unit tests for workflow tracer."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag_agent.evaluation.tracing.workflow_tracer import WorkflowTracer
from rag_agent.instrumentation import DocumentGrade, ExecutionTrace, QueryRewrite, RetrievalCall


@pytest.mark.unit
class TestWorkflowTracer:
    """Test WorkflowTracer class."""

    def test_initialization(self):
        """Test WorkflowTracer initialization."""
        tracer = WorkflowTracer()
        assert tracer is not None

    def test_extract_from_execution_trace(self):
        """Test extracting workflow trace from ExecutionTrace."""
        from datetime import datetime

        # Create ExecutionTrace with data
        trace = ExecutionTrace(question="Test?", answer="Answer")
        trace.retrieval_calls.append(
            RetrievalCall(query="test query", documents_retrieved=3, timestamp=datetime.now())
        )
        trace.document_grades.append(
            DocumentGrade(question="test?", context="ctx", grade="yes", timestamp=datetime.now())
        )
        trace.query_rewrites.append(
            QueryRewrite(original_query="old", rewritten_query="new", timestamp=datetime.now())
        )

        workflow_trace = WorkflowTracer.extract_trace_from_messages(
            question="Test?",
            answer="Answer",
            messages=[],
            instrumentation_trace=trace,
        )
        assert workflow_trace.retrieval_decision is True
        assert workflow_trace.retrieval_calls == 1
        assert len(workflow_trace.document_grades) == 1
        assert workflow_trace.query_rewrites == 1

    def test_extract_from_messages_no_trace(self):
        """Test extracting workflow trace from messages when no trace available."""
        from langchain_core.messages import AIMessage as LangChainAIMessage

        # Create simple message sequence
        # Note: tool_calls format may vary, so we'll test the basic structure
        messages = [
            HumanMessage(content="What is RAG?"),
            LangChainAIMessage(
                content="",
                tool_calls=[{"name": "retrieve", "args": {"query": "RAG"}, "id": "call_1"}],
            ),
            ToolMessage(content="RAG is...", tool_call_id="call_1"),
            LangChainAIMessage(content="RAG stands for Retrieval-Augmented Generation."),
        ]

        workflow_trace = WorkflowTracer.extract_trace_from_messages(
            question="What is RAG?",
            answer="RAG stands for Retrieval-Augmented Generation.",
            messages=messages,
        )
        assert workflow_trace.retrieval_decision is True
        assert workflow_trace.retrieval_calls >= 1

    def test_extract_no_retrieval(self):
        """Test extracting trace when no retrieval occurred."""
        messages = [
            HumanMessage(content="Hello"),
            AIMessage(content="Hello! How can I help?"),
        ]

        workflow_trace = WorkflowTracer.extract_trace_from_messages(
            question="Hello",
            answer="Hello! How can I help?",
            messages=messages,
        )
        assert workflow_trace.retrieval_decision is False
        assert workflow_trace.retrieval_calls == 0

    def test_extract_with_rewrite(self):
        """Test extracting trace with query rewrite."""
        from datetime import datetime

        # Create trace with rewrite
        trace = ExecutionTrace(question="Test?", answer="Answer")
        trace.query_rewrites.append(
            QueryRewrite(original_query="old", rewritten_query="new", timestamp=datetime.now())
        )
        trace.retrieval_calls.append(
            RetrievalCall(query="new", documents_retrieved=2, timestamp=datetime.now())
        )

        workflow_trace = WorkflowTracer.extract_trace_from_messages(
            question="Test?",
            answer="Answer",
            messages=[],
            instrumentation_trace=trace,
        )
        assert workflow_trace.query_rewrites == 1
        assert workflow_trace.retrieval_calls == 1
