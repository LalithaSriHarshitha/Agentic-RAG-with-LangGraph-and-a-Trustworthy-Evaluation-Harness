"""Unit tests for workflow metrics."""

import pytest

from rag_agent.evaluation.metrics.workflow_metrics import WorkflowMetrics, WorkflowTrace


@pytest.mark.unit
class TestWorkflowTrace:
    """Test WorkflowTrace dataclass."""

    def test_initialization(self):
        """Test WorkflowTrace initialization."""
        trace = WorkflowTrace(
            question="Test?",
            answer="Answer",
            retrieval_decision=True,
            retrieval_calls=2,
            document_grades=["yes", "no"],
            query_rewrites=1,
            nodes_visited=["generate_query_or_respond", "retrieve", "evidence_gap_analysis"],
        )
        assert trace.question == "Test?"
        assert trace.answer == "Answer"
        assert trace.retrieval_decision is True
        assert trace.retrieval_calls == 2
        assert len(trace.document_grades) == 2
        assert trace.query_rewrites == 1
        assert len(trace.nodes_visited) == 3


@pytest.mark.unit
class TestWorkflowMetrics:
    """Test WorkflowMetrics class."""

    def test_initialization(self):
        """Test WorkflowMetrics initialization."""
        metrics = WorkflowMetrics()
        assert metrics is not None

    def test_calculate_retrieval_decision_accuracy(self):
        """Test retrieval decision accuracy calculation."""
        metrics = WorkflowMetrics()

        # Create traces with different retrieval decisions
        traces = [
            WorkflowTrace(question="Q1", answer="A1", retrieval_decision=True, retrieval_calls=1),
            WorkflowTrace(question="Q2", answer="A2", retrieval_decision=False, retrieval_calls=0),
            WorkflowTrace(question="Q3", answer="A3", retrieval_decision=True, retrieval_calls=1),
        ]

        result = metrics.calculate_retrieval_decision_accuracy(traces)
        assert "accuracy" in result
        assert "retrieval_used_count" in result
        assert "direct_response_count" in result
        assert result["retrieval_used_count"] == 2
        assert result["direct_response_count"] == 1

    def test_calculate_retrieval_decision_accuracy_empty(self):
        """Test retrieval decision accuracy with empty traces."""
        metrics = WorkflowMetrics()
        result = metrics.calculate_retrieval_decision_accuracy([])
        assert result["accuracy"] == 0.0
        assert result["total"] == 0
        assert "correct" in result

    def test_calculate_document_grading_precision(self):
        """Test document grading precision calculation."""
        metrics = WorkflowMetrics()

        traces = [
            WorkflowTrace(
                question="Q1",
                answer="A1",
                retrieval_decision=True,
                retrieval_calls=1,
                document_grades=["yes", "yes"],
            ),
            WorkflowTrace(
                question="Q2",
                answer="A2",
                retrieval_decision=True,
                retrieval_calls=1,
                document_grades=["no"],
            ),
            WorkflowTrace(
                question="Q3",
                answer="A3",
                retrieval_decision=True,
                retrieval_calls=1,
                document_grades=["yes"],
            ),
        ]

        result = metrics.calculate_document_grading_precision(traces)
        assert "total_grades" in result
        assert result["total_grades"] == 4
        # precision may be None if ground truth not provided
        assert "precision" in result or "note" in result

    def test_calculate_document_grading_precision_empty(self):
        """Test document grading precision with empty traces."""
        metrics = WorkflowMetrics()
        result = metrics.calculate_document_grading_precision([])
        assert result["precision"] == 0.0
        assert result["total_grades"] == 0

    def test_calculate_query_rewriting_effectiveness(self):
        """Test query rewriting effectiveness calculation."""
        metrics = WorkflowMetrics()

        traces = [
            WorkflowTrace(
                question="Q1",
                answer="A1",
                query_rewrites=1,
                retrieval_decision=True,
                retrieval_calls=1,
            ),
            WorkflowTrace(
                question="Q2",
                answer="A2",
                query_rewrites=0,
                retrieval_decision=True,
                retrieval_calls=1,
            ),
            WorkflowTrace(
                question="Q3",
                answer="A3",
                query_rewrites=2,
                retrieval_decision=True,
                retrieval_calls=1,
            ),
        ]

        result = metrics.calculate_query_rewriting_effectiveness(traces)
        assert "rewriting_rate" in result
        assert "avg_rewrites" in result
        assert "total_queries" in result
        assert result["total_queries"] == 3
        # Total rewrites = 1 + 0 + 2 = 3, avg = 3/3 = 1.0
        assert result["avg_rewrites"] == pytest.approx(1.0, abs=0.1)
        assert result["total_rewrites"] == 3

    def test_calculate_graph_step_efficiency(self):
        """Test graph step efficiency calculation."""
        metrics = WorkflowMetrics()

        traces = [
            WorkflowTrace(
                question="Q1",
                answer="A1",
                retrieval_decision=True,
                retrieval_calls=1,
                graph_steps=2,
                nodes_visited=["node1", "node2"],
            ),
            WorkflowTrace(
                question="Q2",
                answer="A2",
                retrieval_decision=True,
                retrieval_calls=1,
                graph_steps=3,
                nodes_visited=["node1", "node2", "node3"],
            ),
            WorkflowTrace(
                question="Q3",
                answer="A3",
                retrieval_decision=True,
                retrieval_calls=1,
                graph_steps=1,
                nodes_visited=["node1"],
            ),
        ]

        result = metrics.calculate_graph_step_efficiency(traces)
        assert "avg_steps" in result
        assert "node_visit_counts" in result
        assert result["avg_steps"] == pytest.approx(2.0, abs=0.1)

    def test_calculate_retrieval_call_count(self):
        """Test retrieval call count calculation."""
        metrics = WorkflowMetrics()

        traces = [
            WorkflowTrace(question="Q1", answer="A1", retrieval_calls=1, retrieval_decision=True),
            WorkflowTrace(question="Q2", answer="A2", retrieval_calls=2, retrieval_decision=True),
            WorkflowTrace(question="Q3", answer="A3", retrieval_calls=0, retrieval_decision=False),
        ]

        result = metrics.calculate_retrieval_call_count(traces)
        assert "avg_calls" in result
        assert "total_calls" in result
        assert result["total_calls"] == 3
        assert result["avg_calls"] == pytest.approx(1.0, abs=0.1)

    def test_calculate_all_metrics(self):
        """Test calculating all workflow metrics."""
        metrics = WorkflowMetrics()

        [
            WorkflowTrace(
                question="Q1",
                answer="A1",
                retrieval_decision=True,
                retrieval_calls=1,
                document_grades=["yes"],
                query_rewrites=0,
                nodes_visited=["node1", "node2"],
            ),
        ]

        # Add graph_steps for efficiency calculation
        traces_with_steps = [
            WorkflowTrace(
                question="Q1",
                answer="A1",
                retrieval_decision=True,
                retrieval_calls=1,
                document_grades=["yes"],
                query_rewrites=0,
                graph_steps=3,
                nodes_visited=["node1", "node2"],
            ),
        ]
        result = metrics.calculate_all_metrics(traces_with_steps)
        assert "retrieval_decision_accuracy" in result
        assert "document_grading_precision" in result
        assert "query_rewriting_effectiveness" in result
        assert "graph_step_efficiency" in result
        assert "retrieval_call_count" in result
