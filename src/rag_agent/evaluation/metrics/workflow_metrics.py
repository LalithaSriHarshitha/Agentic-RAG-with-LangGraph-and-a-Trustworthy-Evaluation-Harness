"""Workflow-specific metrics for agentic RAG evaluation.

These metrics evaluate the agentic behavior of the RAG system, including:
- Retrieval decision accuracy
- Document grading precision
- Query rewriting effectiveness
- Graph step efficiency
- Retrieval call counts
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class WorkflowTrace:
    """Represents a single workflow execution trace."""

    question: str
    answer: str
    retrieval_decision: bool  # True if retrieval was used, False if direct response
    retrieval_calls: int  # Number of times retrieval was called
    document_grades: list[str] = field(default_factory=list)  # List of "yes"/"no" grades
    query_rewrites: int = 0  # Number of times query was rewritten
    graph_steps: int = 0  # Total number of graph steps taken
    nodes_visited: list[str] = field(default_factory=list)  # List of nodes visited
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert trace to JSON-serializable dictionary."""
        return {
            "question": self.question,
            "answer": self.answer,
            "retrieval_decision": self.retrieval_decision,
            "retrieval_calls": self.retrieval_calls,
            "document_grades": self.document_grades,
            "query_rewrites": self.query_rewrites,
            "graph_steps": self.graph_steps,
            "nodes_visited": self.nodes_visited,
            "metadata": self.metadata,
        }


class WorkflowMetrics:
    """Calculate workflow-specific metrics for agentic RAG evaluation."""

    def __init__(self):
        """Initialize workflow metrics calculator."""
        pass

    def calculate_retrieval_decision_accuracy(
        self,
        traces: list[WorkflowTrace],
        ground_truth_retrieval_needed: list[bool] | None = None,
    ) -> dict[str, Any]:
        """Calculate retrieval decision accuracy.

        Measures how often the agent correctly decides to retrieve vs. respond directly.

        Args:
            traces: List of workflow execution traces.
            ground_truth_retrieval_needed: Optional list indicating whether retrieval
                was actually needed for each query. If None, assumes all queries needed retrieval.

        Returns:
            Dictionary with accuracy metrics.
        """
        if not traces:
            return {"accuracy": 0.0, "total": 0, "correct": 0, "incorrect": 0}

        if ground_truth_retrieval_needed is None:
            # Assume all queries need retrieval (common case)
            ground_truth_retrieval_needed = [True] * len(traces)

        correct = 0
        total = len(traces)

        for trace, needed in zip(traces, ground_truth_retrieval_needed):
            if trace.retrieval_decision == needed:
                correct += 1

        accuracy = correct / total if total > 0 else 0.0

        return {
            "accuracy": accuracy,
            "total": total,
            "correct": correct,
            "incorrect": total - correct,
            "retrieval_used_count": sum(1 for t in traces if t.retrieval_decision),
            "direct_response_count": sum(1 for t in traces if not t.retrieval_decision),
        }

    def calculate_document_grading_precision(
        self, traces: list[WorkflowTrace], ground_truth_relevant: list[list[bool]] | None = None
    ) -> dict[str, Any]:
        """Calculate document grading precision.

        Measures how accurately the agent grades document relevance.

        Args:
            traces: List of workflow execution traces.
            ground_truth_relevant: Optional list of lists indicating which documents
                were actually relevant. If None, cannot calculate precision.

        Returns:
            Dictionary with grading precision metrics.
        """
        if not traces:
            return {"precision": 0.0, "total_grades": 0, "relevant_graded": 0}

        if ground_truth_relevant is None:
            # Cannot calculate precision without ground truth
            # Return statistics about grading behavior
            total_grades = sum(len(t.document_grades) for t in traces)
            relevant_graded = sum(1 for t in traces for g in t.document_grades if g == "yes")
            return {
                "precision": None,
                "total_grades": total_grades,
                "relevant_graded": relevant_graded,
                "irrelevant_graded": total_grades - relevant_graded,
                "note": "Ground truth not provided, cannot calculate precision",
            }

        # Calculate precision: how many "yes" grades were correct
        correct_relevant = 0
        total_relevant_graded = 0

        for trace, gt_relevant in zip(traces, ground_truth_relevant):
            for i, grade in enumerate(trace.document_grades):
                if grade == "yes":
                    total_relevant_graded += 1
                    if i < len(gt_relevant) and gt_relevant[i]:
                        correct_relevant += 1

        precision = correct_relevant / total_relevant_graded if total_relevant_graded > 0 else 0.0

        return {
            "precision": precision,
            "total_grades": sum(len(t.document_grades) for t in traces),
            "relevant_graded": total_relevant_graded,
            "correct_relevant": correct_relevant,
        }

    def calculate_query_rewriting_effectiveness(
        self, traces: list[WorkflowTrace]
    ) -> dict[str, Any]:
        """Calculate query rewriting effectiveness.

        Measures how often query rewriting leads to successful retrieval.

        Args:
            traces: List of workflow execution traces.

        Returns:
            Dictionary with rewriting effectiveness metrics.
        """
        if not traces:
            return {"rewriting_rate": 0.0, "avg_rewrites": 0.0, "total_queries": 0}

        total_queries = len(traces)
        queries_rewritten = sum(1 for t in traces if t.query_rewrites > 0)
        total_rewrites = sum(t.query_rewrites for t in traces)
        avg_rewrites = total_rewrites / total_queries if total_queries > 0 else 0.0
        rewriting_rate = queries_rewritten / total_queries if total_queries > 0 else 0.0

        # Calculate success rate: queries that eventually succeeded after rewriting
        # (This is a simplified metric - in practice, we'd need to track success)
        successful_after_rewrite = sum(
            1 for t in traces if t.query_rewrites > 0 and t.retrieval_decision
        )

        return {
            "rewriting_rate": rewriting_rate,
            "avg_rewrites": avg_rewrites,
            "total_queries": total_queries,
            "queries_rewritten": queries_rewritten,
            "total_rewrites": total_rewrites,
            "successful_after_rewrite": successful_after_rewrite,
        }

    def calculate_graph_step_efficiency(self, traces: list[WorkflowTrace]) -> dict[str, Any]:
        """Calculate graph step efficiency.

        Measures the efficiency of the workflow execution.

        Args:
            traces: List of workflow execution traces.

        Returns:
            Dictionary with efficiency metrics.
        """
        if not traces:
            return {"avg_steps": 0.0, "min_steps": 0, "max_steps": 0, "total_queries": 0}

        total_queries = len(traces)
        steps = [t.graph_steps for t in traces]
        avg_steps = sum(steps) / total_queries if total_queries > 0 else 0.0
        min_steps = min(steps) if steps else 0
        max_steps = max(steps) if steps else 0

        # Calculate node visit statistics
        node_counts: dict[str, int] = {}
        for trace in traces:
            for node in trace.nodes_visited:
                node_counts[node] = node_counts.get(node, 0) + 1

        return {
            "avg_steps": avg_steps,
            "min_steps": min_steps,
            "max_steps": max_steps,
            "total_queries": total_queries,
            "node_visit_counts": node_counts,
        }

    def calculate_retrieval_call_count(self, traces: list[WorkflowTrace]) -> dict[str, Any]:
        """Calculate retrieval call statistics.

        Measures how many times retrieval is called per query.

        Args:
            traces: List of workflow execution traces.

        Returns:
            Dictionary with retrieval call statistics.
        """
        if not traces:
            return {"avg_calls": 0.0, "min_calls": 0, "max_calls": 0, "total_queries": 0}

        total_queries = len(traces)
        calls = [t.retrieval_calls for t in traces]
        avg_calls = sum(calls) / total_queries if total_queries > 0 else 0.0
        min_calls = min(calls) if calls else 0
        max_calls = max(calls) if calls else 0

        return {
            "avg_calls": avg_calls,
            "min_calls": min_calls,
            "max_calls": max_calls,
            "total_queries": total_queries,
            "total_calls": sum(calls),
        }

    def calculate_all_metrics(
        self,
        traces: list[WorkflowTrace],
        ground_truth_retrieval_needed: list[bool] | None = None,
        ground_truth_relevant: list[list[bool]] | None = None,
    ) -> dict[str, Any]:
        """Calculate all workflow metrics.

        Args:
            traces: List of workflow execution traces.
            ground_truth_retrieval_needed: Optional ground truth for retrieval decisions.
            ground_truth_relevant: Optional ground truth for document relevance.

        Returns:
            Dictionary with all workflow metrics.
        """
        return {
            "retrieval_decision_accuracy": self.calculate_retrieval_decision_accuracy(
                traces, ground_truth_retrieval_needed
            ),
            "document_grading_precision": self.calculate_document_grading_precision(
                traces, ground_truth_relevant
            ),
            "query_rewriting_effectiveness": self.calculate_query_rewriting_effectiveness(traces),
            "graph_step_efficiency": self.calculate_graph_step_efficiency(traces),
            "retrieval_call_count": self.calculate_retrieval_call_count(traces),
        }
