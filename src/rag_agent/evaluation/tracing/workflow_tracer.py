"""Workflow tracing for agentic RAG execution.

This module provides utilities to extract execution traces from the agent
graph, tracking node visits, decisions, and workflow behavior.
"""

from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from ...instrumentation import ExecutionTrace as InstrumentationExecutionTrace
from ..metrics.workflow_metrics import WorkflowTrace


class WorkflowTracer:
    """Extracts workflow execution traces from agent graph execution."""

    @staticmethod
    def extract_trace_from_messages(
        question: str,
        answer: str,
        messages: list,
        metadata: dict[str, Any] | None = None,
        instrumentation_trace: InstrumentationExecutionTrace | None = None,
    ) -> WorkflowTrace:
        """Extract workflow trace from agent execution messages.

        Args:
            question: The original question.
            answer: The final answer.
            messages: List of messages from graph execution.
            metadata: Optional additional metadata.
            instrumentation_trace: Optional explicit instrumentation trace.

        Returns:
            WorkflowTrace object with extracted information.
        """
        # If we have an explicit instrumentation trace, use it
        if instrumentation_trace:
            return WorkflowTracer._from_instrumentation_trace(instrumentation_trace, metadata)

        # Otherwise, infer from messages (fallback)
        retrieval_decision = False
        retrieval_calls = 0
        document_grades: list[str] = []
        query_rewrites = 0
        nodes_visited: list[str] = []
        graph_steps = len(messages) - 1  # Exclude initial human message

        # Check for ToolMessage first - this is the most reliable indicator of retrieval
        # ToolMessages are created AFTER retrieval executes, so they're proof it happened
        tool_messages = [msg for msg in messages if isinstance(msg, ToolMessage)]
        if tool_messages:
            retrieval_decision = True
            # Count ToolMessages as retrieval calls (each ToolMessage = one retrieval call)
            retrieval_calls = len(tool_messages)

        # Also check for tool_calls in AIMessages (indicates retrieval was requested)
        # This helps catch cases where retrieval was requested even if ToolMessage isn't present
        # OR confirms retrieval_decision if we only found ToolMessages
        for i, msg in enumerate(messages):
            if isinstance(msg, AIMessage) and hasattr(msg, "tool_calls") and msg.tool_calls:
                # Check if any tool call is for "retrieve"
                for tc in msg.tool_calls:
                    # Handle both dict-like (ToolCall) and dict objects
                    if isinstance(tc, dict):
                        tool_name = tc.get("name")
                    else:
                        tool_name = getattr(tc, "name", None) if hasattr(tc, "name") else None
                    if tool_name == "retrieve":
                        retrieval_decision = True
                        # Only count if we haven't already counted from ToolMessages
                        # ToolMessages are more reliable, so prefer those
                        if not tool_messages:
                            retrieval_calls += 1
                        # Always mark that retrieve node was visited
                        if "retrieve" not in nodes_visited:
                            nodes_visited.append("retrieve")
                        break  # Found retrieve call, move to next message

            # Check for tool messages (retrieval results)
            if isinstance(msg, ToolMessage):
                nodes_visited.append("retrieve_result")
                # Try to infer if this was graded as relevant
                # (We'll need to enhance this with actual grading info)

            # Check for AI messages (could be from various nodes)
            if isinstance(msg, AIMessage):
                # Check if it's a direct response (no tool calls)
                if not (hasattr(msg, "tool_calls") and msg.tool_calls):
                    # Could be from generate_answer or generate_query_or_respond
                    if i == len(messages) - 1:
                        nodes_visited.append("generate_answer")
                    else:
                        nodes_visited.append("generate_query_or_respond")

        # Infer document grading from message flow
        # If we have retrieval and then answer generation, documents were likely graded as relevant
        # If we have retrieval, then another retrieval, query was likely rewritten
        # Check for ToolMessage as evidence of retrieval (more reliable than tool_calls detection)
        has_retrieval = any(isinstance(msg, ToolMessage) for msg in messages) or retrieval_decision
        has_multiple_retrievals = retrieval_calls > 1

        if has_retrieval:
            # Assume documents were graded (simplified - would need actual grading info)
            # Count retrievals to infer grading decisions
            for _ in range(retrieval_calls):
                # Simplified: assume "yes" if we eventually got an answer
                if answer and len(answer) > 10:
                    document_grades.append("yes")
                else:
                    document_grades.append("no")

        # Count query rewrites (simplified: multiple retrievals suggest rewriting)
        if has_multiple_retrievals:
            query_rewrites = retrieval_calls - 1

        return WorkflowTrace(
            question=question,
            answer=answer,
            retrieval_decision=retrieval_decision,
            retrieval_calls=retrieval_calls,
            document_grades=document_grades,
            query_rewrites=query_rewrites,
            graph_steps=graph_steps,
            nodes_visited=nodes_visited,
            metadata=metadata or {},
        )

    @staticmethod
    def _from_instrumentation_trace(
        trace: InstrumentationExecutionTrace,
        metadata: dict[str, Any] | None = None,
    ) -> WorkflowTrace:
        """Convert instrumentation trace to WorkflowTrace.

        Args:
            trace: Instrumentation execution trace.
            metadata: Optional additional metadata.

        Returns:
            WorkflowTrace object.
        """
        # Extract information from instrumentation trace
        retrieval_decision = len(trace.retrieval_calls) > 0
        retrieval_calls = len(trace.retrieval_calls)
        document_grades = [dg.grade for dg in trace.document_grades]
        query_rewrites = len(trace.query_rewrites)
        graph_steps = len(trace.node_executions)
        nodes_visited = [ne.node_name for ne in trace.node_executions]

        return WorkflowTrace(
            question=trace.question,
            answer=trace.answer,
            retrieval_decision=retrieval_decision,
            retrieval_calls=retrieval_calls,
            document_grades=document_grades,
            query_rewrites=query_rewrites,
            graph_steps=graph_steps,
            nodes_visited=nodes_visited,
            metadata={**(metadata or {}), **trace.metadata},
        )

    @staticmethod
    def extract_traces_from_results(
        results: list[dict[str, Any]],
    ) -> list[WorkflowTrace]:
        """Extract workflow traces from evaluation results.

        Args:
            results: List of result dictionaries from evaluation.

        Returns:
            List of WorkflowTrace objects.
        """
        traces = []
        for result in results:
            trace = WorkflowTracer.extract_trace_from_messages(
                question=result.get("question", ""),
                answer=result.get("answer", ""),
                messages=result.get("messages", []),
                metadata=result.get("metadata", {}),
            )
            traces.append(trace)
        return traces
