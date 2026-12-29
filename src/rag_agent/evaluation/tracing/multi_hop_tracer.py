"""Multi-hop tracing for agentic RAG execution.

This module provides utilities to extract multi-hop execution traces,
tracking document chains, entity mentions, and fact extraction.
"""

from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from ..metrics.multi_hop_metrics import MultiHopTrace


class MultiHopTracer:
    """Extracts multi-hop execution traces from agent graph execution."""

    @staticmethod
    def extract_trace_from_messages(
        question: str,
        answer: str,
        messages: list,
        contexts: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MultiHopTrace:
        """Extract multi-hop trace from agent execution messages.

        Args:
            question: The original question.
            answer: The final answer.
            messages: List of messages from graph execution.
            contexts: Optional list of retrieved contexts.
            metadata: Optional additional metadata.

        Returns:
            MultiHopTrace object with extracted information.
        """
        documents_used: list[str] = []
        document_chain: list[str] = []
        reasoning_steps: list[str] = []
        entities_mentioned: set[str] = set()

        # Extract documents from tool messages
        for msg in messages:
            if isinstance(msg, ToolMessage):
                if msg.content:
                    # Each tool message represents a document retrieval
                    doc_content = msg.content
                    documents_used.append(doc_content)
                    document_chain.append(f"doc_{len(document_chain)}")
            elif isinstance(msg, AIMessage):
                # Check for tool calls (retrieval operations)
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        if tool_call.get("name") == "retrieve":
                            # This represents a retrieval step
                            reasoning_steps.append("retrieval")

        # Use provided contexts if available
        if contexts:
            documents_used = contexts
            document_chain = [f"doc_{i}" for i in range(len(contexts))]

        # Extract entities from answer (simplified - would use NER in practice)
        # For now, extract capitalized words as potential entities
        words = answer.split()
        for word in words:
            if len(word) > 2 and word[0].isupper() and word[1:].islower():
                entities_mentioned.add(word.strip(".,!?;:"))

        # Extract facts from documents (simplified)
        facts_extracted = []
        for i, doc in enumerate(documents_used):
            # Simplified fact extraction: treat each sentence as a potential fact
            sentences = doc.split(". ")
            for sentence in sentences[:3]:  # Limit to first 3 sentences per doc
                if len(sentence.strip()) > 10:
                    facts_extracted.append(
                        {
                            "text": sentence.strip(),
                            "source": f"doc_{i}",
                            "entities": set(),  # Would extract with NER
                        }
                    )

        return MultiHopTrace(
            question=question,
            answer=answer,
            documents_used=documents_used,
            document_chain=document_chain,
            reasoning_steps=reasoning_steps,
            entities_mentioned=entities_mentioned,
            facts_extracted=facts_extracted,
            metadata=metadata or {},
        )

    @staticmethod
    def extract_traces_from_results(
        results: list[dict[str, Any]],
    ) -> list[MultiHopTrace]:
        """Extract multi-hop traces from evaluation results.

        Args:
            results: List of result dictionaries from evaluation.

        Returns:
            List of MultiHopTrace objects.
        """
        traces = []
        for result in results:
            trace = MultiHopTracer.extract_trace_from_messages(
                question=result.get("question", ""),
                answer=result.get("answer", ""),
                messages=result.get("messages", []),
                contexts=result.get("contexts", []),
                metadata=result.get("metadata", {}),
            )
            traces.append(trace)
        return traces
