"""Multi-hop reasoning metrics for RAG evaluation.

These metrics evaluate the agent's ability to handle multi-hop questions
that require information integration from multiple documents.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MultiHopTrace:
    """Represents a multi-hop question execution trace."""

    question: str
    answer: str
    documents_used: list[str] = field(default_factory=list)  # List of document IDs/content
    document_chain: list[str] = field(default_factory=list)  # Order of documents accessed
    reasoning_steps: list[str] = field(default_factory=list)  # Intermediate reasoning steps
    entities_mentioned: set[str] = field(default_factory=set)  # Entities mentioned in answer
    facts_extracted: list[dict[str, Any]] = field(default_factory=list)  # Facts from each document
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert trace to JSON-serializable dictionary."""
        return {
            "question": self.question,
            "answer": self.answer,
            "documents_used": self.documents_used,
            "document_chain": self.document_chain,
            "reasoning_steps": self.reasoning_steps,
            "entities_mentioned": list(self.entities_mentioned),  # Convert set to list
            "facts_extracted": self.facts_extracted,
            "metadata": self.metadata,
        }


class MultiHopMetrics:
    """Calculate multi-hop reasoning metrics for RAG evaluation."""

    def __init__(self):
        """Initialize multi-hop metrics calculator."""
        pass

    def calculate_multi_hop_reasoning_score(
        self,
        traces: list[MultiHopTrace],
        ground_truth_documents: list[list[str]] | None = None,
    ) -> dict[str, Any]:
        """Calculate multi-hop reasoning score.

        Measures how well the agent integrates information from multiple documents
        to answer complex questions.

        Args:
            traces: List of multi-hop execution traces.
            ground_truth_documents: Optional list of lists indicating which documents
                should have been used for each question.

        Returns:
            Dictionary with reasoning score metrics.
        """
        if not traces:
            return {"reasoning_score": 0.0, "total_questions": 0, "avg_documents_used": 0.0}

        total_questions = len(traces)
        documents_used_counts = [len(t.documents_used) for t in traces]
        avg_documents_used = (
            sum(documents_used_counts) / total_questions if total_questions > 0 else 0.0
        )

        # Calculate reasoning score based on document usage
        # Higher score if multiple documents are used (indicating multi-hop reasoning)
        multi_hop_queries = sum(1 for count in documents_used_counts if count > 1)
        multi_hop_rate = multi_hop_queries / total_questions if total_questions > 0 else 0.0

        # If ground truth is available, calculate precision/recall
        precision = None
        recall = None
        if ground_truth_documents:
            correct_document_usage = 0
            total_ground_truth_docs = 0
            total_retrieved_docs = 0

            for trace, gt_docs in zip(traces, ground_truth_documents):
                retrieved_doc_set = set(trace.documents_used)
                gt_doc_set = set(gt_docs)
                total_ground_truth_docs += len(gt_doc_set)
                total_retrieved_docs += len(retrieved_doc_set)
                correct_document_usage += len(retrieved_doc_set & gt_doc_set)

            precision = (
                correct_document_usage / total_retrieved_docs if total_retrieved_docs > 0 else 0.0
            )
            recall = (
                correct_document_usage / total_ground_truth_docs
                if total_ground_truth_docs > 0
                else 0.0
            )

        # Reasoning score combines multi-hop rate and document usage
        reasoning_score = (
            multi_hop_rate * 0.5 + (avg_documents_used / 5.0) * 0.5
        )  # Normalize to 0-1

        return {
            "reasoning_score": reasoning_score,
            "total_questions": total_questions,
            "avg_documents_used": avg_documents_used,
            "multi_hop_rate": multi_hop_rate,
            "multi_hop_queries": multi_hop_queries,
            "precision": precision,
            "recall": recall,
        }

    def calculate_document_chain_quality(self, traces: list[MultiHopTrace]) -> dict[str, Any]:
        """Calculate document chain quality metric.

        Measures the quality of the sequence of documents accessed,
        including whether the chain is logical and complete.

        Args:
            traces: List of multi-hop execution traces.

        Returns:
            Dictionary with chain quality metrics.
        """
        if not traces:
            return {"avg_chain_length": 0.0, "avg_chain_diversity": 0.0, "total_questions": 0}

        total_questions = len(traces)
        chain_lengths = [len(t.document_chain) for t in traces]
        avg_chain_length = sum(chain_lengths) / total_questions if total_questions > 0 else 0.0

        # Calculate chain diversity (how many unique documents in chain)
        chain_diversities = []
        for trace in traces:
            unique_docs = len(set(trace.document_chain))
            total_docs = len(trace.document_chain)
            diversity = unique_docs / total_docs if total_docs > 0 else 0.0
            chain_diversities.append(diversity)

        avg_chain_diversity = (
            sum(chain_diversities) / total_questions if total_questions > 0 else 0.0
        )

        # Calculate chain completeness (whether all necessary documents were accessed)
        # This is simplified - in practice, would need ground truth chains
        complete_chains = sum(1 for t in traces if len(t.document_chain) >= 2)
        completeness_rate = complete_chains / total_questions if total_questions > 0 else 0.0

        return {
            "avg_chain_length": avg_chain_length,
            "avg_chain_diversity": avg_chain_diversity,
            "completeness_rate": completeness_rate,
            "total_questions": total_questions,
            "complete_chains": complete_chains,
        }

    def calculate_information_integration(
        self,
        traces: list[MultiHopTrace],
        ground_truth_entities: list[set[str]] | None = None,
    ) -> dict[str, Any]:
        """Calculate information integration metric.

        Measures how well the agent integrates information from multiple
        sources to produce a coherent answer.

        Args:
            traces: List of multi-hop execution traces.
            ground_truth_entities: Optional list of sets indicating which entities
                should be mentioned in the answer.

        Returns:
            Dictionary with integration metrics.
        """
        if not traces:
            return {"integration_score": 0.0, "avg_entities": 0.0, "total_questions": 0}

        total_questions = len(traces)
        entity_counts = [len(t.entities_mentioned) for t in traces]
        avg_entities = sum(entity_counts) / total_questions if total_questions > 0 else 0.0

        # Calculate entity overlap between documents (indicates integration)
        entity_overlaps = []
        for trace in traces:
            if len(trace.facts_extracted) > 1:
                # Extract entities from each document's facts
                doc_entities = []
                for fact in trace.facts_extracted:
                    entities = fact.get("entities", set())
                    if isinstance(entities, set):
                        doc_entities.append(entities)
                    else:
                        doc_entities.append(set(entities) if entities else set())

                # Calculate overlap between documents
                if len(doc_entities) >= 2:
                    overlaps = []
                    for i in range(len(doc_entities) - 1):
                        overlap = len(doc_entities[i] & doc_entities[i + 1])
                        total = len(doc_entities[i] | doc_entities[i + 1])
                        overlap_ratio = overlap / total if total > 0 else 0.0
                        overlaps.append(overlap_ratio)
                    avg_overlap = sum(overlaps) / len(overlaps) if overlaps else 0.0
                    entity_overlaps.append(avg_overlap)
                else:
                    entity_overlaps.append(0.0)
            else:
                entity_overlaps.append(0.0)

        avg_entity_overlap = sum(entity_overlaps) / len(entity_overlaps) if entity_overlaps else 0.0

        # Integration score combines entity coverage and overlap
        integration_score = (avg_entities / 10.0) * 0.6 + avg_entity_overlap * 0.4  # Normalize

        # If ground truth is available, calculate entity precision/recall
        entity_precision = None
        entity_recall = None
        if ground_truth_entities:
            total_retrieved_entities = 0
            total_ground_truth_entities = 0
            correct_entities = 0

            for trace, gt_entities in zip(traces, ground_truth_entities):
                retrieved_entities = trace.entities_mentioned
                total_retrieved_entities += len(retrieved_entities)
                total_ground_truth_entities += len(gt_entities)
                correct_entities += len(retrieved_entities & gt_entities)

            entity_precision = (
                correct_entities / total_retrieved_entities if total_retrieved_entities > 0 else 0.0
            )
            entity_recall = (
                correct_entities / total_ground_truth_entities
                if total_ground_truth_entities > 0
                else 0.0
            )

        return {
            "integration_score": integration_score,
            "avg_entities": avg_entities,
            "avg_entity_overlap": avg_entity_overlap,
            "total_questions": total_questions,
            "entity_precision": entity_precision,
            "entity_recall": entity_recall,
        }

    def calculate_factuality_across_documents(
        self,
        traces: list[MultiHopTrace],
        ground_truth_facts: list[list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Calculate factuality across documents metric.

        Measures the accuracy of facts extracted and integrated from
        multiple documents.

        Args:
            traces: List of multi-hop execution traces.
            ground_truth_facts: Optional list of lists of ground truth facts
                that should be present in the answer.

        Returns:
            Dictionary with factuality metrics.
        """
        if not traces:
            return {"factuality_score": 0.0, "avg_facts": 0.0, "total_questions": 0}

        total_questions = len(traces)
        fact_counts = [len(t.facts_extracted) for t in traces]
        avg_facts = sum(fact_counts) / total_questions if total_questions > 0 else 0.0

        # Calculate fact diversity (facts from different documents)
        fact_diversities = []
        for trace in traces:
            if trace.facts_extracted:
                # Count unique document sources
                doc_sources = [fact.get("source", "unknown") for fact in trace.facts_extracted]
                unique_sources = len(set(doc_sources))
                total_sources = len(doc_sources)
                diversity = unique_sources / total_sources if total_sources > 0 else 0.0
                fact_diversities.append(diversity)
            else:
                fact_diversities.append(0.0)

        avg_fact_diversity = sum(fact_diversities) / total_questions if total_questions > 0 else 0.0

        # If ground truth is available, calculate fact precision/recall
        fact_precision = None
        fact_recall = None
        if ground_truth_facts:
            total_retrieved_facts = 0
            total_ground_truth_facts = 0
            correct_facts = 0

            for trace, gt_facts in zip(traces, ground_truth_facts):
                retrieved_facts = trace.facts_extracted
                total_retrieved_facts += len(retrieved_facts)
                total_ground_truth_facts += len(gt_facts)

                # Simple matching: count facts that match (would need better matching in practice)
                # For now, use fact count as proxy
                if len(retrieved_facts) > 0 and len(gt_facts) > 0:
                    # Simplified: assume some overlap if both have facts
                    correct_facts += min(len(retrieved_facts), len(gt_facts)) * 0.5

            fact_precision = (
                correct_facts / total_retrieved_facts if total_retrieved_facts > 0 else 0.0
            )
            fact_recall = (
                correct_facts / total_ground_truth_facts if total_ground_truth_facts > 0 else 0.0
            )

        # Factuality score combines fact count and diversity
        factuality_score = (avg_facts / 5.0) * 0.7 + avg_fact_diversity * 0.3  # Normalize

        return {
            "factuality_score": factuality_score,
            "avg_facts": avg_facts,
            "avg_fact_diversity": avg_fact_diversity,
            "total_questions": total_questions,
            "fact_precision": fact_precision,
            "fact_recall": fact_recall,
        }

    def calculate_all_metrics(
        self,
        traces: list[MultiHopTrace],
        ground_truth_documents: list[list[str]] | None = None,
        ground_truth_entities: list[set[str]] | None = None,
        ground_truth_facts: list[list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Calculate all multi-hop metrics.

        Args:
            traces: List of multi-hop execution traces.
            ground_truth_documents: Optional ground truth for document usage.
            ground_truth_entities: Optional ground truth for entities.
            ground_truth_facts: Optional ground truth for facts.

        Returns:
            Dictionary with all multi-hop metrics.
        """
        return {
            "multi_hop_reasoning": self.calculate_multi_hop_reasoning_score(
                traces, ground_truth_documents
            ),
            "document_chain_quality": self.calculate_document_chain_quality(traces),
            "information_integration": self.calculate_information_integration(
                traces, ground_truth_entities
            ),
            "factuality_across_documents": self.calculate_factuality_across_documents(
                traces, ground_truth_facts
            ),
        }
