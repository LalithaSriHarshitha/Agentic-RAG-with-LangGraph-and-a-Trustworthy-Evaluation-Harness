"""Unit tests for multi-hop metrics."""

import pytest

from rag_agent.evaluation.metrics.multi_hop_metrics import MultiHopMetrics, MultiHopTrace


@pytest.mark.unit
class TestMultiHopTrace:
    """Test MultiHopTrace dataclass."""

    def test_initialization(self):
        """Test MultiHopTrace initialization."""
        trace = MultiHopTrace(
            question="Q1",
            answer="A1",
            documents_used=["doc1", "doc2"],
            entities_mentioned={"entity1", "entity2"},
            facts_extracted=[{"fact": "fact1"}, {"fact": "fact2"}],
            reasoning_steps=["step1", "step2"],
        )
        assert len(trace.documents_used) == 2
        assert len(trace.entities_mentioned) == 2
        assert len(trace.facts_extracted) == 2
        assert len(trace.reasoning_steps) == 2


@pytest.mark.unit
class TestMultiHopMetrics:
    """Test MultiHopMetrics class."""

    def test_initialization(self):
        """Test MultiHopMetrics initialization."""
        metrics = MultiHopMetrics()
        assert metrics is not None

    def test_calculate_multi_hop_reasoning_score(self):
        """Test multi-hop reasoning score calculation."""
        metrics = MultiHopMetrics()

        traces = [
            MultiHopTrace(
                question="Q1",
                answer="A1",
                documents_used=["doc1", "doc2"],
                reasoning_steps=["s1", "s2"],
            ),
            MultiHopTrace(
                question="Q2", answer="A2", documents_used=["doc1"], reasoning_steps=["s1"]
            ),
            MultiHopTrace(
                question="Q3",
                answer="A3",
                documents_used=["doc1", "doc2", "doc3"],
                reasoning_steps=["s1", "s2", "s3"],
            ),
        ]

        result = metrics.calculate_multi_hop_reasoning_score(traces)
        assert "reasoning_score" in result
        assert "multi_hop_queries" in result
        assert "total_questions" in result
        assert result["total_questions"] == 3
        assert result["multi_hop_queries"] == 2  # 2 queries with >1 document

    def test_calculate_multi_hop_reasoning_score_empty(self):
        """Test multi-hop reasoning score with empty traces."""
        metrics = MultiHopMetrics()
        result = metrics.calculate_multi_hop_reasoning_score([])
        assert result["reasoning_score"] == 0.0
        assert result["total_questions"] == 0

    def test_calculate_document_chain_quality(self):
        """Test document chain quality calculation."""
        metrics = MultiHopMetrics()

        traces = [
            MultiHopTrace(question="Q1", answer="A1", documents_used=["doc1", "doc2"]),
            MultiHopTrace(question="Q2", answer="A2", documents_used=["doc1"]),
        ]

        result = metrics.calculate_document_chain_quality(traces)
        assert "avg_chain_length" in result
        assert "avg_chain_diversity" in result
        # Use document_chain if available, otherwise documents_used
        traces_with_chains = [
            MultiHopTrace(question="Q1", answer="A1", document_chain=["doc1", "doc2"]),
            MultiHopTrace(question="Q2", answer="A2", document_chain=["doc1"]),
        ]
        result = metrics.calculate_document_chain_quality(traces_with_chains)
        assert result["avg_chain_length"] == pytest.approx(1.5, abs=0.1)

    def test_calculate_information_integration(self):
        """Test information integration calculation."""
        metrics = MultiHopMetrics()

        [
            MultiHopTrace(
                question="Q1",
                answer="A1",
                documents_used=["doc1", "doc2"],
                entities_mentioned={"entity1", "entity2"},
            ),
            MultiHopTrace(
                question="Q2",
                answer="A2",
                documents_used=["doc1"],
                entities_mentioned={"entity1"},
            ),
        ]

        # Add facts_extracted with proper structure for integration calculation
        traces_with_facts = [
            MultiHopTrace(
                question="Q1",
                answer="A1",
                documents_used=["doc1", "doc2"],
                entities_mentioned={"entity1", "entity2"},
                facts_extracted=[{"entities": {"entity1"}}, {"entities": {"entity2"}}],
            ),
            MultiHopTrace(
                question="Q2",
                answer="A2",
                documents_used=["doc1"],
                entities_mentioned={"entity1"},
                facts_extracted=[{"entities": {"entity1"}}],
            ),
        ]
        result = metrics.calculate_information_integration(traces_with_facts)
        assert "avg_entities" in result
        assert "integration_score" in result
        assert result["avg_entities"] == pytest.approx(1.5, abs=0.1)

    def test_calculate_factuality_across_documents(self):
        """Test factuality across documents calculation."""
        metrics = MultiHopMetrics()

        [
            MultiHopTrace(
                question="Q1",
                answer="A1",
                documents_used=["doc1", "doc2"],
                facts_extracted=[{"fact": "fact1"}, {"fact": "fact2"}],
            ),
            MultiHopTrace(
                question="Q2",
                answer="A2",
                documents_used=["doc1"],
                facts_extracted=[{"fact": "fact1"}],
            ),
        ]

        # Add facts with source for diversity calculation
        traces_with_sources = [
            MultiHopTrace(
                question="Q1",
                answer="A1",
                documents_used=["doc1", "doc2"],
                facts_extracted=[
                    {"fact": "fact1", "source": "doc1"},
                    {"fact": "fact2", "source": "doc2"},
                ],
            ),
            MultiHopTrace(
                question="Q2",
                answer="A2",
                documents_used=["doc1"],
                facts_extracted=[{"fact": "fact1", "source": "doc1"}],
            ),
        ]
        result = metrics.calculate_factuality_across_documents(traces_with_sources)
        assert "avg_facts" in result
        assert "factuality_score" in result
        assert result["avg_facts"] == pytest.approx(1.5, abs=0.1)

    def test_calculate_all_metrics(self):
        """Test calculating all multi-hop metrics."""
        metrics = MultiHopMetrics()

        [
            MultiHopTrace(
                question="Q1",
                answer="A1",
                documents_used=["doc1", "doc2"],
                entities_mentioned={"entity1"},
                facts_extracted=[{"fact": "fact1"}],
                reasoning_steps=["s1", "s2"],
            ),
        ]

        # Use traces with proper structure for all metrics
        traces_complete = [
            MultiHopTrace(
                question="Q1",
                answer="A1",
                documents_used=["doc1", "doc2"],
                document_chain=["doc1", "doc2"],
                entities_mentioned={"entity1"},
                facts_extracted=[{"fact": "fact1", "source": "doc1"}],
                reasoning_steps=["s1", "s2"],
            ),
        ]
        result = metrics.calculate_all_metrics(traces_complete)
        # Check that all expected metric keys are present
        assert "multi_hop_reasoning" in result
        assert "document_chain_quality" in result
        assert "information_integration" in result
        assert "factuality_across_documents" in result
