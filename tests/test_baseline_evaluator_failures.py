"""BaselineEvaluator must report RAGAS failures and partial scoring in its result."""

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag_agent.agent import RAGAgent
from rag_agent.evaluation.datasets.synthetic_loader import SyntheticDatasetLoader
from rag_agent.evaluation.pipelines.baseline_evaluator import BaselineEvaluator
from rag_agent.evaluation.tracking.experiment_tracker import ExperimentTracker

RAGAS = "rag_agent.evaluation.pipelines.baseline_evaluator.RAGASMetrics"


def _agent(with_context_every=1):
    """Agent that retrieves a context only for every n-th query."""
    agent = MagicMock(spec=RAGAgent)
    calls = {"n": 0}

    def invoke(messages, config=None):
        calls["n"] += 1
        msgs = [HumanMessage(content="q")]
        if calls["n"] % with_context_every == 0:
            msgs.append(ToolMessage(content="Source 1\nctx", tool_call_id="t"))
        msgs.append(AIMessage(content="answer"))
        return {"messages": msgs, "__execution_trace__": None}

    agent.invoke.side_effect = invoke
    return agent


def _evaluator(tmp_path: Path, agent, ragas_side_effect=None):
    with patch(RAGAS) as ragas_cls:
        ragas = ragas_cls.return_value
        if ragas_side_effect is not None:
            ragas.calculate_all_metrics.side_effect = ragas_side_effect
        else:
            ragas.calculate_all_metrics.return_value = {"scores": {"faithfulness": 0.9}}
        evaluator = BaselineEvaluator(agent=agent, tracker=ExperimentTracker(results_dir=tmp_path))
    return evaluator, ragas


@pytest.mark.unit
class TestBaselineRagasFailures:
    def test_ragas_failure_is_reported_in_result_and_logs(self, tmp_path, caplog):
        evaluator, _ = _evaluator(tmp_path, _agent(), RuntimeError("judge exploded"))
        with caplog.at_level(logging.ERROR):
            result = evaluator.evaluate_dataset(SyntheticDatasetLoader(), "b", max_examples=2)
        assert result["metrics"] == {} or "faithfulness" not in result["metrics"]
        assert result["ragas_error"] == "judge exploded"
        assert "Could not calculate RAGAS metrics" in caplog.text

    def test_successful_run_has_no_error(self, tmp_path):
        evaluator, _ = _evaluator(tmp_path, _agent())
        result = evaluator.evaluate_dataset(SyntheticDatasetLoader(), "b", max_examples=2)
        assert result["ragas_error"] is None
        assert result["ragas_examples_scored"] == 2

    def test_examples_without_contexts_are_excluded_from_ragas(self, tmp_path, caplog):
        """No retrieved contexts and no gold contexts either: nothing to score."""
        dataset = SyntheticDatasetLoader()
        for example in dataset.get_examples():
            example.contexts = []
        evaluator, ragas = _evaluator(tmp_path, _agent(with_context_every=2))
        with caplog.at_level(logging.WARNING):
            result = evaluator.evaluate_dataset(dataset, "b", max_examples=4)
        assert result["num_queries"] == 4
        assert result["ragas_examples_scored"] == 2
        assert len(ragas.calculate_all_metrics.call_args.kwargs["questions"]) == 2
        assert "2 of 4 examples had no retrieved contexts" in caplog.text
        assert result["gold_context_fallback"] == 0

    def test_gold_context_substitution_is_counted_and_warned(self, tmp_path, caplog):
        """Retrieved nothing, but the dataset has gold contexts: graded on those instead."""
        evaluator, ragas = _evaluator(tmp_path, _agent(with_context_every=2))
        with caplog.at_level(logging.WARNING):
            result = evaluator.evaluate_dataset(SyntheticDatasetLoader(), "b", max_examples=4)
        assert result["gold_context_fallback"] == 2
        assert result["ragas_examples_scored"] == 4
        assert "2 of 4 queries retrieved no contexts" in caplog.text
        sent = ragas.calculate_all_metrics.call_args.kwargs["contexts"]
        assert sum(1 for ctx in sent if ctx == ["Source 1\nctx"]) == 2

    def test_custom_evaluation_reports_ragas_failure(self, tmp_path):
        agent = _agent()
        agent.query.return_value = "answer"
        evaluator, _ = _evaluator(tmp_path, agent, RuntimeError("boom"))
        result = evaluator.evaluate_custom(
            questions=["q1"], ground_truths=["gt"], experiment_name="c"
        )
        assert result["ragas_error"] == "boom"


@pytest.mark.unit
class TestBaselineEmbeddingExtraction:
    def test_embedding_extraction_failure_is_logged(self, tmp_path, caplog):
        agent = MagicMock(spec=RAGAgent)
        agent.retriever = MagicMock()
        type(agent.retriever).vectorstore = property(
            lambda self: (_ for _ in ()).throw(OSError("x"))
        )
        with patch(RAGAS), caplog.at_level(logging.WARNING):
            BaselineEvaluator(agent=agent, tracker=ExperimentTracker(results_dir=tmp_path))
        assert "Could not extract embeddings for RAGAS" in caplog.text
