"""RAGAS scores must say how many examples they are based on.

Regression tests: RAGAS returns NaN for an example whose judge call failed, and a failed batch is
dropped. Both used to be averaged away silently, so a score could cover only part of the dataset
while the result claimed the full dataset size.
"""

import json
import logging
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from rag_agent.evaluation.metrics import ragas_metrics as rm
from rag_agent.evaluation.tracking.experiment_tracker import ExperimentTracker


class _Result:
    def __init__(self, df):
        self._df = df

    def to_pandas(self):
        return self._df


def _fake_evaluate(nan_rows=frozenset(), fail_batches=frozenset(), metric="faithfulness"):
    """Fake ragas.evaluate: NaN for (call, row) in nan_rows; raises for calls in fail_batches."""
    state = {"call": -1}

    def evaluate(dataset, metrics, llm=None, embeddings=None):
        state["call"] += 1
        call = state["call"]
        if call in fail_batches:
            raise RuntimeError("judge failed")
        values = [
            float("nan") if (call, i) in nan_rows else 1.0 for i in range(len(dataset["question"]))
        ]
        return _Result(pd.DataFrame({metric: values}))

    return evaluate


def _score(n, **kw):
    questions = [f"q{i}" for i in range(n)]
    with patch.object(rm, "evaluate", _fake_evaluate(**kw)):
        return rm.RAGASMetrics().calculate_metrics(
            questions=questions,
            answers=["a"] * n,
            contexts=[["c"]] * n,
            metrics=["faithfulness"],
        )


@pytest.mark.unit
class TestSmallDatasetCoverage:
    def test_full_coverage_when_nothing_fails(self, caplog):
        with caplog.at_level(logging.WARNING):
            result = _score(10)
        assert result["coverage"]["faithfulness"] == {"scored": 10, "total": 10}
        assert "based on" not in caplog.text

    def test_nan_examples_are_counted_and_warned(self, caplog):
        with caplog.at_level(logging.WARNING):
            result = _score(10, nan_rows={(0, i) for i in range(7)})
        assert result["scores"]["faithfulness"] == 1.0
        assert result["coverage"]["faithfulness"] == {"scored": 3, "total": 10}
        assert "'faithfulness' is based on 3 of 10 examples" in caplog.text

    def test_all_nan_is_none_with_zero_coverage(self):
        result = _score(5, nan_rows={(0, i) for i in range(5)})
        assert result["scores"]["faithfulness"] is None
        assert result["coverage"]["faithfulness"] == {"scored": 0, "total": 5}


@pytest.mark.unit
class TestBatchedCoverage:
    """30 examples use two batches (25 + 5), like a typical 30-question evaluation."""

    def test_clean_batched_run(self):
        result = _score(30)
        assert result["batched"] is True and result["failed_batches"] == 0
        assert result["coverage"]["faithfulness"] == {"scored": 30, "total": 30}

    def test_dropped_batch_is_reported(self, caplog):
        with caplog.at_level(logging.WARNING):
            result = _score(30, fail_batches={1})
        assert result["dataset_size"] == 30
        assert result["failed_batches"] == 1
        assert result["coverage"]["faithfulness"] == {"scored": 25, "total": 30}
        assert "1 of 2 RAGAS batches failed" in caplog.text
        assert "based on 25 of 30 examples" in caplog.text

    def test_nans_inside_a_batch_are_reported(self):
        result = _score(30, nan_rows={(0, i) for i in range(20)})
        assert result["coverage"]["faithfulness"] == {"scored": 10, "total": 30}

    def test_all_batches_failing_still_raises(self):
        with pytest.raises(RuntimeError, match="All RAGAS metric batches failed"):
            _score(30, fail_batches={0, 1})


@pytest.mark.unit
class TestCoveragePersistedByPipeline:
    def _run(self, tmp_path, coverage):
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        from rag_agent.evaluation.datasets.synthetic_loader import SyntheticDatasetLoader
        from rag_agent.evaluation.pipelines.evaluation_pipeline import EvaluationPipeline

        agent = MagicMock()
        agent.model_provider = None
        agent.invoke.return_value = {
            "messages": [
                HumanMessage(content="q"),
                ToolMessage(content="Source 1\nctx", tool_call_id="t"),
                AIMessage(content="answer"),
            ]
        }
        ragas = MagicMock()
        scores = {"scores": {"faithfulness": 1.0}}
        if coverage is not None:
            scores["coverage"] = coverage
        ragas.calculate_all_metrics.return_value = scores
        pipeline = EvaluationPipeline(
            agent=agent,
            tracker=ExperimentTracker(results_dir=tmp_path),
            ragas_metrics=ragas,
            enable_ragas=True,
            enable_workflow=False,
        )
        return pipeline.run_evaluation(
            SyntheticDatasetLoader(),
            "coverage",
            max_examples=3,
            randomize=False,
            max_concurrent_queries=1,
        )

    def test_coverage_returned_and_saved(self, tmp_path):
        coverage = {"faithfulness": {"scored": 2, "total": 3}}
        result = self._run(tmp_path, coverage)
        assert result["metric_coverage"] == coverage
        assert json.load(open(result["results_path"]))["metric_coverage"] == coverage

    def test_missing_coverage_is_tolerated(self, tmp_path):
        result = self._run(tmp_path, None)
        assert result["metric_coverage"] == {}
        assert "metric_coverage" not in json.load(open(result["results_path"]))


@pytest.mark.unit
class TestTrackerMetricCoverage:
    def test_requires_started_experiment(self, tmp_path):
        with pytest.raises(ValueError):
            ExperimentTracker(results_dir=tmp_path).set_metric_coverage({})
