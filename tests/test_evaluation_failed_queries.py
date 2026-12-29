"""Failed and skipped queries must not be scored, and must be reported.

Regression tests: placeholder answers such as "[ERROR: rate limited]" used to be passed to the
metrics layer as if they were real answers, silently skewing every metric, and nothing in the saved
result said how many queries had failed.
"""

import asyncio
import json
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from rag_agent.evaluation.datasets.synthetic_loader import SyntheticDatasetLoader
from rag_agent.evaluation.pipelines.evaluation_pipeline import EvaluationPipeline
from rag_agent.evaluation.tracking.experiment_tracker import ExperimentTracker


class ScriptedAgent:
    """Agent whose i-th call (1-based) raises the scripted exception, else answers normally."""

    model_provider = None
    retriever = MagicMock()

    def __init__(self, failures: dict[int, Exception]):
        self.failures = failures
        self.calls = 0

    def _result(self, messages):
        self.calls += 1
        if self.calls in self.failures:
            raise self.failures[self.calls]
        return {
            "messages": [
                HumanMessage(content=messages[-1].content),
                ToolMessage(content="Source 1\nsome context", tool_call_id="t"),
                AIMessage(content=f"real answer {self.calls}"),
            ]
        }

    def invoke(self, messages, config=None):
        return self._result(messages)

    async def ainvoke(self, messages, config=None):
        return self._result(messages)


def _pipeline(tmp_path, agent, monitoring=True):
    seen: dict = {}
    ragas = MagicMock()

    def calculate(questions, answers, contexts, ground_truths=None):
        seen.update(questions=list(questions), answers=list(answers), n_contexts=len(contexts))
        return {"scores": {"faithfulness": 0.9}}

    ragas.calculate_all_metrics.side_effect = calculate
    pipeline = EvaluationPipeline(
        agent=agent,
        tracker=ExperimentTracker(results_dir=tmp_path),
        ragas_metrics=ragas,
        enable_ragas=True,
        enable_workflow=False,
        enable_health_monitoring=monitoring,
    )
    return pipeline, ragas, seen


def _run(pipeline, n=6):
    return pipeline.run_evaluation(
        SyntheticDatasetLoader(),
        "failed-queries",
        max_examples=n,
        randomize=False,
        max_concurrent_queries=1,
        enable_early_exit=False,
    )


@pytest.mark.unit
@pytest.mark.parametrize("monitoring", [True, False])
class TestFailedQueriesAreNotScored:
    def test_errors_excluded_from_metric_inputs(self, tmp_path, monitoring):
        agent = ScriptedAgent({2: RuntimeError("rate limited"), 4: RuntimeError("boom")})
        pipeline, _, seen = _pipeline(tmp_path, agent, monitoring)
        _run(pipeline)
        assert all(a.startswith("real answer") for a in seen["answers"])
        assert len(seen["answers"]) == len(seen["questions"]) == seen["n_contexts"] == 4

    def test_recursion_limit_skips_are_excluded_too(self, tmp_path, monitoring):
        agent = ScriptedAgent({3: GraphRecursionError("too deep")})
        pipeline, _, seen = _pipeline(tmp_path, agent, monitoring)
        result = _run(pipeline)
        assert not any("[SKIPPED" in a for a in seen["answers"])
        assert result["query_summary"] == {
            "total": 6,
            "scored": 5,
            "failed": 0,
            "skipped": 1,
            "gold_context_fallback": 0,
            "no_retrieval_excluded": 0,
        }

    def test_summary_returned_and_persisted(self, tmp_path, monitoring):
        agent = ScriptedAgent({1: RuntimeError("x"), 5: GraphRecursionError("y")})
        pipeline, _, _ = _pipeline(tmp_path, agent, monitoring)
        result = _run(pipeline)
        expected = {
            "total": 6,
            "scored": 4,
            "failed": 1,
            "skipped": 1,
            "gold_context_fallback": 0,
            "no_retrieval_excluded": 0,
        }
        assert result["query_summary"] == expected
        saved = json.loads(open(result["results_path"]).read())
        assert saved["query_summary"] == expected

    def test_failed_queries_stay_visible_in_the_record(self, tmp_path, monitoring):
        agent = ScriptedAgent({2: RuntimeError("rate limited")})
        pipeline, _, _ = _pipeline(tmp_path, agent, monitoring)
        result = _run(pipeline)
        assert len(result["results"]) == 6 == result["num_queries"]
        failed = [r for r in result["results"] if r["answer"].startswith("[ERROR")]
        assert len(failed) == 1
        assert failed[0]["metadata"]["excluded_from_metrics"] == "error"

    def test_clean_run_reports_everything_scored(self, tmp_path, monitoring):
        pipeline, _, seen = _pipeline(tmp_path, ScriptedAgent({}), monitoring)
        result = _run(pipeline)
        assert result["query_summary"] == {
            "total": 6,
            "scored": 6,
            "failed": 0,
            "skipped": 0,
            "gold_context_fallback": 0,
            "no_retrieval_excluded": 0,
        }
        assert len(seen["answers"]) == 6


@pytest.mark.unit
class TestAllQueriesFail:
    def test_no_scoring_attempted_and_failures_reported(self, tmp_path):
        agent = ScriptedAgent({i: RuntimeError("down") for i in range(1, 7)})
        pipeline, ragas, _ = _pipeline(tmp_path, agent, monitoring=False)
        result = _run(pipeline)
        ragas.calculate_all_metrics.assert_not_called()
        assert result["metrics"] == {}
        assert result["query_summary"] == {
            "total": 6,
            "scored": 0,
            "failed": 6,
            "skipped": 0,
            "gold_context_fallback": 0,
            "no_retrieval_excluded": 0,
        }


@pytest.mark.unit
class TestAsyncPathMatchesSync:
    def test_async_excludes_failed_queries(self, tmp_path):
        agent = ScriptedAgent({2: RuntimeError("rate limited"), 3: GraphRecursionError("deep")})
        pipeline, _, seen = _pipeline(tmp_path, agent)
        result = asyncio.run(
            pipeline.async_run_evaluation(
                SyntheticDatasetLoader(),
                "async-failed",
                max_examples=5,
                randomize=False,
                enable_early_exit=False,
                max_concurrent_queries=1,
            )
        )
        assert all(a.startswith("real answer") for a in seen["answers"])
        assert result["query_summary"]["scored"] == len(seen["answers"])
        summary = result["query_summary"]
        assert summary["failed"] + summary["skipped"] + summary["scored"] == summary["total"] == 5
        assert summary["failed"] == 1 and summary["skipped"] == 1


@pytest.mark.unit
class TestTrackerQuerySummary:
    def test_requires_started_experiment(self, tmp_path):
        with pytest.raises(ValueError):
            ExperimentTracker(results_dir=tmp_path).set_query_summary({"total": 1})


@pytest.mark.unit
class TestGoldContextFallbackIsReported:
    """Answers graded on the dataset's gold contexts (agent retrieved nothing) must be counted."""

    def test_fallback_counted_in_summary(self, tmp_path):
        class NoRetrievalAgent(ScriptedAgent):
            def _result(self, messages):
                self.calls += 1
                return {
                    "messages": [HumanMessage(content=messages[-1].content), AIMessage(content="a")]
                }

        pipeline, _, seen = _pipeline(tmp_path, NoRetrievalAgent({}))
        result = _run(pipeline)
        assert result["query_summary"]["gold_context_fallback"] == 6
        assert result["query_summary"]["scored"] == 6

    def test_normal_retrieval_is_not_counted(self, tmp_path):
        pipeline, _, _ = _pipeline(tmp_path, ScriptedAgent({}))
        assert _run(pipeline)["query_summary"]["gold_context_fallback"] == 0


class NoRetrievalAgent(ScriptedAgent):
    """Agent that answers every query directly, without retrieving anything."""

    def _result(self, messages):
        self.calls += 1
        return {"messages": [HumanMessage(content=messages[-1].content), AIMessage(content="a")]}


def _pipeline_mode(tmp_path, agent, mode):
    pipeline, ragas, seen = _pipeline(tmp_path, agent)
    pipeline.context_fallback = mode
    return pipeline, ragas, seen


@pytest.mark.unit
class TestContextFallbackModes:
    def test_invalid_mode_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="context_fallback"):
            EvaluationPipeline(
                agent=ScriptedAgent({}),
                tracker=ExperimentTracker(results_dir=tmp_path),
                enable_ragas=False,
                context_fallback="nonsense",
            )

    def test_use_mode_grades_against_gold_contexts(self, tmp_path):
        pipeline, _, seen = _pipeline_mode(tmp_path, NoRetrievalAgent({}), "use")
        result = _run(pipeline)
        assert result["query_summary"]["scored"] == 6
        assert result["query_summary"]["gold_context_fallback"] == 6
        assert result["query_summary"]["no_retrieval_excluded"] == 0
        assert all(seen["n_contexts"] for _ in [0]) and seen["n_contexts"] == 6
        assert result["config"]["context_fallback"] == "use"

    def test_exclude_mode_leaves_them_out_of_ragas(self, tmp_path):
        pipeline, ragas, seen = _pipeline_mode(tmp_path, NoRetrievalAgent({}), "exclude")
        result = _run(pipeline)
        ragas.calculate_all_metrics.assert_not_called()
        assert result["query_summary"] == {
            "total": 6,
            "scored": 0,
            "failed": 0,
            "skipped": 0,
            "gold_context_fallback": 0,
            "no_retrieval_excluded": 6,
        }
        assert result["config"]["context_fallback"] == "exclude"
        assert all(
            r["metadata"]["excluded_from_ragas"] == "no_retrieval" for r in result["results"]
        )

    def test_exclude_mode_scores_only_queries_that_retrieved(self, tmp_path):
        class Mixed(ScriptedAgent):
            def _result(self, messages):
                self.calls += 1
                msgs = [HumanMessage(content=messages[-1].content)]
                if self.calls % 2:
                    msgs.append(ToolMessage(content="Source 1\nctx", tool_call_id="t"))
                msgs.append(AIMessage(content=f"answer {self.calls}"))
                return {"messages": msgs}

        pipeline, _, seen = _pipeline_mode(tmp_path, Mixed({}), "exclude")
        result = _run(pipeline)
        assert seen["answers"] == ["answer 1", "answer 3", "answer 5"]
        summary = result["query_summary"]
        assert (summary["scored"], summary["no_retrieval_excluded"], summary["total"]) == (3, 3, 6)

    def test_exclude_mode_keeps_traces_for_workflow_metrics(self, tmp_path):
        workflow = MagicMock()
        workflow.calculate_all_metrics.return_value = {}
        pipeline = EvaluationPipeline(
            agent=NoRetrievalAgent({}),
            tracker=ExperimentTracker(results_dir=tmp_path),
            ragas_metrics=MagicMock(),
            workflow_metrics=workflow,
            enable_ragas=True,
            enable_workflow=True,
            context_fallback="exclude",
        )
        _run(pipeline)
        assert len(workflow.calculate_all_metrics.call_args.args[0]) == 6
