"""The judge (LLM/embeddings) used for RAGAS must be recorded with the experiment.

Regression tests: if the configured eval LLM could not be created, RAGAS silently fell back to the
agent's own LLM (or to RAGAS's built-in default), and nothing in the saved result said so, making
runs graded by different judges look comparable.
"""

import json
import logging
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag_agent.evaluation.datasets.synthetic_loader import SyntheticDatasetLoader
from rag_agent.evaluation.pipelines.evaluation_pipeline import EvaluationPipeline
from rag_agent.evaluation.tracking.experiment_tracker import ExperimentTracker

LLM_FACTORY = "rag_agent.llm_providers.get_llm_from_config"
EMB_FACTORY = "rag_agent.llm_providers.create_ragas_embeddings"


class _LLM:
    def __init__(self, model_name):
        self.model_name = model_name


def _agent(model=None, with_model_attrs=True):
    spec = ["retriever", "invoke"] + (["model"] if with_model_attrs else [])
    agent = MagicMock(spec=spec)
    agent.retriever = MagicMock(spec=[])
    if with_model_attrs:
        agent.model = model
    agent.invoke.return_value = {
        "messages": [
            HumanMessage(content="q"),
            ToolMessage(content="Source 1\nctx", tool_call_id="t"),
            AIMessage(content="answer"),
        ]
    }
    return agent


def _pipeline(tmp_path, agent, **kw):
    with (
        patch("rag_agent.evaluation.pipelines.evaluation_pipeline.RAGASMetrics") as ragas_cls,
        patch(EMB_FACTORY, side_effect=OSError("no embeddings")),
    ):
        ragas_cls.return_value.calculate_all_metrics.return_value = {"scores": {}}
        pipeline = EvaluationPipeline(
            agent=agent,
            tracker=ExperimentTracker(results_dir=tmp_path),
            enable_ragas=True,
            enable_workflow=False,
            **kw,
        )
    return pipeline, ragas_cls


@pytest.mark.unit
class TestJudgeInfo:
    def test_configured_eval_llm_is_used_and_recorded(self, tmp_path):
        with patch(LLM_FACTORY, return_value=_LLM("gpt-4o-mini")):
            pipeline, ragas_cls = _pipeline(
                tmp_path,
                _agent(_LLM("agent-llm")),
                eval_llm_provider="openai",
                eval_llm_model="gpt-4o-mini",
            )
        assert pipeline.judge_info["llm_source"] == "eval_llm"
        assert pipeline.judge_info["llm"] == "gpt-4o-mini"
        assert pipeline.judge_info["fallback"] is False
        assert pipeline.judge_info["configured_eval_llm"] == "openai/gpt-4o-mini"
        assert ragas_cls.call_args.kwargs["llm"].model_name == "gpt-4o-mini"

    def test_failed_eval_llm_falls_back_loudly(self, tmp_path, caplog):
        with patch(LLM_FACTORY, side_effect=ValueError("no key")), caplog.at_level(logging.WARNING):
            pipeline, _ = _pipeline(
                tmp_path,
                _agent(_LLM("agent-llm")),
                eval_llm_provider="openai",
                eval_llm_model="gpt-4o-mini",
            )
        info = pipeline.judge_info
        assert info["llm_source"] == "agent_fallback" and info["fallback"] is True
        assert info["llm"] == "agent-llm" and info["configured_eval_llm"] == "openai/gpt-4o-mini"
        assert "NOT comparable" in caplog.text

    def test_no_eval_llm_means_self_grading_is_recorded(self, tmp_path):
        pipeline, _ = _pipeline(tmp_path, _agent(_LLM("agent-llm")))
        assert pipeline.judge_info["llm_source"] == "agent"
        assert pipeline.judge_info["fallback"] is False
        assert pipeline.judge_info["configured_eval_llm"] is None

    def test_unresolvable_llm_is_flagged_as_ragas_default(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING):
            pipeline, _ = _pipeline(tmp_path, _agent(with_model_attrs=False))
        assert pipeline.judge_info["llm_source"] == "ragas_default"
        assert pipeline.judge_info["llm"] is None
        assert pipeline.judge_info["embeddings_source"] == "ragas_default"
        assert "built-in default judge" in caplog.text

    def test_externally_supplied_metrics_are_marked(self, tmp_path):
        pipeline = EvaluationPipeline(
            agent=_agent(),
            tracker=ExperimentTracker(results_dir=tmp_path),
            ragas_metrics=MagicMock(),
            enable_workflow=False,
        )
        assert pipeline.judge_info == {"llm_source": "external"}

    def test_judge_is_saved_in_experiment_config(self, tmp_path):
        with patch(LLM_FACTORY, side_effect=ValueError("no key")):
            pipeline, _ = _pipeline(
                tmp_path,
                _agent(_LLM("agent-llm")),
                eval_llm_provider="openai",
                eval_llm_model="gpt-4o-mini",
            )
        result = pipeline.run_evaluation(
            SyntheticDatasetLoader(),
            "judge",
            max_examples=2,
            randomize=False,
            max_concurrent_queries=1,
        )
        assert result["config"]["judge"]["llm_source"] == "agent_fallback"
        saved = json.load(open(result["results_path"]))
        assert saved["config"]["judge"]["fallback"] is True

    def test_ragas_disabled_records_no_judge(self, tmp_path):
        pipeline = EvaluationPipeline(
            agent=_agent(),
            tracker=ExperimentTracker(results_dir=tmp_path),
            enable_ragas=False,
            enable_workflow=False,
        )
        result = pipeline.run_evaluation(
            SyntheticDatasetLoader(),
            "noragas",
            max_examples=1,
            randomize=False,
            max_concurrent_queries=1,
        )
        assert result["config"]["judge"] is None
