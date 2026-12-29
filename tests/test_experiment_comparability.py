"""Comparison results must expose whether runs are like-for-like.

Regression tests for two ways an experiment comparison could silently mislead:
* a requested knowledge graph that failed to build was ignored, so a "kg_only" run ended up with
  all-zero retrieval weights while still being reported as a KG result;
* improvement/regression verdicts ignored a different judge LLM, failed queries and partial scoring.
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from rag_agent.evaluation.experiment_runner import (
    SharedResourcePool,
    comparability_warnings,
    compare_results,
    print_summary,
    run_single_config,
)

ER = "rag_agent.evaluation.experiment_runner"
KG = "rag_agent.retrieval.domain_agnostic_kg"
CLEAN_SUMMARY = {"total": 30, "scored": 30, "failed": 0, "skipped": 0}
JUDGE = {"llm": "gpt-4o-mini", "llm_source": "eval_llm", "fallback": False}


def _run(metrics=None, judge=JUDGE, summary=CLEAN_SUMMARY, coverage=None):
    return {
        "metrics": metrics or {"faithfulness": 0.9, "answer_relevancy": 0.9},
        "experiment_id": "x",
        "elapsed_time": 1.0,
        "judge": judge,
        "query_summary": summary,
        "metric_coverage": coverage,
    }


@pytest.mark.unit
class TestKnowledgeGraphFailureIsNotSwallowed:
    def _pool(self):
        pool = object.__new__(SharedResourcePool)
        pool.vectorstore = MagicMock()
        pool.doc_splits = [Document(page_content="x")]
        pool.reuse_existing = False
        pool.embeddings = MagicMock()
        pool.chunk_size, pool.chunk_overlap = 100, 10
        pool.vectorstore_type, pool.vectorstore_path = "in_memory", None
        pool.table_name = "documents"
        return pool

    def test_failed_kg_build_raises(self):
        config = {"enable_knowledge_graph": True, "enable_reranking": False}
        with (
            patch(f"{KG}.EnhancedKnowledgeGraphBuilder", side_effect=OSError("no spacy model")),
            patch("rag_agent.retrieval.hybrid_retriever.create_hybrid_retriever") as hybrid,
            patch(f"{ER}.RAGAgent"),
        ):
            with pytest.raises(OSError, match="no spacy model"):
                self._pool().get_retriever(config, "openai", "m")
        hybrid.assert_not_called()

    def test_kg_disabled_does_not_touch_kg_code(self):
        config = {"enable_knowledge_graph": False, "enable_reranking": False}
        with (
            patch(f"{KG}.EnhancedKnowledgeGraphBuilder") as builder,
            patch("rag_agent.retrieval.hybrid_retriever.create_hybrid_retriever") as hybrid,
            patch(f"{ER}.RAGAgent"),
        ):
            self._pool().get_retriever(config, "openai", "m")
        builder.assert_not_called()
        assert hybrid.call_args.kwargs["kg_retriever"] is None


@pytest.mark.unit
class TestComparabilityWarnings:
    def test_clean_comparison_has_no_warnings(self):
        result = compare_results({"baseline": _run(), "variant": _run()})
        assert result["summary"]["warnings"] == []

    def test_different_judge_is_flagged(self):
        other = {"llm": "agent-llm", "llm_source": "agent_fallback", "fallback": True}
        result = compare_results({"baseline": _run(), "variant": _run(judge=other)})
        text = " | ".join(result["summary"]["warnings"])
        assert "different judge than baseline" in text
        assert "configured eval LLM could not be created" in text

    def test_failed_queries_flagged(self):
        summary = {"total": 30, "scored": 24, "failed": 5, "skipped": 1}
        result = compare_results({"baseline": _run(), "variant": _run(summary=summary)})
        text = " | ".join(result["summary"]["warnings"])
        assert "6 of 30 queries failed or were skipped" in text
        assert "24 scored queries vs 30 for baseline" in text

    def test_partial_metric_coverage_flagged(self):
        coverage = {"faithfulness": {"scored": 20, "total": 30}}
        result = compare_results({"baseline": _run(coverage=coverage), "variant": _run()})
        assert any(
            "baseline: faithfulness is based on 20 of 30" in w
            for w in result["summary"]["warnings"]
        )

    def test_baseline_problems_are_reported_once(self):
        summary = {"total": 30, "scored": 28, "failed": 2, "skipped": 0}
        result = compare_results(
            {
                "baseline": _run(summary=summary),
                "a": _run(summary=summary),
                "b": _run(summary=summary),
            }
        )
        baseline_warnings = [w for w in result["summary"]["warnings"] if w.startswith("baseline:")]
        assert len(baseline_warnings) == 1

    def test_missing_provenance_is_tolerated(self):
        legacy = {"metrics": {"faithfulness": 0.9}, "experiment_id": "x", "elapsed_time": 1.0}
        result = compare_results({"baseline": legacy, "variant": dict(legacy)})
        assert result["summary"]["warnings"] == []
        assert comparability_warnings("baseline", legacy, "variant", legacy, ["faithfulness"]) == []

    def test_verdict_logic_is_unchanged(self):
        base = _run(metrics={"faithfulness": 0.80})
        better = _run(metrics={"faithfulness": 0.95}, judge={"llm": "x", "llm_source": "agent"})
        result = compare_results({"baseline": base, "variant": better})
        assert result["summary"]["improvements"] == ["variant_faithfulness"]
        assert result["summary"]["warnings"], "a verdict from different judges must carry a warning"

    def test_provenance_carried_into_configurations(self):
        result = compare_results({"baseline": _run(), "variant": _run()})
        for name in ("baseline", "variant"):
            assert result["configurations"][name]["judge"] == JUDGE
            assert result["configurations"][name]["query_summary"] == CLEAN_SUMMARY

    def test_print_summary_shows_warnings_first(self, capsys):
        summary = {"total": 30, "scored": 24, "failed": 6, "skipped": 0}
        result = compare_results({"baseline": _run(), "variant": _run(summary=summary)})
        print_summary(result)
        out = capsys.readouterr().out
        assert "COMPARABILITY WARNINGS" in out
        assert out.index("COMPARABILITY WARNINGS") < out.index("BASELINE:")


@pytest.mark.unit
class TestRunSingleConfigProvenance:
    @patch(f"{ER}.EvaluationPipeline")
    @patch(f"{ER}.create_rag_agent")
    def test_provenance_is_returned(self, _agent, pipeline_cls):
        pipeline_cls.return_value.run_evaluation.return_value = {
            "metrics": {"faithfulness": 0.9},
            "experiment_id": "e1",
            "query_summary": CLEAN_SUMMARY,
            "metric_coverage": {"faithfulness": {"scored": 30, "total": 30}},
            "config": {"judge": JUDGE},
        }
        result = run_single_config(
            "cfg", {}, [Document(page_content="x")], MagicMock(), "openai", "m", 1, verbose=False
        )
        assert result["query_summary"] == CLEAN_SUMMARY
        assert result["judge"] == JUDGE
        assert result["metric_coverage"]["faithfulness"]["scored"] == 30


@pytest.mark.unit
class TestGoldContextFallbackWarning:
    def test_flagged_for_baseline_and_variant(self):
        summary = {"total": 30, "scored": 30, "failed": 0, "skipped": 0, "gold_context_fallback": 7}
        result = compare_results({"baseline": _run(), "variant": _run(summary=summary)})
        text = " | ".join(result["summary"]["warnings"])
        assert "variant: 7 of 30 scored queries retrieved nothing" in text
        assert "context metrics are optimistic" in text


@pytest.mark.unit
class TestContextFallbackModeWarnings:
    def test_mode_mismatch_flagged(self):
        base = {**_run(), "context_fallback": "use"}
        variant = {**_run(), "context_fallback": "exclude"}
        text = " | ".join(
            compare_results({"baseline": base, "variant": variant})["summary"]["warnings"]
        )
        assert "context_fallback='exclude' but baseline used 'use'" in text

    def test_same_mode_not_flagged(self):
        base = {**_run(), "context_fallback": "exclude"}
        assert (
            compare_results({"baseline": base, "variant": dict(base)})["summary"]["warnings"] == []
        )

    def test_excluded_queries_flagged(self):
        summary = {**CLEAN_SUMMARY, "no_retrieval_excluded": 4, "scored": 26}
        variant = {**_run(summary=summary), "context_fallback": "exclude"}
        text = " | ".join(
            compare_results({"baseline": _run(), "variant": variant})["summary"]["warnings"]
        )
        assert "4 of 30 queries answered without retrieval" in text


@pytest.mark.unit
class TestRunSingleConfigWiring:
    """Embeddings, judge and fallback settings must reach the agent/pipeline and the saved config."""

    @patch(f"{ER}.EvaluationPipeline")
    @patch(f"{ER}.create_rag_agent")
    def test_env_settings_are_wired_and_recorded(self, create_agent, pipeline_cls, monkeypatch):
        monkeypatch.setenv("EVAL_EMBEDDINGS_PROVIDER", "huggingface")
        monkeypatch.setenv("EVAL_EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        monkeypatch.setenv("EVAL_LLM_PROVIDER", "google")
        monkeypatch.setenv("EVAL_LLM_MODEL", "judge-model")
        monkeypatch.setenv("EVAL_CONTEXT_FALLBACK", "exclude")
        pipeline_cls.return_value.run_evaluation.return_value = {"metrics": {}, "config": {}}
        run_single_config(
            "cfg",
            {},
            [Document(page_content="x")],
            MagicMock(),
            "google",
            "agent-model",
            1,
            verbose=False,
        )
        agent_kwargs = create_agent.call_args.kwargs
        assert agent_kwargs["embeddings_provider"] == "huggingface"
        assert agent_kwargs["embeddings_model"] == "sentence-transformers/all-MiniLM-L6-v2"
        pipe_kwargs = pipeline_cls.call_args.kwargs
        assert pipe_kwargs["eval_llm_provider"] == "google"
        assert pipe_kwargs["eval_llm_model"] == "judge-model"
        assert pipe_kwargs["context_fallback"] == "exclude"
        saved = pipeline_cls.return_value.run_evaluation.call_args.kwargs["config"]
        assert saved["llm_model"] == "agent-model" and saved["llm_provider"] == "google"
        assert saved["embeddings_provider"] == "huggingface"

    @patch(f"{ER}.EvaluationPipeline")
    @patch(f"{ER}.create_rag_agent")
    def test_defaults_when_env_unset(self, create_agent, pipeline_cls, monkeypatch):
        for var in (
            "EVAL_EMBEDDINGS_PROVIDER",
            "EVAL_EMBEDDINGS_MODEL",
            "EVAL_LLM_PROVIDER",
            "EVAL_LLM_MODEL",
            "EVAL_CONTEXT_FALLBACK",
        ):
            monkeypatch.delenv(var, raising=False)
        pipeline_cls.return_value.run_evaluation.return_value = {"metrics": {}, "config": {}}
        run_single_config(
            "cfg", {}, [Document(page_content="x")], MagicMock(), "openai", "m", 1, verbose=False
        )
        assert create_agent.call_args.kwargs["embeddings_provider"] is None
        assert pipeline_cls.call_args.kwargs["context_fallback"] == "use"
        assert pipeline_cls.call_args.kwargs["eval_llm_provider"] is None


@pytest.mark.unit
class TestNothingComparedIsNotAPass:
    """Regression: a run where every query failed used to end with 'PASSED - maintain performance'."""

    def test_empty_baseline_is_an_error_with_detail(self):
        failed = {"total": 2, "scored": 0, "failed": 2, "skipped": 0}
        baseline = {**_run(metrics={}, summary=failed), "metrics": {}}
        result = compare_results({"baseline": baseline, "variant": _run()})
        assert "produced no metrics" in result["error"]
        assert "2 of 2 queries failed" in result["error"]

    def test_empty_variant_is_warned_not_silently_dropped(self):
        variant = {**_run(), "metrics": {}}
        result = compare_results({"baseline": _run(), "variant": variant})
        assert "variant: produced no metrics" in " | ".join(result["summary"]["warnings"])

    def test_verdict_is_inconclusive_when_nothing_was_compared(self, capsys):
        from rag_agent.evaluation.experiment_runner import print_verdict

        print_verdict({}, test_name="T")
        out = capsys.readouterr().out
        assert "INCONCLUSIVE" in out and "PASSED" not in out

    def test_verdict_for_error_comparison_is_inconclusive(self, capsys):
        from rag_agent.evaluation.experiment_runner import print_verdict

        error = compare_results({"baseline": {"metrics": {}}, "variant": _run()})
        print_verdict(error.get("summary", {}), test_name="T")
        assert "INCONCLUSIVE" in capsys.readouterr().out

    def test_passed_verdict_mentions_warnings(self, capsys):
        from rag_agent.evaluation.experiment_runner import print_verdict

        print_verdict({"stable": ["m"], "warnings": ["variant: different judge"]}, "T")
        out = capsys.readouterr().out
        assert "PASSED" in out and "comparability warnings apply" in out

    def test_clean_passed_verdict_has_no_note(self, capsys):
        from rag_agent.evaluation.experiment_runner import print_verdict

        print_verdict({"stable": ["m"], "warnings": []}, "T")
        assert "NOTE" not in capsys.readouterr().out
