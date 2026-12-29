"""Tests for the local embeddings provider, the shared LLM rate limiter and RAGAS run config."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from rag_agent import llm_providers
from rag_agent.evaluation.metrics import ragas_metrics as rm
from rag_agent.llm_providers import (
    LLMProvider,
    create_embeddings,
    create_llm,
    get_shared_rate_limiter,
    llm_request_count,
)


@pytest.fixture(autouse=True)
def _fresh_limiter(monkeypatch):
    """Each test starts without a shared limiter and without the rate limit env var."""
    monkeypatch.setattr(llm_providers, "_SHARED_RATE_LIMITER", None)
    monkeypatch.delenv("LLM_REQUESTS_PER_MINUTE", raising=False)


@pytest.mark.unit
class TestHuggingFaceEmbeddings:
    def test_default_model_and_kwargs(self):
        with patch("langchain_community.embeddings.HuggingFaceEmbeddings") as hf:
            result = create_embeddings(LLMProvider.HUGGINGFACE, device="cpu")
        hf.assert_called_once_with(
            model_name="sentence-transformers/all-MiniLM-L6-v2", device="cpu"
        )
        assert result is hf.return_value

    def test_custom_model(self):
        with patch("langchain_community.embeddings.HuggingFaceEmbeddings") as hf:
            create_embeddings("huggingface", model_name="BAAI/bge-small-en-v1.5")
        assert hf.call_args.kwargs["model_name"] == "BAAI/bge-small-en-v1.5"

    def test_is_embeddings_only(self):
        with pytest.raises(ValueError, match="embeddings only"):
            create_llm("huggingface")


@pytest.mark.unit
class TestSharedRateLimiter:
    def test_disabled_by_default(self):
        assert get_shared_rate_limiter() is None
        assert llm_request_count() == 0

    @pytest.mark.parametrize("value", ["", "abc", "0", "-5"])
    def test_invalid_values_disable_it(self, monkeypatch, value):
        monkeypatch.setenv("LLM_REQUESTS_PER_MINUTE", value)
        assert get_shared_rate_limiter() is None

    def test_configured_rate_and_sharing(self, monkeypatch):
        monkeypatch.setenv("LLM_REQUESTS_PER_MINUTE", "30")
        limiter = get_shared_rate_limiter()
        assert limiter.requests_per_second == pytest.approx(0.5)
        assert get_shared_rate_limiter() is limiter

    def test_create_llm_injects_the_shared_limiter(self, monkeypatch):
        monkeypatch.setenv("LLM_REQUESTS_PER_MINUTE", "600")
        with patch.object(llm_providers, "_create_google_llm") as factory:
            create_llm("google", model_name="m")
            create_llm("google", model_name="m")
        limiters = [c.kwargs["rate_limiter"] for c in factory.call_args_list]
        assert limiters[0] is limiters[1] is get_shared_rate_limiter()

    def test_create_llm_without_env_adds_nothing(self):
        with patch.object(llm_providers, "_create_google_llm") as factory:
            create_llm("google", model_name="m")
        assert "rate_limiter" not in factory.call_args.kwargs

    def test_explicit_limiter_is_respected(self, monkeypatch):
        monkeypatch.setenv("LLM_REQUESTS_PER_MINUTE", "600")
        mine = MagicMock()
        with patch.object(llm_providers, "_create_google_llm") as factory:
            create_llm("google", model_name="m", rate_limiter=mine)
        assert factory.call_args.kwargs["rate_limiter"] is mine

    def test_requests_are_counted(self, monkeypatch):
        monkeypatch.setenv("LLM_REQUESTS_PER_MINUTE", "60000")  # effectively unthrottled
        limiter = get_shared_rate_limiter()
        for _ in range(3):
            limiter.acquire()
        assert llm_request_count() == 3

    def test_async_requests_are_counted(self, monkeypatch):
        import asyncio

        monkeypatch.setenv("LLM_REQUESTS_PER_MINUTE", "60000")
        asyncio.run(get_shared_rate_limiter().aacquire())
        assert llm_request_count() == 1


class _Result:
    def to_pandas(self):
        return pd.DataFrame({"faithfulness": [1.0, 1.0]})


@pytest.mark.unit
class TestRagasRunConfig:
    @pytest.fixture(autouse=True)
    def _clean_env(self, monkeypatch):
        for var in ("RAGAS_MAX_WORKERS", "RAGAS_TIMEOUT", "RAGAS_MAX_RETRIES"):
            monkeypatch.delenv(var, raising=False)

    def test_none_without_env(self):
        assert rm.RAGASMetrics().run_config is None
        assert rm.RAGASMetrics()._evaluate_kwargs() == {}

    def test_built_from_env(self, monkeypatch):
        monkeypatch.setenv("RAGAS_MAX_WORKERS", "2")
        monkeypatch.setenv("RAGAS_TIMEOUT", "600")
        config = rm.RAGASMetrics().run_config
        assert (config.max_workers, config.timeout) == (2, 600)

    def test_explicit_config_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("RAGAS_MAX_WORKERS", "2")
        explicit = MagicMock()
        assert rm.RAGASMetrics(run_config=explicit).run_config is explicit

    def test_passed_to_ragas_evaluate(self, monkeypatch):
        monkeypatch.setenv("RAGAS_MAX_WORKERS", "3")
        with patch.object(rm, "evaluate", return_value=_Result()) as evaluate:
            rm.RAGASMetrics().calculate_metrics(
                questions=["a", "b"],
                answers=["a", "b"],
                contexts=[["c"], ["c"]],
                metrics=["faithfulness"],
            )
        assert evaluate.call_args.kwargs["run_config"].max_workers == 3

    def test_not_passed_when_unset(self):
        with patch.object(rm, "evaluate", return_value=_Result()) as evaluate:
            rm.RAGASMetrics().calculate_metrics(
                questions=["a", "b"],
                answers=["a", "b"],
                contexts=[["c"], ["c"]],
                metrics=["faithfulness"],
            )
        assert "run_config" not in evaluate.call_args.kwargs


@pytest.mark.integration
class TestHuggingFaceEmbeddingsRealModel:
    def test_real_model_produces_vectors(self):
        """Runs the actual local model once (downloads on first use, cached afterwards)."""
        embeddings = create_embeddings("huggingface")
        vectors = embeddings.embed_documents(["retrieval augmented generation", "a cat"])
        assert len(vectors) == 2 and len(vectors[0]) == 384
