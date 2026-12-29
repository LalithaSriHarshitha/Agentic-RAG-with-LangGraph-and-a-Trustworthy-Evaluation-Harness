"""LLM provider configuration and factory functions.

This module provides a unified interface for creating LLM instances
from different providers (Ollama, OpenAI, Google Generative AI).
"""

import os
from enum import Enum
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseLanguageModel
from langchain_core.rate_limiters import InMemoryRateLimiter


class LLMProvider(str, Enum):
    """Supported LLM providers."""

    OLLAMA = "ollama"
    OPENAI = "openai"
    GOOGLE = "google"
    HUGGINGFACE = "huggingface"  # local sentence-transformers; embeddings only


class _CountingRateLimiter(InMemoryRateLimiter):
    """InMemoryRateLimiter that also counts how many requests passed through it."""

    requests: int = 0

    def acquire(self, *, blocking: bool = True) -> bool:
        """Acquire a token, counting the request."""
        self.requests += 1
        return super().acquire(blocking=blocking)

    async def aacquire(self, *, blocking: bool = True) -> bool:
        """Acquire a token asynchronously, counting the request."""
        self.requests += 1
        return await super().aacquire(blocking=blocking)


_SHARED_RATE_LIMITER: _CountingRateLimiter | None = None


def get_shared_rate_limiter() -> _CountingRateLimiter | None:
    """Return the process-wide LLM rate limiter configured by ``LLM_REQUESTS_PER_MINUTE``.

    One limiter is shared by every LLM created through :func:`create_llm`, so the agent, HyDE and
    the evaluation judge together stay under a provider quota (e.g. a free API tier).

    Returns:
        The shared limiter, or None when ``LLM_REQUESTS_PER_MINUTE`` is unset or invalid.
    """
    global _SHARED_RATE_LIMITER
    raw = os.getenv("LLM_REQUESTS_PER_MINUTE")
    if not raw:
        return None
    try:
        rpm = float(raw)
    except ValueError:
        return None
    if rpm <= 0:
        return None
    if _SHARED_RATE_LIMITER is None:
        _SHARED_RATE_LIMITER = _CountingRateLimiter(
            requests_per_second=rpm / 60.0, check_every_n_seconds=0.1, max_bucket_size=1
        )
    return _SHARED_RATE_LIMITER


def llm_request_count() -> int:
    """Number of LLM requests that have gone through the shared rate limiter so far."""
    return _SHARED_RATE_LIMITER.requests if _SHARED_RATE_LIMITER else 0


def create_llm(
    provider: str | LLMProvider = LLMProvider.OLLAMA,
    model_name: str | None = None,
    temperature: float | None = 0.0,
    max_tokens: int | None = None,
    **kwargs: Any,
) -> BaseLanguageModel:
    """Create an LLM instance from the specified provider.

    Args:
        provider: LLM provider to use. Defaults to Ollama.
        model_name: Model name. Uses provider defaults if not specified.
        temperature: Temperature for response generation.
        max_tokens: Maximum number of tokens to generate.
        **kwargs: Additional provider-specific arguments.

    Returns:
        Configured LLM instance.

    Raises:
        ValueError: If provider is not supported.
        ImportError: If required provider package is not installed.
    """
    if isinstance(provider, str):
        provider = LLMProvider(provider.lower())

    if "rate_limiter" not in kwargs:
        limiter = get_shared_rate_limiter()
        if limiter is not None:
            kwargs["rate_limiter"] = limiter

    if provider == LLMProvider.OLLAMA:
        return _create_ollama_llm(
            model_name=model_name or "llama3.2", temperature=temperature, **kwargs
        )
    elif provider == LLMProvider.OPENAI:
        return _create_openai_llm(
            model_name=model_name or "gpt-4o",
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
    elif provider == LLMProvider.GOOGLE:
        return _create_google_llm(
            model_name=model_name or "gemini-2.5-flash",
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
    elif provider == LLMProvider.HUGGINGFACE:
        raise ValueError("The 'huggingface' provider supports embeddings only, not chat models.")
    else:
        raise ValueError(f"Unsupported provider: {provider}")


def create_embeddings(
    provider: str | LLMProvider = LLMProvider.OLLAMA,
    model_name: str | None = None,
    **kwargs: Any,
) -> Embeddings:
    """Create an embeddings instance from the specified provider.

    Args:
        provider: LLM provider to use. Defaults to Ollama.
        model_name: Model name. Uses provider defaults if not specified.
        **kwargs: Additional provider-specific arguments.

    Returns:
        Configured embeddings instance.

    Raises:
        ValueError: If provider is not supported.
        ImportError: If required provider package is not installed.
    """
    if isinstance(provider, str):
        provider = LLMProvider(provider.lower())

    if provider == LLMProvider.OLLAMA:
        # mxbai-embed-large has 2x better recall than nomic-embed-text
        # Based on retrieval analysis (see scripts/analyze_retrieval.py)
        return _create_ollama_embeddings(model_name=model_name or "mxbai-embed-large", **kwargs)
    elif provider == LLMProvider.OPENAI:
        return _create_openai_embeddings(
            model_name=model_name or "text-embedding-3-small", **kwargs
        )
    elif provider == LLMProvider.GOOGLE:
        return _create_google_embeddings(
            model_name=model_name or "models/gemini-embedding-001", **kwargs
        )
    elif provider == LLMProvider.HUGGINGFACE:
        return _create_huggingface_embeddings(
            model_name=model_name or "sentence-transformers/all-MiniLM-L6-v2", **kwargs
        )
    else:
        raise ValueError(f"Unsupported provider: {provider}")


def _create_ollama_llm(model_name: str, temperature: float, **kwargs) -> BaseLanguageModel:
    """Create Ollama LLM instance."""
    try:
        from langchain_ollama import ChatOllama
    except ImportError as e:
        raise ImportError(
            "langchain-ollama package is required for Ollama support. "
            "Install with: pip install langchain-ollama"
        ) from e

    # Set default base URL if not provided
    base_url = kwargs.get("base_url", "http://localhost:11434")
    kwargs["base_url"] = base_url

    # Set default timeout for Ollama (60 seconds) if not provided
    # Ollama can be slower than cloud APIs, so we need longer timeouts
    if "timeout" not in kwargs:
        kwargs["timeout"] = 120.0  # 2 minutes default for Ollama

    return ChatOllama(model=model_name, temperature=temperature, **kwargs)


def _create_openai_llm(
    model_name: str, temperature: float | None = None, max_tokens: int | None = None, **kwargs
) -> BaseLanguageModel:
    """Create OpenAI LLM instance."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as e:
        raise ImportError(
            "langchain-openai package is required for OpenAI support. "
            "Install with: pip install langchain-openai"
        ) from e

    # gpt-5-nano only supports default temperature (1.0), not custom values
    # If temperature is None, don't set it (use default)
    llm_kwargs = {"model": model_name, **kwargs}
    # Only set temperature if provided and not None
    # For gpt-5-nano, we skip temperature to use default
    if temperature is not None and model_name != "gpt-5-nano":
        llm_kwargs["temperature"] = temperature

    if max_tokens is not None:
        llm_kwargs["max_tokens"] = max_tokens

    return ChatOpenAI(**llm_kwargs)


def _create_google_llm(
    model_name: str, temperature: float, max_tokens: int | None = None, **kwargs
) -> BaseLanguageModel:
    """Create Google Generative AI LLM instance."""
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as e:
        raise ImportError(
            "langchain-google-genai package is required for Google support. "
            "Install with: pip install langchain-google-genai"
        ) from e

    llm_kwargs = {"model": model_name, "temperature": temperature, **kwargs}

    if max_tokens is not None:
        llm_kwargs["max_output_tokens"] = max_tokens

    return ChatGoogleGenerativeAI(**llm_kwargs)


def _create_ollama_embeddings(model_name: str, **kwargs) -> Embeddings:
    """Create Ollama embeddings instance."""
    try:
        from langchain_ollama import OllamaEmbeddings
    except ImportError as e:
        raise ImportError(
            "langchain-ollama package is required for Ollama embeddings support. "
            "Install with: pip install langchain-ollama"
        ) from e

    # Set default base URL if not provided
    base_url = kwargs.get("base_url", "http://localhost:11434")
    kwargs["base_url"] = base_url

    return OllamaEmbeddings(model=model_name, **kwargs)


def _create_openai_embeddings(model_name: str, **kwargs) -> Embeddings:
    """Create OpenAI embeddings instance."""
    try:
        from langchain_openai import OpenAIEmbeddings
    except ImportError as e:
        raise ImportError(
            "langchain-openai package is required for OpenAI embeddings support. "
            "Install with: pip install langchain-openai"
        ) from e

    return OpenAIEmbeddings(model=model_name, **kwargs)


def _create_huggingface_embeddings(model_name: str, **kwargs) -> Embeddings:
    """Create local sentence-transformers embeddings (no API key, no rate limits)."""
    from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=model_name, **kwargs)


def _create_google_embeddings(model_name: str, **kwargs) -> Embeddings:
    """Create Google embeddings instance."""
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
    except ImportError as e:
        raise ImportError(
            "langchain-google-genai package is required for Google embeddings support. "
            "Install with: pip install langchain-google-genai"
        ) from e

    return GoogleGenerativeAIEmbeddings(model=model_name, **kwargs)


def get_llm_from_config(
    provider: str | None = None,
    model_name: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    **kwargs: Any,
) -> BaseLanguageModel:
    """Create LLM from environment variables or defaults.

    This function checks for environment variables and uses them
    as defaults if not provided in the arguments.

    Environment variables:
    - LLM_PROVIDER: Provider to use (ollama, openai, google)
    - LLM_MODEL: Model name to use
    - LLM_TEMPERATURE: Temperature for generation
    - LLM_MAX_TOKENS: Maximum tokens to generate

    Args:
        provider: LLM provider override.
        model_name: Model name override.
        temperature: Temperature override. If None, uses env var or default 0.0.
        max_tokens: Max tokens override.
        **kwargs: Additional provider-specific arguments.

    Returns:
        Configured LLM instance.
    """
    # Get defaults from environment if not provided
    provider = provider or os.getenv("LLM_PROVIDER", LLMProvider.OLLAMA)
    model_name = model_name or os.getenv("LLM_MODEL")

    # Convert temperature from env var if not explicitly provided
    # Explicit arguments take precedence over environment variables
    if temperature is None:
        if "LLM_TEMPERATURE" in os.environ:
            try:
                temperature = float(os.environ["LLM_TEMPERATURE"])
            except ValueError:
                temperature = 0.0  # Use default if env var is invalid
        else:
            temperature = 0.0  # Default temperature

    # Convert max_tokens from env var if needed
    if max_tokens is None and "LLM_MAX_TOKENS" in os.environ:
        try:
            max_tokens = int(os.environ["LLM_MAX_TOKENS"])
        except ValueError:
            pass  # Use None

    # Filter out retrieval-related parameters that shouldn't be passed to LLM
    # These are retriever configuration, not LLM configuration
    invalid_llm_kwargs = {
        "enable_hybrid_retrieval",
        "hybrid_weights",
        "hybrid_top_k",
        "enable_reranking",
        "rerank_model",
        "rerank_top_k",
        "enable_knowledge_graph",
        "retriever_top_k",
        "enable_hyde",  # This is handled separately in graph building
        "hyde_temperature",
        "hyde_max_tokens",
        "hyde_enable_caching",
        "hyde_use_smart_routing",
        "max_retrieval_attempts",
        "enable_query_decomposition",
    }
    filtered_kwargs = {k: v for k, v in kwargs.items() if k not in invalid_llm_kwargs}

    return create_llm(
        provider=provider,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        **filtered_kwargs,
    )


def get_embeddings_from_config(
    provider: str | None = None,
    model_name: str | None = None,
    **kwargs: Any,
) -> Embeddings:
    """Create embeddings from environment variables or defaults.

    Environment variables:
    - EMBEDDINGS_PROVIDER: Provider to use (ollama, openai, google)
    - EMBEDDINGS_MODEL: Model name to use

    Args:
        provider: Embeddings provider override.
        model_name: Model name override.
        **kwargs: Additional provider-specific arguments.

    Returns:
        Configured embeddings instance.
    """
    # Get defaults from environment if not provided
    # Default to OpenAI for embeddings (not LLM_PROVIDER) to ensure consistency
    provider = provider or os.getenv("EMBEDDINGS_PROVIDER", LLMProvider.OPENAI)
    # No hard-coded model here: when unset, create_embeddings() picks the provider default
    # (a fixed OpenAI model name would be wrong for Google/Ollama providers).
    model_name = model_name or os.getenv("EMBEDDINGS_MODEL")

    return create_embeddings(provider=provider, model_name=model_name, **kwargs)


def create_ragas_embeddings(
    provider: str | LLMProvider = LLMProvider.OPENAI,
    model_name: str | None = None,
) -> Any:
    """Create RAGAS-native embeddings for evaluation metrics.

    Uses native RAGAS embeddings for supported providers (OpenAI, Google)
    to avoid deprecation warnings. Falls back to LangchainEmbeddingsWrapper
    for unsupported providers.

    Args:
        provider: LLM provider to use.
        model_name: Model name. Uses provider defaults if not specified.

    Returns:
        RAGAS-compatible embeddings instance.

    Raises:
        ImportError: If required packages are not installed.
    """
    import logging
    import warnings

    logger = logging.getLogger(__name__)

    if isinstance(provider, str):
        provider = LLMProvider(provider.lower())

    if provider == LLMProvider.OPENAI:
        try:
            from openai import OpenAI
            from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings

            client = OpenAI()
            model = model_name or "text-embedding-3-small"
            return RagasOpenAIEmbeddings(client=client, model=model)
        except ImportError as e:
            logger.warning(f"Could not create native RAGAS OpenAI embeddings: {e}")
            # Fall through to LangchainEmbeddingsWrapper

    elif provider == LLMProvider.GOOGLE:
        try:
            import google.generativeai as genai
            from ragas.embeddings import GoogleEmbeddings as RagasGoogleEmbeddings

            # Configure the client
            genai.configure()
            model = model_name or "models/gemini-embedding-001"
            return RagasGoogleEmbeddings(client=genai, model=model)
        except ImportError as e:
            logger.warning(f"Could not create native RAGAS Google embeddings: {e}")
            # Fall through to LangchainEmbeddingsWrapper

    # Fallback for unsupported providers (Ollama) or when native creation fails
    # Suppress the deprecation warning since we're intentionally using the wrapper
    # as a fallback for providers without native RAGAS support
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*LangchainEmbeddingsWrapper is deprecated.*")
        from ragas.embeddings import LangchainEmbeddingsWrapper

        langchain_embeddings = create_embeddings(provider=provider, model_name=model_name)
        logger.info(
            f"Using LangchainEmbeddingsWrapper for {provider} embeddings "
            "(native RAGAS embeddings not available for this provider)"
        )
        return LangchainEmbeddingsWrapper(langchain_embeddings)


def wrap_langchain_embeddings_for_ragas(embeddings: Embeddings) -> Any:
    """Wrap existing LangChain embeddings for use with RAGAS.

    Attempts to detect the provider type and use native RAGAS embeddings
    when possible. Falls back to LangchainEmbeddingsWrapper.

    Args:
        embeddings: LangChain embeddings instance to wrap.

    Returns:
        RAGAS-compatible embeddings instance.
    """
    import logging
    import warnings

    logger = logging.getLogger(__name__)

    # Try to detect OpenAI embeddings and use native RAGAS wrapper
    embeddings_class_name = type(embeddings).__name__
    embeddings_module = type(embeddings).__module__

    if "openai" in embeddings_module.lower() or embeddings_class_name == "OpenAIEmbeddings":
        try:
            from openai import OpenAI
            from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings

            # Extract model name if available
            model = getattr(embeddings, "model", "text-embedding-3-small")
            client = OpenAI()
            return RagasOpenAIEmbeddings(client=client, model=model)
        except Exception as e:
            logger.debug(f"Could not create native RAGAS OpenAI embeddings: {e}")

    # Try to detect Google embeddings
    if "google" in embeddings_module.lower() or "GenerativeAI" in embeddings_class_name:
        try:
            import google.generativeai as genai
            from ragas.embeddings import GoogleEmbeddings as RagasGoogleEmbeddings

            model = getattr(embeddings, "model", "models/gemini-embedding-001")
            genai.configure()
            return RagasGoogleEmbeddings(client=genai, model=model)
        except Exception as e:
            logger.debug(f"Could not create native RAGAS Google embeddings: {e}")

    # Fallback to LangchainEmbeddingsWrapper with suppressed warning
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*LangchainEmbeddingsWrapper is deprecated.*")
        try:
            from ragas.embeddings import LangchainEmbeddingsWrapper

            wrapped = LangchainEmbeddingsWrapper(embeddings)
            # Verify the wrapped object has embed_query method
            if hasattr(wrapped, "embed_query") and callable(getattr(wrapped, "embed_query", None)):
                return wrapped
            else:
                logger.warning(
                    "LangchainEmbeddingsWrapper did not provide embed_query method. "
                    "This may cause RAGAS evaluation to fail."
                )
                return wrapped  # Return anyway, let RAGAS handle it
        except Exception as e:
            logger.error(f"Failed to wrap LangChain embeddings: {e}")
            # Return original embeddings - caller should handle None case
            raise ValueError(
                "Could not wrap LangChain embeddings for RAGAS compatibility. "
                "Consider using native RAGAS embeddings or passing None to use RAGAS defaults."
            ) from e
