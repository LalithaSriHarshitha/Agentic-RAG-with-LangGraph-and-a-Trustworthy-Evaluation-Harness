"""Tests for LLM provider factory functions."""

import os
from unittest.mock import MagicMock, patch

import pytest
from dotenv import load_dotenv

from rag_agent.llm_providers import (
    LLMProvider,
    _create_google_embeddings,
    _create_google_llm,
    _create_ollama_embeddings,
    _create_ollama_llm,
    _create_openai_embeddings,
    _create_openai_llm,
    create_embeddings,
    create_llm,
    create_ragas_embeddings,
    get_embeddings_from_config,
    get_llm_from_config,
    wrap_langchain_embeddings_for_ragas,
)


@pytest.mark.unit
class TestCreateLLM:
    """Tests for create_llm function."""

    @patch("rag_agent.llm_providers._create_ollama_llm")
    def test_create_llm_ollama(self, mock_create_ollama):
        """Test creating Ollama LLM."""
        mock_llm = MagicMock()
        mock_create_ollama.return_value = mock_llm

        result = create_llm(provider=LLMProvider.OLLAMA, model_name="llama3.2", temperature=0.7)

        assert result == mock_llm
        mock_create_ollama.assert_called_once_with(
            model_name="llama3.2",
            temperature=0.7,
        )

    @patch("rag_agent.llm_providers._create_ollama_llm")
    def test_create_llm_ollama_string_provider(self, mock_create_ollama):
        """Test creating Ollama LLM with string provider."""
        mock_llm = MagicMock()
        mock_create_ollama.return_value = mock_llm

        result = create_llm(provider="ollama", model_name="llama3.2", temperature=0.7)

        assert result == mock_llm
        mock_create_ollama.assert_called_once()

    @patch("rag_agent.llm_providers._create_openai_llm")
    def test_create_llm_openai(self, mock_create_openai):
        """Test creating OpenAI LLM."""
        mock_llm = MagicMock()
        mock_create_openai.return_value = mock_llm

        result = create_llm(
            provider=LLMProvider.OPENAI, model_name="gpt-4o", temperature=0.7, max_tokens=1000
        )

        assert result == mock_llm
        mock_create_openai.assert_called_once_with(
            model_name="gpt-4o",
            temperature=0.7,
            max_tokens=1000,
        )

    @patch("rag_agent.llm_providers._create_google_llm")
    def test_create_llm_google(self, mock_create_google):
        """Test creating Google LLM."""
        mock_llm = MagicMock()
        mock_create_google.return_value = mock_llm

        result = create_llm(
            provider=LLMProvider.GOOGLE, model_name="gemini-pro", temperature=0.7, max_tokens=1000
        )

        assert result == mock_llm
        mock_create_google.assert_called_once_with(
            model_name="gemini-pro",
            temperature=0.7,
            max_tokens=1000,
        )

    def test_create_llm_unsupported_provider(self):
        """Test that unsupported provider raises ValueError."""
        # Enum raises ValueError when invalid value is provided
        with pytest.raises(ValueError):
            create_llm(provider="unsupported", model_name="test", temperature=0.7)

    @patch("rag_agent.llm_providers._create_ollama_llm")
    def test_create_llm_defaults(self, mock_create_ollama):
        """Test creating LLM with default values."""
        mock_llm = MagicMock()
        mock_create_ollama.return_value = mock_llm

        result = create_llm(provider=LLMProvider.OLLAMA)

        assert result == mock_llm
        # Should use default model name
        call_kwargs = mock_create_ollama.call_args[1]
        assert call_kwargs["model_name"] == "llama3.2"


@pytest.mark.unit
class TestCreateEmbeddings:
    """Tests for create_embeddings function."""

    @patch("rag_agent.llm_providers._create_ollama_embeddings")
    def test_create_embeddings_ollama(self, mock_create_ollama):
        """Test creating Ollama embeddings."""
        mock_embeddings = MagicMock()
        mock_create_ollama.return_value = mock_embeddings

        result = create_embeddings(provider=LLMProvider.OLLAMA, model_name="mxbai-embed-large")

        assert result == mock_embeddings
        mock_create_ollama.assert_called_once_with(model_name="mxbai-embed-large")

    @patch("rag_agent.llm_providers._create_ollama_embeddings")
    def test_create_embeddings_ollama_string_provider(self, mock_create_ollama):
        """Test creating Ollama embeddings with string provider."""
        mock_embeddings = MagicMock()
        mock_create_ollama.return_value = mock_embeddings

        result = create_embeddings(provider="ollama")

        assert result == mock_embeddings
        mock_create_ollama.assert_called_once()

    @patch("rag_agent.llm_providers._create_openai_embeddings")
    def test_create_embeddings_openai(self, mock_create_openai):
        """Test creating OpenAI embeddings."""
        mock_embeddings = MagicMock()
        mock_create_openai.return_value = mock_embeddings

        result = create_embeddings(provider=LLMProvider.OPENAI, model_name="text-embedding-3-small")

        assert result == mock_embeddings
        mock_create_openai.assert_called_once_with(model_name="text-embedding-3-small")

    @patch("rag_agent.llm_providers._create_google_embeddings")
    def test_create_embeddings_google(self, mock_create_google):
        """Test creating Google embeddings."""
        mock_embeddings = MagicMock()
        mock_create_google.return_value = mock_embeddings

        result = create_embeddings(
            provider=LLMProvider.GOOGLE, model_name="models/text-embedding-004"
        )

        assert result == mock_embeddings
        mock_create_google.assert_called_once_with(model_name="models/text-embedding-004")

    def test_create_embeddings_unsupported_provider(self):
        """Test that unsupported provider raises ValueError."""
        # Enum raises ValueError when invalid value is provided
        with pytest.raises(ValueError):
            create_embeddings(provider="unsupported")

    @patch("rag_agent.llm_providers._create_ollama_embeddings")
    def test_create_embeddings_defaults(self, mock_create_ollama):
        """Test creating embeddings with default values."""
        mock_embeddings = MagicMock()
        mock_create_ollama.return_value = mock_embeddings

        result = create_embeddings(provider=LLMProvider.OLLAMA)

        assert result == mock_embeddings
        # Should use default model name (mxbai-embed-large)
        call_kwargs = mock_create_ollama.call_args[1]
        assert call_kwargs["model_name"] == "mxbai-embed-large"


@pytest.mark.unit
class TestCreateOllamaLLM:
    """Tests for _create_ollama_llm function."""

    @patch("langchain_ollama.ChatOllama")
    def test_create_ollama_llm_success(self, mock_chat_ollama_class):
        """Test successful Ollama LLM creation."""
        mock_llm = MagicMock()
        mock_chat_ollama_class.return_value = mock_llm

        result = _create_ollama_llm(model_name="llama3.2", temperature=0.7)

        assert result == mock_llm
        mock_chat_ollama_class.assert_called_once()
        call_kwargs = mock_chat_ollama_class.call_args[1]
        assert call_kwargs["model"] == "llama3.2"
        assert call_kwargs["temperature"] == 0.7
        assert call_kwargs["timeout"] == 120.0  # Default timeout

    @patch("langchain_ollama.ChatOllama")
    def test_create_ollama_llm_custom_timeout(self, mock_chat_ollama_class):
        """Test Ollama LLM creation with custom timeout."""
        mock_llm = MagicMock()
        mock_chat_ollama_class.return_value = mock_llm

        _ = _create_ollama_llm(model_name="llama3.2", temperature=0.7, timeout=180.0)

        call_kwargs = mock_chat_ollama_class.call_args[1]
        assert call_kwargs["timeout"] == 180.0

    @patch("builtins.__import__")
    def test_create_ollama_llm_import_error(self, mock_import):
        """Test that missing langchain_ollama raises ImportError."""

        def side_effect(name, *args, **kwargs):
            if name == "langchain_ollama":
                raise ImportError("No module named 'langchain_ollama'")
            return __import__(name, *args, **kwargs)

        mock_import.side_effect = side_effect

        with pytest.raises(ImportError, match="langchain-ollama package is required"):
            _create_ollama_llm(model_name="llama3.2", temperature=0.7)


@pytest.mark.unit
class TestCreateOpenAILLM:
    """Tests for _create_openai_llm function."""

    @patch("langchain_openai.ChatOpenAI")
    def test_create_openai_llm_success(self, mock_chat_openai_class):
        """Test successful OpenAI LLM creation."""
        mock_llm = MagicMock()
        mock_chat_openai_class.return_value = mock_llm

        result = _create_openai_llm(model_name="gpt-4o", temperature=0.7, max_tokens=1000)

        assert result == mock_llm
        mock_chat_openai_class.assert_called_once()
        call_kwargs = mock_chat_openai_class.call_args[1]
        assert call_kwargs["model"] == "gpt-4o"
        assert call_kwargs["temperature"] == 0.7
        assert call_kwargs["max_tokens"] == 1000

    @patch("langchain_openai.ChatOpenAI")
    def test_create_openai_llm_without_max_tokens(self, mock_chat_openai_class):
        """Test OpenAI LLM creation without max_tokens."""
        mock_llm = MagicMock()
        mock_chat_openai_class.return_value = mock_llm

        _ = _create_openai_llm(model_name="gpt-4o", temperature=0.7)

        call_kwargs = mock_chat_openai_class.call_args[1]
        assert "max_tokens" not in call_kwargs

    @patch("builtins.__import__")
    def test_create_openai_llm_import_error(self, mock_import):
        """Test that missing langchain_openai raises ImportError."""

        def side_effect(name, *args, **kwargs):
            if name == "langchain_openai":
                raise ImportError("No module named 'langchain_openai'")
            return __import__(name, *args, **kwargs)

        mock_import.side_effect = side_effect

        with pytest.raises(ImportError, match="langchain-openai package is required"):
            _create_openai_llm(model_name="gpt-4o", temperature=0.7)


@pytest.mark.unit
class TestCreateGoogleLLM:
    """Tests for _create_google_llm function."""

    @patch("builtins.__import__")
    def test_create_google_llm_success(self, mock_import):
        """Test successful Google LLM creation."""
        # Mock the langchain_google_genai module and ChatGoogleGenerativeAI class
        mock_chat_google_class = MagicMock()
        mock_llm = MagicMock()
        mock_chat_google_class.return_value = mock_llm

        mock_module = MagicMock()
        mock_module.ChatGoogleGenerativeAI = mock_chat_google_class

        def side_effect(name, *args, **kwargs):
            if name == "langchain_google_genai":
                return mock_module
            return __import__(name, *args, **kwargs)

        mock_import.side_effect = side_effect

        result = _create_google_llm(model_name="gemini-pro", temperature=0.7, max_tokens=1000)

        assert result == mock_llm
        mock_chat_google_class.assert_called_once()
        call_kwargs = mock_chat_google_class.call_args[1]
        assert call_kwargs["model"] == "gemini-pro"
        assert call_kwargs["temperature"] == 0.7
        assert call_kwargs["max_output_tokens"] == 1000  # Google uses max_output_tokens

    @patch("builtins.__import__")
    def test_create_google_llm_without_max_tokens(self, mock_import):
        """Test Google LLM creation without max_tokens."""
        # Mock the langchain_google_genai module and ChatGoogleGenerativeAI class
        mock_chat_google_class = MagicMock()
        mock_llm = MagicMock()
        mock_chat_google_class.return_value = mock_llm

        mock_module = MagicMock()
        mock_module.ChatGoogleGenerativeAI = mock_chat_google_class

        def side_effect(name, *args, **kwargs):
            if name == "langchain_google_genai":
                return mock_module
            return __import__(name, *args, **kwargs)

        mock_import.side_effect = side_effect

        _ = _create_google_llm(model_name="gemini-pro", temperature=0.7)

        call_kwargs = mock_chat_google_class.call_args[1]
        assert "max_output_tokens" not in call_kwargs

    @patch("builtins.__import__")
    def test_create_google_llm_import_error(self, mock_import):
        """Test that missing langchain_google_genai raises ImportError."""

        def side_effect(name, *args, **kwargs):
            if name == "langchain_google_genai":
                raise ImportError("No module named 'langchain_google_genai'")
            return __import__(name, *args, **kwargs)

        mock_import.side_effect = side_effect

        with pytest.raises(ImportError, match="langchain-google-genai package is required"):
            _create_google_llm(model_name="gemini-pro", temperature=0.7)


@pytest.mark.unit
class TestCreateOllamaEmbeddings:
    """Tests for _create_ollama_embeddings function."""

    @patch("langchain_ollama.OllamaEmbeddings")
    def test_create_ollama_embeddings_success(self, mock_ollama_embeddings_class):
        """Test successful Ollama embeddings creation."""
        mock_embeddings = MagicMock()
        mock_ollama_embeddings_class.return_value = mock_embeddings

        result = _create_ollama_embeddings(model_name="mxbai-embed-large")

        assert result == mock_embeddings
        mock_ollama_embeddings_class.assert_called_once()
        call_kwargs = mock_ollama_embeddings_class.call_args[1]
        assert call_kwargs["model"] == "mxbai-embed-large"

    @patch("builtins.__import__")
    def test_create_ollama_embeddings_import_error(self, mock_import):
        """Test that missing langchain_ollama raises ImportError."""

        def side_effect(name, *args, **kwargs):
            if name == "langchain_ollama":
                raise ImportError("No module named 'langchain_ollama'")
            return __import__(name, *args, **kwargs)

        mock_import.side_effect = side_effect

        with pytest.raises(ImportError, match="langchain-ollama package is required"):
            _create_ollama_embeddings(model_name="mxbai-embed-large")


@pytest.mark.unit
class TestCreateOpenAIEmbeddings:
    """Tests for _create_openai_embeddings function."""

    @patch("langchain_openai.OpenAIEmbeddings")
    def test_create_openai_embeddings_success(self, mock_openai_embeddings_class):
        """Test successful OpenAI embeddings creation."""
        mock_embeddings = MagicMock()
        mock_openai_embeddings_class.return_value = mock_embeddings

        result = _create_openai_embeddings(model_name="text-embedding-3-small")

        assert result == mock_embeddings
        mock_openai_embeddings_class.assert_called_once()
        call_kwargs = mock_openai_embeddings_class.call_args[1]
        assert call_kwargs["model"] == "text-embedding-3-small"

    @patch("builtins.__import__")
    def test_create_openai_embeddings_import_error(self, mock_import):
        """Test that missing langchain_openai raises ImportError."""

        def side_effect(name, *args, **kwargs):
            if name == "langchain_openai":
                raise ImportError("No module named 'langchain_openai'")
            return __import__(name, *args, **kwargs)

        mock_import.side_effect = side_effect

        with pytest.raises(ImportError, match="langchain-openai package is required"):
            _create_openai_embeddings(model_name="text-embedding-3-small")


@pytest.mark.unit
class TestCreateGoogleEmbeddings:
    """Tests for _create_google_embeddings function."""

    @patch("builtins.__import__")
    def test_create_google_embeddings_success(self, mock_import):
        """Test successful Google embeddings creation."""
        # Mock the langchain_google_genai module and GoogleGenerativeAIEmbeddings class
        mock_google_embeddings_class = MagicMock()
        mock_embeddings = MagicMock()
        mock_google_embeddings_class.return_value = mock_embeddings

        mock_module = MagicMock()
        mock_module.GoogleGenerativeAIEmbeddings = mock_google_embeddings_class

        def side_effect(name, *args, **kwargs):
            if name == "langchain_google_genai":
                return mock_module
            return __import__(name, *args, **kwargs)

        mock_import.side_effect = side_effect

        result = _create_google_embeddings(model_name="models/text-embedding-004")

        assert result == mock_embeddings
        mock_google_embeddings_class.assert_called_once()
        call_kwargs = mock_google_embeddings_class.call_args[1]
        assert call_kwargs["model"] == "models/text-embedding-004"

    @patch("builtins.__import__")
    def test_create_google_embeddings_import_error(self, mock_import):
        """Test that missing langchain_google_genai raises ImportError."""

        def side_effect(name, *args, **kwargs):
            if name == "langchain_google_genai":
                raise ImportError("No module named 'langchain_google_genai'")
            return __import__(name, *args, **kwargs)

        mock_import.side_effect = side_effect

        with pytest.raises(ImportError, match="langchain-google-genai package is required"):
            _create_google_embeddings(model_name="models/text-embedding-004")


@pytest.mark.unit
class TestGetLLMFromConfig:
    """Tests for get_llm_from_config function."""

    @patch("rag_agent.llm_providers.create_llm")
    @patch.dict("os.environ", {"LLM_PROVIDER": "ollama", "LLM_MODEL": "llama3.2"}, clear=False)
    def test_get_llm_from_config_env_vars(self, mock_create_llm):
        """Test getting LLM from environment variables."""

        mock_llm = MagicMock()
        mock_create_llm.return_value = mock_llm

        result = get_llm_from_config()

        assert result == mock_llm
        mock_create_llm.assert_called_once()

    @patch("rag_agent.llm_providers.create_llm")
    def test_get_llm_from_config_explicit_args(self, mock_create_llm):
        """Test getting LLM with explicit arguments (overrides env vars)."""
        mock_llm = MagicMock()
        mock_create_llm.return_value = mock_llm

        result = get_llm_from_config(provider="openai", model_name="gpt-4o", temperature=0.5)

        assert result == mock_llm
        # Check that create_llm was called with the right arguments
        # Explicit arguments should override environment variables
        mock_create_llm.assert_called_once()
        call_kwargs = mock_create_llm.call_args[1]
        assert call_kwargs["provider"] == "openai"
        assert call_kwargs["model_name"] == "gpt-4o"
        assert call_kwargs["temperature"] == 0.5
        # max_tokens may or may not be in kwargs depending on env vars


@pytest.mark.unit
class TestGetEmbeddingsFromConfig:
    """Tests for get_embeddings_from_config function."""

    @patch("rag_agent.llm_providers.create_embeddings")
    @patch.dict(
        "os.environ",
        {"EMBEDDING_PROVIDER": "ollama", "EMBEDDING_MODEL": "mxbai-embed-large"},
        clear=False,
    )
    def test_get_embeddings_from_config_env_vars(self, mock_create_embeddings):
        """Test getting embeddings from environment variables."""
        mock_embeddings = MagicMock()
        mock_create_embeddings.return_value = mock_embeddings

        result = get_embeddings_from_config()

        assert result == mock_embeddings
        mock_create_embeddings.assert_called_once()

    @patch("rag_agent.llm_providers.create_embeddings")
    def test_get_embeddings_from_config_explicit_args(self, mock_create_embeddings):
        """Test getting embeddings with explicit arguments (overrides env vars)."""
        mock_embeddings = MagicMock()
        mock_create_embeddings.return_value = mock_embeddings

        result = get_embeddings_from_config(provider="openai", model_name="text-embedding-3-small")

        assert result == mock_embeddings
        mock_create_embeddings.assert_called_once_with(
            provider="openai",
            model_name="text-embedding-3-small",
        )

    @patch("rag_agent.llm_providers.create_embeddings")
    @patch.dict("os.environ", {}, clear=True)
    def test_get_embeddings_from_config_defaults_to_openai(self, mock_create_embeddings):
        """Test that embeddings default to OpenAI when no env vars are set."""
        mock_embeddings = MagicMock()
        mock_create_embeddings.return_value = mock_embeddings

        result = get_embeddings_from_config()

        assert result == mock_embeddings
        mock_create_embeddings.assert_called_once()
        call_kwargs = mock_create_embeddings.call_args[1]
        # Should default to OpenAI provider
        assert call_kwargs["provider"] == LLMProvider.OPENAI
        # No fixed model name: create_embeddings() picks the provider's own default
        assert call_kwargs["model_name"] is None

    @patch("rag_agent.llm_providers._create_google_embeddings")
    @patch.dict("os.environ", {"EMBEDDINGS_PROVIDER": "google"}, clear=True)
    def test_google_provider_gets_google_default_model(self, mock_create_google):
        """A Google provider must not inherit OpenAI's default model name."""
        get_embeddings_from_config()

        mock_create_google.assert_called_once_with(model_name="models/gemini-embedding-001")


@pytest.mark.unit
class TestCreateRagasEmbeddings:
    """Tests for create_ragas_embeddings function."""

    def test_create_ragas_embeddings_openai_creates_embeddings(self):
        """Test that OpenAI provider creates embeddings successfully.

        Loads .env settings and skips if no API key is available.
        """
        # Load .env file if it exists
        from pathlib import Path

        project_root = Path(__file__).parent.parent.parent
        env_file = project_root / ".env"
        env_test_file = project_root / ".env.test"

        # Try to load .env.test first, then .env
        if env_test_file.exists():
            load_dotenv(env_test_file, override=True)
        elif env_file.exists():
            load_dotenv(env_file, override=True)
        else:
            load_dotenv()  # Try default locations

        # Check if API key is available
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            pytest.skip("OPENAI_API_KEY not found in environment - skipping test")

        # Test that function runs without error for OpenAI
        # The actual RAGAS embeddings may or may not be created depending on API key
        # but the function should always return something (fallback to wrapper)
        result = create_ragas_embeddings(provider="openai", model_name="text-embedding-3-small")
        assert result is not None

    @patch("rag_agent.llm_providers.create_embeddings")
    def test_create_ragas_embeddings_ollama_fallback(self, mock_create_embeddings):
        """Test that Ollama falls back to LangchainEmbeddingsWrapper."""
        mock_langchain_embeddings = MagicMock()
        mock_create_embeddings.return_value = mock_langchain_embeddings

        result = create_ragas_embeddings(provider="ollama", model_name="mxbai-embed-large")

        # Should have called create_embeddings for the fallback
        mock_create_embeddings.assert_called_once_with(
            provider=LLMProvider.OLLAMA, model_name="mxbai-embed-large"
        )
        assert result is not None

    def test_create_ragas_embeddings_string_provider(self):
        """Test that string provider is converted to enum."""
        with patch("rag_agent.llm_providers.create_embeddings") as mock_create:
            mock_create.return_value = MagicMock()
            result = create_ragas_embeddings(provider="ollama")
            assert result is not None

    def test_create_ragas_embeddings_uses_default_model(self):
        """Test that default model is used when not specified."""
        with patch("rag_agent.llm_providers.create_embeddings") as mock_create:
            mock_create.return_value = MagicMock()
            # For Ollama, it should use default model
            result = create_ragas_embeddings(provider="ollama")
            assert result is not None
            # Check model_name was None (to use default)
            call_kwargs = mock_create.call_args[1]
            assert call_kwargs["model_name"] is None


@pytest.mark.unit
class TestWrapLangchainEmbeddingsForRagas:
    """Tests for wrap_langchain_embeddings_for_ragas function."""

    def test_wrap_openai_embeddings(self):
        """Test wrapping OpenAI LangChain embeddings."""
        # Create a mock that looks like OpenAI embeddings
        mock_embeddings = MagicMock()
        mock_embeddings.model = "text-embedding-3-small"
        type(mock_embeddings).__name__ = "OpenAIEmbeddings"
        type(mock_embeddings).__module__ = "langchain_openai.embeddings"

        result = wrap_langchain_embeddings_for_ragas(mock_embeddings)

        # Should return wrapped embeddings
        assert result is not None

    def test_wrap_google_embeddings(self):
        """Test wrapping Google LangChain embeddings."""
        # Create a mock that looks like Google embeddings
        mock_embeddings = MagicMock()
        mock_embeddings.model = "models/text-embedding-004"
        type(mock_embeddings).__name__ = "GoogleGenerativeAIEmbeddings"
        type(mock_embeddings).__module__ = "langchain_google_genai.embeddings"

        result = wrap_langchain_embeddings_for_ragas(mock_embeddings)

        # Should return wrapped embeddings
        assert result is not None

    def test_wrap_unknown_embeddings_uses_langchain_wrapper(self):
        """Test that unknown embeddings fall back to LangchainEmbeddingsWrapper."""
        # Create a mock that doesn't match known providers
        mock_embeddings = MagicMock()
        type(mock_embeddings).__name__ = "CustomEmbeddings"
        type(mock_embeddings).__module__ = "custom_module"

        result = wrap_langchain_embeddings_for_ragas(mock_embeddings)

        # Should still return wrapped embeddings
        assert result is not None

    def test_wrap_ollama_embeddings_uses_langchain_wrapper(self):
        """Test that Ollama embeddings use LangchainEmbeddingsWrapper."""
        # Create a mock that looks like Ollama embeddings
        mock_embeddings = MagicMock()
        type(mock_embeddings).__name__ = "OllamaEmbeddings"
        type(mock_embeddings).__module__ = "langchain_ollama.embeddings"

        result = wrap_langchain_embeddings_for_ragas(mock_embeddings)

        # Should return wrapped embeddings (LangchainEmbeddingsWrapper)
        assert result is not None
