"""Pytest configuration and fixtures for rag_agent tests."""

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import AIMessage


def pytest_configure(config):
    """Register custom markers and load test environment variables."""
    # Add src directory to Python path for imports
    # This allows tests to use 'from rag_agent.xxx' instead of 'from src.rag_agent.xxx'
    project_root = Path(__file__).parent.parent
    src_dir = project_root / "src"
    if src_dir.exists() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    # Load test environment variables from .env.test file
    # This allows tests to use local Ollama model without manual env var setup
    env_test_file = project_root / ".env.test"

    if env_test_file.exists():
        load_dotenv(env_test_file, override=False)
        # Only override if not already set (allows manual override)
        # load_dotenv with override=False means existing env vars take precedence

    # Register custom markers
    config.addinivalue_line("markers", "unit: Fast unit tests (< 1s each)")
    config.addinivalue_line("markers", "integration: Integration tests")
    config.addinivalue_line("markers", "slow: Slow tests (> 5s)")
    config.addinivalue_line("markers", "evaluation: Evaluation framework tests")


class ControlledLLM:
    """LLM that returns controlled responses for testing graph paths.

    This mock LLM allows tests to control exactly what responses are returned,
    enabling deterministic testing of graph execution paths.
    """

    def __init__(self, responses: list[Any]):
        """Initialize with a list of responses to return in order.

        Args:
            responses: List of responses (AIMessage, dict, or structured objects)
                      to return on successive calls.
        """
        self.responses = responses
        self.call_index = 0
        self.call_history: list[Any] = []

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        """Return the next response in sequence."""
        self.call_history.append({"messages": messages, "kwargs": kwargs})
        if self.call_index >= len(self.responses):
            # Return a default response if we run out
            return AIMessage(content="Default response")
        response = self.responses[self.call_index]
        self.call_index += 1
        return response

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> "ControlledLLM":
        """Return self for tool binding (tools don't affect controlled responses)."""
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "ControlledLLM":
        """Return self for structured output (responses are pre-structured)."""
        return self

    def reset(self) -> None:
        """Reset call index and history for reuse."""
        self.call_index = 0
        self.call_history = []


@pytest.fixture
def controlled_llm():
    """Factory fixture that creates a ControlledLLM with specified responses.

    Usage:
        def test_something(controlled_llm):
            llm = controlled_llm([AIMessage(content="response1"), ...])
    """

    def _factory(responses: list[Any]) -> ControlledLLM:
        return ControlledLLM(responses)

    return _factory


@pytest.fixture
def mock_retriever():
    """Returns a mock retriever that provides controlled documents.

    The retriever returns a default set of documents. Override invoke.return_value
    to customize the documents returned.
    """
    docs = [
        Document(
            page_content="This is test content about Python programming.",
            metadata={"chunk_id": "test_chunk_1", "source_path": "/docs/python.md"},
        ),
        Document(
            page_content="Additional information about testing frameworks.",
            metadata={"chunk_id": "test_chunk_2", "source_path": "/docs/testing.md"},
        ),
    ]
    retriever = MagicMock()
    retriever.invoke.return_value = docs
    return retriever


@pytest.fixture
def mock_retriever_tool(mock_retriever):
    """Returns a mock retriever tool that wraps the mock retriever.

    This creates a tool-like object that can be used with build_rag_graph.
    """
    from langchain_core.tools import tool

    @tool("retrieve")
    def retrieve_tool(query: str) -> str:
        """Search and return information from the knowledge base."""
        docs = mock_retriever.invoke(query)
        formatted = []
        for i, doc in enumerate(docs, 1):
            chunk_id = doc.metadata.get("chunk_id", f"chunk_{i}")
            source = doc.metadata.get("source_path", "unknown")
            formatted.append(
                f"Source {i} [chunk_id: {chunk_id}] [source: {source}]\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(formatted)

    return retrieve_tool


@pytest.fixture(autouse=True)
def cleanup_sys_modules():
    """Autouse fixture to clean up sys.modules mocks after each test."""
    import sys

    # Store original modules before test
    original_modules = {}

    # Capture original state of commonly mocked modules
    for module_name in ["lancedb", "tempfile"]:
        if module_name in sys.modules:
            original_modules[module_name] = sys.modules[module_name]

    yield

    # Cleanup: restore original modules or remove mocks
    for module_name in ["lancedb", "tempfile"]:
        if module_name in original_modules:
            # Restore original module
            sys.modules[module_name] = original_modules[module_name]
        elif module_name in sys.modules:
            # Check if it's a mock - if so, remove it
            module = sys.modules[module_name]
            # Only remove if it looks like a mock (has MagicMock attributes)
            if hasattr(module, "_mock_name") or (
                hasattr(module, "__class__") and "MagicMock" in str(module.__class__)
            ):
                del sys.modules[module_name]


@pytest.fixture
def temp_ui_index(tmp_path):
    """Create a temporary LanceDB index for UI integration tests.

    Returns the path to a temporary directory containing a LanceDB store
    with a 'documents' table populated with test documents.
    """
    import sys

    # Store original lancedb module if it exists
    original_lancedb = sys.modules.get("lancedb")

    try:
        from langchain_core.embeddings import FakeEmbeddings

        from rag_agent.document_loader import create_vector_store

        # Create temporary index directory
        store_path = tmp_path / "test_ui_index"
        store_path.mkdir()

        # Create test documents
        documents = [
            Document(
                page_content="Test content for UI integration tests",
                metadata={"source_path": "test1.txt", "chunk_id": "chunk1"},
            ),
            Document(
                page_content="Additional test content",
                metadata={"source_path": "test2.txt", "chunk_id": "chunk2"},
            ),
        ]

        # Create vector store
        create_vector_store(
            documents,
            embeddings=FakeEmbeddings(size=384),
            vectorstore_type="lancedb",
            vectorstore_path=str(store_path),
            table_name="documents",
            mode="overwrite",
        )

        return str(store_path)
    except Exception:
        # If there's an error creating the store, still return the path
        # so tests can proceed (they'll handle the missing store)
        store_path = tmp_path / "test_ui_index"
        store_path.mkdir(exist_ok=True)
        return str(store_path)
    finally:
        # Restore original lancedb module if it was replaced
        if original_lancedb is not None:
            sys.modules["lancedb"] = original_lancedb
        elif "lancedb" in sys.modules and original_lancedb is None:
            # Only remove if we added it and it wasn't there before
            pass  # Don't remove, let it stay


@pytest.fixture(autouse=True)
def _isolate_experiment_results(tmp_path_factory, monkeypatch):
    """Keep tests from writing experiment files into the real ./evaluation_results directory.

    ``ExperimentTracker`` defaults to ``./evaluation_results`` relative to the working directory,
    so every test run used to add ~20 files to the folder that holds real experiment results.
    Tests that pass an explicit ``results_dir`` are unaffected.
    """
    from rag_agent.evaluation.tracking import experiment_tracker

    original_init = experiment_tracker.ExperimentTracker.__init__
    default_dir = tmp_path_factory.mktemp("evaluation_results")

    def init(self, results_dir=None):
        original_init(self, results_dir or default_dir)

    monkeypatch.setattr(experiment_tracker.ExperimentTracker, "__init__", init)
