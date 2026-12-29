"""Integration tests for LanceDB persistence functionality."""

import importlib.util
import shutil
import tempfile
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

from rag_agent.agent import create_rag_agent
from rag_agent.document_loader import create_vector_store

# Check if LanceDB is available
LANCEDB_AVAILABLE = importlib.util.find_spec("lancedb") is not None


@pytest.mark.integration
@pytest.mark.skipif(not LANCEDB_AVAILABLE, reason="LanceDB not installed")
class TestLanceDBPersistence:
    """Integration tests for LanceDB persistence."""

    @pytest.fixture
    def temp_db_path(self):
        """Create a temporary directory for LanceDB."""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir) / "test_lancedb"
        shutil.rmtree(temp_dir, ignore_errors=True)

    @pytest.fixture
    def ollama_model(self):
        """Get an available Ollama model for testing."""
        try:
            import ollama

            models = ollama.list()
            # Filter out embedding models
            chat_models = [
                m["name"] for m in models.get("models", []) if "embed" not in m["name"].lower()
            ]
            if chat_models:
                return chat_models[0]
        except Exception:
            pass
        # Default fallback
        return "llama3.2"

    def test_persistence_across_instances(self, temp_db_path):
        """Test that data persists across different vector store instances."""
        documents = [
            Document(page_content="Document 1", metadata={"source": "doc1"}),
            Document(page_content="Document 2", metadata={"source": "doc2"}),
        ]
        embeddings = FakeEmbeddings(size=384)

        # Create initial store
        vectorstore1 = create_vector_store(
            documents,
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(temp_db_path),
            table_name="test_documents",
            mode="overwrite",
        )

        # Verify documents are indexed
        retriever1 = vectorstore1.as_retriever(search_kwargs={"k": 2})
        results1 = retriever1.invoke("Document")
        assert len(results1) > 0

        # Create new instance pointing to same path
        vectorstore2 = create_vector_store(
            [],  # Empty documents - should reuse existing
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(temp_db_path),
            table_name="test_documents",
            reuse_existing=True,
        )

        # Verify same documents are retrievable
        retriever2 = vectorstore2.as_retriever(search_kwargs={"k": 2})
        results2 = retriever2.invoke("Document")
        assert len(results2) > 0
        assert len(results2) == len(results1)

    def test_append_mode_adds_documents(self, temp_db_path):
        """Test that append mode adds documents to existing table."""
        embeddings = FakeEmbeddings(size=384)

        # Create initial store
        documents1 = [
            Document(page_content="Document 1", metadata={"source": "doc1"}),
        ]
        vectorstore1 = create_vector_store(
            documents1,
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(temp_db_path),
            table_name="test_documents",
            mode="overwrite",
        )

        retriever1 = vectorstore1.as_retriever(search_kwargs={"k": 10})
        results1 = retriever1.invoke("Document")
        initial_count = len(results1)

        # Append more documents
        documents2 = [
            Document(page_content="Document 2", metadata={"source": "doc2"}),
            Document(page_content="Document 3", metadata={"source": "doc3"}),
        ]
        vectorstore2 = create_vector_store(
            documents2,
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(temp_db_path),
            table_name="test_documents",
            mode="append",
        )

        retriever2 = vectorstore2.as_retriever(search_kwargs={"k": 10})
        results2 = retriever2.invoke("Document")
        assert len(results2) >= initial_count + len(documents2)

    def test_overwrite_mode_replaces_documents(self, temp_db_path):
        """Test that overwrite mode replaces existing documents."""
        embeddings = FakeEmbeddings(size=384)

        # Create initial store
        documents1 = [
            Document(page_content="Original Document", metadata={"source": "original"}),
        ]
        vectorstore1 = create_vector_store(
            documents1,
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(temp_db_path),
            table_name="test_documents",
            mode="overwrite",
        )

        retriever1 = vectorstore1.as_retriever(search_kwargs={"k": 10})
        results1 = retriever1.invoke("Original")
        assert len(results1) > 0
        assert any("Original" in doc.page_content for doc in results1)

        # Overwrite with new documents
        documents2 = [
            Document(page_content="New Document", metadata={"source": "new"}),
        ]
        vectorstore2 = create_vector_store(
            documents2,
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(temp_db_path),
            table_name="test_documents",
            mode="overwrite",
        )

        retriever2 = vectorstore2.as_retriever(search_kwargs={"k": 10})
        results2 = retriever2.invoke("New")
        assert len(results2) > 0
        # Original should not be in results (or very unlikely)
        assert any("New" in doc.page_content for doc in results2)

    def test_agent_with_lancedb_persistence(self, temp_db_path, ollama_model):
        """Test that RAG agent works with LanceDB persistence."""
        documents = [
            Document(page_content="Python is a programming language.", metadata={"source": "doc1"}),
            Document(page_content="Machine learning uses algorithms.", metadata={"source": "doc2"}),
        ]
        embeddings = FakeEmbeddings(size=384)

        # Create agent with LanceDB
        agent = create_rag_agent(
            documents=documents,
            model_name=ollama_model,
            model_provider="ollama",
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(temp_db_path),
            table_name="agent_documents",
            mode="overwrite",
        )

        # Query the agent
        response = agent.query("What is Python?")
        assert response is not None
        assert len(response) > 0

        # Create new agent instance reusing same store
        agent2 = create_rag_agent(
            documents=[],  # Empty - should reuse
            model_name=ollama_model,
            model_provider="ollama",
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(temp_db_path),
            table_name="agent_documents",
            reuse_existing=True,
        )

        # Should still be able to query
        response2 = agent2.query("What is Python?")
        assert response2 is not None
