"""Unit tests for LanceDB vector store functionality."""

import importlib.util
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

from rag_agent.document_loader import create_vector_store

# Check if LanceDB is available
LANCEDB_AVAILABLE = importlib.util.find_spec("lancedb") is not None


@pytest.mark.unit
class TestLanceDBVectorStore:
    """Unit tests for LanceDB vector store creation."""

    def test_create_lancedb_requires_path(self):
        """Test that LanceDB requires vectorstore_path."""
        documents = [Document(page_content="Test document", metadata={"source": "test"})]

        with pytest.raises(ValueError, match="vectorstore_path is required"):
            create_vector_store(
                documents,
                vectorstore_type="lancedb",
                vectorstore_path=None,
            )

    def test_create_lancedb_import_error(self):
        """Test that ImportError is raised when LanceDB is not installed."""
        documents = [Document(page_content="Test document", metadata={"source": "test"})]

        with patch.dict("sys.modules", {"lancedb": None}):
            with pytest.raises(ImportError, match="LanceDB is required"):
                create_vector_store(
                    documents,
                    vectorstore_type="lancedb",
                    vectorstore_path="./test_db",
                )

    @pytest.mark.skipif(not LANCEDB_AVAILABLE, reason="LanceDB not installed")
    def test_create_lancedb_vectorstore(self, tmp_path):
        """Test creating a LanceDB vector store."""
        from langchain_community.vectorstores import LanceDB

        documents = [
            Document(page_content="Test document 1", metadata={"source": "test1"}),
            Document(page_content="Test document 2", metadata={"source": "test2"}),
        ]

        db_path = tmp_path / "test_lancedb"
        vectorstore = create_vector_store(
            documents,
            embeddings=FakeEmbeddings(size=384),
            vectorstore_type="lancedb",
            vectorstore_path=str(db_path),
            table_name="test_documents",
            mode="overwrite",
        )

        assert isinstance(vectorstore, LanceDB)
        assert db_path.exists()

    @pytest.mark.skipif(not LANCEDB_AVAILABLE, reason="LanceDB not installed")
    def test_lancedb_reuse_existing(self, tmp_path):
        """Test reusing existing LanceDB table."""
        from langchain_community.vectorstores import LanceDB

        documents = [Document(page_content="Test document", metadata={"source": "test"})]

        db_path = tmp_path / "test_lancedb"
        embeddings = FakeEmbeddings(size=384)

        # Create initial store
        vectorstore1 = create_vector_store(
            documents,
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(db_path),
            table_name="test_documents",
            mode="overwrite",
        )

        # Reuse existing store
        vectorstore2 = create_vector_store(
            documents,
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(db_path),
            table_name="test_documents",
            reuse_existing=True,
        )

        assert isinstance(vectorstore1, LanceDB)
        assert isinstance(vectorstore2, LanceDB)
        # Both should point to same table (LanceDB uses _table_name as private attribute)
        assert vectorstore1._table_name == vectorstore2._table_name

    @pytest.mark.skipif(not LANCEDB_AVAILABLE, reason="LanceDB not installed")
    def test_lancedb_append_mode(self, tmp_path):
        """Test LanceDB append mode."""
        from langchain_community.vectorstores import LanceDB

        documents1 = [Document(page_content="Document 1", metadata={"source": "test1"})]
        documents2 = [Document(page_content="Document 2", metadata={"source": "test2"})]

        db_path = tmp_path / "test_lancedb"
        embeddings = FakeEmbeddings(size=384)

        # Create initial store
        vectorstore1 = create_vector_store(
            documents1,
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(db_path),
            table_name="test_documents",
            mode="overwrite",
        )

        # Append to existing store
        vectorstore2 = create_vector_store(
            documents2,
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(db_path),
            table_name="test_documents",
            mode="append",
        )

        assert isinstance(vectorstore1, LanceDB)
        assert isinstance(vectorstore2, LanceDB)

    def test_backward_compatibility_in_memory(self):
        """Test that in-memory store still works (backward compatibility)."""
        from langchain_core.vectorstores import InMemoryVectorStore

        documents = [Document(page_content="Test document", metadata={"source": "test"})]

        vectorstore = create_vector_store(
            documents,
            embeddings=FakeEmbeddings(size=384),
        )

        assert isinstance(vectorstore, InMemoryVectorStore)

    def test_backward_compatibility_default_parameters(self):
        """Test that default parameters maintain backward compatibility."""
        from langchain_core.vectorstores import InMemoryVectorStore

        documents = [Document(page_content="Test document", metadata={"source": "test"})]

        # Should default to in-memory
        vectorstore = create_vector_store(
            documents,
            embeddings=FakeEmbeddings(size=384),
            vectorstore_type="in_memory",  # Explicit default
        )

        assert isinstance(vectorstore, InMemoryVectorStore)

    @pytest.mark.skipif(not LANCEDB_AVAILABLE, reason="LanceDB not installed")
    def test_lancedb_custom_table_name(self, tmp_path):
        """Test LanceDB with custom table name."""
        from langchain_community.vectorstores import LanceDB

        documents = [Document(page_content="Test document", metadata={"source": "test"})]

        db_path = tmp_path / "test_lancedb"
        vectorstore = create_vector_store(
            documents,
            embeddings=FakeEmbeddings(size=384),
            vectorstore_type="lancedb",
            vectorstore_path=str(db_path),
            table_name="custom_table",
            mode="overwrite",
        )

        assert isinstance(vectorstore, LanceDB)
        # LanceDB uses _table_name as private attribute
        assert vectorstore._table_name == "custom_table"


@pytest.mark.unit
class TestLanceDBReconstruction:
    """Tests for LanceDB reconstruction logic."""

    @pytest.mark.skipif(not LANCEDB_AVAILABLE, reason="LanceDB not installed")
    def test_reuse_existing_when_table_exists(self, tmp_path):
        """Test that reuse_existing=True reuses table when it exists."""
        from langchain_community.vectorstores import LanceDB

        documents = [Document(page_content="Test document", metadata={"source": "test"})]

        db_path = tmp_path / "test_lancedb"
        embeddings = FakeEmbeddings(size=384)

        # Create initial store
        create_vector_store(
            documents,
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(db_path),
            table_name="test_documents",
            mode="overwrite",
        )

        # Reuse existing (should not re-index)
        vectorstore = create_vector_store(
            documents,
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(db_path),
            table_name="test_documents",
            reuse_existing=True,
        )

        assert isinstance(vectorstore, LanceDB)

    @pytest.mark.skipif(not LANCEDB_AVAILABLE, reason="LanceDB not installed")
    def test_reuse_existing_when_table_not_exists(self, tmp_path):
        """Test that reuse_existing=True creates table when it doesn't exist."""
        from langchain_community.vectorstores import LanceDB

        documents = [Document(page_content="Test document", metadata={"source": "test"})]

        db_path = tmp_path / "test_lancedb"
        embeddings = FakeEmbeddings(size=384)

        # Try to reuse non-existent table (should create it)
        vectorstore = create_vector_store(
            documents,
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=str(db_path),
            table_name="new_table",
            reuse_existing=True,
        )

        assert isinstance(vectorstore, LanceDB)
