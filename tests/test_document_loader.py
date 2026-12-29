"""Tests for the document loader module."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.rag_agent.document_loader import (
    create_retriever_from_urls,
    load_documents_from_urls,
    split_documents,
)


class TestSplitDocuments:
    """Tests for split_documents function."""

    @pytest.mark.unit
    def test_split_documents_basic(self):
        """Test basic document splitting."""
        docs = [
            Document(
                page_content="This is a test document with some content. " * 20,
                metadata={"source": "test"},
            )
        ]

        result = split_documents(docs, chunk_size=50, chunk_overlap=10)

        assert len(result) > 1
        assert all(isinstance(doc, Document) for doc in result)

    @pytest.mark.unit
    def test_split_documents_preserves_metadata(self):
        """Test that splitting preserves document metadata."""
        docs = [
            Document(
                page_content="Content " * 100,
                metadata={"source": "test_source", "title": "Test Title"},
            )
        ]

        result = split_documents(docs, chunk_size=50, chunk_overlap=10)

        for doc in result:
            assert doc.metadata.get("source") == "test_source"
            assert doc.metadata.get("title") == "Test Title"

    @pytest.mark.unit
    def test_split_documents_empty_list(self):
        """Test splitting an empty document list."""
        result = split_documents([], chunk_size=100, chunk_overlap=50)

        assert result == []

    @pytest.mark.unit
    def test_split_documents_small_document(self):
        """Test that small documents may not be split."""
        docs = [Document(page_content="Short text.", metadata={"source": "test"})]

        result = split_documents(docs, chunk_size=100, chunk_overlap=50)

        # Small documents may or may not be split depending on splitter behavior
        assert len(result) >= 1
        assert all(isinstance(doc, Document) for doc in result)


class TestLoadDocumentsFromUrls:
    """Tests for load_documents_from_urls function."""

    @pytest.mark.unit
    @patch("src.rag_agent.document_loader.WebBaseLoader")
    def test_load_documents_from_urls(self, mock_loader_class):
        """Test loading documents from URLs."""
        # Setup mock
        mock_doc = Document(
            page_content="Test content from URL",
            metadata={"source": "http://test.com"},
        )
        mock_loader = MagicMock()
        mock_loader.load.return_value = [mock_doc]
        mock_loader_class.return_value = mock_loader

        urls = ["http://test.com/page1", "http://test.com/page2"]
        result = load_documents_from_urls(urls)

        assert len(result) == 2
        assert all(isinstance(doc, Document) for doc in result)
        assert mock_loader_class.call_count == 2

    @pytest.mark.unit
    @patch("src.rag_agent.document_loader.WebBaseLoader")
    def test_load_documents_empty_urls(self, mock_loader_class):
        """Test loading with empty URL list."""
        result = load_documents_from_urls([])

        assert result == []
        mock_loader_class.assert_not_called()


class TestCreateRetrieverFromUrls:
    """Tests for create_retriever_from_urls function."""

    @pytest.mark.unit
    @patch("src.rag_agent.document_loader.split_documents")
    @patch("src.rag_agent.document_loader.load_documents_from_urls")
    @patch("src.rag_agent.document_loader.create_vector_store")
    def test_create_retriever_basic(self, mock_create_vector_store, mock_load_docs, mock_split):
        """Test creating a basic dense retriever."""
        from unittest.mock import MagicMock

        # Setup mocks
        mock_docs = [Document(page_content="Test content", metadata={"source": "test"})]
        mock_load_docs.return_value = mock_docs
        mock_split_docs = [Document(page_content="Split content", metadata={"source": "test"})]
        mock_split.return_value = mock_split_docs

        mock_vectorstore = MagicMock()
        mock_retriever = MagicMock()
        mock_vectorstore.as_retriever.return_value = mock_retriever
        mock_create_vector_store.return_value = mock_vectorstore

        mock_embeddings = MagicMock()

        result = create_retriever_from_urls(
            urls=["http://test.com"],
            embeddings=mock_embeddings,
            enable_hybrid=False,
        )

        assert result == mock_retriever
        mock_create_vector_store.assert_called_once()
        mock_vectorstore.as_retriever.assert_called_once()

    @pytest.mark.unit
    @patch("src.rag_agent.document_loader.split_documents")
    @patch("src.rag_agent.document_loader.load_documents_from_urls")
    @patch("src.rag_agent.document_loader.create_vector_store")
    @patch("rag_agent.retrieval.hybrid_retriever.create_hybrid_retriever")
    def test_create_retriever_hybrid(
        self, mock_create_hybrid, mock_create_vector_store, mock_load_docs, mock_split
    ):
        """Test creating a hybrid retriever."""
        from unittest.mock import MagicMock

        # Setup mocks
        mock_docs = [Document(page_content="Test content", metadata={"source": "test"})]
        mock_load_docs.return_value = mock_docs
        mock_split_docs = [Document(page_content="Split content", metadata={"source": "test"})]
        mock_split.return_value = mock_split_docs

        mock_vectorstore = MagicMock()
        mock_dense_retriever = MagicMock()
        mock_vectorstore.as_retriever.return_value = mock_dense_retriever
        mock_create_vector_store.return_value = mock_vectorstore

        mock_hybrid_retriever = MagicMock()
        mock_create_hybrid.return_value = mock_hybrid_retriever

        mock_embeddings = MagicMock()

        result = create_retriever_from_urls(
            urls=["http://test.com"],
            embeddings=mock_embeddings,
            enable_hybrid=True,
            hybrid_top_k=20,
            hybrid_weights={"dense": 0.7, "bm25": 0.3},
        )

        assert result == mock_hybrid_retriever
        mock_create_hybrid.assert_called_once()
        # Verify hybrid retriever was called with correct arguments
        call_kwargs = mock_create_hybrid.call_args[1]
        assert call_kwargs["dense_retriever"] == mock_dense_retriever
        assert call_kwargs["top_k"] == 20
        assert call_kwargs["weights"] == {"dense": 0.7, "bm25": 0.3}

    @pytest.mark.unit
    @patch("src.rag_agent.document_loader.split_documents")
    @patch("src.rag_agent.document_loader.load_documents_from_urls")
    @patch("src.rag_agent.document_loader.create_vector_store")
    @patch("rag_agent.retrieval.hybrid_retriever.create_hybrid_retriever")
    @patch("rag_agent.retrieval.reranker.CrossEncoderReranker")
    def test_create_retriever_with_reranking(
        self,
        mock_reranker_class,
        mock_create_hybrid,
        mock_create_vector_store,
        mock_load_docs,
        mock_split,
    ):
        """Test creating a hybrid retriever with reranking enabled."""
        from unittest.mock import MagicMock

        # Setup mocks
        mock_docs = [Document(page_content="Test content", metadata={"source": "test"})]
        mock_load_docs.return_value = mock_docs
        mock_split_docs = [Document(page_content="Split content", metadata={"source": "test"})]
        mock_split.return_value = mock_split_docs

        mock_vectorstore = MagicMock()
        mock_dense_retriever = MagicMock()
        mock_vectorstore.as_retriever.return_value = mock_dense_retriever
        mock_create_vector_store.return_value = mock_vectorstore

        mock_reranker = MagicMock()
        mock_reranker_class.return_value = mock_reranker

        mock_hybrid_retriever = MagicMock()
        mock_create_hybrid.return_value = mock_hybrid_retriever

        mock_embeddings = MagicMock()

        result = create_retriever_from_urls(
            urls=["http://test.com"],
            embeddings=mock_embeddings,
            enable_hybrid=True,
            enable_reranking=True,
            rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
            rerank_top_k=10,
        )

        assert result == mock_hybrid_retriever
        mock_reranker_class.assert_called_once_with(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        # Verify reranker was passed to hybrid retriever
        call_kwargs = mock_create_hybrid.call_args[1]
        assert call_kwargs["reranker"] == mock_reranker
        assert call_kwargs["rerank_top_k"] == 10

    @pytest.mark.unit
    @patch("src.rag_agent.document_loader.split_documents")
    @patch("src.rag_agent.document_loader.load_documents_from_urls")
    @patch("src.rag_agent.document_loader.create_vector_store")
    @patch("rag_agent.retrieval.hybrid_retriever.create_hybrid_retriever")
    @patch("rag_agent.retrieval.domain_agnostic_kg.EnhancedKnowledgeGraphBuilder")
    @patch("rag_agent.retrieval.domain_agnostic_kg.EnhancedKnowledgeGraphRetriever")
    def test_create_retriever_with_knowledge_graph(
        self,
        mock_kg_retriever_class,
        mock_kg_builder_class,
        mock_create_hybrid,
        mock_create_vector_store,
        mock_load_docs,
        mock_split,
    ):
        """Test creating a hybrid retriever with knowledge graph enabled."""
        from unittest.mock import MagicMock

        try:
            import networkx as nx
        except ImportError:
            pytest.skip("networkx not installed")

        # Setup mocks
        mock_docs = [Document(page_content="Test content", metadata={"source": "test"})]
        mock_load_docs.return_value = mock_docs
        mock_split_docs = [Document(page_content="Split content", metadata={"source": "test"})]
        mock_split.return_value = mock_split_docs

        mock_vectorstore = MagicMock()
        mock_dense_retriever = MagicMock()
        mock_vectorstore.as_retriever.return_value = mock_dense_retriever
        mock_create_vector_store.return_value = mock_vectorstore

        mock_kg_graph = nx.MultiDiGraph()
        mock_kg_graph.add_node("entity1")
        mock_entity_to_chunks = {"entity1": [0, 1]}

        mock_kg_builder = MagicMock()
        mock_kg_builder.build_graph.return_value = (mock_kg_graph, mock_entity_to_chunks)
        mock_kg_builder_class.return_value = mock_kg_builder

        mock_kg_retriever = MagicMock()
        mock_kg_retriever_class.return_value = mock_kg_retriever

        mock_hybrid_retriever = MagicMock()
        mock_create_hybrid.return_value = mock_hybrid_retriever

        mock_embeddings = MagicMock()

        result = create_retriever_from_urls(
            urls=["http://test.com"],
            embeddings=mock_embeddings,
            enable_hybrid=True,
            enable_knowledge_graph=True,
        )

        assert result == mock_hybrid_retriever
        mock_kg_builder_class.assert_called_once()
        mock_kg_builder.build_graph.assert_called_once_with(mock_split_docs)
        mock_kg_retriever_class.assert_called_once()
        # Verify KG retriever was passed to hybrid retriever
        call_kwargs = mock_create_hybrid.call_args[1]
        assert call_kwargs["kg_retriever"] == mock_kg_retriever

    @pytest.mark.unit
    @patch("src.rag_agent.document_loader.split_documents")
    @patch("src.rag_agent.document_loader.load_documents_from_urls")
    @patch("src.rag_agent.document_loader.create_vector_store")
    @patch("rag_agent.retrieval.hybrid_retriever.create_hybrid_retriever")
    @patch("rag_agent.retrieval.domain_agnostic_kg.EnhancedKnowledgeGraphBuilder")
    def test_create_retriever_kg_failure_handling(
        self,
        mock_kg_builder_class,
        mock_create_hybrid,
        mock_create_vector_store,
        mock_load_docs,
        mock_split,
    ):
        """Test that knowledge graph failures surface instead of being silently swallowed."""
        from unittest.mock import MagicMock

        # Setup mocks
        mock_docs = [Document(page_content="Test content", metadata={"source": "test"})]
        mock_load_docs.return_value = mock_docs
        mock_split_docs = [Document(page_content="Split content", metadata={"source": "test"})]
        mock_split.return_value = mock_split_docs

        mock_vectorstore = MagicMock()
        mock_dense_retriever = MagicMock()
        mock_vectorstore.as_retriever.return_value = mock_dense_retriever
        mock_create_vector_store.return_value = mock_vectorstore

        # KG builder raises exception
        mock_kg_builder = MagicMock()
        mock_kg_builder.build_graph.side_effect = Exception("KG build failed")
        mock_kg_builder_class.return_value = mock_kg_builder

        mock_hybrid_retriever = MagicMock()
        mock_create_hybrid.return_value = mock_hybrid_retriever

        mock_embeddings = MagicMock()

        # An explicitly requested KG must fail loudly, not silently degrade to no-KG retrieval
        with pytest.raises(Exception, match="KG build failed"):
            create_retriever_from_urls(
                urls=["http://test.com"],
                embeddings=mock_embeddings,
                enable_hybrid=True,
                enable_knowledge_graph=True,
            )
        mock_create_hybrid.assert_not_called()

    @pytest.mark.unit
    @patch("src.rag_agent.document_loader.split_documents")
    @patch("src.rag_agent.document_loader.load_documents_from_urls")
    @patch("src.rag_agent.document_loader.create_vector_store")
    def test_create_retriever_passes_vectorstore_params(
        self, mock_create_vector_store, mock_load_docs, mock_split
    ):
        """Test that vectorstore parameters are passed through correctly."""
        from unittest.mock import MagicMock

        # Setup mocks
        mock_docs = [Document(page_content="Test content", metadata={"source": "test"})]
        mock_load_docs.return_value = mock_docs
        mock_split_docs = [Document(page_content="Split content", metadata={"source": "test"})]
        mock_split.return_value = mock_split_docs

        mock_vectorstore = MagicMock()
        mock_retriever = MagicMock()
        mock_vectorstore.as_retriever.return_value = mock_retriever
        mock_create_vector_store.return_value = mock_vectorstore

        mock_embeddings = MagicMock()

        result = create_retriever_from_urls(
            urls=["http://test.com"],
            embeddings=mock_embeddings,
            vectorstore_type="lancedb",
            vectorstore_path="./test_db",
            table_name="custom_table",
            mode="append",
            reuse_existing=True,
            enable_hybrid=False,  # Disable to test non-hybrid path
            enable_reranking=False,
        )

        assert result == mock_retriever
        # Verify vectorstore was created with correct parameters
        mock_create_vector_store.assert_called_once()
        call_kwargs = mock_create_vector_store.call_args[1]
        assert call_kwargs["vectorstore_type"] == "lancedb"
        assert call_kwargs["vectorstore_path"] == "./test_db"
        assert call_kwargs["table_name"] == "custom_table"
        assert call_kwargs["mode"] == "append"
        assert call_kwargs["reuse_existing"] is True
