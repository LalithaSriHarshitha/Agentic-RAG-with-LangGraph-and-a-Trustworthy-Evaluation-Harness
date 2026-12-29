"""Tests for the agent module."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from rag_agent.agent import RAGAgent, create_rag_agent


class TestRAGAgent:
    """Tests for RAGAgent class."""

    @pytest.mark.unit
    @patch("rag_agent.agent.build_rag_graph")
    @patch("rag_agent.agent.create_retriever_tool")
    def test_init_creates_graph(self, mock_create_tool, mock_build_graph):
        """Test that initialization creates the graph."""
        mock_retriever = MagicMock()
        mock_tool = MagicMock()
        mock_create_tool.return_value = mock_tool
        mock_graph = MagicMock()
        mock_build_graph.return_value = mock_graph

        agent = RAGAgent(retriever=mock_retriever)

        mock_create_tool.assert_called_once()
        mock_build_graph.assert_called_once()
        assert agent.graph == mock_graph

    @pytest.mark.unit
    @patch("rag_agent.agent.build_rag_graph")
    @patch("rag_agent.agent.create_retriever_tool")
    def test_query_returns_response(self, mock_create_tool, mock_build_graph):
        """Test that query method returns a response string."""
        mock_retriever = MagicMock()
        mock_tool = MagicMock()
        mock_create_tool.return_value = mock_tool

        mock_graph = MagicMock()
        mock_response = AIMessage(content="This is the answer.")
        mock_graph.invoke.return_value = {"messages": [mock_response]}
        mock_build_graph.return_value = mock_graph

        agent = RAGAgent(retriever=mock_retriever)
        result = agent.query("What is RAG?")

        assert result == "This is the answer."
        mock_graph.invoke.assert_called_once()

    @pytest.mark.unit
    @patch("rag_agent.agent.build_rag_graph")
    @patch("rag_agent.agent.create_retriever_tool")
    def test_invoke_returns_full_result(self, mock_create_tool, mock_build_graph):
        """Test that invoke method returns full result dict."""
        mock_retriever = MagicMock()
        mock_tool = MagicMock()
        mock_create_tool.return_value = mock_tool

        mock_graph = MagicMock()
        expected_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ]
        }
        mock_graph.invoke.return_value = expected_result
        mock_build_graph.return_value = mock_graph

        agent = RAGAgent(retriever=mock_retriever)
        result = agent.invoke([HumanMessage(content="Question")])

        assert result == expected_result

    @pytest.mark.unit
    @pytest.mark.asyncio
    @patch("rag_agent.agent.build_rag_graph")
    @patch("rag_agent.agent.create_retriever_tool")
    @patch("rag_agent.agent.extract_trace_from_state")
    async def test_ainvoke_returns_full_result(
        self, mock_extract_trace, mock_create_tool, mock_build_graph
    ):
        """Test that ainvoke method returns full result dict asynchronously."""
        mock_retriever = MagicMock()
        mock_tool = MagicMock()
        mock_create_tool.return_value = mock_tool

        mock_graph = MagicMock()
        expected_result = {
            "messages": [
                HumanMessage(content="Question"),
                AIMessage(content="Answer"),
            ]
        }

        # Mock async invoke
        async def async_invoke(*args, **kwargs):
            return expected_result

        mock_graph.ainvoke = async_invoke
        mock_build_graph.return_value = mock_graph
        mock_extract_trace.return_value = None

        agent = RAGAgent(retriever=mock_retriever)
        result = await agent.ainvoke([HumanMessage(content="Question")])

        assert result == expected_result


class TestRAGAgentFromUrls:
    """Tests for RAGAgent.from_urls factory method."""

    @pytest.mark.unit
    @patch("rag_agent.agent.RAGAgent.from_documents")
    @patch("rag_agent.agent.load_documents_from_urls")
    def test_from_urls_creates_agent(self, mock_load_documents, mock_from_documents):
        """Test that from_urls creates an agent by delegating to from_documents."""
        from langchain_core.documents import Document

        mock_documents = [Document(page_content="test")]
        mock_load_documents.return_value = mock_documents
        mock_agent = MagicMock()
        mock_from_documents.return_value = mock_agent

        urls = ["http://test.com/page1", "http://test.com/page2"]
        result = RAGAgent.from_urls(urls=urls)

        mock_load_documents.assert_called_once_with(urls)
        mock_from_documents.assert_called_once()
        # Verify that documents were passed to from_documents
        call_kwargs = mock_from_documents.call_args[1]
        assert call_kwargs["documents"] == mock_documents
        assert result == mock_agent


class TestRAGAgentFromDocuments:
    """Tests for RAGAgent.from_documents factory method."""

    @pytest.mark.unit
    @patch("rag_agent.agent.create_vector_store")
    @patch("rag_agent.agent.split_documents")
    @patch("rag_agent.agent.build_rag_graph")
    @patch("rag_agent.agent.create_retriever_tool")
    def test_from_documents_creates_agent(
        self, mock_create_tool, mock_build_graph, mock_split, mock_create_store
    ):
        """Test that from_documents creates an agent."""
        from langchain_core.documents import Document

        # Use real Document objects with page_content
        mock_docs = [
            Document(page_content="Test content 1"),
            Document(page_content="Test content 2"),
        ]
        mock_split.return_value = mock_docs

        mock_store = MagicMock()
        mock_retriever = MagicMock()
        mock_store.as_retriever.return_value = mock_retriever
        mock_create_store.return_value = mock_store

        mock_tool = MagicMock()
        mock_create_tool.return_value = mock_tool
        mock_graph = MagicMock()
        mock_build_graph.return_value = mock_graph

        # Disable hybrid retrieval to test basic path
        agent = RAGAgent.from_documents(
            documents=mock_docs,
            enable_hybrid_retrieval=False,
            enable_reranking=False,
        )

        mock_split.assert_called_once()
        mock_create_store.assert_called_once()
        assert agent.retriever == mock_retriever


class TestCreateRagAgentFunction:
    """Tests for create_rag_agent convenience function."""

    @pytest.mark.unit
    @patch("rag_agent.agent.RAGAgent.from_urls")
    def test_with_urls(self, mock_from_urls):
        """Test create_rag_agent with URLs."""
        mock_agent = MagicMock()
        mock_from_urls.return_value = mock_agent

        urls = ["http://test.com"]
        result = create_rag_agent(urls=urls)

        mock_from_urls.assert_called_once()
        assert result == mock_agent

    @pytest.mark.unit
    @patch("rag_agent.agent.RAGAgent.from_documents")
    def test_with_documents(self, mock_from_documents):
        """Test create_rag_agent with documents."""
        mock_agent = MagicMock()
        mock_from_documents.return_value = mock_agent

        docs = [MagicMock()]
        result = create_rag_agent(documents=docs)

        mock_from_documents.assert_called_once()
        assert result == mock_agent

    @pytest.mark.unit
    @patch("rag_agent.agent.RAGAgent")
    def test_with_retriever(self, mock_agent_class):
        """Test create_rag_agent with retriever."""
        mock_agent = MagicMock()
        mock_agent_class.return_value = mock_agent

        retriever = MagicMock()
        result = create_rag_agent(retriever=retriever)

        mock_agent_class.assert_called_once()
        assert result == mock_agent

    @pytest.mark.unit
    def test_without_input_raises_error(self):
        """Test that create_rag_agent raises error without input."""
        with pytest.raises(ValueError, match="Must provide one of"):
            create_rag_agent()
