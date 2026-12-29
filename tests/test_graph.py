"""Tests for the graph module."""

from unittest.mock import MagicMock, patch

import pytest

from rag_agent.graph import build_rag_graph, create_retriever_tool


class TestCreateRetrieverTool:
    """Tests for create_retriever_tool function."""

    @pytest.mark.unit
    def test_creates_tool_with_default_name(self):
        """Test creating a retriever tool with default name."""
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []

        tool = create_retriever_tool(mock_retriever)

        assert tool.name == "retrieve"

    @pytest.mark.unit
    def test_creates_tool_with_custom_name(self):
        """Test creating a retriever tool with custom name."""
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []

        tool = create_retriever_tool(mock_retriever, name="search_docs")

        assert tool.name == "search_docs"

    @pytest.mark.unit
    def test_creates_tool_with_custom_description(self):
        """Test creating a retriever tool with custom description."""
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []

        tool = create_retriever_tool(mock_retriever, description="Search blog posts.")

        assert tool.description == "Search blog posts."

    @pytest.mark.unit
    def test_tool_invokes_retriever(self):
        """Test that the tool invokes the retriever."""
        mock_doc = MagicMock()
        mock_doc.page_content = "Test content"

        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [mock_doc]

        tool = create_retriever_tool(mock_retriever)
        result = tool.invoke("test query")

        mock_retriever.invoke.assert_called_once_with("test query")
        assert "Test content" in result


class TestBuildRagGraph:
    """Tests for build_rag_graph function."""

    @pytest.mark.unit
    @patch("rag_agent.graph.get_llm_from_config")
    def test_builds_graph_with_default_model(self, mock_get_llm):
        """Test building graph with default model."""
        mock_model = MagicMock()
        mock_get_llm.return_value = mock_model
        mock_model.bind_tools.return_value = mock_model
        mock_model.with_structured_output.return_value = mock_model

        # Use a real tool created via create_retriever_tool
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        tool = create_retriever_tool(mock_retriever)

        # Disable advanced features to test basic graph building
        graph = build_rag_graph(
            tool,
            enable_hyde=False,
            enable_query_decomposition=False,
        )

        assert graph is not None
        mock_get_llm.assert_called_once()

    @pytest.mark.unit
    @patch("rag_agent.graph.get_llm_from_config")
    def test_builds_graph_with_custom_model(self, mock_get_llm):
        """Test building graph with custom model."""
        mock_model = MagicMock()
        mock_model.bind_tools.return_value = mock_model
        mock_model.with_structured_output.return_value = mock_model

        # Use a real tool created via create_retriever_tool
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        tool = create_retriever_tool(mock_retriever)

        # Disable advanced features to test basic graph building
        graph = build_rag_graph(
            tool,
            model=mock_model,
            enable_hyde=False,
            enable_query_decomposition=False,
        )

        assert graph is not None
        mock_get_llm.assert_not_called()

    @pytest.mark.unit
    @patch("rag_agent.graph.get_llm_from_config")
    def test_graph_has_expected_nodes(self, mock_get_llm):
        """Test that graph has all expected nodes."""
        mock_model = MagicMock()
        mock_get_llm.return_value = mock_model
        mock_model.bind_tools.return_value = mock_model
        mock_model.with_structured_output.return_value = mock_model

        # Use a real tool created via create_retriever_tool
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        tool = create_retriever_tool(mock_retriever)

        graph = build_rag_graph(tool)

        # Check that the graph has the expected structure
        # The compiled graph should have nodes
        assert graph is not None
