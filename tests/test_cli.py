"""Unit tests for CLI module."""

import sys
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from rag_agent.cli import (
    _display_sources,
    _extract_cited_numbers,
    _extract_sources_from_messages,
    _parse_source_header,
    _query_with_sources,
    cli,
)


@pytest.mark.unit
class TestCLIBasics:
    """Basic CLI tests."""

    def test_cli_help(self):
        """Test that CLI shows help."""
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "RAG Agent" in result.output

    def test_cli_version(self):
        """Test version flag."""
        runner = CliRunner()
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output

    def test_cli_verbose_flag(self):
        """Test verbose flag is accepted."""
        runner = CliRunner()
        result = runner.invoke(cli, ["--verbose", "--help"])
        assert result.exit_code == 0


@pytest.mark.unit
class TestIndexCommand:
    """Tests for index command."""

    def test_index_help(self):
        """Test index command help."""
        runner = CliRunner()
        result = runner.invoke(cli, ["index", "--help"])
        assert result.exit_code == 0
        assert "Index documents" in result.output

    def test_index_no_sources_error(self):
        """Test error when no sources provided."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            result = runner.invoke(cli, ["index", "--store-path", "./test_store"])
            assert result.exit_code != 0
            assert "No sources" in result.output

    def test_index_missing_store_path_error(self):
        """Test error when store-path not provided."""
        runner = CliRunner()
        result = runner.invoke(cli, ["index", "http://example.com"])
        assert result.exit_code != 0
        assert "store-path" in result.output.lower()

    @patch("rag_agent.file_loader.load_documents_from_sources")
    @patch("rag_agent.document_loader.split_documents")
    @patch("rag_agent.document_loader.create_vector_store")
    @patch("rag_agent.llm_providers.get_embeddings_from_config")
    def test_index_basic_url(self, mock_embeddings, mock_create_store, mock_split, mock_load):
        """Test basic URL indexing."""
        mock_load.return_value = [
            MagicMock(page_content="test", metadata={"source_path": "http://example.com"})
        ]
        mock_split.return_value = [
            MagicMock(page_content="test", metadata={"source_path": "http://example.com"})
        ]
        mock_embeddings.return_value = MagicMock()
        mock_create_store.return_value = MagicMock()

        runner = CliRunner()
        with runner.isolated_filesystem():
            result = runner.invoke(
                cli,
                ["index", "http://example.com", "--store-path", "./test_store"],
            )

            assert result.exit_code == 0
            assert "Successfully indexed" in result.output
            mock_load.assert_called_once()
            mock_create_store.assert_called_once()

    @patch("rag_agent.file_loader.load_documents_from_sources")
    @patch("rag_agent.document_loader.split_documents")
    @patch("rag_agent.document_loader.create_vector_store")
    @patch("rag_agent.llm_providers.get_embeddings_from_config")
    def test_index_with_options(self, mock_embeddings, mock_create_store, mock_split, mock_load):
        """Test indexing with various options."""
        mock_load.return_value = [
            MagicMock(page_content="test", metadata={"source_path": "test.txt"})
        ]
        mock_split.return_value = [
            MagicMock(page_content="test", metadata={"source_path": "test.txt"})
        ]
        mock_embeddings.return_value = MagicMock()
        mock_create_store.return_value = MagicMock()

        runner = CliRunner()
        with runner.isolated_filesystem():
            # Create a test file
            with open("test.txt", "w") as f:
                f.write("test content")

            result = runner.invoke(
                cli,
                [
                    "index",
                    "test.txt",
                    "--store-path",
                    "./test_store",
                    "--chunk-size",
                    "100",
                    "--chunk-overlap",
                    "20",
                    "--mode",
                    "append",
                ],
            )

            assert result.exit_code == 0
            # Verify split_documents was called with custom chunk settings
            mock_split.assert_called_once()
            call_args = mock_split.call_args
            assert call_args[0][1] == 100  # chunk_size
            assert call_args[0][2] == 20  # chunk_overlap


@pytest.mark.unit
class TestQueryCommand:
    """Tests for query command."""

    def test_query_help(self):
        """Test query command help."""
        runner = CliRunner()
        result = runner.invoke(cli, ["query", "--help"])
        assert result.exit_code == 0
        assert "Query an existing vector store" in result.output

    def test_query_missing_store_path_error(self):
        """Test error when store-path not provided."""
        runner = CliRunner()
        result = runner.invoke(cli, ["query", "What is RAG?"])
        assert result.exit_code != 0
        assert "store-path" in result.output.lower()

    def test_query_no_question_no_interactive_error(self):
        """Test error when no question and not interactive."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            # Create dummy store directory
            import os

            os.makedirs("./test_store")

            result = runner.invoke(cli, ["query", "--store-path", "./test_store"])
            assert result.exit_code != 0
            assert "question" in result.output.lower() or "interactive" in result.output.lower()


@pytest.mark.unit
class TestQueryCommandExecution:
    """Tests for query command execution paths."""

    @patch("rag_agent.cli._run_single_query")
    @patch("rag_agent.agent.RAGAgent")
    @patch("rag_agent.llm_providers.get_embeddings_from_config")
    @patch("langchain_community.vectorstores.LanceDB")
    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    def test_query_single_question(
        self,
        mock_lancedb_class,
        mock_get_embeddings,
        mock_rag_agent_class,
        mock_run_query,
    ):
        """Test single query execution with mocked LanceDB."""
        # Setup mocks
        import sys

        mock_lancedb_module = sys.modules["lancedb"]
        mock_db = MagicMock()
        mock_table = MagicMock()
        mock_db.open_table.return_value = mock_table
        mock_lancedb_module.connect.return_value = mock_db

        mock_embeddings = MagicMock()
        mock_get_embeddings.return_value = mock_embeddings

        mock_vectorstore = MagicMock()
        mock_lancedb_class.return_value = mock_vectorstore

        mock_agent = MagicMock()
        mock_rag_agent_class.return_value = mock_agent

        runner = CliRunner()
        with runner.isolated_filesystem():
            import os

            os.makedirs("./test_store")

            result = runner.invoke(
                cli,
                ["query", "What is RAG?", "--store-path", "./test_store"],
            )

            assert result.exit_code == 0
            mock_lancedb_module.connect.assert_called_once_with("./test_store")
            mock_db.open_table.assert_called_once_with("documents")
            mock_run_query.assert_called_once()

    @patch("rag_agent.cli._query_with_sources")
    @patch("rag_agent.agent.RAGAgent")
    @patch("rag_agent.llm_providers.get_embeddings_from_config")
    @patch("langchain_community.vectorstores.LanceDB")
    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    def test_query_json_output(
        self,
        mock_lancedb_class,
        mock_get_embeddings,
        mock_rag_agent_class,
        mock_query_with_sources,
    ):
        """Test --json flag output."""

        # Setup mocks
        mock_lancedb_module = sys.modules["lancedb"]
        mock_db = MagicMock()
        mock_table = MagicMock()
        mock_db.open_table.return_value = mock_table
        mock_lancedb_module.connect.return_value = mock_db

        mock_get_embeddings.return_value = MagicMock()
        mock_lancedb_class.return_value = MagicMock()
        mock_rag_agent_class.return_value = MagicMock()

        mock_query_with_sources.return_value = ("Answer text", [])

        runner = CliRunner()
        with runner.isolated_filesystem():
            import os

            os.makedirs("./test_store")

            result = runner.invoke(
                cli,
                ["query", "What is RAG?", "--store-path", "./test_store", "--json"],
            )

            assert result.exit_code == 0
            # Verify JSON output (json.dumps was called in _run_single_query)
            assert '"question"' in result.output or '"answer"' in result.output

    @patch("rag_agent.cli._query_with_sources")
    @patch("rag_agent.agent.RAGAgent")
    @patch("rag_agent.llm_providers.get_embeddings_from_config")
    @patch("langchain_community.vectorstores.LanceDB")
    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    def test_query_show_sources(
        self,
        mock_lancedb_class,
        mock_get_embeddings,
        mock_rag_agent_class,
        mock_query_with_sources,
    ):
        """Test --show-sources flag."""
        # Setup mocks
        mock_lancedb_module = sys.modules["lancedb"]
        mock_db = MagicMock()
        mock_table = MagicMock()
        mock_db.open_table.return_value = mock_table
        mock_lancedb_module.connect.return_value = mock_db

        mock_get_embeddings.return_value = MagicMock()
        mock_lancedb_class.return_value = MagicMock()
        mock_rag_agent_class.return_value = MagicMock()

        sources = [
            {
                "number": 1,
                "source_path": "https://example.com",
                "page_start": None,
                "page_end": None,
            }
        ]
        mock_query_with_sources.return_value = ("Answer text", sources)

        runner = CliRunner()
        with runner.isolated_filesystem():
            import os

            os.makedirs("./test_store")

            result = runner.invoke(
                cli,
                ["query", "What is RAG?", "--store-path", "./test_store", "--show-sources"],
            )

            assert result.exit_code == 0
            assert "Sources:" in result.output
            assert "https://example.com" in result.output

    @patch("rag_agent.cli._run_single_query")
    @patch("rag_agent.agent.RAGAgent")
    @patch("rag_agent.llm_providers.get_embeddings_from_config")
    @patch("langchain_community.vectorstores.LanceDB")
    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    def test_query_provider_model_selection(
        self,
        mock_lancedb_class,
        mock_get_embeddings,
        mock_rag_agent_class,
        mock_run_query,
    ):
        """Test provider/model selection."""
        # Setup mocks
        mock_lancedb_module = sys.modules["lancedb"]
        mock_db = MagicMock()
        mock_table = MagicMock()
        mock_db.open_table.return_value = mock_table
        mock_lancedb_module.connect.return_value = mock_db

        mock_get_embeddings.return_value = MagicMock()
        mock_lancedb_class.return_value = MagicMock()

        runner = CliRunner()
        with runner.isolated_filesystem():
            import os

            os.makedirs("./test_store")

            result = runner.invoke(
                cli,
                [
                    "query",
                    "What is RAG?",
                    "--store-path",
                    "./test_store",
                    "--provider",
                    "openai",
                    "--model",
                    "gpt-4o",
                ],
            )

            assert result.exit_code == 0
            # Verify RAGAgent was created with correct provider/model
            call_kwargs = mock_rag_agent_class.call_args[1]
            assert call_kwargs["model_name"] == "gpt-4o"

    @patch("rag_agent.cli._run_single_query")
    @patch("rag_agent.agent.RAGAgent")
    @patch("rag_agent.llm_providers.get_embeddings_from_config")
    @patch("langchain_community.vectorstores.LanceDB")
    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    def test_query_temperature_and_hyde_flags(
        self,
        mock_lancedb_class,
        mock_get_embeddings,
        mock_rag_agent_class,
        mock_run_query,
    ):
        """Test temperature and HyDE flags."""
        # Setup mocks
        mock_lancedb_module = sys.modules["lancedb"]
        mock_db = MagicMock()
        mock_table = MagicMock()
        mock_db.open_table.return_value = mock_table
        mock_lancedb_module.connect.return_value = mock_db

        mock_get_embeddings.return_value = MagicMock()
        mock_lancedb_class.return_value = MagicMock()

        runner = CliRunner()
        with runner.isolated_filesystem():
            import os

            os.makedirs("./test_store")

            result = runner.invoke(
                cli,
                [
                    "query",
                    "What is RAG?",
                    "--store-path",
                    "./test_store",
                    "--temperature",
                    "0.7",
                    "--no-hyde",
                ],
            )

            assert result.exit_code == 0
            # Verify RAGAgent was created with correct flags
            call_kwargs = mock_rag_agent_class.call_args[1]
            assert call_kwargs["temperature"] == 0.7
            assert call_kwargs["enable_hyde"] is False


@pytest.mark.unit
class TestVerifyCommand:
    """Tests for verify command."""

    def test_verify_help(self):
        """Test verify command help."""
        runner = CliRunner()
        result = runner.invoke(cli, ["verify", "--help"])
        assert result.exit_code == 0
        assert "Verify the integrity" in result.output

    def test_verify_missing_store_path_error(self):
        """Test error when store path not provided."""
        runner = CliRunner()
        result = runner.invoke(cli, ["verify"])
        assert result.exit_code != 0

    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    @patch("rag_agent.llm_providers.get_embeddings_from_config")
    @patch("langchain_community.vectorstores.LanceDB")
    def test_verify_healthy_store(self, mock_lancedb_class, mock_get_embeddings):
        """Test verification of healthy store."""
        # Setup mocks
        mock_lancedb_module = sys.modules["lancedb"]
        mock_db = MagicMock()
        mock_table = MagicMock()
        mock_table.count_rows.return_value = 100
        mock_table.schema = [MagicMock(name="vector"), MagicMock(name="text"), MagicMock(name="id")]
        mock_table.head.return_value.to_pandas.return_value = MagicMock()

        mock_db.open_table.return_value = mock_table
        mock_lancedb_module.connect.return_value = mock_db

        mock_get_embeddings.return_value = MagicMock()
        mock_vectorstore = MagicMock()
        mock_vectorstore.similarity_search.return_value = [MagicMock()]
        mock_lancedb_class.return_value = mock_vectorstore

        runner = CliRunner()
        with runner.isolated_filesystem():
            import os

            os.makedirs("./test_store")

            result = runner.invoke(
                cli,
                ["verify", "--store-path", "./test_store"],
            )

            assert result.exit_code == 0
            assert "healthy" in result.output.lower() or "✓" in result.output

    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    def test_verify_empty_table(self):
        """Test verification with empty table (warning)."""
        mock_lancedb_module = sys.modules["lancedb"]
        # Setup mocks
        mock_db = MagicMock()
        mock_table = MagicMock()
        mock_table.count_rows.return_value = 0
        mock_table.schema = [MagicMock(name="vector"), MagicMock(name="text"), MagicMock(name="id")]

        mock_db.open_table.return_value = mock_table
        mock_lancedb_module.connect.return_value = mock_db

        runner = CliRunner()
        with runner.isolated_filesystem():
            import os

            os.makedirs("./test_store")

            result = runner.invoke(
                cli,
                ["verify", "--store-path", "./test_store"],
            )

            assert result.exit_code == 0
            # Should have warning about empty table
            assert "empty" in result.output.lower() or "warning" in result.output.lower()

    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    def test_verify_connection_failure(self):
        """Test verification when connection fails."""
        mock_lancedb_module = sys.modules["lancedb"]
        mock_lancedb_module.connect.side_effect = Exception("Connection failed")

        runner = CliRunner()
        with runner.isolated_filesystem():
            import os

            os.makedirs("./test_store")

            result = runner.invoke(
                cli,
                ["verify", "--store-path", "./test_store"],
            )

            assert result.exit_code != 0
            assert "failed" in result.output.lower() or "error" in result.output.lower()

    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    @patch("rag_agent.llm_providers.get_embeddings_from_config")
    @patch("langchain_community.vectorstores.LanceDB")
    def test_verify_json_output(self, mock_lancedb_class, mock_get_embeddings):
        """Test --json output format."""
        mock_lancedb_module = sys.modules["lancedb"]
        import json

        # Setup mocks
        mock_db = MagicMock()
        mock_table = MagicMock()
        mock_table.count_rows.return_value = 50
        # Create proper schema objects that can be serialized
        from types import SimpleNamespace

        mock_table.schema = [
            SimpleNamespace(name="vector"),
            SimpleNamespace(name="text"),
            SimpleNamespace(name="id"),
        ]
        # Create a proper pandas DataFrame mock
        import pandas as pd

        mock_df = pd.DataFrame({"text": ["test"], "id": ["1"]})
        mock_table.head.return_value.to_pandas.return_value = mock_df

        mock_db.open_table.return_value = mock_table
        mock_lancedb_module.connect.return_value = mock_db

        mock_get_embeddings.return_value = MagicMock()
        mock_vectorstore = MagicMock()
        # Return actual Document objects that can be serialized
        from langchain_core.documents import Document

        mock_vectorstore.similarity_search.return_value = [
            Document(page_content="test content", metadata={"source": "test.pdf"})
        ]
        mock_lancedb_class.return_value = mock_vectorstore

        runner = CliRunner()
        with runner.isolated_filesystem():
            import os

            os.makedirs("./test_store")

            result = runner.invoke(
                cli,
                ["verify", "--store-path", "./test_store", "--json"],
            )

            assert result.exit_code == 0
            # Verify JSON output
            output = json.loads(result.output)
            assert "status" in output
            assert "checks" in output


@pytest.mark.unit
class TestHandleVectorStoreError:
    """Tests for _handle_vector_store_error function."""

    def test_corruption_detection(self):
        """Test detection of corruption indicators."""
        from rag_agent.cli import _handle_vector_store_error

        error = Exception("Index out of range")
        result = _handle_vector_store_error(error, "./store", "documents")

        assert isinstance(result, Exception)
        assert "corrupted" in str(result).lower() or "corrupt" in str(result).lower()

    def test_normal_error_message(self):
        """Test non-corruption error message."""
        from rag_agent.cli import _handle_vector_store_error

        error = Exception("Table not found")
        result = _handle_vector_store_error(error, "./store", "documents")

        assert isinstance(result, Exception)
        # Should not mention corruption


@pytest.mark.unit
class TestInfoCommand:
    """Tests for info command."""

    def test_info_help(self):
        """Test info command help."""
        runner = CliRunner()
        result = runner.invoke(cli, ["info", "--help"])
        assert result.exit_code == 0
        assert "Show information" in result.output

    def test_info_missing_store_path_error(self):
        """Test error when store path not provided."""
        runner = CliRunner()
        result = runner.invoke(cli, ["info"])
        assert result.exit_code != 0

    def test_info_nonexistent_store_error(self):
        """Test error when store doesn't exist."""
        runner = CliRunner()
        with runner.isolated_filesystem():
            result = runner.invoke(cli, ["info", "./nonexistent_store"])
            # Should fail because path doesn't exist
            assert result.exit_code != 0

    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    def test_info_basic(self):
        """Test basic info output."""
        mock_lancedb_module = sys.modules["lancedb"]
        # Setup mocks
        mock_db = MagicMock()
        mock_table = MagicMock()
        mock_table.count_rows.return_value = 100

        # Mock pandas DataFrame
        mock_df = MagicMock()
        mock_df.columns = []
        mock_table.head.return_value.to_pandas.return_value = mock_df

        mock_db.open_table.return_value = mock_table
        mock_lancedb_module.connect.return_value = mock_db

        runner = CliRunner()
        with runner.isolated_filesystem():
            import os

            os.makedirs("./test_store")

            result = runner.invoke(
                cli,
                ["info", "./test_store"],
            )

            assert result.exit_code == 0
            assert "Chunks:" in result.output or "100" in result.output

    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    def test_info_show_sources(self):
        """Test --show-sources output."""
        mock_lancedb_module = sys.modules["lancedb"]
        # Setup mocks
        mock_db = MagicMock()
        mock_table = MagicMock()
        mock_table.count_rows.return_value = 10

        # Mock pandas DataFrame with source_path column
        import pandas as pd

        mock_df = pd.DataFrame({"source_path": ["doc1.pdf", "doc2.pdf", None]})
        mock_table.head.return_value.to_pandas.return_value = mock_df

        mock_db.open_table.return_value = mock_table
        mock_lancedb_module.connect.return_value = mock_db

        runner = CliRunner()
        with runner.isolated_filesystem():
            import os

            os.makedirs("./test_store")

            result = runner.invoke(
                cli,
                ["info", "./test_store", "--show-sources"],
            )

            assert result.exit_code == 0
            assert "Indexed Sources:" in result.output or "Sources:" in result.output

    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    def test_info_json_output(self):
        """Test --json output format."""
        mock_lancedb_module = sys.modules["lancedb"]
        import json

        # Setup mocks
        mock_db = MagicMock()
        mock_table = MagicMock()
        mock_table.count_rows.return_value = 50

        # Mock pandas DataFrame
        mock_df = MagicMock()
        mock_df.columns = []
        mock_table.head.return_value.to_pandas.return_value = mock_df

        mock_db.open_table.return_value = mock_table
        mock_lancedb_module.connect.return_value = mock_db

        runner = CliRunner()
        with runner.isolated_filesystem():
            import os

            os.makedirs("./test_store")

            result = runner.invoke(
                cli,
                ["info", "./test_store", "--json"],
            )

            assert result.exit_code == 0
            # Verify JSON output
            output = json.loads(result.output)
            assert "store_path" in output
            assert "chunk_count" in output


@pytest.mark.unit
class TestParseSourceHeader:
    """Tests for _parse_source_header function."""

    def test_parse_full_header(self):
        """Test parsing a complete source header."""
        header = "Source 1 [chunk_id: abc123:0:0] [source: https://example.com/page] [page: 5-6]"
        result = _parse_source_header(header)

        assert result is not None
        assert result["number"] == 1
        assert result["chunk_id"] == "abc123:0:0"
        assert result["source_path"] == "https://example.com/page"
        assert result["page_start"] == 5
        assert result["page_end"] == 6

    def test_parse_header_without_page(self):
        """Test parsing header without page info."""
        header = "Source 2 [chunk_id: xyz789:1:2] [source: /path/to/doc.pdf]"
        result = _parse_source_header(header)

        assert result is not None
        assert result["number"] == 2
        assert result["chunk_id"] == "xyz789:1:2"
        assert result["source_path"] == "/path/to/doc.pdf"
        assert result["page_start"] is None
        assert result["page_end"] is None

    def test_parse_header_single_page(self):
        """Test parsing header with single page number."""
        header = "Source 3 [chunk_id: test:0:0] [source: file.md] [page: 10]"
        result = _parse_source_header(header)

        assert result is not None
        assert result["number"] == 3
        assert result["page_start"] == 10
        assert result["page_end"] == 10

    def test_parse_invalid_header(self):
        """Test that non-source lines return None."""
        result = _parse_source_header("This is not a source header")
        assert result is None

    def test_parse_empty_string(self):
        """Test parsing empty string."""
        result = _parse_source_header("")
        assert result is None

    def test_parse_header_with_spaces(self):
        """Test parsing header with spaces in path."""
        header = "Source 1 [chunk_id: id:0:0] [source: /path/with spaces/doc.pdf]"
        result = _parse_source_header(header)

        assert result is not None
        assert result["source_path"] == "/path/with spaces/doc.pdf"


@pytest.mark.unit
class TestExtractCitedNumbers:
    """Tests for _extract_cited_numbers function."""

    def test_extract_single_citation(self):
        """Test extracting a single citation."""
        answer = "This is explained in [Source 1]."
        result = _extract_cited_numbers(answer)
        assert result == {1}

    def test_extract_multiple_citations(self):
        """Test extracting multiple citations."""
        answer = "Based on [Source 1] and [Source 3], the answer is [Source 2]."
        result = _extract_cited_numbers(answer)
        assert result == {1, 2, 3}

    def test_extract_duplicate_citations(self):
        """Test that duplicate citations are deduplicated."""
        answer = "[Source 1] confirms this. See also [Source 1] again."
        result = _extract_cited_numbers(answer)
        assert result == {1}

    def test_extract_no_citations(self):
        """Test answer with no citations."""
        answer = "This is an answer without any source citations."
        result = _extract_cited_numbers(answer)
        assert result == set()

    def test_extract_from_empty_string(self):
        """Test empty string."""
        result = _extract_cited_numbers("")
        assert result == set()

    def test_extract_high_numbered_source(self):
        """Test extracting high-numbered sources."""
        answer = "Found in [Source 15] and [Source 100]."
        result = _extract_cited_numbers(answer)
        assert result == {15, 100}


@pytest.mark.unit
class TestExtractSourcesFromMessages:
    """Tests for _extract_sources_from_messages function."""

    def test_extract_from_tool_messages(self):
        """Test extracting sources from ToolMessages."""
        from langchain_core.messages import ToolMessage

        messages = [
            MagicMock(content="Human question"),  # Not a ToolMessage
            ToolMessage(
                content="Source 1 [chunk_id: abc:0:0] [source: https://example.com]\nContent here...",
                tool_call_id="call_1",
            ),
            ToolMessage(
                content="Source 2 [chunk_id: def:1:0] [source: /path/file.pdf] [page: 3-5]\nMore content...",
                tool_call_id="call_2",
            ),
        ]

        result = _extract_sources_from_messages(messages)

        assert len(result) == 2
        assert result[0]["number"] == 1
        assert result[0]["source_path"] == "https://example.com"
        assert result[1]["number"] == 2
        assert result[1]["source_path"] == "/path/file.pdf"
        assert result[1]["page_start"] == 3
        assert result[1]["page_end"] == 5

    def test_extract_from_empty_messages(self):
        """Test with empty message list."""
        result = _extract_sources_from_messages([])
        assert result == []

    def test_skip_non_tool_messages(self):
        """Test that non-ToolMessages are skipped."""
        messages = [
            MagicMock(content="Not a ToolMessage"),
            MagicMock(content="Another regular message"),
        ]
        result = _extract_sources_from_messages(messages)
        assert result == []

    def test_skip_messages_without_source_path(self):
        """Test that sources without source_path are skipped."""
        from langchain_core.messages import ToolMessage

        messages = [
            ToolMessage(
                content="Source 1 [chunk_id: abc:0:0]\nContent without source path...",
                tool_call_id="call_1",
            ),
        ]

        result = _extract_sources_from_messages(messages)
        # Should be empty because source_path is missing
        assert result == []


@pytest.mark.unit
class TestQueryWithSources:
    """Tests for _query_with_sources function."""

    def test_deduplicates_sources_by_number(self):
        """Test that duplicate source numbers are deduplicated."""
        from langchain_core.messages import AIMessage, ToolMessage

        # Create mock agent that returns duplicate source numbers
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [
                ToolMessage(
                    content="Source 1 [chunk_id: abc:0:0] [source: https://example.com]\nFirst chunk...",
                    tool_call_id="call_1",
                ),
                ToolMessage(
                    content="Source 1 [chunk_id: abc:0:1] [source: https://example.com]\nSecond chunk same source...",
                    tool_call_id="call_2",
                ),
                ToolMessage(
                    content="Source 2 [chunk_id: def:0:0] [source: https://other.com]\nDifferent source...",
                    tool_call_id="call_3",
                ),
                AIMessage(content="Answer with [Source 1] and [Source 2]."),
            ]
        }

        answer, sources = _query_with_sources(mock_agent, "test question")

        # Should only have 2 sources despite 3 ToolMessages with source headers
        assert len(sources) == 2
        assert sources[0]["number"] == 1
        assert sources[1]["number"] == 2


@pytest.mark.unit
class TestDisplaySources:
    """Tests for _display_sources function."""

    def test_display_sources_basic(self, capsys):
        """Test basic source display."""
        sources = [
            {
                "number": 1,
                "source_path": "https://example.com",
                "page_start": None,
                "page_end": None,
            },
        ]
        _display_sources(sources)

        captured = capsys.readouterr()
        assert "Sources:" in captured.out
        assert "[1] https://example.com" in captured.out

    def test_display_sources_with_single_page(self, capsys):
        """Test display with single page."""
        sources = [
            {"number": 1, "source_path": "/doc.pdf", "page_start": 5, "page_end": 5},
        ]
        _display_sources(sources)

        captured = capsys.readouterr()
        assert "(page 5)" in captured.out

    def test_display_sources_with_page_range(self, capsys):
        """Test display with page range."""
        sources = [
            {"number": 1, "source_path": "/doc.pdf", "page_start": 3, "page_end": 7},
        ]
        _display_sources(sources)

        captured = capsys.readouterr()
        assert "(pages 3-7)" in captured.out

    def test_display_empty_sources(self, capsys):
        """Test that empty sources list produces no output."""
        _display_sources([])

        captured = capsys.readouterr()
        assert captured.out == ""

    def test_display_multiple_sources(self, capsys):
        """Test display with multiple sources."""
        sources = [
            {
                "number": 1,
                "source_path": "https://docs.example.com",
                "page_start": None,
                "page_end": None,
            },
            {"number": 3, "source_path": "/local/file.md", "page_start": None, "page_end": None},
            {"number": 5, "source_path": "/report.pdf", "page_start": 10, "page_end": 12},
        ]
        _display_sources(sources)

        captured = capsys.readouterr()
        assert "[1] https://docs.example.com" in captured.out
        assert "[3] /local/file.md" in captured.out
        assert "[5] /report.pdf (pages 10-12)" in captured.out


@pytest.mark.unit
class TestConversationHistory:
    """Tests for conversation history in CLI."""

    def test_conversation_history_storage(self):
        """Test that conversation history is stored correctly."""
        from langchain_core.messages import AIMessage, HumanMessage

        from rag_agent.cli import _conversation_manager

        # Clear history
        _conversation_manager.clear_history("/test/path", "documents")

        # Add some history
        _conversation_manager.add_message(
            "/test/path", "documents", HumanMessage(content="Question 1")
        )
        _conversation_manager.add_message("/test/path", "documents", AIMessage(content="Answer 1"))

        history = _conversation_manager.get_history("/test/path", "documents")
        assert len(history) == 2

    def test_interactive_mode_passes_full_history(self):
        """Test that interactive mode passes full conversation history to agent."""
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        from rag_agent.cli import _conversation_manager, _run_interactive_mode

        # Setup mock agent
        mock_agent = MagicMock()

        # Setup initial history
        initial_history = [
            HumanMessage(content="What is the most conductive element?"),
            AIMessage(content="Silver is the most conductive element."),
        ]
        # Clear and set initial history
        _conversation_manager.clear_history("/test/path", "documents")
        _conversation_manager.add_messages("/test/path", "documents", initial_history)

        # Mock agent.invoke to return messages including history + new messages
        def mock_invoke(messages):
            # Verify that we received the full history + new user message
            assert len(messages) == len(initial_history) + 1
            assert isinstance(messages[0], HumanMessage)
            assert isinstance(messages[1], AIMessage)
            assert isinstance(messages[2], HumanMessage)  # New user message

            # Return all messages + new tool and AI messages
            tool_msg = ToolMessage(
                content="Source 1 [chunk_id: chunk1] [source: test.txt]",
                tool_call_id="test",
            )
            new_ai_msg = AIMessage(content="Answer to second question [Source 1]")
            return {
                "messages": list(messages) + [tool_msg, new_ai_msg],
                "__execution_trace__": None,
            }

        mock_agent.invoke.side_effect = mock_invoke

        # Mock click.prompt to return questions then exit
        with patch("rag_agent.cli.click.prompt") as mock_prompt:
            mock_prompt.side_effect = ["What are the chapter titles?", "exit"]

            _run_interactive_mode(mock_agent, "/test/path", "documents", False, False)

            # Verify agent was called with full history
            assert mock_agent.invoke.call_count == 1
            call_args = mock_agent.invoke.call_args[0][0]
            assert len(call_args) == 3  # 2 from history + 1 new user message
            assert call_args[0].content == "What is the most conductive element?"
            assert call_args[1].content == "Silver is the most conductive element."
            assert call_args[2].content == "What are the chapter titles?"

            # Verify history was updated
            final_history = _conversation_manager.get_history("/test/path", "documents")
            assert len(final_history) == 4  # 2 original + 2 new

    def test_interactive_mode_extracts_correct_new_messages(self):
        """Test that interactive mode correctly extracts only new messages from agent result."""
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        from rag_agent.cli import _conversation_manager, _run_interactive_mode

        # Setup mock agent
        mock_agent = MagicMock()

        # Setup initial history
        initial_history = [
            HumanMessage(content="Question 1"),
            AIMessage(content="Answer 1"),
        ]
        # Clear and set initial history
        _conversation_manager.clear_history("/test/path", "documents")
        _conversation_manager.add_messages("/test/path", "documents", initial_history)

        # Track what messages were passed to agent
        messages_passed_to_agent = []

        def mock_invoke(messages):
            messages_passed_to_agent.append(list(messages))
            # Return all messages + new tool and AI messages
            tool_msg = ToolMessage(
                content="Source 1 [chunk_id: chunk1] [source: test.txt]",
                tool_call_id="test",
            )
            new_ai_msg = AIMessage(content="Answer to Question 2 [Source 1]")
            # The result should include all input messages + new messages
            return {
                "messages": list(messages) + [tool_msg, new_ai_msg],
                "__execution_trace__": None,
            }

        mock_agent.invoke.side_effect = mock_invoke

        # Mock click.prompt to return a question then exit
        with patch("rag_agent.cli.click.prompt") as mock_prompt:
            mock_prompt.side_effect = ["Question 2", "exit"]

            _run_interactive_mode(mock_agent, "/test/path", "documents", False, False)

            # Verify the correct messages were extracted
            # The agent should have been called with history + new user message
            assert len(messages_passed_to_agent) == 1
            input_messages = messages_passed_to_agent[0]
            assert len(input_messages) == 3  # 2 from history + 1 new

            # Verify history contains the new messages
            final_history = _conversation_manager.get_history("/test/path", "documents")
            assert len(final_history) == 4  # 2 original + 1 new user + 1 new AI
            assert isinstance(final_history[2], HumanMessage)
            assert final_history[2].content == "Question 2"
            assert isinstance(final_history[3], AIMessage)
            assert "Answer to Question 2" in final_history[3].content
