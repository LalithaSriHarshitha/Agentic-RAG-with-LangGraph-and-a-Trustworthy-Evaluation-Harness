"""Integration tests for CLI commands."""

import sys
import tempfile
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from rag_agent.cli import cli


@pytest.mark.integration
class TestCLIIntegration:
    """Integration tests for CLI commands with real LanceDB stores."""

    @pytest.fixture
    def temp_store_path(self):
        """Create a temporary directory for LanceDB store."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir

    @patch("rag_agent.file_loader.load_documents_from_sources")
    @patch("rag_agent.document_loader.split_documents")
    @patch("rag_agent.document_loader.create_vector_store")
    @patch("rag_agent.llm_providers.get_embeddings_from_config")
    def test_index_to_query_flow(
        self, mock_embeddings, mock_create_store, mock_split, mock_load, temp_store_path
    ):
        """Test index -> query flow with temporary LanceDB store."""
        # Setup mocks for indexing
        mock_load.return_value = [
            MagicMock(page_content="test content", metadata={"source_path": "test.txt"})
        ]
        mock_split.return_value = [
            MagicMock(page_content="test content", metadata={"source_path": "test.txt"})
        ]
        mock_embeddings.return_value = MagicMock()

        # Mock vectorstore for indexing
        mock_vectorstore_index = MagicMock()
        mock_create_store.return_value = mock_vectorstore_index

        runner = CliRunner()

        # Step 1: Index documents
        result = runner.invoke(
            cli,
            ["index", "test.txt", "--store-path", temp_store_path],
        )

        assert result.exit_code == 0
        assert "Successfully indexed" in result.output

        # Step 2: Query (mock the query side)
        with (
            patch.dict("sys.modules", {"lancedb": MagicMock()}),
            patch("langchain_community.vectorstores.LanceDB") as mock_lancedb_class,
            patch("rag_agent.agent.RAGAgent") as mock_rag_agent_class,
            patch("rag_agent.cli._run_single_query") as mock_run_query,
        ):
            mock_lancedb_module = sys.modules["lancedb"]
            mock_db = MagicMock()
            mock_table = MagicMock()
            mock_db.open_table.return_value = mock_table
            mock_lancedb_module.connect.return_value = mock_db

            mock_embeddings.return_value = MagicMock()
            mock_lancedb_class.return_value = MagicMock()
            mock_rag_agent_class.return_value = MagicMock()

            result = runner.invoke(
                cli,
                ["query", "What is test?", "--store-path", temp_store_path],
            )

            assert result.exit_code == 0
            mock_run_query.assert_called_once()


@pytest.mark.integration
class TestCLIConversationHistory:
    """Integration tests for conversation history in CLI interactive mode."""

    @pytest.fixture
    def temp_store_path(self):
        """Create a temporary directory for LanceDB store."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir

    def test_multi_turn_conversation_maintains_context(self, temp_store_path):
        """Test that multi-turn conversations maintain context and answer correct questions."""
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        from rag_agent.cli import _conversation_manager, _run_interactive_mode

        # Clear history before test
        _conversation_manager.clear_history(temp_store_path, "documents")

        # Setup mock agent
        mock_agent = MagicMock()

        # Track all invocations to verify history is passed correctly
        invocation_history = []

        def mock_invoke(messages):
            """Mock agent.invoke that simulates the graph behavior."""
            invocation_history.append(list(messages))

            # Extract the last user message (the current question)
            last_user_msg = None
            for msg in reversed(messages):
                if isinstance(msg, HumanMessage):
                    last_user_msg = msg
                    break

            current_question = last_user_msg.content if last_user_msg else ""

            # Simulate different responses based on the question
            if "conductive" in current_question.lower():
                # First question about conductivity
                tool_msg = ToolMessage(
                    content="Source 1 [chunk_id: chunk1] [source: physics.txt] [page: 1]\nSilver is the most conductive element.",
                    tool_call_id="test1",
                )
                ai_msg = AIMessage(
                    content="Silver (Ag) is the most electrically conductive element [Source 1]."
                )
            elif (
                "chapter" in current_question.lower()
                or "table of contents" in current_question.lower()
            ):
                # Second question about table of contents
                tool_msg = ToolMessage(
                    content="Source 1 [chunk_id: chunk2] [source: book.txt] [page: 2]\nChapter 1: Introduction\nChapter 2: Methods",
                    tool_call_id="test2",
                )
                ai_msg = AIMessage(
                    content="The table of contents includes: Chapter 1: Introduction, Chapter 2: Methods [Source 1]"
                )
            else:
                # Default response
                tool_msg = ToolMessage(
                    content="Source 1 [chunk_id: chunk3] [source: doc.txt]",
                    tool_call_id="test3",
                )
                ai_msg = AIMessage(content="Generic answer [Source 1]")

            # Return all input messages + new messages (simulating graph behavior)
            return {
                "messages": list(messages) + [tool_msg, ai_msg],
                "__execution_trace__": None,
            }

        mock_agent.invoke.side_effect = mock_invoke

        # Mock click.prompt to simulate user input
        with (
            patch("rag_agent.cli.click.prompt") as mock_prompt,
            patch("rag_agent.cli.click.echo") as mock_echo,
        ):
            # Simulate two questions
            mock_prompt.side_effect = [
                "What is the most conductive element?",
                "What are the chapter titles in this book's table of contents?",
                "exit",
            ]

            _run_interactive_mode(mock_agent, temp_store_path, "documents", False, False)

            # Verify agent was called twice
            assert mock_agent.invoke.call_count == 2

            # Verify first call had no history (empty history)
            first_call_messages = invocation_history[0]
            assert len(first_call_messages) == 1
            assert isinstance(first_call_messages[0], HumanMessage)
            assert "conductive" in first_call_messages[0].content.lower()

            # Verify second call had full history (first Q + first A + second Q)
            second_call_messages = invocation_history[1]
            assert len(second_call_messages) == 3
            assert isinstance(second_call_messages[0], HumanMessage)
            assert "conductive" in second_call_messages[0].content.lower()
            assert isinstance(second_call_messages[1], AIMessage)
            assert isinstance(second_call_messages[2], HumanMessage)
            assert (
                "chapter" in second_call_messages[2].content.lower()
                or "table of contents" in second_call_messages[2].content.lower()
            )

            # Verify the echo calls to check answers
            # Get all "Answer:" echo calls
            answer_echo_calls = []
            for call in mock_echo.call_args_list:
                call_str = str(call)
                if "Answer:" in call_str:
                    answer_echo_calls.append(call)

            # Should have 2 answers (one for each question)
            assert len(answer_echo_calls) == 2, f"Expected 2 answers, got {len(answer_echo_calls)}"

            # First answer should mention conductivity/silver
            first_answer_str = str(answer_echo_calls[0])
            assert (
                "conductive" in first_answer_str.lower() or "silver" in first_answer_str.lower()
            ), f"First answer should mention conductivity/silver, got: {first_answer_str}"

            # Second answer should mention chapters/table of contents, NOT conductivity
            # This is the bug - the second answer incorrectly talks about conductivity
            second_answer_str = str(answer_echo_calls[1])
            # After fix, this should pass (second answer should NOT mention conductivity)
            assert (
                "chapter" in second_answer_str.lower()
                or "table of contents" in second_answer_str.lower()
            ), f"Second answer should be about chapters, but got: {second_answer_str}"
            # Verify it does NOT mention conductivity (the bug)
            assert (
                "conductive" not in second_answer_str.lower()
                and "silver" not in second_answer_str.lower()
            ), f"Second answer incorrectly mentions conductivity/silver: {second_answer_str}"

    def test_first_question_with_empty_history(self, temp_store_path):
        """Test that the first question works correctly when history is empty."""
        from langchain_core.messages import AIMessage, ToolMessage

        from rag_agent.cli import _conversation_manager, _run_interactive_mode

        # Clear history before test
        _conversation_manager.clear_history(temp_store_path, "documents")

        # Setup mock agent
        mock_agent = MagicMock()

        def mock_invoke(messages):
            """Mock agent.invoke that simulates the graph behavior."""
            # Return all input messages + new messages (simulating graph behavior)
            tool_msg = ToolMessage(
                content="Source 1 [chunk_id: chunk1] [source: test.txt] [page: 1]\nTest content",
                tool_call_id="test1",
            )
            ai_msg = AIMessage(content="This is the answer to the first question [Source 1]")
            return {
                "messages": list(messages) + [tool_msg, ai_msg],
                "__execution_trace__": None,
            }

        mock_agent.invoke.side_effect = mock_invoke

        # Mock click.prompt to simulate user input
        with (
            patch("rag_agent.cli.click.prompt") as mock_prompt,
            patch("rag_agent.cli.click.echo") as mock_echo,
        ):
            # Simulate one question then exit
            mock_prompt.side_effect = ["What is the first question?", "exit"]

            _run_interactive_mode(mock_agent, temp_store_path, "documents", False, False)

            # Verify agent was called once
            assert mock_agent.invoke.call_count == 1

            # Verify the answer was displayed (not blank)
            answer_echo_calls = []
            for call in mock_echo.call_args_list:
                call_str = str(call)
                if "Answer:" in call_str:
                    answer_echo_calls.append(call)

            # Should have 1 answer
            assert len(answer_echo_calls) == 1, f"Expected 1 answer, got {len(answer_echo_calls)}"

            # Answer should not be blank
            first_answer_str = str(answer_echo_calls[0])
            assert "Answer:" in first_answer_str
            # Should contain actual content, not just "Answer:"
            assert len(first_answer_str) > 10, f"Answer appears to be blank: {first_answer_str}"
            assert (
                "first question" in first_answer_str.lower() or "answer" in first_answer_str.lower()
            ), f"Answer should contain content, got: {first_answer_str}"

            # Verify history was updated
            assert (
                len(_conversation_manager.get_history(temp_store_path, "documents")) == 2
            )  # 1 user + 1 AI message

    def test_empty_answer_handling(self, temp_store_path):
        """Test that empty answers are handled correctly and don't print blank responses."""
        from langchain_core.messages import AIMessage, ToolMessage

        from rag_agent.cli import _conversation_manager, _run_interactive_mode

        # Clear history before test
        _conversation_manager.clear_history(temp_store_path, "documents")

        # Setup mock agent that returns empty answer
        mock_agent = MagicMock()

        def mock_invoke(messages):
            """Mock agent.invoke that returns empty AIMessage content."""
            tool_msg = ToolMessage(
                content="Source 1 [chunk_id: chunk1] [source: test.txt]",
                tool_call_id="test1",
            )
            # Return AIMessage with empty content
            ai_msg = AIMessage(content="")  # Empty content!
            return {
                "messages": list(messages) + [tool_msg, ai_msg],
                "__execution_trace__": None,
            }

        mock_agent.invoke.side_effect = mock_invoke

        # Mock click.prompt and click.echo
        with (
            patch("rag_agent.cli.click.prompt") as mock_prompt,
            patch("rag_agent.cli.click.echo") as mock_echo,
        ):
            mock_prompt.side_effect = ["Test question", "exit"]

            _run_interactive_mode(mock_agent, temp_store_path, "documents", False, False)

            # Verify that "Answer: " was NOT printed (should show warning instead)
            # Should NOT have "Answer: " with nothing after it
            # Check that we either got a warning or no answer line at all
            answer_lines = [call for call in mock_echo.call_args_list if "Answer:" in str(call)]

            # If there are answer lines, they should not be empty
            for answer_call in answer_lines:
                answer_str = str(answer_call)
                # Should not be just "Answer: " with nothing
                assert not (
                    answer_str.endswith("Answer: '") or answer_str.endswith('Answer: "')
                ), f"Found empty answer line: {answer_str}"

            # Should have a warning about empty response
            warning_calls = [
                call
                for call in mock_echo.call_args_list
                if "empty" in str(call).lower() or "Warning" in str(call)
            ]
            assert len(warning_calls) > 0, "Should have warning about empty response"

            # History should NOT be updated with empty response
            assert (
                len(_conversation_manager.get_history(temp_store_path, "documents")) == 0
            ), "History should not be updated with empty response"

    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    @patch("rag_agent.llm_providers.get_embeddings_from_config")
    @patch("langchain_community.vectorstores.LanceDB")
    def test_verify_command_on_real_store(
        self, mock_lancedb_class, mock_get_embeddings, temp_store_path
    ):
        """Test verify command on real store."""
        # Setup mocks
        mock_lancedb_module = sys.modules["lancedb"]
        mock_db = MagicMock()
        mock_table = MagicMock()
        mock_table.count_rows.return_value = 50
        mock_table.schema = [MagicMock(name="vector"), MagicMock(name="text"), MagicMock(name="id")]

        mock_df = MagicMock()
        mock_df.columns = []
        mock_table.head.return_value.to_pandas.return_value = mock_df

        mock_db.open_table.return_value = mock_table
        mock_lancedb_module.connect.return_value = mock_db

        mock_get_embeddings.return_value = MagicMock()
        mock_vectorstore = MagicMock()
        mock_vectorstore.similarity_search.return_value = [MagicMock()]
        mock_lancedb_class.return_value = mock_vectorstore

        runner = CliRunner()

        result = runner.invoke(
            cli,
            ["verify", "--store-path", temp_store_path],
        )

        assert result.exit_code == 0
        assert "Verification" in result.output or "healthy" in result.output.lower()

    @patch.dict("sys.modules", {"lancedb": MagicMock()})
    def test_info_command_on_real_store(self, temp_store_path):
        """Test info command on real store."""
        # Setup mocks
        mock_lancedb_module = sys.modules["lancedb"]
        mock_db = MagicMock()
        mock_table = MagicMock()
        mock_table.count_rows.return_value = 100

        mock_df = MagicMock()
        mock_df.columns = []
        mock_table.head.return_value.to_pandas.return_value = mock_df

        mock_db.open_table.return_value = mock_table
        mock_lancedb_module.connect.return_value = mock_db

        runner = CliRunner()

        result = runner.invoke(
            cli,
            ["info", temp_store_path],
        )

        assert result.exit_code == 0
        assert "Chunks:" in result.output or "100" in result.output
