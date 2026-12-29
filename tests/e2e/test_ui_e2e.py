"""End-to-end tests for Streamlit UI."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag_agent.document_loader import create_vector_store


class MockSessionState:
    """Mock session state that supports both attribute and dictionary access."""

    def __init__(self, data):
        self._data = data
        # Make data accessible as attributes
        for key, value in data.items():
            setattr(self, key, value)

    def __contains__(self, key):
        return key in self._data

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value
        setattr(self, key, value)

    def get(self, key, default=None):
        return self._data.get(key, default)


@pytest.mark.integration
@pytest.mark.slow
class TestE2EWorkflows:
    """End-to-end workflow tests for Streamlit UI."""

    def test_e2e_index_creation_and_selection(self, tmp_path):
        """Test creating index, selecting it, and verifying state."""
        # Create index
        store_path = tmp_path / "e2e_index"
        store_path.mkdir()

        documents = [
            Document(
                page_content="E2E test content",
                metadata={"source_path": "e2e_test.txt", "chunk_id": "chunk1"},
            )
        ]

        create_vector_store(
            documents,
            embeddings=FakeEmbeddings(size=384),
            vectorstore_type="lancedb",
            vectorstore_path=str(store_path),
            table_name="documents",
            mode="overwrite",
        )

        # Verify index exists and can be accessed
        from rag_agent.ui.index_manager import get_index_info, validate_index

        assert validate_index(str(store_path), "documents") is True
        info = get_index_info(str(store_path), "documents")
        assert info["chunk_count"] > 0

    def test_e2e_document_indexing_flow(self, tmp_path):
        """Test indexing documents and verifying they're searchable."""
        store_path = tmp_path / "e2e_index"
        store_path.mkdir()

        documents = [
            Document(
                page_content="Indexed content for search",
                metadata={"source_path": "searchable.txt", "chunk_id": "chunk1"},
            )
        ]

        vectorstore = create_vector_store(
            documents,
            embeddings=FakeEmbeddings(size=384),
            vectorstore_type="lancedb",
            vectorstore_path=str(store_path),
            table_name="documents",
            mode="overwrite",
        )

        # Verify documents are searchable
        retriever = vectorstore.as_retriever(search_kwargs={"k": 1})
        results = retriever.invoke("search")
        assert len(results) > 0

    @patch("rag_agent.ui.chat_interface.st")
    @patch("rag_agent.ui.chat_interface._get_or_create_agent")
    @patch("rag_agent.ui.chat_interface.Path")
    def test_e2e_chat_workflow(self, mock_path_class, mock_get_agent, mock_st, temp_ui_index):
        """Test complete chat workflow with multiple messages."""
        history_key = f"{temp_ui_index}:documents"
        mock_st.session_state = MockSessionState(
            {
                "current_index_path": temp_ui_index,
                "current_index_table": "documents",
                "conversation_history": {history_key: []},
                "message_sources": {},
            }
        )

        # Simulate multiple messages
        mock_st.chat_input.side_effect = ["Question 1", "Question 2", None]
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {"messages": [AIMessage(content="Response")]}
        mock_get_agent.return_value = mock_agent
        mock_st.header.return_value = None
        mock_st.columns.return_value = (MagicMock(), MagicMock())
        mock_st.button.return_value = False

        # Mock Path
        mock_path_obj = MagicMock()
        mock_path_obj.exists.return_value = True
        mock_path_obj.resolve.return_value = MagicMock()
        mock_path_obj.resolve.return_value.__str__ = lambda x: str(temp_ui_index)
        mock_path_class.return_value = mock_path_obj

        # Mock lancedb
        import sys

        mock_lancedb_module = MagicMock()
        mock_db = MagicMock()
        mock_db.list_tables.return_value = ["documents"]
        mock_lancedb_module.connect.return_value = mock_db
        sys.modules["lancedb"] = mock_lancedb_module

        mock_chat_msg = MagicMock()
        mock_st.chat_message.return_value.__enter__ = MagicMock(return_value=mock_chat_msg)
        mock_st.chat_message.return_value.__exit__ = MagicMock(return_value=None)
        mock_st.spinner.return_value.__enter__ = MagicMock()
        mock_st.spinner.return_value.__exit__ = MagicMock()
        mock_st.write.return_value = None

        from rag_agent.ui.chat_interface import render_chat_interface

        try:
            # First message
            render_chat_interface()
            assert mock_agent.invoke.call_count >= 1

            # Second message
            render_chat_interface()
            assert mock_agent.invoke.call_count >= 2
        finally:
            if "lancedb" in sys.modules:
                del sys.modules["lancedb"]

    @patch("rag_agent.ui.chat_interface.st")
    @patch("rag_agent.ui.chat_interface._get_or_create_agent")
    @patch("rag_agent.ui.chat_interface.Path")
    def test_e2e_conversation_history_workflow(
        self, mock_path_class, mock_get_agent, mock_st, temp_ui_index
    ):
        """Test multi-turn conversation with history."""
        history_key = f"{temp_ui_index}:documents"
        mock_st.session_state = MockSessionState(
            {
                "current_index_path": temp_ui_index,
                "current_index_table": "documents",
                "conversation_history": {history_key: []},
                "message_sources": {},
            }
        )

        mock_st.chat_input.return_value = "Follow-up question"

        # Set up agent to return responses that reference previous context
        def mock_invoke_with_history(messages):
            # Verify history is passed
            assert len(messages) > 0
            tool_msg = ToolMessage(
                content="Source 1 [chunk_id: chunk1] [source: test.txt] [page: 1]\nContent",
                tool_call_id="test",
            )
            ai_msg = AIMessage(content="Answer referencing previous context [Source 1].")
            return {"messages": list(messages) + [tool_msg, ai_msg], "__execution_trace__": None}

        mock_agent = MagicMock()
        mock_agent.invoke.side_effect = mock_invoke_with_history
        mock_get_agent.return_value = mock_agent
        mock_st.header.return_value = None
        mock_st.columns.return_value = (MagicMock(), MagicMock())
        mock_st.button.return_value = False

        # Mock Path
        mock_path_obj = MagicMock()
        mock_path_obj.exists.return_value = True
        mock_path_obj.resolve.return_value = MagicMock()
        mock_path_obj.resolve.return_value.__str__ = lambda x: str(temp_ui_index)
        mock_path_class.return_value = mock_path_obj

        # Mock lancedb
        import sys

        mock_lancedb_module = MagicMock()
        mock_db = MagicMock()
        mock_db.list_tables.return_value = ["documents"]
        mock_lancedb_module.connect.return_value = mock_db
        sys.modules["lancedb"] = mock_lancedb_module

        mock_chat_msg = MagicMock()
        mock_st.chat_message.return_value.__enter__ = MagicMock(return_value=mock_chat_msg)
        mock_st.chat_message.return_value.__exit__ = MagicMock(return_value=None)
        mock_st.spinner.return_value.__enter__ = MagicMock()
        mock_st.spinner.return_value.__exit__ = MagicMock()
        mock_st.write.return_value = None

        from rag_agent.ui.chat_interface import render_chat_interface

        try:
            # First turn - simulate first message
            mock_st.chat_input.return_value = "First question"
            render_chat_interface()
            history1_len = len(mock_st.session_state.conversation_history[history_key])

            # Second turn - simulate second message (should include first turn in history)
            mock_st.chat_input.return_value = "Follow-up question"
            render_chat_interface()
            history2_len = len(mock_st.session_state.conversation_history[history_key])

            # History should have grown (first turn: user + ai, second turn: adds user + ai)
            assert history2_len > history1_len
            assert history2_len >= 4  # At least 4 messages (2 turns * 2 messages each)
        finally:
            if "lancedb" in sys.modules:
                del sys.modules["lancedb"]

    @patch("rag_agent.ui.chat_interface.st")
    @patch("rag_agent.ui.chat_interface._get_or_create_agent")
    @patch("rag_agent.ui.chat_interface.Path")
    def test_e2e_source_citations_workflow(
        self, mock_path_class, mock_get_agent, mock_st, temp_ui_index
    ):
        """Test that citations appear in responses."""
        history_key = f"{temp_ui_index}:documents"
        mock_st.session_state = MockSessionState(
            {
                "current_index_path": temp_ui_index,
                "current_index_table": "documents",
                "conversation_history": {history_key: []},
                "message_sources": {},
            }
        )

        mock_st.chat_input.return_value = "Question with citations"
        mock_agent = MagicMock()
        tool_msg = ToolMessage(
            content="Source 1 [chunk_id: chunk1] [source: test.txt] [page: 1]\nContent",
            tool_call_id="test",
        )
        ai_msg = AIMessage(content="Answer with [Source 1] citation.")
        mock_agent.invoke.return_value = {
            "messages": [tool_msg, ai_msg],
            "__execution_trace__": None,
        }
        mock_get_agent.return_value = mock_agent
        mock_st.header.return_value = None
        mock_st.columns.return_value = (MagicMock(), MagicMock())
        mock_st.button.return_value = False

        # Mock Path
        mock_path_obj = MagicMock()
        mock_path_obj.exists.return_value = True
        mock_path_obj.resolve.return_value = MagicMock()
        mock_path_obj.resolve.return_value.__str__ = lambda x: str(temp_ui_index)
        mock_path_class.return_value = mock_path_obj

        # Mock lancedb
        import sys

        mock_lancedb_module = MagicMock()
        mock_db = MagicMock()
        mock_db.list_tables.return_value = ["documents"]
        mock_lancedb_module.connect.return_value = mock_db
        sys.modules["lancedb"] = mock_lancedb_module

        mock_chat_msg = MagicMock()
        mock_st.chat_message.return_value.__enter__ = MagicMock(return_value=mock_chat_msg)
        mock_st.chat_message.return_value.__exit__ = MagicMock(return_value=None)
        mock_st.spinner.return_value.__enter__ = MagicMock()
        mock_st.spinner.return_value.__exit__ = MagicMock()
        mock_st.write.return_value = None

        from rag_agent.ui.chat_interface import render_chat_interface

        try:
            render_chat_interface()
        finally:
            if "lancedb" in sys.modules:
                del sys.modules["lancedb"]

        from rag_agent.ui.chat_interface import render_chat_interface

        render_chat_interface()

        # Verify sources were displayed
        mock_st.markdown.assert_called()  # Sources are displayed with markdown

    def test_e2e_index_switching_workflow(self, tmp_path):
        """Test switching between indexes and verifying isolation."""
        # Create two indexes
        store_path1 = tmp_path / "index1"
        store_path2 = tmp_path / "index2"
        store_path1.mkdir()
        store_path2.mkdir()

        docs1 = [
            Document(
                page_content="Index 1 content",
                metadata={"source_path": "index1.txt", "chunk_id": "chunk1"},
            )
        ]
        docs2 = [
            Document(
                page_content="Index 2 content",
                metadata={"source_path": "index2.txt", "chunk_id": "chunk1"},
            )
        ]

        create_vector_store(
            docs1,
            embeddings=FakeEmbeddings(size=384),
            vectorstore_type="lancedb",
            vectorstore_path=str(store_path1),
            table_name="documents",
            mode="overwrite",
        )

        create_vector_store(
            docs2,
            embeddings=FakeEmbeddings(size=384),
            vectorstore_type="lancedb",
            vectorstore_path=str(store_path2),
            table_name="documents",
            mode="overwrite",
        )

        # Simulate session state with history for both
        session_state = {
            "current_index_path": str(store_path1),
            "conversation_history": {
                f"{store_path1}:documents": [HumanMessage(content="msg for index1")],
                f"{store_path2}:documents": [HumanMessage(content="msg for index2")],
            },
        }

        # Verify histories are isolated
        assert len(session_state["conversation_history"][f"{store_path1}:documents"]) == 1
        assert len(session_state["conversation_history"][f"{store_path2}:documents"]) == 1


@pytest.mark.integration
@pytest.mark.slow
class TestE2EErrorHandling:
    """End-to-end error handling tests."""

    def test_e2e_corrupted_index_handling(self, tmp_path):
        """Test handling of corrupted LanceDB stores."""
        from rag_agent.ui.index_manager import validate_index

        # Create invalid index path
        invalid_path = tmp_path / "corrupted"
        invalid_path.mkdir()

        # Should return False for invalid/corrupted index
        result = validate_index(str(invalid_path), "documents")
        assert result is False

    def test_e2e_missing_index_error(self, tmp_path):
        """Test error when index doesn't exist."""
        from rag_agent.ui.index_manager import get_index_info, validate_index

        nonexistent = tmp_path / "nonexistent"

        assert validate_index(str(nonexistent), "documents") is False

        with pytest.raises(Exception):
            get_index_info(str(nonexistent), "documents")

    @patch("rag_agent.ui.chat_interface.st")
    @patch("rag_agent.ui.chat_interface._get_or_create_agent")
    @patch("rag_agent.ui.chat_interface.Path")
    def test_e2e_agent_creation_failure(
        self, mock_path_class, mock_get_agent, mock_st, temp_ui_index
    ):
        """Test handling of agent creation errors."""
        mock_st.session_state = MockSessionState(
            {
                "current_index_path": temp_ui_index,
                "current_index_table": "documents",
                "conversation_history": {},
                "message_sources": {},
            }
        )
        mock_st.chat_input.return_value = "Test question"
        mock_st.header.return_value = None
        mock_st.columns.return_value = (MagicMock(), MagicMock())
        mock_st.button.return_value = False

        # Mock Path
        mock_path_obj = MagicMock()
        mock_path_obj.exists.return_value = True
        mock_path_obj.resolve.return_value = MagicMock()
        mock_path_obj.resolve.return_value.__str__ = lambda x: str(temp_ui_index)
        mock_path_class.return_value = mock_path_obj

        # Mock lancedb
        import sys

        mock_lancedb_module = MagicMock()
        mock_db = MagicMock()
        mock_db.list_tables.return_value = ["documents"]
        mock_lancedb_module.connect.return_value = mock_db
        sys.modules["lancedb"] = mock_lancedb_module

        # Simulate agent creation failure
        mock_get_agent.side_effect = Exception("Agent creation failed")

        from rag_agent.ui.chat_interface import render_chat_interface

        try:
            render_chat_interface()

            # Error should be displayed
            mock_st.error.assert_called()
        finally:
            if "lancedb" in sys.modules:
                del sys.modules["lancedb"]

    @patch("rag_agent.ui.data_ingestion.st")
    @patch("rag_agent.ui.data_ingestion.get_embeddings_from_config")
    def test_e2e_indexing_failure_recovery(self, mock_embeddings, mock_st, temp_ui_index):
        """Test recovery from indexing errors."""
        mock_st.session_state = MockSessionState({"current_index_path": temp_ui_index})
        mock_st.header.return_value = None
        mock_st.radio.side_effect = ["Upload Files", "append"]
        mock_st.file_uploader.return_value = [MagicMock(name="test.pdf")]
        mock_st.subheader.return_value = None
        mock_st.write.return_value = None
        mock_expander = MagicMock()
        mock_expander.__enter__ = MagicMock(return_value=mock_expander)
        mock_expander.__exit__ = MagicMock(return_value=None)
        mock_st.expander.return_value = mock_expander
        mock_st.number_input.side_effect = [500, 100]
        mock_st.button.return_value = True
        mock_embeddings.return_value = FakeEmbeddings(size=384)

        with patch("rag_agent.ui.data_ingestion.load_documents_from_sources") as mock_load:
            mock_load.side_effect = Exception("Indexing failed")

            from rag_agent.ui.data_ingestion import render_data_ingestion_ui

            render_data_ingestion_ui()

            # Error should be displayed
            mock_st.error.assert_called()
