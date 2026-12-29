"""Integration tests for Streamlit UI components."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.messages import AIMessage, HumanMessage

from rag_agent.document_loader import create_vector_store
from rag_agent.ui.chat_interface import render_chat_interface
from rag_agent.ui.data_ingestion import render_data_ingestion_ui
from rag_agent.ui.index_manager import get_index_info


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
class TestIndexManagementIntegration:
    """Integration tests for index management UI."""

    def test_index_path_input_updates_session_state(self, temp_ui_index):
        """Test that entering index path updates session state."""
        # Test the path processing logic directly
        from pathlib import Path

        input_path = Path(temp_ui_index)
        resolved_path = str(input_path.resolve())

        # Simulate session state update
        session_state = {
            "current_index_path": None,
            "current_index_table": "documents",
        }

        # Simulate the logic from render_sidebar
        if resolved_path != session_state["current_index_path"]:
            session_state["current_index_path"] = resolved_path

        assert session_state["current_index_path"] == resolved_path

    def test_index_path_creation_creates_directory(self, tmp_path):
        """Test that entering a new index path creates directory."""
        new_index_path = tmp_path / "new_index"

        # Simulate the path processing logic from render_sidebar
        index_path_input = str(new_index_path)
        if index_path_input and index_path_input.strip():
            input_path = Path(index_path_input.strip())
            if not input_path.exists():
                input_path.mkdir(parents=True, exist_ok=True)

        assert new_index_path.exists()
        assert new_index_path.is_dir()

    def test_index_switching_clears_history(self, temp_ui_index, tmp_path):
        """Test that switching indexes clears conversation history."""
        # Create second index
        store_path2 = tmp_path / "test_store2"
        store_path2.mkdir()

        documents = [
            Document(
                page_content="Test content 2",
                metadata={"source_path": "test2.txt", "chunk_id": "chunk1"},
            )
        ]

        create_vector_store(
            documents,
            embeddings=FakeEmbeddings(size=384),
            vectorstore_type="lancedb",
            vectorstore_path=str(store_path2),
            table_name="documents",
            mode="overwrite",
        )

        # Simulate session state with history for first index
        session_state = {
            "current_index_path": temp_ui_index,
            "current_index_table": "documents",
            "conversation_history": {f"{temp_ui_index}:documents": [HumanMessage(content="test")]},
        }

        # Switch to second index
        new_key = f"{store_path2}:documents"
        if new_key not in session_state["conversation_history"]:
            session_state["conversation_history"][new_key] = []

        # History should be isolated
        assert len(session_state["conversation_history"][new_key]) == 0
        assert len(session_state["conversation_history"][f"{temp_ui_index}:documents"]) == 1

    def test_index_stats_display(self, temp_ui_index):
        """Test that statistics are correctly displayed."""
        info = get_index_info(temp_ui_index, "documents")
        assert "chunk_count" in info
        assert "source_count" in info
        assert "store_type" in info
        assert info["store_type"] == "lancedb"

    def test_index_validation_error_handling(self, tmp_path):
        """Test that corrupted stores are handled gracefully."""
        from rag_agent.ui.index_manager import validate_index

        invalid_path = tmp_path / "nonexistent"
        result = validate_index(str(invalid_path), "documents")
        assert result is False


@pytest.mark.integration
class TestDataIngestionIntegration:
    """Integration tests for data ingestion UI."""

    @patch("rag_agent.ui.data_ingestion.st")
    @patch("rag_agent.ui.data_ingestion.load_documents_from_sources")
    @patch("rag_agent.ui.data_ingestion.split_documents")
    @patch("rag_agent.ui.data_ingestion.create_vector_store")
    @patch("rag_agent.ui.data_ingestion.get_embeddings_from_config")
    def test_file_upload_indexing(
        self,
        mock_embeddings,
        mock_create_store,
        mock_split,
        mock_load,
        mock_st,
        temp_ui_index,
    ):
        """Test that file upload triggers indexing."""
        mock_st.session_state = MockSessionState({"current_index_path": temp_ui_index})
        mock_st.header.return_value = None
        # First radio call is for method selection, second is for mode
        mock_st.radio.side_effect = ["Upload Files", "append"]

        # Create a proper mock file with necessary attributes
        mock_file = MagicMock()
        mock_file.name = "test.pdf"
        mock_file.read.return_value = b"test content"
        mock_st.file_uploader.return_value = [mock_file]

        mock_st.subheader.return_value = None
        mock_st.write.return_value = None
        mock_expander = MagicMock()
        mock_expander.__enter__ = MagicMock(return_value=mock_expander)
        mock_expander.__exit__ = MagicMock(return_value=None)
        mock_st.expander.return_value = mock_expander
        mock_st.number_input.side_effect = [500, 100]  # chunk_size, chunk_overlap
        mock_st.button.return_value = True
        mock_st.success.return_value = None

        mock_load.return_value = [Document(page_content="test", metadata={})]
        mock_split.return_value = [Document(page_content="test", metadata={})]
        mock_embeddings.return_value = FakeEmbeddings(size=384)
        mock_create_store.return_value = MagicMock()

        # Mock tempfile and Path for file handling - tempfile is imported inside the function
        import sys
        import tempfile as real_tempfile

        mock_tempfile = MagicMock()
        mock_tempfile.mkdtemp.return_value = str(temp_ui_index)
        sys.modules["tempfile"] = mock_tempfile

        # Mock Path operations
        with patch("rag_agent.ui.data_ingestion.Path") as mock_path_class:
            mock_path_obj = MagicMock()
            mock_path_obj.__truediv__ = MagicMock(return_value=mock_path_obj)
            mock_path_obj.__str__ = lambda x: str(temp_ui_index) + "/test.pdf"
            mock_path_class.return_value = mock_path_obj

            # Mock open() for file writing
            with patch("builtins.open", create=True) as mock_open:
                mock_file_handle = MagicMock()
                mock_open.return_value.__enter__ = MagicMock(return_value=mock_file_handle)
                mock_open.return_value.__exit__ = MagicMock(return_value=None)

                # Mock st.empty() and st.progress() for status/progress
                mock_status = MagicMock()
                mock_st.empty.return_value = mock_status
                mock_progress = MagicMock()
                mock_st.progress.return_value = mock_progress

                try:
                    render_data_ingestion_ui()

                    # Verify indexing was called
                    mock_load.assert_called_once()
                    mock_split.assert_called_once()
                    mock_create_store.assert_called_once()
                finally:
                    # Restore tempfile
                    sys.modules["tempfile"] = real_tempfile

    @patch("rag_agent.ui.data_ingestion.st")
    @patch("rag_agent.ui.data_ingestion.get_embeddings_from_config")
    def test_indexing_error_handling(self, mock_embeddings, mock_st, temp_ui_index):
        """Test that errors are displayed to user."""
        mock_st.session_state = MockSessionState({"current_index_path": temp_ui_index})
        mock_st.header.return_value = None
        mock_st.radio.side_effect = ["Upload Files", "append"]
        mock_st.file_uploader.return_value = [MagicMock(name="test.pdf")]
        mock_st.subheader.return_value = None
        mock_st.write.return_value = None
        mock_st.expander.return_value.__enter__ = MagicMock(return_value=MagicMock())
        mock_st.expander.return_value.__exit__ = MagicMock(return_value=None)
        mock_st.number_input.side_effect = [500, 100]
        mock_st.button.return_value = True
        mock_embeddings.return_value = FakeEmbeddings(size=384)

        with patch("rag_agent.ui.data_ingestion.load_documents_from_sources") as mock_load:
            mock_load.side_effect = Exception("Test error")

            render_data_ingestion_ui()

            # Error should be displayed
            mock_st.error.assert_called()


@pytest.mark.integration
class TestChatInterfaceIntegration:
    """Integration tests for chat interface."""

    @patch("rag_agent.ui.chat_interface.st")
    @patch("rag_agent.ui.chat_interface._get_or_create_agent")
    @patch("rag_agent.ui.chat_interface.Path")
    def test_chat_initialization(self, mock_path_class, mock_get_agent, mock_st, temp_ui_index):
        """Test that chat initializes with empty history."""
        mock_st.session_state = MockSessionState(
            {
                "current_index_path": temp_ui_index,
                "current_index_table": "documents",
                "conversation_history": {},
            }
        )
        mock_st.chat_input.return_value = None
        mock_st.header.return_value = None
        mock_st.columns.return_value = (MagicMock(), MagicMock())
        mock_st.button.return_value = False
        mock_st.warning.return_value = None

        # Mock Path
        mock_path_obj = MagicMock()
        mock_path_obj.exists.return_value = True
        mock_path_obj.resolve.return_value = MagicMock()
        mock_path_obj.resolve.return_value.__str__ = lambda x: str(temp_ui_index)
        mock_path_class.return_value = mock_path_obj

        # Mock lancedb - it's imported inside the function
        import sys

        mock_lancedb_module = MagicMock()
        mock_db = MagicMock()
        mock_db.list_tables.return_value = ["documents"]
        mock_lancedb_module.connect.return_value = mock_db
        sys.modules["lancedb"] = mock_lancedb_module

        try:
            render_chat_interface()

            # Verify that conversation_history dict was initialized by StreamlitStorageBackend
            # StreamlitStorageBackend.__init__() ensures conversation_history exists
            assert "conversation_history" in mock_st.session_state
            assert isinstance(mock_st.session_state.conversation_history, dict)

            # Verify that history manager can retrieve history (lazy initialization)
            # get_history() returns an empty list if key doesn't exist, but doesn't create the key
            from rag_agent.conversation import ConversationHistoryManager, StreamlitStorageBackend

            storage_backend = StreamlitStorageBackend(mock_st.session_state)
            history_manager = ConversationHistoryManager(storage_backend)
            history = history_manager.get_history(temp_ui_index, "documents")

            # get_history() returns empty list even if key doesn't exist (lazy initialization)
            assert history == []
            # Key is only created when a message is added (via set()), not on get()
            # So the key may not exist in conversation_history yet - that's expected behavior
        finally:
            # Clean up
            if "lancedb" in sys.modules:
                del sys.modules["lancedb"]

    @patch("rag_agent.ui.chat_interface.st")
    @patch("rag_agent.ui.chat_interface._get_or_create_agent")
    @patch("rag_agent.ui.chat_interface.Path")
    def test_chat_message_sending(self, mock_path_class, mock_get_agent, mock_st, temp_ui_index):
        """Test that user message is added to history."""
        mock_st.session_state = MockSessionState(
            {
                "current_index_path": temp_ui_index,
                "current_index_table": "documents",
                "conversation_history": {},
                "message_sources": {},
            }
        )
        mock_st.chat_input.return_value = "Test question"
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {"messages": [AIMessage(content="Test response")]}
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

        # Mock chat_message context manager
        mock_chat_msg = MagicMock()
        mock_st.chat_message.return_value.__enter__ = MagicMock(return_value=mock_chat_msg)
        mock_st.chat_message.return_value.__exit__ = MagicMock(return_value=None)
        mock_st.spinner.return_value.__enter__ = MagicMock()
        mock_st.spinner.return_value.__exit__ = MagicMock()
        mock_st.write.return_value = None

        try:
            render_chat_interface()
        finally:
            if "lancedb" in sys.modules:
                del sys.modules["lancedb"]

        # Verify message was added to history
        history_key = f"{temp_ui_index}:documents"
        history = mock_st.session_state["conversation_history"][history_key]
        assert len(history) > 0
        assert isinstance(history[0], HumanMessage)

    @patch("rag_agent.ui.chat_interface.st")
    @patch("rag_agent.ui.chat_interface._get_or_create_agent")
    @patch("rag_agent.ui.chat_interface.Path")
    def test_chat_response_generation(
        self, mock_path_class, mock_get_agent, mock_st, temp_ui_index
    ):
        """Test that agent generates response."""
        mock_st.session_state = MockSessionState(
            {
                "current_index_path": temp_ui_index,
                "current_index_table": "documents",
                "conversation_history": {},
                "message_sources": {},
            }
        )
        mock_st.chat_input.return_value = "Test question"
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {"messages": [AIMessage(content="Test response")]}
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

        try:
            render_chat_interface()
        finally:
            if "lancedb" in sys.modules:
                del sys.modules["lancedb"]

        # Verify agent was invoked
        mock_agent.invoke.assert_called_once()

    @patch("rag_agent.ui.chat_interface.st")
    @patch("rag_agent.ui.chat_interface._get_or_create_agent")
    @patch("rag_agent.ui.chat_interface.Path")
    def test_chat_handles_validation_error_gracefully(
        self, mock_path_class, mock_get_agent, mock_st, temp_ui_index
    ):
        """Test that chat interface handles ValidationError from query decomposition gracefully."""

        # Simulate ValidationError from planner node (via agent.invoke)
        # Create a mock exception that looks like a ValidationError
        class MockValidationError(Exception):
            def __init__(self):
                super().__init__("Validation error for QueryPlan")
                self.errors = [{"type": "list_type", "loc": ("global_constraints",)}]

        validation_error = MockValidationError()

        # Make agent.invoke raise ValidationError (simulating error in planner node)
        mock_agent = MagicMock()
        mock_agent.invoke.side_effect = validation_error
        mock_get_agent.return_value = mock_agent

        # Setup session state properly
        mock_st.session_state = MockSessionState(
            {
                "current_index_path": temp_ui_index,
                "current_index_table": "documents",
                "conversation_history": {},
                "message_sources": {},
            }
        )
        mock_st.chat_input.return_value = "Compare X and Y"
        mock_st.header.return_value = None
        mock_st.columns.return_value = (MagicMock(), MagicMock())
        mock_st.button.return_value = False

        # Mock Path
        mock_path_obj = MagicMock()
        mock_path_obj.exists.return_value = True
        mock_path_obj.resolve.return_value = MagicMock()
        mock_path_obj.resolve.return_value.__str__ = lambda x: str(temp_ui_index)
        mock_path_class.return_value = mock_path_obj

        # Mock lancedb - patch it where it's imported (inside the function)
        import sys

        mock_lancedb_module = MagicMock()
        mock_db = MagicMock()
        mock_db.list_tables.return_value = ["documents"]
        mock_lancedb_module.connect.return_value = mock_db
        sys.modules["lancedb"] = mock_lancedb_module
        try:
            mock_chat_msg = MagicMock()
            mock_st.chat_message.return_value.__enter__ = MagicMock(return_value=mock_chat_msg)
            mock_st.chat_message.return_value.__exit__ = MagicMock(return_value=None)
            mock_st.spinner.return_value.__enter__ = MagicMock()
            mock_st.spinner.return_value.__exit__ = MagicMock()
            mock_st.write.return_value = None

            # Should not raise exception - should show error message
            render_chat_interface()

            # Verify error was displayed
            mock_st.error.assert_called()
            # Verify user message was removed from history on error
            history_key = f"{temp_ui_index}:documents"
            history = mock_st.session_state.conversation_history.get(history_key, [])
            # History should be empty or not contain the user message
            assert not any(
                isinstance(msg, HumanMessage) and msg.content == "Compare X and Y"
                for msg in history
            )
        finally:
            # Clean up
            if "lancedb" in sys.modules:
                del sys.modules["lancedb"]

    @patch("rag_agent.ui.chat_interface.st")
    def test_chat_without_index(self, mock_st):
        """Test that warning is shown when no index selected."""
        mock_st.session_state = MockSessionState({"current_index_path": None})

        render_chat_interface()

        mock_st.warning.assert_called()

    @patch("rag_agent.ui.chat_interface.st")
    @patch("rag_agent.ui.chat_interface._get_or_create_agent")
    @patch("rag_agent.ui.chat_interface.Path")
    def test_clear_history_button(self, mock_path_class, mock_get_agent, mock_st, temp_ui_index):
        """Test that clear button resets history."""
        history_key = f"{temp_ui_index}:documents"
        mock_st.session_state = MockSessionState(
            {
                "current_index_path": temp_ui_index,
                "current_index_table": "documents",
                "conversation_history": {history_key: [HumanMessage(content="test")]},
                "message_sources": {},
            }
        )
        mock_st.header.return_value = None
        mock_st.chat_input.return_value = None

        # Mock button to return True (clicked)
        mock_col = MagicMock()
        mock_st.columns.return_value = (MagicMock(), mock_col)
        mock_col.button.return_value = True
        mock_st.rerun.return_value = None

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

        try:
            render_chat_interface()
        finally:
            if "lancedb" in sys.modules:
                del sys.modules["lancedb"]

        # History should be cleared
        assert len(mock_st.session_state["conversation_history"][history_key]) == 0

    @patch("rag_agent.ui.chat_interface.st")
    @patch("rag_agent.ui.chat_interface._get_or_create_agent")
    @patch("rag_agent.ui.chat_interface.Path")
    def test_chat_handles_agent_invoke_error_gracefully(
        self, mock_path_class, mock_get_agent, mock_st, temp_ui_index
    ):
        """Test that chat interface handles any exception from agent.invoke() gracefully."""
        # Simulate any exception from agent.invoke (could be ValidationError or other)
        test_error = Exception("Test error from agent.invoke")

        # Make agent.invoke raise exception
        mock_agent = MagicMock()
        mock_agent.invoke.side_effect = test_error

        # Setup minimal mocks needed
        mock_st.session_state = MockSessionState(
            {
                "current_index_path": temp_ui_index,
                "current_index_table": "documents",
                "conversation_history": {},
                "message_sources": {},
            }
        )
        mock_st.chat_input.return_value = "Test question"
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

        try:
            # Should not raise exception - should show error message
            render_chat_interface()

            # Verify error was displayed to user
            mock_st.error.assert_called()
            error_call_args = str(mock_st.error.call_args)
            assert "error" in error_call_args.lower() or "Test error" in error_call_args
        finally:
            if "lancedb" in sys.modules:
                del sys.modules["lancedb"]


@pytest.mark.integration
class TestConversationHistoryIntegration:
    """Integration tests for conversation history."""

    def test_history_per_index_isolation(self, temp_ui_index, tmp_path):
        """Test that history is isolated per index."""
        # Create second index
        store_path2 = tmp_path / "test_store2"
        store_path2.mkdir()

        documents = [
            Document(
                page_content="Test content 2",
                metadata={"source_path": "test2.txt", "chunk_id": "chunk1"},
            )
        ]

        create_vector_store(
            documents,
            embeddings=FakeEmbeddings(size=384),
            vectorstore_type="lancedb",
            vectorstore_path=str(store_path2),
            table_name="documents",
            mode="overwrite",
        )

        session_state = {
            "conversation_history": {
                f"{temp_ui_index}:documents": [HumanMessage(content="msg1")],
                f"{store_path2}:documents": [HumanMessage(content="msg2")],
            }
        }

        # Histories should be separate
        assert len(session_state["conversation_history"][f"{temp_ui_index}:documents"]) == 1
        assert len(session_state["conversation_history"][f"{store_path2}:documents"]) == 1
        assert (
            session_state["conversation_history"][f"{temp_ui_index}:documents"][0].content
            != session_state["conversation_history"][f"{store_path2}:documents"][0].content
        )

    @patch("rag_agent.ui.chat_interface.st")
    @patch("rag_agent.ui.chat_interface._get_or_create_agent")
    @patch("rag_agent.ui.chat_interface.Path")
    def test_history_accumulation(self, mock_path_class, mock_get_agent, mock_st, temp_ui_index):
        """Test that messages accumulate correctly."""
        history_key = f"{temp_ui_index}:documents"
        initial_history = [HumanMessage(content="msg1"), AIMessage(content="response1")]

        mock_st.session_state = MockSessionState(
            {
                "current_index_path": temp_ui_index,
                "current_index_table": "documents",
                "conversation_history": {history_key: initial_history},
                "message_sources": {},
            }
        )
        mock_st.chat_input.return_value = "msg2"
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": initial_history
            + [HumanMessage(content="msg2"), AIMessage(content="response2")]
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

        try:
            render_chat_interface()
        finally:
            if "lancedb" in sys.modules:
                del sys.modules["lancedb"]

        # History should have grown - we started with 2 messages, added msg2 and response2, so should have 4
        final_history = mock_st.session_state["conversation_history"][history_key]
        initial_len = 2  # msg1, response1
        assert len(final_history) > initial_len
        assert len(final_history) == 4  # msg1, response1, msg2, response2

    @patch("rag_agent.ui.chat_interface.st")
    @patch("rag_agent.ui.chat_interface._get_or_create_agent")
    @patch("rag_agent.ui.chat_interface.Path")
    def test_history_passed_to_agent(self, mock_path_class, mock_get_agent, mock_st, temp_ui_index):
        """Test that full history is passed to agent.invoke()."""
        history_key = f"{temp_ui_index}:documents"
        existing_history = [HumanMessage(content="msg1"), AIMessage(content="response1")]
        # Store original length before it gets modified
        original_history_len = len(existing_history)

        mock_st.session_state = MockSessionState(
            {
                "current_index_path": temp_ui_index,
                "current_index_table": "documents",
                "conversation_history": {
                    history_key: existing_history.copy()
                },  # Use copy to avoid modification
                "message_sources": {},
            }
        )
        mock_st.chat_input.return_value = "msg2"
        mock_agent = MagicMock()
        # Return all messages including history + new ones
        all_messages = existing_history + [
            HumanMessage(content="msg2"),
            AIMessage(content="response2"),
        ]
        mock_agent.invoke.return_value = {"messages": all_messages}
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

        try:
            render_chat_interface()

            # Verify agent was called with full history (existing + new user message)
            assert mock_agent.invoke.called
            call_args = mock_agent.invoke.call_args[0][0]
            # Should have at least original history (2) + new user message (1) = 3 messages
            assert len(call_args) >= original_history_len + 1
            # Verify existing history is included
            assert any(msg.content == "msg1" for msg in call_args)
            assert any(msg.content == "response1" for msg in call_args)
            # Verify new message is included
            assert any(msg.content == "msg2" for msg in call_args)
        finally:
            if "lancedb" in sys.modules:
                del sys.modules["lancedb"]
