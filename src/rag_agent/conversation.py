"""Common conversation history management for UI and CLI."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, BaseMessage

from .message_utils import content_to_text

if TYPE_CHECKING:
    import streamlit as st


class StorageBackend(ABC):
    """Abstract base class for conversation history storage backends."""

    @abstractmethod
    def get(self, key: str) -> list[BaseMessage]:
        """Get conversation history for a key.

        Args:
            key: History key (typically f"{store_path}:{table_name}").

        Returns:
            List of messages in the conversation history.
        """
        pass

    @abstractmethod
    def set(self, key: str, value: list[BaseMessage]) -> None:
        """Set conversation history for a key.

        Args:
            key: History key (typically f"{store_path}:{table_name}").
            value: List of messages to store.
        """
        pass

    @abstractmethod
    def clear(self, key: str) -> None:
        """Clear conversation history for a key.

        Args:
            key: History key (typically f"{store_path}:{table_name}").
        """
        pass

    @abstractmethod
    def has_key(self, key: str) -> bool:
        """Check if a key exists in storage.

        Args:
            key: History key to check.

        Returns:
            True if key exists, False otherwise.
        """
        pass


class DictStorageBackend(StorageBackend):
    """In-memory dictionary storage backend for CLI."""

    def __init__(self, storage_dict: dict[str, list[BaseMessage]] | None = None):
        """Initialize with a dictionary for storage.

        Args:
            storage_dict: Dictionary to use for storage. If None, creates a new dict.
        """
        self._storage: dict[str, list[BaseMessage]] = storage_dict or {}

    def get(self, key: str) -> list[BaseMessage]:
        """Get conversation history for a key."""
        return self._storage.get(key, []).copy()

    def set(self, key: str, value: list[BaseMessage]) -> None:
        """Set conversation history for a key."""
        self._storage[key] = value.copy()

    def clear(self, key: str) -> None:
        """Clear conversation history for a key."""
        if key in self._storage:
            self._storage[key] = []

    def has_key(self, key: str) -> bool:
        """Check if a key exists in storage."""
        return key in self._storage


class StreamlitStorageBackend(StorageBackend):
    """Streamlit session state storage backend for UI."""

    def __init__(self, session_state: "st.session_state"):
        """Initialize with Streamlit session state.

        Args:
            session_state: Streamlit session state object.
        """
        self._session_state = session_state
        # Initialize conversation_history if it doesn't exist
        if "conversation_history" not in self._session_state:
            self._session_state.conversation_history = {}

    def get(self, key: str) -> list[BaseMessage]:
        """Get conversation history for a key."""
        if "conversation_history" not in self._session_state:
            return []
        return self._session_state.conversation_history.get(key, []).copy()

    def set(self, key: str, value: list[BaseMessage]) -> None:
        """Set conversation history for a key."""
        if "conversation_history" not in self._session_state:
            self._session_state.conversation_history = {}
        self._session_state.conversation_history[key] = value.copy()

    def clear(self, key: str) -> None:
        """Clear conversation history for a key."""
        if "conversation_history" in self._session_state:
            if key in self._session_state.conversation_history:
                self._session_state.conversation_history[key] = []

    def has_key(self, key: str) -> bool:
        """Check if a key exists in storage."""
        if "conversation_history" not in self._session_state:
            return False
        return key in self._session_state.conversation_history


class ConversationHistoryManager:
    """Manages conversation history with pluggable storage backends."""

    def __init__(self, storage_backend: StorageBackend):
        """Initialize with a storage backend.

        Args:
            storage_backend: Storage backend implementation.
        """
        self.storage = storage_backend

    @staticmethod
    def get_history_key(store_path: str, table_name: str) -> str:
        """Generate a consistent history key.

        Args:
            store_path: Path to the vector store.
            table_name: Name of the table.

        Returns:
            History key in format "{store_path}:{table_name}".
        """
        return f"{store_path}:{table_name}"

    def get_history(self, store_path: str, table_name: str) -> list[BaseMessage]:
        """Get conversation history for a store/table.

        Args:
            store_path: Path to the vector store.
            table_name: Name of the table.

        Returns:
            List of messages in the conversation history.
        """
        key = self.get_history_key(store_path, table_name)
        return self.storage.get(key)

    def add_message(self, store_path: str, table_name: str, message: BaseMessage) -> None:
        """Add a message to conversation history.

        Args:
            store_path: Path to the vector store.
            table_name: Name of the table.
            message: Message to add.
        """
        key = self.get_history_key(store_path, table_name)
        history = self.get_history(store_path, table_name)
        history.append(message)
        self.storage.set(key, history)

    def add_messages(self, store_path: str, table_name: str, messages: list[BaseMessage]) -> None:
        """Add multiple messages to conversation history.

        Args:
            store_path: Path to the vector store.
            table_name: Name of the table.
            messages: List of messages to add.
        """
        key = self.get_history_key(store_path, table_name)
        history = self.get_history(store_path, table_name)
        history.extend(messages)
        self.storage.set(key, history)

    def clear_history(self, store_path: str, table_name: str) -> None:
        """Clear conversation history for a store/table.

        Args:
            store_path: Path to the vector store.
            table_name: Name of the table.
        """
        key = self.get_history_key(store_path, table_name)
        self.storage.clear(key)

    @staticmethod
    def extract_new_ai_message(
        result_messages: list[BaseMessage], current_history_len: int
    ) -> AIMessage | None:
        """Extract the new AI message from agent result messages.

        The agent returns all messages (history + new). This method extracts
        only the new AI message that was generated in response to the current query.

        Args:
            result_messages: All messages returned by the agent (history + new).
            current_history_len: Length of current history before adding new user message.
                This should be len(messages) - 1 where messages includes the new user message.

        Returns:
            The new AIMessage if found, None otherwise.
        """
        if not result_messages:
            return None

        # Extract new messages (everything after current history)
        # current_history_len accounts for the fact that we just added the user message
        new_messages = result_messages[current_history_len:]

        # Find the last AIMessage in the new messages (this is the response)
        new_ai_msg = None
        for msg in reversed(new_messages):
            if isinstance(msg, AIMessage):
                new_ai_msg = msg
                break

        return new_ai_msg

    @staticmethod
    def validate_answer(ai_message: AIMessage) -> tuple[bool, str | None]:
        """Validate that an AI message has non-empty content.

        Args:
            ai_message: The AI message to validate.

        Returns:
            Tuple of (is_valid, answer_content). is_valid is True if the answer
            is not empty, False otherwise. answer_content is the extracted content
            string or None if invalid.
        """
        if not ai_message:
            return False, None

        answer = (
            content_to_text(ai_message.content)
            if hasattr(ai_message, "content")
            else str(ai_message)
        )

        # Check if answer is empty or None - be very strict about this
        is_empty = (
            answer is None
            or (isinstance(answer, str) and not answer.strip())
            or (not isinstance(answer, str) and not answer)
        )

        if is_empty:
            return False, None

        return True, answer
