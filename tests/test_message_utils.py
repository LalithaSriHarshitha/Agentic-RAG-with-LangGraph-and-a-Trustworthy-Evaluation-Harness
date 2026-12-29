"""Unit tests for message content normalization."""

import pytest

from rag_agent.message_utils import content_to_text


@pytest.mark.unit
class TestContentToText:
    """Tests for content_to_text."""

    def test_string_passthrough(self):
        assert content_to_text("hello") == "hello"

    def test_none_returns_empty(self):
        assert content_to_text(None) == ""

    def test_list_of_text_blocks(self):
        content = [{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}]
        assert content_to_text(content) == "Hello world"

    def test_mixed_strings_and_non_text_blocks(self):
        content = ["a", {"type": "thinking", "thinking": "x"}, {"type": "text", "text": "b"}]
        assert content_to_text(content) == "ab"


@pytest.mark.unit
def test_empty_list_content_is_falsy_text():
    """Empty Gemini block lists must behave like an empty response."""
    assert content_to_text([]).strip() == ""
    assert content_to_text([{"type": "text", "text": "  "}]).strip() == ""
