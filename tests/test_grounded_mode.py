"""Unit tests for grounded-only answering and retrieval counting."""

from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag_agent.nodes import (
    NOT_IN_DOCUMENTS_MESSAGE,
    _count_sources,
    _knowledge_rule,
    create_generate_answer_node,
)


def _state():
    return {
        "messages": [
            HumanMessage(content="What is the budget for Project Apollo?"),
            AIMessage(
                content="", tool_calls=[{"name": "retrieve", "args": {"query": "q"}, "id": "1"}]
            ),
            ToolMessage(
                content="Source 1 [chunk_id: c1]\nOrion budget is 480,000 euros.", tool_call_id="1"
            ),
        ]
    }


def _prompt_for(grounded_only: bool) -> str:
    model = MagicMock()
    model.invoke.return_value = AIMessage(content="answer")
    node = create_generate_answer_node(model, grounded_only=grounded_only)
    node(_state())
    return model.invoke.call_args[0][0][0]["content"]


@pytest.mark.unit
class TestGroundedPrompts:
    """The prompt must forbid outside knowledge only in grounded mode."""

    def test_default_prompt_allows_common_knowledge(self):
        assert "common knowledge" in _prompt_for(False)

    def test_grounded_prompt_forbids_outside_knowledge(self):
        prompt = _prompt_for(True)
        assert "common knowledge" not in prompt
        assert "Do NOT use outside or general knowledge" in prompt
        assert NOT_IN_DOCUMENTS_MESSAGE in prompt

    def test_knowledge_rule_selection(self):
        assert _knowledge_rule(True) != _knowledge_rule(False)


@pytest.mark.unit
class TestCountSources:
    """Tests for _count_sources."""

    def test_counts_numbered_sources(self):
        ctx = "=== Evidence ===\nSource 1 [a]\ntext\n\n---\n\nSource 2 [b]\ntext"
        assert _count_sources(ctx) == 2

    def test_no_sources(self):
        assert _count_sources("") == 0

    def test_accepts_block_list_content(self):
        assert _count_sources([{"type": "text", "text": "Source 1 [a]\nx"}]) == 1


def _later_pass_state():
    """State after one retrieval round (so retrieval is no longer forced)."""
    return {
        "messages": [
            HumanMessage(content="What is the budget for Project Apollo?"),
            AIMessage(
                content="", tool_calls=[{"name": "retrieve", "args": {"query": "q"}, "id": "1"}]
            ),
            ToolMessage(content="Source 1 [chunk_id: c1]\nOrion budget.", tool_call_id="1"),
        ]
    }


@pytest.mark.unit
class TestGroundedSuppressesDirectResponse:
    """In grounded mode the model must not answer from its own knowledge."""

    def _node(self, grounded_only: bool):
        from rag_agent.nodes import create_generate_query_or_respond_node

        model = MagicMock()
        bound = MagicMock()
        model.bind_tools.return_value = bound
        bound.invoke.return_value = AIMessage(content="Apollo cost $25.4 billion.")
        tool = MagicMock()
        tool.name = "retrieve"
        return create_generate_query_or_respond_node(model, tool, grounded_only=grounded_only)

    def test_grounded_drops_direct_answer(self):
        result = self._node(True)(_later_pass_state())
        assert result["messages"][-1].content == ""
        assert not result["messages"][-1].tool_calls

    def test_default_keeps_direct_answer(self):
        result = self._node(False)(_later_pass_state())
        assert "25.4 billion" in result["messages"][-1].content
