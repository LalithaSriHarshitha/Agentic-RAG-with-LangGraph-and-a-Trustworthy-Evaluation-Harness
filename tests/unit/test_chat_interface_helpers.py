"""Unit tests for chat_interface helpers (Streamlit and LanceDB are stubbed)."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from rag_agent.ui import chat_interface as ci

MOD = "rag_agent.ui.chat_interface"


class _State(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


@pytest.fixture
def st_stub():
    stub = MagicMock(name="st")
    stub.session_state = _State()
    with patch(f"{MOD}.st", stub):
        yield stub


@pytest.mark.unit
class TestGetAgentConfig:
    def test_defaults(self, st_stub):
        cfg = ci._get_agent_config()
        assert cfg["temperature"] == 0.0 and cfg["retriever_k"] == 20
        assert cfg["enable_hyde"] is True and cfg["grounded_only"] is False
        assert cfg["model_provider"] is None

    def test_reads_session_state(self, st_stub):
        st_stub.session_state.update(
            agent_model_provider="openai", agent_temperature=0.7, agent_grounded_only=True
        )
        cfg = ci._get_agent_config()
        assert (cfg["model_provider"], cfg["temperature"], cfg["grounded_only"]) == (
            "openai",
            0.7,
            True,
        )


@pytest.mark.unit
class TestDisplaySourcesList:
    def test_empty_renders_nothing(self, st_stub):
        ci._display_sources_list([])
        st_stub.markdown.assert_not_called()

    def test_formats_pages(self, st_stub):
        ci._display_sources_list(
            [
                {"number": 1, "source_path": "a.pdf", "page_start": 2, "page_end": 5},
                {"number": 2, "source_path": "b.pdf", "page_start": 3, "page_end": 3},
                {"number": 3, "source_path": "c.md"},
            ]
        )
        lines = [c.args[0] for c in st_stub.markdown.call_args_list]
        assert lines == [
            "**Sources:**",
            "- [1] a.pdf (pages 2-5)",
            "- [2] b.pdf (page 3)",
            "- [3] c.md",
        ]


def _tool_msg(text):
    return ToolMessage(content=text, tool_call_id="t")


@pytest.mark.unit
class TestExtractCitedSources:
    SOURCES = _tool_msg(
        "Source 1 [chunk_id: a] [source: one.md]\nfoo\n\n---\n\n"
        "Source 2 [chunk_id: b] [source: two.md]\nbar"
    )

    def test_no_sources_returns_empty(self):
        assert ci._extract_cited_sources(AIMessage(content="hi [Source 1]"), []) == []

    def test_filters_to_cited(self):
        out = ci._extract_cited_sources(AIMessage(content="x [Source 2]"), [self.SOURCES])
        assert [s["number"] for s in out] == [2]

    def test_uncited_answer_falls_back_to_all_sources(self):
        out = ci._extract_cited_sources(AIMessage(content="no cites"), [self.SOURCES])
        assert [s["number"] for s in out] == [1, 2]

    def test_sorted_and_deduplicated(self):
        out = ci._extract_cited_sources(
            AIMessage(content="[Source 2] and [Source 1] and [Source 2]"),
            [self.SOURCES, self.SOURCES],
        )
        assert [s["number"] for s in out] == [1, 2]


CONFIG = {
    "model_provider": "openai",
    "model_name": "gpt-4o-mini",
    "temperature": 0.2,
    "enable_hyde": False,
    "grounded_only": True,
    "retriever_k": 7,
    "embeddings_provider": None,
    "embeddings_model": "emb",
}


@pytest.mark.unit
class TestGetOrCreateAgent:
    @pytest.fixture
    def deps(self, st_stub):
        with (
            patch("lancedb.connect") as connect,
            patch("langchain_community.vectorstores.LanceDB") as lance,
            patch(f"{MOD}.get_embeddings_from_config", return_value="EMB") as emb,
            patch(f"{MOD}.RAGAgent") as agent_cls,
        ):
            yield connect, lance, emb, agent_cls

    def test_creates_configures_and_caches(self, st_stub, deps):
        connect, lance, emb, agent_cls = deps
        agent = ci._get_or_create_agent("/s", "documents", CONFIG)
        assert agent is agent_cls.return_value
        # embeddings provider falls back to the model provider
        assert emb.call_args.kwargs == {"provider": "openai", "model_name": "emb"}
        lance.return_value.as_retriever.assert_called_once_with(search_kwargs={"k": 7})
        kw = agent_cls.call_args.kwargs
        assert kw["model_name"] == "gpt-4o-mini" and kw["grounded_only"] is True
        assert kw["enable_hyde"] is False and kw["temperature"] == 0.2
        assert kw["model_provider"].value == "openai"
        # second call hits the cache
        assert ci._get_or_create_agent("/s", "documents", CONFIG) is agent
        agent_cls.assert_called_once()

    def test_config_change_creates_new_agent(self, st_stub, deps):
        ci._get_or_create_agent("/s", "documents", CONFIG)
        ci._get_or_create_agent("/s", "documents", {**CONFIG, "temperature": 0.9})
        assert deps[3].call_count == 2

    def test_no_provider_uses_default(self, st_stub, deps):
        ci._get_or_create_agent("/s", "documents", {})
        assert deps[3].call_args.kwargs["model_provider"] is None

    def test_missing_table_error_is_logged_and_raised(self, st_stub, deps):
        deps[0].return_value.open_table.side_effect = RuntimeError("no table")
        with pytest.raises(RuntimeError, match="no table"):
            ci._get_or_create_agent("/s", "documents", CONFIG)
        assert "/s:documents" not in str(st_stub.session_state.get("agent_instance", {}))
