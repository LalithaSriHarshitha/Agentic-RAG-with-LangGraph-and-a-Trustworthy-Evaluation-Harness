"""Headless Streamlit tests (streamlit.testing AppTest) for the main UI app."""

from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

import rag_agent.ui.streamlit_app as app_module

APP = str(Path(app_module.__file__))


def _run(monkeypatch, **env):
    for key in ("LLM_PROVIDER", "LLM_MODEL", "LLM_TEMPERATURE"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return AppTest.from_file(APP, default_timeout=30).run()


@pytest.mark.unit
class TestAppStartup:
    def test_starts_without_llm_provider_env(self, monkeypatch):
        """Regression: an unset LLM_PROVIDER used to crash the provider selectbox."""
        at = _run(monkeypatch)
        assert not at.exception
        provider = at.sidebar.selectbox[0] if at.sidebar.selectbox else at.selectbox[1]
        assert provider.value == "ollama"
        assert type(at.session_state["agent_model_provider"]) is str

    def test_env_provider_and_model_respected(self, monkeypatch):
        at = _run(monkeypatch, LLM_PROVIDER="openai", LLM_MODEL="gpt-4o-mini")
        assert not at.exception
        assert at.session_state["agent_model_provider"] == "openai"
        assert at.session_state["agent_model_name"] == "gpt-4o-mini"

    def test_invalid_temperature_env_falls_back_to_zero(self, monkeypatch):
        at = _run(monkeypatch, LLM_TEMPERATURE="not-a-number")
        assert not at.exception
        assert at.session_state["agent_temperature"] == 0.0

    def test_valid_temperature_env(self, monkeypatch):
        at = _run(monkeypatch, LLM_TEMPERATURE="0.5")
        assert at.session_state["agent_temperature"] == 0.5

    def test_session_defaults(self, monkeypatch):
        at = _run(monkeypatch)
        state = at.session_state
        assert state["current_index_path"] is None and state["agent_retriever_k"] == 20
        assert state["agent_enable_hyde"] is True and state["agent_grounded_only"] is False


@pytest.mark.unit
class TestPages:
    def test_index_info_without_selected_index(self, monkeypatch):
        at = _run(monkeypatch)
        page = next(s for s in at.selectbox if s.label == "Page")
        page.select("Index Info").run()
        assert not at.exception
        assert any("No index selected" in i.value for i in at.info)

    def test_index_info_shows_stats_and_sources(self, monkeypatch):
        info = {"chunk_count": 3, "sources": [f"s{i}.md" for i in range(60)]}
        with patch("rag_agent.ui.index_manager.get_index_info", return_value=info):
            at = _run(monkeypatch)
            at.session_state["current_index_path"] = "/some/store"
            next(s for s in at.selectbox if s.label == "Page").select("Index Info").run()
        assert not at.exception
        assert any("and 10 more sources" in c.value for c in at.caption)
        assert len(at.json) == 1

    def test_index_info_error_is_reported(self, monkeypatch):
        with patch("rag_agent.ui.index_manager.get_index_info", side_effect=OSError("gone")):
            at = _run(monkeypatch)
            at.session_state["current_index_path"] = "/some/store"
            next(s for s in at.selectbox if s.label == "Page").select("Index Info").run()
        assert any("Error loading index information: gone" in e.value for e in at.error)

    def test_add_documents_page_renders(self, monkeypatch):
        at = _run(monkeypatch)
        next(s for s in at.selectbox if s.label == "Page").select("Add Documents").run()
        assert not at.exception
