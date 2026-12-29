"""Headless AppTest coverage of render_chat_interface (no real LanceDB, LLM or network)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from streamlit.testing.v1 import AppTest

import rag_agent.ui.streamlit_app as app_module

APP = str(Path(app_module.__file__))
CI = "rag_agent.ui.chat_interface"
SOURCE_TEXT = "Source 1 [chunk_id: c1] [source: doc.md]\nfact"


def _db(tables):
    db = MagicMock()
    db.list_tables.return_value = tables
    return db


def _agent(*result_messages, trace=None):
    agent = MagicMock()
    result = {"messages": list(result_messages)}
    if trace is not None:
        result["__execution_trace__"] = trace
    agent.invoke.return_value = result
    return agent


def _app(index_path=None, table="documents"):
    at = AppTest.from_file(APP, default_timeout=30)
    if index_path is not None:
        at.session_state["current_index_path"] = str(index_path)
        at.session_state["current_index_table"] = table
    return at


def _texts(elements):
    return [e.value for e in elements]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in ("LLM_PROVIDER", "LLM_MODEL", "LLM_TEMPERATURE"):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.unit
class TestIndexValidation:
    def test_requires_index(self):
        at = _app().run()
        assert not at.exception
        assert any("select or create an index" in w.value for w in at.warning)

    def test_missing_path_is_created_by_sidebar_and_shows_no_tables_info(self, tmp_path):
        """Real LanceDB on a brand-new directory: friendly message, not a crash."""
        at = _app(tmp_path / "brand_new").run()
        assert not at.exception and not at.error
        assert any("no tables found" in i.value for i in at.info)
        assert (tmp_path / "brand_new").is_dir()

    def test_chat_page_reports_path_deleted_after_selection(self, tmp_path):
        from rag_agent.ui import chat_interface

        at = _app(tmp_path / "gone")
        with patch.object(chat_interface.Path, "exists", return_value=False):
            at.run()
        assert any("does not exist" in e.value for e in at.error)

    def test_no_tables(self, tmp_path):
        with patch("lancedb.connect", return_value=_db([])):
            at = _app(tmp_path).run()
        assert any("no tables found" in i.value for i in at.info)

    def test_unknown_table_falls_back_to_first(self, tmp_path):
        with patch("lancedb.connect", return_value=_db(["other"])):
            at = _app(tmp_path, table="missing").run()
        assert not at.exception
        assert at.session_state["current_index_table"] == "other"
        assert at.chat_input

    def test_connect_failure_is_reported(self, tmp_path):
        with patch("lancedb.connect", side_effect=OSError("locked")):
            at = _app(tmp_path).run()
        assert any("Could not validate index" in e.value and "locked" in e.value for e in at.error)
        assert not at.chat_input

    def test_legacy_table_names_api(self, tmp_path):
        db = MagicMock(spec=["table_names"])
        db.table_names.return_value = ["documents"]
        with patch("lancedb.connect", return_value=db):
            at = _app(tmp_path).run()
        assert at.chat_input

    def test_resolved_path_stored(self, tmp_path):
        with patch("lancedb.connect", return_value=_db(["documents"])):
            at = _app(tmp_path / "." / "").run()
        assert at.session_state["current_index_path"] == str(tmp_path.resolve())


def _ask(tmp_path, agent, prompt="what?"):
    """Run the app with a ready index, submit one prompt, return the AppTest."""
    with (
        patch("lancedb.connect", return_value=_db(["documents"])),
        patch(f"{CI}._get_or_create_agent", return_value=agent),
    ):
        at = _app(tmp_path).run()
        at.chat_input[0].set_value(prompt).run()
    return at, agent


@pytest.mark.unit
class TestChatFlow:
    def test_answer_with_sources(self, tmp_path):
        at, agent = _ask(
            tmp_path,
            _agent(
                HumanMessage(content="what?"),
                ToolMessage(content=SOURCE_TEXT, tool_call_id="t"),
                AIMessage(content="It is X [Source 1]"),
            ),
        )
        assert not at.exception and not at.error
        assert any("It is X" in m.value for m in at.markdown)
        assert any("[1] doc.md" in m.value for m in at.markdown)
        sent = agent.invoke.call_args.args[0]
        assert isinstance(sent[-1], HumanMessage) and sent[-1].content == "what?"

    def test_answer_without_sources(self, tmp_path):
        at, _ = _ask(tmp_path, _agent(HumanMessage(content="what?"), AIMessage(content="Plain")))
        assert not at.error and any("Plain" in m.value for m in at.markdown)
        assert not any("Sources:" in m.value for m in at.markdown)

    def test_execution_trace_shown(self, tmp_path):
        trace = MagicMock()
        trace.to_dict.return_value = {"question": "what?"}
        at, _ = _ask(
            tmp_path,
            _agent(HumanMessage(content="what?"), AIMessage(content="A"), trace=trace),
        )
        assert any("Execution Trace" in e.label for e in at.expander)
        assert len(at.json) == 1

    def test_history_persists_across_runs(self, tmp_path):
        agent = _agent(HumanMessage(content="what?"), AIMessage(content="Remembered"))
        with (
            patch("lancedb.connect", return_value=_db(["documents"])),
            patch(f"{CI}._get_or_create_agent", return_value=agent),
        ):
            at = _app(tmp_path).run()
            at.chat_input[0].set_value("what?").run()
            at.run()
        assert [m.name for m in at.chat_message] == ["user", "assistant"]

    def test_clear_history_button(self, tmp_path):
        agent = _agent(HumanMessage(content="what?"), AIMessage(content="Hello"))
        with (
            patch("lancedb.connect", return_value=_db(["documents"])),
            patch(f"{CI}._get_or_create_agent", return_value=agent),
        ):
            at = _app(tmp_path).run()
            at.chat_input[0].set_value("what?").run()
            assert len(at.chat_message) == 2
            at.button[0].click().run()
        assert len(at.chat_message) == 0


@pytest.mark.unit
class TestChatFailures:
    def _assert_history_empty(self, tmp_path, agent_factory):
        with (
            patch("lancedb.connect", return_value=_db(["documents"])),
            patch(f"{CI}._get_or_create_agent", **agent_factory),
        ):
            at = _app(tmp_path).run()
            at.chat_input[0].set_value("what?").run()
            errors, warnings = _texts(at.error), _texts(at.warning)
            at.run()
        assert len(at.chat_message) == 0, "failed turn must not stay in history"
        return errors, warnings

    def test_agent_load_failure(self, tmp_path):
        errors, _ = self._assert_history_empty(tmp_path, {"side_effect": RuntimeError("no key")})
        assert any("Error loading agent: no key" in e for e in errors)

    def test_agent_invoke_failure(self, tmp_path):
        agent = MagicMock()
        agent.invoke.side_effect = RuntimeError("llm down")
        errors, _ = self._assert_history_empty(tmp_path, {"return_value": agent})
        assert any("Error generating response: llm down" in e for e in errors)

    def test_empty_answer(self, tmp_path):
        at, _ = _ask(tmp_path, _agent(HumanMessage(content="what?"), AIMessage(content="  ")))
        assert any("empty response" in e.value for e in at.error)

    def test_no_ai_message_in_result(self, tmp_path):
        at, _ = _ask(tmp_path, _agent(HumanMessage(content="what?")))
        assert any("No AI response generated" in w.value for w in at.warning)

    def test_result_without_messages(self, tmp_path):
        at, _ = _ask(tmp_path, _agent())
        assert not at.exception and not at.error
