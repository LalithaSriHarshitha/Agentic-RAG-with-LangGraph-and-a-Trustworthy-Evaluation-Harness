"""Command-level tests for the CLI (index, query, interactive mode, error handling)."""

import json
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from rag_agent import cli as cli_module
from rag_agent.cli import _handle_vector_store_error, _run_interactive_mode, cli


@pytest.mark.unit
class TestHandleVectorStoreError:
    @pytest.mark.parametrize("msg", ["index out of range", "file corrupt", "Rust future panicked"])
    def test_corruption_message(self, msg):
        err = _handle_vector_store_error(RuntimeError(msg), "/s", "t")
        assert "corrupted" in err.message and "rm -rf /s" in err.message

    def test_generic_message(self):
        err = _handle_vector_store_error(RuntimeError("nope"), "/s", "tbl")
        assert "Failed to open vector store" in err.message and "tbl" in err.message


INDEX_PATCHES = {
    "load": "rag_agent.file_loader.load_documents_from_sources",
    "split": "rag_agent.document_loader.split_documents",
    "store": "rag_agent.document_loader.create_vector_store",
    "emb": "rag_agent.llm_providers.get_embeddings_from_config",
}


@pytest.mark.unit
class TestIndexCommand:
    def _run(self, args, tmp_path, load=None, store_side_effect=None):
        docs = [Document(page_content="a", metadata={"source_path": "a.md"})]
        with (
            patch(INDEX_PATCHES["load"], return_value=docs if load is None else load) as ld,
            patch(INDEX_PATCHES["split"], return_value=docs),
            patch(INDEX_PATCHES["store"], side_effect=store_side_effect) as store,
            patch(INDEX_PATCHES["emb"]) as emb,
        ):
            result = CliRunner().invoke(cli, ["-v", "index", *args], catch_exceptions=False)
        return result, ld, store, emb

    def test_success_lancedb_creates_dir(self, tmp_path):
        path = tmp_path / "store"
        result, ld, store, _ = self._run(
            ["a.md", "--store-path", str(path), "--store-type", "lancedb"], tmp_path
        )
        assert result.exit_code == 0, result.output
        assert "Successfully indexed 1 chunks from 1 source(s)" in result.output
        assert "Loading documents" in result.output and path.is_dir()
        assert store.call_args.kwargs["vectorstore_path"] == str(path)

    def test_non_lancedb_store_gets_no_path(self, tmp_path):
        result, _, store, _ = self._run(
            ["a.md", "--store-path", str(tmp_path / "s"), "--store-type", "in_memory"], tmp_path
        )
        assert result.exit_code == 0, result.output
        assert store.call_args.kwargs["vectorstore_path"] is None

    def test_explicit_embeddings_provider(self, tmp_path):
        _, _, _, emb = self._run(
            ["a.md", "--store-path", str(tmp_path), "--embeddings-provider", "openai"], tmp_path
        )
        assert emb.call_args.kwargs["provider"].value == "openai"

    def test_no_documents_found(self, tmp_path):
        with patch(INDEX_PATCHES["load"], return_value=[]):
            result = CliRunner().invoke(cli, ["index", "a.md", "--store-path", str(tmp_path)])
        assert result.exit_code != 0 and "No documents found" in result.output

    def test_missing_file_is_click_error(self, tmp_path):
        with patch(INDEX_PATCHES["load"], side_effect=FileNotFoundError("gone.md")):
            result = CliRunner().invoke(cli, ["index", "gone.md", "--store-path", str(tmp_path)])
        assert result.exit_code != 0 and "gone.md" in result.output

    def test_lancedb_import_error_message(self, tmp_path):
        docs = [Document(page_content="a", metadata={})]
        with (
            patch(INDEX_PATCHES["load"], return_value=docs),
            patch(INDEX_PATCHES["split"], return_value=docs),
            patch(INDEX_PATCHES["emb"]),
            patch(INDEX_PATCHES["store"], side_effect=ImportError("No module lancedb")),
        ):
            result = CliRunner().invoke(cli, ["index", "a.md", "--store-path", str(tmp_path)])
        assert result.exit_code != 0 and "LanceDB is required" in result.output

    def test_other_import_error_propagates(self, tmp_path):
        docs = [Document(page_content="a", metadata={})]
        with (
            patch(INDEX_PATCHES["load"], return_value=docs),
            patch(INDEX_PATCHES["split"], return_value=docs),
            patch(INDEX_PATCHES["emb"]),
            patch(INDEX_PATCHES["store"], side_effect=ImportError("something else")),
        ):
            result = CliRunner().invoke(cli, ["index", "a.md", "--store-path", str(tmp_path)])
        assert isinstance(result.exception, ImportError)


@pytest.mark.unit
class TestQueryCommand:
    @pytest.fixture
    def env(self):
        with (
            patch("lancedb.connect") as connect,
            patch("langchain_community.vectorstores.LanceDB") as lance,
            patch("rag_agent.llm_providers.get_embeddings_from_config"),
            patch("rag_agent.agent.RAGAgent") as agent_cls,
        ):
            yield connect, lance, agent_cls

    def test_requires_question_or_interactive(self, tmp_path):
        result = CliRunner().invoke(cli, ["query", "--store-path", str(tmp_path)])
        assert result.exit_code != 0 and "Provide a question" in result.output

    def test_single_query_text(self, env, tmp_path):
        with patch.object(cli_module, "_query_with_sources", return_value=("42", [])):
            result = CliRunner().invoke(
                cli, ["query", "Q?", "--store-path", str(tmp_path), "-v", "--provider", "openai"]
            )
        assert result.exit_code == 0, result.output
        assert "42" in result.output and "Agent ready" in result.output
        assert env[2].call_args.kwargs["model_provider"].value == "openai"

    def test_single_query_json_with_sources(self, env, tmp_path):
        src = [{"number": 1, "source": "a"}]
        with patch.object(cli_module, "_query_with_sources", return_value=("ans", src)):
            result = CliRunner().invoke(
                cli, ["query", "Q?", "--store-path", str(tmp_path), "--json", "--show-sources"]
            )
        data = json.loads(result.output)
        assert data == {"question": "Q?", "answer": "ans", "sources": src}

    def test_single_query_failure_is_click_error(self, env, tmp_path):
        with patch.object(cli_module, "_query_with_sources", side_effect=RuntimeError("bad")):
            result = CliRunner().invoke(cli, ["query", "Q?", "--store-path", str(tmp_path)])
        assert result.exit_code != 0 and "Query failed: bad" in result.output

    def test_missing_table_reports_store_error(self, env, tmp_path):
        env[0].return_value.open_table.side_effect = RuntimeError("no table")
        result = CliRunner().invoke(cli, ["query", "Q?", "--store-path", str(tmp_path)])
        assert result.exit_code != 0 and "Failed to open vector store" in result.output

    def test_interactive_dispatch(self, env, tmp_path):
        with patch.object(cli_module, "_run_interactive_mode") as run:
            result = CliRunner().invoke(cli, ["query", "-i", "--store-path", str(tmp_path)])
        assert result.exit_code == 0
        assert run.call_args.args[0] is env[2].return_value


class _FakeManager:
    def __init__(self, new_msg=None, valid=(True, "ok")):
        self.history, self.added, self.cleared = [], [], 0
        self.new_msg, self.valid = new_msg, valid

    def get_history(self, *_):
        return list(self.history)

    def clear_history(self, *_):
        self.cleared += 1

    def add_message(self, _s, _t, msg):
        self.added.append(msg)

    def extract_new_ai_message(self, *_):
        return self.new_msg

    def validate_answer(self, _msg):
        return self.valid


def _interactive(inputs, agent, manager, **kw):
    prompts = iter(inputs)

    def fake_prompt(*_a, **_k):
        try:
            return next(prompts)
        except StopIteration:
            raise EOFError

    with (
        patch.object(cli_module, "_conversation_manager", manager),
        patch.object(cli_module.click, "prompt", fake_prompt),
        patch.object(cli_module, "_display_conversation_history") as hist,
    ):
        with CliRunner().isolation() as (out, err, *_):
            _run_interactive_mode(
                agent,
                "/s",
                "t",
                kw.get("json", False),
                kw.get("src", False),
                kw.get("verbose", False),
            )
        return out.getvalue().decode(), err.getvalue().decode() if err else "", hist


@pytest.mark.unit
class TestInteractiveMode:
    def test_commands_and_exit(self):
        mgr = _FakeManager()
        out, _, hist = _interactive(["/clear", "/history", "quit"], MagicMock(), mgr)
        assert mgr.cleared == 1 and hist.call_count == 1 and "Goodbye!" in out

    def test_valid_answer_saved_and_printed(self):
        ai = AIMessage(content="hello")
        agent = MagicMock()
        agent.invoke.return_value = {"messages": [HumanMessage(content="q"), ai]}
        mgr = _FakeManager(new_msg=ai, valid=(True, "hello"))
        out, _, _ = _interactive(["what is x?", "exit"], agent, mgr)
        assert "Answer: hello" in out and len(mgr.added) == 2 and mgr.added[1] is ai

    def test_json_output(self):
        ai = AIMessage(content="hello")
        agent = MagicMock()
        agent.invoke.return_value = {"messages": [ai]}
        mgr = _FakeManager(new_msg=ai, valid=(True, "hello"))
        out, _, _ = _interactive(["what is x?", "exit"], agent, mgr, json=True)
        assert '"answer": "hello"' in out

    def test_empty_answer_not_saved(self):
        ai = AIMessage(content="")
        agent = MagicMock()
        agent.invoke.return_value = {"messages": [ai]}
        mgr = _FakeManager(new_msg=ai, valid=(False, ""))
        out, err, _ = _interactive(["what is x?", "exit"], agent, mgr)
        assert mgr.added == [] and "Answer:" not in out

    def test_fallback_to_last_ai_message(self):
        ai = AIMessage(content="fallback")
        agent = MagicMock()
        agent.invoke.return_value = {"messages": [ai]}
        mgr = _FakeManager(new_msg=None, valid=(True, "fallback"))
        out, _, _ = _interactive(["what is x?", "exit"], agent, mgr)
        assert "Answer: fallback" in out and len(mgr.added) == 2

    def test_no_ai_message_not_saved(self):
        agent = MagicMock()
        agent.invoke.return_value = {"messages": [HumanMessage(content="q")]}
        mgr = _FakeManager(new_msg=None)
        _interactive(["what is x?", "exit"], agent, mgr)
        assert mgr.added == []

    def test_no_messages_returned(self):
        agent = MagicMock()
        agent.invoke.return_value = {"messages": []}
        mgr = _FakeManager()
        _interactive(["what is x?", "exit"], agent, mgr)
        assert mgr.added == []

    def test_agent_error_does_not_crash_or_save(self):
        agent = MagicMock()
        agent.invoke.side_effect = RuntimeError("llm down")
        mgr = _FakeManager()
        out, _, _ = _interactive(["what is x?", "exit"], agent, mgr)
        assert mgr.added == [] and "Goodbye!" in out

    def test_eof_ends_session(self):
        out, _, _ = _interactive([], MagicMock(), _FakeManager())
        assert "Goodbye!" in out

    def test_verbose_branch_runs(self):
        ai = AIMessage(content="hello")
        agent = MagicMock()
        agent.invoke.return_value = {"messages": [ai], "__execution_trace__": None}
        mgr = _FakeManager(new_msg=ai, valid=(True, "hello"))
        mgr.history = [HumanMessage(content="old")]
        out, _, _ = _interactive(["what is x?", "exit"], agent, mgr, verbose=True)
        assert "Answer: hello" in out
