"""Unit tests for the Streamlit data-ingestion pipeline (Streamlit itself is stubbed)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from rag_agent.ui import data_ingestion as di

MOD = "rag_agent.ui.data_ingestion"


class _SessionState(dict):
    """dict that also supports attribute access, like st.session_state."""

    __getattr__ = dict.__getitem__


@pytest.fixture
def st_stub():
    stub = MagicMock(name="st")
    stub.session_state = _SessionState()
    with patch(f"{MOD}.st", stub):
        yield stub


def _doc(text="hello world", source="a.md"):
    return Document(page_content=text, metadata={"source_path": source})


def _run(documents, **kw):
    progress, status = MagicMock(), MagicMock()
    di._split_embed_and_store(
        documents,
        "/store",
        "documents",
        100,
        10,
        kw.get("mode", "overwrite"),
        progress,
        status,
        split_progress=0.6,
        empty_content_hint="the files are image-only",
    )
    return progress, status


@pytest.mark.unit
class TestSplitEmbedAndStore:
    def test_no_text_content_shows_hint(self, st_stub):
        with patch(f"{MOD}.create_vector_store") as store:
            _run([_doc("   "), _doc("")])
        msg = st_stub.error.call_args.args[0]
        assert "no text content" in msg and "image-only" in msg
        store.assert_not_called()

    def test_no_chunks_created(self, st_stub):
        with (
            patch(f"{MOD}.split_documents", return_value=[]),
            patch(f"{MOD}.create_vector_store") as store,
        ):
            _run([_doc()])
        assert "No chunks were created" in st_stub.error.call_args.args[0]
        store.assert_not_called()

    def test_success_indexes_and_reruns(self, st_stub):
        chunks = [_doc("a", "x.md"), _doc("b", "x.md"), _doc("c", "y.md")]
        with (
            patch(f"{MOD}.split_documents", return_value=chunks),
            patch(f"{MOD}.get_embeddings_from_config", return_value="EMB"),
            patch(f"{MOD}.create_vector_store") as store,
        ):
            progress, _ = _run([_doc()], mode="append")
        kw = store.call_args.kwargs
        assert kw["embeddings"] == "EMB" and kw["mode"] == "append"
        assert kw["vectorstore_type"] == "lancedb" and kw["vectorstore_path"] == "/store"
        assert "indexed 3 chunks from 2 source(s)" in st_stub.success.call_args.args[0]
        progress.progress.assert_called_with(1.0)
        st_stub.rerun.assert_called_once()

    def test_only_nonempty_documents_are_split(self, st_stub):
        with (
            patch(f"{MOD}.split_documents", return_value=[_doc()]) as split,
            patch(f"{MOD}.get_embeddings_from_config"),
            patch(f"{MOD}.create_vector_store"),
        ):
            _run([_doc("keep"), _doc("  ")])
        assert [d.page_content for d in split.call_args.args[0]] == ["keep"]

    def test_validation_error_reported_without_rerun(self, st_stub):
        with (
            patch(f"{MOD}.split_documents", return_value=[_doc()]),
            patch(f"{MOD}.get_embeddings_from_config"),
            patch(f"{MOD}.create_vector_store", side_effect=ValueError("bad mode")),
        ):
            _run([_doc()])
        assert "Validation error: bad mode" in st_stub.error.call_args.args[0]
        st_stub.rerun.assert_not_called()
        st_stub.success.assert_not_called()

    def test_api_key_error_gets_helpful_message(self, st_stub):
        with (
            patch(f"{MOD}.split_documents", return_value=[_doc()]),
            patch(f"{MOD}.get_embeddings_from_config", side_effect=ValueError("OPENAI_API_KEY")),
            patch(f"{MOD}.create_vector_store") as store,
        ):
            _run([_doc()])
        assert "API key error" in st_stub.error.call_args.args[0]
        store.assert_not_called()

    def test_other_embedding_error(self, st_stub):
        with (
            patch(f"{MOD}.split_documents", return_value=[_doc()]),
            patch(f"{MOD}.get_embeddings_from_config", side_effect=RuntimeError("down")),
        ):
            _run([_doc()])
        assert "Error creating embeddings: down" in st_stub.error.call_args.args[0]


@pytest.mark.unit
class TestRefreshAfterIndexing:
    def test_drops_cached_agent_and_refreshes_stats(self, st_stub):
        st_stub.session_state.update(
            agent_instance={"/store": object(), "/other": 1}, index_stats={}
        )
        with patch("rag_agent.ui.index_manager.get_index_info", return_value={"n": 1}):
            di._refresh_after_indexing("/store", "documents")
        assert list(st_stub.session_state["agent_instance"]) == ["/other"]
        assert st_stub.session_state["index_stats"]["/store"] == {"n": 1}

    def test_stats_failure_is_swallowed(self, st_stub):
        st_stub.session_state.update(index_stats={})
        with patch("rag_agent.ui.index_manager.get_index_info", side_effect=OSError("x")):
            di._refresh_after_indexing("/store", "documents")
        assert st_stub.session_state["index_stats"] == {}

    def test_noop_without_session_keys(self, st_stub):
        di._refresh_after_indexing("/store", "documents")


@pytest.mark.unit
class TestIndexEntryPoints:
    def test_directory_no_documents(self, st_stub):
        with patch(f"{MOD}.load_documents_from_sources", return_value=[]) as load:
            di._index_directory("/d", "**/*.md", "/s", "t", 100, 10, "overwrite")
        load.assert_called_once_with(["/d"], "**/*.md")
        assert "No documents found" in st_stub.error.call_args.args[0]

    def test_urls_no_documents(self, st_stub):
        with patch(f"{MOD}.load_documents_from_sources", return_value=[]):
            di._index_urls(["http://x"], "/s", "t", 100, 10, "overwrite")
        assert "from the URLs" in st_stub.error.call_args.args[0]

    def test_urls_delegates_to_pipeline(self, st_stub):
        docs = [_doc()]
        with (
            patch(f"{MOD}.load_documents_from_sources", return_value=docs),
            patch(f"{MOD}._split_embed_and_store") as pipeline,
        ):
            di._index_urls(["http://x"], "/s", "t", 100, 10, "append")
        assert pipeline.call_args.args[0] is docs and pipeline.call_args.args[5] == "append"
        assert "image-only" in pipeline.call_args.kwargs["empty_content_hint"]

    def test_loader_exception_reported(self, st_stub):
        with patch(f"{MOD}.load_documents_from_sources", side_effect=OSError("boom")):
            di._index_urls(["http://x"], "/s", "t", 100, 10, "overwrite")
        assert "Error indexing URLs: boom" in st_stub.error.call_args.args[0]

    def test_uploaded_files_written_and_indexed(self, st_stub):
        upload = SimpleNamespace(name="n.txt", getbuffer=lambda: b"data")
        seen = {}

        def fake_load(paths):
            seen["paths"] = paths
            seen["content"] = open(paths[0], "rb").read()
            return [_doc()]

        with (
            patch(f"{MOD}.load_documents_from_sources", side_effect=fake_load),
            patch(f"{MOD}._split_embed_and_store") as pipeline,
        ):
            di._index_uploaded_files([upload], "/s", "t", 100, 10, "overwrite")
        assert seen["paths"][0].endswith("n.txt") and seen["content"] == b"data"
        pipeline.assert_called_once()

    def test_uploaded_files_none_loaded(self, st_stub):
        upload = SimpleNamespace(name="n.txt", getbuffer=lambda: b"x")
        with patch(f"{MOD}.load_documents_from_sources", return_value=[]):
            di._index_uploaded_files([upload], "/s", "t", 100, 10, "overwrite")
        assert "uploaded files" in st_stub.error.call_args.args[0]
