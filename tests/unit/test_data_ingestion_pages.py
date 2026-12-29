"""Headless AppTest coverage for the Add Documents page (directory and URL ingestion)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from streamlit.testing.v1 import AppTest

import rag_agent.ui.streamlit_app as app_module

APP = str(Path(app_module.__file__))
DI = "rag_agent.ui.data_ingestion"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in ("LLM_PROVIDER", "LLM_MODEL", "LLM_TEMPERATURE"):
        monkeypatch.delenv(key, raising=False)


def _add_documents_page(index_path, tmp_path):
    db = MagicMock()
    db.list_tables.return_value = MagicMock(tables=["documents"])
    with patch("lancedb.connect", return_value=db):
        at = AppTest.from_file(APP, default_timeout=30)
        if index_path is not None:
            at.session_state["current_index_path"] = str(index_path)
        at.run()
        next(s for s in at.selectbox if s.label == "Page").select("Add Documents").run()
    return at


def _method(at, label):
    next(r for r in at.radio if r.label == "Select ingestion method:").set_value(label).run()


@pytest.mark.unit
class TestAddDocumentsPage:
    def test_requires_index(self, tmp_path):
        at = _add_documents_page(None, tmp_path)
        # sidebar auto-selects ./indexes/my_index by default, so clear it explicitly
        at.session_state["current_index_path"] = None
        at.run()
        assert not at.exception
        assert any("select or create an index" in w.value for w in at.warning)

    def test_default_method_is_file_upload(self, tmp_path):
        at = _add_documents_page(tmp_path, tmp_path)
        assert not at.exception
        assert any(s.value == "Upload Files" for s in at.subheader)

    def test_directory_not_found(self, tmp_path):
        at = _add_documents_page(tmp_path, tmp_path)
        _method(at, "Select Directory")
        field = next(t for t in at.text_input if t.label == "Directory Path")
        field.set_value(str(tmp_path / "missing")).run()
        assert any("Directory not found" in e.value for e in at.error)

    def test_path_is_not_a_directory(self, tmp_path):
        f = tmp_path / "file.txt"
        f.write_text("x")
        at = _add_documents_page(tmp_path, tmp_path)
        _method(at, "Select Directory")
        next(t for t in at.text_input if t.label == "Directory Path").set_value(str(f)).run()
        assert any("not a directory" in e.value for e in at.error)

    def test_directory_index_button_passes_options(self, tmp_path):
        docs = tmp_path / "docs"
        docs.mkdir()
        at = _add_documents_page(tmp_path, tmp_path)
        _method(at, "Select Directory")
        next(t for t in at.text_input if t.label == "Directory Path").set_value(str(docs)).run()
        with patch(f"{DI}._index_directory") as index:
            next(b for b in at.button if b.label == "Index Directory").click().run()
        args = index.call_args.args
        assert args[0] == str(docs) and args[1] == "**/*.{pdf,md,txt}"
        assert args[2] == at.session_state["current_index_path"]
        assert args[4:] == (500, 100, "append")

    def test_urls_are_split_counted_and_indexed(self, tmp_path):
        at = _add_documents_page(tmp_path, tmp_path)
        _method(at, "Enter URLs")
        area = next(t for t in at.text_area if t.label.startswith("Enter URLs"))
        area.set_value("http://a.com\n\n  http://b.com  \n").run()
        assert any("Found 2 URL(s)" in m.value for m in at.markdown)
        with patch(f"{DI}._index_urls") as index:
            next(b for b in at.button if b.label == "Index URLs").click().run()
        assert index.call_args.args[0] == ["http://a.com", "http://b.com"]
        assert index.call_args.args[-3:] == (500, 100, "append")
