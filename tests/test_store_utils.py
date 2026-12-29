"""Unit tests for vector store helpers."""

from types import SimpleNamespace

import pandas as pd
import pytest

from rag_agent.store_utils import extract_source_paths, list_table_names


@pytest.mark.unit
class TestExtractSourcePaths:
    """Tests for extract_source_paths."""

    def test_reads_paths_from_metadata_column(self):
        frame = pd.DataFrame({"metadata": [{"source_path": "/a.md"}, {"source_path": "/b.md"}]})
        assert extract_source_paths(frame) == {"/a.md", "/b.md"}

    def test_deduplicates(self):
        frame = pd.DataFrame({"metadata": [{"source_path": "/a.md"}] * 3})
        assert extract_source_paths(frame) == {"/a.md"}

    def test_supports_top_level_column(self):
        frame = pd.DataFrame({"source_path": ["/a.md", None]})
        assert extract_source_paths(frame) == {"/a.md"}

    def test_missing_metadata_returns_empty(self):
        frame = pd.DataFrame({"metadata": [{}, None], "text": ["x", "y"]})
        assert extract_source_paths(frame) == set()


@pytest.mark.unit
class TestListTableNames:
    """list_table_names must cope with every LanceDB table-listing API shape."""

    def test_real_lancedb_empty_and_populated(self, tmp_path):
        import lancedb

        db = lancedb.connect(str(tmp_path))
        assert list_table_names(db) == []
        db.create_table("documents", data=[{"vector": [0.1, 0.2], "text": "a"}])
        assert list_table_names(db) == ["documents"]

    def test_table_listing_object_is_normalized(self):
        listing = SimpleNamespace(tables=["a", "b"])  # no __len__, not indexable, always truthy
        db = SimpleNamespace(list_tables=lambda: listing)
        assert list_table_names(db) == ["a", "b"]

    def test_plain_list_from_list_tables(self):
        assert list_table_names(SimpleNamespace(list_tables=lambda: ["x"])) == ["x"]

    def test_legacy_table_names_method_and_attribute(self):
        assert list_table_names(SimpleNamespace(table_names=lambda: ["m"])) == ["m"]
        assert list_table_names(SimpleNamespace(table_names=["attr"])) == ["attr"]

    def test_unknown_connection_returns_empty(self):
        assert list_table_names(object()) == []
