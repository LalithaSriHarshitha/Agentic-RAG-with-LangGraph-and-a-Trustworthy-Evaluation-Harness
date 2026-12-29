"""Unit tests for index_manager using fake LanceDB connections."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from rag_agent.ui import index_manager as im

MOD = "rag_agent.ui.index_manager"


def _store(base, name, versions=True):
    d = base / name
    d.mkdir()
    if versions:
        (d / "_versions").mkdir()
    return d


@pytest.mark.unit
class TestListIndexDirectories:
    def test_missing_base(self, tmp_path):
        assert im.list_index_directories(str(tmp_path / "nope")) == []

    def test_regular_and_hidden_dirs(self, tmp_path):
        _store(tmp_path, "plain", versions=False)
        _store(tmp_path, ".hidden", versions=False)
        (tmp_path / "file.txt").write_text("x")
        result = im.list_index_directories(str(tmp_path))
        assert [r["name"] for r in result] == ["plain/documents"]
        assert result[0]["has_documents"] is False

    def test_lancedb_store_with_tables(self, tmp_path):
        _store(tmp_path, "db")
        with patch(f"{MOD}.lancedb.connect") as connect:
            connect.return_value.list_tables.return_value = ["t1", "t2"]
            result = im.list_index_directories(str(tmp_path))
        assert [r["name"] for r in result] == ["db/t1", "db/t2"]
        assert all(r["has_documents"] for r in result)

    def test_lancedb_store_without_tables(self, tmp_path):
        _store(tmp_path, "db")
        with patch(f"{MOD}.lancedb.connect") as connect:
            connect.return_value.list_tables.return_value = []
            result = im.list_index_directories(str(tmp_path))
        assert result[0]["table_name"] == "documents" and not result[0]["has_documents"]

    def test_connect_error_still_listed(self, tmp_path):
        _store(tmp_path, "db")
        with patch(f"{MOD}.lancedb.connect", side_effect=OSError("bad")):
            result = im.list_index_directories(str(tmp_path))
        assert [r["name"] for r in result] == ["db/documents"]


def _fake_table(rows, sources):
    table = MagicMock()
    table.count_rows.return_value = rows
    table.head.return_value.to_pandas.return_value = pd.DataFrame({"x": range(min(rows, 100))})
    return table


@pytest.mark.unit
class TestListIndexes:
    def test_missing_base(self, tmp_path):
        assert im.list_indexes(str(tmp_path / "nope")) == []

    def test_ignores_non_lancedb_dirs(self, tmp_path):
        _store(tmp_path, "plain", versions=False)
        assert im.list_indexes(str(tmp_path)) == []

    def test_reports_counts(self, tmp_path):
        _store(tmp_path, "db")
        with (
            patch(f"{MOD}.lancedb.connect") as connect,
            patch(f"{MOD}.extract_source_paths", return_value={"a", "b"}),
        ):
            connect.return_value.list_tables.return_value = ["documents"]
            connect.return_value.open_table.return_value = _fake_table(5, None)
            result = im.list_indexes(str(tmp_path))
        assert result == [
            {
                "path": str(tmp_path / "db"),
                "name": "db/documents",
                "table_name": "documents",
                "chunk_count": 5,
                "source_count": 2,
            }
        ]

    def test_empty_table_has_zero_sources(self, tmp_path):
        _store(tmp_path, "db")
        with patch(f"{MOD}.lancedb.connect") as connect:
            connect.return_value.list_tables.return_value = ["documents"]
            connect.return_value.open_table.return_value = _fake_table(0, None)
            result = im.list_indexes(str(tmp_path))
        assert result[0]["chunk_count"] == 0 and result[0]["source_count"] == 0

    def test_bad_table_skipped_but_others_kept(self, tmp_path):
        _store(tmp_path, "db")
        good = _fake_table(1, None)

        def open_table(name):
            if name == "bad":
                raise RuntimeError("corrupt")
            return good

        with (
            patch(f"{MOD}.lancedb.connect") as connect,
            patch(f"{MOD}.extract_source_paths", return_value=set()),
        ):
            connect.return_value.list_tables.return_value = ["bad", "ok"]
            connect.return_value.open_table.side_effect = open_table
            result = im.list_indexes(str(tmp_path))
        assert [r["table_name"] for r in result] == ["ok"]

    def test_connect_error_skipped(self, tmp_path):
        _store(tmp_path, "db")
        with patch(f"{MOD}.lancedb.connect", side_effect=OSError("x")):
            assert im.list_indexes(str(tmp_path)) == []
