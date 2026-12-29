"""Helpers for inspecting vector store tables."""

from typing import Any


def extract_source_paths(frame: Any) -> set[str]:
    """Collect distinct source paths from a LanceDB table dataframe.

    Source paths are stored inside the ``metadata`` column (a struct/dict) by the
    LangChain LanceDB integration. A top-level ``source_path`` column is also supported.

    Args:
        frame: A pandas DataFrame read from a vector store table.

    Returns:
        The set of distinct, non-empty source paths.
    """
    paths: set[str] = set()
    if "source_path" in frame.columns:
        paths.update(str(p) for p in frame["source_path"].dropna().unique() if p)
    if "metadata" in frame.columns:
        for meta in frame["metadata"]:
            if isinstance(meta, dict):
                path = meta.get("source_path")
                if path:
                    paths.add(str(path))
    return paths


def list_table_names(db: Any) -> list[str]:
    """Return the table names of a LanceDB connection as a plain list.

    LanceDB has changed this API over time: old versions expose ``table_names()`` (or a
    ``table_names`` attribute), and newer ones expose ``list_tables()``, which returns a
    ``TableListing`` object (iterable, with a ``.tables`` list) instead of a list. That object
    is always truthy and supports neither ``len()`` nor indexing, so callers must not use it
    directly.

    Args:
        db: A LanceDB connection.

    Returns:
        The table names, possibly empty.
    """
    if hasattr(db, "list_tables"):
        listing = db.list_tables()
        tables = getattr(listing, "tables", listing)
        return list(tables)
    if hasattr(db, "table_names"):
        names = db.table_names() if callable(db.table_names) else db.table_names
        return list(names)
    return []
