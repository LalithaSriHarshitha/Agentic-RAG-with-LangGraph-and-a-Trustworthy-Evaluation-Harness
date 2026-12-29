"""Index management utilities for the Streamlit UI."""

import logging
from pathlib import Path
from typing import Any

import lancedb

from rag_agent.store_utils import extract_source_paths, list_table_names

logger = logging.getLogger(__name__)


def list_index_directories(base_path: str = "./") -> list[dict[str, Any]]:
    """List all index directories in the base path, including empty ones.

    This function finds directories that could be indexes, even if they don't
    have documents indexed yet. This allows users to select an index before
    adding documents.

    Args:
        base_path: Base directory to search for indexes. Defaults to current directory.

    Returns:
        List of index directory dicts with keys: path, name, has_documents, table_name.
    """
    index_dirs = []
    base = Path(base_path).resolve()

    if not base.exists():
        return index_dirs

    # Search for directories that could be indexes
    # We look for:
    # 1. Directories with _versions (LanceDB stores)
    # 2. Any directory (to catch newly created indexes)
    seen_paths = set()

    for item in base.iterdir():
        if item.is_dir():
            # Skip hidden directories
            if item.name.startswith("."):
                continue

            item_path = str(item.resolve())
            if item_path in seen_paths:
                continue
            seen_paths.add(item_path)

            # Check if this is a LanceDB store (has _versions)
            versions_dir = item / "_versions"
            is_lancedb = versions_dir.exists() and versions_dir.is_dir()

            if is_lancedb:
                # This is a LanceDB store - check for tables
                try:
                    db = lancedb.connect(str(item))
                    table_names = list_table_names(db)

                    if table_names:
                        # Has tables - add each table as a separate index
                        for table_name in table_names:
                            index_dirs.append(
                                {
                                    "path": item_path,
                                    "name": f"{item.name}/{table_name}",
                                    "table_name": table_name,
                                    "has_documents": True,
                                }
                            )
                    else:
                        # LanceDB store but no tables yet
                        index_dirs.append(
                            {
                                "path": item_path,
                                "name": f"{item.name}/documents",
                                "table_name": "documents",
                                "has_documents": False,
                            }
                        )
                except Exception as e:
                    logger.debug("Error connecting to store %s: %s", item, e)
                    # Still add it as a potential index
                    index_dirs.append(
                        {
                            "path": item_path,
                            "name": f"{item.name}/documents",
                            "table_name": "documents",
                            "has_documents": False,
                        }
                    )
            else:
                # Regular directory - could be a newly created index
                # Only add if it's not empty or if it looks like an index directory
                # (e.g., created by the user)
                index_dirs.append(
                    {
                        "path": item_path,
                        "name": f"{item.name}/documents",
                        "table_name": "documents",
                        "has_documents": False,
                    }
                )

    return index_dirs


def list_indexes(base_path: str = "./") -> list[dict[str, Any]]:
    """List all available LanceDB indexes in the base path with documents.

    Args:
        base_path: Base directory to search for indexes. Defaults to current directory.

    Returns:
        List of index info dicts with keys: path, name, chunk_count, source_count.
    """
    indexes = []
    base = Path(base_path).resolve()

    if not base.exists():
        return indexes

    # Search for directories that look like LanceDB stores
    # LanceDB stores are directories with a _versions subdirectory
    for item in base.iterdir():
        if item.is_dir():
            versions_dir = item / "_versions"
            if versions_dir.exists() and versions_dir.is_dir():
                # This looks like a LanceDB store
                try:
                    db = lancedb.connect(str(item))
                    table_names = list_table_names(db)
                    for table_name in table_names:
                        try:
                            table = db.open_table(table_name)
                            row_count = table.count_rows()

                            # Get source count from sample
                            sample_size = min(100, row_count)
                            sources = set()
                            if sample_size > 0:
                                sample = table.head(sample_size).to_pandas()
                                sources = extract_source_paths(sample)

                            indexes.append(
                                {
                                    "path": str(item),
                                    "name": f"{item.name}/{table_name}",
                                    "table_name": table_name,
                                    "chunk_count": row_count,
                                    "source_count": len(sources),
                                }
                            )
                        except Exception as e:
                            logger.debug("Error reading table %s: %s", table_name, e)
                            continue
                except Exception as e:
                    logger.debug("Error connecting to store %s: %s", item, e)
                    continue

    return indexes


def get_index_info(store_path: str, table_name: str = "documents") -> dict[str, Any]:
    """Get detailed information about an index.

    Args:
        store_path: Path to the vector store.
        table_name: Name of the table. Defaults to "documents".

    Returns:
        Dict with index information including chunk_count, source_count, sources list.
    """
    try:
        db = lancedb.connect(store_path)
        table = db.open_table(table_name)

        row_count = table.count_rows()

        # Get source information
        sample_size = min(100, row_count)
        sources = set()
        if sample_size > 0:
            sample = table.head(sample_size).to_pandas()
            sources = extract_source_paths(sample)

        # Get all sources if we can
        all_sources = list(sources)
        if row_count > sample_size:
            # Try to get more sources
            try:
                full_sample = table.head(min(1000, row_count)).to_pandas()
                all_sources = list(extract_source_paths(full_sample))
            except Exception:
                pass

        return {
            "store_path": str(Path(store_path).absolute()),
            "table_name": table_name,
            "store_type": "lancedb",
            "chunk_count": row_count,
            "source_count": len(all_sources),
            "sources": sorted(all_sources),
        }
    except Exception as e:
        logger.error("Error getting index info: %s", e)
        raise


def validate_index(store_path: str, table_name: str = "documents") -> bool:
    """Validate that an index exists and is accessible.

    Args:
        store_path: Path to the vector store.
        table_name: Name of the table. Defaults to "documents".

    Returns:
        True if index is valid, False otherwise.
    """
    try:
        db = lancedb.connect(store_path)
        db.open_table(table_name)
        return True
    except Exception:
        return False
