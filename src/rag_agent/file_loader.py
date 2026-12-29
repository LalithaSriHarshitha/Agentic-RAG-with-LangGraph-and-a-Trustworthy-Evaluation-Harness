"""File loading utilities for local documents (PDF, Markdown, Text)."""

import re
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document

# Reuse PARSER_VERSION from document_loader for consistency
PARSER_VERSION = "1.0"


def _generate_doc_id(source_path: str, content: str | None = None) -> str:
    """Generate a stable document ID.

    Uses hash of content if available, otherwise uses hash of path.

    Args:
        source_path: Source path of the document.
        content: Optional document content to hash.

    Returns:
        Stable document ID as a hex string.
    """
    import hashlib

    if content:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    else:
        return hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:16]


def load_text_file(file_path: str | Path) -> list[Document]:
    """Load a plain text or markdown file.

    Args:
        file_path: Path to text file (.txt, .md, .markdown).

    Returns:
        List containing single document with file content.

    Raises:
        FileNotFoundError: If file doesn't exist.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    content = file_path.read_text(encoding="utf-8")
    doc_id = _generate_doc_id(str(file_path), content)

    suffix = file_path.suffix.lower()
    source_type = "markdown" if suffix in [".md", ".markdown"] else "text"

    metadata = {
        "doc_id": doc_id,
        "source_path": str(file_path.absolute()),
        "source_type": source_type,
        "file_name": file_path.name,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "parser_version": PARSER_VERSION,
    }

    return [Document(page_content=content, metadata=metadata)]


def load_pdf(file_path: str | Path) -> list[Document]:
    """Load a PDF file using PyMuPDF.

    Args:
        file_path: Path to PDF file.

    Returns:
        List of documents (one per page).

    Raises:
        ImportError: If PyMuPDF is not installed.
        FileNotFoundError: If file doesn't exist.
    """
    try:
        from langchain_community.document_loaders import PyMuPDFLoader
    except ImportError:
        raise ImportError(
            "PyMuPDF is required for PDF loading. "
            "Install with: pip install 'rag-agent[pdf]' or pip install pymupdf"
        )

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    loader = PyMuPDFLoader(str(file_path))
    docs = loader.load()

    ingested_at = datetime.now(timezone.utc).isoformat()
    enhanced_docs = []

    for doc in docs:
        doc_id = _generate_doc_id(str(file_path), doc.page_content)
        metadata = doc.metadata.copy() if doc.metadata else {}

        # Get page number from PyMuPDF metadata
        page_num = metadata.get("page", 0)

        metadata.update(
            {
                "doc_id": doc_id,
                "source_path": str(file_path.absolute()),
                "source_type": "pdf",
                "file_name": file_path.name,
                "page_start": page_num,
                "page_end": page_num,
                "ingested_at": ingested_at,
                "parser_version": PARSER_VERSION,
            }
        )

        enhanced_docs.append(Document(page_content=doc.page_content, metadata=metadata))

    return enhanced_docs


def load_directory(
    directory_path: str | Path,
    glob_pattern: str = "**/*.{pdf,md,txt}",
    recursive: bool = True,
) -> list[Document]:
    """Load all matching documents from a directory.

    Args:
        directory_path: Path to directory.
        glob_pattern: Pattern to match files. Supports {ext1,ext2} syntax.
        recursive: Whether to search recursively.

    Returns:
        List of documents from all matching files.

    Raises:
        FileNotFoundError: If directory doesn't exist.
    """
    directory_path = Path(directory_path)
    if not directory_path.exists():
        raise FileNotFoundError(f"Directory not found: {directory_path}")
    if not directory_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory_path}")

    # Expand {ext1,ext2} syntax to multiple patterns
    patterns = _expand_glob_pattern(glob_pattern)

    all_docs = []
    seen_files = set()

    for pattern in patterns:
        if recursive and not pattern.startswith("**"):
            pattern = f"**/{pattern}"

        for file_path in directory_path.glob(pattern):
            if file_path.is_file() and file_path not in seen_files:
                seen_files.add(file_path)
                try:
                    docs = load_file(file_path)
                    all_docs.extend(docs)
                except (ImportError, ValueError) as e:
                    # Skip files we can't load (missing dependencies or unsupported type)
                    print(f"Warning: Skipping {file_path}: {e}")

    return all_docs


def _expand_glob_pattern(pattern: str) -> list[str]:
    """Expand glob pattern with {ext1,ext2} syntax to multiple patterns.

    Args:
        pattern: Glob pattern like "**/*.{pdf,md,txt}"

    Returns:
        List of expanded patterns like ["**/*.pdf", "**/*.md", "**/*.txt"]
    """
    # Match {item1,item2,...} syntax
    match = re.search(r"\{([^}]+)\}", pattern)
    if not match:
        return [pattern]

    alternatives = match.group(1).split(",")
    prefix = pattern[: match.start()]
    suffix = pattern[match.end() :]

    return [f"{prefix}{alt.strip()}{suffix}" for alt in alternatives]


def load_file(file_path: str | Path) -> list[Document]:
    """Load a single file based on its extension.

    Args:
        file_path: Path to file.

    Returns:
        List of documents from the file.

    Raises:
        ValueError: If file type is not supported.
        FileNotFoundError: If file doesn't exist.
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return load_pdf(file_path)
    elif suffix in [".md", ".markdown", ".txt"]:
        return load_text_file(file_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def detect_source_type(source: str) -> str:
    """Detect whether source is URL, file, or directory.

    Args:
        source: Source string (URL, file path, or directory path).

    Returns:
        One of: 'url', 'file', 'directory'
    """
    # Check if it's a URL
    if source.startswith(("http://", "https://", "ftp://")):
        return "url"

    # Check if it's a path
    path = Path(source)
    if path.exists():
        if path.is_dir():
            return "directory"
        elif path.is_file():
            return "file"

    # If it doesn't exist but looks like a URL, treat as URL
    if "://" in source or source.startswith("www."):
        return "url"

    # Default to file (will raise FileNotFoundError if it doesn't exist)
    return "file"


def load_documents_from_sources(
    sources: list[str],
    glob_pattern: str = "**/*.{pdf,md,txt}",
) -> list[Document]:
    """Load documents from mixed sources (URLs, files, directories).

    Automatically detects source type and uses appropriate loader.

    Args:
        sources: List of URLs, file paths, or directory paths.
        glob_pattern: Pattern for directory searches.

    Returns:
        List of documents from all sources.
    """
    from .document_loader import load_documents_from_urls

    all_docs = []
    urls = []

    for source in sources:
        source_type = detect_source_type(source)

        if source_type == "url":
            urls.append(source)
        elif source_type == "directory":
            docs = load_directory(source, glob_pattern)
            all_docs.extend(docs)
        elif source_type == "file":
            docs = load_file(source)
            all_docs.extend(docs)

    # Batch load URLs
    if urls:
        docs = load_documents_from_urls(urls)
        all_docs.extend(docs)

    return all_docs
