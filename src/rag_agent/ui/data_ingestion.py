"""Data ingestion UI components for the Streamlit UI."""

import logging
from pathlib import Path
from typing import Any

import streamlit as st

from rag_agent.document_loader import create_vector_store, split_documents
from rag_agent.file_loader import load_documents_from_sources
from rag_agent.llm_providers import get_embeddings_from_config

logger = logging.getLogger(__name__)


def render_data_ingestion_ui() -> None:
    """Render the data ingestion UI section."""
    st.header("Add Documents to Index")

    # Check if an index is selected
    if "current_index_path" not in st.session_state or not st.session_state.current_index_path:
        st.warning("Please select or create an index first.")
        return

    store_path = st.session_state.current_index_path
    table_name = st.session_state.get("current_index_table", "documents")

    # Ingestion method selection
    method = st.radio(
        "Select ingestion method:",
        ["Upload Files", "Select Directory", "Enter URLs"],
        horizontal=True,
    )

    if method == "Upload Files":
        _render_file_upload(store_path, table_name)
    elif method == "Select Directory":
        _render_directory_upload(store_path, table_name)
    elif method == "Enter URLs":
        _render_url_upload(store_path, table_name)


def _render_file_upload(store_path: str, table_name: str) -> None:
    """Render file upload UI."""
    st.subheader("Upload Files")

    uploaded_files = st.file_uploader(
        "Choose files to index",
        type=["pdf", "md", "txt", "markdown"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        st.write(f"Selected {len(uploaded_files)} file(s)")

        # Configuration
        with st.expander("Indexing Options"):
            chunk_size = st.number_input("Chunk Size", min_value=50, max_value=2000, value=500)
            chunk_overlap = st.number_input("Chunk Overlap", min_value=0, max_value=500, value=100)
            mode = st.radio("Mode", ["append", "overwrite"], horizontal=True)

        if st.button("Index Files", type="primary"):
            _index_uploaded_files(
                uploaded_files, store_path, table_name, chunk_size, chunk_overlap, mode
            )


def _render_directory_upload(store_path: str, table_name: str) -> None:
    """Render directory selection UI."""
    st.subheader("Index Directory")

    directory_path = st.text_input("Directory Path", placeholder="/path/to/documents")

    if directory_path:
        path = Path(directory_path)
        if not path.exists():
            st.error(f"Directory not found: {directory_path}")
            return
        if not path.is_dir():
            st.error(f"Path is not a directory: {directory_path}")
            return

        # Configuration
        with st.expander("Indexing Options"):
            glob_pattern = st.text_input(
                "File Pattern", value="**/*.{pdf,md,txt}", help="Glob pattern for file matching"
            )
            chunk_size = st.number_input("Chunk Size", min_value=50, max_value=2000, value=500)
            chunk_overlap = st.number_input("Chunk Overlap", min_value=0, max_value=500, value=100)
            mode = st.radio("Mode", ["append", "overwrite"], horizontal=True)

        if st.button("Index Directory", type="primary"):
            _index_directory(
                directory_path,
                glob_pattern,
                store_path,
                table_name,
                chunk_size,
                chunk_overlap,
                mode,
            )


def _render_url_upload(store_path: str, table_name: str) -> None:
    """Render URL input UI."""
    st.subheader("Index URLs")

    urls_text = st.text_area(
        "Enter URLs (one per line)",
        placeholder="https://example.com/doc1\nhttps://example.com/doc2",
        height=150,
    )

    if urls_text:
        urls = [url.strip() for url in urls_text.split("\n") if url.strip()]
        st.write(f"Found {len(urls)} URL(s)")

        # Configuration
        with st.expander("Indexing Options"):
            chunk_size = st.number_input("Chunk Size", min_value=50, max_value=2000, value=500)
            chunk_overlap = st.number_input("Chunk Overlap", min_value=0, max_value=500, value=100)
            mode = st.radio("Mode", ["append", "overwrite"], horizontal=True)

        if st.button("Index URLs", type="primary"):
            _index_urls(urls, store_path, table_name, chunk_size, chunk_overlap, mode)


def _embeddings_or_error() -> Any | None:
    """Create the embeddings model, reporting failures in the UI.

    Returns:
        The embeddings object, or None if creation failed (an error is shown).
    """
    try:
        return get_embeddings_from_config()
    except Exception as e:  # provider-specific errors: surface any of them to the user
        error_msg = str(e)
        if "api_key" in error_msg.lower() or "OPENAI_API_KEY" in error_msg:
            st.error(
                f"API key error: {error_msg}\n\n"
                "Please set your API key in the .env file or environment variables. "
                "For OpenAI, set OPENAI_API_KEY. For other providers, check the documentation."
            )
        else:
            st.error(f"Error creating embeddings: {error_msg}")
        logger.exception("Error creating embeddings")
        return None


def _refresh_after_indexing(store_path: str, table_name: str) -> None:
    """Drop the cached agent and refresh index stats for a store that just changed."""
    if "agent_instance" in st.session_state and store_path in st.session_state.agent_instance:
        del st.session_state.agent_instance[store_path]

    if "index_stats" in st.session_state:
        from rag_agent.ui.index_manager import get_index_info

        try:
            st.session_state.index_stats[store_path] = get_index_info(store_path, table_name)
        except Exception as e:  # stats are cosmetic; never fail indexing over them
            logger.error("Error refreshing index stats: %s", e)


def _split_embed_and_store(
    documents: list[Any],
    store_path: str,
    table_name: str,
    chunk_size: int,
    chunk_overlap: int,
    mode: str,
    progress_bar: Any,
    status_text: Any,
    split_progress: float,
    empty_content_hint: str,
) -> None:
    """Shared indexing pipeline: validate, split, embed, store and refresh the UI.

    Args:
        documents: Loaded documents (possibly empty or without text).
        store_path: LanceDB store path.
        table_name: LanceDB table name.
        chunk_size: Chunk size in tokens.
        chunk_overlap: Chunk overlap in tokens.
        mode: Vector store mode ("overwrite" or "append").
        progress_bar: Streamlit progress bar.
        status_text: Streamlit status placeholder.
        split_progress: Progress value to show after splitting.
        empty_content_hint: Source-specific hint shown when documents contain no text.
    """
    documents_with_content = [
        doc for doc in documents if doc.page_content and doc.page_content.strip()
    ]
    if not documents_with_content:
        st.error(
            "Documents were loaded but contain no text content. "
            f"This may happen if {empty_content_hint}."
        )
        return

    status_text.text(
        f"Loaded {len(documents_with_content)} document(s) with content. Splitting into chunks..."
    )
    doc_splits = split_documents(documents_with_content, chunk_size, chunk_overlap)
    progress_bar.progress(split_progress)

    if not doc_splits:
        st.error(
            "No chunks were created from the documents. "
            "This may happen if the documents are empty or contain no text content."
        )
        return

    status_text.text(f"Creating embeddings and indexing {len(doc_splits)} chunk(s)...")
    embeddings = _embeddings_or_error()
    if embeddings is None:
        return

    try:
        create_vector_store(
            doc_splits,
            embeddings=embeddings,
            vectorstore_type="lancedb",
            vectorstore_path=store_path,
            table_name=table_name,
            mode=mode,
        )
    except ValueError as e:
        st.error(f"Validation error: {e}")
        logger.exception("Validation error in create_vector_store")
        return
    progress_bar.progress(1.0)

    sources_indexed = {
        doc.metadata["source_path"] for doc in doc_splits if "source_path" in doc.metadata
    }
    status_text.text("")
    st.success(
        f"Successfully indexed {len(doc_splits)} chunks from {len(sources_indexed)} source(s)"
    )

    _refresh_after_indexing(store_path, table_name)
    st.rerun()


def _index_uploaded_files(
    uploaded_files: list[Any],
    store_path: str,
    table_name: str,
    chunk_size: int,
    chunk_overlap: int,
    mode: str,
) -> None:
    """Index uploaded files."""
    import tempfile

    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        status_text.text("Saving uploaded files...")
        temp_dir = Path(tempfile.mkdtemp())
        file_paths = []

        for i, uploaded_file in enumerate(uploaded_files):
            file_path = temp_dir / uploaded_file.name
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            file_paths.append(str(file_path))
            progress_bar.progress((i + 1) / len(uploaded_files) * 0.3)

        status_text.text("Loading documents...")
        documents = load_documents_from_sources(file_paths)
        progress_bar.progress(0.5)

        if not documents:
            st.error("No documents could be loaded from the uploaded files.")
            return

        _split_embed_and_store(
            documents,
            store_path,
            table_name,
            chunk_size,
            chunk_overlap,
            mode,
            progress_bar,
            status_text,
            split_progress=0.7,
            empty_content_hint="the PDF is image-only or corrupted",
        )
    except Exception as e:
        st.error(f"Error indexing files: {e}")
        logger.exception("Error indexing uploaded files")


def _index_directory(
    directory_path: str,
    glob_pattern: str,
    store_path: str,
    table_name: str,
    chunk_size: int,
    chunk_overlap: int,
    mode: str,
) -> None:
    """Index directory."""
    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        status_text.text("Loading documents from directory...")
        documents = load_documents_from_sources([directory_path], glob_pattern)
        progress_bar.progress(0.3)

        if not documents:
            st.error("No documents found in the specified directory.")
            return

        _split_embed_and_store(
            documents,
            store_path,
            table_name,
            chunk_size,
            chunk_overlap,
            mode,
            progress_bar,
            status_text,
            split_progress=0.6,
            empty_content_hint="the files are image-only or corrupted",
        )
    except Exception as e:
        st.error(f"Error indexing directory: {e}")
        logger.exception("Error indexing directory")


def _index_urls(
    urls: list[str],
    store_path: str,
    table_name: str,
    chunk_size: int,
    chunk_overlap: int,
    mode: str,
) -> None:
    """Index URLs."""
    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        status_text.text(f"Loading documents from {len(urls)} URL(s)...")
        documents = load_documents_from_sources(urls)
        progress_bar.progress(0.3)

        if not documents:
            st.error("No documents could be loaded from the URLs.")
            return

        _split_embed_and_store(
            documents,
            store_path,
            table_name,
            chunk_size,
            chunk_overlap,
            mode,
            progress_bar,
            status_text,
            split_progress=0.6,
            empty_content_hint="the URLs point to image-only content",
        )
    except Exception as e:
        st.error(f"Error indexing URLs: {e}")
        logger.exception("Error indexing URLs")
