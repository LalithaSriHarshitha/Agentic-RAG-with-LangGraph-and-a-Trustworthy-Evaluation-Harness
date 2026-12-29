"""Document loading and vector store setup for the RAG agent."""

import hashlib
import logging
import os
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Union

# Set default USER_AGENT if not already set to suppress warning from WebBaseLoader
if "USER_AGENT" not in os.environ:
    os.environ["USER_AGENT"] = "rag-agent/0.1.0"

from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from .llm_providers import get_embeddings_from_config

if TYPE_CHECKING:
    from langchain_community.vectorstores import LanceDB

logger = logging.getLogger(__name__)

# Version for parser/chunker - increment when chunking strategy changes
PARSER_VERSION = "1.0"


def _generate_doc_id(source_path: str, content: str | None = None) -> str:
    """Generate a stable document ID.

    Uses hash of content if available, otherwise uses hash of path.

    Args:
        source_path: Source path or URL of the document.
        content: Optional document content to hash.

    Returns:
        Stable document ID as a hex string.
    """
    if content:
        # Hash content for stable ID
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    else:
        # Fallback to hashing path
        return hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:16]


def _generate_chunk_id(doc_id: str, chunk_index: int, offset: int = 0) -> str:
    """Generate a stable chunk ID.

    Format: doc_id:chunk_index:offset

    Args:
        doc_id: Document ID.
        chunk_index: Index of chunk within document.
        offset: Character offset within document (default 0).

    Returns:
        Stable chunk ID string.
    """
    return f"{doc_id}:{chunk_index}:{offset}"


def load_documents_from_urls(urls: list[str]) -> list[Document]:
    """Load documents from a list of URLs.

    Adds initial citation metadata to documents including source_url and doc_id.

    Args:
        urls: List of URLs to load documents from.

    Returns:
        List of loaded documents with citation metadata.
    """
    all_docs = []
    ingested_at = datetime.now(timezone.utc).isoformat()

    # Set user agent to identify requests and suppress warning
    user_agent = os.getenv(
        "USER_AGENT",
        "rag-agent/0.1.0",
    )
    header_template = {"User-Agent": user_agent}

    for url in urls:
        loader = WebBaseLoader(url, header_template=header_template)
        docs = loader.load()

        for doc in docs:
            # Generate stable doc_id from content or URL
            doc_id = _generate_doc_id(url, doc.page_content)

            # Enhance metadata with citation fields
            metadata = doc.metadata.copy() if doc.metadata else {}
            metadata.update(
                {
                    "doc_id": doc_id,
                    "source_url": url,
                    "source_path": url,  # For URLs, source_path == source_url
                    "ingested_at": ingested_at,
                    "parser_version": PARSER_VERSION,
                }
            )

            # Preserve existing metadata like page numbers if present
            if "page" in metadata:
                metadata["page_start"] = metadata["page"]
                metadata["page_end"] = metadata["page"]

            # Create new document with enhanced metadata
            enhanced_doc = Document(
                page_content=doc.page_content,
                metadata=metadata,
            )
            all_docs.append(enhanced_doc)

    return all_docs


def _preserve_code_blocks(text: str) -> tuple[str, dict[int, str]]:
    """Extract and preserve code blocks from text.

    Args:
        text: Text that may contain code blocks.

    Returns:
        Tuple of (text_with_placeholders, code_blocks_dict) where:
        - text_with_placeholders: Text with code blocks replaced by placeholders
        - code_blocks_dict: Dictionary mapping placeholder index to original code block
    """
    import re

    # Pattern for markdown code blocks
    code_block_pattern = r"```[\w]*\n(.*?)```"
    code_blocks = {}
    placeholder_counter = 0

    def replace_code_block(match):
        nonlocal placeholder_counter
        code_content = match.group(0)
        placeholder = f"__CODE_BLOCK_{placeholder_counter}__"
        code_blocks[placeholder_counter] = code_content
        placeholder_counter += 1
        return placeholder

    text_with_placeholders = re.sub(code_block_pattern, replace_code_block, text, flags=re.DOTALL)

    return text_with_placeholders, code_blocks


def _restore_code_blocks(text: str, code_blocks: dict[int, str]) -> str:
    """Restore code blocks from placeholders.

    Args:
        text: Text with code block placeholders.
        code_blocks: Dictionary mapping placeholder index to code block.

    Returns:
        Text with code blocks restored.
    """
    for idx, code_block in code_blocks.items():
        placeholder = f"__CODE_BLOCK_{idx}__"
        text = text.replace(placeholder, code_block)
    return text


def split_documents(
    documents: list[Document],
    chunk_size: int = 100,
    chunk_overlap: int = 50,
    use_structure_aware: bool = True,
) -> list[Document]:
    """Split documents into smaller chunks with citation metadata.

    Uses structure-aware chunking by default: splits on headings first,
    then splits into token-length chunks. Preserves code blocks intact.

    Preserves and enhances citation metadata including chunk_id, page numbers,
    and source information for proper citation tracking.

    Args:
        documents: List of documents to split.
        chunk_size: Target size of each chunk in tokens.
        chunk_overlap: Number of overlapping tokens between chunks.
        use_structure_aware: If True, use structure-aware chunking (split on
            headings first). If False, use simple recursive splitting.

    Returns:
        List of document chunks with citation metadata.
    """
    all_chunks = []
    created_at = datetime.now(timezone.utc).isoformat()

    for doc in documents:
        metadata = doc.metadata.copy() if doc.metadata else {}
        doc_id = metadata.get("doc_id") or _generate_doc_id(
            metadata.get("source_path") or metadata.get("source_url", ""), doc.page_content
        )

        # Stage 1: Split on headings if structure-aware and markdown detected
        if use_structure_aware and (
            "#" in doc.page_content or "##" in doc.page_content or "###" in doc.page_content
        ):
            try:
                # Detect markdown structure and split on headers
                headers_to_split_on = [
                    ("#", "Header 1"),
                    ("##", "Header 2"),
                    ("###", "Header 3"),
                ]
                markdown_splitter = MarkdownHeaderTextSplitter(
                    headers_to_split_on=headers_to_split_on
                )
                header_splits = markdown_splitter.split_text(doc.page_content)

                # Convert to Document objects with metadata
                header_docs = []
                for split in header_splits:
                    split_metadata = split.metadata.copy() if split.metadata else metadata.copy()
                    # Extract section title from header metadata
                    section_title = None
                    for header_key in ["Header 1", "Header 2", "Header 3"]:
                        if header_key in split.metadata:
                            section_title = split.metadata[header_key]
                            break
                    if section_title:
                        split_metadata["section_title"] = section_title
                    header_docs.append(
                        Document(page_content=split.page_content, metadata=split_metadata)
                    )
                header_splits = header_docs
            except Exception as e:
                # Fallback to simple splitting if markdown splitting fails
                logger.debug("Markdown header splitting failed, using fallback: %s", e)
                header_splits = [doc]
        else:
            # No structure-aware splitting, process document as-is
            header_splits = [doc]

        # Stage 2: Further split each section into token-length chunks
        # TODO: this tries to use an OpenAI model by default
        text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # Track chunk indices per document
        doc_chunk_indices = {}

        for section_doc in header_splits:
            section_content = (
                section_doc.page_content if isinstance(section_doc, Document) else section_doc
            )
            section_metadata = (
                section_doc.metadata.copy()
                if isinstance(section_doc, Document) and section_doc.metadata
                else metadata.copy()
            )

            # Preserve code blocks before splitting
            content_with_placeholders, code_blocks = _preserve_code_blocks(section_content)

            # Create temporary document for splitting
            temp_doc = Document(page_content=content_with_placeholders, metadata=section_metadata)
            section_chunks = text_splitter.split_documents([temp_doc])

            # Restore code blocks in chunks
            for chunk in section_chunks:
                chunk.page_content = _restore_code_blocks(chunk.page_content, code_blocks)

                # Update metadata
                chunk_metadata = (
                    chunk.metadata.copy() if chunk.metadata else section_metadata.copy()
                )

                # Track chunk index per document
                if doc_id not in doc_chunk_indices:
                    doc_chunk_indices[doc_id] = 0
                chunk_index = doc_chunk_indices[doc_id]
                doc_chunk_indices[doc_id] += 1

                # Generate stable chunk_id
                chunk_id = _generate_chunk_id(doc_id, chunk_index)

                # Update metadata with citation fields
                chunk_metadata.update(
                    {
                        "doc_id": doc_id,
                        "chunk_id": chunk_id,
                        "created_at": created_at,
                        "parser_version": PARSER_VERSION,
                    }
                )

                # Preserve section_title if present
                if "section_title" in section_metadata and "section_title" not in chunk_metadata:
                    chunk_metadata["section_title"] = section_metadata["section_title"]

                # Preserve source_path/source_url if present
                if "source_path" not in chunk_metadata:
                    chunk_metadata["source_path"] = metadata.get("source_path") or metadata.get(
                        "source_url", ""
                    )
                if "source_url" not in chunk_metadata:
                    chunk_metadata["source_url"] = metadata.get("source_url") or metadata.get(
                        "source_path", ""
                    )

                # Preserve ingested_at from parent if present
                if "ingested_at" not in chunk_metadata:
                    chunk_metadata["ingested_at"] = metadata.get("ingested_at", created_at)

                # Preserve page numbers if present
                if "page" in metadata and "page_start" not in chunk_metadata:
                    page_num = metadata["page"]
                    chunk_metadata["page_start"] = page_num
                    chunk_metadata["page_end"] = page_num

                # Create enhanced chunk
                enhanced_chunk = Document(
                    page_content=chunk.page_content,
                    metadata=chunk_metadata,
                )
                all_chunks.append(enhanced_chunk)

    return all_chunks


def create_vector_store(
    documents: list[Document],
    embeddings: Embeddings | None = None,
    vectorstore_type: str = "in_memory",
    vectorstore_path: str | None = None,
    table_name: str = "documents",
    mode: str = "overwrite",
    reuse_existing: bool = False,
) -> Union[InMemoryVectorStore, "LanceDB"]:
    """Create a vector store from documents.

    This function supports both in-memory and persistent (LanceDB) vector stores.
    By default, it uses an in-memory vector store for simplicity. For production
    use cases requiring persistence, use vectorstore_type="lancedb".

    Args:
        documents: List of documents to index.
        embeddings: Optional embeddings model. Defaults to Ollama embeddings.
        vectorstore_type: Type of vector store to create. Options:
            - "in_memory" (default): In-memory store, no persistence
            - "lancedb": Persistent LanceDB store
        vectorstore_path: Path for LanceDB persistence. Required when
            vectorstore_type="lancedb". Can be relative (e.g., "./vectorstore")
            or absolute (e.g., "/path/to/vectorstore").
        table_name: Table name for LanceDB. Default: "documents".
        mode: Mode for LanceDB when creating/updating table. Options:
            - "overwrite" (default): Replace existing table
            - "append": Add to existing table
        reuse_existing: If True and table exists, reuse existing store without
            re-indexing documents. Only applies to LanceDB. Default: False.

    Returns:
        Initialized vector store with indexed documents (InMemoryVectorStore or LanceDB).

    Raises:
        ImportError: If LanceDB is required but not installed.
        ValueError: If vectorstore_path is not provided for LanceDB.

    Examples:
        # In-memory store (default, backward compatible)
        >>> store = create_vector_store(documents)

        # Persistent LanceDB store
        >>> store = create_vector_store(
        ...     documents,
        ...     vectorstore_type="lancedb",
        ...     vectorstore_path="./my_vectorstore"
        ... )

        # Reuse existing LanceDB store
        >>> store = create_vector_store(
        ...     documents,
        ...     vectorstore_type="lancedb",
        ...     vectorstore_path="./my_vectorstore",
        ...     reuse_existing=True
        ... )
    """
    if vectorstore_type == "lancedb":
        try:
            import lancedb  # type: ignore[import-untyped]
            from langchain_community.vectorstores import LanceDB  # type: ignore[import-untyped]
        except ImportError:
            raise ImportError(
                "LanceDB is required for vectorstore_type='lancedb'. "
                "Install with: pip install 'rag-agent[vectorstore]' or pip install lancedb"
            )

        if vectorstore_path is None:
            raise ValueError(
                "vectorstore_path is required when vectorstore_type='lancedb'. "
                "Specify a path like './vectorstore' or '/path/to/db'"
            )

        if embeddings is None:
            embeddings = get_embeddings_from_config()

        # Connect to LanceDB
        db = lancedb.connect(vectorstore_path)

        # Check if table exists and reuse_existing is True
        if reuse_existing:
            try:
                db.open_table(table_name)  # Check if table exists
                # Table exists, return existing store without re-indexing
                return LanceDB(
                    connection=db,
                    table_name=table_name,
                    embedding=embeddings,
                )
            except Exception as e:
                # Table doesn't exist, fall through to create new
                logger.debug("Table '%s' not found for reuse, will create new: %s", table_name, e)

        # If mode is "overwrite", explicitly drop existing table first
        # This prevents panics when the table is corrupted
        if mode == "overwrite":
            try:
                # Check if table exists by trying to list it
                table_names = db.list_tables()
                if table_name in table_names:
                    # Drop the existing table to ensure clean overwrite
                    # This handles corrupted tables gracefully
                    db.drop_table(table_name)
            except Exception as e:
                # If listing fails (e.g., database is corrupted),
                # try to drop anyway - it will fail silently if table doesn't exist
                logger.debug("Could not list tables, attempting forced drop: %s", e)
                try:
                    db.drop_table(table_name)
                except Exception as drop_error:
                    # Table might not exist or be in a bad state, continue anyway
                    # We'll try to create it fresh below
                    logger.debug("Could not drop table '%s': %s", table_name, drop_error)

        # Create new vector store
        # After dropping, mode="overwrite" will work correctly (or create new if dropped)
        return LanceDB.from_documents(
            documents=documents,
            embedding=embeddings,
            connection=db,
            table_name=table_name,
            mode=mode,  # Use the requested mode (overwrite or append)
        )
    else:
        # Existing in-memory implementation (default, backward compatible)
        if embeddings is None:
            embeddings = get_embeddings_from_config()

        return InMemoryVectorStore.from_documents(
            documents=documents,
            embedding=embeddings,
        )


def create_retriever_from_urls(
    urls: list[str],
    chunk_size: int = 100,
    chunk_overlap: int = 50,
    embeddings: Embeddings | None = None,
    vectorstore_type: str = "in_memory",
    vectorstore_path: str | None = None,
    table_name: str = "documents",
    mode: str = "overwrite",
    reuse_existing: bool = False,
    enable_hybrid: bool = True,
    hybrid_weights: list[float] | None = None,
    hybrid_top_k: int = 20,  # Increased from 5 for better recall
    enable_reranking: bool = True,
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    rerank_top_k: int | None = None,
    enable_knowledge_graph: bool = False,
):
    """Create a retriever from a list of URLs.

    This is a convenience function that combines document loading,
    splitting, and vector store creation.

    Args:
        urls: List of URLs to load documents from.
        chunk_size: Target size of each chunk in tokens.
        chunk_overlap: Number of overlapping tokens between chunks.
        embeddings: Optional embeddings model.
        vectorstore_type: Type of vector store to create. Options:
            - "in_memory" (default): In-memory store, no persistence
            - "lancedb": Persistent LanceDB store
        vectorstore_path: Path for LanceDB persistence. Required when
            vectorstore_type="lancedb".
        table_name: Table name for LanceDB. Default: "documents".
        mode: Mode for LanceDB when creating/updating table. Options:
            - "overwrite" (default): Replace existing table
            - "append": Add to existing table
        reuse_existing: If True and table exists, reuse existing store without
            re-indexing documents. Only applies to LanceDB. Default: False.
        enable_hybrid: Enable hybrid retrieval (BM25 + Dense). Default True.
        hybrid_weights: Weights for [BM25, Dense]. Defaults to [0.5, 0.5].
        hybrid_top_k: Number of results for hybrid retrieval. Default 20.
        enable_reranking: Enable cross-encoder reranking. Default True.
        rerank_model: Cross-encoder model name. Default "cross-encoder/ms-marco-MiniLM-L-6-v2".
        rerank_top_k: Number of documents to rerank. Default: hybrid_top_k * 2.
        enable_knowledge_graph: Enable knowledge graph extraction and retrieval. Default False.

    Returns:
        A retriever that can search the indexed documents.
    """
    documents = load_documents_from_urls(urls)
    doc_splits = split_documents(documents, chunk_size, chunk_overlap)
    vectorstore = create_vector_store(
        doc_splits,
        embeddings,
        vectorstore_type=vectorstore_type,
        vectorstore_path=vectorstore_path,
        table_name=table_name,
        mode=mode,
        reuse_existing=reuse_existing,
    )
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": hybrid_top_k})

    if enable_hybrid:
        from rag_agent.retrieval.hybrid_retriever import create_hybrid_retriever

        # Create reranker if enabled
        reranker = None
        if enable_reranking:
            from rag_agent.retrieval.reranker import CrossEncoderReranker

            reranker = CrossEncoderReranker(model_name=rerank_model)

        # Create knowledge graph retriever if enabled
        kg_retriever = None
        if enable_knowledge_graph:
            # Use enhanced KG by default (domain-agnostic, better accuracy)
            from rag_agent.retrieval.domain_agnostic_kg import (
                EnhancedKnowledgeGraphBuilder,
                EnhancedKnowledgeGraphRetriever,
            )

            kg_builder = EnhancedKnowledgeGraphBuilder(
                spacy_model="en_core_web_lg",
                min_entity_confidence=0.4,
                min_relation_confidence=0.5,
            )
            kg_graph, entity_to_chunks = kg_builder.build_graph(doc_splits)
            if kg_graph and kg_graph.number_of_nodes() > 0:
                kg_retriever = EnhancedKnowledgeGraphRetriever(
                    knowledge_graph=kg_graph,
                    documents=doc_splits,
                    entity_to_chunks=entity_to_chunks,
                    max_hops=2,
                    confidence_decay=0.7,
                    use_semantic_matching=True,
                )
                logger.info(
                    "Knowledge graph built: %d entities, %d relations",
                    kg_graph.number_of_nodes(),
                    kg_graph.number_of_edges(),
                )

        return create_hybrid_retriever(
            dense_retriever=dense_retriever,
            documents=doc_splits,
            weights=hybrid_weights,
            top_k=hybrid_top_k,
            reranker=reranker,
            rerank_top_k=rerank_top_k,
            kg_retriever=kg_retriever,
        )
    else:
        return dense_retriever
