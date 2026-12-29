"""Main agent module for the agentic RAG agent."""

import logging
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import HumanMessage

from .context_policy import ContextPolicy
from .document_loader import create_vector_store, load_documents_from_urls, split_documents
from .graph import build_rag_graph, create_retriever_tool
from .instrumentation import ExecutionTrace, extract_trace_from_state
from .llm_providers import LLMProvider, get_embeddings_from_config
from .message_utils import content_to_text
from .retrieval_filters import MetadataFilter

logger = logging.getLogger(__name__)


class RAGAgent:
    """Agentic RAG Agent that intelligently retrieves and answers questions.

    This agent implements a retrieval-augmented generation system that:
    1. Decides whether retrieval is needed for a given question
    2. Retrieves relevant documents from the knowledge base
    3. Grades document relevance
    4. Rewrites questions when retrieval yields irrelevant results
    5. Generates answers from relevant context

    Example:
        >>> agent = RAGAgent.from_urls(
        ...     urls=["https://example.com/doc1", "https://example.com/doc2"],
        ...     tool_description="Search company documentation"
        ... )
        >>> response = agent.query("What is the return policy?")
        >>> print(response)
    """

    def __init__(
        self,
        retriever,
        model: BaseLanguageModel | None = None,
        model_name: str | None = None,
        model_provider: str | LLMProvider = LLMProvider.OLLAMA,
        temperature: float = 0,
        max_tokens: int | None = None,
        tool_name: str = "retrieve",
        tool_description: str = "Search and return information from the knowledge base.",
        enable_hyde: bool = True,
        hyde_temperature: float = 0.1,
        hyde_max_tokens: int = 120,
        hyde_enable_caching: bool = True,
        hyde_use_smart_routing: bool = True,
        max_retrieval_attempts: int = 2,
        enable_query_decomposition: bool = True,
        grounded_only: bool = False,
        context_policy: ContextPolicy | None = None,
        metadata_filter: MetadataFilter | None = None,
        max_per_source: int | None = None,
        enable_mmr: bool = False,
        mmr_lambda: float = 0.5,
        embeddings: Embeddings | None = None,  # Required if enable_mmr=True
        **llm_kwargs: Any,
    ):
        """Initialize the RAG agent.

        Args:
            retriever: A retriever for fetching relevant documents.
            model: Optional pre-configured chat model.
            model_name: Model name to use if model not provided.
            model_provider: LLM provider to use (ollama, openai, google). Defaults to Ollama.
            temperature: Temperature for model responses.
            max_tokens: Maximum tokens to generate.
            tool_name: Name for the retriever tool.
            tool_description: Description for the retriever tool.
            enable_hyde: Enable HyDE query expansion (default True).
            hyde_temperature: Temperature for HyDE expansion (default 0.1).
            hyde_max_tokens: Max tokens for HyDE expansion (default 120).
            hyde_enable_caching: Enable caching for HyDE (default True).
            hyde_use_smart_routing: Use smart routing for HyDE (default True).
            max_retrieval_attempts: Maximum retrieval attempts when using
                evidence-gap critic (default 2).
            enable_query_decomposition: Enable query decomposition planner for complex
                queries (default True). Analyzes questions and creates subquestion plans.
            grounded_only: If True, answer strictly from the retrieved documents and say so when
                they don't contain the answer (no outside knowledge). Default False.
            context_policy: Optional ContextPolicy: a size budget for retrieved context and/or
                untrusted-data framing against prompt injection. Default: prompts unchanged.
            metadata_filter: Optional MetadataFilter for filtering retrieval results by
                source path, tags, or date ranges.
            max_per_source: Optional maximum documents per source (diversity constraint).
            enable_mmr: Enable Maximal Marginal Relevance for diversity in results.
                Requires embeddings parameter.
            mmr_lambda: MMR parameter balancing relevance (1.0) vs diversity (0.0).
                Default 0.5.
            embeddings: Embeddings model (required if enable_mmr=True).
            **llm_kwargs: Additional LLM-specific arguments.
        """
        self.retriever = retriever
        self.model = model
        self.model_name = model_name
        self.model_provider = model_provider
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.llm_kwargs = llm_kwargs

        # Create retriever tool with optional filtering
        self.retriever_tool = create_retriever_tool(
            retriever,
            name=tool_name,
            description=tool_description,
            metadata_filter=metadata_filter,
            max_per_source=max_per_source,
            enable_mmr=enable_mmr,
            mmr_lambda=mmr_lambda,
            embeddings=embeddings,
        )

        # Store evidence-gap critic settings
        self.max_retrieval_attempts = max_retrieval_attempts
        self.enable_query_decomposition = enable_query_decomposition

        # Build the graph
        self.graph = build_rag_graph(
            retriever_tool=self.retriever_tool,
            model=self.model,
            model_name=self.model_name,
            model_provider=self.model_provider,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            enable_hyde=enable_hyde,
            hyde_temperature=hyde_temperature,
            hyde_max_tokens=hyde_max_tokens,
            hyde_enable_caching=hyde_enable_caching,
            hyde_use_smart_routing=hyde_use_smart_routing,
            max_retrieval_attempts=max_retrieval_attempts,
            enable_query_decomposition=enable_query_decomposition,
            grounded_only=grounded_only,
            context_policy=context_policy,
            **self.llm_kwargs,
        )

    @classmethod
    def _create_retriever_from_documents(
        cls,
        documents: list,
        embeddings: Embeddings,
        chunk_size: int,
        chunk_overlap: int,
        vectorstore_type: str,
        vectorstore_path: str | None,
        table_name: str,
        mode: str,
        reuse_existing: bool,
        enable_hybrid_retrieval: bool,
        hybrid_weights: list[float] | None,
        hybrid_top_k: int,
        enable_reranking: bool,
        rerank_model: str,
        rerank_top_k: int | None,
        enable_knowledge_graph: bool,
        retriever_k: int,
    ):
        """Create retriever from documents with all optional features.

        This is a helper method that extracts the common retriever creation logic
        shared by from_urls and from_documents.

        Args:
            documents: List of LangChain documents.
            embeddings: Embeddings model.
            chunk_size: Target size of each chunk in tokens.
            chunk_overlap: Number of overlapping tokens between chunks.
            vectorstore_type: Type of vector store to create.
            vectorstore_path: Path for persistent vector store.
            table_name: Table name for persistent vector store.
            mode: Mode for vector store creation (overwrite/append).
            reuse_existing: Whether to reuse existing vector store.
            enable_hybrid_retrieval: Enable hybrid retrieval (BM25 + Dense).
            hybrid_weights: Weights for [BM25, Dense, KG].
            hybrid_top_k: Number of results for hybrid retrieval.
            enable_reranking: Enable cross-encoder reranking.
            rerank_model: Cross-encoder model name.
            rerank_top_k: Number of documents to rerank.
            enable_knowledge_graph: Enable knowledge graph extraction and retrieval.
            retriever_k: Number of results for retriever.

        Returns:
            A retriever instance (HybridRetriever or dense retriever).
        """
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
        dense_retriever = vectorstore.as_retriever(search_kwargs={"k": retriever_k})

        # Skip hybrid retrieval if reusing existing store with no documents
        # (BM25 requires documents to build index)
        use_hybrid = enable_hybrid_retrieval and (doc_splits or not reuse_existing)

        if use_hybrid:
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
                top_k=retriever_k,
                reranker=reranker,
                rerank_top_k=rerank_top_k,
                kg_retriever=kg_retriever,
            )
        else:
            return dense_retriever

    @classmethod
    def from_urls(
        cls,
        urls: list[str],
        model: BaseLanguageModel | None = None,
        model_name: str | None = None,
        model_provider: str | LLMProvider = LLMProvider.OLLAMA,
        temperature: float = 0,
        max_tokens: int | None = None,
        chunk_size: int = 100,
        chunk_overlap: int = 50,
        embeddings: Embeddings | None = None,
        embeddings_provider: str | LLMProvider | None = None,
        embeddings_model: str | None = None,
        tool_name: str = "retrieve",
        tool_description: str = "Search and return information from the knowledge base.",
        enable_hyde: bool = True,
        hyde_temperature: float = 0.1,
        hyde_max_tokens: int = 120,
        hyde_enable_caching: bool = True,
        hyde_use_smart_routing: bool = True,
        max_retrieval_attempts: int = 2,
        enable_query_decomposition: bool = True,
        grounded_only: bool = False,
        context_policy: ContextPolicy | None = None,
        enable_hybrid_retrieval: bool = True,
        hybrid_weights: list[float] | None = None,
        hybrid_top_k: int = 20,  # Increased from 5 for better recall
        enable_reranking: bool = True,
        rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        rerank_top_k: int | None = None,
        enable_knowledge_graph: bool = False,
        retriever_top_k: int | None = None,  # For retriever configuration only
        vectorstore_type: str = "in_memory",
        vectorstore_path: str | None = None,
        table_name: str = "documents",
        mode: str = "overwrite",
        reuse_existing: bool = False,
        metadata_filter: MetadataFilter | None = None,
        max_per_source: int | None = None,
        enable_mmr: bool = False,
        mmr_lambda: float = 0.5,
        **llm_kwargs: Any,
    ) -> "RAGAgent":
        """Create a RAG agent from a list of URLs.

        This factory method handles the complete setup:
        1. Loading documents from URLs
        2. Splitting into chunks
        3. Creating embeddings and vector store
        4. Building the retriever
        5. Assembling the agent graph

        Args:
            urls: List of URLs to load documents from.
            model: Optional pre-configured chat model.
            model_name: Model name to use if model not provided.
            model_provider: LLM provider to use (ollama, openai, google). Defaults to Ollama.
            temperature: Temperature for model responses.
            max_tokens: Maximum tokens to generate.
            chunk_size: Target size of each chunk in tokens.
            chunk_overlap: Number of overlapping tokens between chunks.
            embeddings: Optional embeddings model.
            embeddings_provider: Embeddings provider to use. Defaults to same as model_provider.
            embeddings_model: Embeddings model name to use.
            tool_name: Name for the retriever tool.
            tool_description: Description for the retriever tool.
            enable_hyde: Enable HyDE query expansion (default True).
            hyde_temperature: Temperature for HyDE expansion (default 0.1).
            hyde_max_tokens: Max tokens for HyDE expansion (default 120).
            hyde_enable_caching: Enable caching for HyDE (default True).
            hyde_use_smart_routing: Use smart routing for HyDE (default True).
            max_retrieval_attempts: Maximum retrieval attempts when using
                evidence-gap critic (default 2).
            enable_query_decomposition: Enable query decomposition planner for complex
                queries (default True). Analyzes questions and creates subquestion plans.
            grounded_only: If True, answer strictly from the retrieved documents and say so when
                they don't contain the answer (no outside knowledge). Default False.
            context_policy: Optional ContextPolicy: a size budget for retrieved context and/or
                untrusted-data framing against prompt injection. Default: prompts unchanged.
            enable_hybrid_retrieval: Enable hybrid retrieval (BM25 + Dense) (default True).
            hybrid_weights: Weights for [BM25, Dense]. Defaults to [0.5, 0.5].
            hybrid_top_k: Number of results for hybrid retrieval (default 20).
            enable_reranking: Enable cross-encoder reranking (default True).
            rerank_model: Cross-encoder model name (default "cross-encoder/ms-marco-MiniLM-L-6-v2").
            rerank_top_k: Number of documents to rerank (default: hybrid_top_k * 2).
            enable_knowledge_graph: Enable knowledge graph extraction and retrieval (default False).
            metadata_filter: Optional MetadataFilter for filtering retrieval results.
            max_per_source: Optional maximum documents per source (diversity constraint).
            enable_mmr: Enable Maximal Marginal Relevance for diversity (default False).
            mmr_lambda: MMR parameter balancing relevance (1.0) vs diversity (0.0). Default 0.5.
            **llm_kwargs: Additional LLM-specific arguments.

        Returns:
            Initialized RAGAgent ready for queries.
        """
        # Load documents from URLs
        documents = load_documents_from_urls(urls)

        # Delegate to from_documents with all the same parameters
        return cls.from_documents(
            documents=documents,
            model=model,
            model_name=model_name,
            model_provider=model_provider,
            temperature=temperature,
            max_tokens=max_tokens,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embeddings=embeddings,
            embeddings_provider=embeddings_provider,
            embeddings_model=embeddings_model,
            tool_name=tool_name,
            tool_description=tool_description,
            enable_hyde=enable_hyde,
            hyde_temperature=hyde_temperature,
            hyde_max_tokens=hyde_max_tokens,
            hyde_enable_caching=hyde_enable_caching,
            hyde_use_smart_routing=hyde_use_smart_routing,
            max_retrieval_attempts=max_retrieval_attempts,
            enable_query_decomposition=enable_query_decomposition,
            grounded_only=grounded_only,
            context_policy=context_policy,
            enable_hybrid_retrieval=enable_hybrid_retrieval,
            hybrid_weights=hybrid_weights,
            hybrid_top_k=hybrid_top_k,
            enable_reranking=enable_reranking,
            rerank_model=rerank_model,
            rerank_top_k=rerank_top_k,
            enable_knowledge_graph=enable_knowledge_graph,
            retriever_top_k=retriever_top_k,
            vectorstore_type=vectorstore_type,
            vectorstore_path=vectorstore_path,
            table_name=table_name,
            mode=mode,
            reuse_existing=reuse_existing,
            metadata_filter=metadata_filter,
            max_per_source=max_per_source,
            enable_mmr=enable_mmr,
            mmr_lambda=mmr_lambda,
            **llm_kwargs,
        )

    @classmethod
    def from_documents(
        cls,
        documents: list,
        model: BaseLanguageModel | None = None,
        model_name: str | None = None,
        model_provider: str | LLMProvider = LLMProvider.OLLAMA,
        temperature: float = 0,
        max_tokens: int | None = None,
        chunk_size: int = 100,
        chunk_overlap: int = 50,
        embeddings: Embeddings | None = None,
        embeddings_provider: str | LLMProvider | None = None,
        embeddings_model: str | None = None,
        tool_name: str = "retrieve",
        tool_description: str = "Search and return information from the knowledge base.",
        enable_hyde: bool = True,
        hyde_temperature: float = 0.1,
        hyde_max_tokens: int = 120,
        hyde_enable_caching: bool = True,
        hyde_use_smart_routing: bool = True,
        max_retrieval_attempts: int = 2,
        enable_query_decomposition: bool = True,
        grounded_only: bool = False,
        context_policy: ContextPolicy | None = None,
        enable_hybrid_retrieval: bool = True,
        hybrid_weights: list[float] | None = None,
        hybrid_top_k: int = 20,  # Increased from 5 for better recall
        enable_reranking: bool = True,
        rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        rerank_top_k: int | None = None,
        enable_knowledge_graph: bool = False,
        retriever_top_k: int | None = None,  # For retriever configuration only
        vectorstore_type: str = "in_memory",
        vectorstore_path: str | None = None,
        table_name: str = "documents",
        mode: str = "overwrite",
        reuse_existing: bool = False,
        metadata_filter: MetadataFilter | None = None,
        max_per_source: int | None = None,
        enable_mmr: bool = False,
        mmr_lambda: float = 0.5,
        **llm_kwargs: Any,
    ) -> "RAGAgent":
        """Create a RAG agent from a list of documents.

        Args:
            documents: List of LangChain documents.
            model: Optional pre-configured chat model.
            model_name: Model name to use if model not provided.
            model_provider: LLM provider to use (ollama, openai, google). Defaults to Ollama.
            temperature: Temperature for model responses.
            max_tokens: Maximum tokens to generate.
            chunk_size: Target size of each chunk in tokens.
            chunk_overlap: Number of overlapping tokens between chunks.
            embeddings: Optional embeddings model.
            embeddings_provider: Embeddings provider to use. Defaults to same as model_provider.
            embeddings_model: Embeddings model name to use.
            tool_name: Name for the retriever tool.
            tool_description: Description for the retriever tool.
            enable_hyde: Enable HyDE query expansion (default True).
            hyde_temperature: Temperature for HyDE expansion (default 0.1).
            hyde_max_tokens: Max tokens for HyDE expansion (default 120).
            hyde_enable_caching: Enable caching for HyDE (default True).
            hyde_use_smart_routing: Use smart routing for HyDE (default True).
            max_retrieval_attempts: Maximum retrieval attempts when using
                evidence-gap critic (default 2).
            enable_query_decomposition: Enable query decomposition planner for complex
                queries (default True). Analyzes questions and creates subquestion plans.
            grounded_only: If True, answer strictly from the retrieved documents and say so when
                they don't contain the answer (no outside knowledge). Default False.
            context_policy: Optional ContextPolicy: a size budget for retrieved context and/or
                untrusted-data framing against prompt injection. Default: prompts unchanged.
            enable_hybrid_retrieval: Enable hybrid retrieval (BM25 + Dense) (default True).
            hybrid_weights: Weights for [BM25, Dense]. Defaults to [0.5, 0.5].
            hybrid_top_k: Number of results for hybrid retrieval (default 20).
            enable_reranking: Enable cross-encoder reranking (default True).
            rerank_model: Cross-encoder model name (default "cross-encoder/ms-marco-MiniLM-L-6-v2").
            rerank_top_k: Number of documents to rerank (default: hybrid_top_k * 2).
            enable_knowledge_graph: Enable knowledge graph extraction and retrieval (default False).
            metadata_filter: Optional MetadataFilter for filtering retrieval results.
            max_per_source: Optional maximum documents per source (diversity constraint).
            enable_mmr: Enable Maximal Marginal Relevance for diversity (default False).
            mmr_lambda: MMR parameter balancing relevance (1.0) vs diversity (0.0). Default 0.5.
            **llm_kwargs: Additional LLM-specific arguments.

        Returns:
            Initialized RAGAgent ready for queries.
        """
        # Create embeddings if not provided
        if embeddings is None:
            embeddings = get_embeddings_from_config(
                provider=embeddings_provider or model_provider,
                model_name=embeddings_model,
            )

        # Filter out retriever_top_k from llm_kwargs (it's for retriever config, not LLM)
        filtered_llm_kwargs = {k: v for k, v in llm_kwargs.items() if k != "retriever_top_k"}
        # Use retriever_top_k from parameter or llm_kwargs (for backward compatibility)
        actual_retriever_top_k = (
            retriever_top_k if retriever_top_k is not None else llm_kwargs.get("retriever_top_k")
        )
        # Use retriever_top_k if provided, otherwise use hybrid_top_k
        retriever_k = actual_retriever_top_k if actual_retriever_top_k is not None else hybrid_top_k

        # Use helper method to create retriever
        retriever = cls._create_retriever_from_documents(
            documents=documents,
            embeddings=embeddings,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            vectorstore_type=vectorstore_type,
            vectorstore_path=vectorstore_path,
            table_name=table_name,
            mode=mode,
            reuse_existing=reuse_existing,
            enable_hybrid_retrieval=enable_hybrid_retrieval,
            hybrid_weights=hybrid_weights,
            hybrid_top_k=hybrid_top_k,
            enable_reranking=enable_reranking,
            rerank_model=rerank_model,
            rerank_top_k=rerank_top_k,
            enable_knowledge_graph=enable_knowledge_graph,
            retriever_k=retriever_k,
        )

        return cls(
            retriever=retriever,
            model=model,
            model_name=model_name,
            model_provider=model_provider,
            temperature=temperature,
            max_tokens=max_tokens,
            tool_name=tool_name,
            tool_description=tool_description,
            enable_hyde=enable_hyde,
            hyde_temperature=hyde_temperature,
            hyde_max_tokens=hyde_max_tokens,
            hyde_enable_caching=hyde_enable_caching,
            hyde_use_smart_routing=hyde_use_smart_routing,
            max_retrieval_attempts=max_retrieval_attempts,
            enable_query_decomposition=enable_query_decomposition,
            grounded_only=grounded_only,
            context_policy=context_policy,
            metadata_filter=metadata_filter,
            max_per_source=max_per_source,
            enable_mmr=enable_mmr,
            mmr_lambda=mmr_lambda,
            embeddings=embeddings,
            **filtered_llm_kwargs,
        )

    def query(self, question: str) -> str:
        """Query the agent with a question.

        Args:
            question: The question to ask.

        Returns:
            The agent's response as a string.
        """
        result = self.graph.invoke({"messages": [HumanMessage(content=question)]})

        # Get the last message content
        last_message = result["messages"][-1]
        return content_to_text(last_message.content)

    def invoke(self, messages: list, config: dict | None = None) -> dict:
        """Invoke the agent with a list of messages.

        This provides lower-level access to the agent for more
        complex interaction patterns.

        Args:
            messages: List of messages to process.
            config: Optional LangGraph configuration (e.g., recursion_limit).

        Returns:
            The full result dictionary including all messages and execution trace.
        """
        # Set recursion limit to prevent infinite loops
        # Default is 25, but we allow up to 50 for complex queries
        if config is None:
            config = {"recursion_limit": 50}
        elif "recursion_limit" not in config:
            config["recursion_limit"] = 50

        result = self.graph.invoke({"messages": messages}, config=config)

        # Extract execution trace if present
        trace = extract_trace_from_state(result)
        if trace:
            result["__execution_trace__"] = trace

        return result

    async def ainvoke(self, messages: list, config: dict | None = None) -> dict:
        """Async invoke the agent with a list of messages.

        This provides async access to the agent for parallel execution.
        Uses LangGraph's native async support for better throughput.

        Args:
            messages: List of messages to process.
            config: Optional LangGraph configuration (e.g., recursion_limit).

        Returns:
            The full result dictionary including all messages and execution trace.
        """
        # Set recursion limit to prevent infinite loops
        # Default is 25, but we allow up to 50 for complex queries
        if config is None:
            config = {"recursion_limit": 50}
        elif "recursion_limit" not in config:
            config["recursion_limit"] = 50

        result = await self.graph.ainvoke({"messages": messages}, config=config)

        # Extract execution trace if present
        trace = extract_trace_from_state(result)
        if trace:
            result["__execution_trace__"] = trace

        return result

    def get_execution_trace(self, result: dict) -> ExecutionTrace:
        """Extract execution trace from agent invocation result.

        Args:
            result: Result dictionary from invoke().

        Returns:
            ExecutionTrace if available, None otherwise.
        """
        return extract_trace_from_state(result)


def create_rag_agent(
    urls: list[str] = None,
    documents: list = None,
    retriever=None,
    model: BaseLanguageModel | None = None,
    model_name: str | None = None,
    model_provider: str | LLMProvider = LLMProvider.OLLAMA,
    temperature: float = 0,
    max_tokens: int | None = None,
    chunk_size: int = 100,
    chunk_overlap: int = 50,
    embeddings: Embeddings | None = None,
    embeddings_provider: str | LLMProvider | None = None,
    embeddings_model: str | None = None,
    tool_name: str = "retrieve",
    tool_description: str = "Search and return information from the knowledge base.",
    enable_hyde: bool = True,
    hyde_temperature: float = 0.1,
    hyde_max_tokens: int = 120,
    hyde_enable_caching: bool = True,
    hyde_use_smart_routing: bool = True,
    max_retrieval_attempts: int = 2,
    enable_query_decomposition: bool = True,
    grounded_only: bool = False,
    context_policy: ContextPolicy | None = None,
    enable_hybrid_retrieval: bool = True,
    hybrid_weights: list[float] | None = None,
    hybrid_top_k: int = 20,  # Increased from 5 for better recall
    enable_reranking: bool = True,
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    rerank_top_k: int | None = None,
    enable_knowledge_graph: bool = False,
    retriever_top_k: int | None = None,  # For retriever configuration only
    vectorstore_type: str = "in_memory",
    vectorstore_path: str | None = None,
    table_name: str = "documents",
    mode: str = "overwrite",
    reuse_existing: bool = False,
    metadata_filter: MetadataFilter | None = None,
    max_per_source: int | None = None,
    enable_mmr: bool = False,
    mmr_lambda: float = 0.5,
    **llm_kwargs: Any,
) -> RAGAgent:
    """Convenience function to create a RAG agent.

    Provide one of: urls, documents, or retriever.

    Args:
        urls: List of URLs to load documents from.
        documents: List of LangChain documents.
        retriever: Pre-built retriever.
        model: Optional pre-configured chat model.
        model_name: Model name to use if model not provided.
        model_provider: LLM provider to use (ollama, openai, google). Defaults to Ollama.
        temperature: Temperature for model responses.
        max_tokens: Maximum tokens to generate.
        chunk_size: Target size of each chunk in tokens.
        chunk_overlap: Number of overlapping tokens between chunks.
        embeddings: Optional embeddings model.
        embeddings_provider: Embeddings provider to use. Defaults to same as model_provider.
        embeddings_model: Embeddings model name to use.
        tool_name: Name for the retriever tool.
        tool_description: Description for the retriever tool.
        enable_hyde: Enable HyDE query expansion (default True).
        hyde_temperature: Temperature for HyDE expansion (default 0.1).
        hyde_max_tokens: Max tokens for HyDE expansion (default 120).
        hyde_enable_caching: Enable caching for HyDE (default True).
        hyde_use_smart_routing: Use smart routing for HyDE (default True).
        max_retrieval_attempts: Maximum retrieval attempts when using
            evidence-gap critic (default 2).
        enable_query_decomposition: Enable query decomposition planner for complex
            queries (default True). Analyzes questions and creates subquestion plans.
        grounded_only: If True, answer strictly from the retrieved documents and say so when
            they don't contain the answer (no outside knowledge). Default False.
        context_policy: Optional ContextPolicy: a size budget for retrieved context and/or
            untrusted-data framing against prompt injection. Default: prompts unchanged.
        enable_hybrid_retrieval: Enable hybrid retrieval (BM25 + Dense) (default True).
        hybrid_weights: Weights for [BM25, Dense]. Defaults to [0.5, 0.5].
        hybrid_top_k: Number of results for hybrid retrieval (default 20).
        enable_reranking: Enable cross-encoder reranking (default True).
        rerank_model: Cross-encoder model name (default "cross-encoder/ms-marco-MiniLM-L-6-v2").
        rerank_top_k: Number of documents to rerank (default: hybrid_top_k * 2).
        enable_knowledge_graph: Enable knowledge graph extraction and retrieval (default False).
        metadata_filter: Optional MetadataFilter for filtering retrieval results.
        max_per_source: Optional maximum documents per source (diversity constraint).
        enable_mmr: Enable Maximal Marginal Relevance for diversity (default False).
        mmr_lambda: MMR parameter balancing relevance (1.0) vs diversity (0.0). Default 0.5.
        **llm_kwargs: Additional LLM-specific arguments.

    Returns:
        Initialized RAGAgent ready for queries.

    Raises:
        ValueError: If none of urls, documents, or retriever is provided.
    """
    # Filter out retriever_top_k from llm_kwargs (it's for retriever config, not LLM)
    filtered_llm_kwargs = {k: v for k, v in llm_kwargs.items() if k != "retriever_top_k"}
    # Use retriever_top_k from parameter or llm_kwargs (for backward compatibility)
    actual_retriever_top_k = (
        retriever_top_k if retriever_top_k is not None else llm_kwargs.get("retriever_top_k")
    )

    if urls is not None:
        return RAGAgent.from_urls(
            urls=urls,
            model=model,
            model_name=model_name,
            model_provider=model_provider,
            temperature=temperature,
            max_tokens=max_tokens,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embeddings=embeddings,
            embeddings_provider=embeddings_provider,
            embeddings_model=embeddings_model,
            tool_name=tool_name,
            tool_description=tool_description,
            enable_hyde=enable_hyde,
            hyde_temperature=hyde_temperature,
            hyde_max_tokens=hyde_max_tokens,
            hyde_enable_caching=hyde_enable_caching,
            hyde_use_smart_routing=hyde_use_smart_routing,
            max_retrieval_attempts=max_retrieval_attempts,
            enable_query_decomposition=enable_query_decomposition,
            grounded_only=grounded_only,
            context_policy=context_policy,
            enable_hybrid_retrieval=enable_hybrid_retrieval,
            hybrid_weights=hybrid_weights,
            hybrid_top_k=hybrid_top_k,
            enable_reranking=enable_reranking,
            rerank_model=rerank_model,
            rerank_top_k=rerank_top_k,
            enable_knowledge_graph=enable_knowledge_graph,
            retriever_top_k=actual_retriever_top_k,
            vectorstore_type=vectorstore_type,
            vectorstore_path=vectorstore_path,
            table_name=table_name,
            mode=mode,
            reuse_existing=reuse_existing,
            metadata_filter=metadata_filter,
            max_per_source=max_per_source,
            enable_mmr=enable_mmr,
            mmr_lambda=mmr_lambda,
            **filtered_llm_kwargs,
        )
    elif documents is not None:
        return RAGAgent.from_documents(
            documents=documents,
            model=model,
            model_name=model_name,
            model_provider=model_provider,
            temperature=temperature,
            max_tokens=max_tokens,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embeddings=embeddings,
            embeddings_provider=embeddings_provider,
            embeddings_model=embeddings_model,
            tool_name=tool_name,
            tool_description=tool_description,
            enable_hyde=enable_hyde,
            hyde_temperature=hyde_temperature,
            hyde_max_tokens=hyde_max_tokens,
            hyde_enable_caching=hyde_enable_caching,
            hyde_use_smart_routing=hyde_use_smart_routing,
            max_retrieval_attempts=max_retrieval_attempts,
            enable_query_decomposition=enable_query_decomposition,
            grounded_only=grounded_only,
            context_policy=context_policy,
            enable_hybrid_retrieval=enable_hybrid_retrieval,
            hybrid_weights=hybrid_weights,
            hybrid_top_k=hybrid_top_k,
            enable_reranking=enable_reranking,
            rerank_model=rerank_model,
            rerank_top_k=rerank_top_k,
            enable_knowledge_graph=enable_knowledge_graph,
            retriever_top_k=actual_retriever_top_k,
            vectorstore_type=vectorstore_type,
            vectorstore_path=vectorstore_path,
            table_name=table_name,
            mode=mode,
            reuse_existing=reuse_existing,
            metadata_filter=metadata_filter,
            max_per_source=max_per_source,
            enable_mmr=enable_mmr,
            mmr_lambda=mmr_lambda,
            **filtered_llm_kwargs,
        )
    elif retriever is not None:
        return RAGAgent(
            retriever=retriever,
            model=model,
            model_name=model_name,
            model_provider=model_provider,
            temperature=temperature,
            max_tokens=max_tokens,
            tool_name=tool_name,
            tool_description=tool_description,
            enable_hyde=enable_hyde,
            hyde_temperature=hyde_temperature,
            hyde_max_tokens=hyde_max_tokens,
            hyde_enable_caching=hyde_enable_caching,
            hyde_use_smart_routing=hyde_use_smart_routing,
            max_retrieval_attempts=max_retrieval_attempts,
            enable_query_decomposition=enable_query_decomposition,
            grounded_only=grounded_only,
            context_policy=context_policy,
            metadata_filter=metadata_filter,
            max_per_source=max_per_source,
            enable_mmr=enable_mmr,
            mmr_lambda=mmr_lambda,
            embeddings=embeddings,
            **filtered_llm_kwargs,
        )
    else:
        raise ValueError("Must provide one of: urls, documents, or retriever")
