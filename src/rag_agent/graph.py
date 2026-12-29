"""LangGraph workflow assembly for the agentic RAG agent."""

import logging
import os
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from .context_policy import ContextPolicy, clean_metadata_value, neutralize_markers
from .instrumentation import ExecutionTrace
from .llm_providers import LLMProvider, get_llm_from_config
from .message_utils import content_to_text
from .nodes import (
    create_evidence_gap_analysis_node,
    create_evidence_gap_router,
    create_generate_answer_node,
    create_generate_query_or_respond_node,
    create_planner_node,
    create_rewrite_question_node,
    create_subquery_map_node,
    create_synthesis_node,
)
from .state import State

logger = logging.getLogger(__name__)

# Enable debug logging if DEBUG_RETRIEVAL env var is set
if os.getenv("DEBUG_RETRIEVAL"):
    logging.basicConfig(level=logging.DEBUG)
    logger.setLevel(logging.DEBUG)


@dataclass
class EvidenceChunk:
    """Represents a citable chunk of evidence with metadata."""

    evidence_id: str  # Stable ID (chunk_id)
    source_id: str  # Document ID
    chunk_id: str  # Chunk ID
    uri: str  # Source path or URL
    title: str | None = None  # Document title
    chunk_text: str = ""  # Chunk content
    page_start: int | None = None  # Start page (for PDFs)
    page_end: int | None = None  # End page (for PDFs)
    section_title: str | None = None  # Section title if available
    dense_score: float | None = None  # Dense retrieval score
    bm25_score: float | None = None  # BM25 retrieval score
    rerank_score: float | None = None  # Reranker score
    retrieval_query_id: str | None = None  # Which query/iteration produced this

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for state storage."""
        return {
            "evidence_id": self.evidence_id,
            "source_id": self.source_id,
            "chunk_id": self.chunk_id,
            "uri": self.uri,
            "title": self.title,
            "chunk_text": self.chunk_text,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section_title": self.section_title,
            "dense_score": self.dense_score,
            "bm25_score": self.bm25_score,
            "rerank_score": self.rerank_score,
            "retrieval_query_id": self.retrieval_query_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvidenceChunk":
        """Create from dictionary."""
        return cls(**data)


class InstrumentedMessagesState(TypedDict, total=False):
    """State that includes messages, execution trace, and evidence store."""

    # Use add_messages reducer to accumulate messages from all nodes
    messages: Annotated[list[BaseMessage], add_messages]
    __execution_trace__: ExecutionTrace | None  # Execution trace for instrumentation
    __rewrite_attempts__: int  # Counter for query rewrite attempts to prevent infinite loops
    __relevance_grade__: (
        str | None
    )  # Document relevance grade: "relevant", "not_relevant", "max_attempts"
    __retrieval_attempts__: int  # Counter for retrieval attempts (used by evidence-gap critic)
    __evidence_gap_analysis__: (
        dict[str, Any] | None
    )  # Gap analysis from critic (for targeted retrieval)
    __query_plan__: dict[str, Any] | None  # Query decomposition plan (subquestions, constraints)
    __retrieval_filters__: dict[str, Any] | None  # Metadata filters for retrieval
    # Evidence store for citation tracking (using Dict/List for TypedDict compatibility)
    evidence_by_id: dict[str, dict[str, Any]] | None  # evidence_id -> EvidenceChunk as dict
    evidence_sets: dict[str, list[str]] | None  # subquestion_id -> [evidence_id...]
    used_citations: list[str] | None  # List of evidence_id (can convert to set when needed)
    citation_policy: (
        str | None
    )  # Citation policy (e.g., "every nontrivial factual sentence must cite")


def create_retriever_tool(
    retriever,
    name: str = "retrieve",
    description: str = None,
    hyde_expander=None,
    metadata_filter=None,
    max_per_source: int | None = None,
    enable_mmr: bool = False,
    mmr_lambda: float = 0.5,
    embeddings: Any | None = None,  # Embeddings for MMR
):
    """Create a retriever tool from a retriever with optional filtering.

    Args:
        retriever: The retriever to wrap as a tool.
        name: The name of the tool.
        description: Optional description for the tool.
        hyde_expander: Optional HyDE expander for query expansion.
        metadata_filter: Optional MetadataFilter for filtering results.
        max_per_source: Optional maximum documents per source (diversity constraint).
        enable_mmr: Enable Maximal Marginal Relevance for diversity (requires embeddings).
        mmr_lambda: MMR parameter balancing relevance (1.0) vs diversity (0.0). Default 0.5.
        embeddings: Embeddings model required if enable_mmr is True.

    Returns:
        A tool that can be used by the agent.
    """
    from .retrieval_filters import apply_metadata_filter, apply_mmr, apply_per_source_caps

    if description is None:
        description = "Search and return information from the knowledge base."

    @tool(name)
    def retrieve_tool(query: str) -> str:
        """Search and return information from the knowledge base."""
        # Note: HyDE expansion is handled in the node before tool call generation
        # The query passed here may already be expanded if HyDE was used
        docs = retriever.invoke(query)

        # Apply metadata filtering
        if metadata_filter:
            docs = apply_metadata_filter(docs, metadata_filter)

        # Apply per-source caps
        if max_per_source is not None and max_per_source > 0:
            docs = apply_per_source_caps(docs, max_per_source=max_per_source)

        # Apply MMR for diversity (requires embeddings)
        if enable_mmr and embeddings and docs:
            try:
                # Handle both LangChain embeddings (embed_query) and other embeddings (embed_documents)
                if hasattr(embeddings, "embed_query") and callable(
                    getattr(embeddings, "embed_query", None)
                ):
                    query_embedding = embeddings.embed_query(query)
                elif hasattr(embeddings, "embed_documents") and callable(
                    getattr(embeddings, "embed_documents", None)
                ):
                    # Fallback: use embed_documents with single-item list
                    query_embeddings = embeddings.embed_documents([query])
                    query_embedding = query_embeddings[0] if query_embeddings else None
                else:
                    raise AttributeError(
                        "Embeddings object must have either embed_query or embed_documents method"
                    )

                if query_embedding is not None:
                    docs = apply_mmr(docs, embeddings, query_embedding, lambda_param=mmr_lambda)
            except Exception as e:
                logger.debug("MMR application failed: %s", e)
                # Continue with unfiltered docs if MMR fails

        # Debug: Log how many docs were retrieved
        logger.debug("retrieve_tool: Retrieved %d documents for query: %s", len(docs), query[:50])
        if hasattr(retriever, "search_kwargs"):
            logger.debug("retrieve_tool: search_kwargs = %s", retriever.search_kwargs)

        # Format documents with citation metadata
        formatted_docs = []
        for i, doc in enumerate(docs, 1):
            metadata = doc.metadata if hasattr(doc, "metadata") and doc.metadata else {}
            # Metadata and text come from untrusted documents: keep them from forging the
            # structural markers (headers, separators) that citation validation relies on.
            chunk_id = clean_metadata_value(metadata.get("chunk_id", f"chunk_{i}"))
            source_path = clean_metadata_value(
                metadata.get("source_path") or metadata.get("source_url", "unknown")
            )
            page_start = metadata.get("page_start") or metadata.get("page")
            page_end = metadata.get("page_end") or metadata.get("page")

            # Build source header
            source_info = f"Source {i}"
            if chunk_id:
                source_info += f" [chunk_id: {chunk_id}]"
            if source_path and source_path != "unknown":
                source_info += f" [source: {source_path}]"
            if page_start:
                source_info += f" [page: {clean_metadata_value(page_start)}"
                if page_end and page_end != page_start:
                    source_info += f"-{clean_metadata_value(page_end)}"
                source_info += "]"

            # Format: Source header + content
            formatted_doc = f"{source_info}\n{neutralize_markers(doc.page_content)}"
            formatted_docs.append(formatted_doc)

        result = "\n\n---\n\n".join(formatted_docs)

        # Debug: Log result length
        doc_count = result.count("\n\n---\n\n") + 1
        logger.debug(
            "retrieve_tool: Result contains %d documents (length: %d chars)",
            doc_count,
            len(result),
        )

        # Try to record retrieval in trace if state is accessible
        # Note: ToolNode doesn't give us direct access to state, so this
        # will be handled by the node that calls the tool
        return result

    # Update the description
    retrieve_tool.description = description

    return retrieve_tool


def build_rag_graph(
    retriever_tool: BaseTool,
    model: BaseLanguageModel | None = None,
    model_name: str | None = None,
    model_provider: str | LLMProvider = LLMProvider.OLLAMA,
    temperature: float = 0,
    max_tokens: int | None = None,
    enable_hyde: bool = True,
    hyde_temperature: float = 0.1,
    hyde_max_tokens: int = 120,
    hyde_enable_caching: bool = True,
    hyde_use_smart_routing: bool = True,
    max_retrieval_attempts: int = 2,
    enable_query_decomposition: bool = True,
    grounded_only: bool = False,
    context_policy: ContextPolicy | None = None,
    **llm_kwargs: Any,
):
    """Build the agentic RAG graph.

    This function assembles the complete RAG workflow with the following nodes:
    1. planner (optional) - Analyzes questions and creates subquestion plans
    2. generate_query_or_respond - Decides whether to retrieve or respond
    3. retrieve - Fetches relevant documents using the retriever tool
    4. evidence_gap_analysis - Evaluates document relevance and identifies gaps
    5. rewrite_question - Improves queries when documents aren't relevant
       (uses gap analysis for targeted retrieval)
    6. generate_answer OR synthesis - Produces final response
       (synthesis if query decomposition enabled, otherwise generate_answer)

    Args:
        retriever_tool: The tool for retrieving documents.
        model: Optional pre-configured chat model.
        model_name: Model name to use if model not provided.
        model_provider: LLM provider to use (ollama, openai, google). Defaults to Ollama.
        temperature: Temperature for model responses.
        max_tokens: Maximum tokens to generate.
        enable_hyde: Enable HyDE query expansion (default True).
        hyde_temperature: Temperature for HyDE expansion (default 0.1).
        hyde_max_tokens: Max tokens for HyDE expansion (default 120).
        hyde_enable_caching: Enable caching for HyDE (default True).
        hyde_use_smart_routing: Use smart routing for HyDE (default True).
        max_retrieval_attempts: Maximum number of retrieval attempts when using
            evidence-gap critic (default 2).
        enable_query_decomposition: Enable query decomposition planner for complex
            queries (default True). Analyzes questions and creates subquestion plans.
        grounded_only: Answer strictly from retrieved documents; never use outside knowledge.
        context_policy: Optional size budget and untrusted-data framing for retrieved context
            (see :class:`rag_agent.context_policy.ContextPolicy`). Default: prompts unchanged.
        **llm_kwargs: Additional LLM-specific arguments.

    Returns:
        Compiled StateGraph ready for invocation.
    """
    if model is None:
        model = get_llm_from_config(
            provider=model_provider,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            **llm_kwargs,
        )

    # Setup HyDE if enabled
    hyde_expander = None
    hyde_router = None
    if enable_hyde:
        from .retrieval.hyde import create_hyde_expander

        hyde_llm = get_llm_from_config(
            provider=model_provider,
            model_name=model_name,
            temperature=hyde_temperature,
            max_tokens=hyde_max_tokens,
            **llm_kwargs,
        )
        hyde_expander, hyde_router = create_hyde_expander(
            llm=hyde_llm,
            temperature=hyde_temperature,
            max_tokens=hyde_max_tokens,
            enable_caching=hyde_enable_caching,
            use_smart_routing=hyde_use_smart_routing,
        )

    # Create node functions
    generate_query_or_respond = create_generate_query_or_respond_node(
        model,
        retriever_tool,
        hyde_expander=hyde_expander,
        hyde_router=hyde_router,
        enable_hyde=enable_hyde,
        grounded_only=grounded_only,
    )

    # Create shared nodes
    rewrite_question = create_rewrite_question_node(model)
    generate_answer = create_generate_answer_node(
        model, grounded_only=grounded_only, context_policy=context_policy
    )

    # Create nodes for query decomposition if enabled
    if enable_query_decomposition:
        synthesis_node = create_synthesis_node(
            model, grounded_only=grounded_only, context_policy=context_policy
        )
        subquery_map = create_subquery_map_node(retriever_tool)

    # Build the graph with instrumented state
    workflow = StateGraph(InstrumentedMessagesState)

    # Add nodes
    workflow.add_node("generate_query_or_respond", generate_query_or_respond)
    workflow.add_node("retrieve", ToolNode([retriever_tool]))
    workflow.add_node("rewrite_question", rewrite_question)
    workflow.add_node("generate_answer", generate_answer)

    if enable_query_decomposition:
        workflow.add_node("synthesis", synthesis_node)
        workflow.add_node("subquery_map", subquery_map)

    # Add planner node if query decomposition is enabled
    if enable_query_decomposition:
        planner = create_planner_node(model)
        workflow.add_node("planner", planner)

        # Router function to check if decomposition is needed
        def planner_router(state: State) -> str:
            """Route after planner based on decomposition decision.

            If decomposition is needed, route to subquery_map for map-reduce flow.
            Otherwise, proceed to normal flow (generate_query_or_respond).
            """
            query_plan = state.get("__query_plan__", {})
            needs_decomposition = query_plan.get("needs_decomposition", False)

            if needs_decomposition:
                return "subquery_map"
            else:
                return "generate_query_or_respond"

    # Add evidence gap analysis node (always enabled)
    # This is a proper node (not conditional edge) that updates state
    evidence_gap_analysis = create_evidence_gap_analysis_node(
        model, max_retrieval_attempts=max_retrieval_attempts, context_policy=context_policy
    )
    workflow.add_node("evidence_gap_analysis", evidence_gap_analysis)

    # Add edges
    if enable_query_decomposition:
        # Start with planner if decomposition is enabled
        workflow.add_edge(START, "planner")
        workflow.add_conditional_edges(
            "planner",
            planner_router,
            {
                "subquery_map": "subquery_map",
                "generate_query_or_respond": "generate_query_or_respond",
            },
        )
        # Map-reduce path: subquery_map -> synthesis
        workflow.add_edge("subquery_map", "synthesis")
    else:
        # Normal flow: start with generate_query_or_respond
        workflow.add_edge(START, "generate_query_or_respond")

    # Conditional edge from generate_query_or_respond:
    # - If tool call requested, go to retrieve
    # - If no tool call but response is empty, route to generate_answer
    # - Otherwise, end (direct response without retrieval)
    # Add debug wrapper for tools_condition
    def debug_tools_condition(state):
        result = tools_condition(state)
        messages = state.get("messages", [])
        last_msg = messages[-1] if messages else None
        logger.debug("tools_condition: Routing decision = %s", result)
        if last_msg:
            logger.debug("  Last message type: %s", type(last_msg).__name__)
            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                logger.debug("  Tool calls in last message: %d", len(last_msg.tool_calls))
                for tc in last_msg.tool_calls:
                    if isinstance(tc, dict):
                        logger.debug("    Tool call: %s", tc.get("name"))
                    else:
                        logger.debug("    Tool call: %s", getattr(tc, "name", "unknown"))
        return result

    def route_after_query_or_respond(state: State) -> str:
        """Route after generate_query_or_respond, handling empty responses.

        Args:
            state: Current graph state.

        Returns:
            "retrieve" if tool call requested, "generate_answer" or "synthesis" if response is empty,
            or END if response has content.
        """
        result = debug_tools_condition(state)

        # If tools are requested, route to retrieve
        if result == "tools":
            return "retrieve"

        # If no tools, check if response is empty
        messages = state.get("messages", [])
        last_msg = messages[-1] if messages else None

        if last_msg and isinstance(last_msg, AIMessage):
            content = content_to_text(getattr(last_msg, "content", ""))
            # If response is empty or whitespace, route to answer generation
            if not content or not content.strip():
                logger.debug(
                    "route_after_query_or_respond: Empty response detected, routing to answer generation"
                )
                # Use synthesis if query decomposition is enabled, otherwise generate_answer
                if enable_query_decomposition:
                    return "synthesis"
                else:
                    return "generate_answer"

        # Response has content, end normally
        return END

    # Build routing map - need to include generate_answer/synthesis as options
    routing_map_after_query = {"retrieve": "retrieve", END: END}
    if enable_query_decomposition:
        routing_map_after_query["synthesis"] = "synthesis"
    else:
        routing_map_after_query["generate_answer"] = "generate_answer"

    workflow.add_conditional_edges(
        "generate_query_or_respond",
        route_after_query_or_respond,
        routing_map_after_query,
    )

    # After retrieval, analyze evidence gaps
    # Architecture: retrieve -> evidence_gap_analysis (node) -> router (conditional)
    # The analysis node updates state, then the router reads state to decide
    workflow.add_edge("retrieve", "evidence_gap_analysis")

    # Create a wrapper router that routes to synthesis if query decomposition is enabled
    def gap_analysis_router(state: State) -> str:
        result = create_evidence_gap_router(state)
        # If we would route to generate_answer and decomposition is enabled, route to synthesis instead
        if result == "generate_answer" and enable_query_decomposition:
            return "synthesis"
        return result

    # Build routing map based on whether decomposition is enabled
    routing_map = {"rewrite_question": "rewrite_question"}
    if enable_query_decomposition:
        routing_map["synthesis"] = "synthesis"
    else:
        routing_map["generate_answer"] = "generate_answer"

    workflow.add_conditional_edges(
        "evidence_gap_analysis",
        gap_analysis_router,
        routing_map,
    )

    # After generating answer or synthesis, end
    workflow.add_edge("generate_answer", END)
    if enable_query_decomposition:
        workflow.add_edge("synthesis", END)

    # After rewriting, try again
    workflow.add_edge("rewrite_question", "generate_query_or_respond")

    return workflow.compile()
