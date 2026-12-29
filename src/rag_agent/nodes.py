"""Graph nodes for the agentic RAG agent."""

import logging
import os
import re
from collections.abc import Callable

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.tools import BaseTool

from .context_policy import ContextPolicy
from .instrumentation import (
    InstrumentationContext,
    extract_trace_from_state,
    initialize_trace_in_state,
)
from .message_utils import content_to_text
from .models import EvidenceGapAnalysis, QueryPlan
from .state import State

logger = logging.getLogger(__name__)


NOT_IN_DOCUMENTS_MESSAGE = "I couldn't find this in the provided documents."

_DEFAULT_KNOWLEDGE_RULE = (
    "- If the answer is common knowledge and not from the context, you may omit citations\n"
    "- If you don't know the answer, just say that you don't know (no citation needed)\n"
)

_GROUNDED_KNOWLEDGE_RULE = (
    "- Answer ONLY from the context below. Do NOT use outside or general knowledge\n"
    "- Every factual statement must have a [Source N] citation\n"
    f'- If the context does not contain the answer, reply exactly: "{NOT_IN_DOCUMENTS_MESSAGE}"\n'
)

_GROUNDED_MULTI_RULE = (
    "6. Use ONLY the retrieved context. Do NOT use outside or general knowledge. If the context\n"
    "   does not contain the answer, reply exactly: "
    f'"{NOT_IN_DOCUMENTS_MESSAGE}"\n'
)


def _knowledge_rule(grounded_only: bool) -> str:
    """Return the prompt rule lines governing use of outside knowledge."""
    return _GROUNDED_KNOWLEDGE_RULE if grounded_only else _DEFAULT_KNOWLEDGE_RULE


def _count_sources(context: str) -> int:
    """Count the numbered ``Source N`` entries in a formatted retrieval context."""
    return len(re.findall(r"^Source \d+", content_to_text(context), flags=re.MULTILINE))


def _get_latest_question(messages: list) -> str | None:
    """Get the latest (most recent) HumanMessage from messages.

    In conversation history, we want the most recent question, not the first one.
    This function iterates in reverse to find the last HumanMessage.

    Args:
        messages: List of messages to search.

    Returns:
        Content of the latest HumanMessage, or None if not found.
    """
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return content_to_text(msg.content)
    return None


# Enable debug logging if DEBUG_RETRIEVAL env var is set
if os.getenv("DEBUG_RETRIEVAL"):
    logging.basicConfig(level=logging.DEBUG)
    logger.setLevel(logging.DEBUG)


def _extract_citation_ids(text: str) -> set[str]:
    """Extract citation IDs from text.

    Supports formats like [Source 1], [Source 2], [^chunk_id], etc.

    Args:
        text: Text to extract citations from.

    Returns:
        Set of citation IDs found in text.
    """
    citations = set()

    # Pattern for [Source N] format
    source_pattern = r"\[Source\s+(\d+)\]"
    matches = re.findall(source_pattern, text, re.IGNORECASE)
    citations.update([f"Source {m}" for m in matches])

    # Pattern for [^chunk_id] format
    chunk_pattern = r"\[\^([^\]]+)\]"
    matches = re.findall(chunk_pattern, text)
    citations.update(matches)

    return citations


def _remove_meta_commentary(answer: str) -> str:
    """Remove meta-commentary notes from LLM answers.

    LLMs sometimes include notes about answer quality (e.g., "Note: The answer is concise...")
    that should not be part of the final answer.

    Args:
        answer: The generated answer that may contain meta-commentary.

    Returns:
        Answer with meta-commentary removed.
    """
    lines = answer.split("\n")
    cleaned_lines = []

    for line in lines:
        line_stripped = line.strip()
        # Remove lines that are clearly meta-commentary
        if line_stripped.lower().startswith("note:"):
            continue
        # Remove lines that describe answer characteristics rather than being the answer
        if (
            any(
                phrase in line_stripped.lower()
                for phrase in [
                    "the answer is concise",
                    "the answer includes citations",
                    "this answer",
                    "the above answer",
                ]
            )
            and len(line_stripped) < 100
        ):  # Short lines are likely meta-commentary
            continue
        cleaned_lines.append(line)

    cleaned = "\n".join(cleaned_lines).strip()

    # Also remove trailing notes that might be on the same line
    # Pattern: "...answer text. Note: commentary"
    note_pattern = r"\s*[Nn]ote:\s*[^\.]+\.?\s*$"
    cleaned = re.sub(note_pattern, "", cleaned).strip()

    return cleaned


def _validate_citations(answer: str, context: str) -> tuple[str, bool]:
    """Validate citations in answer against context.

    Extracts citations from answer and verifies they exist in context.
    Removes invalid citations.

    Args:
        answer: The generated answer with citations.
        context: The retrieved context with source information.

    Returns:
        Tuple of (cleaned_answer, all_valid) where:
        - cleaned_answer: Answer with invalid citations removed
        - all_valid: True if all citations were valid
    """
    # Extract citations from answer
    answer_citations = _extract_citation_ids(answer)

    if not answer_citations:
        # No citations found, return as-is
        return answer, True

    # Extract source numbers from context
    # Look for patterns like "Source 1", "Source 2", etc. in context
    # Anchored to line starts: only real "Source N" headers count, not text inside a document
    context_source_pattern = r"^[ \t]*Source\s+(\d+)"
    context_sources = set(re.findall(context_source_pattern, context, re.IGNORECASE | re.MULTILINE))
    valid_sources = {f"Source {s}" for s in context_sources}

    # Also check for chunk_id citations in context
    # ... and chunk ids are only taken from those header lines
    context_chunk_pattern = r"^[ \t]*(?:Source\s+\d+[^\n]*?)?\[chunk_id:\s*([^\]]+)\]"
    context_chunk_ids = set(re.findall(context_chunk_pattern, context, re.MULTILINE))
    valid_sources.update(context_chunk_ids)

    # Find invalid citations
    invalid_citations = answer_citations - valid_sources

    if not invalid_citations:
        # All citations are valid
        return answer, True

    # Remove invalid citations from answer
    cleaned_answer = answer
    for invalid_citation in invalid_citations:
        # Remove [Source N] format
        if invalid_citation.startswith("Source "):
            pattern = rf"\[{re.escape(invalid_citation)}\]"
            cleaned_answer = re.sub(pattern, "", cleaned_answer, flags=re.IGNORECASE)
        # Remove [^chunk_id] format
        else:
            pattern = rf"\[\^{re.escape(invalid_citation)}\]"
            cleaned_answer = re.sub(pattern, "", cleaned_answer)

    # Clean up extra whitespace
    cleaned_answer = re.sub(r"\s+", " ", cleaned_answer).strip()

    return cleaned_answer, False


def create_generate_query_or_respond_node(
    model: BaseLanguageModel,
    retriever_tool: BaseTool,
    hyde_expander=None,
    hyde_router=None,
    enable_hyde: bool = True,
    grounded_only: bool = False,
) -> Callable[[State], dict]:
    """Create a node that decides whether to retrieve or respond directly.

    This node analyzes the user's question and decides whether to:
    1. Use the retriever tool to fetch relevant documents
    2. Respond directly without retrieval

    Optionally supports HyDE query expansion before retrieval.

    Args:
        model: The chat model to use for generating responses.
        retriever_tool: The tool for retrieving documents.
        hyde_expander: Optional HyDE expander for query expansion.
        hyde_router: Optional smart router to decide when to use HyDE.
        enable_hyde: Whether HyDE is enabled (default True).
        grounded_only: If True, never respond from the model's own knowledge.

    Returns:
        A function that processes the state and returns updated messages.
    """
    model_with_tools = model.bind_tools([retriever_tool])

    def generate_query_or_respond(state: State) -> dict:
        # Initialize trace if not present
        trace = extract_trace_from_state(state)
        if trace is None:
            # Get question from messages (use latest, not first)
            question = _get_latest_question(state["messages"])
            if question:
                trace = initialize_trace_in_state(state, question)

        # Instrument node execution
        with InstrumentationContext(trace, "generate_query_or_respond") as ctx:
            # Optional HyDE expansion
            original_question = None
            hyde_expansion = None
            use_hyde = False

            if enable_hyde and hyde_expander:
                # Get original question (use latest, not first)
                original_question = _get_latest_question(state["messages"])

                if original_question:
                    # Use smart router if available
                    if hyde_router:
                        use_hyde, query_type, metadata = hyde_router.should_use_hyde(
                            original_question
                        )
                        ctx.add_metadata(
                            hyde_decision=use_hyde,
                            hyde_query_type=query_type,
                            hyde_metadata=metadata,
                        )
                    else:
                        use_hyde = True  # Use HyDE if no router

                    if use_hyde:
                        try:
                            hyde_expansion = hyde_expander.expand(original_question)
                            ctx.add_metadata(
                                hyde_expansion=hyde_expansion[:100]
                            )  # Store first 100 chars

                            # Store HyDE expansion in trace for reference
                            if trace:
                                trace.metadata["hyde_expansion"] = hyde_expansion
                                trace.metadata["original_query"] = original_question
                        except Exception as e:
                            logger.warning("HyDE expansion failed: %s", e)
                            use_hyde = False

            # Check if this is the first pass (no retrieval has happened yet)
            # If no ToolMessages exist in state, this is the first pass - force retrieval
            has_retrieved_before = any(isinstance(msg, ToolMessage) for msg in state["messages"])

            # Get the original question for potential forced retrieval (use latest, not first)
            question_for_retrieval = original_question if original_question else None
            if not question_for_retrieval:
                question_for_retrieval = _get_latest_question(state["messages"])

            # If this is the first pass, force retrieval regardless of LLM decision
            if not has_retrieved_before:
                # First pass - force retrieval
                # Use HyDE expansion if available, otherwise use original question
                query_to_use = (
                    hyde_expansion if (use_hyde and hyde_expansion) else question_for_retrieval
                )

                if query_to_use:
                    # Force a tool call to retrieve using proper ToolCall format
                    forced_tool_call = ToolCall(
                        name=retriever_tool.name,
                        args={"query": query_to_use},
                        id="forced_retrieval",
                    )
                    response = AIMessage(
                        content="",
                        tool_calls=[forced_tool_call],
                    )

                    # Debug logging
                    logger.debug("generate_query_or_respond: Forced retrieval tool call created")
                    logger.debug("  Tool name: %s", retriever_tool.name)
                    logger.debug("  Query: %s...", query_to_use[:50])
                    logger.debug("  Response type: %s", type(response))
                    logger.debug("  Tool calls: %s", response.tool_calls)

                    ctx.add_metadata(retrieval_decision="forced_retrieve", first_pass=True)
                    if use_hyde and hyde_expansion:
                        ctx.add_metadata(hyde_used=True, original_query=original_question)
                else:
                    # Fallback: invoke model if we couldn't get question
                    messages_for_model = state["messages"]
                    response = model_with_tools.invoke(messages_for_model)
            else:
                # Not first pass - let LLM decide (after rewrite_question)
                messages_for_model = state["messages"]
                response = model_with_tools.invoke(messages_for_model)

                # If HyDE expansion was generated and model wants to retrieve,
                # we need to modify the tool call to use the expanded query
                if (
                    use_hyde
                    and hyde_expansion
                    and hasattr(response, "tool_calls")
                    and response.tool_calls
                ):
                    # Create new tool calls with expanded query
                    new_tool_calls = []
                    for tool_call in response.tool_calls:
                        if tool_call.get("name") == "retrieve":
                            # Use HyDE expansion instead of original query
                            new_tool_call = ToolCall(
                                name=tool_call.get("name"),
                                args={"query": hyde_expansion},
                                id=tool_call.get("id"),
                            )
                            new_tool_calls.append(new_tool_call)
                            ctx.add_metadata(hyde_used=True, original_query=original_question)
                        else:
                            new_tool_calls.append(tool_call)

                    # Create new response with modified tool calls
                    response = AIMessage(
                        content=response.content,
                        tool_calls=new_tool_calls,
                    )

            # Track retrieval decision and record retrieval if tool is called
            if hasattr(response, "tool_calls") and response.tool_calls:
                ctx.add_metadata(retrieval_decision="retrieve")
                # Record retrieval call with full tool call details
                for tool_call in response.tool_calls:
                    if tool_call.get("name") == "retrieve":
                        query = tool_call.get("args", {}).get("query", "")
                        tool_call_id = tool_call.get("id", "")
                        tool_name = tool_call.get("name", "retrieve")
                        tool_args = tool_call.get("args", {})

                        # Determine if this was forced retrieval
                        is_forced = not has_retrieved_before

                        # Store HyDE expansion in trace for retriever tool to use
                        if use_hyde and hyde_expansion:
                            ctx.add_metadata(hyde_used=True, original_query=original_question)
                            if trace:
                                trace.metadata["hyde_expansion_for_query"] = hyde_expansion
                                trace.metadata["original_query"] = original_question

                        # Record retrieval with full tool call parameters
                        ctx.record_retrieval(
                            query=query,
                            documents_retrieved=0,  # Will be updated after retrieval
                            tool_name=tool_name,
                            tool_call_id=tool_call_id,
                            tool_args=tool_args,
                            is_forced_retrieval=is_forced,
                            first_pass=not has_retrieved_before,
                            hyde_used=use_hyde and hyde_expansion is not None,
                            original_query=original_question if original_question else query,
                            hyde_expansion=(
                                hyde_expansion if (use_hyde and hyde_expansion) else None
                            ),
                        )
            else:
                ctx.add_metadata(retrieval_decision="respond_directly")
                if grounded_only:
                    # Never let the model answer from its own knowledge: drop the direct
                    # response so the router sends us to the grounded answer/synthesis node,
                    # which answers strictly from the retrieved context.
                    ctx.add_metadata(grounded_direct_response_suppressed=True)
                    response = AIMessage(content="")
                    result = {"messages": [response]}
                    if trace:
                        result["__execution_trace__"] = trace
                    return result
                # If response is empty, generate a proper response using model without tools
                # This ensures we always have content when responding directly
                response_content = content_to_text(getattr(response, "content", ""))
                if not response_content or not response_content.strip():
                    # Generate a proper response using model without tools
                    # Use full conversation history to maintain context
                    messages_for_response = state["messages"]
                    # Invoke model without tools to get a direct response
                    direct_response = model.invoke(messages_for_response)
                    response = AIMessage(content=content_to_text(direct_response.content))
                    logger.debug(
                        "generate_query_or_respond: Generated direct response (was empty), "
                        "using full conversation history"
                    )

        # Return messages and preserve trace
        result = {"messages": [response]}
        if trace:
            result["__execution_trace__"] = trace
        return result

    return generate_query_or_respond


def create_evidence_gap_analysis_node(
    model: BaseLanguageModel,
    max_retrieval_attempts: int = 2,
    context_policy: ContextPolicy | None = None,
) -> Callable[[State], dict]:
    """Create an evidence-gap analysis node that analyzes evidence sufficiency.

    This node performs intelligent gap analysis on retrieved context:
    - Analyzes retrieved context against the question
    - Identifies missing points and unsupported claims
    - Suggests targeted retrieval tasks
    - Updates state with analysis results and attempt counter

    NOTE: This is a proper node that returns updated state (dict), not a routing
    function. Use create_evidence_gap_router() for the routing decision.

    Args:
        model: The chat model to use for gap analysis.
        max_retrieval_attempts: Maximum number of retrieval attempts (default 2).

    Returns:
        A function that analyzes evidence gaps and returns updated state.
    """
    critic = model.with_structured_output(EvidenceGapAnalysis)

    policy = context_policy or ContextPolicy()

    def evidence_gap_analysis(state: State) -> dict:
        messages = state["messages"]

        # Get the original question (use latest, not first)
        question = _get_latest_question(messages)

        if question is None and messages:
            # Fallback to first message if no HumanMessage found
            question = messages[0].content if hasattr(messages[0], "content") else str(messages[0])

        # Get or initialize trace BEFORE using it
        trace = extract_trace_from_state(state)
        if trace is None:
            trace = initialize_trace_in_state(state, question)

        # Get the retrieved context (last tool message content)
        last_msg = messages[-1]
        context = ""
        documents_retrieved_count = 0
        if isinstance(last_msg, ToolMessage):
            context = last_msg.content
            # Count documents retrieved (documents are separated by "\n\n---\n\n")
            if context:
                documents_retrieved_count = context.count("\n\n---\n\n") + 1
                # Update the last retrieval call with actual document count
                if trace and trace.retrieval_calls:
                    last_retrieval = trace.retrieval_calls[-1]
                    last_retrieval.documents_retrieved = documents_retrieved_count
                    last_retrieval.metadata["documents_retrieved_updated"] = True
        else:
            tool_messages = [msg for msg in messages if isinstance(msg, ToolMessage)]
            if tool_messages:
                context = tool_messages[-1].content
                if context:
                    documents_retrieved_count = context.count("\n\n---\n\n") + 1
                    # Update the last retrieval call with actual document count
                    if trace and trace.retrieval_calls:
                        last_retrieval = trace.retrieval_calls[-1]
                        last_retrieval.documents_retrieved = documents_retrieved_count
                        last_retrieval.metadata["documents_retrieved_updated"] = True

        context = policy.fit(context)

        # Get retrieval attempt counter from state
        retrieval_attempts = state.get("__retrieval_attempts__", 0)

        # Instrument node execution
        with InstrumentationContext(trace, "evidence_gap_analysis") as ctx:
            prompt = f"""You are an evidence gap critic analyzing whether retrieved context is sufficient to answer a question.

Your task:
1. Analyze if the retrieved context fully answers the question
2. Identify any missing points or information gaps
3. Determine if claims can be supported by the context
4. Suggest targeted retrieval tasks if evidence is insufficient

Question: {question}

Retrieved Context:
{policy.wrap(context)}

Analyze:
- Is the context sufficient to answer the question completely?
- What points are missing or unclear?
- Are there unsupported claims that need more evidence?
- What specific information should be retrieved to fill gaps?"""

            analysis = critic.invoke([{"role": "user", "content": prompt}])

            # Determine routing decision
            should_generate = analysis.is_sufficient or retrieval_attempts >= max_retrieval_attempts

            # Record analysis in metadata
            ctx.add_metadata(
                is_sufficient=analysis.is_sufficient,
                missing_points_count=len(analysis.missing_points),
                unsupported_claims_count=len(analysis.unsupported_claims),
                retrieval_tasks_count=len(analysis.next_retrieval_tasks),
                confidence=analysis.confidence,
                retrieval_attempts=retrieval_attempts,
                max_retrieval_attempts=max_retrieval_attempts,
                should_generate=should_generate,
            )

            if retrieval_attempts >= max_retrieval_attempts and not analysis.is_sufficient:
                ctx.add_metadata(max_retrieval_attempts_reached=True)

        # Build the state updates to return
        # In LangGraph, nodes return a dict with keys to update in state
        state_updates = {
            "__execution_trace__": trace,
            "__evidence_gap_analysis__": {
                "is_sufficient": analysis.is_sufficient,
                "missing_points": analysis.missing_points,
                "unsupported_claims": analysis.unsupported_claims,
                "next_retrieval_tasks": [
                    {"query": task.query, "focus": task.focus}
                    for task in analysis.next_retrieval_tasks
                ],
                "confidence": analysis.confidence,
                "should_generate": should_generate,  # Store routing decision
            },
        }

        # Update retrieval attempts counter
        if should_generate:
            # Reset counter when we're done
            state_updates["__retrieval_attempts__"] = 0
        else:
            # Increment counter for next attempt
            state_updates["__retrieval_attempts__"] = retrieval_attempts + 1

        return state_updates

    return evidence_gap_analysis


def create_evidence_gap_router(state: State) -> str:
    """Route based on evidence gap analysis results stored in state.

    This is a simple routing function that reads the analysis results
    from state and returns the appropriate next node.

    Args:
        state: The current graph state.

    Returns:
        "generate_answer" if evidence is sufficient or max attempts reached,
        "rewrite_question" if more evidence is needed.
    """
    analysis = state.get("__evidence_gap_analysis__", {})
    should_generate = analysis.get("should_generate", True)

    if should_generate:
        return "generate_answer"
    else:
        return "rewrite_question"


# Keep backward compatibility alias
def create_evidence_gap_critic_node(
    model: BaseLanguageModel,
    max_retrieval_attempts: int = 2,
) -> tuple:
    """Create evidence-gap critic components (node + router).

    DEPRECATED: This function now returns a tuple of (analysis_node, router_function).
    For new code, use create_evidence_gap_analysis_node() and create_evidence_gap_router()
    directly.

    Args:
        model: The chat model to use for gap analysis.
        max_retrieval_attempts: Maximum number of retrieval attempts (default 2).

    Returns:
        Tuple of (analysis_node_function, router_function).
    """
    analysis_node = create_evidence_gap_analysis_node(model, max_retrieval_attempts)
    return (analysis_node, create_evidence_gap_router)


def create_planner_node(
    model: BaseLanguageModel,
) -> Callable[[State], dict]:
    """Create a planner node that decomposes complex queries into subquestions.

    This node analyzes the user's question and determines if it needs to be
    decomposed into multiple subquestions. For complex queries (compare/contrast,
    multi-hop, how-to with constraints, evaluate options), it creates a plan
    with 2-6 subquestions.

    Args:
        model: The chat model to use for query analysis and decomposition.

    Returns:
        A function that analyzes the question and returns updated state with query plan.
    """
    planner = model.with_structured_output(QueryPlan)

    def plan_query(state: State) -> dict:
        messages = state["messages"]

        # Get the original question (use latest, not first)
        question = _get_latest_question(messages)

        if question is None and messages:
            # Fallback to first message if no HumanMessage found
            question = messages[0].content if hasattr(messages[0], "content") else str(messages[0])

        # Get or initialize trace
        trace = extract_trace_from_state(state)
        if trace is None:
            trace = initialize_trace_in_state(state, question)

        # Instrument node execution
        with InstrumentationContext(trace, "planner") as ctx:
            prompt = f"""You are a query planner that analyzes questions and determines if they need to be decomposed into subquestions.

Your task:
1. Analyze the question to determine if it's complex enough to need decomposition
2. If yes, create 2-6 focused subquestions that will help answer it
3. If no, indicate that decomposition is not needed

Complex queries that typically need decomposition:
- Compare/contrast questions (e.g., "Compare X and Y")
- Multi-hop questions requiring multiple steps of reasoning
- Questions with multiple parts (e.g., "What are X, Y, and Z?")
- How-to questions with constraints or multiple options
- Evaluation questions (e.g., "Evaluate the pros and cons of X")
- Questions asking for lists of related items with different criteria

Simple queries that DON'T need decomposition:
- Single factual questions (e.g., "What is X?")
- Direct lookup questions (e.g., "When did X happen?")
- Simple explanation questions (e.g., "How does X work?")

Question: {question}

Analyze this question and create a query plan. If decomposition is needed, create focused subquestions that can be answered independently."""

            plan = planner.invoke([{"role": "user", "content": prompt}])

            # Record plan in metadata
            ctx.add_metadata(
                needs_decomposition=plan.needs_decomposition,
                subquestions_count=len(plan.subquestions),
                has_global_constraints=len(plan.global_constraints) > 0,
                reasoning=plan.reasoning[:200] if plan.reasoning else "",
            )

        # Build state updates
        state_updates = {
            "__execution_trace__": trace,
            "__query_plan__": {
                "needs_decomposition": plan.needs_decomposition,
                "subquestions": [
                    {
                        "id": sq.id,
                        "question": sq.question,
                        "must_have_constraints": sq.must_have_constraints,
                        "expected_answer_type": sq.expected_answer_type,
                        "priority": sq.priority,
                    }
                    for sq in plan.subquestions
                ],
                "global_constraints": plan.global_constraints,
                "stop_condition": plan.stop_condition,
                "reasoning": plan.reasoning,
            },
        }

        return state_updates

    return plan_query


def create_subquery_map_node(
    retriever_tool: BaseTool,
) -> Callable[[State], dict]:
    """Create a subquery map node that retrieves context for each subquestion.

    This node implements the "map" phase of the map-reduce pattern:
    1. Reads subquestions from the query plan
    2. For each subquestion, invokes the retriever
    3. Tags and accumulates results by subquestion ID
    4. Stores results in state for the synthesis (reduce) node

    This approach ensures each subquestion gets its own focused retrieval,
    avoiding the context ordering issues that occur when using a single
    retrieval with query rewriting.

    Args:
        retriever_tool: The retriever tool to use for each subquery.

    Returns:
        A function that retrieves context for all subquestions.
    """

    def map_subqueries(state: State) -> dict:
        messages = state["messages"]

        # Get the original question (use latest, not first)
        question = _get_latest_question(messages)

        if question is None and messages:
            # Fallback to first message if no HumanMessage found
            question = messages[0].content if hasattr(messages[0], "content") else str(messages[0])

        # Get or initialize trace
        trace = extract_trace_from_state(state)
        if trace is None:
            trace = initialize_trace_in_state(state, question)

        # Get query plan
        query_plan = state.get("__query_plan__", {})
        subquestions = query_plan.get("subquestions", [])
        needs_decomposition = query_plan.get("needs_decomposition", False)

        # Instrument node execution
        with InstrumentationContext(trace, "subquery_map") as ctx:
            subquery_results = {}
            all_contexts = []

            if needs_decomposition and subquestions:
                ctx.add_metadata(
                    mode="map_reduce",
                    subquestion_count=len(subquestions),
                )

                # Process each subquestion
                for i, sq in enumerate(subquestions):
                    sq_id = sq.get("id", f"sq_{i}")
                    sq_question = sq.get("question", "")

                    if not sq_question:
                        continue

                    # Invoke retriever for this subquestion
                    try:
                        # The retriever_tool expects a query string and returns formatted context
                        context = retriever_tool.invoke(sq_question)

                        # Tag the context with subquestion info
                        tagged_context = f"=== Evidence for: {sq_question} ===\n{context}"

                        subquery_results[sq_id] = {
                            "question": sq_question,
                            "context": context,
                            "priority": sq.get("priority", i),
                        }
                        all_contexts.append(tagged_context)

                        # Record retrieval in trace
                        ctx.record_retrieval(
                            query=sq_question,
                            documents_retrieved=_count_sources(context),
                            subquery_id=sq_id,
                        )

                    except Exception as e:
                        ctx.add_metadata(**{f"subquery_{sq_id}_error": str(e)})
                        subquery_results[sq_id] = {
                            "question": sq_question,
                            "context": "",
                            "error": str(e),
                        }

                ctx.add_metadata(
                    successful_retrievals=len(
                        [r for r in subquery_results.values() if r.get("context")]
                    ),
                    total_context_length=sum(
                        len(r.get("context", "")) for r in subquery_results.values()
                    ),
                )
            else:
                # No decomposition needed - do single retrieval with original question
                ctx.add_metadata(mode="single_query")

                try:
                    context = retriever_tool.invoke(question)
                    subquery_results["original"] = {
                        "question": question,
                        "context": context,
                    }
                    all_contexts.append(context)

                    # Record retrieval in trace
                    ctx.record_retrieval(
                        query=question,
                        documents_retrieved=_count_sources(context),
                    )

                except Exception as e:
                    ctx.add_metadata(retrieval_error=str(e))
                    subquery_results["original"] = {
                        "question": question,
                        "context": "",
                        "error": str(e),
                    }

            # Combine all contexts with clear separation
            combined_context = "\n\n---\n\n".join(all_contexts)

        # Create a ToolMessage with the combined context (for synthesis node)
        # This mimics the output of the normal retrieve -> tool flow
        tool_message = ToolMessage(
            content=combined_context,
            tool_call_id="subquery_map",
            name="retrieve",
        )

        # Build state updates
        state_updates = {
            "messages": [tool_message],
            "__execution_trace__": trace,
            "__subquery_results__": subquery_results,  # Detailed per-subquery results
        }

        return state_updates

    return map_subqueries


def create_synthesis_node(
    model: BaseLanguageModel,
    grounded_only: bool = False,
    context_policy: ContextPolicy | None = None,
) -> Callable[[State], dict]:
    """Create a synthesis node that combines evidence from multiple subquestions.

    This node synthesizes answers when query decomposition is used:
    - Answers each subquestion with citations
    - Produces final integrated answer with proper citation mapping
    - Works with query plans from the planner node

    For now (before full map-reduce implementation in Tier 4), this node works
    with the existing single-retrieval flow but structures synthesis around
    subquestions when a query plan exists.

    Args:
        model: The chat model to use for synthesis.
        grounded_only: Answer strictly from retrieved context (no outside knowledge).
        context_policy: Optional size budget / untrusted-data framing for retrieved context.

    Returns:
        A function that synthesizes answers and returns updated messages.
    """

    policy = context_policy or ContextPolicy()

    def synthesize_answer(state: State) -> dict:
        messages = state["messages"]

        # Get the original question (use latest, not first)
        question = _get_latest_question(messages)

        if question is None and messages:
            # Fallback to first message if no HumanMessage found
            question = messages[0].content if hasattr(messages[0], "content") else str(messages[0])

        # Get the retrieved context
        context = ""
        last_msg = messages[-1]
        if isinstance(last_msg, ToolMessage):
            context = last_msg.content
        else:
            tool_messages = [msg for msg in messages if isinstance(msg, ToolMessage)]
            if tool_messages:
                context = tool_messages[-1].content

        context = policy.fit(context)

        # Get or initialize trace
        trace = extract_trace_from_state(state)
        if trace is None:
            trace = initialize_trace_in_state(state, question)

        # Check if we have a query plan with subquestions
        query_plan = state.get("__query_plan__", {})
        needs_decomposition = query_plan.get("needs_decomposition", False)
        subquestions = query_plan.get("subquestions", [])
        global_constraints = query_plan.get("global_constraints", [])

        # Instrument node execution
        with InstrumentationContext(trace, "synthesis") as ctx:
            if needs_decomposition and subquestions:
                # Synthesis mode: answer subquestions and integrate
                ctx.add_metadata(
                    synthesis_mode="multi_subquestion",
                    subquestions_count=len(subquestions),
                    has_global_constraints=len(global_constraints) > 0,
                )

                # Build synthesis prompt with subquestions
                subquestions_text = "\n".join(
                    f"{i + 1}. {sq.get('question', '')}" for i, sq in enumerate(subquestions)
                )
                constraints_text = (
                    "\n".join(f"- {c}" for c in global_constraints)
                    if global_constraints
                    else "None"
                )

                prompt = f"""You are synthesizing an answer from retrieved context that was gathered for multiple subquestions.

IMPORTANT: You must cite your sources for every factual claim using [Source N] format.

Original Question: {question}

The context below was retrieved for these subquestions:
{subquestions_text}

Global Constraints to consider:
{constraints_text}

Retrieved Context (each source is numbered):
{policy.wrap(context)}

Your task:
1. Analyze the context from each subquestion
2. Produce a SINGLE integrated answer that addresses the original question
3. Include citations [Source N] after every factual claim
4. Keep the answer concise (3-5 sentences) while being comprehensive
5. Do NOT include headers like "SUBQUESTIONS:" or "INTEGRATED ANSWER:" - just provide the answer directly
{_GROUNDED_MULTI_RULE if grounded_only else ''}
Answer (with citations):"""

            else:
                # Standard single-query mode (backward compatible)
                ctx.add_metadata(synthesis_mode="single_query")

                prompt = f"""You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question.

IMPORTANT: You must cite your sources for every factual claim you make.

CITATION FORMAT:
- Cite sources using [Source N] format where N is the source number from the context below
- Every factual statement that comes from the context must have a citation
{_knowledge_rule(grounded_only)}
ANSWER REQUIREMENTS:
- Directly answer the question asked
- If the question asks for a specific entity (person, place, date, etc.), extract and provide that entity
- Use three sentences maximum and keep the answer concise
- Include citations [Source N] after factual claims from the context

Question: {question}

Context (each source is numbered):
{policy.wrap(context)}

Answer (with citations):"""

            response = model.invoke([{"role": "user", "content": prompt}])
            answer = content_to_text(response.content)

            # Remove meta-commentary notes (e.g., "Note: The answer is concise...")
            answer = _remove_meta_commentary(answer)

            # Post-process: extract just the integrated answer if headers are present
            # (LLMs sometimes output structured format even when asked not to)
            if "INTEGRATED ANSWER:" in answer:
                # Extract everything after "INTEGRATED ANSWER:"
                parts = answer.split("INTEGRATED ANSWER:")
                if len(parts) > 1:
                    answer = parts[1].strip()
                    ctx.add_metadata(extracted_integrated_answer=True)
            elif "SUBQUESTIONS:" in answer:
                # Try to find the last substantial paragraph as the final answer
                paragraphs = [p.strip() for p in answer.split("\n\n") if p.strip()]
                if len(paragraphs) > 1:
                    # Take the last paragraph that isn't a numbered item
                    for p in reversed(paragraphs):
                        if (
                            p
                            and not p[0].isdigit()
                            and not p.startswith("*")
                            and not p.startswith("-")
                        ):
                            answer = p
                            ctx.add_metadata(extracted_final_paragraph=True)
                            break

            # Validate and clean citations
            cleaned_answer, all_citations_valid = _validate_citations(answer, context)

            if not all_citations_valid:
                ctx.add_metadata(
                    invalid_citations_removed=True,
                    original_answer_length=len(answer),
                    cleaned_answer_length=len(cleaned_answer),
                )
                answer = cleaned_answer

            # Update trace with final answer
            if trace:
                trace.answer = answer

        # Build response message
        result_message = AIMessage(content=answer)

        # Return messages and preserve trace
        result = {
            "messages": [result_message],
            "__execution_trace__": trace,
        }

        return result

    return synthesize_answer


def create_rewrite_question_node(
    model: BaseLanguageModel,
) -> Callable[[State], dict]:
    """Create a node that rewrites the question for better retrieval.

    When retrieved documents are not relevant, this node reformulates
    the original question to improve retrieval results.

    Args:
        model: The chat model to use for rewriting.

    Returns:
        A function that rewrites the question and returns updated messages.
    """

    def rewrite_question(state: State) -> dict:
        messages = state["messages"]

        # Get the original question (use latest, not first)
        original_question = _get_latest_question(messages)

        if original_question is None and messages:
            # Fallback to first message if no HumanMessage found
            original_question = (
                messages[0].content if hasattr(messages[0], "content") else str(messages[0])
            )

        # Get or initialize trace
        trace = extract_trace_from_state(state)
        if trace is None:
            trace = initialize_trace_in_state(state, original_question)

        # Get rewrite attempt counter
        rewrite_attempts = state.get("__rewrite_attempts__", 0)

        # Instrument node execution
        with InstrumentationContext(trace, "rewrite_question") as ctx:
            # Check if we have gap analysis to use for targeted rewriting
            gap_analysis = state.get("__evidence_gap_analysis__")

            if gap_analysis and gap_analysis.get("next_retrieval_tasks"):
                # Use gap analysis for targeted retrieval query generation
                retrieval_tasks = gap_analysis.get("next_retrieval_tasks", [])
                missing_points = gap_analysis.get("missing_points", [])

                # Use the first retrieval task's query as the basis, or generate from missing points
                if retrieval_tasks and len(retrieval_tasks) > 0:
                    # Use the suggested query from gap analysis (it's a dict with "query" and "focus" keys)
                    task = retrieval_tasks[0]
                    if isinstance(task, dict):
                        rewritten_query = task.get("query", original_question)
                    else:
                        # Fallback if structure is different
                        rewritten_query = str(task) if task else original_question

                    ctx.add_metadata(
                        rewrite_source="gap_analysis",
                        gap_analysis_used=True,
                        targeted_retrieval=True,
                    )
                else:
                    # Fall back to generating query from missing points
                    missing_info = "\n".join(f"- {point}" for point in missing_points[:3])
                    attempt_info = (
                        f" (Attempt {rewrite_attempts + 1})" if rewrite_attempts > 0 else ""
                    )
                    prompt = f"""You are a question re-writer. Previous retrieval was insufficient. Generate a targeted query to find the missing information.

Original question: {original_question}{attempt_info}

Missing information needed:
{missing_info}

Generate a focused retrieval query to find this specific information:"""

                    response = model.invoke([{"role": "user", "content": prompt}])
                    rewritten_query = content_to_text(response.content)
                    ctx.add_metadata(
                        rewrite_source="gap_analysis_missing_points",
                        gap_analysis_used=True,
                    )
            else:
                # Standard question rewriting (no gap analysis available)
                attempt_info = f" (Attempt {rewrite_attempts + 1})" if rewrite_attempts > 0 else ""
                prompt = f"""You are a question re-writer. Your task is to convert an input question to a better version that is optimized for vectorstore retrieval.

Look at the initial question and formulate an improved question.

Here is the initial question:

{original_question}{attempt_info}

Formulate an improved question."""

                response = model.invoke([{"role": "user", "content": prompt}])
                rewritten_query = content_to_text(response.content)
                ctx.add_metadata(rewrite_source="standard")

            # Record query rewrite
            ctx.add_metadata(rewrite_attempt=rewrite_attempts + 1)
            ctx.record_query_rewrite(
                original_query=original_question,
                rewritten_query=rewritten_query,
            )

        # Return messages and preserve trace
        result = {"messages": [HumanMessage(content=rewritten_query)]}
        if trace:
            result["__execution_trace__"] = trace
        return result

    return rewrite_question


def create_generate_answer_node(
    model: BaseLanguageModel,
    grounded_only: bool = False,
    context_policy: ContextPolicy | None = None,
) -> Callable[[State], dict]:
    """Create a node that generates the final answer.

    This node takes the retrieved context and generates a response
    to the user's question.

    Args:
        model: The chat model to use for answer generation.
        grounded_only: Answer strictly from retrieved context (no outside knowledge).
        context_policy: Optional size budget / untrusted-data framing for retrieved context.

    Returns:
        A function that generates an answer and returns updated messages.
    """

    policy = context_policy or ContextPolicy()

    def generate_answer(state: State) -> dict:
        messages = state["messages"]

        # Debug logging
        logger.debug("generate_answer: Total messages = %d", len(messages))
        for i, msg in enumerate(messages):
            logger.debug("  Message %d: %s", i, type(msg).__name__)
            if isinstance(msg, ToolMessage):
                logger.debug("    ToolMessage content length: %d", len(msg.content))

        # Get the original question (use latest, not first)
        question = _get_latest_question(messages)

        if question is None and messages:
            # Fallback to first message if no HumanMessage found
            question = messages[0].content if hasattr(messages[0], "content") else str(messages[0])

        # Get the retrieved context (last tool message content)
        # Check if last message is ToolMessage
        last_msg = messages[-1]
        if isinstance(last_msg, ToolMessage):
            context = last_msg.content
            doc_count = context.count("\n\n") + 1
            logger.debug("generate_answer: Found ToolMessage with %d documents", doc_count)
        else:
            # Fallback: try to find any ToolMessage
            tool_messages = [msg for msg in messages if isinstance(msg, ToolMessage)]
            if tool_messages:
                context = tool_messages[-1].content
                logger.debug("generate_answer: Using ToolMessage from earlier in messages")
            else:
                # No ToolMessage found - this is a problem!
                logger.debug("generate_answer: ERROR - No ToolMessage found!")
                context = ""

        context = policy.fit(context)

        # Get or initialize trace
        trace = extract_trace_from_state(state)
        if trace is None:
            trace = initialize_trace_in_state(state, question)

        # Instrument node execution
        with InstrumentationContext(trace, "generate_answer") as ctx:
            # Build prompt with citation requirements
            #
            # NOTE: Citation Trade-off (Dec 2025)
            # The strict citation requirements improve faithfulness (1.0) but reduce
            # answer_relevancy (~0.70 vs 0.98 baseline) because the model prioritizes
            # citing sources over directly answering questions.
            #
            # Future options to revisit:
            # - Option B: Tune prompt to emphasize "answer the question first, then cite"
            # - Option C: Only require citations for non-obvious/disputed claims
            # - Option D: Make citation strictness configurable via agent parameters
            #
            # For now, we accept the trade-off since factual grounding is valuable.
            #
            prompt = f"""You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question.

IMPORTANT: You must cite your sources for every factual claim you make.

CITATION FORMAT:
- Cite sources using [Source N] format where N is the source number from the context below
- Every factual statement that comes from the context must have a citation
{_knowledge_rule(grounded_only)}
ANSWER REQUIREMENTS:
- Directly answer the question asked
- If the question asks for a specific entity (person, place, date, etc.), extract and provide that entity
- Use three sentences maximum and keep the answer concise
- Include citations [Source N] after factual claims from the context

Question: {question}

Context (each source is numbered):
{policy.wrap(context)}

Answer (with citations):"""

            response = model.invoke([{"role": "user", "content": prompt}])
            answer = content_to_text(response.content)

            # Remove meta-commentary notes (e.g., "Note: The answer is concise...")
            answer = _remove_meta_commentary(answer)

            # Validate and clean citations
            cleaned_answer, all_citations_valid = _validate_citations(answer, context)

            if not all_citations_valid:
                # Log that we removed invalid citations
                ctx.add_metadata(
                    invalid_citations_removed=True,
                    original_answer_length=len(answer),
                    cleaned_answer_length=len(cleaned_answer),
                )
                answer = cleaned_answer
                # Update response content with cleaned answer
                response.content = answer

            # Update trace with final answer
            if trace:
                trace.answer = answer

        # Return messages and preserve trace
        # IMPORTANT: Preserve all messages, not just the response!
        # The ToolMessage is needed for context extraction in evaluation
        logger.debug("generate_answer: Returning %d messages + 1 new response", len(messages))
        logger.debug(
            "  Messages to return: %s + AIMessage",
            [type(m).__name__ for m in messages],
        )

        # Return all existing messages plus the new response
        # This preserves the ToolMessage for evaluation
        result = {"messages": messages + [response]}
        if trace:
            result["__execution_trace__"] = trace
        return result

    return generate_answer
