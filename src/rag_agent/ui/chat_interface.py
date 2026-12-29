"""Chat interface components for the Streamlit UI."""

import logging
import re
from pathlib import Path
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag_agent.agent import RAGAgent
from rag_agent.conversation import (
    ConversationHistoryManager,
    StreamlitStorageBackend,
)
from rag_agent.llm_providers import LLMProvider, get_embeddings_from_config
from rag_agent.store_utils import list_table_names

logger = logging.getLogger(__name__)


def _parse_source_header(header_line: str) -> dict[str, Any] | None:
    """Parse a source header line from retrieved documents.

    Parses lines like:
        Source 1 [chunk_id: abc123:0:0] [source: https://example.com] [page: 5-6]

    Args:
        header_line: The header line to parse.

    Returns:
        Dict with keys: number, source_path, chunk_id, page_start, page_end.
        Returns None if parsing fails.
    """
    # Match "Source N" at start
    source_match = re.match(r"Source (\d+)", header_line)
    if not source_match:
        return None

    result = {
        "number": int(source_match.group(1)),
        "source_path": None,
        "chunk_id": None,
        "page_start": None,
        "page_end": None,
    }

    # Extract chunk_id
    chunk_match = re.search(r"\[chunk_id:\s*([^\]]+)\]", header_line)
    if chunk_match:
        result["chunk_id"] = chunk_match.group(1).strip()

    # Extract source path
    source_match = re.search(r"\[source:\s*([^\]]+)\]", header_line)
    if source_match:
        result["source_path"] = source_match.group(1).strip()

    # Extract page numbers
    page_match = re.search(r"\[page:\s*(\d+)(?:-(\d+))?\]", header_line)
    if page_match:
        result["page_start"] = int(page_match.group(1))
        if page_match.group(2):
            result["page_end"] = int(page_match.group(2))
        else:
            result["page_end"] = result["page_start"]

    return result


def _extract_sources_from_messages(messages: list) -> list[dict[str, Any]]:
    """Extract source information from ToolMessages in the message list.

    Args:
        messages: List of messages from agent.invoke() result.

    Returns:
        List of source dicts with keys: number, source_path, chunk_id, page_start, page_end.
    """
    sources = []
    tool_message_count = 0

    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.content:
            tool_message_count += 1
            logger.debug(
                "_extract_sources_from_messages: Found ToolMessage #%d with %d chars",
                tool_message_count,
                len(msg.content),
            )
            # Split by document separator (documents are separated by "\n\n---\n\n")
            # Each document starts with "Source N [...]"
            # Handle both single-line and multi-line source headers
            content = msg.content
            # Split by document separator first
            doc_sections = content.split("\n\n---\n\n")
            logger.debug(
                "_extract_sources_from_messages: Split into %d document sections", len(doc_sections)
            )

            for i, section in enumerate(doc_sections):
                # Get first line which should be the source header
                lines = section.split("\n")
                if lines:
                    header_line = lines[0]
                    logger.debug(
                        "_extract_sources_from_messages: Section %d header: %s",
                        i + 1,
                        header_line[:100],
                    )
                    if header_line.startswith("Source "):
                        parsed = _parse_source_header(header_line)
                        if parsed:
                            logger.debug(
                                "_extract_sources_from_messages: Parsed source %d: %s",
                                parsed.get("number"),
                                parsed.get("source_path", "no path"),
                            )
                            # Only require source_path if it exists, but allow sources without it
                            # This ensures we capture all sources even if source_path is missing
                            if parsed.get("source_path"):
                                sources.append(parsed)
                            else:
                                # Log warning but still try to add if we have at least a number
                                logger.debug(
                                    "Source header missing source_path: %s", header_line[:100]
                                )
                                # Still add if we have a valid source number
                                if parsed.get("number"):
                                    sources.append(parsed)
                        else:
                            logger.debug(
                                "_extract_sources_from_messages: Failed to parse header: %s",
                                header_line[:100],
                            )
                    else:
                        logger.debug(
                            "_extract_sources_from_messages: Header doesn't start with 'Source ': %s",
                            header_line[:50],
                        )

    logger.debug(
        "_extract_sources_from_messages: Extracted %d sources from %d ToolMessages",
        len(sources),
        tool_message_count,
    )
    return sources


def _extract_cited_numbers(answer: str) -> set[int]:
    """Extract source numbers cited in the answer.

    Looks for patterns like [Source 1], [Source 2], etc.

    Args:
        answer: The answer text.

    Returns:
        Set of cited source numbers.
    """
    matches = re.findall(r"\[Source (\d+)\]", answer)
    return set(int(n) for n in matches)


def _get_or_create_agent(store_path: str, table_name: str, config: dict[str, Any]) -> RAGAgent:
    """Get or create an agent instance for the given index.

    Args:
        store_path: Path to the vector store.
        table_name: Name of the table.
        config: Agent configuration (model, temperature, etc.).

    Returns:
        RAGAgent instance.
    """
    # Check cache
    if "agent_instance" not in st.session_state:
        st.session_state.agent_instance = {}

    # Include configuration in cache key so agents are recreated when config changes
    config_hash = (
        f"{config.get('model_provider')}:{config.get('model_name')}:"
        f"{config.get('temperature', 0.0)}:{config.get('enable_hyde', True)}:"
        f"{config.get('enable_hybrid', True)}:{config.get('retriever_k', 20)}:"
        f"{config.get('grounded_only', False)}:"
        f"{config.get('embeddings_provider')}:{config.get('embeddings_model')}"
    )
    cache_key = f"{store_path}:{table_name}:{config_hash}"
    if cache_key in st.session_state.agent_instance:
        return st.session_state.agent_instance[cache_key]

    # Create new agent
    try:
        import lancedb
        from langchain_community.vectorstores import LanceDB

        db = lancedb.connect(store_path)
        db.open_table(table_name)  # Verify table exists

        # Create embeddings - fall back to model_provider if embeddings_provider not set
        # This matches the behavior in create_rag_agent()
        embeddings_provider = config.get("embeddings_provider") or config.get("model_provider")
        embeddings = get_embeddings_from_config(
            provider=embeddings_provider,
            model_name=config.get("embeddings_model"),
        )

        # Create vectorstore retriever
        vectorstore = LanceDB(
            connection=db,
            table_name=table_name,
            embedding=embeddings,
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": config.get("retriever_k", 20)})

        # Create agent
        llm_provider = None
        if config.get("model_provider"):
            llm_provider = LLMProvider(config["model_provider"])

        agent = RAGAgent(
            retriever=retriever,
            model_provider=llm_provider,
            model_name=config.get("model_name"),
            temperature=config.get("temperature", 0.0),
            enable_hyde=config.get("enable_hyde", True),
            grounded_only=config.get("grounded_only", False),
            embeddings=embeddings,
        )

        # Log agent configuration
        provider_str = llm_provider.value if llm_provider else "default"
        model_str = config.get("model_name") or "default"
        logger.info(
            "Created RAGAgent: provider=%s, model=%s, temperature=%.2f, hyde=%s, hybrid=%s",
            provider_str,
            model_str,
            config.get("temperature", 0.0),
            config.get("enable_hyde", True),
            config.get("enable_hybrid", True),
        )
        # Also log to console for visibility
        print(f"[RAG Agent] Using provider: {provider_str}, model: {model_str}")

        # Cache agent
        st.session_state.agent_instance[cache_key] = agent
        return agent

    except Exception as e:
        logger.error("Error creating agent: %s", e)
        raise


def render_chat_interface() -> None:
    """Render the chat interface with conversation history."""
    st.header("Chat with Your Index")

    # Check if an index is selected
    if "current_index_path" not in st.session_state or not st.session_state.current_index_path:
        st.warning("Please select or create an index first.")
        return

    store_path = st.session_state.current_index_path
    table_name = st.session_state.get("current_index_table", "documents")

    # Validate that the index has a table (documents have been indexed)
    resolved_path = None
    try:
        import lancedb

        # Ensure path is absolute and exists
        store_path_obj = Path(store_path)
        if not store_path_obj.exists():
            st.error(f"Index path does not exist: {store_path}")
            return

        # Resolve to absolute path for consistency
        resolved_path = str(store_path_obj.resolve())
        db = lancedb.connect(resolved_path)

        table_names = list_table_names(db)

        if not table_names:
            st.info(
                f"Index created at {resolved_path}, but no tables found. Please add documents to this index first."
            )
            return

        if table_name not in table_names:
            st.warning(
                f"Table '{table_name}' not found in index. Available tables: {', '.join(table_names)}. "
                f"Using first available table: {table_names[0]}"
            )
            # Update to use the first available table
            table_name = table_names[0]
            st.session_state.current_index_table = table_name
    except ImportError:
        st.error("LanceDB is not installed. Please install it with: pip install lancedb")
        return
    except Exception as e:
        logger.error("Error validating index: %s", e, exc_info=True)
        st.error(
            f"Could not validate index at {store_path}. Error: {str(e)}\n\n"
            f"Please ensure:\n"
            f"- The index path exists and is accessible\n"
            f"- The index was created successfully\n"
            f"- You have read permissions for the index directory"
        )
        return

    # Use resolved path for consistency
    if resolved_path and resolved_path != store_path:
        # Update session state with resolved path
        st.session_state.current_index_path = resolved_path
        store_path = resolved_path

    # Initialize conversation history manager
    storage_backend = StreamlitStorageBackend(st.session_state)
    history_manager = ConversationHistoryManager(storage_backend)
    history_key = history_manager.get_history_key(resolved_path, table_name)

    # Get agent configuration
    config = _get_agent_config()

    # Clear history button
    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("Clear History", type="secondary"):
            history_manager.clear_history(resolved_path, table_name)
            # Clear sources for this conversation
            if "message_sources" in st.session_state:
                message_sources_key = f"{history_key}_sources"
                if message_sources_key in st.session_state.message_sources:
                    st.session_state.message_sources[message_sources_key] = {}
            st.rerun()

    # Display conversation history
    messages = history_manager.get_history(resolved_path, table_name)
    # Store message sources separately for display
    if "message_sources" not in st.session_state:
        st.session_state.message_sources = {}
    message_sources_key = f"{history_key}_sources"
    if message_sources_key not in st.session_state.message_sources:
        st.session_state.message_sources[message_sources_key] = {}

    for i, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.write(msg.content)
        elif isinstance(msg, AIMessage):
            with st.chat_message("assistant"):
                st.write(msg.content)
                # Show sources if we have them stored for this message
                if i in st.session_state.message_sources[message_sources_key]:
                    sources = st.session_state.message_sources[message_sources_key][i]
                    _display_sources_list(sources)

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message to history
        user_msg = HumanMessage(content=prompt)
        history_manager.add_message(resolved_path, table_name, user_msg)
        messages = history_manager.get_history(resolved_path, table_name)

        # Display user message
        with st.chat_message("user"):
            st.write(prompt)

        # Get or create agent (use resolved path)
        try:
            agent = _get_or_create_agent(store_path, table_name, config)
        except Exception as e:
            st.error(f"Error loading agent: {e}")
            # Remove the user message on error
            messages = history_manager.get_history(resolved_path, table_name)
            if (
                messages
                and isinstance(messages[-1], HumanMessage)
                and messages[-1].content == prompt
            ):
                messages.pop()
                history_manager.storage.set(history_key, messages)
            return

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Pass full conversation history to agent
                    result = agent.invoke(messages)

                    # Extract new AI message using common logic
                    result_messages = result.get("messages", [])
                    if result_messages:
                        # Use common message extraction logic
                        current_history_len = len(messages) - 1  # -1 because we just added user msg
                        new_ai_msg = history_manager.extract_new_ai_message(
                            result_messages, current_history_len
                        )

                        if new_ai_msg:
                            # Validate answer using common logic
                            is_valid, answer_content = history_manager.validate_answer(new_ai_msg)

                            if is_valid and answer_content:
                                # Add the new AI message to our history
                                history_manager.add_message(resolved_path, table_name, new_ai_msg)
                                messages = history_manager.get_history(resolved_path, table_name)
                                st.write(answer_content)

                                # Extract and display sources
                                # Use result_messages (all messages) to ensure ToolMessages are included
                                cited_sources = _extract_cited_sources(new_ai_msg, result_messages)
                                if cited_sources:
                                    # Store sources for this message index
                                    msg_index = len(messages) - 1
                                    st.session_state.message_sources[message_sources_key][
                                        msg_index
                                    ] = cited_sources
                                    _display_sources_list(cited_sources)
                                else:
                                    # Debug: log why sources weren't found
                                    logger.debug(
                                        "No cited sources found. AI message: %s, Total messages: %d",
                                        new_ai_msg.content[:100] if new_ai_msg.content else "empty",
                                        len(result_messages),
                                    )
                                    tool_messages = [
                                        m for m in result_messages if isinstance(m, ToolMessage)
                                    ]
                                    logger.debug("ToolMessages in result: %d", len(tool_messages))

                                # Display execution trace if available (SHOULD HAVE)
                                trace = result.get("__execution_trace__")
                                if trace:
                                    with st.expander("Execution Trace (Debug)"):
                                        # Use to_dict() if available, otherwise convert to string
                                        if hasattr(trace, "to_dict"):
                                            st.json(trace.to_dict())
                                        elif hasattr(trace, "__dict__"):
                                            st.json(trace.__dict__)
                                        else:
                                            st.text(str(trace))
                            else:
                                # Answer is empty - log warning
                                logger.warning("AI response is empty")
                                st.error("The agent returned an empty response. Please try again.")
                        else:
                            # Fallback: try to extract from last message
                            last_msg = result_messages[-1]
                            if isinstance(last_msg, AIMessage):
                                # Validate answer using common logic
                                is_valid, answer_content = history_manager.validate_answer(last_msg)

                                if is_valid and answer_content:
                                    history_manager.add_message(resolved_path, table_name, last_msg)
                                    messages = history_manager.get_history(
                                        resolved_path, table_name
                                    )
                                    st.write(answer_content)
                                    # Extract and display sources
                                    cited_sources = _extract_cited_sources(
                                        last_msg, result_messages
                                    )
                                    if cited_sources:
                                        msg_index = len(messages) - 1
                                        st.session_state.message_sources[message_sources_key][
                                            msg_index
                                        ] = cited_sources
                                        _display_sources_list(cited_sources)
                                else:
                                    logger.warning("AI response is empty (fallback)")
                                    st.error(
                                        "The agent returned an empty response. Please try again."
                                    )
                            else:
                                st.warning("No AI response generated")

                except Exception as e:
                    st.error(f"Error generating response: {e}")
                    logger.exception("Error in chat interface")
                    # Remove user message on error
                    messages = history_manager.get_history(resolved_path, table_name)
                    if (
                        messages
                        and isinstance(messages[-1], HumanMessage)
                        and messages[-1].content == prompt
                    ):
                        messages.pop()
                        history_manager.storage.set(history_key, messages)


def _extract_cited_sources(msg: AIMessage, all_messages: list) -> list[dict[str, Any]]:
    """Extract cited sources for an AI message.

    Args:
        msg: The AI message to extract sources for.
        all_messages: All messages from the agent invocation (for source extraction).

    Returns:
        List of cited source dicts.
    """
    # Extract sources from ToolMessages
    all_sources = _extract_sources_from_messages(all_messages)
    logger.debug("_extract_cited_sources: Found %d sources from ToolMessages", len(all_sources))
    if all_sources:
        logger.debug(
            "_extract_cited_sources: Source numbers: %s", [s["number"] for s in all_sources]
        )

    if not all_sources:
        logger.debug("_extract_cited_sources: No sources found in ToolMessages")
        return []

    # Get cited source numbers from the answer
    answer = msg.content if hasattr(msg, "content") else str(msg)
    cited_numbers = _extract_cited_numbers(answer)
    logger.debug(
        "_extract_cited_sources: Found %d cited numbers in answer: %s",
        len(cited_numbers),
        cited_numbers,
    )
    logger.debug("_extract_cited_sources: Answer preview (first 200 chars): %s", answer[:200])

    if not cited_numbers:
        logger.debug(
            "_extract_cited_sources: No citations found in answer - answer may not have [Source N] format"
        )
        # If answer doesn't have citations but we have sources, check if we should display all sources
        # This is a fallback: if LLM didn't cite but retrieved sources exist, show them
        logger.debug(
            "_extract_cited_sources: Fallback - returning all sources since answer has no citations"
        )
        return all_sources

    # Filter to only cited sources and deduplicate
    seen_numbers = set()
    cited_sources = []
    for src in all_sources:
        if src["number"] in cited_numbers and src["number"] not in seen_numbers:
            cited_sources.append(src)
            seen_numbers.add(src["number"])

    # Sort by source number
    cited_sources.sort(key=lambda x: x["number"])
    logger.debug("_extract_cited_sources: Returning %d cited sources", len(cited_sources))

    return cited_sources


def _display_sources_list(cited_sources: list[dict[str, Any]]) -> None:
    """Display a list of cited sources.

    Args:
        cited_sources: List of source dicts with keys: number, source_path, page_start, page_end.
    """
    if not cited_sources:
        return

    st.markdown("**Sources:**")
    for src in cited_sources:
        source_text = f"[{src['number']}] {src['source_path']}"
        if src.get("page_start"):
            if src.get("page_end") and src["page_end"] != src["page_start"]:
                source_text += f" (pages {src['page_start']}-{src['page_end']})"
            else:
                source_text += f" (page {src['page_start']})"
        st.markdown(f"- {source_text}")


def _get_agent_config() -> dict[str, Any]:
    """Get agent configuration from session state or defaults.

    Returns:
        Dict with agent configuration.
    """
    return {
        "model_provider": st.session_state.get("agent_model_provider"),
        "model_name": st.session_state.get("agent_model_name"),
        "temperature": st.session_state.get("agent_temperature", 0.0),
        "enable_hyde": st.session_state.get("agent_enable_hyde", True),
        "enable_hybrid": st.session_state.get("agent_enable_hybrid", True),
        "grounded_only": st.session_state.get("agent_grounded_only", False),
        "retriever_k": st.session_state.get("agent_retriever_k", 20),
        "embeddings_provider": st.session_state.get("agent_embeddings_provider"),
        "embeddings_model": st.session_state.get("agent_embeddings_model"),
    }
