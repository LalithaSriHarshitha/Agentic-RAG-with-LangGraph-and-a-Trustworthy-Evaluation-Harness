"""Command-line interface for the RAG agent."""

import json
import re
from pathlib import Path

import click
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag_agent.conversation import (
    ConversationHistoryManager,
    DictStorageBackend,
)
from rag_agent.message_utils import content_to_text
from rag_agent.store_utils import extract_source_paths

# Module-level conversation history storage (using common module)
_cli_storage = DictStorageBackend()
_conversation_manager = ConversationHistoryManager(_cli_storage)


def _handle_vector_store_error(
    error: Exception, store_path: str, table_name: str
) -> click.ClickException:
    """Handle vector store errors with helpful messages for corruption detection.

    Args:
        error: The exception that occurred.
        store_path: Path to the vector store.
        table_name: Name of the table being accessed.

    Returns:
        A ClickException with a helpful error message.
    """
    error_msg = str(error)

    # Detect corruption indicators
    is_corruption = (
        "out of range" in error_msg.lower()
        or "corrupt" in error_msg.lower()
        or "invalid" in error_msg.lower()
        or "panicked" in error_msg.lower()
        or "rust future panicked" in error_msg.lower()
        or ("index" in error_msg.lower() and "out of range" in error_msg.lower())
    )

    if is_corruption:
        return click.ClickException(
            f"Vector store appears to be corrupted at {store_path}.\n"
            f"Error: {error_msg}\n\n"
            f"To fix this:\n"
            f"  1. Delete the corrupted store: rm -rf {store_path}\n"
            f"  2. Re-index your documents: rag-agent index <sources> --store-path {store_path}\n\n"
            f"If the problem persists, check:\n"
            f"  - Disk space and file system integrity\n"
            f"  - LanceDB version compatibility\n"
            f"  - Concurrent access during indexing"
        )
    else:
        return click.ClickException(
            f"Failed to open vector store: {error_msg}\n\n"
            f"Make sure the store exists and was created with the same table name.\n"
            f"Store path: {store_path}\n"
            f"Table name: {table_name}"
        )


def _parse_source_header(header_line: str) -> dict | None:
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


def _extract_sources_from_messages(messages: list) -> list[dict]:
    """Extract source information from ToolMessages in the message list.

    Args:
        messages: List of messages from agent.invoke() result.

    Returns:
        List of source dicts with keys: number, source_path, chunk_id, page_start, page_end.
    """
    sources = []

    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.content:
            # Split by document separator (documents are separated by newlines)
            # Each document starts with "Source N [...]"
            lines = content_to_text(msg.content).split("\n")
            for line in lines:
                if line.startswith("Source "):
                    parsed = _parse_source_header(line)
                    if parsed and parsed["source_path"]:
                        sources.append(parsed)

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


def _query_with_sources(agent, messages: list) -> tuple[str, list[dict]]:
    """Query agent and return answer with cited source information.

    Uses agent.invoke() to get full message history, extracts sources
    from ToolMessages, and filters to only sources cited in the answer.

    Args:
        agent: The RAGAgent instance.
        messages: List of messages (conversation history + new user message).

    Returns:
        Tuple of (answer_text, list of cited source dicts).
    """
    # Use invoke to get full message history
    result = agent.invoke(messages)
    result_messages = result.get("messages", [])

    # Get the answer (last AIMessage content)
    answer = ""
    if result_messages:
        # Find the last AIMessage
        for msg in reversed(result_messages):
            if isinstance(msg, AIMessage):
                answer = content_to_text(msg.content) if hasattr(msg, "content") else str(msg)
                break
        # Fallback to last message if no AIMessage found
        if not answer:
            answer = (
                content_to_text(result_messages[-1].content)
                if hasattr(result_messages[-1], "content")
                else str(result_messages[-1])
            )

    # Extract all sources from ToolMessages
    all_sources = _extract_sources_from_messages(result_messages)

    # Get cited source numbers from the answer
    cited_numbers = _extract_cited_numbers(answer)

    # Filter to only cited sources and deduplicate by source number
    seen_numbers = set()
    cited_sources = []
    for src in all_sources:
        if src["number"] in cited_numbers and src["number"] not in seen_numbers:
            cited_sources.append(src)
            seen_numbers.add(src["number"])

    # Sort by source number
    cited_sources.sort(key=lambda x: x["number"])

    return answer, cited_sources


def _display_sources(sources: list[dict]):
    """Display cited sources in compact format.

    Args:
        sources: List of source dicts with keys: number, source_path, page_start, page_end.
    """
    if not sources:
        return

    click.echo("\nSources:")
    for src in sources:
        line = f"  [{src['number']}] {src['source_path']}"
        if src.get("page_start"):
            if src.get("page_end") and src["page_end"] != src["page_start"]:
                line += f" (pages {src['page_start']}-{src['page_end']})"
            else:
                line += f" (page {src['page_start']})"
        click.echo(line)


def _display_conversation_history(store_path: str, table_name: str):
    """Display a summary of conversation history.

    Args:
        store_path: Path to the vector store.
        table_name: Name of the table.
    """
    messages = _conversation_manager.get_history(store_path, table_name)
    if not messages:
        click.echo("No conversation history.")
        return

    click.echo(f"\nConversation History ({len(messages)} messages):")
    click.echo("-" * 50)

    turn = 1
    for i, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            content = content_to_text(msg.content)
            # Truncate long questions
            if len(content) > 80:
                content = content[:77] + "..."
            click.echo(f"  Turn {turn}: Q: {content}")
            turn += 1
        elif isinstance(msg, AIMessage):
            # Just mark that there was a response
            pass

    click.echo("-" * 50)


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose output")
@click.version_option(version="0.1.0", prog_name="rag-agent")
@click.pass_context
def cli(ctx: click.Context, verbose: bool):
    """RAG Agent - An intelligent retrieval-augmented generation system.

    Index documents from URLs, files, or directories into a vector store,
    then query the indexed content using natural language.

    Examples:

    \b
      # Index a website
      rag-agent index https://docs.example.com --store-path ./my_store

    \b
      # Index local files
      rag-agent index ./documents --store-path ./my_store

    \b
      # Query interactively
      rag-agent query --store-path ./my_store --interactive

    \b
      # Single query
      rag-agent query "What is RAG?" --store-path ./my_store
    """
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    load_dotenv()


@cli.command()
@click.argument("sources", nargs=-1)
@click.option("--url", "-u", multiple=True, help="URL to index (can be repeated)")
@click.option(
    "--file",
    "-f",
    "files",
    multiple=True,
    type=click.Path(exists=True),
    help="File to index (can be repeated)",
)
@click.option(
    "--directory", "-d", type=click.Path(exists=True), help="Directory to index recursively"
)
@click.option(
    "--glob",
    "glob_pattern",
    default="**/*.{pdf,md,txt}",
    help="Glob pattern for directory [default: **/*.{pdf,md,txt}]",
)
@click.option(
    "--store-path", required=True, type=click.Path(), help="Path to vector store (required)"
)
@click.option(
    "--store-type",
    type=click.Choice(["lancedb", "in_memory"]),
    default="lancedb",
    help="Vector store type [default: lancedb]",
)
@click.option("--table-name", default="documents", help="Table name [default: documents]")
@click.option(
    "--mode",
    type=click.Choice(["overwrite", "append"]),
    default="overwrite",
    help="Write mode [default: overwrite]",
)
@click.option("--chunk-size", default=500, type=int, help="Chunk size in tokens [default: 500]")
@click.option("--chunk-overlap", default=100, type=int, help="Chunk overlap [default: 100]")
@click.option(
    "--embeddings-provider",
    type=click.Choice(["ollama", "openai", "google"]),
    help="Embeddings provider [default: from env or openai]",
)
@click.option("--embeddings-model", help="Embeddings model name")
@click.pass_context
def index(
    ctx,
    sources,
    url,
    files,
    directory,
    glob_pattern,
    store_path,
    store_type,
    table_name,
    mode,
    chunk_size,
    chunk_overlap,
    embeddings_provider,
    embeddings_model,
):
    """Index documents into a vector store.

    SOURCES can be URLs, file paths, or directory paths. The source type
    is auto-detected. You can also use --url, --file, or --directory
    options explicitly.

    Examples:

    \b
      # Index from URL
      rag-agent index https://example.com/docs --store-path ./store

    \b
      # Index local markdown files
      rag-agent index ./docs --store-path ./store --glob "**/*.md"

    \b
      # Append to existing store
      rag-agent index new_doc.pdf --store-path ./store --mode append
    """
    verbose = ctx.obj.get("verbose", False)

    # Collect all sources
    all_sources = list(sources) + list(url) + list(files)
    if directory:
        all_sources.append(directory)

    if not all_sources:
        raise click.UsageError(
            "No sources provided. Specify URLs, files, or directories as arguments, "
            "or use --url, --file, or --directory options."
        )

    # Import here to avoid slow startup
    from .document_loader import create_vector_store, split_documents
    from .file_loader import load_documents_from_sources
    from .llm_providers import LLMProvider, get_embeddings_from_config

    # Load documents
    if verbose:
        click.echo(f"Loading documents from {len(all_sources)} source(s)...")

    try:
        documents = load_documents_from_sources(all_sources, glob_pattern)
    except FileNotFoundError as e:
        raise click.ClickException(str(e))

    if not documents:
        raise click.ClickException("No documents found in the specified sources.")

    if verbose:
        click.echo(f"Loaded {len(documents)} document(s)")

    # Split documents
    doc_splits = split_documents(documents, chunk_size, chunk_overlap)

    if verbose:
        click.echo(f"Split into {len(doc_splits)} chunk(s)")

    # Create embeddings
    provider = None
    if embeddings_provider:
        provider = LLMProvider(embeddings_provider)

    embeddings = get_embeddings_from_config(
        provider=provider,
        model_name=embeddings_model,
    )

    # Create vector store
    if store_type == "lancedb":
        # Ensure the store path directory exists
        store_dir = Path(store_path)
        store_dir.mkdir(parents=True, exist_ok=True)

    try:
        _ = create_vector_store(
            doc_splits,
            embeddings=embeddings,
            vectorstore_type=store_type,
            vectorstore_path=store_path if store_type == "lancedb" else None,
            table_name=table_name,
            mode=mode,
        )
    except ImportError as e:
        if "lancedb" in str(e).lower():
            raise click.ClickException(
                "LanceDB is required for persistent storage. "
                "Install with: pip install 'rag-agent[vectorstore]'"
            )
        raise

    # Get source summary
    sources_indexed = set()
    for doc in doc_splits:
        if "source_path" in doc.metadata:
            sources_indexed.add(doc.metadata["source_path"])

    click.echo(
        f"Successfully indexed {len(doc_splits)} chunks from {len(sources_indexed)} source(s)"
    )
    click.echo(f"Vector store saved to: {store_path}")


@cli.command()
@click.argument("question", required=False)
@click.option(
    "--store-path",
    required=True,
    type=click.Path(exists=True),
    help="Path to vector store (required)",
)
@click.option("--table-name", default="documents", help="Table name [default: documents]")
@click.option(
    "--provider",
    type=click.Choice(["ollama", "openai", "google"]),
    help="LLM provider [default: from env or ollama]",
)
@click.option("--model", help="LLM model name")
@click.option("--temperature", default=0.0, type=float, help="Response temperature [default: 0]")
@click.option("--interactive", "-i", is_flag=True, help="Interactive Q&A mode")
@click.option("--enable-hyde/--no-hyde", default=True, help="Enable HyDE [default: enabled]")
@click.option(
    "--enable-hybrid/--no-hybrid", default=True, help="Enable hybrid retrieval [default: enabled]"
)
@click.option(
    "--grounded-only",
    is_flag=True,
    help="Answer only from the indexed documents; never use outside knowledge",
)
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
@click.option("--show-sources", is_flag=True, help="Show source documents")
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose/debug output")
@click.pass_context
def query(
    ctx,
    question,
    store_path,
    table_name,
    provider,
    model,
    temperature,
    interactive,
    enable_hyde,
    enable_hybrid,
    grounded_only,
    output_json,
    show_sources,
    verbose,
):
    """Query an existing vector store.

    Provide a QUESTION as an argument, or use --interactive for continuous Q&A.

    Examples:

    \b
      # Single query
      rag-agent query "What is RAG?" --store-path ./store

    \b
      # Interactive mode
      rag-agent query --store-path ./store --interactive

    \b
      # Interactive mode with verbose output
      rag-agent query --store-path ./store --interactive --verbose

    \b
      # Use OpenAI GPT-4
      rag-agent query "Explain agents" --store-path ./store --provider openai --model gpt-4o
    """
    # Use verbose from command option, or fall back to global context
    verbose = verbose or ctx.obj.get("verbose", False)

    if not question and not interactive:
        raise click.UsageError("Provide a question as an argument or use --interactive mode.")

    # Import here to avoid slow startup
    from .agent import RAGAgent
    from .llm_providers import LLMProvider, get_embeddings_from_config

    # Connect to existing vector store
    if verbose:
        click.echo(f"Connecting to vector store at {store_path}...")

    try:
        import lancedb
        from langchain_community.vectorstores import LanceDB
    except ImportError:
        raise click.ClickException(
            "LanceDB is required. Install with: pip install 'rag-agent[vectorstore]'"
        )

    try:
        db = lancedb.connect(store_path)
        db.open_table(table_name)  # Verify table exists
    except Exception as e:
        raise _handle_vector_store_error(e, store_path, table_name)

    # Create embeddings (must match what was used for indexing)
    embeddings = get_embeddings_from_config()

    # Create vectorstore retriever
    vectorstore = LanceDB(
        connection=db,
        table_name=table_name,
        embedding=embeddings,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 20})

    # Create agent
    llm_provider = LLMProvider(provider) if provider else None

    agent = RAGAgent(
        retriever=retriever,
        model_provider=llm_provider,
        model_name=model,
        temperature=temperature,
        enable_hyde=enable_hyde,
        enable_hybrid_retrieval=enable_hybrid,
        grounded_only=grounded_only,
        embeddings=embeddings,
    )

    if verbose:
        click.echo("Agent ready.")

    # Resolve store_path to absolute path for consistency with UI
    resolved_store_path = str(Path(store_path).resolve())

    if interactive:
        _run_interactive_mode(
            agent, resolved_store_path, table_name, output_json, show_sources, verbose
        )
    else:
        _run_single_query(agent, question, output_json, show_sources)


def _run_single_query(agent, question: str, output_json: bool, show_sources: bool):
    """Run a single query and display the result."""
    try:
        # Single query mode: no history, just the question
        answer, sources = _query_with_sources(agent, [HumanMessage(content=question)])

        if output_json:
            result = {"question": question, "answer": answer}
            if show_sources:
                result["sources"] = sources
            click.echo(json.dumps(result, indent=2))
        else:
            click.echo(f"\n{answer}\n")
            if show_sources:
                _display_sources(sources)

    except Exception as e:
        raise click.ClickException(f"Query failed: {e}")


def _emit_answer(
    question: str,
    answer: str,
    cited_sources: list[dict],
    output_json: bool,
    show_sources: bool,
) -> None:
    """Print an answer (and optionally its sources) as text or JSON."""
    if isinstance(answer, str) and not answer.strip():
        click.echo("Warning: AI response is empty (detected during print)", err=True)
        return
    if output_json:
        result_dict = {"question": question, "answer": answer}
        if show_sources:
            result_dict["sources"] = cited_sources
        click.echo(json.dumps(result_dict))
    else:
        click.echo(f"\nAnswer: {answer}")
        if show_sources:
            _display_sources(cited_sources)


def _echo_debug_history(messages: list) -> None:
    """Print the conversation history being sent to the agent (verbose mode)."""
    click.echo(
        f"\n[DEBUG] Conversation history before adding new question: {len(messages)} messages",
        err=True,
    )
    for i, msg in enumerate(messages):
        msg_type = type(msg).__name__
        msg_preview = msg.content[:50] if hasattr(msg, "content") else str(msg)[:50]
        click.echo(f"  [{i}] {msg_type}: {msg_preview}...", err=True)


def _echo_debug_result(result: dict) -> None:
    """Print a summary of the agent result and execution trace (verbose mode)."""
    click.echo(f"[DEBUG] Agent returned {len(result.get('messages', []))} messages", err=True)
    trace = result.get("__execution_trace__")
    if not trace:
        return
    click.echo(f"[DEBUG] Execution trace question: {trace.question}", err=True)
    for i, rc in enumerate(getattr(trace, "retrieval_calls", None) or []):
        click.echo(
            f"[DEBUG] Retrieval call {i}: query='{rc.query}', docs={rc.documents_retrieved}",
            err=True,
        )
        if rc.metadata:
            click.echo(f"[DEBUG]   Metadata: {rc.metadata}", err=True)


def _handle_agent_result(
    result: dict,
    history_len: int,
    user_msg: HumanMessage,
    store_path: str,
    table_name: str,
    question: str,
    output_json: bool,
    show_sources: bool,
    verbose: bool,
) -> None:
    """Validate the agent result, persist the turn to history and print the answer.

    Nothing is added to the conversation history unless a non-empty AI answer exists.

    Args:
        result: Result dictionary from ``agent.invoke``.
        history_len: Number of history messages sent before the new user message.
        user_msg: The user message for this turn.
        store_path: Vector store path (history key).
        table_name: Table name (history key).
        question: The raw question text.
        output_json: Emit JSON instead of text.
        show_sources: Include cited sources in the output.
        verbose: Emit debug details for empty/missing responses.
    """
    result_messages = result.get("messages", [])
    if not result_messages:
        click.echo("Warning: No messages returned from agent", err=True)
        return

    ai_msg = _conversation_manager.extract_new_ai_message(result_messages, history_len)
    empty_label = ""
    if ai_msg is None:
        # Fallback: accept the last message if it is an AI message
        last_msg = result_messages[-1]
        if not isinstance(last_msg, AIMessage):
            click.echo("Warning: No AI response generated", err=True)
            if verbose:
                click.echo(
                    f"Debug: Last message type: {type(last_msg).__name__}, "
                    f"Total messages: {len(result_messages)}",
                    err=True,
                )
                click.echo(
                    f"Debug: Message types in result: {[type(m).__name__ for m in result_messages]}",
                    err=True,
                )
            return
        ai_msg = last_msg
        empty_label = " (fallback)"

    is_valid, answer = _conversation_manager.validate_answer(ai_msg)
    if not is_valid or not answer:
        click.echo(f"Warning: AI response is empty{empty_label}", err=True)
        if verbose:
            click.echo(
                f"Debug: AIMessage content is empty. Message type: {type(ai_msg)}, "
                f"Result messages: {len(result_messages)}, Content: {answer!r}",
                err=True,
            )
        return

    _conversation_manager.add_message(store_path, table_name, user_msg)
    _conversation_manager.add_message(store_path, table_name, ai_msg)
    cited_sources = _extract_cited_sources_from_result(ai_msg, result_messages)
    _emit_answer(question, answer, cited_sources, output_json, show_sources)


def _run_interactive_mode(
    agent,
    store_path: str,
    table_name: str,
    output_json: bool,
    show_sources: bool,
    verbose: bool = False,
):
    """Run interactive Q&A mode with conversation history."""
    click.echo("Interactive mode. Type 'exit', 'quit', 'q', '/clear', or '/history' for commands.")
    click.echo("-" * 50)

    while True:
        try:
            question = click.prompt("\nQuestion", type=str).strip()

            # Handle special commands
            question_lower = question.lower()
            if question_lower in ["exit", "quit", "q"]:
                break
            elif question_lower in ["/clear", "clear"]:
                _conversation_manager.clear_history(store_path, table_name)
                click.echo("Conversation history cleared.")
                continue
            elif question_lower in ["/history", "history"]:
                _display_conversation_history(store_path, table_name)
                continue

            messages = _conversation_manager.get_history(store_path, table_name)
            if verbose:
                _echo_debug_history(messages)

            history_len = len(messages)
            user_msg = HumanMessage(content=question)
            messages.append(user_msg)

            if verbose:
                click.echo(f"[DEBUG] Added new question: {question}", err=True)
                click.echo(f"[DEBUG] Total messages being sent to agent: {len(messages)}", err=True)
                click.echo(
                    f"[DEBUG] Message types: {[type(m).__name__ for m in messages]}", err=True
                )

            try:
                result = agent.invoke(messages)
                if verbose:
                    _echo_debug_result(result)
                _handle_agent_result(
                    result,
                    history_len,
                    user_msg,
                    store_path,
                    table_name,
                    question,
                    output_json,
                    show_sources,
                    verbose,
                )
            except Exception as e:
                # Don't add the user message to history on error
                click.echo(f"Error: {e}", err=True)

            click.echo("-" * 50)

        except (KeyboardInterrupt, EOFError):
            break
        except Exception as e:
            click.echo(f"Error: {e}", err=True)

    click.echo("\nGoodbye!")


def _extract_cited_sources_from_result(ai_msg: AIMessage, all_messages: list) -> list[dict]:
    """Extract cited sources for an AI message from agent result.

    Args:
        ai_msg: The AI message to extract sources for.
        all_messages: All messages from the agent invocation (for source extraction).

    Returns:
        List of cited source dicts.
    """
    # Extract sources from ToolMessages
    all_sources = _extract_sources_from_messages(all_messages)

    if not all_sources:
        return []

    # Get cited source numbers from the answer
    answer = content_to_text(ai_msg.content) if hasattr(ai_msg, "content") else str(ai_msg)
    cited_numbers = _extract_cited_numbers(answer)

    if not cited_numbers:
        return []

    # Filter to only cited sources and deduplicate
    seen_numbers = set()
    cited_sources = []
    for src in all_sources:
        if src["number"] in cited_numbers and src["number"] not in seen_numbers:
            cited_sources.append(src)
            seen_numbers.add(src["number"])

    # Sort by source number
    cited_sources.sort(key=lambda x: x["number"])

    return cited_sources


@cli.command()
@click.argument("store_path", type=click.Path(exists=True))
@click.option("--table-name", default="documents", help="Table name [default: documents]")
@click.option("--show-sources", is_flag=True, help="Show list of indexed sources")
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
def info(store_path, table_name, show_sources, output_json):
    """Show information about a vector store.

    Examples:

    \b
      # Basic info
      rag-agent info ./my_store

    \b
      # Show all indexed sources
      rag-agent info ./my_store --show-sources

    \b
      # JSON output
      rag-agent info ./my_store --json
    """
    try:
        import lancedb
    except ImportError:
        raise click.ClickException(
            "LanceDB is required. Install with: pip install 'rag-agent[vectorstore]'"
        )

    try:
        db = lancedb.connect(store_path)
        table = db.open_table(table_name)
    except Exception as e:
        raise _handle_vector_store_error(e, store_path, table_name)

    # Get basic info
    row_count = table.count_rows()

    # Get sample to extract metadata
    sample_size = min(100, row_count)
    if sample_size > 0:
        sample = table.head(sample_size).to_pandas()
        sources = extract_source_paths(sample)
    else:
        sources = set()

    info_data = {
        "store_path": str(Path(store_path).absolute()),
        "table_name": table_name,
        "store_type": "lancedb",
        "chunk_count": row_count,
        "source_count": len(sources),
    }

    if show_sources:
        info_data["sources"] = sorted(sources)

    if output_json:
        click.echo(json.dumps(info_data, indent=2))
    else:
        click.echo(f"Store Path:   {info_data['store_path']}")
        click.echo(f"Table Name:   {info_data['table_name']}")
        click.echo(f"Store Type:   {info_data['store_type']}")
        click.echo(f"Chunks:       {info_data['chunk_count']}")
        click.echo(f"Sources:      {info_data['source_count']}")

        if show_sources and sources:
            click.echo("\nIndexed Sources:")
            for source in sorted(sources):
                click.echo(f"  - {source}")


@cli.command()
@click.option(
    "--store-path",
    required=True,
    type=click.Path(exists=True),
    help="Path to vector store (required)",
)
@click.option("--table-name", default="documents", help="Table name [default: documents]")
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
@click.option("--verbose", "-v", is_flag=True, help="Show detailed verification steps")
def verify(store_path, table_name, output_json, verbose):
    """Verify the integrity of a vector store.

    Performs comprehensive integrity checks including:
    - Store connectivity
    - Table accessibility
    - Schema validation
    - Data readability
    - Vector integrity

    Examples:

    \b
      # Basic verification
      rag-agent verify --store-path ./my_store

    \b
      # Verbose output with detailed checks
      rag-agent verify --store-path ./my_store --verbose

    \b
      # JSON output
      rag-agent verify --store-path ./my_store --json
    """
    try:
        import lancedb
        from langchain_community.vectorstores import LanceDB
    except ImportError:
        raise click.ClickException(
            "LanceDB is required. Install with: pip install 'rag-agent[vectorstore]'"
        )

    verification_results = {
        "store_path": str(Path(store_path).absolute()),
        "table_name": table_name,
        "status": "unknown",
        "checks": {},
        "errors": [],
        "warnings": [],
    }

    # Check 1: Connect to database
    if verbose:
        click.echo("Checking database connection...")
    try:
        db = lancedb.connect(store_path)
        verification_results["checks"]["connection"] = {
            "status": "pass",
            "message": "Connected successfully",
        }
        if verbose:
            click.echo("  ✓ Database connection successful")
    except Exception as e:
        error_msg = str(e)
        verification_results["checks"]["connection"] = {"status": "fail", "message": error_msg}
        verification_results["errors"].append(f"Connection failed: {error_msg}")
        if verbose:
            click.echo(f"  ✗ Database connection failed: {error_msg}")
        raise _handle_vector_store_error(e, store_path, table_name)

    # Check 2: Open table
    if verbose:
        click.echo("Opening table...")
    try:
        table = db.open_table(table_name)
        verification_results["checks"]["table_access"] = {
            "status": "pass",
            "message": "Table opened successfully",
        }
        if verbose:
            click.echo("  ✓ Table opened successfully")
    except Exception as e:
        error_msg = str(e)
        verification_results["checks"]["table_access"] = {"status": "fail", "message": error_msg}
        verification_results["errors"].append(f"Table access failed: {error_msg}")
        if verbose:
            click.echo(f"  ✗ Table access failed: {error_msg}")
        raise _handle_vector_store_error(e, store_path, table_name)

    # Check 3: Count rows
    if verbose:
        click.echo("Counting rows...")
    try:
        row_count = table.count_rows()
        verification_results["checks"]["row_count"] = {
            "status": "pass",
            "message": f"Found {row_count} rows",
            "value": row_count,
        }
        if verbose:
            click.echo(f"  ✓ Found {row_count} rows")

        if row_count == 0:
            verification_results["warnings"].append("Table is empty (no documents indexed)")
            if verbose:
                click.echo("  ⚠ Warning: Table is empty")
    except Exception as e:
        error_msg = str(e)
        verification_results["checks"]["row_count"] = {"status": "fail", "message": error_msg}
        verification_results["errors"].append(f"Row count failed: {error_msg}")
        if verbose:
            click.echo(f"  ✗ Row count failed: {error_msg}")

    # Check 4: Schema validation
    if verbose:
        click.echo("Validating schema...")
    try:
        # Get schema
        schema = table.schema
        expected_fields = ["vector", "text", "id"]
        found_fields = [field.name for field in schema]

        missing_fields = [field for field in expected_fields if field not in found_fields]
        if missing_fields:
            verification_results["warnings"].append(f"Missing expected fields: {missing_fields}")
            if verbose:
                click.echo(f"  ⚠ Warning: Missing fields: {missing_fields}")
        else:
            if verbose:
                click.echo("  ✓ Schema validation passed")

        verification_results["checks"]["schema"] = {
            "status": "pass",
            "message": f"Schema has {len(found_fields)} fields",
            "fields": found_fields,
            "missing_fields": missing_fields,
        }
    except Exception as e:
        error_msg = str(e)
        verification_results["checks"]["schema"] = {"status": "fail", "message": error_msg}
        verification_results["errors"].append(f"Schema validation failed: {error_msg}")
        if verbose:
            click.echo(f"  ✗ Schema validation failed: {error_msg}")

    # Check 5: Data readability (sample read)
    if verbose:
        click.echo("Testing data readability...")
    try:
        sample_size = min(10, row_count) if row_count > 0 else 0
        if sample_size > 0:
            _ = table.head(sample_size).to_pandas()
            verification_results["checks"]["data_readability"] = {
                "status": "pass",
                "message": f"Successfully read {sample_size} sample rows",
            }
            if verbose:
                click.echo(f"  ✓ Successfully read {sample_size} sample rows")
        else:
            verification_results["checks"]["data_readability"] = {
                "status": "skip",
                "message": "Skipped (table is empty)",
            }
            if verbose:
                click.echo("  ⊘ Skipped (table is empty)")
    except Exception as e:
        error_msg = str(e)
        verification_results["checks"]["data_readability"] = {
            "status": "fail",
            "message": error_msg,
        }
        verification_results["errors"].append(f"Data read failed: {error_msg}")
        if verbose:
            click.echo(f"  ✗ Data read failed: {error_msg}")

    # Check 6: Vector store integration test
    if verbose:
        click.echo("Testing vector store integration...")
    try:
        from .llm_providers import get_embeddings_from_config

        embeddings = get_embeddings_from_config()
        vectorstore = LanceDB(
            connection=db,
            table_name=table_name,
            embedding=embeddings,
        )

        # Try a simple similarity search if we have data
        if row_count > 0:
            test_query = "test"
            try:
                results = vectorstore.similarity_search(test_query, k=min(3, row_count))
                verification_results["checks"]["vector_search"] = {
                    "status": "pass",
                    "message": f"Successfully performed similarity search (returned {len(results)} results)",
                }
                if verbose:
                    click.echo(f"  ✓ Vector search test passed ({len(results)} results)")
            except Exception as e:
                error_msg = str(e)
                verification_results["checks"]["vector_search"] = {
                    "status": "fail",
                    "message": error_msg,
                }
                verification_results["errors"].append(f"Vector search failed: {error_msg}")
                if verbose:
                    click.echo(f"  ✗ Vector search failed: {error_msg}")
        else:
            verification_results["checks"]["vector_search"] = {
                "status": "skip",
                "message": "Skipped (table is empty)",
            }
            if verbose:
                click.echo("  ⊘ Skipped (table is empty)")
    except Exception as e:
        error_msg = str(e)
        verification_results["checks"]["vector_search"] = {"status": "fail", "message": error_msg}
        verification_results["warnings"].append(
            f"Vector store integration test failed: {error_msg}"
        )
        if verbose:
            click.echo(f"  ⚠ Warning: Vector store integration test failed: {error_msg}")

    # Determine overall status
    if verification_results["errors"]:
        verification_results["status"] = "failed"
    elif verification_results["warnings"]:
        verification_results["status"] = "warning"
    else:
        verification_results["status"] = "healthy"

    # Output results
    if output_json:
        click.echo(json.dumps(verification_results, indent=2))
    else:
        # Print summary
        status_icons = {
            "healthy": "✓",
            "warning": "⚠",
            "failed": "✗",
            "unknown": "?",
        }
        icon = status_icons.get(verification_results["status"], "?")

        click.echo(f"\n{icon} Store Verification: {verification_results['status'].upper()}")
        click.echo(f"Store Path: {verification_results['store_path']}")
        click.echo(f"Table Name: {verification_results['table_name']}")
        click.echo()

        # Print check results
        click.echo("Check Results:")
        for check_name, check_result in verification_results["checks"].items():
            check_status = check_result.get("status", "unknown")
            check_msg = check_result.get("message", "")
            status_icon = "✓" if check_status == "pass" else "✗" if check_status == "fail" else "⊘"
            click.echo(f"  {status_icon} {check_name.replace('_', ' ').title()}: {check_msg}")

        # Print warnings
        if verification_results["warnings"]:
            click.echo("\nWarnings:")
            for warning in verification_results["warnings"]:
                click.echo(f"  ⚠ {warning}")

        # Print errors
        if verification_results["errors"]:
            click.echo("\nErrors:")
            for error in verification_results["errors"]:
                click.echo(f"  ✗ {error}")

        click.echo()

        # Final recommendation
        if verification_results["status"] == "failed":
            click.echo("Recommendation: Store appears corrupted. Consider re-indexing:")
            click.echo(f"  rag-agent index <sources> --store-path {store_path}")
        elif verification_results["status"] == "warning":
            click.echo("Recommendation: Store is functional but has warnings. Review above.")
        else:
            click.echo("Recommendation: Store is healthy and ready to use.")


def main():
    """Entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
