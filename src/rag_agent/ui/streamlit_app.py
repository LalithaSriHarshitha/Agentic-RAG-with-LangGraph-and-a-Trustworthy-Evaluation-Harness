"""Main Streamlit application for the RAG agent UI."""

import logging
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag_agent.llm_providers import LLMProvider
from rag_agent.store_utils import list_table_names
from rag_agent.ui.chat_interface import render_chat_interface
from rag_agent.ui.data_ingestion import render_data_ingestion_ui
from rag_agent.ui.index_manager import get_index_info

logger = logging.getLogger(__name__)

# Load environment variables from .env file in repo directory
# This matches the CLI behavior
repo_root = Path(__file__).parent.parent.parent.parent
env_file = repo_root / ".env"
if env_file.exists():
    load_dotenv(env_file)
else:
    # Also try loading from current directory as fallback
    load_dotenv()

# Page configuration
st.set_page_config(
    page_title="RAG Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


def initialize_session_state() -> None:
    """Initialize session state with default values from environment or defaults."""
    # Read from environment variables (already loaded by dotenv)
    llm_provider = os.getenv("LLM_PROVIDER", LLMProvider.OLLAMA.value)
    llm_model = os.getenv("LLM_MODEL")
    llm_temperature = 0.0
    if "LLM_TEMPERATURE" in os.environ:
        try:
            llm_temperature = float(os.environ["LLM_TEMPERATURE"])
        except ValueError:
            llm_temperature = 0.0

    # Default to None so it can fall back to model_provider (matching create_rag_agent behavior)
    embeddings_provider = os.getenv("EMBEDDINGS_PROVIDER")  # None if not set
    embeddings_model = os.getenv("EMBEDDINGS_MODEL")  # None if not set

    defaults = {
        "current_index_path": None,
        "current_index_table": "documents",
        "conversation_history": {},
        "message_sources": {},
        "agent_instance": {},
        "index_stats": {},
        "base_path": "./",
        "agent_model_provider": llm_provider,
        "agent_model_name": llm_model,
        "agent_temperature": llm_temperature,
        "agent_enable_hyde": True,
        "agent_enable_hybrid": True,
        "agent_grounded_only": False,
        "agent_retriever_k": 20,
        "agent_embeddings_provider": embeddings_provider,
        "agent_embeddings_model": embeddings_model,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_sidebar() -> None:
    """Render the sidebar with index selection and settings."""
    with st.sidebar:
        st.title("🤖 RAG Agent")

        # Index selection section
        st.header("Index Management")

        # Single path input - accepts index path directly
        default_path = st.session_state.get("current_index_path", "./indexes/my_index")
        index_path_input = st.text_input(
            "Index Path",
            value=default_path,
            placeholder="./indexes/my_index",
            help="Enter the path to your index directory",
        )

        # Process the entered path
        if index_path_input and index_path_input.strip():
            input_path = Path(index_path_input.strip())
            resolved_path = str(input_path.resolve())

            # Create directory if it doesn't exist
            if not input_path.exists():
                try:
                    input_path.mkdir(parents=True, exist_ok=True)
                except Exception as e:
                    st.warning(f"Could not create directory: {e}")

            # Determine table name and check if index has documents
            table_name = "documents"
            has_documents = False

            if input_path.exists() and input_path.is_dir():
                # Check if it's a LanceDB store
                try:
                    import lancedb

                    db = lancedb.connect(str(input_path))
                    table_names = list_table_names(db)
                    if table_names:
                        table_name = table_names[0]
                        has_documents = True
                except Exception:
                    # Not a LanceDB store yet, or error connecting
                    # This is fine - the table will be created when documents are added
                    pass

            # Update session state if this is a different index
            if (
                st.session_state.current_index_path != resolved_path
                or st.session_state.current_index_table != table_name
            ):
                # Initialize conversation history when switching indexes
                history_key = f"{resolved_path}:{table_name}"
                if history_key not in st.session_state.conversation_history:
                    st.session_state.conversation_history[history_key] = []

                # Initialize message sources for this index
                message_sources_key = f"{history_key}_sources"
                if message_sources_key not in st.session_state.message_sources:
                    st.session_state.message_sources[message_sources_key] = {}

                st.session_state.current_index_path = resolved_path
                st.session_state.current_index_table = table_name

                # Load index stats if it has documents
                if has_documents:
                    try:
                        st.session_state.index_stats[resolved_path] = get_index_info(
                            resolved_path, table_name
                        )
                    except Exception as e:
                        logger.error("Error loading index info: %s", e)
                        st.error(f"Error loading index: {e}")

                # Force UI update by rerunning
                st.rerun()

        # Show current index info
        if st.session_state.current_index_path:
            current_path = Path(st.session_state.current_index_path)
            current_table = st.session_state.get("current_index_table", "documents")

            # Check if index has documents
            try:
                import lancedb

                db = lancedb.connect(str(current_path))
                table_names = list_table_names(db)
                has_docs = current_table in table_names
            except Exception:
                has_docs = False

            if not has_docs:
                st.info(
                    f"Index: {current_path.name}/{current_table} (no documents yet - add documents to enable chat)"
                )
            else:
                # Show index stats if available
                current_path_str = str(current_path)
                if current_path_str in st.session_state.get("index_stats", {}):
                    stats = st.session_state.index_stats[current_path_str]
                    st.metric("Chunks", stats.get("chunk_count", 0))
                    st.metric("Sources", stats.get("source_count", 0))

        # Display index statistics (SHOULD HAVE)
        if st.session_state.current_index_path:
            st.divider()
            st.subheader("Index Statistics")
            store_path = st.session_state.current_index_path
            table_name = st.session_state.current_index_table

            if store_path in st.session_state.index_stats:
                stats = st.session_state.index_stats[store_path]
                st.metric("Chunks", stats.get("chunk_count", 0))
                st.metric("Sources", stats.get("source_count", 0))
                st.caption(f"Store: {stats.get('store_type', 'unknown')}")
                st.caption(f"Path: {Path(stats.get('store_path', '')).name}")

        # Settings section
        st.divider()
        st.subheader("Agent Settings")
        with st.expander("Model Configuration"):
            provider_options = ["openai", "ollama", "google"]

            # Ensure session state is initialized from env vars if not set or invalid
            if (
                "agent_model_provider" not in st.session_state
                or st.session_state.agent_model_provider is None
                or st.session_state.agent_model_provider not in provider_options
            ):
                env_provider = os.getenv("LLM_PROVIDER", LLMProvider.OLLAMA.value)
                # Ensure env value is valid, fallback to first option if not
                if env_provider in provider_options:
                    st.session_state.agent_model_provider = env_provider
                else:
                    st.session_state.agent_model_provider = provider_options[0]

            # Use key parameter to bind directly to session state
            # Streamlit will use the session state value if it's in options, otherwise use index
            st.selectbox(
                "Model Provider",
                provider_options,
                index=0,  # Fallback index (used only if key value is invalid)
                key="agent_model_provider",
                help="LLM provider to use (from LLM_PROVIDER env var if not set)",
            )

            st.text_input(
                "Model Name",
                value=st.session_state.get("agent_model_name") or "",
                key="agent_model_name",
                help="Leave empty for default model (from LLM_MODEL env var if not set)",
            )
            # Convert empty string to None for consistency
            if st.session_state.agent_model_name == "":
                st.session_state.agent_model_name = None

            st.slider(
                "Temperature",
                min_value=0.0,
                max_value=2.0,
                value=st.session_state.get("agent_temperature", 0.0),
                key="agent_temperature",
                step=0.1,
                help="Temperature for model responses (from LLM_TEMPERATURE env var if not set)",
            )

        with st.expander("Retrieval Settings"):
            enable_hyde = st.checkbox(
                "Enable HyDE",
                value=st.session_state.get("agent_enable_hyde", True),
            )
            st.session_state.agent_enable_hyde = enable_hyde

            enable_hybrid = st.checkbox(
                "Enable Hybrid Retrieval",
                value=st.session_state.get("agent_enable_hybrid", True),
            )
            st.session_state.agent_enable_hybrid = enable_hybrid

            grounded_only = st.checkbox(
                "Answer only from my documents",
                value=st.session_state.get("agent_grounded_only", False),
                help="Never use outside knowledge; say so when the documents lack the answer.",
            )
            st.session_state.agent_grounded_only = grounded_only

            retriever_k = st.number_input(
                "Retriever Top K",
                min_value=1,
                max_value=100,
                value=st.session_state.get("agent_retriever_k", 20),
            )
            st.session_state.agent_retriever_k = retriever_k


def render_index_management_page() -> None:
    """Render the index management page."""
    st.header("Index Management")

    if st.session_state.current_index_path:
        store_path = st.session_state.current_index_path
        table_name = st.session_state.current_index_table

        # Display current index info
        st.subheader("Current Index")
        try:
            info = get_index_info(store_path, table_name)
            st.json(info)

            # Show sources if available
            if info.get("sources"):
                with st.expander("Indexed Sources"):
                    for source in info["sources"][:50]:  # Limit to first 50
                        st.text(source)
                    if len(info["sources"]) > 50:
                        st.caption(f"... and {len(info['sources']) - 50} more sources")
        except Exception as e:
            st.error(f"Error loading index information: {e}")
    else:
        st.info("No index selected. Please select or create an index from the sidebar.")


def main() -> None:
    """Main application entry point."""
    initialize_session_state()

    # Render sidebar
    render_sidebar()

    # Main content area
    page = st.selectbox(
        "Page",
        ["Chat", "Add Documents", "Index Info"],
        key="page_selector",
    )

    if page == "Chat":
        render_chat_interface()
    elif page == "Add Documents":
        render_data_ingestion_ui()
    elif page == "Index Info":
        render_index_management_page()


if __name__ == "__main__":
    main()
