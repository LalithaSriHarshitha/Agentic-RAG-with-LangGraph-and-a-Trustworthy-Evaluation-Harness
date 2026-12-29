"""HyDE (Hypothetical Document Embeddings) integration.

Adapted from rag3/smart_hyde_router.py and rag.py to work with
LangChain interfaces and the agentic RAG evaluation framework.

Original source: rag3 project
Modifications:
- Adapted to work with LangChain language models
- Added caching support
- Integrated with instrumentation system
- Made compatible with agentic RAG workflow
"""

import logging
import re

from langchain_core.language_models import BaseLanguageModel

from ..message_utils import content_to_text

logger = logging.getLogger(__name__)


# Adapted from rag3/rag.py
def make_hyde_prompt(question: str) -> str:
    """Create optimized HyDE prompt for generating synthetic passages.

    Adapted from rag3/rag.py:make_hyde_prompt()

    Args:
        question: The user's question.

    Returns:
        Formatted prompt for generating hypothetical document.
    """
    return (
        "Write a clear, informative paragraph (100–150 words) that directly answers the user's question. "
        "Focus on the most important facts and key concepts. Use precise language.\n\n"
        f"Question: {question}\n\nAnswer:"
    )


class SmartHyDERouter:
    """Simple router to determine if HyDE should be used for a query.

    This is a simplified heuristic-based router. For production use, consider
    using a learned model or more sophisticated approach based on your specific
    use case and evaluation data.

    Note: This router is optional. If None is passed, HyDE will be used for
    all queries when enabled.
    """

    def __init__(self):
        """Initialize the router with simple heuristics."""
        # Simple patterns: factual queries (who, when, where) typically don't benefit
        # from HyDE, while reasoning queries (why, how, explain) may benefit
        self.factual_patterns = [
            r"\b(who|whose|which person|which organization)\b",
            r"\b(when|what year|what date)\b",
            r"\b(where|which location|which place)\b",
        ]
        self.reasoning_patterns = [
            r"\b(why|how does|explain|what causes)\b",
            r"\b(compare|contrast|analyze|evaluate)\b",
        ]

    def should_use_hyde(self, query: str) -> tuple[bool, str, dict]:
        """Determine if HyDE should be used for this query.

        Uses simple heuristics: factual queries (who/when/where) typically
        don't benefit from HyDE, while reasoning queries (why/how/explain)
        may benefit.

        Args:
            query: The user's question.

        Returns:
            Tuple of (use_hyde, query_type, metadata).
        """
        query_lower = query.lower()

        # Check for factual queries - typically don't benefit from HyDE
        for pattern in self.factual_patterns:
            if re.search(pattern, query_lower, re.IGNORECASE):
                return (
                    False,
                    "factual",
                    {"reason": "factual query pattern detected", "pattern_matched": pattern},
                )

        # Check for reasoning queries - may benefit from HyDE
        for pattern in self.reasoning_patterns:
            if re.search(pattern, query_lower, re.IGNORECASE):
                return (
                    True,
                    "reasoning",
                    {"reason": "reasoning query pattern detected", "pattern_matched": pattern},
                )

        # Default: use HyDE for other queries (neutral)
        return True, "other", {"reason": "no specific pattern matched, defaulting to use HyDE"}


class HyDEExpander:
    """HyDE query expansion using hypothetical document generation.

    Adapted from rag3/rag.py:hyde_expansion_node()

    Generates a hypothetical document that answers the query, then uses
    that document's embedding for retrieval instead of the original query.
    """

    def __init__(
        self,
        llm: BaseLanguageModel | None = None,
        temperature: float = 0.1,
        max_tokens: int = 120,
        enable_caching: bool = True,
    ):
        """Initialize HyDE expander.

        Args:
            llm: Optional language model instance. If None, creates default.
            temperature: Temperature for LLM generation (default 0.1 for consistency).
            max_tokens: Maximum tokens for expansion (default 120, optimized for speed).
            enable_caching: Enable caching of expansions (default True).
        """
        if llm is None:
            from rag_agent.llm_providers import get_llm_from_config

            self.llm = get_llm_from_config(temperature=temperature, max_tokens=max_tokens)
        else:
            self.llm = llm
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_caching = enable_caching
        self._cache: dict[str, str] = {}

    def expand(self, query: str, force: bool = False) -> str:
        """Generate HyDE expansion for a query.

        Args:
            query: The original query.
            force: Force regeneration even if cached.

        Returns:
            Generated hypothetical document passage.
        """
        # Check cache
        if self.enable_caching and not force:
            if query in self._cache:
                return self._cache[query]

        try:
            # Generate hypothetical document
            hyde_prompt = make_hyde_prompt(query)
            response = self.llm.invoke(hyde_prompt)
            hyde_passage = content_to_text(response.content)

            # Cache result
            if self.enable_caching:
                self._cache[query] = hyde_passage

            return hyde_passage
        except Exception as e:
            # Fallback to original query on error
            logger.warning("HyDE expansion failed (%s), using original query", e)
            return query

    def clear_cache(self):
        """Clear the expansion cache."""
        self._cache.clear()

    def get_cache_size(self) -> int:
        """Get the number of cached expansions."""
        return len(self._cache)


# Convenience function for creating HyDE expander with smart routing
def create_hyde_expander(
    llm: BaseLanguageModel | None = None,
    temperature: float = 0.1,
    max_tokens: int = 120,
    enable_caching: bool = True,
    use_smart_routing: bool = True,
) -> tuple[HyDEExpander, SmartHyDERouter | None]:
    """Create HyDE expander with optional smart routing.

    Args:
        llm: Optional language model instance.
        temperature: Temperature for LLM generation.
        max_tokens: Maximum tokens for expansion.
        enable_caching: Enable caching of expansions.
        use_smart_routing: Enable smart routing to decide when to use HyDE.

    Returns:
        Tuple of (HyDEExpander, Optional[SmartHyDERouter]).
    """
    expander = HyDEExpander(
        llm=llm,
        temperature=temperature,
        max_tokens=max_tokens,
        enable_caching=enable_caching,
    )

    router = SmartHyDERouter() if use_smart_routing else None

    return expander, router
