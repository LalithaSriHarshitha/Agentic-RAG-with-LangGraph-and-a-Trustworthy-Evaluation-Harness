"""Helpers for normalizing LLM message content across providers."""

from typing import Any


def content_to_text(content: Any) -> str:
    """Flatten LangChain message content into a plain string.

    Some providers (e.g., Google Gemini) return ``content`` as a list of content blocks
    (strings or dicts such as ``{"type": "text", "text": "..."}``) rather than a string.

    Args:
        content: A message ``content`` value (str, list of blocks, or None).

    Returns:
        The concatenated text of all text blocks; non-text blocks are ignored.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)
