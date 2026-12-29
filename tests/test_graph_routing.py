"""Routing and retriever-tool tests for graph.py.

Node factories are replaced with tiny fakes so the compiled LangGraph is executed for real
(routers, ToolNode, edges) without any LLM or network calls.
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from rag_agent.graph import EvidenceChunk, build_rag_graph, create_retriever_tool
from rag_agent.retrieval_filters import MetadataFilter


def _make_tool(docs=None, **kwargs):
    retriever = MagicMock()
    retriever.invoke.return_value = docs if docs is not None else []
    return create_retriever_tool(retriever, **kwargs), retriever


def _run_graph(
    first_reply: AIMessage,
    *,
    decomposition: bool = False,
    plan: dict | None = None,
    gap: dict | None = None,
):
    """Run the compiled graph with fake nodes and return the list of visited node names."""
    visited: list[str] = []

    def fake(name, result=None):
        def _node(state):
            visited.append(name)
            return result or {}

        return _node

    def query_node(state):
        visited.append("generate_query_or_respond")
        # Second visit (after rewrite) answers directly so the graph terminates.
        if visited.count("generate_query_or_respond") > 1:
            return {"messages": [AIMessage(content="done")]}
        return {"messages": [first_reply]}

    tool, _ = _make_tool([Document(page_content="x", metadata={})])
    p = "rag_agent.graph."
    with (
        patch(p + "create_generate_query_or_respond_node", return_value=query_node),
        patch(p + "create_rewrite_question_node", return_value=fake("rewrite_question")),
        patch(p + "create_generate_answer_node", return_value=fake("generate_answer")),
        patch(p + "create_synthesis_node", return_value=fake("synthesis")),
        patch(p + "create_subquery_map_node", return_value=fake("subquery_map")),
        patch(p + "create_planner_node", return_value=fake("planner", {"__query_plan__": plan})),
        patch(
            p + "create_evidence_gap_analysis_node",
            return_value=fake("evidence_gap_analysis", {"__evidence_gap_analysis__": gap}),
        ),
    ):
        graph = build_rag_graph(
            tool,
            model=MagicMock(),
            enable_hyde=False,
            enable_query_decomposition=decomposition,
        )
        graph.invoke({"messages": [HumanMessage(content="q")]})
    return visited


TOOL_CALL = AIMessage(
    content="", tool_calls=[{"name": "retrieve", "args": {"query": "q"}, "id": "1"}]
)


@pytest.mark.unit
class TestGraphRouting:
    def test_direct_response_ends_without_retrieval(self):
        assert _run_graph(AIMessage(content="hi")) == ["generate_query_or_respond"]

    def test_empty_response_routes_to_generate_answer(self):
        visited = _run_graph(AIMessage(content="  "))
        assert visited == ["generate_query_or_respond", "generate_answer"]

    def test_empty_response_routes_to_synthesis_with_decomposition(self):
        visited = _run_graph(
            AIMessage(content=""), decomposition=True, plan={"needs_decomposition": False}
        )
        assert visited == ["planner", "generate_query_or_respond", "synthesis"]

    def test_tool_call_with_sufficient_evidence_generates_answer(self):
        visited = _run_graph(TOOL_CALL, gap={"should_generate": True})
        assert visited == ["generate_query_or_respond", "evidence_gap_analysis", "generate_answer"]

    def test_insufficient_evidence_rewrites_and_loops(self):
        visited = _run_graph(TOOL_CALL, gap={"should_generate": False})
        assert visited == [
            "generate_query_or_respond",
            "evidence_gap_analysis",
            "rewrite_question",
            "generate_query_or_respond",
        ]

    def test_decomposition_uses_synthesis_after_gap_analysis(self):
        visited = _run_graph(
            TOOL_CALL,
            decomposition=True,
            plan={"needs_decomposition": False},
            gap={"should_generate": True},
        )
        assert visited[-1] == "synthesis"
        assert "generate_answer" not in visited

    def test_planner_routes_to_subquery_map_when_decomposing(self):
        visited = _run_graph(
            AIMessage(content="unused"), decomposition=True, plan={"needs_decomposition": True}
        )
        assert visited == ["planner", "subquery_map", "synthesis"]


@pytest.mark.unit
class TestRetrieverToolFormatting:
    def test_citation_header_with_page_range(self):
        doc = Document(
            page_content="body",
            metadata={"chunk_id": "c1", "source_path": "a.pdf", "page_start": 2, "page_end": 4},
        )
        tool, _ = _make_tool([doc])
        out = tool.invoke("q")
        assert "Source 1 [chunk_id: c1] [source: a.pdf] [page: 2-4]" in out
        assert out.endswith("body")

    def test_single_page_and_source_url_fallback(self):
        doc = Document(page_content="b", metadata={"source_url": "http://x", "page": 7})
        out = _make_tool([doc])[0].invoke("q")
        assert "[source: http://x]" in out and "[page: 7]" in out and "7-" not in out

    def test_default_chunk_id_and_unknown_source(self):
        out = _make_tool([Document(page_content="b", metadata={})])[0].invoke("q")
        assert "[chunk_id: chunk_1]" in out and "[source:" not in out

    def test_documents_separated(self):
        docs = [Document(page_content=f"d{i}", metadata={}) for i in range(2)]
        out = _make_tool(docs)[0].invoke("q")
        assert "\n\n---\n\n" in out and "Source 2" in out

    def test_max_per_source_caps_results(self):
        docs = [Document(page_content=f"d{i}", metadata={"source_path": "same"}) for i in range(5)]
        out = _make_tool(docs, max_per_source=2)[0].invoke("q")
        assert "Source 2" in out and "Source 3" not in out

    def test_metadata_filter_applied(self):
        docs = [
            Document(page_content="keep", metadata={"source_path": "good.txt"}),
            Document(page_content="drop", metadata={"source_path": "bad.txt"}),
        ]
        with patch("rag_agent.retrieval_filters.apply_metadata_filter", return_value=docs[:1]):
            out = _make_tool(docs, metadata_filter=MetadataFilter())[0].invoke("q")
        assert "keep" in out and "drop" not in out


@pytest.mark.unit
class TestRetrieverToolMMR:
    DOCS = [Document(page_content="a", metadata={}), Document(page_content="b", metadata={})]

    def test_mmr_uses_embed_query(self):
        emb = MagicMock()
        emb.embed_query.return_value = [0.1]
        with patch("rag_agent.retrieval_filters.apply_mmr", return_value=self.DOCS[:1]) as mmr:
            out = _make_tool(self.DOCS, enable_mmr=True, embeddings=emb, mmr_lambda=0.3)[0].invoke(
                "q"
            )
        emb.embed_query.assert_called_once_with("q")
        assert mmr.call_args.kwargs["lambda_param"] == 0.3
        assert "Source 2" not in out

    def test_mmr_falls_back_to_embed_documents(self):
        emb = MagicMock(spec=["embed_documents"])
        emb.embed_documents.return_value = [[0.2]]
        with patch("rag_agent.retrieval_filters.apply_mmr", return_value=self.DOCS) as mmr:
            _make_tool(self.DOCS, enable_mmr=True, embeddings=emb)[0].invoke("q")
        emb.embed_documents.assert_called_once_with(["q"])
        assert mmr.call_args.args[2] == [0.2]

    def test_mmr_failure_returns_unfiltered_docs(self):
        emb = MagicMock()
        emb.embed_query.side_effect = ValueError("boom")
        out = _make_tool(self.DOCS, enable_mmr=True, embeddings=emb)[0].invoke("q")
        assert "Source 2" in out

    def test_mmr_skipped_without_embeddings(self):
        with patch("rag_agent.retrieval_filters.apply_mmr") as mmr:
            _make_tool(self.DOCS, enable_mmr=True)[0].invoke("q")
        mmr.assert_not_called()


@pytest.mark.unit
class TestEvidenceChunk:
    def test_roundtrip(self):
        chunk = EvidenceChunk(evidence_id="e", source_id="s", chunk_id="c", uri="u", page_start=1)
        assert EvidenceChunk.from_dict(chunk.to_dict()) == chunk
