"""Tests for RAGAgent retriever construction and invoke/ainvoke config handling."""

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from rag_agent.agent import RAGAgent

HYBRID = "rag_agent.retrieval.hybrid_retriever.create_hybrid_retriever"
RERANKER = "rag_agent.retrieval.reranker.CrossEncoderReranker"
KG_MOD = "rag_agent.retrieval.domain_agnostic_kg"


def _build(**overrides):
    kwargs = dict(
        documents=[Document(page_content="x")],
        embeddings=MagicMock(),
        chunk_size=100,
        chunk_overlap=10,
        vectorstore_type="in_memory",
        vectorstore_path=None,
        table_name="documents",
        mode="overwrite",
        reuse_existing=False,
        enable_hybrid_retrieval=True,
        hybrid_weights=None,
        hybrid_top_k=20,
        enable_reranking=True,
        rerank_model="m",
        rerank_top_k=None,
        enable_knowledge_graph=False,
        retriever_k=5,
    )
    kwargs.update(overrides)
    return RAGAgent._create_retriever_from_documents(**kwargs)


@pytest.fixture
def stores():
    with (
        patch("rag_agent.agent.split_documents", return_value=[Document(page_content="x")]),
        patch("rag_agent.agent.create_vector_store") as create_store,
    ):
        dense = MagicMock(name="dense")
        create_store.return_value.as_retriever.return_value = dense
        yield create_store, dense


@pytest.mark.unit
class TestCreateRetrieverFromDocuments:
    def test_dense_only_when_hybrid_disabled(self, stores):
        _, dense = stores
        assert _build(enable_hybrid_retrieval=False) is dense
        stores[0].return_value.as_retriever.assert_called_once_with(search_kwargs={"k": 5})

    def test_hybrid_with_reranker(self, stores):
        _, dense = stores
        with patch(HYBRID, return_value="hybrid") as hybrid, patch(RERANKER) as reranker:
            assert _build(rerank_top_k=3) == "hybrid"
        reranker.assert_called_once_with(model_name="m")
        kw = hybrid.call_args.kwargs
        assert kw["dense_retriever"] is dense
        assert kw["reranker"] is reranker.return_value
        assert kw["rerank_top_k"] == 3
        assert kw["kg_retriever"] is None and kw["top_k"] == 5

    def test_hybrid_without_reranker(self, stores):
        with patch(HYBRID, return_value="hybrid") as hybrid, patch(RERANKER) as reranker:
            _build(enable_reranking=False)
        reranker.assert_not_called()
        assert hybrid.call_args.kwargs["reranker"] is None

    def test_reuse_existing_with_no_docs_skips_hybrid(self, stores):
        _, dense = stores
        stores[0].return_value.as_retriever.return_value = dense
        with patch("rag_agent.agent.split_documents", return_value=[]), patch(HYBRID) as hybrid:
            result = _build(reuse_existing=True)
        hybrid.assert_not_called()
        assert result is dense

    def test_knowledge_graph_retriever_built(self, stores):
        graph = MagicMock()
        graph.number_of_nodes.return_value = 3
        graph.number_of_edges.return_value = 2
        with (
            patch(HYBRID, return_value="hybrid") as hybrid,
            patch(RERANKER),
            patch(f"{KG_MOD}.EnhancedKnowledgeGraphBuilder") as builder,
            patch(f"{KG_MOD}.EnhancedKnowledgeGraphRetriever") as kg_cls,
        ):
            builder.return_value.build_graph.return_value = (graph, {"e": [0]})
            _build(enable_knowledge_graph=True)
        assert hybrid.call_args.kwargs["kg_retriever"] is kg_cls.return_value
        assert kg_cls.call_args.kwargs["entity_to_chunks"] == {"e": [0]}

    def test_empty_knowledge_graph_is_ignored(self, stores):
        graph = MagicMock()
        graph.number_of_nodes.return_value = 0
        with (
            patch(HYBRID, return_value="hybrid") as hybrid,
            patch(RERANKER),
            patch(f"{KG_MOD}.EnhancedKnowledgeGraphBuilder") as builder,
            patch(f"{KG_MOD}.EnhancedKnowledgeGraphRetriever") as kg_cls,
        ):
            builder.return_value.build_graph.return_value = (graph, {})
            _build(enable_knowledge_graph=True)
        kg_cls.assert_not_called()
        assert hybrid.call_args.kwargs["kg_retriever"] is None

    def test_knowledge_graph_failure_propagates(self, stores):
        """A requested KG that cannot be built must not silently fall back to no-KG retrieval."""
        with (
            patch(HYBRID) as hybrid,
            patch(RERANKER),
            patch(f"{KG_MOD}.EnhancedKnowledgeGraphBuilder", side_effect=OSError("no model")),
        ):
            with pytest.raises(OSError, match="no model"):
                _build(enable_knowledge_graph=True)
        hybrid.assert_not_called()


@pytest.fixture
def agent():
    with (
        patch("rag_agent.agent.build_rag_graph") as build,
        patch("rag_agent.agent.create_retriever_tool"),
    ):
        yield RAGAgent(retriever=MagicMock()), build.return_value


@pytest.mark.unit
class TestInvokeConfig:
    def test_invoke_sets_default_recursion_limit(self, agent):
        a, graph = agent
        graph.invoke.return_value = {"messages": []}
        a.invoke([])
        assert graph.invoke.call_args.kwargs["config"] == {"recursion_limit": 50}

    def test_invoke_preserves_explicit_limit_and_adds_missing(self, agent):
        a, graph = agent
        graph.invoke.return_value = {"messages": []}
        a.invoke([], config={"recursion_limit": 7})
        assert graph.invoke.call_args.kwargs["config"]["recursion_limit"] == 7
        a.invoke([], config={"tags": ["t"]})
        assert graph.invoke.call_args.kwargs["config"] == {"tags": ["t"], "recursion_limit": 50}

    def test_ainvoke_sets_limit_and_attaches_trace(self, agent):
        a, graph = agent

        async def fake(state, config):
            fake.config = config
            return {"messages": []}

        graph.ainvoke = fake
        with patch("rag_agent.agent.extract_trace_from_state", return_value="TRACE"):
            result = asyncio.run(a.ainvoke([]))
        assert fake.config == {"recursion_limit": 50}
        assert result["__execution_trace__"] == "TRACE"

    def test_ainvoke_config_variants(self, agent):
        a, graph = agent
        seen = []

        async def fake(state, config):
            seen.append(dict(config))
            return {}

        graph.ainvoke = fake
        asyncio.run(a.ainvoke([], config={"recursion_limit": 9}))
        asyncio.run(a.ainvoke([], config={"x": 1}))
        assert seen == [{"recursion_limit": 9}, {"x": 1, "recursion_limit": 50}]

    def test_get_execution_trace_delegates(self, agent):
        a, _ = agent
        with patch("rag_agent.agent.extract_trace_from_state", return_value="T") as ex:
            assert a.get_execution_trace({"k": 1}) == "T"
        ex.assert_called_once_with({"k": 1})
