"""LLM-free retrieval evaluation with confidence intervals.

Measures how well retrievers rank the known-relevant ("gold") document for each query, using
metrics that need no LLM judge: Recall@k, MRR, and paired bootstrap comparisons between
retrievers. Results are deterministic given the pool, the queries and the seeds, so they can be
reproduced and compared without API quota.

With exactly one relevant document per query (as in MIRAGE), Recall@k equals Hit@k.
"""

import hashlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from langchain_core.documents import Document

DEFAULT_KS = (1, 5, 10, 20)


def doc_id_for(text: str) -> str:
    """Stable identifier for a document text (identical texts share an id)."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class RetrievalQuery:
    """A query with the ids of its relevant documents."""

    question: str
    gold_ids: frozenset[str]


def first_gold_rank(
    retrieved_ids: Sequence[str], gold_ids: frozenset[str] | set[str]
) -> int | None:
    """1-based rank of the first relevant document in ``retrieved_ids``.

    Args:
        retrieved_ids: Ranked ids returned by a retriever (best first).
        gold_ids: Ids of the relevant documents.

    Returns:
        The rank, or None if no relevant document was retrieved.
    """
    for position, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in gold_ids:
            return position
    return None


def per_query_metrics(
    ranks: Sequence[int | None], ks: Sequence[int] = DEFAULT_KS
) -> dict[str, np.ndarray]:
    """Per-query Recall@k and reciprocal rank.

    Args:
        ranks: Rank of the first relevant document per query (None if not retrieved).
        ks: Cut-offs for Recall@k.

    Returns:
        Mapping ``"recall@k"`` / ``"mrr"`` to one value per query.
    """
    metrics: dict[str, np.ndarray] = {}
    for k in ks:
        metrics[f"recall@{k}"] = np.array(
            [1.0 if rank is not None and rank <= k else 0.0 for rank in ranks]
        )
    metrics["mrr"] = np.array([1.0 / rank if rank is not None else 0.0 for rank in ranks])
    return metrics


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap confidence interval.

    Args:
        values: One value per query.
        n_boot: Number of bootstrap resamples.
        alpha: Significance level (0.05 gives a 95% interval).
        seed: Seed for reproducibility.

    Returns:
        ``(mean, ci_low, ci_high)``.
    """
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(values.mean()), float(low), float(high)


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> dict[str, float]:
    """Paired bootstrap comparison of two retrievers on the same queries.

    Args:
        a: Per-query metric values for retriever A.
        b: Per-query metric values for retriever B (same queries, same order).
        n_boot: Number of bootstrap resamples.
        alpha: Significance level for the interval.
        seed: Seed for reproducibility.

    Returns:
        ``diff`` (mean of A - B), its confidence interval, and ``p_value``: a two-sided bootstrap
        p-value for the null hypothesis that the mean difference is zero.

    Raises:
        ValueError: If the arrays differ in length.
    """
    if len(a) != len(b):
        raise ValueError("Paired comparison needs the same number of queries for both retrievers")
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    mean, low, high = bootstrap_ci(diffs, n_boot=n_boot, alpha=alpha, seed=seed)
    rng = np.random.default_rng(seed + 1)
    indices = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[indices].mean(axis=1)
    # Two-sided p: how often the resampled difference falls on the other side of zero
    p_value = 2 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return {"diff": mean, "ci_low": low, "ci_high": high, "p_value": min(p_value, 1.0)}


def evaluate_retrievers(
    queries: Sequence[RetrievalQuery],
    retrievers: dict[str, Callable[[str], list[Document]]],
    id_key: str = "doc_id",
    ks: Sequence[int] = DEFAULT_KS,
) -> dict[str, dict[str, Any]]:
    """Run every retriever on every query and collect ranks, metrics and latency.

    Args:
        queries: Queries with their gold document ids.
        retrievers: Name to a function mapping a question to ranked documents.
        id_key: Metadata key holding the document id.
        ks: Cut-offs for Recall@k.

    Returns:
        For each retriever: ``ranks`` (per query), ``metrics`` (per-query arrays) and
        ``ms_per_query`` (mean wall-clock latency).

    Raises:
        KeyError: If a retrieved document has no ``id_key`` in its metadata.
    """
    results: dict[str, dict[str, Any]] = {}
    for name, retrieve in retrievers.items():
        ranks: list[int | None] = []
        started = time.perf_counter()
        for query in queries:
            retrieved = retrieve(query.question)
            ids = [doc.metadata[id_key] for doc in retrieved]
            ranks.append(first_gold_rank(ids, query.gold_ids))
        elapsed = time.perf_counter() - started
        results[name] = {
            "ranks": ranks,
            "metrics": per_query_metrics(ranks, ks),
            "ms_per_query": 1000 * elapsed / max(len(queries), 1),
        }
    return results


def summarize(
    results: dict[str, dict[str, Any]],
    comparisons: Sequence[tuple[str, str]] = (),
    metric_names: Sequence[str] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Aggregate per-query results into means, confidence intervals and paired comparisons.

    Args:
        results: Output of :func:`evaluate_retrievers`.
        comparisons: Pairs ``(a, b)`` of retriever names to compare (A minus B).
        metric_names: Metrics to summarize; defaults to all.
        n_boot: Number of bootstrap resamples.
        seed: Seed for reproducibility.

    Returns:
        ``{"retrievers": {name: {metric: {mean, ci_low, ci_high}}}, "comparisons": [...]}``.
    """
    names = list(next(iter(results.values()))["metrics"]) if results else []
    metric_names = list(metric_names) if metric_names is not None else names
    summary: dict[str, Any] = {"retrievers": {}, "comparisons": []}
    for name, result in results.items():
        entry: dict[str, Any] = {"ms_per_query": result["ms_per_query"]}
        for metric in metric_names:
            mean, low, high = bootstrap_ci(result["metrics"][metric], n_boot=n_boot, seed=seed)
            entry[metric] = {"mean": mean, "ci_low": low, "ci_high": high}
        summary["retrievers"][name] = entry
    for a, b in comparisons:
        for metric in metric_names:
            stats = paired_bootstrap(
                results[a]["metrics"][metric], results[b]["metrics"][metric], n_boot, seed=seed
            )
            summary["comparisons"].append({"a": a, "b": b, "metric": metric, **stats})
    return summary
