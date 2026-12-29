#!/usr/bin/env python3
"""Quick test script to validate async evaluation functionality.

This script tests that async evaluation works without requiring a full evaluation run.
"""

import asyncio
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from unittest.mock import MagicMock  # noqa: E402

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from rag_agent.agent import RAGAgent  # noqa: E402
from rag_agent.evaluation.datasets.synthetic_loader import SyntheticDatasetLoader  # noqa: E402
from rag_agent.evaluation.pipelines.evaluation_pipeline import EvaluationPipeline  # noqa: E402


async def test_async_evaluation():
    """Test that async evaluation pipeline works."""
    print("Testing async evaluation functionality...")

    # Create a mock agent
    mock_agent = MagicMock(spec=RAGAgent)
    mock_result = {
        "messages": [
            HumanMessage(content="Test question"),
            AIMessage(content="Test answer"),
        ],
        "__execution_trace__": None,
    }

    # Mock async invoke
    async def async_invoke(*args, **kwargs):
        return mock_result

    mock_agent.ainvoke = async_invoke

    # Create pipeline
    pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False)
    dataset = SyntheticDatasetLoader()

    # Test async evaluation
    result = await pipeline.async_run_evaluation(
        dataset=dataset,
        experiment_name="async_test",
        max_examples=3,
        max_concurrent_queries=2,
    )

    print("✅ Async evaluation completed successfully")
    print(
        f"   Processed {result.get('num_queries', result.get('config', {}).get('num_examples', 'unknown'))} examples"
    )
    print(f"   Experiment ID: {result.get('experiment_id', 'N/A')}")

    return True


def test_parallel_evaluation():
    """Test that parallel evaluation works."""
    print("\nTesting parallel evaluation functionality...")

    # Create a mock agent
    mock_agent = MagicMock(spec=RAGAgent)
    mock_result = {
        "messages": [
            HumanMessage(content="Test question"),
            AIMessage(content="Test answer"),
        ],
        "__execution_trace__": None,
    }
    mock_agent.invoke.return_value = mock_result

    # Create pipeline
    pipeline = EvaluationPipeline(agent=mock_agent, enable_ragas=False)
    dataset = SyntheticDatasetLoader()

    # Test parallel evaluation
    result = pipeline.run_evaluation(
        dataset=dataset,
        experiment_name="parallel_test",
        max_examples=5,
        max_concurrent_queries=2,
    )

    print("✅ Parallel evaluation completed successfully")
    print(
        f"   Processed {result.get('num_queries', result.get('config', {}).get('num_examples', 'unknown'))} examples"
    )
    print(f"   Agent invoke called {mock_agent.invoke.call_count} times")

    return True


if __name__ == "__main__":
    print("=" * 70)
    print("ASYNC/PARALLEL EVALUATION VALIDATION")
    print("=" * 70)

    # Test parallel execution
    try:
        test_parallel_evaluation()
    except Exception as e:
        print(f"❌ Parallel evaluation test failed: {e}")
        sys.exit(1)

    # Test async execution
    try:
        asyncio.run(test_async_evaluation())
    except Exception as e:
        print(f"❌ Async evaluation test failed: {e}")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("✅ ALL TESTS PASSED")
    print("=" * 70)
    print("\nTo run a full evaluation with async enabled:")
    print("  export EVAL_USE_ASYNC=true")
    print("  export EVAL_MAX_WORKERS=4")
    print("  export OPENAI_API_KEY=your_key")
    print("  python scripts/eval_defaults.py")
