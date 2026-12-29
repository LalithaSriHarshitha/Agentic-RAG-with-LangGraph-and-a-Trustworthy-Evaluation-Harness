# Evaluation Framework Usage Guide

This guide provides comprehensive examples for using the RAG agent evaluation framework.

## Table of Contents

1. [Basic Evaluation](#basic-evaluation)
2. [Using Different Datasets](#using-different-datasets)
3. [Configuring Metrics](#configuring-metrics)
4. [Batch Evaluations](#batch-evaluations)
5. [Running Baseline Evaluations](#running-baseline-evaluations)
6. [Health Monitoring](#health-monitoring)
7. [Advanced Usage](#advanced-usage)

## Basic Evaluation

### Simple Single Experiment

```python
from rag_agent import create_rag_agent
from rag_agent.evaluation import EvaluationPipeline, MIRAGELoader

# Create your RAG agent
agent = create_rag_agent(
    urls=["https://example.com/docs"],
    model_name="gpt-4o",
    temperature=0.0,
)

# Load a dataset
dataset = MIRAGELoader()

# Create evaluation pipeline
pipeline = EvaluationPipeline(agent=agent)

# Run evaluation
results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="baseline_experiment",
    max_examples=50,
)

# Access results
print(f"Answer Relevancy: {results['metrics'].get('answer_relevancy')}")
print(f"Context Recall: {results['metrics'].get('context_recall')}")
print(f"Faithfulness: {results['metrics'].get('faithfulness')}")
```

### With Custom Configuration

```python
from rag_agent import create_rag_agent
from rag_agent.evaluation import EvaluationPipeline, MIRAGELoader

# Create agent with specific settings
agent = create_rag_agent(
    urls=["https://example.com/docs"],
    model_name="gpt-4o",
    chunk_size=500,
    chunk_overlap=100,
    retriever_top_k=20,
)

# Create pipeline with custom metrics
pipeline = EvaluationPipeline(
    agent=agent,
    enable_ragas=True,
    enable_workflow=True,
    enable_multi_hop=False,  # Only for multi-hop datasets
)

# Run with custom config
results = pipeline.run_evaluation(
    dataset=MIRAGELoader(),
    experiment_name="custom_config",
    max_examples=100,
    config={
        "recursion_limit": 50,
        "temperature": 0.0,
    },
    verbose_progress=True,  # Show detailed progress
)
```

## Using Different Datasets

### MIRAGE Dataset

The MIRAGE dataset is a comprehensive benchmark with 7,560 question-answer pairs.

```python
from rag_agent.evaluation import MIRAGELoader

dataset = MIRAGELoader()

# Get examples
examples = dataset.get_examples()
print(f"Total examples: {len(examples)}")

# Get retrieval pool (documents for RAG)
retrieval_pool = dataset.get_retrieval_pool()
print(f"Retrieval pool size: {len(retrieval_pool)}")

# Use with evaluation
pipeline = EvaluationPipeline(agent=agent)
results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="mirage_eval",
    max_examples=100,  # Limit for faster testing
)
```

### Synthetic Dataset (Testing)

For quick testing and development:

```python
from rag_agent.evaluation import SyntheticDatasetLoader

dataset = SyntheticDatasetLoader(
    num_examples=10,
    questions=["What is RAG?", "How does retrieval work?"],
    ground_truths=["RAG is Retrieval-Augmented Generation", "Retrieval finds relevant documents"],
)

pipeline = EvaluationPipeline(agent=agent)
results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="synthetic_test",
)
```

## Configuring Metrics

### RAGAS Metrics Only

```python
pipeline = EvaluationPipeline(
    agent=agent,
    enable_ragas=True,
    enable_workflow=False,
    enable_multi_hop=False,
)

results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="ragas_only",
    max_examples=50,
)
```

### Workflow Metrics Only

```python
pipeline = EvaluationPipeline(
    agent=agent,
    enable_ragas=False,
    enable_workflow=True,
    enable_multi_hop=False,
)

results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="workflow_only",
    max_examples=50,
)
```

### Selective RAGAS Metrics

```python
from rag_agent.evaluation import EvaluationPipeline, MIRAGELoader

pipeline = EvaluationPipeline(agent=agent)

# Calculate only specific RAGAS metrics
results = pipeline.run_evaluation(
    dataset=MIRAGELoader(),
    experiment_name="selective_metrics",
    max_examples=50,
    ragas_metrics_to_calculate=[
        "answer_relevancy",
        "context_recall",
        # Skip faithfulness and context_precision
    ],
)
```

## Batch Evaluations

### Comparing Multiple Configurations

```python
from rag_agent import create_rag_agent
from rag_agent.evaluation import BatchEvaluator, MIRAGELoader
from langchain_core.documents import Document

# Load dataset once
dataset = MIRAGELoader()
retrieval_pool = dataset.get_retrieval_pool()
pool_docs = [
    Document(page_content=doc_text)
    for doc_text in retrieval_pool[:50] if doc_text
]

# Define configurations to test
configs = [
    {
        "experiment_name": "baseline",
        "description": "Baseline (Dense Vector only)",
        "enable_hyde": False,
        "enable_hybrid_retrieval": False,
        "retriever_top_k": 20,
    },
    {
        "experiment_name": "with_hyde",
        "description": "Baseline + HyDE",
        "enable_hyde": True,
        "enable_hybrid_retrieval": False,
        "retriever_top_k": 20,
    },
    {
        "experiment_name": "hybrid",
        "description": "Hybrid Retrieval",
        "enable_hyde": False,
        "enable_hybrid_retrieval": True,
        "hybrid_top_k": 20,
    },
]

# Create batch evaluator
evaluator = BatchEvaluator()

# Run batch evaluation
results = evaluator.run_batch_evaluation(
    dataset=dataset,
    configs=configs,
    pool_documents=pool_docs,
    max_examples=30,
    model_provider="ollama",
    model_name="llama3.2",
)

# Compare results
for config_name, result in results.items():
    print(f"\n{config_name}:")
    print(f"  Answer Relevancy: {result['metrics'].get('answer_relevancy', 'N/A')}")
    print(f"  Context Recall: {result['metrics'].get('context_recall', 'N/A')}")
```

### With Custom Agent Factory

```python
def create_agent_for_config(config: dict, pool_docs: list):
    """Factory function to create agents with different configs."""
    return create_rag_agent(
        documents=pool_docs,
        model_provider="ollama",
        model_name="llama3.2",
        enable_hyde=config.get("enable_hyde", False),
        enable_hybrid_retrieval=config.get("enable_hybrid_retrieval", False),
        hybrid_top_k=config.get("hybrid_top_k", 20),
    )

evaluator = BatchEvaluator()
results = evaluator.run_batch_evaluation(
    dataset=dataset,
    configs=configs,
    agent_factory=create_agent_for_config,
    max_examples=30,
)
```

## Running Baseline Evaluations

The `run_baselines.sh` script provides a convenient way to run baseline evaluations comparing different configurations. This is particularly useful for evaluating the impact of features like Knowledge Graph (KG) on system performance.

### Basic Usage

Run the script with default settings (10 examples, baseline and with_kg configurations):

```bash
./scripts/run_baselines.sh
```

### Customizing the Evaluation

You can customize the evaluation using environment variables:

**Quick run with fewer examples:**
```bash
EVAL_EXAMPLES=5 ./scripts/run_baselines.sh
```

**Run with specific configurations:**
```bash
EVAL_CONFIGS="baseline,with_kg" ./scripts/run_baselines.sh
```

**Combine custom settings:**
```bash
EVAL_EXAMPLES=20 EVAL_CONFIGS="baseline,with_kg" ./scripts/run_baselines.sh
```

### What It Does

The script runs two evaluation configurations:
1. **baseline** - Current defaults (KG off, HyDE enabled, hybrid retrieval enabled, reranking enabled)
2. **with_kg** - Baseline + Knowledge Graph enabled

Each configuration is evaluated on the MIRAGE dataset, and results include RAGAS metrics, workflow metrics, and multi-hop metrics.

### Results

Results are automatically saved to:
```
evaluation_results/optional_features_eval_YYYYMMDD_HHMMSS.json
```

The script will display the path to the results file upon completion.

### Viewing and Comparing Results

After the evaluation completes, you can view the results:

```bash
# View latest results
python scripts/compare_baselines.py <results_file.json>
```

To compare with a previous run:

```bash
# Compare two result files
python scripts/compare_baselines.py <latest_results.json> <previous_results.json>
```

### Expected Runtime

- **10 examples, 2 configs**: ~15-20 minutes
- **5 examples, 2 configs**: ~7-10 minutes (good for quick testing)
- Runtime scales approximately linearly with the number of examples and configurations

### Environment Variables

The script supports the following environment variables:

- `EVAL_EXAMPLES` - Number of examples to evaluate (default: 10)
- `EVAL_CONFIGS` - Comma-separated list of configurations to run (default: "baseline,with_kg")
- `LLM_PROVIDER` - LLM provider to use (default: "openai")
- `LLM_MODEL` - Model name to use (default: "gpt-4o-mini")

The script uses the same environment variables as the underlying `eval_optional_features.py` script, so you can configure the LLM provider and model as needed.

## Health Monitoring

### Enable Early Exit on Failures

```python
from rag_agent.evaluation import EvaluationPipeline, HealthMonitor, MIRAGELoader

# Create health monitor with custom thresholds
health_monitor = HealthMonitor(
    total_expected_queries=100,
    enable_early_exit=True,
    exception_rate_threshold=0.5,  # Exit if >50% queries fail
    timeout_rate_threshold=0.5,     # Exit if >50% queries timeout
    min_queries_for_early_exit=5,   # Wait for at least 5 queries
)

pipeline = EvaluationPipeline(
    agent=agent,
    enable_health_monitoring=True,
    health_monitor=health_monitor,
)

try:
    results = pipeline.run_evaluation(
        dataset=MIRAGELoader(),
        experiment_name="with_health_monitoring",
        max_examples=100,
        enable_early_exit=True,
    )
except EvaluationAbortedError as e:
    print(f"Evaluation aborted: {e.aborted_reason}")
    print(f"Health report: {e.health_report.to_dict()}")
```

### Disable Health Monitoring

```python
pipeline = EvaluationPipeline(
    agent=agent,
    enable_health_monitoring=False,  # Disable monitoring
)

results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="no_monitoring",
    max_examples=50,
)
```

## Advanced Usage

### Custom Progress Callback

```python
def my_progress_callback(current: int, total: int, message: str):
    """Custom progress reporting."""
    percentage = (current / total) * 100
    print(f"[{percentage:.1f}%] {current}/{total} - {message}")

pipeline = EvaluationPipeline(agent=agent)
results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="custom_progress",
    max_examples=50,
    progress_callback=my_progress_callback,
)
```

### Using LangSmith for Tracking

```python
import os
from rag_agent.evaluation import EvaluationPipeline

# Set LangSmith API key
os.environ["LANGCHAIN_API_KEY"] = "your-api-key"

pipeline = EvaluationPipeline(
    agent=agent,
    tracker_type="langsmith",
    langsmith_project="rag-agent-evaluation",
)

results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="langsmith_tracked",
    max_examples=50,
)
```

### Accessing Detailed Results

```python
results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="detailed_results",
    max_examples=50,
)

# Access individual query results
for result in results["results"]:
    question = result["question"]
    answer = result["answer"]
    contexts = result["contexts"]
    ground_truth = result.get("ground_truth")
    metadata = result.get("metadata", {})

# Access workflow traces
workflow_traces = results.get("workflow_traces", [])
for trace in workflow_traces:
    print(f"Retrieval decision: {trace.retrieval_decision}")
    print(f"Retrieval calls: {len(trace.retrieval_calls)}")
    print(f"Query rewrites: {len(trace.query_rewrites)}")

# Access aggregated metrics
metrics = results["metrics"]
ragas_metrics = metrics.get("ragas_metrics", {})
workflow_metrics = metrics.get("workflow_metrics", {})
```

### Error Handling

```python
from rag_agent.evaluation import EvaluationPipeline, EvaluationAbortedError

pipeline = EvaluationPipeline(agent=agent)

try:
    results = pipeline.run_evaluation(
        dataset=dataset,
        experiment_name="error_handling",
        max_examples=100,
    )
except EvaluationAbortedError as e:
    print(f"Evaluation aborted early: {e.aborted_reason}")
    if e.health_report:
        print(f"Exception rate: {e.health_report.exception_rate:.1%}")
        print(f"Timeout rate: {e.health_report.timeout_rate:.1%}")
except Exception as e:
    print(f"Unexpected error: {e}")
    raise
```

## Best Practices

1. **Start Small**: Begin with `max_examples=10-20` to test your setup before running larger evaluations.

2. **Use Health Monitoring**: Enable health monitoring for long-running evaluations to catch issues early.

3. **Save Results**: Results are automatically saved by the experiment tracker, but you can also save them manually:
   ```python
   import json
   with open("results.json", "w") as f:
       json.dump(results, f, indent=2)
   ```

4. **Compare Configurations**: Use `BatchEvaluator` to systematically compare different agent configurations.

5. **Monitor Progress**: Use `verbose_progress=True` or custom progress callbacks to track long-running evaluations.

6. **Handle Timeouts**: For local models (Ollama), increase timeouts:
   ```python
   agent = create_rag_agent(
       documents=docs,
       model_provider="ollama",
       timeout=180.0,  # 3 minutes for slower models
   )
   ```

## Example: Complete Evaluation Script

```python
#!/usr/bin/env python3
"""Complete evaluation example."""

from rag_agent import create_rag_agent
from rag_agent.evaluation import EvaluationPipeline, MIRAGELoader
from langchain_core.documents import Document

# Load dataset
dataset = MIRAGELoader()
retrieval_pool = dataset.get_retrieval_pool()
pool_docs = [
    Document(page_content=doc_text)
    for doc_text in retrieval_pool[:50] if doc_text
]

# Create agent
agent = create_rag_agent(
    documents=pool_docs,
    model_provider="ollama",
    model_name="llama3.2",
    temperature=0,
    chunk_size=500,
    chunk_overlap=100,
    retriever_top_k=20,
)

# Create pipeline
pipeline = EvaluationPipeline(
    agent=agent,
    enable_ragas=True,
    enable_workflow=True,
    enable_health_monitoring=True,
)

# Run evaluation
print("Starting evaluation...")
results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="complete_example",
    max_examples=50,
    verbose_progress=True,
)

# Print summary
print("\n" + "="*70)
print("EVALUATION RESULTS")
print("="*70)
print(f"\nMetrics:")
for metric_name, value in results["metrics"].items():
    if isinstance(value, dict):
        print(f"  {metric_name}:")
        for sub_metric, sub_value in value.items():
            print(f"    {sub_metric}: {sub_value:.3f}")
    else:
        print(f"  {metric_name}: {value:.3f}")

print(f"\nTotal queries: {len(results['results'])}")
print(f"Experiment ID: {results.get('experiment_id')}")
print("="*70)
```
