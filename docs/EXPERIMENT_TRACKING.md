# Experiment Tracking Workflow

This guide explains how to use the experiment tracking system to manage, compare, and analyze RAG evaluation experiments.

## Table of Contents

1. [Overview](#overview)
2. [File-Based Tracking](#file-based-tracking)
3. [LangSmith Integration](#langsmith-integration)
4. [Accessing Results](#accessing-results)
5. [Comparing Experiments](#comparing-experiments)
6. [Best Practices](#best-practices)

## Overview

The evaluation framework automatically tracks all experiments, storing:
- Experiment configuration (model, retrieval settings, feature flags)
- Per-query results (questions, answers, contexts, ground truth)
- Aggregated metrics (RAGAS, workflow, multi-hop)
- Execution metadata (timestamps, experiment ID)

Results are stored in JSON format and can be accessed programmatically or via LangSmith.

## File-Based Tracking

### Default Behavior

By default, experiments are tracked to local JSON files:

```python
from rag_agent.evaluation import EvaluationPipeline, ExperimentTracker

# Pipeline automatically creates a tracker
pipeline = EvaluationPipeline(agent=agent)

results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="my_experiment",
    max_examples=50,
)

# Results are saved to: ./evaluation_results/my_experiment_<experiment_id>.json
```

### Custom Results Directory

```python
from pathlib import Path
from rag_agent.evaluation import EvaluationPipeline, ExperimentTracker

# Create custom tracker with specific directory
tracker = ExperimentTracker(results_dir=Path("./my_results"))

pipeline = EvaluationPipeline(
    agent=agent,
    tracker=tracker,  # Use custom tracker
)

results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="custom_location",
    max_examples=50,
)
```

### Manual Experiment Tracking

You can also use the tracker directly:

```python
from rag_agent.evaluation import ExperimentTracker

tracker = ExperimentTracker()

# Start an experiment
experiment_id = tracker.start_experiment(
    experiment_name="manual_tracking",
    config={
        "model": "gpt-4o",
        "temperature": 0.0,
        "chunk_size": 500,
    },
)

# Add results
tracker.add_result(
    question="What is RAG?",
    answer="RAG is Retrieval-Augmented Generation",
    contexts=["RAG combines retrieval with generation..."],
    ground_truth="Retrieval-Augmented Generation",
    metadata={"query_id": 1},
)

# Add metrics
tracker.add_metrics({
    "answer_relevancy": 0.85,
    "context_recall": 0.90,
    "faithfulness": 0.88,
})

# Finish and save
experiment = tracker.finish_experiment()
print(f"Experiment saved: {experiment['experiment_id']}")
```

## LangSmith Integration

### Setup

1. Install LangSmith (if not already installed):
   ```bash
   pip install langsmith
   ```

2. Set your API key:
   ```bash
   export LANGCHAIN_API_KEY="your-api-key"
   ```

   Or in Python:
   ```python
   import os
   os.environ["LANGCHAIN_API_KEY"] = "your-api-key"
   ```

### Using LangSmith Tracker

```python
from rag_agent.evaluation import EvaluationPipeline

pipeline = EvaluationPipeline(
    agent=agent,
    tracker_type="langsmith",  # Use LangSmith instead of file
    langsmith_project="rag-agent-evaluation",  # Optional project name
)

results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="langsmith_experiment",
    max_examples=50,
)
```

### LangSmith with File Backup

You can use both trackers simultaneously:

```python
from rag_agent.evaluation import EvaluationPipeline, ExperimentTracker, LangSmithExperimentTracker

# Create both trackers
file_tracker = ExperimentTracker()
langsmith_tracker = LangSmithExperimentTracker(
    project_name="rag-agent-evaluation",
    file_backup=True,  # Also save to local files
)

# Use file tracker (LangSmith can be added as a wrapper)
pipeline = EvaluationPipeline(
    agent=agent,
    tracker=file_tracker,
)

results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="dual_tracking",
    max_examples=50,
)
```

## Accessing Results

### Loading Saved Experiments

```python
import json
from pathlib import Path

# Load a specific experiment
results_dir = Path("./evaluation_results")
experiment_file = results_dir / "my_experiment_<experiment_id>.json"

with open(experiment_file, "r") as f:
    experiment = json.load(f)

print(f"Experiment: {experiment['experiment_name']}")
print(f"Config: {experiment['config']}")
print(f"Metrics: {experiment['metrics']}")
print(f"Results: {len(experiment['results'])} queries")
```

### Using ExperimentTracker to Load

```python
from rag_agent.evaluation import ExperimentTracker
from pathlib import Path

tracker = ExperimentTracker(results_dir=Path("./evaluation_results"))

# List all experiments
experiment_files = list(tracker.results_dir.glob("*.json"))
print(f"Found {len(experiment_files)} experiments")

# Load a specific experiment
experiment_id = "your-experiment-id"
experiment_file = tracker.results_dir / f"*_{experiment_id}.json"
# Note: You'll need to match the pattern manually or use glob
```

### Accessing Results from Evaluation

```python
results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="access_example",
    max_examples=50,
)

# Experiment ID
experiment_id = results["experiment_id"]
print(f"Experiment ID: {experiment_id}")

# Configuration
config = results.get("config", {})
print(f"Model: {config.get('model')}")
print(f"Temperature: {config.get('temperature')}")

# Metrics
metrics = results["metrics"]
print(f"Answer Relevancy: {metrics.get('answer_relevancy')}")
print(f"Context Recall: {metrics.get('context_recall')}")

# Individual results
for i, result in enumerate(results["results"][:5]):  # First 5
    print(f"\nQuery {i+1}:")
    print(f"  Question: {result['question']}")
    print(f"  Answer: {result['answer'][:100]}...")
    print(f"  Contexts: {len(result['contexts'])} retrieved")
```

## Comparing Experiments

### Manual Comparison

```python
import json
from pathlib import Path

def load_experiment(file_path: Path):
    """Load an experiment from JSON file."""
    with open(file_path, "r") as f:
        return json.load(f)

# Load multiple experiments
results_dir = Path("./evaluation_results")
experiments = {}

for exp_file in results_dir.glob("*.json"):
    exp = load_experiment(exp_file)
    name = exp["experiment_name"]
    experiments[name] = exp

# Compare metrics
print("Experiment Comparison:")
print("-" * 70)
for name, exp in experiments.items():
    metrics = exp.get("metrics", {})
    print(f"\n{name}:")
    print(f"  Answer Relevancy: {metrics.get('answer_relevancy', 'N/A'):.3f}")
    print(f"  Context Recall: {metrics.get('context_recall', 'N/A'):.3f}")
    print(f"  Faithfulness: {metrics.get('faithfulness', 'N/A'):.3f}")
```

### Using BatchEvaluator for Comparison

The `BatchEvaluator` automatically compares multiple configurations:

```python
from rag_agent.evaluation import BatchEvaluator, MIRAGELoader

evaluator = BatchEvaluator()

configs = [
    {"experiment_name": "baseline", "enable_hyde": False},
    {"experiment_name": "with_hyde", "enable_hyde": True},
]

results = evaluator.run_batch_evaluation(
    dataset=MIRAGELoader(),
    configs=configs,
    max_examples=30,
)

# Results are a dictionary keyed by experiment name
for exp_name, exp_results in results.items():
    print(f"{exp_name}: {exp_results['metrics']}")
```

### Exporting to Pandas for Analysis

```python
import pandas as pd
from pathlib import Path
import json

def experiments_to_dataframe(results_dir: Path):
    """Convert all experiments to a pandas DataFrame."""
    experiments = []

    for exp_file in results_dir.glob("*.json"):
        with open(exp_file, "r") as f:
            exp = json.load(f)

            # Extract key information
            experiments.append({
                "experiment_name": exp["experiment_name"],
                "experiment_id": exp["experiment_id"],
                "start_time": exp.get("start_time"),
                "answer_relevancy": exp["metrics"].get("answer_relevancy"),
                "context_recall": exp["metrics"].get("context_recall"),
                "faithfulness": exp["metrics"].get("faithfulness"),
                "num_queries": len(exp["results"]),
            })

    return pd.DataFrame(experiments)

# Create DataFrame
df = experiments_to_dataframe(Path("./evaluation_results"))

# Analyze
print(df.describe())
print("\nBest Answer Relevancy:")
print(df.loc[df["answer_relevancy"].idxmax()])
```

## Best Practices

### 1. Use Descriptive Experiment Names

```python
# Good
experiment_name = "baseline_gpt4o_k20_chunk500"

# Bad
experiment_name = "test1"
```

### 2. Include Configuration in Experiment Name

```python
def create_experiment_name(config: dict) -> str:
    """Create descriptive experiment name from config."""
    parts = [config.get("model", "unknown")]
    if config.get("enable_hyde"):
        parts.append("hyde")
    if config.get("enable_hybrid_retrieval"):
        parts.append("hybrid")
    if config.get("hybrid_top_k"):
        parts.append(f"k{config['hybrid_top_k']}")
    return "_".join(parts)

config = {
    "model": "gpt-4o",
    "enable_hyde": True,
    "hybrid_top_k": 20,
}
experiment_name = create_experiment_name(config)
# Result: "gpt-4o_hyde_hybrid_k20"
```

### 3. Save Important Configurations

```python
results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="important_experiment",
    max_examples=100,
    config={
        "model": "gpt-4o",
        "temperature": 0.0,
        "chunk_size": 500,
        "chunk_overlap": 100,
        "retriever_top_k": 20,
        "enable_hyde": True,
        "enable_hybrid_retrieval": True,
        "hybrid_weights": [0.5, 0.5],
    },
)
```

### 4. Track Experiment Metadata

```python
# Add custom metadata to results
tracker.add_result(
    question=question,
    answer=answer,
    contexts=contexts,
    ground_truth=ground_truth,
    metadata={
        "query_id": i,
        "retrieval_method": "hybrid",
        "num_contexts": len(contexts),
        "timestamp": datetime.now().isoformat(),
    },
)
```

### 5. Regular Backups

```python
import shutil
from pathlib import Path
from datetime import datetime

def backup_results(source_dir: Path, backup_dir: Path):
    """Backup evaluation results."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"backup_{timestamp}"

    shutil.copytree(source_dir, backup_path)
    print(f"Backed up to: {backup_path}")

# Regular backup
backup_results(
    Path("./evaluation_results"),
    Path("./evaluation_backups"),
)
```

### 6. Version Control Results

Consider using a results management system or database for production:

```python
# Example: Store in a simple SQLite database
import sqlite3
import json

def store_experiment_in_db(experiment: dict, db_path: str):
    """Store experiment in SQLite database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            experiment_id TEXT PRIMARY KEY,
            experiment_name TEXT,
            config TEXT,
            metrics TEXT,
            start_time TEXT,
            results TEXT
        )
    """)

    cursor.execute("""
        INSERT INTO experiments VALUES (?, ?, ?, ?, ?, ?)
    """, (
        experiment["experiment_id"],
        experiment["experiment_name"],
        json.dumps(experiment["config"]),
        json.dumps(experiment["metrics"]),
        experiment["start_time"],
        json.dumps(experiment["results"]),
    ))

    conn.commit()
    conn.close()
```

## Example: Complete Tracking Workflow

```python
#!/usr/bin/env python3
"""Complete experiment tracking example."""

from pathlib import Path
from rag_agent import create_rag_agent
from rag_agent.evaluation import EvaluationPipeline, MIRAGELoader, ExperimentTracker
from langchain_core.documents import Document
import json

# Setup
dataset = MIRAGELoader()
retrieval_pool = dataset.get_retrieval_pool()
pool_docs = [Document(page_content=doc) for doc in retrieval_pool[:50] if doc]

# Create agent
agent = create_rag_agent(
    documents=pool_docs,
    model_provider="ollama",
    model_name="llama3.2",
)

# Create tracker with custom directory
tracker = ExperimentTracker(results_dir=Path("./my_experiments"))

# Create pipeline
pipeline = EvaluationPipeline(
    agent=agent,
    tracker=tracker,
    enable_ragas=True,
    enable_workflow=True,
)

# Run evaluation
print("Running experiment...")
results = pipeline.run_evaluation(
    dataset=dataset,
    experiment_name="tracking_example",
    max_examples=30,
    config={
        "model": "llama3.2",
        "provider": "ollama",
        "chunk_size": 500,
    },
)

# Access results
experiment_id = results["experiment_id"]
print(f"\nExperiment ID: {experiment_id}")
print(f"Metrics: {results['metrics']}")

# Load saved experiment
experiment_file = tracker.results_dir / f"tracking_example_{experiment_id}.json"
with open(experiment_file, "r") as f:
    saved_experiment = json.load(f)

print(f"\nSaved experiment loaded: {saved_experiment['experiment_name']}")
print(f"Total queries: {len(saved_experiment['results'])}")
```
