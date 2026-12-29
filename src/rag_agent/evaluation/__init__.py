"""Evaluation framework for the agentic RAG agent.

This package provides comprehensive evaluation capabilities including:
- Dataset loaders for MIRAGE
- RAGAS metrics integration
- Workflow-specific metrics
- Experiment tracking (local file and LangSmith)
- Health monitoring and early exit
- Evaluation pipelines
- rag3 feature integration
"""

from .datasets import MIRAGELoader, SyntheticDatasetLoader
from .exceptions import (
    CriticalMetricError,
    EvaluationAbortedError,
    EvaluationError,
    EvaluationHealthReport,
    HealthStatus,
    TimeoutExceededError,
)
from .experiment_runner import (
    SharedResourcePool,
    compare_results,
    load_mirage_pool,
    print_summary,
    print_verdict,
    run_single_config,
    save_results,
)
from .metrics import MultiHopMetrics, RAGASMetrics, WorkflowMetrics
from .monitoring import HealthMonitor
from .pipelines import BaselineEvaluator, BatchEvaluator, EvaluationPipeline
from .tracking import ExperimentTracker
from .tracking.langsmith_tracker import (
    LANGSMITH_AVAILABLE,
    LangSmithExperimentTracker,
    create_tracker,
)

__all__ = [
    # Pipelines
    "BaselineEvaluator",
    "BatchEvaluator",
    "EvaluationPipeline",
    # Experiment runner utilities
    "SharedResourcePool",
    "compare_results",
    "load_mirage_pool",
    "print_summary",
    "print_verdict",
    "run_single_config",
    "save_results",
    # Trackers
    "ExperimentTracker",
    "LangSmithExperimentTracker",
    "LANGSMITH_AVAILABLE",
    "create_tracker",
    # Datasets
    "MIRAGELoader",
    "SyntheticDatasetLoader",
    # Metrics
    "MultiHopMetrics",
    "RAGASMetrics",
    "WorkflowMetrics",
    # Monitoring
    "HealthMonitor",
    # Exceptions
    "CriticalMetricError",
    "EvaluationAbortedError",
    "EvaluationError",
    "EvaluationHealthReport",
    "HealthStatus",
    "TimeoutExceededError",
]
