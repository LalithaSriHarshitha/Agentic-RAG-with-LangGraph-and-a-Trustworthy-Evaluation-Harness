"""LangSmith integration for experiment tracking.

This module provides a LangSmith-based experiment tracker that logs
evaluation runs to the LangSmith dashboard for real-time monitoring
and analysis.
"""

import logging
import os
from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from .experiment_tracker import ExperimentTracker

try:
    from langsmith import Client
    from langsmith.run_trees import RunTree

    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False
    Client = None
    RunTree = None

logger = logging.getLogger(__name__)


class LangSmithExperimentTracker:
    """Tracks experiments using LangSmith for real-time monitoring.

    This tracker provides the same interface as ExperimentTracker but
    logs to LangSmith for enhanced monitoring capabilities including:
    - Real-time progress tracking in LangSmith dashboard
    - Automatic run hierarchy (experiment -> queries)
    - Feedback/metric logging per query
    - Error and exception tracking with stack traces
    """

    def __init__(
        self,
        project_name: str | None = None,
        api_key: str | None = None,
        api_url: str | None = None,
        enable_file_backup: bool = True,
        results_dir: str | None = None,
    ):
        """Initialize LangSmith experiment tracker.

        Args:
            project_name: LangSmith project name. Defaults to "rag-agent-evaluation".
            api_key: LangSmith API key. If None, uses LANGSMITH_API_KEY env var.
            api_url: LangSmith API URL. If None, uses LANGSMITH_ENDPOINT env var or default.
            enable_file_backup: Whether to also save results to local files.
            results_dir: Directory for local file backup.

        Raises:
            ImportError: If langsmith package is not installed.
        """
        if not LANGSMITH_AVAILABLE:
            raise ImportError("LangSmith is not installed. Install it with: pip install langsmith")

        self.project_name = project_name or os.getenv("LANGSMITH_PROJECT", "rag-agent-evaluation")
        self.api_key = api_key or os.getenv("LANGSMITH_API_KEY")
        self.api_url = api_url or os.getenv("LANGSMITH_ENDPOINT")

        if not self.api_key:
            raise ValueError(
                "LangSmith API key required. Set LANGSMITH_API_KEY environment variable "
                "or pass api_key parameter."
            )

        # Initialize LangSmith client
        self.client = Client(
            api_key=self.api_key,
            api_url=self.api_url,
        )

        # Ensure project exists
        try:
            self.client.create_project(self.project_name, exist_ok=True)
            logger.info(f"LangSmith project: {self.project_name}")
        except Exception as e:
            logger.warning(f"Could not create LangSmith project: {e}")

        # File backup (optional)
        self.enable_file_backup = enable_file_backup
        if enable_file_backup:
            from pathlib import Path

            from .experiment_tracker import ExperimentTracker

            self.file_tracker = ExperimentTracker(
                results_dir=Path(results_dir) if results_dir else None
            )
        else:
            self.file_tracker = None

        # Current experiment state
        self.current_experiment: dict[str, Any] | None = None
        self.current_run: RunTree | None = None
        self.query_runs: list[RunTree] = []

    def start_experiment(
        self,
        experiment_name: str,
        config: dict[str, Any],
    ) -> str:
        """Start a new experiment.

        Creates a parent run in LangSmith for the entire experiment.

        Args:
            experiment_name: Name of the experiment.
            config: Experiment configuration (hyperparameters, settings, etc.).

        Returns:
            Experiment ID.
        """
        experiment_id = str(uuid4())

        # Create parent run for the experiment
        self.current_run = RunTree(
            name=experiment_name,
            run_type="chain",
            inputs={"config": config},
            extra={"metadata": {"experiment_id": experiment_id}},
            project_name=self.project_name,
            client=self.client,
        )

        self.current_experiment = {
            "experiment_id": experiment_id,
            "experiment_name": experiment_name,
            "config": config,
            "start_time": datetime.now().isoformat(),
            "results": [],
            "metrics": {},
        }

        self.query_runs = []

        # Also start file backup if enabled
        if self.file_tracker:
            self.file_tracker.start_experiment(experiment_name, config)

        logger.info(f"Started LangSmith experiment: {experiment_name} ({experiment_id[:8]})")
        return experiment_id

    def add_result(
        self,
        question: str,
        answer: str,
        contexts: list,
        ground_truth: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add a single query result to the experiment.

        Creates a child run in LangSmith for this query.

        Args:
            question: The question asked.
            answer: The generated answer.
            contexts: List of retrieved contexts.
            ground_truth: Optional ground truth answer.
            metadata: Optional additional metadata.
        """
        if self.current_experiment is None or self.current_run is None:
            raise ValueError("No experiment started. Call start_experiment() first.")

        result = {
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": ground_truth,
            "metadata": metadata or {},
        }
        self.current_experiment["results"].append(result)

        # Create child run for this query
        query_index = len(self.current_experiment["results"]) - 1
        try:
            query_run = self.current_run.create_child(
                name=f"Query {query_index + 1}",
                run_type="llm",
                inputs={"question": question, "contexts": contexts},
            )
            query_run.end(outputs={"answer": answer, "ground_truth": ground_truth})
            query_run.post()

            self.query_runs.append(query_run)

            # Add feedback if there's error info in metadata
            if metadata and metadata.get("error"):
                self._add_feedback(query_run.id, "error", 0.0, metadata.get("error"))
        except Exception as e:
            logger.warning(f"Failed to log query to LangSmith: {e}")

        # Also add to file backup if enabled
        if self.file_tracker:
            self.file_tracker.add_result(
                question=question,
                answer=answer,
                contexts=contexts,
                ground_truth=ground_truth,
                metadata=metadata,
            )

    def add_metrics(self, metrics: dict[str, Any]) -> None:
        """Add aggregated metrics to the experiment.

        Logs metrics as feedback to the parent run in LangSmith.

        Args:
            metrics: Dictionary of metric scores.
        """
        if self.current_experiment is None or self.current_run is None:
            raise ValueError("No experiment started. Call start_experiment() first.")

        self.current_experiment["metrics"].update(metrics)

        # Add each metric as feedback to the parent run
        for metric_name, value in metrics.items():
            if isinstance(value, int | float):
                try:
                    self._add_feedback(
                        self.current_run.id,
                        metric_name,
                        float(value),
                    )
                except Exception as e:
                    logger.warning(f"Failed to log metric {metric_name} to LangSmith: {e}")

        # Also add to file backup if enabled
        if self.file_tracker:
            self.file_tracker.add_metrics(metrics)

    def _add_feedback(
        self,
        run_id: str,
        key: str,
        score: float,
        comment: str | None = None,
    ) -> None:
        """Add feedback to a run.

        Args:
            run_id: The run ID to add feedback to.
            key: Feedback key/name.
            score: Feedback score (0.0 to 1.0).
            comment: Optional comment.
        """
        try:
            self.client.create_feedback(
                run_id=run_id,
                key=key,
                score=score,
                comment=comment,
            )
        except Exception as e:
            logger.warning(f"Failed to add feedback to LangSmith: {e}")

    def finish_experiment(self) -> dict[str, Any]:
        """Finish the current experiment.

        Ends the parent run in LangSmith and saves results.

        Returns:
            The completed experiment dictionary.
        """
        if self.current_experiment is None or self.current_run is None:
            raise ValueError("No experiment started. Call start_experiment() first.")

        self.current_experiment["end_time"] = datetime.now().isoformat()
        self.current_experiment["num_queries"] = len(self.current_experiment["results"])

        # End the parent run
        try:
            self.current_run.end(
                outputs={
                    "metrics": self.current_experiment["metrics"],
                    "num_queries": self.current_experiment["num_queries"],
                }
            )
            self.current_run.post()
            logger.info(
                f"Finished LangSmith experiment: {self.current_experiment['experiment_name']}"
            )
        except Exception as e:
            logger.warning(f"Failed to finish LangSmith run: {e}")

        # Also finish file backup if enabled
        if self.file_tracker:
            self.file_tracker.finish_experiment()

        experiment = self.current_experiment
        self.current_experiment = None
        self.current_run = None
        self.query_runs = []

        return experiment

    def log_health_report(self, health_report: dict[str, Any]) -> None:
        """Log a health report to LangSmith.

        Args:
            health_report: Health report dictionary from HealthMonitor.
        """
        if self.current_run is None:
            return

        try:
            # Add health status as feedback
            status = health_report.get("status", "unknown")
            score = 1.0 if status == "ok" else (0.5 if status == "warning" else 0.0)

            self._add_feedback(
                self.current_run.id,
                "health_status",
                score,
                f"Status: {status}, Exceptions: {health_report.get('exception_count', 0)}",
            )

            # Add exception rate as a metric
            if "exception_rate" in health_report:
                self._add_feedback(
                    self.current_run.id,
                    "exception_rate",
                    1.0 - health_report["exception_rate"],  # Invert so higher is better
                )
        except Exception as e:
            logger.warning(f"Failed to log health report to LangSmith: {e}")

    def load_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        """Load an experiment by ID.

        Note: This loads from local file backup, not from LangSmith.

        Args:
            experiment_id: The experiment ID to load.

        Returns:
            Experiment dictionary or None if not found.
        """
        if self.file_tracker:
            return self.file_tracker.load_experiment(experiment_id)
        return None

    def list_experiments(self) -> list:
        """List all experiments.

        Note: This lists from local file backup, not from LangSmith.

        Returns:
            List of experiment metadata dictionaries.
        """
        if self.file_tracker:
            return self.file_tracker.list_experiments()
        return []


def create_tracker(
    tracker_type: str = "file",
    langsmith_project: str | None = None,
    langsmith_api_key: str | None = None,
    results_dir: str | None = None,
) -> "ExperimentTracker | LangSmithExperimentTracker":
    """Factory function to create the appropriate tracker.

    Args:
        tracker_type: "file" for local file tracking, "langsmith" for LangSmith.
        langsmith_project: LangSmith project name (only for langsmith type).
        langsmith_api_key: LangSmith API key (only for langsmith type).
        results_dir: Directory for storing results.

    Returns:
        ExperimentTracker or LangSmithExperimentTracker instance.

    Raises:
        ValueError: If tracker_type is invalid.
        ImportError: If langsmith is not installed but langsmith type requested.
    """
    from pathlib import Path

    from .experiment_tracker import ExperimentTracker

    if tracker_type == "file":
        return ExperimentTracker(results_dir=Path(results_dir) if results_dir else None)
    elif tracker_type == "langsmith":
        if not LANGSMITH_AVAILABLE:
            logger.warning(
                "LangSmith not available, falling back to file tracker. "
                "Install with: pip install langsmith"
            )
            return ExperimentTracker(results_dir=Path(results_dir) if results_dir else None)

        api_key = langsmith_api_key or os.getenv("LANGSMITH_API_KEY")
        if not api_key:
            logger.warning(
                "LangSmith API key not set, falling back to file tracker. "
                "Set LANGSMITH_API_KEY environment variable."
            )
            return ExperimentTracker(results_dir=Path(results_dir) if results_dir else None)

        return LangSmithExperimentTracker(
            project_name=langsmith_project,
            api_key=api_key,
            results_dir=results_dir,
        )
    else:
        raise ValueError(f"Unknown tracker type: {tracker_type}. Use 'file' or 'langsmith'.")
