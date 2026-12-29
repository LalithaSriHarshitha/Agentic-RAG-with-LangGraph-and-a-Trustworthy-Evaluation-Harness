"""Experiment tracking for RAG evaluation."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


def _json_serializer(obj: Any) -> Any:
    """Default JSON serializer for objects not serializable by default.

    Handles sets, datetimes, and other common non-serializable types.
    """
    if isinstance(obj, set):
        return list(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    return str(obj)


class ExperimentTracker:
    """Tracks experiment configurations and results."""

    def __init__(self, results_dir: Path | None = None):
        """Initialize experiment tracker.

        Args:
            results_dir: Directory to store experiment results.
                Defaults to ./evaluation_results
        """
        self.results_dir = results_dir or Path("./evaluation_results")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.current_experiment: dict[str, Any] | None = None

    def start_experiment(
        self,
        experiment_name: str,
        config: dict[str, Any],
    ) -> str:
        """Start a new experiment.

        Args:
            experiment_name: Name of the experiment.
            config: Experiment configuration (hyperparameters, settings, etc.).

        Returns:
            Experiment ID.
        """
        experiment_id = str(uuid4())
        self.current_experiment = {
            "experiment_id": experiment_id,
            "experiment_name": experiment_name,
            "config": config,
            "start_time": datetime.now().isoformat(),
            "results": [],
            "metrics": {},
        }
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

        Args:
            question: The question asked.
            answer: The generated answer.
            contexts: List of retrieved contexts.
            ground_truth: Optional ground truth answer.
            metadata: Optional additional metadata.
        """
        if self.current_experiment is None:
            raise ValueError("No experiment started. Call start_experiment() first.")

        result = {
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": ground_truth,
            "metadata": metadata or {},
        }
        self.current_experiment["results"].append(result)

    def add_metrics(self, metrics: dict[str, Any]) -> None:
        """Add aggregated metrics to the experiment.

        Args:
            metrics: Dictionary of metric scores.
        """
        if self.current_experiment is None:
            raise ValueError("No experiment started. Call start_experiment() first.")

        self.current_experiment["metrics"].update(metrics)

    def set_query_summary(self, summary: dict[str, int]) -> None:
        """Record how many queries were run, scored, failed or skipped.

        Persisted with the experiment so a result file always shows how many queries its
        metrics are actually based on.

        Args:
            summary: Counts such as ``{"total": 30, "scored": 28, "failed": 1, "skipped": 1}``.
        """
        if self.current_experiment is None:
            raise ValueError("No experiment started. Call start_experiment() first.")

        self.current_experiment["query_summary"] = dict(summary)

    def set_metric_coverage(self, coverage: dict[str, dict[str, int]]) -> None:
        """Record how many examples each metric score is actually based on.

        Args:
            coverage: Mapping of metric name to ``{"scored": n, "total": n}``.
        """
        if self.current_experiment is None:
            raise ValueError("No experiment started. Call start_experiment() first.")

        self.current_experiment["metric_coverage"] = {k: dict(v) for k, v in coverage.items()}

    def finish_experiment(self) -> dict[str, Any]:
        """Finish the current experiment and save results.

        Returns:
            The completed experiment dictionary.
        """
        if self.current_experiment is None:
            raise ValueError("No experiment started. Call start_experiment() first.")

        self.current_experiment["end_time"] = datetime.now().isoformat()
        self.current_experiment["num_queries"] = len(self.current_experiment["results"])

        # Save to file
        filename = f"{self.current_experiment['experiment_name']}_{self.current_experiment['experiment_id'][:8]}.json"
        filepath = self.results_dir / filename
        with open(filepath, "w") as f:
            json.dump(self.current_experiment, f, indent=2, default=_json_serializer)

        experiment = self.current_experiment
        self.current_experiment = None
        return experiment

    def load_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        """Load an experiment by ID.

        Args:
            experiment_id: The experiment ID to load.

        Returns:
            Experiment dictionary or None if not found.
        """
        for filepath in self.results_dir.glob(f"*_{experiment_id[:8]}.json"):
            with open(filepath) as f:
                return json.load(f)
        return None

    def list_experiments(self) -> list:
        """List all experiments.

        Returns:
            List of experiment metadata dictionaries.
        """
        experiments = []
        for filepath in self.results_dir.glob("*.json"):
            with open(filepath) as f:
                exp = json.load(f)
                experiments.append(
                    {
                        "experiment_id": exp["experiment_id"],
                        "experiment_name": exp["experiment_name"],
                        "start_time": exp["start_time"],
                        "num_queries": exp.get("num_queries", 0),
                        "filepath": str(filepath),
                    }
                )
        return sorted(experiments, key=lambda x: x["start_time"], reverse=True)
