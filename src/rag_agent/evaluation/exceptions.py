"""Custom exceptions for RAG evaluation framework.

These exceptions provide structured error handling for evaluation failures,
early exit conditions, and health monitoring issues.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class HealthStatus(Enum):
    """Health status levels for evaluation monitoring."""

    OK = "ok"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class EvaluationHealthReport:
    """Report on evaluation health status."""

    status: HealthStatus
    exception_count: int = 0
    exception_rate: float = 0.0
    total_queries: int = 0
    successful_queries: int = 0
    failed_queries: int = 0
    exception_types: dict[str, int] = field(default_factory=dict)
    metric_values: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "status": self.status.value,
            "exception_count": self.exception_count,
            "exception_rate": self.exception_rate,
            "total_queries": self.total_queries,
            "successful_queries": self.successful_queries,
            "failed_queries": self.failed_queries,
            "exception_types": self.exception_types,
            "metric_values": self.metric_values,
            "warnings": self.warnings,
            "errors": self.errors,
        }


class EvaluationError(Exception):
    """Base exception for evaluation errors."""

    def __init__(
        self,
        message: str,
        health_report: EvaluationHealthReport | None = None,
        partial_results: dict[str, Any] | None = None,
    ):
        """Initialize evaluation error.

        Args:
            message: Error description.
            health_report: Optional health report at time of error.
            partial_results: Optional partial results collected before error.
        """
        super().__init__(message)
        self.message = message
        self.health_report = health_report
        self.partial_results = partial_results or {}


class EvaluationAbortedError(EvaluationError):
    """Raised when evaluation is aborted early due to health issues.

    This exception signals that the evaluation has been intentionally stopped
    due to critical issues detected by the health monitor, such as:
    - Exception rate exceeding threshold
    - Uniformly bad metrics (e.g., 0% across the board)
    - Repeated timeouts or API failures
    """

    def __init__(
        self,
        message: str,
        reason: str,
        health_report: EvaluationHealthReport | None = None,
        partial_results: dict[str, Any] | None = None,
    ):
        """Initialize evaluation aborted error.

        Args:
            message: Error description.
            reason: Specific reason for aborting (e.g., "exception_threshold_exceeded").
            health_report: Health report at time of abort.
            partial_results: Partial results collected before abort.
        """
        super().__init__(message, health_report, partial_results)
        self.reason = reason


class CriticalMetricError(EvaluationError):
    """Raised when critical metrics indicate evaluation is broken.

    This exception is raised when metrics are uniformly bad, suggesting
    that the evaluation is fundamentally broken rather than just performing
    poorly.
    """

    def __init__(
        self,
        message: str,
        metric_name: str,
        metric_value: float,
        threshold: float,
        health_report: EvaluationHealthReport | None = None,
        partial_results: dict[str, Any] | None = None,
    ):
        """Initialize critical metric error.

        Args:
            message: Error description.
            metric_name: Name of the problematic metric.
            metric_value: The bad metric value.
            threshold: The threshold that was violated.
            health_report: Health report at time of error.
            partial_results: Partial results collected before error.
        """
        super().__init__(message, health_report, partial_results)
        self.metric_name = metric_name
        self.metric_value = metric_value
        self.threshold = threshold


class TimeoutExceededError(EvaluationError):
    """Raised when too many queries timeout."""

    def __init__(
        self,
        message: str,
        timeout_count: int,
        total_queries: int,
        health_report: EvaluationHealthReport | None = None,
        partial_results: dict[str, Any] | None = None,
    ):
        """Initialize timeout exceeded error.

        Args:
            message: Error description.
            timeout_count: Number of queries that timed out.
            total_queries: Total queries attempted.
            health_report: Health report at time of error.
            partial_results: Partial results collected before error.
        """
        super().__init__(message, health_report, partial_results)
        self.timeout_count = timeout_count
        self.total_queries = total_queries
