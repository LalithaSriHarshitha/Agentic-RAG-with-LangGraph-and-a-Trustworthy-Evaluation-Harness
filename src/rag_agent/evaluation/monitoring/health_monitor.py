"""Health monitoring for RAG evaluation.

This module provides real-time monitoring of evaluation health,
tracking exceptions, metrics, and determining when to exit early
to prevent wasted resources on broken evaluations.
"""

import logging
import traceback
from dataclasses import dataclass
from datetime import datetime

from ..exceptions import (
    CriticalMetricError,
    EvaluationAbortedError,
    EvaluationHealthReport,
    HealthStatus,
)

logger = logging.getLogger(__name__)


@dataclass
class ExceptionRecord:
    """Record of an exception that occurred during evaluation."""

    exception_type: str
    message: str
    query_index: int
    timestamp: datetime
    stack_trace: str | None = None


class HealthMonitor:
    """Monitors evaluation health and determines early exit conditions.

    This class tracks:
    - Exception counts and types
    - Success/failure rates
    - Metric quality thresholds
    - Timeout counts

    It provides methods to check health status and determine if
    the evaluation should be aborted early.
    """

    def __init__(
        self,
        exception_threshold: float = 0.5,
        min_metric_threshold: float = 0.0,
        min_queries_before_check: int = 5,
        consecutive_failure_threshold: int = 5,
        timeout_threshold: float = 0.3,
    ):
        """Initialize health monitor.

        Args:
            exception_threshold: Fraction of queries that can fail before aborting.
                Default is 0.5 (50% failure rate triggers abort).
            min_metric_threshold: Minimum acceptable metric value.
                Metrics at 0% when they should have values trigger warning.
                Default is 0.0 (only flag literal 0% as potentially broken).
            min_queries_before_check: Minimum queries to execute before checking health.
                This prevents early abort on small samples.
            consecutive_failure_threshold: Number of consecutive failures before abort.
                Default is 5 consecutive failures.
            timeout_threshold: Fraction of queries that can timeout before abort.
                Default is 0.3 (30% timeout rate triggers abort).
        """
        self.exception_threshold = exception_threshold
        self.min_metric_threshold = min_metric_threshold
        self.min_queries_before_check = min_queries_before_check
        self.consecutive_failure_threshold = consecutive_failure_threshold
        self.timeout_threshold = timeout_threshold

        # Counters
        self.total_queries = 0
        self.successful_queries = 0
        self.failed_queries = 0
        self.timeout_count = 0
        self.consecutive_failures = 0

        # Exception tracking
        self.exceptions: list[ExceptionRecord] = []
        self.exception_types: dict[str, int] = {}

        # Metric tracking
        self.metric_values: dict[str, list[float]] = {}

        # Warnings and errors
        self.warnings: list[str] = []
        self.errors: list[str] = []

    def record_success(self, query_index: int) -> None:
        """Record a successful query execution.

        Args:
            query_index: Index of the query that succeeded.
        """
        self.total_queries += 1
        self.successful_queries += 1
        self.consecutive_failures = 0  # Reset consecutive failure count

    def record_exception(
        self,
        exception: Exception,
        query_index: int,
        include_traceback: bool = True,
    ) -> None:
        """Record an exception that occurred during query execution.

        Args:
            exception: The exception that occurred.
            query_index: Index of the query that failed.
            include_traceback: Whether to include full stack trace.
        """
        self.total_queries += 1
        self.failed_queries += 1
        self.consecutive_failures += 1

        exception_type = type(exception).__name__
        self.exception_types[exception_type] = self.exception_types.get(exception_type, 0) + 1

        # Check for timeout
        error_msg = str(exception).lower()
        if "timeout" in error_msg or "timed out" in error_msg:
            self.timeout_count += 1

        # Record exception details
        record = ExceptionRecord(
            exception_type=exception_type,
            message=str(exception)[:500],  # Truncate long messages
            query_index=query_index,
            timestamp=datetime.now(),
            stack_trace=traceback.format_exc() if include_traceback else None,
        )
        self.exceptions.append(record)

        # Log the exception
        logger.warning(f"Query {query_index} failed with {exception_type}: {str(exception)[:100]}")

    def record_metric(self, metric_name: str, value: float) -> None:
        """Record a metric value.

        Args:
            metric_name: Name of the metric.
            value: Metric value.
        """
        if metric_name not in self.metric_values:
            self.metric_values[metric_name] = []
        self.metric_values[metric_name].append(value)

    def get_exception_rate(self) -> float:
        """Get the current exception rate.

        Returns:
            Fraction of queries that have failed (0.0 to 1.0).
        """
        if self.total_queries == 0:
            return 0.0
        return self.failed_queries / self.total_queries

    def get_timeout_rate(self) -> float:
        """Get the current timeout rate.

        Returns:
            Fraction of queries that have timed out (0.0 to 1.0).
        """
        if self.total_queries == 0:
            return 0.0
        return self.timeout_count / self.total_queries

    def get_metric_average(self, metric_name: str) -> float | None:
        """Get the average value for a metric.

        Args:
            metric_name: Name of the metric.

        Returns:
            Average metric value, or None if no values recorded.
        """
        values = self.metric_values.get(metric_name, [])
        if not values:
            return None
        return sum(values) / len(values)

    def check_health(self) -> HealthStatus:
        """Check the current health status of the evaluation.

        Returns:
            HealthStatus indicating current evaluation health.
        """
        # Not enough queries to check yet
        if self.total_queries < self.min_queries_before_check:
            return HealthStatus.OK

        exception_rate = self.get_exception_rate()
        timeout_rate = self.get_timeout_rate()

        # Check for critical conditions
        if exception_rate >= self.exception_threshold:
            self.errors.append(
                f"Exception rate ({exception_rate:.1%}) exceeds threshold ({self.exception_threshold:.1%})"
            )
            return HealthStatus.CRITICAL

        if self.consecutive_failures >= self.consecutive_failure_threshold:
            self.errors.append(
                f"Consecutive failures ({self.consecutive_failures}) exceed threshold ({self.consecutive_failure_threshold})"
            )
            return HealthStatus.CRITICAL

        if timeout_rate >= self.timeout_threshold:
            self.errors.append(
                f"Timeout rate ({timeout_rate:.1%}) exceeds threshold ({self.timeout_threshold:.1%})"
            )
            return HealthStatus.CRITICAL

        # Check for warning conditions
        warning_threshold = self.exception_threshold * 0.5  # Half of critical threshold
        if exception_rate >= warning_threshold:
            self.warnings.append(f"Exception rate ({exception_rate:.1%}) approaching threshold")
            return HealthStatus.WARNING

        if self.consecutive_failures >= self.consecutive_failure_threshold // 2:
            self.warnings.append(f"Multiple consecutive failures ({self.consecutive_failures})")
            return HealthStatus.WARNING

        return HealthStatus.OK

    def should_exit_early(self) -> bool:
        """Determine if the evaluation should exit early.

        Returns:
            True if evaluation should be aborted, False otherwise.
        """
        return self.check_health() == HealthStatus.CRITICAL

    def get_health_report(self) -> EvaluationHealthReport:
        """Get a comprehensive health report.

        Returns:
            EvaluationHealthReport with all health metrics.
        """
        status = self.check_health()

        # Calculate metric averages
        metric_averages = {}
        for name, values in self.metric_values.items():
            if values:
                metric_averages[name] = sum(values) / len(values)

        return EvaluationHealthReport(
            status=status,
            exception_count=self.failed_queries,
            exception_rate=self.get_exception_rate(),
            total_queries=self.total_queries,
            successful_queries=self.successful_queries,
            failed_queries=self.failed_queries,
            exception_types=self.exception_types.copy(),
            metric_values=metric_averages,
            warnings=self.warnings.copy(),
            errors=self.errors.copy(),
        )

    def check_and_raise_if_critical(self) -> None:
        """Check health and raise exception if critical.

        Raises:
            EvaluationAbortedError: If health status is CRITICAL.
        """
        if self.should_exit_early():
            report = self.get_health_report()

            # Determine the primary reason for abort
            if self.get_exception_rate() >= self.exception_threshold:
                reason = "exception_threshold_exceeded"
                message = (
                    f"Evaluation aborted: Exception rate ({self.get_exception_rate():.1%}) "
                    f"exceeds threshold ({self.exception_threshold:.1%}). "
                    f"{self.failed_queries}/{self.total_queries} queries failed."
                )
            elif self.consecutive_failures >= self.consecutive_failure_threshold:
                reason = "consecutive_failures_exceeded"
                message = (
                    f"Evaluation aborted: {self.consecutive_failures} consecutive failures. "
                    f"This may indicate a systemic issue."
                )
            elif self.get_timeout_rate() >= self.timeout_threshold:
                reason = "timeout_threshold_exceeded"
                message = (
                    f"Evaluation aborted: Timeout rate ({self.get_timeout_rate():.1%}) "
                    f"exceeds threshold ({self.timeout_threshold:.1%})."
                )
            else:
                reason = "critical_health_status"
                message = "Evaluation aborted due to critical health status."

            raise EvaluationAbortedError(
                message=message,
                reason=reason,
                health_report=report,
            )

    def check_metrics_and_raise_if_broken(
        self,
        metrics: dict[str, float],
        critical_metrics: list[str] | None = None,
    ) -> None:
        """Check calculated metrics and raise if they indicate a broken evaluation.

        Args:
            metrics: Dictionary of metric name to value.
            critical_metrics: List of metric names that should not be 0%.
                Defaults to ["faithfulness", "answer_relevancy"].

        Raises:
            CriticalMetricError: If critical metrics are uniformly 0%.
        """
        if critical_metrics is None:
            critical_metrics = ["faithfulness", "answer_relevancy"]

        for metric_name in critical_metrics:
            if metric_name in metrics:
                value = metrics[metric_name]
                # Record the metric
                self.record_metric(metric_name, value)

                # Check if metric is 0 (or effectively 0)
                if value <= self.min_metric_threshold:
                    report = self.get_health_report()
                    raise CriticalMetricError(
                        message=(
                            f"Critical metric '{metric_name}' has value {value:.2%}, "
                            f"which is at or below threshold ({self.min_metric_threshold:.2%}). "
                            f"This may indicate a fundamentally broken evaluation."
                        ),
                        metric_name=metric_name,
                        metric_value=value,
                        threshold=self.min_metric_threshold,
                        health_report=report,
                    )

    def format_status_line(self) -> str:
        """Format a single-line status summary for progress reporting.

        Returns:
            Status string like "[OK] 10/10 queries | 0 failures | 0 timeouts"
        """
        status = self.check_health()
        status_str = f"[{status.value.upper()}]"

        return (
            f"{status_str} {self.successful_queries}/{self.total_queries} queries | "
            f"{self.failed_queries} failures | {self.timeout_count} timeouts"
        )

    def reset(self) -> None:
        """Reset all counters and tracking data."""
        self.total_queries = 0
        self.successful_queries = 0
        self.failed_queries = 0
        self.timeout_count = 0
        self.consecutive_failures = 0
        self.exceptions = []
        self.exception_types = {}
        self.metric_values = {}
        self.warnings = []
        self.errors = []
