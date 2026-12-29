"""Tests for health monitoring functionality."""

import pytest

from rag_agent.evaluation.exceptions import (
    CriticalMetricError,
    EvaluationAbortedError,
    EvaluationHealthReport,
    HealthStatus,
)
from rag_agent.evaluation.monitoring.health_monitor import HealthMonitor


@pytest.mark.unit
class TestHealthMonitor:
    """Tests for HealthMonitor class."""

    def test_initialization(self):
        """Test HealthMonitor initialization with default values."""
        monitor = HealthMonitor()
        assert monitor.exception_threshold == 0.5
        assert monitor.min_metric_threshold == 0.0
        assert monitor.min_queries_before_check == 5
        assert monitor.consecutive_failure_threshold == 5
        assert monitor.timeout_threshold == 0.3
        assert monitor.total_queries == 0
        assert monitor.successful_queries == 0
        assert monitor.failed_queries == 0

    def test_initialization_custom_values(self):
        """Test HealthMonitor initialization with custom values."""
        monitor = HealthMonitor(
            exception_threshold=0.3,
            min_metric_threshold=0.1,
            min_queries_before_check=10,
            consecutive_failure_threshold=3,
            timeout_threshold=0.2,
        )
        assert monitor.exception_threshold == 0.3
        assert monitor.min_metric_threshold == 0.1
        assert monitor.min_queries_before_check == 10
        assert monitor.consecutive_failure_threshold == 3
        assert monitor.timeout_threshold == 0.2

    def test_record_success(self):
        """Test recording successful queries."""
        monitor = HealthMonitor()
        monitor.record_success(0)
        monitor.record_success(1)
        monitor.record_success(2)

        assert monitor.total_queries == 3
        assert monitor.successful_queries == 3
        assert monitor.failed_queries == 0
        assert monitor.consecutive_failures == 0

    def test_record_exception(self):
        """Test recording exceptions."""
        monitor = HealthMonitor()
        monitor.record_success(0)
        monitor.record_exception(ValueError("Test error"), 1)

        assert monitor.total_queries == 2
        assert monitor.successful_queries == 1
        assert monitor.failed_queries == 1
        assert monitor.consecutive_failures == 1
        assert "ValueError" in monitor.exception_types
        assert len(monitor.exceptions) == 1

    def test_record_timeout_exception(self):
        """Test recording timeout exceptions."""
        monitor = HealthMonitor()
        monitor.record_exception(TimeoutError("Connection timed out"), 0)

        assert monitor.timeout_count == 1
        assert monitor.failed_queries == 1

    def test_consecutive_failures_reset(self):
        """Test that consecutive failures reset on success."""
        monitor = HealthMonitor()
        monitor.record_exception(ValueError("Error 1"), 0)
        monitor.record_exception(ValueError("Error 2"), 1)
        assert monitor.consecutive_failures == 2

        monitor.record_success(2)
        assert monitor.consecutive_failures == 0

    def test_get_exception_rate(self):
        """Test exception rate calculation."""
        monitor = HealthMonitor()
        assert monitor.get_exception_rate() == 0.0

        monitor.record_success(0)
        monitor.record_success(1)
        monitor.record_exception(ValueError("Error"), 2)
        monitor.record_exception(ValueError("Error"), 3)

        assert monitor.get_exception_rate() == 0.5

    def test_get_timeout_rate(self):
        """Test timeout rate calculation."""
        monitor = HealthMonitor()
        assert monitor.get_timeout_rate() == 0.0

        monitor.record_success(0)
        monitor.record_exception(TimeoutError("Timeout"), 1)
        monitor.record_success(2)

        assert pytest.approx(monitor.get_timeout_rate(), 0.01) == 0.333

    def test_record_metric(self):
        """Test recording metrics."""
        monitor = HealthMonitor()
        monitor.record_metric("faithfulness", 0.8)
        monitor.record_metric("faithfulness", 0.9)
        monitor.record_metric("answer_relevancy", 0.7)

        assert len(monitor.metric_values["faithfulness"]) == 2
        assert len(monitor.metric_values["answer_relevancy"]) == 1
        assert pytest.approx(monitor.get_metric_average("faithfulness"), 0.01) == 0.85

    def test_check_health_ok(self):
        """Test health check returns OK for healthy state."""
        monitor = HealthMonitor(min_queries_before_check=2)
        monitor.record_success(0)
        monitor.record_success(1)
        monitor.record_success(2)

        assert monitor.check_health() == HealthStatus.OK

    def test_check_health_not_enough_queries(self):
        """Test health check returns OK before min queries threshold."""
        monitor = HealthMonitor(min_queries_before_check=5)
        monitor.record_exception(ValueError("Error"), 0)
        monitor.record_exception(ValueError("Error"), 1)

        # Only 2 queries, threshold is 5
        assert monitor.check_health() == HealthStatus.OK

    def test_check_health_critical_exception_rate(self):
        """Test health check returns CRITICAL for high exception rate."""
        monitor = HealthMonitor(exception_threshold=0.5, min_queries_before_check=2)
        monitor.record_success(0)
        monitor.record_exception(ValueError("Error"), 1)
        monitor.record_exception(ValueError("Error"), 2)
        monitor.record_exception(ValueError("Error"), 3)

        # 3/4 = 75% failure rate > 50% threshold
        assert monitor.check_health() == HealthStatus.CRITICAL

    def test_check_health_critical_consecutive_failures(self):
        """Test health check returns CRITICAL for consecutive failures."""
        monitor = HealthMonitor(consecutive_failure_threshold=3, min_queries_before_check=2)
        monitor.record_success(0)
        monitor.record_success(1)
        monitor.record_exception(ValueError("Error"), 2)
        monitor.record_exception(ValueError("Error"), 3)
        monitor.record_exception(ValueError("Error"), 4)

        assert monitor.check_health() == HealthStatus.CRITICAL

    def test_check_health_warning(self):
        """Test health check returns WARNING for borderline state."""
        # Warning threshold is half of critical threshold
        # With exception_threshold=0.6, warning is at 0.3 (30%)
        # So we need exception rate between 30% and 60%
        monitor = HealthMonitor(exception_threshold=0.6, min_queries_before_check=2)
        monitor.record_success(0)
        monitor.record_success(1)
        monitor.record_exception(ValueError("Error"), 2)
        monitor.record_exception(ValueError("Error"), 3)
        monitor.record_success(4)

        # 2/5 = 40% failure rate, between warning (30%) and critical (60%)
        assert monitor.check_health() == HealthStatus.WARNING

    def test_should_exit_early(self):
        """Test should_exit_early returns True for critical state."""
        monitor = HealthMonitor(exception_threshold=0.5, min_queries_before_check=2)
        monitor.record_success(0)
        monitor.record_success(1)

        assert not monitor.should_exit_early()

        monitor.record_exception(ValueError("Error"), 2)
        monitor.record_exception(ValueError("Error"), 3)
        monitor.record_exception(ValueError("Error"), 4)

        assert monitor.should_exit_early()

    def test_get_health_report(self):
        """Test health report generation."""
        monitor = HealthMonitor()
        monitor.record_success(0)
        monitor.record_exception(ValueError("Error"), 1)
        monitor.record_metric("faithfulness", 0.8)

        report = monitor.get_health_report()

        assert isinstance(report, EvaluationHealthReport)
        assert report.total_queries == 2
        assert report.successful_queries == 1
        assert report.failed_queries == 1
        assert report.exception_rate == 0.5
        assert "faithfulness" in report.metric_values

    def test_health_report_to_dict(self):
        """Test health report serialization."""
        monitor = HealthMonitor()
        monitor.record_success(0)
        report = monitor.get_health_report()

        report_dict = report.to_dict()

        assert isinstance(report_dict, dict)
        assert "status" in report_dict
        assert "exception_count" in report_dict
        assert "total_queries" in report_dict

    def test_check_and_raise_if_critical(self):
        """Test check_and_raise_if_critical raises on critical state."""
        monitor = HealthMonitor(exception_threshold=0.5, min_queries_before_check=2)
        monitor.record_success(0)
        monitor.record_success(1)
        monitor.record_exception(ValueError("Error"), 2)
        monitor.record_exception(ValueError("Error"), 3)
        monitor.record_exception(ValueError("Error"), 4)

        with pytest.raises(EvaluationAbortedError) as exc_info:
            monitor.check_and_raise_if_critical()

        assert exc_info.value.reason == "exception_threshold_exceeded"
        assert exc_info.value.health_report is not None

    def test_check_metrics_and_raise_if_broken(self):
        """Test check_metrics_and_raise_if_broken raises on bad metrics."""
        monitor = HealthMonitor(min_metric_threshold=0.0)
        metrics = {"faithfulness": 0.0, "answer_relevancy": 0.8}

        with pytest.raises(CriticalMetricError) as exc_info:
            monitor.check_metrics_and_raise_if_broken(metrics)

        assert exc_info.value.metric_name == "faithfulness"
        assert exc_info.value.metric_value == 0.0

    def test_format_status_line(self):
        """Test status line formatting."""
        monitor = HealthMonitor()
        monitor.record_success(0)
        monitor.record_exception(ValueError("Error"), 1)

        status_line = monitor.format_status_line()

        assert "[" in status_line  # Contains status indicator
        assert "1/2" in status_line  # Contains success count
        assert "1 failures" in status_line

    def test_reset(self):
        """Test monitor reset."""
        monitor = HealthMonitor()
        monitor.record_success(0)
        monitor.record_exception(ValueError("Error"), 1)
        monitor.record_metric("test", 0.5)

        monitor.reset()

        assert monitor.total_queries == 0
        assert monitor.successful_queries == 0
        assert monitor.failed_queries == 0
        assert len(monitor.exceptions) == 0
        assert len(monitor.metric_values) == 0


@pytest.mark.unit
class TestEvaluationExceptions:
    """Tests for evaluation exception classes."""

    def test_evaluation_aborted_error(self):
        """Test EvaluationAbortedError initialization."""
        report = EvaluationHealthReport(
            status=HealthStatus.CRITICAL,
            exception_count=5,
            exception_rate=0.5,
            total_queries=10,
        )
        error = EvaluationAbortedError(
            message="Test abort",
            reason="test_reason",
            health_report=report,
        )

        assert error.reason == "test_reason"
        assert error.health_report == report
        assert "Test abort" in str(error)

    def test_critical_metric_error(self):
        """Test CriticalMetricError initialization."""
        error = CriticalMetricError(
            message="Bad metric",
            metric_name="faithfulness",
            metric_value=0.0,
            threshold=0.1,
        )

        assert error.metric_name == "faithfulness"
        assert error.metric_value == 0.0
        assert error.threshold == 0.1

    def test_health_status_enum(self):
        """Test HealthStatus enum values."""
        assert HealthStatus.OK.value == "ok"
        assert HealthStatus.WARNING.value == "warning"
        assert HealthStatus.CRITICAL.value == "critical"
