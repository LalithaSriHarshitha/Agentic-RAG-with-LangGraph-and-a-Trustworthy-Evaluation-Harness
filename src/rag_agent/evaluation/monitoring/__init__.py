"""Monitoring components for RAG evaluation.

This package provides health monitoring and early exit mechanisms
for detecting broken evaluations before wasting resources.
"""

from .health_monitor import HealthMonitor

__all__ = [
    "HealthMonitor",
]
