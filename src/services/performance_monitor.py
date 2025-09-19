"""
Advanced Performance Monitoring System for Production Optimization.

This module provides comprehensive real-time performance monitoring including
system metrics, application metrics, and intelligent alerting for the
Local AI Research Assistant.
"""

import asyncio
import time
import psutil
import threading
from typing import Dict, List, Any, Optional, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
from collections import deque, defaultdict
import json
import statistics
from datetime import datetime, timedelta
import weakref

from src.core.logging import LoggingMixin
from src.core.config import settings


class MetricType(Enum):
    """Types of metrics to track."""
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    TIMER = "timer"
    RATE = "rate"


class AlertLevel(Enum):
    """Alert severity levels."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class MetricConfig:
    """Configuration for metric collection."""
    metric_type: MetricType
    unit: str
    description: str
    alert_thresholds: Dict[AlertLevel, float] = field(default_factory=dict)
    retention_period: int = 3600  # seconds
    sample_rate: float = 1.0  # 1.0 = collect all samples
    enable_percentiles: bool = False


@dataclass
class MetricPoint:
    """Individual metric data point."""
    timestamp: float
    value: float
    tags: Dict[str, str] = field(default_factory=dict)


@dataclass
class Alert:
    """Performance alert."""
    metric_name: str
    level: AlertLevel
    message: str
    value: float
    threshold: float
    timestamp: float
    resolved: bool = False


class PerformanceMonitor(LoggingMixin):
    """
    Advanced performance monitoring system with real-time metrics and alerting.

    Tracks system resources, application performance, and provides intelligent
    alerting based on configurable thresholds and patterns.
    """

    def __init__(self):
        """Initialize the performance monitor."""
        self.metrics: Dict[str, deque] = defaultdict(lambda: deque(maxlen=10000))
        self.metric_configs: Dict[str, MetricConfig] = {}
        self.active_alerts: Dict[str, Alert] = {}
        self.alert_history: deque = deque(maxlen=1000)

        # System monitoring
        self.process = psutil.Process()
        self.monitoring_interval = 10  # seconds
        self.monitoring_task: Optional[asyncio.Task] = None

        # Performance tracking
        self.request_times: deque = deque(maxlen=1000)
        self.active_requests = 0
        self.request_lock = threading.Lock()

        # GPU monitoring (if available)
        self.gpu_available = False
        self.gpu_handles = []

        # Alert callbacks
        self.alert_callbacks: List[Callable] = []

        # Initialize default metrics
        self._initialize_default_metrics()

    def _initialize_default_metrics(self) -> None:
        """Initialize default system and application metrics."""

        # System metrics
        self.metric_configs.update({
            "system.cpu.usage": MetricConfig(
                metric_type=MetricType.GAUGE,
                unit="percent",
                description="CPU usage percentage",
                alert_thresholds={
                    AlertLevel.WARNING: 80.0,
                    AlertLevel.ERROR: 90.0,
                    AlertLevel.CRITICAL: 95.0
                }
            ),
            "system.memory.usage": MetricConfig(
                metric_type=MetricType.GAUGE,
                unit="percent",
                description="Memory usage percentage",
                alert_thresholds={
                    AlertLevel.WARNING: 80.0,
                    AlertLevel.ERROR: 90.0,
                    AlertLevel.CRITICAL: 95.0
                }
            ),
            "system.disk.usage": MetricConfig(
                metric_type=MetricType.GAUGE,
                unit="percent",
                description="Disk usage percentage",
                alert_thresholds={
                    AlertLevel.WARNING: 85.0,
                    AlertLevel.ERROR: 95.0,
                    AlertLevel.CRITICAL: 98.0
                }
            ),
            "system.load.average": MetricConfig(
                metric_type=MetricType.GAUGE,
                unit="load",
                description="System load average (1 min)",
                alert_thresholds={
                    AlertLevel.WARNING: psutil.cpu_count() * 0.8,
                    AlertLevel.ERROR: psutil.cpu_count() * 1.2,
                    AlertLevel.CRITICAL: psutil.cpu_count() * 1.5
                }
            ),

            # Application metrics
            "app.requests.active": MetricConfig(
                metric_type=MetricType.GAUGE,
                unit="count",
                description="Number of active requests",
                alert_thresholds={
                    AlertLevel.WARNING: 100,
                    AlertLevel.ERROR: 200,
                    AlertLevel.CRITICAL: 500
                }
            ),
            "app.requests.duration": MetricConfig(
                metric_type=MetricType.HISTOGRAM,
                unit="seconds",
                description="Request duration",
                enable_percentiles=True,
                alert_thresholds={
                    AlertLevel.WARNING: 5.0,
                    AlertLevel.ERROR: 10.0,
                    AlertLevel.CRITICAL: 30.0
                }
            ),
            "app.requests.rate": MetricConfig(
                metric_type=MetricType.RATE,
                unit="requests/second",
                description="Request rate",
                alert_thresholds={
                    AlertLevel.WARNING: 50.0,
                    AlertLevel.ERROR: 100.0
                }
            ),

            # LLM metrics
            "llm.inference.duration": MetricConfig(
                metric_type=MetricType.HISTOGRAM,
                unit="seconds",
                description="LLM inference duration",
                enable_percentiles=True,
                alert_thresholds={
                    AlertLevel.WARNING: 10.0,
                    AlertLevel.ERROR: 30.0,
                    AlertLevel.CRITICAL: 60.0
                }
            ),
            "llm.tokens.generated": MetricConfig(
                metric_type=MetricType.COUNTER,
                unit="tokens",
                description="Total tokens generated"
            ),
            "llm.memory.usage": MetricConfig(
                metric_type=MetricType.GAUGE,
                unit="MB",
                description="LLM memory usage",
                alert_thresholds={
                    AlertLevel.WARNING: 12000,  # 12GB
                    AlertLevel.ERROR: 14000,    # 14GB
                    AlertLevel.CRITICAL: 15000  # 15GB
                }
            ),

            # Database metrics
            "db.connections.active": MetricConfig(
                metric_type=MetricType.GAUGE,
                unit="count",
                description="Active database connections",
                alert_thresholds={
                    AlertLevel.WARNING: 15,
                    AlertLevel.ERROR: 18,
                    AlertLevel.CRITICAL: 20
                }
            ),
            "db.query.duration": MetricConfig(
                metric_type=MetricType.HISTOGRAM,
                unit="seconds",
                description="Database query duration",
                enable_percentiles=True,
                alert_thresholds={
                    AlertLevel.WARNING: 1.0,
                    AlertLevel.ERROR: 5.0,
                    AlertLevel.CRITICAL: 10.0
                }
            ),

            # Vector database metrics
            "vector.search.duration": MetricConfig(
                metric_type=MetricType.HISTOGRAM,
                unit="seconds",
                description="Vector search duration",
                enable_percentiles=True
            ),
            "vector.index.size": MetricConfig(
                metric_type=MetricType.GAUGE,
                unit="count",
                description="Number of vectors in index"
            ),

            # Cache metrics
            "cache.hit_rate": MetricConfig(
                metric_type=MetricType.GAUGE,
                unit="percent",
                description="Cache hit rate",
                alert_thresholds={
                    AlertLevel.WARNING: 70.0,  # Warning if hit rate drops below 70%
                    AlertLevel.ERROR: 50.0
                }
            ),
            "cache.memory.usage": MetricConfig(
                metric_type=MetricType.GAUGE,
                unit="MB",
                description="Cache memory usage"
            )
        })

        # Try to initialize GPU monitoring
        self._initialize_gpu_monitoring()

    def _initialize_gpu_monitoring(self) -> None:
        """Initialize GPU monitoring if available."""
        try:
            import GPUtil
            self.gpu_available = True

            # Add GPU metrics
            self.metric_configs.update({
                "gpu.utilization": MetricConfig(
                    metric_type=MetricType.GAUGE,
                    unit="percent",
                    description="GPU utilization",
                    alert_thresholds={
                        AlertLevel.WARNING: 90.0,
                        AlertLevel.ERROR: 95.0,
                        AlertLevel.CRITICAL: 99.0
                    }
                ),
                "gpu.memory.usage": MetricConfig(
                    metric_type=MetricType.GAUGE,
                    unit="percent",
                    description="GPU memory usage",
                    alert_thresholds={
                        AlertLevel.WARNING: 85.0,
                        AlertLevel.ERROR: 95.0,
                        AlertLevel.CRITICAL: 98.0
                    }
                ),
                "gpu.temperature": MetricConfig(
                    metric_type=MetricType.GAUGE,
                    unit="celsius",
                    description="GPU temperature",
                    alert_thresholds={
                        AlertLevel.WARNING: 80.0,
                        AlertLevel.ERROR: 85.0,
                        AlertLevel.CRITICAL: 90.0
                    }
                )
            })

            self.logger.info("GPU monitoring enabled")

        except ImportError:
            self.logger.info("GPU monitoring not available (GPUtil not installed)")

    async def initialize(self) -> None:
        """Initialize performance monitoring."""
        self.logger.info("Initializing performance monitor")

        # Start monitoring task
        self.monitoring_task = asyncio.create_task(self._monitoring_loop())

        # Start alert processing task
        asyncio.create_task(self._alert_processing_loop())

        self.logger.info("Performance monitor initialized")

    def record_metric(
        self,
        name: str,
        value: float,
        tags: Optional[Dict[str, str]] = None,
        timestamp: Optional[float] = None
    ) -> None:
        """
        Record a metric value.

        Args:
            name: Metric name
            value: Metric value
            tags: Optional tags for the metric
            timestamp: Optional timestamp (defaults to current time)
        """
        if name not in self.metric_configs:
            self.logger.warning(f"Unknown metric: {name}")
            return

        config = self.metric_configs[name]

        # Sample rate check
        if config.sample_rate < 1.0:
            import random
            if random.random() > config.sample_rate:
                return

        timestamp = timestamp or time.time()
        tags = tags or {}

        # Create metric point
        point = MetricPoint(
            timestamp=timestamp,
            value=value,
            tags=tags
        )

        # Store in appropriate structure based on metric type
        if config.metric_type in [MetricType.COUNTER, MetricType.GAUGE]:
            self.metrics[name].append(point)
        elif config.metric_type == MetricType.HISTOGRAM:
            self.metrics[name].append(point)
        elif config.metric_type == MetricType.TIMER:
            self.metrics[name].append(point)
        elif config.metric_type == MetricType.RATE:
            self.metrics[name].append(point)

        # Check for alerts
        self._check_alerts(name, value, config)

    def _check_alerts(self, metric_name: str, value: float, config: MetricConfig) -> None:
        """Check if metric value triggers any alerts."""
        for level, threshold in config.alert_thresholds.items():
            alert_key = f"{metric_name}:{level.value}"

            if value >= threshold:
                # Trigger alert if not already active
                if alert_key not in self.active_alerts:
                    alert = Alert(
                        metric_name=metric_name,
                        level=level,
                        message=f"{metric_name} exceeded {level.value} threshold: {value:.2f} >= {threshold:.2f}",
                        value=value,
                        threshold=threshold,
                        timestamp=time.time()
                    )

                    self.active_alerts[alert_key] = alert
                    self.alert_history.append(alert)

                    # Trigger alert callbacks
                    asyncio.create_task(self._trigger_alert_callbacks(alert))

                    self.logger.warning(f"ALERT [{level.value.upper()}]: {alert.message}")

            else:
                # Resolve alert if it was active
                if alert_key in self.active_alerts:
                    alert = self.active_alerts[alert_key]
                    alert.resolved = True

                    resolve_message = f"{metric_name} returned to normal: {value:.2f} < {threshold:.2f}"
                    self.logger.info(f"RESOLVED: {resolve_message}")

                    del self.active_alerts[alert_key]

    async def _trigger_alert_callbacks(self, alert: Alert) -> None:
        """Trigger registered alert callbacks."""
        for callback in self.alert_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(alert)
                else:
                    callback(alert)
            except Exception as e:
                self.logger.error(f"Alert callback error: {e}")

    def register_alert_callback(self, callback: Callable) -> None:
        """Register a callback for alert notifications."""
        self.alert_callbacks.append(callback)

    async def _monitoring_loop(self) -> None:
        """Main monitoring loop for system metrics."""
        while True:
            try:
                await self._collect_system_metrics()
                await asyncio.sleep(self.monitoring_interval)
            except Exception as e:
                self.logger.error(f"Monitoring loop error: {e}")
                await asyncio.sleep(5)

    async def _collect_system_metrics(self) -> None:
        """Collect system performance metrics."""
        current_time = time.time()

        # CPU metrics
        cpu_percent = self.process.cpu_percent()
        self.record_metric("system.cpu.usage", cpu_percent, timestamp=current_time)

        # Memory metrics
        memory_info = self.process.memory_info()
        memory_percent = self.process.memory_percent()
        self.record_metric("system.memory.usage", memory_percent, timestamp=current_time)

        # System load average
        if hasattr(psutil, 'getloadavg'):
            load_avg = psutil.getloadavg()[0]  # 1-minute load average
            self.record_metric("system.load.average", load_avg, timestamp=current_time)

        # Disk usage
        disk_usage = psutil.disk_usage('/').percent
        self.record_metric("system.disk.usage", disk_usage, timestamp=current_time)

        # Active requests
        with self.request_lock:
            self.record_metric("app.requests.active", self.active_requests, timestamp=current_time)

        # Request rate calculation
        recent_requests = [t for t in self.request_times if current_time - t < 60]  # Last minute
        request_rate = len(recent_requests) / 60.0
        self.record_metric("app.requests.rate", request_rate, timestamp=current_time)

        # GPU metrics (if available)
        if self.gpu_available:
            await self._collect_gpu_metrics(current_time)

    async def _collect_gpu_metrics(self, timestamp: float) -> None:
        """Collect GPU performance metrics."""
        try:
            import GPUtil
            gpus = GPUtil.getGPUs()

            for i, gpu in enumerate(gpus):
                tags = {"gpu_id": str(i), "gpu_name": gpu.name}

                self.record_metric(
                    "gpu.utilization",
                    gpu.load * 100,
                    tags=tags,
                    timestamp=timestamp
                )

                self.record_metric(
                    "gpu.memory.usage",
                    gpu.memoryUtil * 100,
                    tags=tags,
                    timestamp=timestamp
                )

                self.record_metric(
                    "gpu.temperature",
                    gpu.temperature,
                    tags=tags,
                    timestamp=timestamp
                )

        except Exception as e:
            self.logger.error(f"GPU metrics collection error: {e}")

    async def _alert_processing_loop(self) -> None:
        """Process and manage alerts."""
        while True:
            try:
                await asyncio.sleep(30)  # Check every 30 seconds

                # Clean up old metric data
                await self._cleanup_old_metrics()

                # Check for pattern-based alerts
                await self._check_pattern_alerts()

            except Exception as e:
                self.logger.error(f"Alert processing error: {e}")

    async def _cleanup_old_metrics(self) -> None:
        """Clean up old metric data to prevent memory leaks."""
        current_time = time.time()

        for metric_name, points in self.metrics.items():
            config = self.metric_configs.get(metric_name)
            if not config:
                continue

            # Remove points older than retention period
            cutoff_time = current_time - config.retention_period

            # Remove old points from the left side of deque
            while points and points[0].timestamp < cutoff_time:
                points.popleft()

    async def _check_pattern_alerts(self) -> None:
        """Check for pattern-based alerts (trends, anomalies)."""
        # Example: Check for consistently high CPU usage
        cpu_points = self.metrics.get("system.cpu.usage", deque())
        if len(cpu_points) >= 6:  # At least 6 data points (1 minute at 10s intervals)
            recent_cpu = [p.value for p in list(cpu_points)[-6:]]
            if all(cpu > 90 for cpu in recent_cpu):
                alert_key = "pattern:high_cpu_sustained"
                if alert_key not in self.active_alerts:
                    alert = Alert(
                        metric_name="system.cpu.usage",
                        level=AlertLevel.ERROR,
                        message="Sustained high CPU usage detected for over 1 minute",
                        value=statistics.mean(recent_cpu),
                        threshold=90.0,
                        timestamp=time.time()
                    )
                    self.active_alerts[alert_key] = alert
                    await self._trigger_alert_callbacks(alert)

    def get_metric_stats(self, metric_name: str, window_seconds: int = 300) -> Dict[str, Any]:
        """
        Get statistics for a metric over a time window.

        Args:
            metric_name: Name of the metric
            window_seconds: Time window in seconds

        Returns:
            Dictionary with metric statistics
        """
        if metric_name not in self.metrics:
            return {}

        current_time = time.time()
        cutoff_time = current_time - window_seconds

        # Get points within window
        points = [
            p for p in self.metrics[metric_name]
            if p.timestamp >= cutoff_time
        ]

        if not points:
            return {"count": 0}

        values = [p.value for p in points]
        config = self.metric_configs.get(metric_name, MetricConfig(MetricType.GAUGE, "", ""))

        stats = {
            "count": len(values),
            "latest": values[-1] if values else None,
            "min": min(values),
            "max": max(values),
            "avg": statistics.mean(values),
            "window_seconds": window_seconds
        }

        # Add percentiles for histogram metrics
        if config.enable_percentiles and len(values) > 1:
            stats.update({
                "p50": statistics.median(values),
                "p95": self._percentile(values, 95),
                "p99": self._percentile(values, 99)
            })

        return stats

    def _percentile(self, values: List[float], percentile: int) -> float:
        """Calculate percentile of values."""
        sorted_values = sorted(values)
        index = int((percentile / 100.0) * len(sorted_values))
        index = min(index, len(sorted_values) - 1)
        return sorted_values[index]

    async def get_system_overview(self) -> Dict[str, Any]:
        """Get comprehensive system overview."""
        overview = {
            "timestamp": time.time(),
            "system": {},
            "application": {},
            "alerts": {
                "active": len(self.active_alerts),
                "total_history": len(self.alert_history)
            }
        }

        # System metrics (last 5 minutes)
        system_metrics = [
            "system.cpu.usage",
            "system.memory.usage",
            "system.disk.usage",
            "system.load.average"
        ]

        for metric in system_metrics:
            stats = self.get_metric_stats(metric, 300)
            if stats:
                overview["system"][metric.split(".")[-1]] = stats

        # Application metrics
        app_metrics = [
            "app.requests.active",
            "app.requests.duration",
            "app.requests.rate"
        ]

        for metric in app_metrics:
            stats = self.get_metric_stats(metric, 300)
            if stats:
                overview["application"][metric.split(".")[-1]] = stats

        # GPU metrics (if available)
        if self.gpu_available:
            overview["gpu"] = {}
            gpu_metrics = ["gpu.utilization", "gpu.memory.usage", "gpu.temperature"]
            for metric in gpu_metrics:
                stats = self.get_metric_stats(metric, 300)
                if stats:
                    overview["gpu"][metric.split(".")[-1]] = stats

        return overview

    async def get_alerts(self, include_resolved: bool = False) -> Dict[str, Any]:
        """
        Get current alerts and alert history.

        Args:
            include_resolved: Whether to include resolved alerts

        Returns:
            Dictionary with alert information
        """
        alerts = {
            "active_alerts": list(self.active_alerts.values()),
            "alert_counts": defaultdict(int),
            "recent_history": []
        }

        # Count alerts by level
        for alert in self.active_alerts.values():
            alerts["alert_counts"][alert.level.value] += 1

        # Recent alert history (last hour)
        current_time = time.time()
        one_hour_ago = current_time - 3600

        recent_alerts = [
            alert for alert in self.alert_history
            if alert.timestamp >= one_hour_ago and (include_resolved or not alert.resolved)
        ]

        alerts["recent_history"] = recent_alerts[-20:]  # Last 20 alerts

        return alerts

    # Context manager for request timing
    class RequestTimer:
        """Context manager for timing requests."""

        def __init__(self, monitor: 'PerformanceMonitor', tags: Optional[Dict[str, str]] = None):
            self.monitor = monitor
            self.tags = tags or {}
            self.start_time = None

        def __enter__(self):
            self.start_time = time.time()
            with self.monitor.request_lock:
                self.monitor.active_requests += 1
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            if self.start_time:
                duration = time.time() - self.start_time
                self.monitor.record_metric("app.requests.duration", duration, tags=self.tags)

                with self.monitor.request_lock:
                    self.monitor.active_requests -= 1
                    self.monitor.request_times.append(time.time())

    def time_request(self, tags: Optional[Dict[str, str]] = None) -> RequestTimer:
        """Create a request timer context manager."""
        return self.RequestTimer(self, tags)

    async def export_metrics(self, format_type: str = "prometheus") -> str:
        """
        Export metrics in various formats.

        Args:
            format_type: Export format (prometheus, json, csv)

        Returns:
            Formatted metrics string
        """
        if format_type == "json":
            export_data = {}
            for metric_name in self.metrics:
                export_data[metric_name] = self.get_metric_stats(metric_name)
            return json.dumps(export_data, indent=2)

        elif format_type == "prometheus":
            lines = []
            for metric_name, config in self.metric_configs.items():
                # Add metric help
                lines.append(f"# HELP {metric_name} {config.description}")
                lines.append(f"# TYPE {metric_name} {config.metric_type.value}")

                # Get latest value
                stats = self.get_metric_stats(metric_name, 60)
                if stats and "latest" in stats:
                    lines.append(f"{metric_name} {stats['latest']}")

            return "\n".join(lines)

        else:
            raise ValueError(f"Unsupported export format: {format_type}")

    async def cleanup(self) -> None:
        """Clean up monitoring resources."""
        if self.monitoring_task:
            self.monitoring_task.cancel()

        # Clear all metrics
        self.metrics.clear()
        self.active_alerts.clear()
        self.alert_history.clear()

        self.logger.info("Performance monitor cleaned up")