"""
Visualization Module for MLflow

Native MLflow visualization using mlflow.log_figure().
Charts appear directly in MLflow UI under Artifacts tab.
"""

from .mlflow_native import MLflowVisualizer

# Legacy exports for compatibility
from .metric_plots import MetricVisualizer, SystemMetricsVisualizer

__all__ = [
    'MLflowVisualizer',       # NEW: Native MLflow integration
    'MetricVisualizer',       # Legacy: For standalone use
    'SystemMetricsVisualizer',  # Legacy: For standalone use
]
