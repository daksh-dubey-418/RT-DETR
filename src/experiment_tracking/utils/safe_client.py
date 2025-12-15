"""
MLflow Client Wrapper with Built-in Deduplication

This wrapper prevents SQLite UNIQUE constraint violations by tracking
logged metrics and avoiding duplicates.

ROOT FIX for: sqlite3.IntegrityError: UNIQUE constraint failed: 
metrics.key, metrics.timestamp, metrics.step, metrics.run_uuid, metrics.value, is_nan
"""

import mlflow
from typing import Dict, Optional, Set, Tuple
import time


class SafeMLflowClient:
    """
    MLflow client wrapper that prevents duplicate metric logging.
    
    Tracks all logged metrics by (key, step, value) to prevent
    SQLite UNIQUE constraint violations.
    """
    
    def __init__(self):
        self._logged_metrics: Set[Tuple[str, int, float]] = set()
        self._run_id: Optional[str] = None
    
    def reset(self):
        """Reset tracking for new run"""
        self._logged_metrics.clear()
        self._run_id = None
    
    def set_run(self, run_id: str):
        """Set current run ID"""
        if run_id != self._run_id:
            self._logged_metrics.clear()
            self._run_id = run_id
    
    def log_metric(self, key: str, value: float, step: int = 0) -> bool:
        """
        Log metric only if not already logged with same key, step, and value.
        
        Args:
            key: Metric name
            value: Metric value
            step: Step number
            
        Returns:
            True if logged, False if skipped (duplicate)
        """
        metric_signature = (key, step, value)
        
        if metric_signature in self._logged_metrics:
            # Skip duplicate
            return False
        
        try:
            mlflow.log_metric(key, value, step=step)
            self._logged_metrics.add(metric_signature)
            return True
        except Exception as e:
            # If it fails due to duplicate, track it anyway to prevent retries
            if "UNIQUE constraint" in str(e):
                self._logged_metrics.add(metric_signature)
            raise
    
    def log_metrics(self, metrics: Dict[str, float], step: int = 0) -> Dict[str, bool]:
        """
        Log multiple metrics, skipping duplicates.
        
        Args:
            metrics: Dictionary of metric names and values
            step: Step number
            
        Returns:
            Dictionary of metric names and whether they were logged
        """
        results = {}
        metrics_to_log = {}
        
        for key, value in metrics.items():
            metric_signature = (key, step, value)
            
            if metric_signature not in self._logged_metrics:
                metrics_to_log[key] = value
                results[key] = True
            else:
                results[key] = False  # Skipped duplicate
        
        if metrics_to_log:
            try:
                mlflow.log_metrics(metrics_to_log, step=step)
                # Track all successfully logged metrics
                for key, value in metrics_to_log.items():
                    self._logged_metrics.add((key, step, value))
            except Exception as e:
                if "UNIQUE constraint" in str(e):
                    # Track them anyway to prevent retries
                    for key, value in metrics_to_log.items():
                        self._logged_metrics.add((key, step, value))
                raise
        
        return results
    
    def get_stats(self) -> Dict[str, int]:
        """Get statistics about logged metrics"""
        return {
            "total_unique_metrics": len(self._logged_metrics),
            "run_id": self._run_id or "none"
        }


# Global instance
_safe_client = SafeMLflowClient()


def get_safe_client() -> SafeMLflowClient:
    """Get the global safe MLflow client"""
    return _safe_client
