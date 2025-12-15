"""
Base Gate Abstract Class

Provides common interface and functionality for all safety gates.
"""

import time
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
from datetime import datetime

from .gate_result import GateResult
from .gate_config import GateConfig


class BaseGate(ABC):
    """Abstract base class for all safety gates"""
    
    def __init__(
        self,
        config: GateConfig,
        mlflow_tracker: Optional[Any] = None
    ):
        """
        Initialize gate
        
        Args:
            config: Gate configuration
            mlflow_tracker: MLflow tracker for logging (optional)
        """
        self.config = config
        self.mlflow_tracker = mlflow_tracker
        self.gate_name = self.__class__.__name__
    
    @abstractmethod
    def validate(self, **kwargs) -> GateResult:
        """
        Execute gate validation
        
        Returns:
            GateResult with pass/fail status and diagnostics
        """
        pass
    
    def log_result(self, result: GateResult, step: int = 0):
        """
        Log gate result to MLflow
        
        Args:
            result: GateResult to log
            step: Step number for logging
        """
        if self.mlflow_tracker is None:
            return
        
        try:
            result.log_to_mlflow(self.mlflow_tracker, step=step)
        except Exception as e:
            print(f"⚠ Warning: Failed to log gate result: {e}")
    
    def _log_metrics(self, metrics: Dict[str, float], step: int = 0):
        """
        Log metrics to MLflow
        
        Args:
            metrics: Dictionary of metric names and values
            step: Step number for logging
        """
        if self.mlflow_tracker is None:
            return
        
        try:
            import mlflow
            if mlflow.active_run():
                mlflow.log_metrics(metrics, step=step)
        except Exception as e:
            print(f"⚠ Warning: Failed to log metrics: {e}")
    
    def _log_params(self, params: Dict[str, Any]):
        """
        Log parameters to MLflow
        
        Args:
            params: Dictionary of parameter names and values
        """
        if self.mlflow_tracker is None:
            return
        
        try:
            import mlflow
            if mlflow.active_run():
                for key, value in params.items():
                    try:
                        str_value = str(value)
                        if len(str_value) > 500:
                            str_value = str_value[:497] + "..."
                        mlflow.log_param(key, str_value)
                    except:
                        pass
        except Exception as e:
            print(f"⚠ Warning: Failed to log params: {e}")
    
    def _create_result(
        self,
        passed: bool,
        message: str,
        execution_time: float,
        diagnostics: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, float]] = None,
        failure_reason: Optional[str] = None
    ) -> GateResult:
        """
        Create a GateResult
        
        Args:
            passed: Whether gate passed
            message: Result message
            execution_time: Execution time in seconds
            diagnostics: Diagnostic information
            metrics: Metrics dictionary
            failure_reason: Reason for failure (if failed)
            
        Returns:
            GateResult instance
        """
        return GateResult(
            gate_name=self.gate_name,
            passed=passed,
            timestamp=datetime.now(),
            execution_time_seconds=execution_time,
            message=message,
            diagnostics=diagnostics or {},
            metrics=metrics or {},
            failure_reason=failure_reason
        )
    
    def _measure_time(self, func, *args, **kwargs):
        """
        Measure execution time of a function
        
        Args:
            func: Function to execute
            *args: Positional arguments
            **kwargs: Keyword arguments
            
        Returns:
            Tuple of (result, execution_time)
        """
        start_time = time.time()
        result = func(*args, **kwargs)
        execution_time = time.time() - start_time
        return result, execution_time
