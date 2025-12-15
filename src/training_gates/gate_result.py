"""
Gate Result Data Structure

Standardized result format for all safety gates.
"""

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, Any, Optional


@dataclass
class GateResult:
    """Result from gate validation"""
    
    gate_name: str
    passed: bool
    timestamp: datetime
    execution_time_seconds: float
    message: str
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    failure_reason: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging"""
        result = asdict(self)
        # Convert datetime to ISO format string
        result['timestamp'] = self.timestamp.isoformat()
        return result
    
    def to_json(self) -> str:
        """Convert to JSON string"""
        return json.dumps(self.to_dict(), indent=2)
    
    def log_to_mlflow(self, mlflow_tracker, step: int = 0, log_as_metrics: bool = False):
        """
        Log result to MLflow
        
        Args:
            mlflow_tracker: MLflowTracker instance
            step: Step number for logging
            log_as_metrics: If True, log gate results as metrics (visible in Metrics tab)
                           If False, only log as parameters (recommended - cleaner)
        """
        if mlflow_tracker is None:
            return
        
        try:
            import mlflow
            
            if mlflow.active_run() is None:
                return
            
            # Always log as parameters (for record keeping, not visible in Metrics tab)
            mlflow.log_param(f'gate.{self.gate_name}.status', 'PASSED' if self.passed else 'FAILED')
            mlflow.log_param(f'gate.{self.gate_name}.execution_time', f'{self.execution_time_seconds:.3f}s')
            
            # Log diagnostics as parameters
            if self.diagnostics:
                for key, value in self.diagnostics.items():
                    try:
                        param_key = f'gate.{self.gate_name}.{key}'
                        param_value = str(value)
                        if len(param_value) > 500:
                            param_value = param_value[:497] + "..."
                        mlflow.log_param(param_key, param_value)
                    except:
                        pass
            
            # Log failure reason if failed
            if not self.passed and self.failure_reason:
                try:
                    mlflow.log_param(
                        f'gate.{self.gate_name}.failure_reason',
                        self.failure_reason[:500]
                    )
                except:
                    pass
            
            # OPTIONAL: Log as metrics (only if explicitly requested)
            # By default (log_as_metrics=False), gates are NOT in Metrics tab
            if log_as_metrics:
                status_metric = {
                    f'gate/{self.gate_name}/status': 1.0 if self.passed else 0.0,
                    f'gate/{self.gate_name}/execution_time': self.execution_time_seconds
                }
                mlflow.log_metrics(status_metric, step=step)
                
                # Log gate-specific metrics
                if self.metrics:
                    gate_metrics = {
                        f'gate/{self.gate_name}/{k}': v 
                        for k, v in self.metrics.items()
                    }
                    mlflow.log_metrics(gate_metrics, step=step)
            
        except Exception as e:
            print(f"⚠ Warning: Failed to log gate result to MLflow: {e}")
    
    def __str__(self) -> str:
        """String representation"""
        status = "✓ PASSED" if self.passed else "✗ FAILED"
        return f"{status} - {self.gate_name}: {self.message}"
