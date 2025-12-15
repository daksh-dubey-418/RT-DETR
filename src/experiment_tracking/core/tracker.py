"""
Experiment Tracker - Core Interface for MLflow

Modern, environment-aware experiment tracking for RT-DETR training.
Refactored from the old MLflowTracker for better maintainability.
"""

import mlflow
import torch
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
import json
import datetime

from ..config.settings import get_settings
from ..config.constants import (
    ARTIFACT_PATH_CHECKPOINTS,
    ARTIFACT_PATH_CONFIGS,
    ARTIFACT_PATH_LOGS,
    ARTIFACT_PATH_ARTIFACTS,
)
from ..metadata.model_info import ModelVersionInfo, generate_run_name
from ..utils.metrics import MetricOrganizer
from ..utils.safe_client import get_safe_client


class ExperimentTracker:
    """
    Experiment tracking interface for MLflow.
    
    Features:
    - Environment-based configuration via .env
    - Organized metric logging by category
    - Best model tracking
    - Comprehensive artifact management
    """
    
    def __init__(
        self,
        tracking_uri: Optional[str] = None,
        experiment_name: Optional[str] = None,
        run_name: Optional[str] = None,
        model_version_info: Optional[ModelVersionInfo] = None,
        tags: Optional[Dict[str, str]] = None,
        enable_tracking: bool = True
    ):
        """
        Initialize experiment tracker.
        
        Args:
            tracking_uri: MLflow server URI (overrides .env if provided)
            experiment_name: Experiment name (overrides .env if provided)
            run_name: Optional custom run name
            model_version_info: Model version information
            tags: Additional tags for the run
            enable_tracking: Whether to enable MLflow tracking
        """
        # Load settings from .env
        settings = get_settings()
        
        # Configuration (CLI args override .env)
        self.tracking_uri = tracking_uri or settings.tracking_uri
        self.experiment_name = experiment_name or settings.experiment_name
        self.artifact_root = settings.artifact_root
        self.run_name = run_name
        self.tags = tags or {}
        self.enable_tracking = enable_tracking
        
        # Model version info
        self.model_version_info = model_version_info or ModelVersionInfo()
        
        # Tracking state
        self.run_id = None
        self.experiment_id = None
        self.best_metric_value = -1.0
        self.best_epoch = -1
        
        if self.enable_tracking:
            self._setup_mlflow()
    
    def _setup_mlflow(self):
        """Setup MLflow tracking server and experiment"""
        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            
            # Set or create experiment
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                self.experiment_id = mlflow.create_experiment(
                    self.experiment_name,
                    artifact_location=self.artifact_root
                )
            else:
                self.experiment_id = experiment.experiment_id
            
            mlflow.set_experiment(self.experiment_name)
            
            print(f"✓ MLflow tracking URI: {self.tracking_uri}")
            print(f"✓ MLflow experiment: {self.experiment_name}")
            
        except Exception as e:
            print(f"⚠ Warning: Failed to setup MLflow: {e}")
            self.enable_tracking = False
    
    def start_run(self, run_name: Optional[str] = None) -> Optional[mlflow.ActiveRun]:
        """
        Start MLflow run with proper naming and tagging.
        
        Args:
            run_name: Optional custom run name
            
        Returns:
            MLflow active run object
        """
        if not self.enable_tracking:
            return None
        
        # Generate run name if not provided
        if run_name is None and self.run_name is None:
            run_name = generate_run_name(
                model_name=self.model_version_info.model_name,
                backbone=self.model_version_info.backbone,
                dataset_name="polyp"
            )
        else:
            run_name = run_name or self.run_name
        
        # Prepare tags
        tags = {
            "mlflow.runName": run_name,
            "training.framework": "PyTorch",
            "training.task": "object_detection",
            **self.model_version_info.to_dict(),
            **self.tags
        }
        
        try:
            run = mlflow.start_run(run_name=run_name, tags=tags)
            self.run_id = run.info.run_id
            
            # Initialize safe client for this run
            safe_client = get_safe_client()
            safe_client.set_run(self.run_id)
            
            print(f"✓ MLflow run started: {run_name}")
            print(f"  Run ID: {self.run_id}")
            
            return run
            
        except Exception as e:
            print(f"⚠ Warning: Failed to start MLflow run: {e}")
            self.enable_tracking = False
            return None
    
    def log_params(self, params: Dict[str, Any]):
        """
        Log parameters to MLflow.
        
        Args:
            params: Dictionary of parameters
        """
        if not self.enable_tracking or mlflow.active_run() is None:
            return
        
        try:
            # Flatten nested dictionaries
            flat_params = self._flatten_dict(params)
            
            # MLflow has a limit on param value length (500 chars)
            logged_count = 0
            skipped_count = 0
            
            for key, value in flat_params.items():
                try:
                    str_value = str(value)
                    if len(str_value) > 500:
                        str_value = str_value[:497] + "..."
                    mlflow.log_param(key, str_value)
                    logged_count += 1
                except mlflow.exceptions.MlflowException as e:
                    # Skip if parameter already exists
                    if "already logged" in str(e).lower():
                        skipped_count += 1
                    else:
                        raise
            
            if logged_count > 0:
                print(f"✓ Logged {logged_count} parameters to MLflow")
            if skipped_count > 0:
                print(f"  (Skipped {skipped_count} already-logged parameters)")
            
        except Exception as e:
            print(f"⚠ Warning: Failed to log params: {e}")
    
    def log_training_metrics(
        self,
        metrics: Dict[str, float],
        epoch: int,
        use_groups: bool = True
    ):
        """
        Log training metrics with proper organization.
        
        Args:
            metrics: Dictionary of metric names and values
            epoch: Current epoch number
            use_groups: Whether to organize metrics by groups
        """
        if not self.enable_tracking or mlflow.active_run() is None:
            return
        
        try:
            from ..utils.metrics import MetricOrganizer
            
            organized_metrics = MetricOrganizer.organize_metrics(
                metrics, prefix="train", use_groups=use_groups
            )
            
            # Add timestamp to avoid SQLite UNIQUE constraint violations
            self._log_metrics_safe(organized_metrics, step=epoch)
            
        except Exception as e:
            print(f"⚠ Warning: Failed to log training metrics: {e}")
    
    def log_validation_metrics(
        self,
        metrics: Dict[str, float],
        epoch: int,
        use_groups: bool = True
    ):
        """
        Log validation metrics with proper organization.
        
        Args:
            metrics: Dictionary of metric names and values
            epoch: Current epoch number
            use_groups: Whether to organize metrics by groups
        """
        if not self.enable_tracking or mlflow.active_run() is None:
            return
        
        try:
            organized_metrics = MetricOrganizer.organize_metrics(
                metrics,
                prefix="val",
                use_groups=use_groups
            )
            
            # Add timestamp to avoid SQLite UNIQUE constraint violations
            self._log_metrics_safe(organized_metrics, step=epoch)
            
        except Exception as e:
            print(f"⚠ Warning: Failed to log validation metrics: {e}")
    
    def log_learning_rates(
        self,
        optimizer: torch.optim.Optimizer,
        epoch: int
    ):
        """
        Log learning rates for all parameter groups.
        
        Args:
            optimizer: PyTorch optimizer
            epoch: Current epoch number
        """
        if not self.enable_tracking or mlflow.active_run() is None:
            return
        
        try:
            from ..config.constants import PARAM_GROUP_NAMES
            
            lr_metrics = {}
            for idx, param_group in enumerate(optimizer.param_groups):
                group_name = PARAM_GROUP_NAMES.get(idx, f"group_{idx}")
                lr_metrics[f"train/learning_rates/{group_name}"] = param_group['lr']
            
            # Add timestamp to avoid SQLite UNIQUE constraint violations
            self._log_metrics_safe(lr_metrics, step=epoch)
            
        except Exception as e:
            print(f"⚠ Warning: Failed to log learning rates: {e}")
    
    def log_coco_metrics(
        self,
        coco_metrics: List[float],
        epoch: int,
        prefix: str = "val"
    ):
        """
        Log COCO evaluation metrics with proper naming.
        
        Args:
            coco_metrics: List of COCO metric values
            epoch: Current epoch number
            prefix: Metric prefix (val/test)
        """
        if not self.enable_tracking or mlflow.active_run() is None:
            return
        
        try:
            from ..config.constants import COCO_METRIC_NAMES
            
            metric_names = list(COCO_METRIC_NAMES.keys())
            display_names = list(COCO_METRIC_NAMES.values())
            
            organized = {}
            for name, display_name, value in zip(metric_names, display_names, coco_metrics):
                if value > -1.0:  # Only log valid metrics
                    organized[f"{prefix}/scores/{display_name}"] = value
            
            # Add timestamp to avoid SQLite UNIQUE constraint violations
            self._log_metrics_safe(organized, step=epoch)
            
        except Exception as e:
            print(f"⚠ Warning: Failed to log COCO metrics: {e}")
    
    def log_best_model(
        self,
        metric_value: float,
        epoch: int,
        checkpoint_path: Optional[Path] = None
    ):
        """
        Track and log best model information.
        
        Args:
            metric_value: Current metric value (e.g., AP)
            epoch: Current epoch number
            checkpoint_path: Path to checkpoint file
        """
        if not self.enable_tracking or mlflow.active_run() is None:
            return
        
        try:
            if metric_value > self.best_metric_value:
                self.best_metric_value = metric_value
                self.best_epoch = epoch
                
                # ROOT FIX: Don't log best/epoch metrics at epoch 0
                # Model registration happens at step 0 and causes UNIQUE constraint violations
                if epoch > 0:
                    self._log_metrics_safe({
                        "best/metric_value": metric_value,
                        "best/epoch": float(epoch)
                    }, step=epoch)
                    print(f"✓ New best model at epoch {epoch}: {metric_value:.4f}")
                else:
                    print(f"✓ Best model tracked at epoch {epoch}: {metric_value:.4f} (MLflow logging skipped to avoid registration conflict)")
                
                # Log checkpoint if provided
                if checkpoint_path and checkpoint_path.exists():
                    mlflow.log_artifact(
                        str(checkpoint_path),
                        artifact_path=f"{ARTIFACT_PATH_CHECKPOINTS}/best"
                    )
                
        except Exception as e:
            print(f"⚠ Warning: Failed to log best model: {e}")
    
    def log_artifacts(
        self,
        artifact_path: Path,
        artifact_type: str = "general"
    ):
        """
        Log artifacts to MLflow with organization.
        
        Args:
            artifact_path: Path to artifact file or directory
            artifact_type: Type of artifact (checkpoints/configs/logs/etc.)
        """
        if not self.enable_tracking or mlflow.active_run() is None:
            return
        
        try:
            if artifact_path.exists():
                mlflow.log_artifact(
                    str(artifact_path),
                    artifact_path=f"{ARTIFACT_PATH_ARTIFACTS}/{artifact_type}"
                )
                print(f"✓ Logged artifact: {artifact_path.name}")
            else:
                print(f"⚠ Warning: Artifact not found: {artifact_path}")
                
        except Exception as e:
            print(f"⚠ Warning: Failed to log artifact: {e}")
    
    def log_model_checkpoint(
        self,
        checkpoint_path: Path,
        checkpoint_type: str = "latest"
    ):
        """
        Log model checkpoint with proper organization.
        
        Args:
            checkpoint_path: Path to checkpoint file
            checkpoint_type: Type of checkpoint (latest/best/epoch_N)
        """
        if not self.enable_tracking or mlflow.active_run() is None:
            return
        
        try:
            if checkpoint_path.exists():
                mlflow.log_artifact(
                    str(checkpoint_path),
                    artifact_path=f"{ARTIFACT_PATH_CHECKPOINTS}/{checkpoint_type}"
                )
                
        except Exception as e:
            print(f"⚠ Warning: Failed to log checkpoint: {e}")
    
    def end_run(self, status: str = "FINISHED"):
        """
        End MLflow run with status.
        
        Args:
            status: Run status (FINISHED/FAILED/KILLED)
        """
        if not self.enable_tracking or mlflow.active_run() is None:
            return
        
        try:
            mlflow.end_run(status=status)
            print(f"✓ MLflow run ended with status: {status}")
            
        except Exception as e:
            print(f"⚠ Warning: Failed to end run: {e}")
    
    def _flatten_dict(
        self,
        d: Dict[str, Any],
        parent_key: str = '',
        sep: str = '.'
    ) -> Dict[str, Any]:
        """
        Flatten nested dictionary.
        
        Args:
            d: Dictionary to flatten
            parent_key: Parent key for recursion
            sep: Separator for nested keys
            
        Returns:
            Flattened dictionary
        """
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        
        return dict(items)
    
    def save_run_info(self, output_dir: Path):
        """
        Save run information to file for reference.
        
        Args:
            output_dir: Output directory
        """
        if not self.enable_tracking or self.run_id is None:
            return
        
        try:
            run_info = {
                "run_id": self.run_id,
                "experiment_id": self.experiment_id,
                "experiment_name": self.experiment_name,
                "tracking_uri": self.tracking_uri,
                "timestamp": datetime.datetime.now().isoformat(),
                "best_metric": self.best_metric_value,
                "best_epoch": self.best_epoch
            }
            
            output_dir.mkdir(parents=True, exist_ok=True)
            info_file = output_dir / "mlflow_run_info.json"
            
            with open(info_file, 'w') as f:
                json.dump(run_info, f, indent=2)
            
            print(f"✓ Run info saved to: {info_file}")
            
        except Exception as e:
            print(f"⚠ Warning: Failed to save run info: {e}")
    
    def _log_metrics_safe(self, metrics: Dict[str, float], step: int):
        """
        Safely log metrics with built-in deduplication.
        
        Uses SafeMLflowClient to prevent duplicate (key, step, value) logging,
        which causes SQLite UNIQUE constraint violations.
        
        This is the ROOT FIX for the registration issue.
        
        Args:
            metrics: Dictionary of metrics to log
            step: Step number
        """
        if not metrics:
            return
        
        try:
            safe_client = get_safe_client()
            results = safe_client.log_metrics(metrics, step=step)
            
            # Count logged vs skipped
            logged_count = sum(1 for v in results.values() if v)
            skipped_count = sum(1 for v in results.values() if not v)
            
            if skipped_count > 0:
                print(f"  (Skipped {skipped_count} duplicate metrics)")
                    
        except Exception as e:
            # Only warn if it's not a duplicate error (which we're trying to prevent)
            if "UNIQUE constraint" not in str(e):
                print(f"⚠ Warning: Failed to log metrics: {e}")
