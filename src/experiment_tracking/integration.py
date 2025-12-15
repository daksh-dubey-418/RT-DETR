"""
Integration helpers for production MLflow enhancements.

Provides easy integration of:
- Checkpoint cleanup
- Visualization generation
- Metric organization

Usage in training script:
    from src.experiment_tracking.integration import (
        cleanup_and_log,
        create_training_visualizations
    )
"""

from pathlib import Path
from typing import Dict, Any, Optional
import mlflow

from ..utils.checkpoint_manager import CheckpointManager,cleanup_checkpoints
from ..visualization.metric_plots import MetricVisualizer


def cleanup_and_log_checkpoints(
    output_dir: Path,
    mlflow_tracker=None,
    dry_run: bool = False
) -> Dict[str, Any]:
    """
    Clean up checkpoints and log summary to MLflow.
    
    Args:
        output_dir: Training output directory
        mlflow_tracker: ExperimentTracker instance (optional)
        dry_run: If True, simulate without deleting
        
    Returns:
        Cleanup statistics
    """
    # Perform cleanup
    stats = cleanup_checkpoints(output_dir, dry_run=dry_run, verbose=True)
    
    # Log to MLflow if tracker available
    if mlflow_tracker and mlflow.active_run():
        summary = CheckpointManager(output_dir).get_cleanup_summary()
        
        # Log as metrics (for tracking across runs)
        mlflow.log_metrics({
            k: v for k, v in summary.items()
            if isinstance(v, (int, float))
        })
        
        # Log detailed stats as JSON artifact
        import json
        import tempfile
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(stats, f, indent=2)
            temp_path = f.name
        
        mlflow.log_artifact(temp_path, artifact_path="cleanup")
        
        print("✓ Checkpoint cleanup summary logged to MLflow")
    
    return stats


def create_and_log_training_visualization(
    epochs: list,
    losses: Dict[str, list],
    metrics: Dict[str, list],
    output_dir: Path,
    mlflow_tracker=None
):
    """
    Create and log lightweight training visualizations.
    
    Args:
        epochs: List of epoch numbers
        losses: Dict of loss curves {name: values}
        metrics: Dict of metric curves {name: values}
        output_dir: Directory to save HTML files
        mlflow_tracker: ExperimentTracker instance (optional)
    """
    viz_dir = Path(output_dir) / "visualizations"
    viz_dir.mkdir(exist_ok=True)
    
    # Create loss plot
    if losses:
        loss_fig = MetricVisualizer.create_training_loss_plot(
            epochs=epochs,
            losses=losses,
            title="Training Losses"
        )
        loss_path = viz_dir / "training_losses.html"
        MetricVisualizer.save_figure_lightweight(loss_fig, loss_path)
        
        # Log to MLflow
        if mlflow_tracker and mlflow.active_run():
            mlflow.log_artifact(str(loss_path), artifact_path="visualizations")
            print(f"✓ Loss visualization logged ({loss_path.stat().st_size / 1024:.1f}KB)")
    
    # Create metrics plot
    if metrics:
        metrics_fig = MetricVisualizer.create_metrics_comparison(
            epochs=epochs,
            metrics=metrics,
            title="Model Performance Metrics"
        )
        metrics_path = viz_dir / "performance_metrics.html"
        MetricVisualizer.save_figure_lightweight(metrics_fig, metrics_path)
        
        # Log to MLflow
        if mlflow_tracker and mlflow.active_run():
            mlflow.log_artifact(str(metrics_path), artifact_path="visualizations")
            print(f"✓ Metrics visualization logged ({metrics_path.stat().st_size / 1024:.1f}KB)")


# Export for easy access
__all__ = [
    'cleanup_and_log_checkpoints',
    'create_and_log_training_visualization',
]
