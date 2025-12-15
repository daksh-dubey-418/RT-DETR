"""
Helper function to create unique run-based output directories.

This prevents output directory overrides between different training runs.
"""

from pathlib import Path
import datetime


def create_run_output_dir(base_output_dir: str, mlflow_tracker=None, run_name: str = None) -> str:
    """
    Create a unique output directory for this training run.
    
    Uses MLflow run_id  if available, otherwise uses timestamp + run_name.
    This prevents output directory overrides between runs.
    
    Args:
        base_output_dir: Base output directory from config
        mlflow_tracker: MLflow tracker instance (optional)
        run_name: Run name (optional)
        
    Returns:
        Unique output directory path
    """
    base_path = Path(base_output_dir)
    
    # Try to use MLflow run_id for unique directory name
    if mlflow_tracker and hasattr(mlflow_tracker, 'run_id') and mlflow_tracker.run_id:
        # Use first 8 characters of run_id (like git commits)
        run_suffix = mlflow_tracker.run_id[:8]
        unique_dir = base_path / f"run_{run_suffix}"
    else:
        # Fallback: use timestamp
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        if run_name:
            # Clean run name for filesystem
            clean_name = run_name.replace(' ', '_').replace('/', '-')
            unique_dir = base_path / f"{clean_name}_{timestamp}"
        else:
            unique_dir = base_path / f"run_{timestamp}"
    
    # Create directory
    unique_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"✓ Output directory: {unique_dir}")
    
    return str(unique_dir)
