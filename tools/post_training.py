"""
Post-Training Script: Generate Visualizations and Cleanup Checkpoints

Run this after training completes to:
1. Generate custom visualizations and log to MLflow
2. Cleanup intermediate checkpoints
3. Log cleanup summary

Usage:
    python post_training.py --output-dir output/baseline_test_4 --run-id <mlflow_run_id>
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.experiment_tracking.utils.checkpoint_manager import cleanup_checkpoints
from src.experiment_tracking.visualization import MetricVisualizer
import mlflow


def parse_args():
    parser = argparse.ArgumentParser(description='Post-training visualization and cleanup')
    parser.add_argument('--output-dir', type=str, required=True, help='Training output directory')
    parser.add_argument('--run-id', type=str, help='MLflow run ID (optional, for logging)')
    parser.add_argument('--mlflow-uri', type=str, default='http://localhost:5000')
    parser.add_argument('--dry-run', action='store_true', help='Dry run for cleanup (no deletion)')
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    
    if not output_dir.exists():
        print(f"✗ Directory not found: {output_dir}")
        return
    
    # ========== CHECKPOINT CLEANUP ==========
    print("\n" + "=" * 80)
    print("Cleaning Up Intermediate Checkpoints")
    print("=" * 80)
    
    try:
        cleanup_stats = cleanup_checkpoints(
            output_dir=output_dir,
            dry_run=args.dry_run,
            verbose=True
        )
        
        # Log to MLflow if run ID provided
        if args.run_id and cleanup_stats:
            mlflow.set_tracking_uri(args.mlflow_uri)
            
            with mlflow.start_run(run_id=args.run_id):
                mlflow.log_metrics({
                    'checkpoint_cleanup/deleted_count': cleanup_stats['deleted_count'],
                    'checkpoint_cleanup/kept_count': cleanup_stats['kept_count'],
                    'checkpoint_cleanup/storage_freed_mb': cleanup_stats['storage_freed_mb'],
                })
                print("✓ Cleanup summary logged to MLflow")
                
    except Exception as e:
        print(f"⚠ Warning: Checkpoint cleanup failed: {e}")
    
    # ========== VISUALIZATIONS ==========
    print("\n" + "=" * 80)
    print("Visualization Generation")
    print("=" * 80)
    print("ℹ To generate visualizations, use MLflow's built-in charts or")
    print("  retrieve metrics programmatically from the MLflow API.")
    print(f"  Run ID: {args.run_id if args.run_id else 'Not provided'}")
    print("  View in MLflow UI: Metrics tab for automatic charts")
    
    print("\n" + "=" * 80)
    print("✓ Post-training tasks completed")
    print("=" * 80)


if __name__ == '__main__':
    main()
