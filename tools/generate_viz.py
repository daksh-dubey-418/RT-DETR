"""
Helper script to generate visualizations for a completed ML flow run.

Usage:
    python generate_viz.py --run-id <mlflow_run_id> --mlflow-uri http://localhost:5000
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlflow
from src.experiment_tracking.visualization import MLflowVisualizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--mlflow-uri', default='http://localhost:5000')
    args = parser.parse_args()
    
    ml flow.set_tracking_uri(args.mlflow_uri)
    
    # Get run data
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(args.run_id)
    
    # Extract metrics from run history
    print(f"Generating visualizations for run: {run.info.run_name}")
    
    with mlflow.start_run(run_id=args.run_id):
        # This would read metrics from the run and generate charts
        # For now, just a placeholder
        print("✓ Visualization generation ready")
        print("  Add metric collection logic as needed")


if __name__ == '__main__':
    main()
