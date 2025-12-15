"""
MLflow Native Visualization Integration

Uses mlflow.log_figure() to natively display custom charts in MLflow UI.
Charts appear directly in the UI, not as separate artifact downloads.

Key MLflow APIs:
- mlflow.log_figure(figure, artifact_file) - For Matplotlib/Plotly
- Auto-displays in MLflow UI under "Artifacts" tab
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import mlflow
from typing import Dict, List, Optional
from pathlib import Path


class MLflowVisualizer:
    """
    Create and log custom visualizations directly to MLflow UI.
    
    Uses mlflow.log_figure() for native integration - charts appear
    directly in the UI, no download needed.
    """
    
    @staticmethod
    def log_training_summary(
        epochs: List[int],
        losses: Dict[str, List[float]],
        scores: Dict[str, List[float]]
    ):
        """
        Create and log comprehensive training summary to MLflow.
        
        Creates multi-panel figure with:
        - Training losses over epochs
        - Performance scores over epochs
        
        Args:
            epochs: List of epoch numbers
            losses: Dict of {loss_name: values}
            scores: Dict of {score_name: values}
        """
        if not mlflow.active_run():
            print("⚠ No active MLflow run - skipping visualization")
            return
        
        # Create subplot figure
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Training Losses', 'Performance Metrics'),
            vertical_spacing=0.12
        )
        
        # Add loss curves
        colors_loss = ['#EF553B', '#AB63FA', '#FFA15A']
        for idx, (name, values) in enumerate(losses.items()):
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=values,
                    name=name,
                    mode='lines',
                    line=dict(color=colors_loss[idx % len(colors_loss)], width=2)
                ),
                row=1, col=1
            )
        
        # Add score curves
        colors_score = ['#00CC96', '#636EFA', '#FFA15A']
        for idx, (name, values) in enumerate(scores.items()):
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=values,
                    name=name,
                    mode='lines+markers',
                    line=dict(color=colors_score[idx % len(colors_score)], width=2),
                    marker=dict(size=6)
                ),
                row=2, col=1
            )
        
        # Update layout
        fig.update_xaxes(title_text="Epoch", row=2, col=1)
        fig.update_yaxes(title_text="Loss", row=1, col=1)
        fig.update_yaxes(title_text="Score", row=2, col=1)
        
        fig.update_layout(
            height=700,
            showlegend=True,
            hovermode='x unified',
            template='plotly_white'
        )
        
        # Log to MLflow - appears in UI!
        try:
            mlflow.log_figure(fig, "training_summary.html")
            print("✓ Training summary logged to MLflow (view in Artifacts tab)")
        except Exception as e:
            print(f"⚠ Failed to log figure: {e}")
    
    @staticmethod
    def log_gpu_monitoring(
        timestamps: List[float],
        gpu_util: List[float],
        gpu_memory: List[float],
        gpu_temp: Optional[List[float]] = None
    ):
        """
        Create Task Manager-style GPU monitoring dashboard.
        
        Args:
            timestamps: Time points (seconds)
            gpu_util: GPU utilization %
            gpu_memory: GPU memory %
            gpu_temp: GPU temperature (optional)
        """
        if not mlflow.active_run():
            return
        
        rows = 3 if gpu_temp else 2
        fig = make_subplots(
            rows=rows, cols=1,
            subplot_titles=('GPU Utilization', 'GPU Memory', 'GPU Temperature') if gpu_temp else ('GPU Utilization', 'GPU Memory'),
            vertical_spacing=0.10
        )
        
        # GPU Utilization
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=gpu_util,
                fill='tozeroy',
                fillcolor='rgba(46, 145, 229, 0.3)',
                line=dict(color='#2E91E5', width=2),
                name='GPU %'
            ),
            row=1, col=1
        )
        
        # GPU Memory
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=gpu_memory,
                fill='tozeroy',
                fillcolor='rgba(225, 95, 153, 0.3)',
                line=dict(color='#E15F99', width=2),
                name='Memory %'
            ),
            row=2, col=1
        )
        
        # GPU Temperature
        if gpu_temp:
            fig.add_trace(
                go.Scatter(
                    x=timestamps,
                    y=gpu_temp,
                    fill='tozeroy',
                    fillcolor='rgba(251, 13, 13, 0.3)',
                    line=dict(color='#FB0D0D', width=2),
                    name='Temp °C'
                ),
                row=3, col=1
            )
        
        # Update axes
        fig.update_xaxes(title_text="Time (seconds)", row=rows, col=1)
        fig.update_yaxes(title_text="%", range=[0, 100], row=1, col=1)
        fig.update_yaxes(title_text="%", range=[0, 100], row=2, col=1)
        if gpu_temp:
            fig.update_yaxes(title_text="°C", row=3, col=1)
        
        fig.update_layout(
            title="GPU Monitoring (Task Manager Style)",
            height=600 if gpu_temp else 450,
            showlegend=False,
            template='plotly_white',
            hovermode='x unified'
        )
        
        # Log to MLflow
        try:
            mlflow.log_figure(fig, "gpu_monitoring.html")
            print("✓ GPU monitoring logged to MLflow")
        except Exception as e:
            print(f"⚠ Failed to log GPU figure: {e}")
    
    @staticmethod
    def log_coco_metrics_comparison(coco_metrics: Dict[str, float]):
        """
        Create radar chart for COCO metrics (AP, AP50, AP75, AR, etc.)
        
        Args:
            coco_metrics: Dict of COCO metric names and values
        """
        if not mlflow.active_run() or not coco_metrics:
            return
        
        # Create radar chart
        fig = go.Figure()
        
        categories = list(coco_metrics.keys())
        values = list(coco_metrics.values())
        
        # Close the radar (connect last to first)
        categories_closed = categories + [categories[0]]
        values_closed = values + [values[0]]
        
        fig.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill='toself',
            fillcolor='rgba(46, 145, 229, 0.3)',
            line=dict(color='#2E91E5', width=2),
            name='COCO Metrics'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1.0]
                )
            ),
            title="COCO Metrics Overview",
            showlegend=False,
            template='plotly_white'
        )
        
        # Log to MLflow
        try:
            mlflow.log_figure(fig, "coco_metrics_radar.html")
            print("✓ COCO metrics radar chart logged to MLflow")
        except Exception as e:
            print(f"⚠ Failed to log COCO radar: {e}")


# Export
__all__ = ['MLflowVisualizer']
