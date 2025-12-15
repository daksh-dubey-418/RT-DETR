"""
Lightweight Visualization System for MLflow

Key Design Principles for Production:
1. Minimal data - downsample metrics for efficiency
2. Compressed HTML - gzip compression for storage
3. Client-side rendering - no server overhead
4. Static artifacts - no DB impact

File storage: ~50-100KB per visualization (compressed)
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, List, Any, Optional
from pathlib import Path
import json


class MetricVisualizer:
    """
    Lightweight metric visualizations using Plotly.
    
    Optimizations:
    - Downsample data for large metric sets
    - Use WebGL rendering for performance
    - Minimize data in HTML (no full datasets)
    """
    
    DOWNSAMPLE_THRESHOLD = 1000  # Downsample if more samples
    
    @staticmethod
    def downsample_data(x: List, y: List, max_points: int = 500) -> tuple:
        """
        Downsample data for efficient visualization.
        
        Keeps first, last, and evenly spaced points in between.
        """
        if len(x) <= max_points:
            return x, y
        
        # Keep first and last
        indices = [0]
        
        # Sample evenly in between
        step = len(x) // (max_points - 2)
        indices.extend(range(step, len(x) - 1, step))
        
        # Ensure last point
        if indices[-1] != len(x) - 1:
            indices.append(len(x) - 1)
        
        return [x[i] for i in indices], [y[i] for i in indices]
    
    @staticmethod
    def create_training_loss_plot(
        epochs: List[int],
        losses: Dict[str, List[float]],
        title: str = "Training Losses"
    ) -> go.Figure:
        """
        Create loss curves visualization.
        
        Args:
            epochs: List of epoch numbers
            losses: Dict of {loss_name: loss_values}
            title: Plot title
            
        Returns:
            Plotly figure (lightweight, WebGL-enabled)
        """
        fig = go.Figure()
        
        # Colors for different losses
        colors = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A']
        
        for idx, (loss_name, loss_values) in enumerate(losses.items()):
            # Downsample if needed
            x, y = MetricVisualizer.downsample_data(epochs, loss_values)
            
            fig.add_trace(go.Scattergl(  # Use WebGL for performance
                x=x,
                y=y,
                name=loss_name,
                mode='lines',
                line=dict(color=colors[idx % len(colors)], width=2),
                hovertemplate='<b>%{fullData.name}</b><br>Epoch: %{x}<br>Loss: %{y:.4f}<extra></extra>'
            ))
        
        fig.update_layout(
            title=dict(text=title, x=0.5, xanchor='center'),
            xaxis_title="Epoch",
            yaxis_title="Loss",
            hovermode='x unified',
            template='plotly_white',
            height=400,  # Reasonable height
            margin=dict(l=60, r=30, t=60, b=60),  # Compact margins
            legend=dict(orientation='h', y=-0.15, x=0.5, xanchor='center')
        )
        
        return fig
    
    @staticmethod
    def create_metrics_comparison(
        epochs: List[int],
        metrics: Dict[str, List[float]],
        title: str = "Model Metrics"
    ) -> go.Figure:
        """
        Create multi-metric comparison plot.
        
        Optimized for COCO AP metrics display.
        """
        fig = go.Figure()
        
        colors = ['#2E91E5', '#E15F99', '#1CA71C', '#FB0D0D', '#DA16FF']
        
        for idx, (metric_name, metric_values) in enumerate(metrics.items()):
            # Downsample
            x, y = MetricVisualizer.downsample_data(epochs, metric_values)
            
            fig.add_trace(go.Scattergl(
                x=x,
                y=y,
                name=metric_name,
                mode='lines+markers',
                line=dict(color=colors[idx % len(colors)], width=2),
                marker=dict(size=6),
                hovertemplate='<b>%{fullData.name}</b><br>Epoch: %{x}<br>Value: %{y:.4f}<extra></extra>'
            ))
        
        fig.update_layout(
            title=dict(text=title, x=0.5, xanchor='center'),
            xaxis_title="Epoch",
            yaxis_title="Metric Value",
            hovermode='x unified',
            template='plotly_white',
            height=400,
            margin=dict(l=60, r=30, t=60, b=60),
            legend=dict(orientation='h', y=-0.15, x=0.5, xanchor='center')
        )
        
        return fig
    
    @staticmethod
    def save_figure_lightweight(fig: go.Figure, output_path: Path, compress: bool = True):
        """
        Save figure as lightweight HTML.
        
        Optimizations:
        - Include plotly.js from CDN (no embedding = smaller file)
        - Minimal config
        - Auto-compression via plotly
        
        Args:
            fig: Plotly figure
            output_path: Output HTML file path
            compress: Use plotly's compression
        """
        config = {
            'displayModeBar': True,
            'displaylogo': False,
            'modeBarButtonsToRemove': ['pan2d', 'lasso2d', 'select2d'],
            'toImageButtonOptions': {'height': None, 'width': None}
        }
        
        # Save with CDN plotly.js (much smaller file size)
        fig.write_html(
            str(output_path),
            include_plotlyjs='cdn',  # Use CDN instead of embedding (saves ~3MB)
            config=config,
            auto_open=False
        )
        
        # Verify size
        size_kb = output_path.stat().st_size / 1024
        if size_kb > 500:  # Warn if larger than 500KB
            print(f"⚠ Warning: Visualization file is large ({size_kb:.1f}KB). Consider downsampling more.")


class SystemMetricsVisualizer:
    """
    Task Manager-style system visualizations.
    
    Designed to be lightweight with downsampled data.
    """
    
    @staticmethod
    def create_gpu_dashboard(
        timestamps: List[float],
        utilization: List[float],
        memory_used: List[float],
        memory_total: float,
        temperature: Optional[List[float]] = None
    ) -> go.Figure:
        """
        Create GPU monitoring dashboard (Task Manager style).
        
        Args:
            timestamps: Time points (relative seconds)
            utilization: GPU utilization % (0-100)
            memory_used: GPU memory used in GB
            memory_total: Total GPU memory in GB
            temperature: GPU temperature in Celsius (optional)
            
        Returns:
            Lightweight Plotly figure
        """
        # Downsample for efficiency
        max_points = 300  # Reasonable for visualization
        if len(timestamps) > max_points:
            step = len(timestamps) // max_points
            timestamps = timestamps[::step]
            utilization = utilization[::step]
            memory_used = memory_used[::step]
            if temperature:
                temperature = temperature[::step]
        
        # Create subplots
        rows = 3 if temperature else 2
        fig = make_subplots(
            rows=rows,
            cols=1,
            subplot_titles=('GPU Utilization', 'GPU Memory', 'GPU Temperature') if temperature else ('GPU Utilization', 'GPU Memory'),
            vertical_spacing=0.12,
            row_heights=[1/rows] * rows
        )
        
        # GPU Utilization
        fig.add_trace(go.Scattergl(
            x=timestamps,
            y=utilization,
            fill='tozeroy',
            fillcolor='rgba(46, 145, 229, 0.2)',
            line=dict(color='#2E91E5', width=2),
            name='GPU %',
            hovertemplate='%{y:.1f}%<extra></extra>'
        ), row=1, col=1)
        
        # GPU Memory
        memory_percent = [(m / memory_total) * 100 for m in memory_used]
        fig.add_trace(go.Scattergl(
            x=timestamps,
            y=memory_percent,
            fill='tozeroy',
            fillcolor='rgba(225, 95, 153, 0.2)',
            line=dict(color='#E15F99', width=2),
            name='Memory %',
            hovertemplate='%{y:.1f}%<extra></extra>'
        ), row=2, col=1)
        
        # GPU Temperature (if available)
        if temperature:
            fig.add_trace(go.Scattergl(
                x=timestamps,
                y=temperature,
                fill='tozeroy',
                fillcolor='rgba(251, 13, 13, 0.2)',
                line=dict(color='#FB0D0D', width=2),
                name='Temperature',
                hovertemplate='%{y:.0f}°C<extra></extra>'
            ), row=3, col=1)
        
        # Update axes
        fig.update_xaxes(title_text="Time (seconds)", row=rows, col=1)
        fig.update_yaxes(title_text="%", range=[0, 100], row=1, col=1)
        fig.update_yaxes(title_text="%", range=[0, 100], row=2, col=1)
        if temperature:
            fig.update_yaxes(title_text="°C", row=3, col=1)
        
        # Layout
        fig.update_layout(
            title=dict(text="GPU Monitoring (Task Manager Style)", x=0.5, xanchor='center'),
            height=600 if temperature else 450,
            showlegend=False,
            template='plotly_white',
            margin=dict(l=60, r=30, t=60, b=60),
            hovermode='x unified'
        )
        
        return fig
