"""
Metric Organization Utilities

Simplified metric grouping for MLflow UI - clean names without numeric prefixes.
"""

from typing import Dict, Optional
from enum import Enum

from ..config.constants import (
    METRIC_PREFIX_TRAIN,
    METRIC_PREFIX_VAL,
    METRIC_PREFIX_TEST,
    METRIC_CATEGORY_LOSSES,
    METRIC_CATEGORY_SCORES,
    METRIC_CATEGORY_LR,
    METRIC_CATEGORY_METRICS,
)


class MetricGroup(Enum):
    """Metric group categories for organized logging"""
    
    # Clean names - MLflow UI displays alphabetically
    # User can reorder/filter as needed in UI
    
    SCORES = "scores"       # Model performance (AP, AR)
    LOSSES = "losses"       # Training losses
    LEARNING_RATE = "lr"    # Learning rates
    SYSTEM = "system"       # Hardware metrics
    OTHER = "other"         # Miscellaneous


class MetricOrganizer:
    """Organize metrics into logical categories with proper naming"""
    
    # Metric prefixes
    TRAIN_PREFIX = METRIC_PREFIX_TRAIN
    VAL_PREFIX = METRIC_PREFIX_VAL
    TEST_PREFIX = METRIC_PREFIX_TEST
    
    @staticmethod
    def categorize_metric(metric_name: str) -> MetricGroup:
        """
        Categorize metric by name.
        
        Args:
            metric_name: Name of the metric
            
        Returns:
            MetricGroup enum value
        """
        name_lower = metric_name.lower()
        
        # COCO/AP metrics
        if any(x in name_lower for x in ['ap', 'ar', 'coco', 'map', 'score']):
            return MetricGroup.SCORES
        
        # Loss metrics
        if 'loss' in name_lower:
            return MetricGroup.LOSSES
        
        # Learning rate
        if any(x in name_lower for x in ['lr', 'learning_rate']):
            return MetricGroup.LEARNING_RATE
        
        # System metrics
        if any(x in name_lower for x in ['cpu', 'gpu', 'memory', 'disk', 'network']):
            return MetricGroup.SYSTEM
        
        return MetricGroup.OTHER
    
    @staticmethod
    def organize_metrics(
        metrics: Dict[str, float],
        prefix: Optional[str] = None,
        use_groups: bool = True
    ) -> Dict[str, float]:
        """
        Organize metrics with hierarchical naming.
        
        Format: <group>/<prefix>/<metric>
        Example: "scores/val/ap", "losses/train/total"
        
        Args:
            metrics: Dict of raw metrics
            prefix: Optional prefix (e.g., "train", "val")
            use_groups: If True, add group categorization
            
        Returns:
            Organized metrics dict
        """
        organized = {}
        
        for name, value in metrics.items():
            if use_groups:
                group = MetricOrganizer.categorize_metric(name)
                
                if prefix:
                    # Format: <group>/<prefix>/<metric>
                    new_name = f"{group.value}/{prefix}/{name}"
                else:
                    # Format: <group>/<metric>
                    new_name = f"{group.value}/{name}"
            else:
                # Simple prefix only
                new_name = f"{prefix}/{name}" if prefix else name
            
            organized[new_name] = value
        
        return organized
