"""
Model Information and Versioning

Dataclasses for model metadata and versioning information.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class ModelVersionInfo:
    """
    Model versioning information for tracking.
    
    Attributes:
        model_name: Name of the model architecture
        version: Version string (e.g., "v1.0.0")
        backbone: Backbone architecture
        input_size: Input image size
        dataset_version: Version of training dataset
        pretrained_weights: Path or name of pretrained weights
    """
    model_name: str = "RT-DETR"
    version: str = "1.0.0"
    backbone: str = "ResNet18"
    input_size: int = 640
    dataset_version: str = "1.0"
    pretrained_weights: Optional[str] = None
    
    def to_dict(self) -> Dict[str, str]:
        """Convert to dictionary for MLflow tags"""
        return {
            "model.name": self.model_name,
            "model.version": self.version,
            "model.backbone": self.backbone,
            "model.input_size": str(self.input_size),
            "dataset.version": self.dataset_version,
            "model.pretrained_weights": self.pretrained_weights or "None",
        }


def generate_run_name(
    model_name: str,
    backbone: str,
    dataset_name: str,
    timestamp: Optional[str] = None
) -> str:
    """
    Generate a descriptive run name.
    
    Args:
        model_name: Model architecture name
        backbone: Backbone name
        dataset_name: Dataset name
        timestamp: Optional timestamp string
        
    Returns:
        Formatted run name
    """
    import datetime
    
    if timestamp is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    return f"{model_name}_{backbone}_{dataset_name}_{timestamp}"
