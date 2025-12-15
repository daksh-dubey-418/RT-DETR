"""
Metadata Manager for MLflow Models

Manages comprehensive model metadata including:
- Model information
- Training configuration
- Performance metrics
- Dataset information
- Deployment details
"""

import datetime
from typing import Dict, Any, Optional


class MetadataManager:
    """Manage model metadata following best practices"""
    
    @staticmethod
    def create_model_metadata(
        model_type: str,
        task: str,
        framework: str,
        backbone: str,
        input_size: int,
        num_classes: int,
        model_version: str,
        dataset_version: str,
        training_config: Optional[Dict[str, Any]] = None,
        performance_metrics: Optional[Dict[str, float]] = None,
        deployment_info: Optional[Dict[str, Any]] = None
    ) -> Dict[str, str]:
        """
        Create comprehensive model metadata
        
        Args:
            model_type: Type of model (detector/classifier)
            task: Task type (object_detection/classification)
            framework: Framework name (RT-DETR)
            backbone: Model backbone (ResNet18/ResNet50)
            input_size: Input image size
            num_classes: Number of classes
            model_version: Model version
            dataset_version: Dataset version
            training_config: Training configuration
            performance_metrics: Performance metrics
            deployment_info: Deployment information
            
        Returns:
            Dictionary of metadata
        """
        metadata = {
            # Model Information
            "model.type": model_type,
            "model.task": task,
            "model.framework": framework,
            "model.backbone": backbone,
            "model.version": model_version,
            
            # Input/Output Specifications
            "model.input_size": str(input_size),
            "model.num_classes": str(num_classes),
            "model.input_format": "RGB",
            "model.input_range": "0-255",
            
            # Dataset Information
            "dataset.version": dataset_version,
            "dataset.name": "polyp",
            
            # Timestamps
            "created_at": datetime.datetime.now().isoformat(),
            "created_by": "mlflow_integration",
            
            # Environment
            "python_version": MetadataManager._get_python_version(),
        }
        
        # Add training configuration
        if training_config:
            for key, value in training_config.items():
                metadata[f"training.{key}"] = str(value)
        
        # Add performance metrics
        if performance_metrics:
            for key, value in performance_metrics.items():
                metadata[f"performance.{key}"] = f"{value:.4f}"
        
        # Add deployment information
        if deployment_info:
            for key, value in deployment_info.items():
                metadata[f"deployment.{key}"] = str(value)
        
        return metadata
    
    @staticmethod
    def create_model_tags(
        model_type: str,
        backbone: str,
        dataset_version: str,
        stage: str = "development",
        custom_tags: Optional[Dict[str, str]] = None
    ) -> Dict[str, str]:
        """
        Create model tags for easy filtering and organization
        
        Args:
            model_type: Type of model
            backbone: Model backbone
            dataset_version: Dataset version
            stage: Development stage
            custom_tags: Additional custom tags
            
        Returns:
            Dictionary of tags
        """
        tags = {
            "model_type": model_type,
            "backbone": backbone,
            "dataset_version": dataset_version,
            "stage": stage,
            "framework": "RT-DETR",
            "task": "object_detection",
        }
        
        if custom_tags:
            tags.update(custom_tags)
        
        return tags
    
    @staticmethod
    def generate_model_description(
        model_type: str,
        num_classes: int,
        backbone: str,
        input_size: int,
        dataset_version: str,
        model_version: str,
        performance_metrics: Optional[Dict[str, float]] = None,
        additional_info: Optional[str] = None
    ) -> str:
        """
        Generate comprehensive model description
        
        Args:
            model_type: Type of model
            num_classes: Number of classes
            backbone: Model backbone
            input_size: Input size
            dataset_version: Dataset version
            model_version: Model version
            performance_metrics: Performance metrics
            additional_info: Additional information
            
        Returns:
            Formatted description string
        """
        desc_parts = []
        
        # Header
        desc_parts.append(f"# RT-DETR {model_type.capitalize()}")
        desc_parts.append("")
        
        # Model Information
        desc_parts.append("## Model Information")
        desc_parts.append(f"- **Type**: {model_type}")
        desc_parts.append(f"- **Backbone**: {backbone}")
        desc_parts.append(f"- **Version**: {model_version}")
        desc_parts.append("")
        
        # Task Information
        desc_parts.append("## Task")
        if num_classes == 1:
            desc_parts.append("- **Task**: Polyp Detection (Single Class)")
        else:
            desc_parts.append(f"- **Task**: Polyp Classification ({num_classes} Classes)")
        desc_parts.append(f"- **Input Size**: {input_size}x{input_size}")
        desc_parts.append(f"- **Dataset Version**: {dataset_version}")
        desc_parts.append("")
        
        # Performance
        if performance_metrics:
            desc_parts.append("## Performance")
            for metric, value in performance_metrics.items():
                desc_parts.append(f"- **{metric}**: {value:.4f}")
            desc_parts.append("")
        
        # Additional Information
        if additional_info:
            desc_parts.append("## Additional Information")
            desc_parts.append(additional_info)
            desc_parts.append("")
        
        # Usage
        desc_parts.append("## Usage")
        desc_parts.append("```python")
        desc_parts.append("import mlflow.onnx")
        desc_parts.append("")
        desc_parts.append("# Load model")
        desc_parts.append('model = mlflow.onnx.load_model("models:/rtdetr-polyp-detector/latest")')
        desc_parts.append("")
        desc_parts.append("# Run inference")
        desc_parts.append("# predictions = model.predict(input_data)")
        desc_parts.append("```")
        
        return "\n".join(desc_parts)
    
    @staticmethod
    def _get_python_version() -> str:
        """Get current Python version"""
        import sys
        return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
