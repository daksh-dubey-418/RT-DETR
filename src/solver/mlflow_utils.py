"""
MLflow Utilities for Environment Detection and Model Configuration

This module provides utilities for:
- Dynamic environment detection
- Dependency management
- Model naming strategies
- Metric organization
"""

import subprocess
import sys
from typing import List, Dict, Optional, Tuple
from pathlib import Path


class EnvironmentDetector:
    """Detect and manage Python environment dependencies"""
    
    # Core packages needed for ONNX inference
    CORE_PACKAGES = {
        'mlflow', 'onnx', 'onnxruntime', 'onnxruntime-gpu',
        'numpy', 'opencv-python', 'pillow'
    }
    
    @staticmethod
    def get_installed_packages() -> Dict[str, str]:
        """
        Get all installed packages with versions
        
        Returns:
            Dictionary of package_name: version
        """
        try:
            result = subprocess.run(
                [sys.executable, '-m', 'pip', 'freeze'],
                capture_output=True,
                text=True,
                check=True
            )
            
            packages = {}
            for line in result.stdout.strip().split('\n'):
                if '==' in line:
                    name, version = line.split('==')
                    packages[name.lower()] = version
            
            return packages
            
        except Exception as e:
            print(f"⚠ Warning: Could not detect installed packages: {e}")
            return {}
    
    @staticmethod
    def get_core_requirements() -> List[str]:
        """
        Get core requirements from current environment
        
        Returns:
            List of requirement strings (e.g., ['mlflow==2.0.0', ...])
        """
        installed = EnvironmentDetector.get_installed_packages()
        requirements = []
        
        for package in EnvironmentDetector.CORE_PACKAGES:
            if package in installed:
                requirements.append(f"{package}=={installed[package]}")
            elif package == 'onnxruntime-gpu' and 'onnxruntime' in installed:
                # Skip GPU if CPU version is installed
                continue
            else:
                # Add without version if not installed
                requirements.append(f"{package}>=1.0.0")
        
        return sorted(requirements)
    
    @staticmethod
    def get_python_version() -> str:
        """Get current Python version"""
        return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


class ModelNamingStrategy:
    """Strategies for model naming"""
    
    @staticmethod
    def generate_model_name(
        task_type: str,
        num_classes: int,
        backbone: str = "resnet18",
        dataset: str = "polyp",
        version: Optional[str] = None
    ) -> Tuple[str, str, str]:
        """
        Generate model names based on configuration
        
        Args:
            task_type: 'detection' or 'classification'
            num_classes: Number of classes
            backbone: Model backbone
            dataset: Dataset name
            version: Optional version string
            
        Returns:
            Tuple of (registry_name, artifact_path, file_name)
        """
        # Determine model type
        if num_classes == 1:
            model_type = "detector"
        else:
            model_type = "classifier"
        
        # Generate names
        base_name = f"rtdetr-{dataset}-{model_type}"
        
        if version:
            registry_name = f"{base_name}-{version}"
        else:
            registry_name = f"{base_name}"
        
        artifact_path = f"{dataset}_{model_type}"
        file_name = f"{dataset}_{model_type}.onnx"
        
        return registry_name, artifact_path, file_name
    
    @staticmethod
    def generate_description(
        model_type: str,
        num_classes: int,
        backbone: str,
        input_size: int,
        dataset_version: str,
        performance: Optional[Dict[str, float]] = None
    ) -> str:
        """
        Generate model description
        
        Args:
            model_type: 'detector' or 'classifier'
            num_classes: Number of classes
            backbone: Model backbone
            input_size: Input image size
            dataset_version: Dataset version
            performance: Optional performance metrics
            
        Returns:
            Formatted description string
        """
        desc_parts = []
        
        # Model info
        desc_parts.append(f"RT-DETR {model_type} with {backbone} backbone")
        
        # Task info
        if num_classes == 1:
            desc_parts.append("for polyp detection")
        else:
            desc_parts.append(f"for {num_classes}-class polyp classification")
        
        # Technical specs
        desc_parts.append(f"Input: {input_size}x{input_size}")
        desc_parts.append(f"Dataset: v{dataset_version}")
        
        # Performance
        if performance:
            perf_str = ", ".join([f"{k}: {v:.3f}" for k, v in performance.items()])
            desc_parts.append(f"Performance: {perf_str}")
        
        return " | ".join(desc_parts)


class MetricOrganizer:
    """Organize metrics into logical groups with proper naming"""
    
    # Metric name mappings (short internal name → display name)
    SCORE_METRICS = {
        'AP_IoU_0.50-0.95_area_all_maxDets_100': 'mAP',
        'AP_IoU_0.50_area_all_maxDets_100': 'AP50',
        'AP_IoU_0.75_area_all_maxDets_100': 'AP75',
        'AP_IoU_0.50-0.95_area_small_maxDets_100': 'AP_small',
        'AP_IoU_0.50-0.95_area_medium_maxDets_100': 'AP_medium',
        'AP_IoU_0.50-0.95_area_large_maxDets_100': 'AP_large',
        'AR_IoU_0.50-0.95_area_all_maxDets_1': 'AR_1',
        'AR_IoU_0.50-0.95_area_all_maxDets_10': 'AR_10',
        'AR_IoU_0.50-0.95_area_all_maxDets_100': 'AR_100',
        'AR_IoU_0.50-0.95_area_small_maxDets_100': 'AR_small',
        'AR_IoU_0.50-0.95_area_medium_maxDets_100': 'AR_medium',
        'AR_IoU_0.50-0.95_area_large_maxDets_100': 'AR_large',
    }
    
    LOSS_METRICS = {
        'loss': 'total_loss',
        'loss_bbox': 'bbox_loss',
        'loss_giou': 'giou_loss',
        'loss_class': 'class_loss',
    }
    
    @staticmethod
    def organize_coco_metrics(
        coco_metrics: List[float],
        epoch: int,
        prefix: str = "val"
    ) -> Dict[str, float]:
        """
        Organize COCO metrics with proper naming
        
        Args:
            coco_metrics: List of COCO metric values
            epoch: Current epoch
            prefix: Metric prefix (val/test)
            
        Returns:
            Dictionary of organized metrics
        """
        metric_names = list(MetricOrganizer.SCORE_METRICS.keys())
        display_names = list(MetricOrganizer.SCORE_METRICS.values())
        
        organized = {}
        for name, display_name, value in zip(metric_names, display_names, coco_metrics):
            if value > -1.0:  # Only log valid metrics
                organized[f"{prefix}/scores/{display_name}"] = value
        
        return organized
    
    @staticmethod
    def organize_training_metrics(
        metrics: Dict[str, float],
        prefix: str = "train"
    ) -> Dict[str, float]:
        """
        Organize training metrics with proper naming
        
        Args:
            metrics: Dictionary of training metrics
            prefix: Metric prefix
            
        Returns:
            Dictionary of organized metrics
        """
        organized = {}
        
        for key, value in metrics.items():
            # Check if it's a loss metric
            if key in MetricOrganizer.LOSS_METRICS:
                display_name = MetricOrganizer.LOSS_METRICS[key]
                organized[f"{prefix}/losses/{display_name}"] = value
            elif 'loss' in key.lower():
                # Generic loss metric
                organized[f"{prefix}/losses/{key}"] = value
            else:
                # Other metrics
                organized[f"{prefix}/metrics/{key}"] = value
        
        return organized
    
    @staticmethod
    def organize_learning_rates(
        optimizer,
        epoch: int,
        prefix: str = "train"
    ) -> Dict[str, float]:
        """
        Organize learning rates with proper naming
        
        Args:
            optimizer: PyTorch optimizer
            epoch: Current epoch
            prefix: Metric prefix
            
        Returns:
            Dictionary of organized learning rates
        """
        lr_metrics = {}
        
        param_group_names = {
            0: "backbone",
            1: "encoder",
            2: "decoder",
        }
        
        for idx, param_group in enumerate(optimizer.param_groups):
            group_name = param_group_names.get(idx, f"group_{idx}")
            lr_metrics[f"{prefix}/learning_rates/{group_name}"] = param_group['lr']
        
        return lr_metrics


class ModelMetadataBuilder:
    """Build comprehensive model metadata"""
    
    @staticmethod
    def build_metadata(
        model_type: str,
        task: str,
        framework: str,
        backbone: str,
        input_size: int,
        num_classes: int,
        dataset_version: str,
        model_version: str,
        training_config: Optional[Dict] = None,
        performance: Optional[Dict[str, float]] = None
    ) -> Dict[str, str]:
        """
        Build comprehensive model metadata
        
        Args:
            model_type: 'detector' or 'classifier'
            task: Task type
            framework: Framework name
            backbone: Model backbone
            input_size: Input size
            num_classes: Number of classes
            dataset_version: Dataset version
            model_version: Model version
            training_config: Optional training configuration
            performance: Optional performance metrics
            
        Returns:
            Dictionary of metadata
        """
        import datetime
        
        metadata = {
            # Model info
            "model_type": model_type,
            "task": task,
            "framework": framework,
            "backbone": backbone,
            
            # Input/output
            "input_size": str(input_size),
            "num_classes": str(num_classes),
            
            # Versions
            "model_version": model_version,
            "dataset_version": dataset_version,
            
            # Timestamp
            "created_at": datetime.datetime.now().isoformat(),
            "python_version": EnvironmentDetector.get_python_version(),
        }
        
        # Add training config
        if training_config:
            for key, value in training_config.items():
                metadata[f"training_{key}"] = str(value)
        
        # Add performance
        if performance:
            for key, value in performance.items():
                metadata[f"performance_{key}"] = f"{value:.4f}"
        
        return metadata
