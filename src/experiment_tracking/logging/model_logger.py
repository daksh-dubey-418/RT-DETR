"""
Model Logger - Modern MLflow API

Uses MLflow 2.9+ features without deprecated APIs:
- Uses 'artifact_path' correctly (not deprecated)
- Uses model aliases instead of stages
- Modern model registry operations
- No deprecation warnings
"""

import mlflow
import mlflow.onnx
import onnx
from pathlib import Path
from typing import Optional, Dict, Any, List

from ..config.settings import get_settings
from ..utils.signature import SignatureGenerator
from ..metadata.metadata_manager import MetadataManager
from ..versioning.model_versioning import ModelVersioning


class ModelLogger:
    """
    Modern model logger using MLflow 2.9+ API
    
    Key improvements:
    - Proper artifact_path usage
    - Model aliases (champion/challenger/staging)
    - No deprecated stage transitions
    - Enhanced metadata support
    """
    
    def __init__(self, tracking_uri: Optional[str] = None):
        """
        Initialize Model Logger
        
        Args:
            tracking_uri: MLflow tracking server URI (overrides .env if provided)
        """
        settings = get_settings()
        self.tracking_uri = tracking_uri or settings.tracking_uri
        mlflow.set_tracking_uri(self.tracking_uri)
        self.version_manager = ModelVersioning(self.tracking_uri)
    
    def log_onnx_model(
        self,
        onnx_model_path: Path,
        artifact_path: str,
        model_name: str,
        model_version: str,
        input_size: int,
        num_classes: int,
        metadata: Dict[str, Any],
        pip_requirements: Optional[List[str]] = None,
        registered_model_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
        description: Optional[str] = None,
        alias: Optional[str] = None
    ) -> str:
        """
        Log ONNX model with modern MLflow API
        
        Args:
            onnx_model_path: Path to ONNX model file
            artifact_path: Artifact path within run (e.g., "models/detector")
            model_name: Model name for display
            model_version: Model version string
            input_size: Input image size
            num_classes: Number of classes
            metadata: Model metadata dictionary
            pip_requirements: Python dependencies
            registered_model_name: Name for model registry
            tags: Model tags
            description: Model description
            alias: Model alias to set (champion/challenger/staging)
            
        Returns:
            Model URI
        """
        print("\n" + "=" * 80)
        print("Logging ONNX Model to MLflow (Modern API)")
        print("=" * 80)
        
        # Load ONNX model
        onnx_model = onnx.load(str(onnx_model_path))
        
        # Generate signature
        print("  Generating model signature...")
        signature = SignatureGenerator.generate_rtdetr_signature(
            input_size=input_size,
            num_classes=num_classes
        )
        
        # Create input example
        print("  Creating input example...")
        input_example = SignatureGenerator.create_input_example(
            input_size=input_size,
            batch_size=1
        )
        
        # Add version to metadata
        metadata_with_version = metadata.copy()
        metadata_with_version['model_version'] = model_version
        metadata_with_version['model_name'] = model_name
        
        # Log model with modern API
        print(f"  Logging model to artifact path: {artifact_path}")
        model_info = mlflow.onnx.log_model(
            onnx_model=onnx_model,
            artifact_path=artifact_path,  # This is the correct parameter
            signature=signature,
            input_example=input_example,
            pip_requirements=pip_requirements,
            registered_model_name=registered_model_name,
            metadata=metadata_with_version
        )
        
        # Add tags if provided
        if tags and mlflow.active_run():
            print(f"  Adding {len(tags)} tags...")
            for key, value in tags.items():
                mlflow.set_tag(key, value)
        
        # Set alias if model was registered
        if registered_model_name and alias:
            print(f"  Setting alias '{alias}'...")
            # Get the version that was just registered
            latest_version = self.version_manager.get_latest_version(registered_model_name)
            if latest_version:
                self.version_manager.set_alias(
                    model_name=registered_model_name,
                    version=latest_version.version,
                    alias=alias
                )
        
        # Add description if provided
        if description and registered_model_name:
            self._update_model_description(registered_model_name, description)
        
        print(f"✓ Model logged successfully!")
        print(f"  Model URI: {model_info.model_uri}")
        print(f"  Artifact Path: {artifact_path}")
        print(f"  Signature: Input {signature.inputs}, Output {signature.outputs}")
        if registered_model_name:
            print(f"  Registered: models:/{registered_model_name}/latest")
            if alias:
                print(f"  Alias: {alias}")
        
        return model_info.model_uri
    
    def log_pytorch_model(
        self,
        pytorch_model,
        artifact_path: str,
        model_name: str,
        model_version: str,
        signature=None,
        input_example=None,
        metadata: Optional[Dict[str, Any]] = None,
        pip_requirements: Optional[List[str]] = None,
        registered_model_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
        description: Optional[str] = None,
        alias: Optional[str] = None
    ) -> str:
        """
        Log PyTorch model with modern MLflow API
        
        Args:
            pytorch_model: PyTorch model object
            artifact_path: Artifact path within run
            model_name: Model name for display
            model_version: Model version string
            signature: Model signature (optional)
            input_example: Input example (optional)
            metadata: Model metadata dictionary
            pip_requirements: Python dependencies
            registered_model_name: Name for model registry
            tags: Model tags
            description: Model description
            alias: Model alias to set
            
        Returns:
            Model URI
        """
        print("\n" + "=" * 80)
        print("Logging PyTorch Model to MLflow (Modern API)")
        print("=" * 80)
        
        # Add version to metadata
        metadata_with_version = metadata.copy() if metadata else {}
        metadata_with_version['model_version'] = model_version
        metadata_with_version['model_name'] = model_name
        
        # Log model
        print(f"  Logging model to artifact path: {artifact_path}")
        model_info = mlflow.pytorch.log_model(
            pytorch_model=pytorch_model,
            artifact_path=artifact_path,
            signature=signature,
            input_example=input_example,
            pip_requirements=pip_requirements,
            registered_model_name=registered_model_name,
            metadata=metadata_with_version
        )
        
        # Add tags if provided
        if tags and mlflow.active_run():
            print(f"  Adding {len(tags)} tags...")
            for key, value in tags.items():
                mlflow.set_tag(key, value)
        
        # Set alias if model was registered
        if registered_model_name and alias:
            print(f"  Setting alias '{alias}'...")
            latest_version = self.version_manager.get_latest_version(registered_model_name)
            if latest_version:
                self.version_manager.set_alias(
                    model_name=registered_model_name,
                    version=latest_version.version,
                    alias=alias
                )
        
        # Add description if provided
        if description and registered_model_name:
            self._update_model_description(registered_model_name, description)
        
        print(f"✓ Model logged successfully!")
        print(f"  Model URI: {model_info.model_uri}")
        if registered_model_name:
            print(f"  Registered: models:/{registered_model_name}/latest")
            if alias:
                print(f"  Alias: {alias}")
        
        return model_info.model_uri
    
    def _update_model_description(
        self,
        model_name: str,
        description: str
    ):
        """
        Update model description in registry
        
        Args:
            model_name: Registered model name
            description: Model description
        """
        try:
            from mlflow.tracking import MlflowClient
            
            client = MlflowClient()
            
            # Get latest version
            versions = client.search_model_versions(f"name='{model_name}'")
            if versions:
                latest_version = versions[0].version
                
                # Update description
                client.update_model_version(
                    name=model_name,
                    version=latest_version,
                    description=description
                )
                
                print(f"  Description: Updated for version {latest_version}")
                
        except Exception as e:
            print(f"⚠ Warning: Could not update description: {e}")
    
    def promote_model(
        self,
        model_name: str,
        version: str,
        to_alias: str,
        archive_previous: bool = True
    ) -> bool:
        """
        Promote model to a specific alias
        
        Args:
            model_name: Registered model name
            version: Version to promote
            to_alias: Target alias (champion/challenger/staging)
            archive_previous: Whether to archive previous model with same alias
            
        Returns:
            True if successful
        """
        if to_alias == ModelVersioning.ALIAS_CHAMPION:
            return self.version_manager.promote_to_champion(
                model_name, version, archive_previous
            )
        elif to_alias == ModelVersioning.ALIAS_STAGING:
            return self.version_manager.promote_to_staging(model_name, version)
        else:
            return self.version_manager.set_alias(model_name, version, to_alias)
    
    def add_model_tags(
        self,
        model_name: str,
        version: str,
        tags: Dict[str, str]
    ):
        """
        Add tags to registered model version
        
        Args:
            model_name: Registered model name
            version: Model version
            tags: Dictionary of tags
        """
        self.version_manager.client.set_model_version_tag
        
        for key, value in tags.items():
            self.version_manager.client.set_model_version_tag(
                name=model_name,
                version=version,
                key=key,
                value=str(value)
            )
        
        print(f"✓ Added {len(tags)} tags to model version {version}")
