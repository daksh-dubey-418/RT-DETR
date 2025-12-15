"""
Experiment Tracking Configuration Settings

Environment-based configuration with minimal .env requirements.
Only tracking URI, experiment name, and artifact root are in .env for flexibility.
Other settings remain as runtime parameters for better control.
"""

import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class ExperimentTrackingSettings(BaseSettings):
    """
    Configuration for experiment tracking.
    
    Environment variables (defined in .env):
    - MLFLOW_TRACKING_URI: MLflow server URI
    - MLFLOW_EXPERIMENT_NAME: Default experiment name
    - MLFLOW_ARTIFACT_ROOT: Optional custom artifact storage
    - MLFLOW_REGISTERED_MODEL_PREFIX: Preferred prefix for model registry names
    """
    
    # Core MLflow settings
    mlflow_tracking_uri: str = "http://127.0.0.1:5000"
    mlflow_experiment_name: str = "Polyp-Detection"
    mlflow_artifact_root: Optional[str] = None
    
    # Model registry settings
    mlflow_registered_model_prefix: str = "rtdetr-polyp"
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    @property
    def tracking_uri(self) -> str:
        """Get tracking URI"""
        return self.mlflow_tracking_uri
    
    @property
    def experiment_name(self) -> str:
        """Get experiment name"""
        return self.mlflow_experiment_name
    
    @property
    def artifact_root(self) -> Optional[str]:
        """Get artifact root"""
        return self.mlflow_artifact_root


# Global settings instance
_settings: Optional[ExperimentTrackingSettings] = None


def get_settings() -> ExperimentTrackingSettings:
    """
    Get global settings instance (singleton pattern).
    
    Returns:
        ExperimentTrackingSettings instance
    """
    global _settings
    if _settings is None:
        _settings = ExperimentTrackingSettings()
    return _settings


def reload_settings() -> ExperimentTrackingSettings:
    """
    Force reload settings from environment.
    
    Returns:
        New ExperimentTrackingSettings instance
    """
    global _settings
    _settings = ExperimentTrackingSettings()
    return _settings
