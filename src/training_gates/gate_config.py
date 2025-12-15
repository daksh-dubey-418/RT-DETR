"""
Gate Configuration Management

Centralized configuration for all safety gates.
"""

import yaml
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Any, Optional


@dataclass
class DataSanityConfig:
    """Configuration for Data Sanity Gate"""
    min_train_samples: int = 500
    min_val_samples: int = 100
    max_corrupted_percent: float = 0.0
    check_bbox_validity: bool = True
    check_image_quality: bool = True
    validate_dataset_version: bool = True
    expected_dataset_version: Optional[str] = None


@dataclass
class LossExplosionConfig:
    """Configuration for Loss Explosion Gate"""
    loss_explosion_threshold: float = 10.0
    consecutive_increase_threshold: int = 5
    gradient_explosion_threshold: float = 1000.0
    consecutive_gradient_explosions: int = 3
    check_nan: bool = True
    save_checkpoint_on_failure: bool = True


@dataclass
class PerformanceRegressionConfig:
    """Configuration for Performance Regression Gate"""
    min_map_threshold: float = 0.75
    min_sensitivity_threshold: float = 0.85
    min_specificity_threshold: float = 0.90
    compare_with_production: bool = True
    production_model_name: str = "polyp-detector-resnet18-v1"
    require_improvement: bool = True


@dataclass
class GateConfig:
    """Master configuration for all gates"""
    data_sanity: DataSanityConfig
    loss_explosion: LossExplosionConfig
    performance_regression: PerformanceRegressionConfig
    
    @classmethod
    def from_yaml(cls, config_path: Path) -> 'GateConfig':
        """
        Load configuration from YAML file
        
        Args:
            config_path: Path to YAML configuration file
            
        Returns:
            GateConfig instance
        """
        try:
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
            
            return cls.from_dict(config_dict)
            
        except FileNotFoundError:
            print(f"⚠ Warning: Config file not found: {config_path}")
            print("  Using default configuration")
            return cls.default()
        except Exception as e:
            print(f"⚠ Warning: Failed to load config: {e}")
            print("  Using default configuration")
            return cls.default()
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'GateConfig':
        """
        Load configuration from dictionary
        
        Args:
            config_dict: Configuration dictionary
            
        Returns:
            GateConfig instance
        """
        data_sanity = DataSanityConfig(**config_dict.get('data_sanity', {}))
        loss_explosion = LossExplosionConfig(**config_dict.get('loss_explosion', {}))
        performance_regression = PerformanceRegressionConfig(
            **config_dict.get('performance_regression', {})
        )
        
        return cls(
            data_sanity=data_sanity,
            loss_explosion=loss_explosion,
            performance_regression=performance_regression
        )
    
    @classmethod
    def default(cls) -> 'GateConfig':
        """
        Create default configuration
        
        Returns:
            GateConfig with default values
        """
        return cls(
            data_sanity=DataSanityConfig(),
            loss_explosion=LossExplosionConfig(),
            performance_regression=PerformanceRegressionConfig()
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'data_sanity': asdict(self.data_sanity),
            'loss_explosion': asdict(self.loss_explosion),
            'performance_regression': asdict(self.performance_regression)
        }
    
    def to_yaml(self, output_path: Path):
        """
        Save configuration to YAML file
        
        Args:
            output_path: Path to save YAML file
        """
        with open(output_path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, indent=2)
