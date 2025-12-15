"""
Configuration Parser for MLflow Integration

Extracts all hyperparameters and configuration from YAML configs
including nested includes and complex structures.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List
import copy


class ConfigParser:
    """Parse and extract configuration from YAML files"""
    
    def __init__(self, config_path: str):
        """
        Initialize Config Parser
        
        Args:
            config_path: Path to main config file
        """
        self.config_path = Path(config_path)
        self.config_dir = self.config_path.parent
        self.raw_config = {}
        self.parsed_config = {}
        
    def parse(self) -> Dict[str, Any]:
        """
        Parse configuration file and all includes
        
        Returns:
            Parsed configuration dictionary
        """
        self.raw_config = self._load_yaml(self.config_path)
        self.parsed_config = self._resolve_includes(self.raw_config, self.config_dir)
        return self.parsed_config
    
    def _load_yaml(self, file_path: Path) -> Dict[str, Any]:
        """Load YAML file"""
        try:
            with open(file_path, 'r') as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            print(f"⚠ Warning: Could not load {file_path}: {e}")
            return {}
    
    def _resolve_includes(self, config: Dict[str, Any], base_dir: Path) -> Dict[str, Any]:
        """
        Recursively resolve __include__ directives
        
        Args:
            config: Configuration dictionary
            base_dir: Base directory for relative paths
            
        Returns:
            Resolved configuration
        """
        result = {}
        
        # Process includes first
        if '__include__' in config:
            includes = config['__include__']
            if isinstance(includes, str):
                includes = [includes]
            
            for include_path in includes:
                include_file = base_dir / include_path
                if include_file.exists():
                    included_config = self._load_yaml(include_file)
                    # Recursively resolve includes in included file
                    resolved = self._resolve_includes(included_config, include_file.parent)
                    result = self._deep_merge(result, resolved)
        
        # Add current config (overrides includes)
        for key, value in config.items():
            if key != '__include__':
                result[key] = value
        
        return result
    
    def _deep_merge(self, base: Dict, override: Dict) -> Dict:
        """Deep merge two dictionaries"""
        result = copy.deepcopy(base)
        
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        
        return result
    
    def extract_hyperparameters(self) -> Dict[str, Any]:
        """
        Extract all hyperparameters from parsed config
        
        Returns:
            Dictionary of hyperparameters
        """
        if not self.parsed_config:
            self.parse()
        
        hyperparams = {}
        
        # Model architecture
        if 'PResNet' in self.parsed_config:
            hyperparams['model.backbone'] = 'ResNet'
            hyperparams['model.backbone_depth'] = self.parsed_config['PResNet'].get('depth', 'N/A')
            hyperparams['model.freeze_at'] = self.parsed_config['PResNet'].get('freeze_at', 'N/A')
            hyperparams['model.pretrained'] = self.parsed_config['PResNet'].get('pretrained', 'N/A')
        
        if 'HybridEncoder' in self.parsed_config:
            hyperparams['model.encoder_hidden_dim'] = self.parsed_config['HybridEncoder'].get('hidden_dim', 'N/A')
            hyperparams['model.encoder_expansion'] = self.parsed_config['HybridEncoder'].get('expansion', 'N/A')
        
        if 'RTDETRTransformer' in self.parsed_config:
            hyperparams['model.transformer_layers'] = self.parsed_config['RTDETRTransformer'].get('num_layers', 'N/A')
        
        # Optimizer
        if 'optimizer' in self.parsed_config:
            opt_config = self.parsed_config['optimizer']
            hyperparams['optimizer.type'] = opt_config.get('type', 'N/A')
            hyperparams['optimizer.lr'] = opt_config.get('lr', 'N/A')
            hyperparams['optimizer.weight_decay'] = opt_config.get('weight_decay', 'N/A')
            if 'betas' in opt_config:
                hyperparams['optimizer.betas'] = str(opt_config['betas'])
        
        # Learning rate scheduler
        if 'lr_scheduler' in self.parsed_config:
            lr_config = self.parsed_config['lr_scheduler']
            hyperparams['lr_scheduler.type'] = lr_config.get('type', 'N/A')
            hyperparams['lr_scheduler.milestones'] = str(lr_config.get('milestones', 'N/A'))
            hyperparams['lr_scheduler.gamma'] = lr_config.get('gamma', 'N/A')
        
        # Training
        hyperparams['training.epochs'] = self.parsed_config.get('epoches', 'N/A')
        hyperparams['training.clip_max_norm'] = self.parsed_config.get('clip_max_norm', 'N/A')
        hyperparams['training.find_unused_parameters'] = self.parsed_config.get('find_unused_parameters', 'N/A')
        
        # Data
        if 'train_dataloader' in self.parsed_config:
            train_dl = self.parsed_config['train_dataloader']
            hyperparams['data.batch_size'] = train_dl.get('batch_size', 'N/A')
            hyperparams['data.num_workers'] = train_dl.get('num_workers', 'N/A')
            hyperparams['data.shuffle'] = train_dl.get('shuffle', 'N/A')
        
        # Dataset
        if 'train_dataset' in self.parsed_config:
            train_ds = self.parsed_config['train_dataset']
            hyperparams['dataset.name'] = train_ds.get('name', 'N/A')
            hyperparams['dataset.img_folder'] = train_ds.get('img_folder', 'N/A')
        
        # Augmentation
        if 'train_transforms' in self.parsed_config:
            transforms = self.parsed_config['train_transforms']
            if isinstance(transforms, list):
                hyperparams['augmentation.transforms'] = ', '.join([
                    t.get('type', 'unknown') for t in transforms if isinstance(t, dict)
                ])
        
        # Output
        hyperparams['output_dir'] = self.parsed_config.get('output_dir', 'N/A')
        
        return hyperparams
    
    def get_model_architecture_summary(self) -> str:
        """
        Get model architecture summary
        
        Returns:
            Architecture summary string
        """
        if not self.parsed_config:
            self.parse()
        
        parts = []
        
        # Backbone
        if 'PResNet' in self.parsed_config:
            depth = self.parsed_config['PResNet'].get('depth', '?')
            parts.append(f"ResNet{depth}")
        
        # Encoder
        if 'HybridEncoder' in self.parsed_config:
            hidden_dim = self.parsed_config['HybridEncoder'].get('hidden_dim', '?')
            parts.append(f"HybridEncoder(dim={hidden_dim})")
        
        # Transformer
        if 'RTDETRTransformer' in self.parsed_config:
            layers = self.parsed_config['RTDETRTransformer'].get('num_layers', '?')
            parts.append(f"Transformer(layers={layers})")
        
        return " → ".join(parts) if parts else "RT-DETR"
    
    def get_training_summary(self) -> Dict[str, Any]:
        """
        Get training configuration summary
        
        Returns:
            Training summary dictionary
        """
        if not self.parsed_config:
            self.parse()
        
        summary = {}
        
        # Optimizer
        if 'optimizer' in self.parsed_config:
            opt = self.parsed_config['optimizer']
            summary['optimizer'] = {
                'type': opt.get('type', 'N/A'),
                'lr': opt.get('lr', 'N/A'),
                'weight_decay': opt.get('weight_decay', 'N/A')
            }
        
        # Training
        summary['epochs'] = self.parsed_config.get('epoches', 'N/A')
        summary['batch_size'] = self.parsed_config.get('train_dataloader', {}).get('batch_size', 'N/A')
        
        return summary
