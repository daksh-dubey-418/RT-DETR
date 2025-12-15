"""
Ultimate MLflow Training Script for RT-DETR

Complete production-ready training with:
- System metrics logging (CPU, GPU, memory, disk)
- Modern MLflow API (no deprecation warnings)
- Comprehensive model tracking
- Professional model registry
- Automated versioning
- Performance monitoring
- python tools/train_mlflow.py -c configs/rtdetr/rtdetr_r18vd_6x_coco_enhanced_mlflow.yml -t weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth --mlflow-tracking-uri http://127.0.0.1:5000 --mlflow-experiment-name "Polyp-Detection" --mlflow-run-name "baseline-v1.0" --dataset-version "1.0" --register-model --model-alias challenger --enable-system-metrics --enable-data-sanity-gate  --export-onnx
- python tools/train_mlflow.py -c configs\rtdetr\rtdetr_r18vd_polyp_classification.yml -t weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth --mlflow-tracking-uri http://127.0.0.1:5000 --mlflow-experiment-name "Polyp-Classification" --mlflow-run-name "baseline-v1.0" --dataset-version "1.0" --register-model --model-alias challenger --enable-system-metrics --enable-data-sanity-gate  --export-onnx           
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import argparse
import subprocess
import datetime
from pathlib import Path

from src.misc import dist_utils
from src.core import YAMLConfig, yaml_utils
from src.solver import TASKS

# NEW: Use refactored experiment_tracking modules
from src.experiment_tracking.core.tracker import ExperimentTracker
from src.experiment_tracking.config.settings import get_settings
from src.experiment_tracking.metadata.model_info import ModelVersionInfo
from src.experiment_tracking.logging.model_logger import ModelLogger
from src.experiment_tracking.versioning.model_versioning import ModelVersioning
from src.experiment_tracking.monitoring.system_metrics import SystemMetricsLogger
from src.experiment_tracking.utils.signature import SignatureGenerator
from src.experiment_tracking.metadata.metadata_manager import MetadataManager
from src.experiment_tracking.metadata.config_parser import ConfigParser
from src.experiment_tracking.utils.output_dirs import create_run_output_dir
from src.experiment_tracking.utils.checkpoint_manager import cleanup_checkpoints
from src.experiment_tracking.visualization import MetricVisualizer
from src.solver.mlflow_utils import (
    EnvironmentDetector,
    ModelNamingStrategy
)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Ultimate RT-DETR Training with MLflow & System Metrics'
    )
    
    # Training Arguments
    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument('-r', '--resume', type=str)
    parser.add_argument('-t', '--tuning', type=str)
    parser.add_argument('-d', '--device', type=str)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--use-amp', action='store_true')
    parser.add_argument('--output-dir', type=str, help='Output directory (defaults to config value or ./output)')
    parser.add_argument('--test-only', action='store_true', default=False)
    
    # MLflow Arguments
    parser.add_argument('--mlflow-tracking-uri', type=str, default='http://127.0.0.1:5000')
    parser.add_argument('--mlflow-experiment-name', type=str, default='Polyp-Detection')
    parser.add_argument('--mlflow-run-name', type=str)
    parser.add_argument('--model-version', type=str, default='1.0.0')
    parser.add_argument('--dataset-version', type=str, default='1.0')
    parser.add_argument('--register-model', action='store_true')
    parser.add_argument('--model-alias', type=str, 
                       choices=['champion', 'challenger', 'staging', 'archived'],
                       help='Model alias to set (replaces deprecated stages)')
    
    # System Metrics Arguments
    parser.add_argument('--enable-system-metrics', action='store_true',
                       help='Enable system metrics logging (CPU, GPU, memory, disk)')
    parser.add_argument('--metrics-interval', type=int, default=60,
                       help='System metrics logging interval in seconds')
    parser.add_argument('--disable-gpu-metrics', action='store_true',
                       help='Disable GPU metrics logging')
    parser.add_argument('--enable-network-metrics', action='store_true',
                       help='Enable network I/O metrics logging')
    
    # ONNX Export Arguments
    parser.add_argument('--export-onnx', action='store_true')
    parser.add_argument('--input-size', type=int, default=640)
    parser.add_argument('--onnx-simplify', action='store_true')
    parser.add_argument('--onnx-check', action='store_true')
    
    # Safety Gates Arguments
    parser.add_argument('--enable-data-sanity-gate', action='store_true',
                       help='Enable data sanity gate (pre-training validation)')
    parser.add_argument('--enable-loss-explosion-gate', action='store_true',
                       help='Enable loss explosion gate (runtime monitoring)')
    parser.add_argument('--enable-performance-gate', action='store_true',
                       help='Enable performance regression gate (post-training validation)')
    parser.add_argument('--gates-config', type=str,
                       default='src/training_gates/gate_config.yaml',
                       help='Path to gates configuration file')
    
    # Config Override
    parser.add_argument('-u', '--update', nargs='+')
    
    # DDP Arguments
    parser.add_argument('--print-method', type=str, default='builtin')
    parser.add_argument('--print-rank', type=int, default=0)
    parser.add_argument('--local-rank', type=int)
    
    return parser.parse_args()


def export_to_onnx(args, best_checkpoint: Path, output_dir: str) -> Path:
    """Export model to ONNX format"""
    print("\n" + "=" * 80)
    print("Exporting model to ONNX format")
    print("=" * 80)
    
    onnx_output_path = Path(output_dir) / 'model.onnx'
    export_script_path = Path(__file__).parent / 'export_onnx.py'
    
    if not export_script_path.exists():
        raise FileNotFoundError(f"Export script not found: {export_script_path}")
    
    cmd = [
        sys.executable,
        str(export_script_path),
        '--config', args.config,
        '--resume', str(best_checkpoint),
        '--output_file', str(onnx_output_path),
        '--input_size', str(args.input_size)
    ]
    
    if args.onnx_check:
        cmd.append('--check')
    if args.onnx_simplify:
        cmd.append('--simplify')
    
    print(f"Export command: {' '.join(cmd)}")
    
    try:
        subprocess.run(cmd, check=True, text=True)
        print(f"✓ ONNX export successful: {onnx_output_path}")
        return onnx_output_path
    except subprocess.CalledProcessError as e:
        print(f"✗ ONNX export failed with return code {e.returncode}")
        raise e


def main():
    """Main training function"""
    args = parse_args()
    
    # Setup distributed training
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)
    
    # Validate arguments
    assert not all([args.tuning, args.resume]), \
        'Cannot use both --tuning and --resume simultaneously'
    
    # Parse config updates
    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({
        k: v for k, v in args.__dict__.items()
        if k not in ['update'] and v is not None
    })
    
    # Load configuration
    cfg = YAMLConfig(args.config, **update_dict)
    
    # Add MLflow config to cfg
    cfg.mlflow_tracking_uri = args.mlflow_tracking_uri
    cfg.mlflow_experiment_name = args.mlflow_experiment_name
    cfg.mlflow_run_name = args.mlflow_run_name
    
    print("\n" + "=" * 80)
    print("Configuration loaded")
    print("=" * 80)
    
    # Setup MLflow (only on main process)
    mlflow_tracker = None
    model_logger = None
    version_manager = None
    system_metrics_logger = None
    
    if dist_utils.is_main_process():
        # Initialize refactored experiment_tracking components  
        model_logger = ModelLogger()
        version_manager = ModelVersioning()
        
        # Setup model version info
        backbone = "ResNet18"
        if hasattr(cfg, 'PResNet') and hasattr(cfg.PResNet, 'depth'):
            backbone = f"ResNet{cfg.PResNet.depth}"
        
        model_version_info = ModelVersionInfo(
            model_name="RT-DETR",
            version=args.model_version,
            backbone=backbone,
            input_size=args.input_size,
            dataset_version=args.dataset_version,
            pretrained_weights=args.tuning
        )
        
        # Create tracker with new API
        mlflow_tracker = ExperimentTracker(
            tracking_uri=args.mlflow_tracking_uri,
            experiment_name=args.mlflow_experiment_name,
            run_name=args.mlflow_run_name,
            model_version_info=model_version_info,
            tags={
                'training_script': 'train_experiment_tracking.py',
                'use_amp': str(args.use_amp),
                'model_version': args.model_version,
                'dataset_version': args.dataset_version,
                'system_metrics_enabled': str(args.enable_system_metrics),
            },
            enable_tracking=True
        )
        
        # Start MLflow run
        mlflow_tracker.start_run()
        
        # Log parameters
        mlflow_tracker.log_params(cfg.__dict__)
        
        # Log config file
        if os.path.exists(args.config):
            mlflow_tracker.log_artifacts(
                Path(args.config),
                artifact_type="configs"
            )
        
        # Setup system metrics logging
        if args.enable_system_metrics:
            print("\n" + "=" * 80)
            print("Setting up system metrics logging")
            print("=" * 80)
            
            # Create system metrics logger with callback
            def metrics_callback(metrics, step):
                import mlflow
                if mlflow.active_run():
                    mlflow.log_metrics(metrics, step=step)
            
            system_metrics_logger = SystemMetricsLogger(
                log_callback=metrics_callback,
                interval=args.metrics_interval,
                enable_gpu=not args.disable_gpu_metrics,
                enable_disk=True,
                enable_network=args.enable_network_metrics
            )
            
            # Start monitoring
            system_metrics_logger.start()
            
            # Log initial snapshot
            system_metrics_logger.log_snapshot(step=0)
    
    try:
        # ========== INITIALIZE LOSS EXPLOSION GATE ==========
        loss_explosion_gate = True
        if args.enable_loss_explosion_gate and not args.test_only:
            from src.training_gates import LossExplosionGate, GateConfig
            
            print("\n" + "=" * 80)
            print("Initializing Loss Explosion Gate")
            print("=" * 80)
            
            # Load gate configuration
            gate_config = GateConfig.from_yaml(Path(args.gates_config))
            
            # Create gate
            loss_explosion_gate = LossExplosionGate(gate_config, mlflow_tracker)
            
            print("✓ Loss Explosion Gate initialized")
            print(f"  - NaN detection: {'enabled' if gate_config.loss_explosion.check_nan else 'disabled'}")
            print(f"  - Loss explosion threshold: {gate_config.loss_explosion.loss_explosion_threshold}x")
            print(f"  - Divergence threshold: {gate_config.loss_explosion.consecutive_increase_threshold} consecutive increases")
            print(f"  - Gradient explosion threshold: {gate_config.loss_explosion.gradient_explosion_threshold}")
        
        # ========== DATA SANITY GATE ==========
        if args.enable_data_sanity_gate and not args.test_only and dist_utils.is_main_process():
            from src.training_gates import DataSanityGate, GateConfig
            
            print("\n" + "=" * 80)
            print("Running Data Sanity Gate")
            print("=" * 80)
            
            # Load gate configuration
            gate_config = GateConfig.from_yaml(Path(args.gates_config))
            
            # Update expected dataset version if provided
            if args.dataset_version:
                gate_config.data_sanity.expected_dataset_version = args.dataset_version
            
            # Create gate
            data_sanity_gate = DataSanityGate(gate_config, mlflow_tracker)
            
            # Determine COCO paths from config
            train_dataset_cfg = cfg.yaml_cfg.get('train_dataloader', {}).get('dataset', {})
            val_dataset_cfg = cfg.yaml_cfg.get('val_dataloader', {}).get('dataset', {})
            
            # Get annotation file paths directly from config
            train_coco_path = Path(train_dataset_cfg.get('ann_file', ''))
            val_coco_path = Path(val_dataset_cfg.get('ann_file', ''))
            
            # Verify paths exist
            if not train_coco_path.exists():
                print(f"⚠ Warning: Training annotation file not found: {train_coco_path}")
                print("  Skipping Data Sanity Gate - please check your dataset paths")
                if mlflow_tracker:
                    mlflow_tracker.log_params({
                        'data_sanity_gate.skipped': 'true',
                        'data_sanity_gate.reason': 'annotation_file_not_found'
                    })
            elif not val_coco_path.exists():
                print(f"⚠ Warning: Validation annotation file not found: {val_coco_path}")
                print("  Skipping Data Sanity Gate - please check your dataset paths")
                if mlflow_tracker:
                    mlflow_tracker.log_params({
                        'data_sanity_gate.skipped': 'true',
                        'data_sanity_gate.reason': 'annotation_file_not_found'
                    })
            else:
            
                # Run validation
                gate_result = data_sanity_gate.validate(
                    coco_train_path=train_coco_path,
                    coco_val_path=val_coco_path,
                    dataset_version=args.dataset_version
                )
                
                # Log result to MLflow
                if mlflow_tracker:
                    gate_result.log_to_mlflow(mlflow_tracker, step=0)
                
                # Check if gate passed
                if not gate_result.passed:
                    print(f"\n✗ Data Sanity Gate FAILED: {gate_result.message}")
                    print("\nSuggestions:")
                    print("  - Check your dataset paths and COCO annotations")
                    print("  - Verify minimum sample requirements in gate_config.yaml")
                    print("  - Review diagnostics logged to MLflow")
                    
                    if mlflow_tracker:
                        mlflow_tracker.end_run(status="FAILED")
                    
                    sys.exit(1)
                
                print(f"\n✓ Data Sanity Gate PASSED: {gate_result.message}")
        
        # ========== TRAINING/VALIDATION ==========
        solver = TASKS[cfg.yaml_cfg['task']](cfg)
        
        # Attach Loss Explosion Gate to solver
        if loss_explosion_gate is not None:
            solver.loss_explosion_gate = loss_explosion_gate
        
        if args.test_only:
            print("\n" + "=" * 80)
            print("Running validation only")
            print("=" * 80)
            solver.val()
        else:
            print("\n" + "=" * 80)
            print("Starting training")
            print("=" * 80)
            solver.fit()
        
        # ========== PERFORMANCE REGRESSION GATE ==========
        performance_gate_passed = True
        if args.enable_performance_gate and not args.test_only and dist_utils.is_main_process():
            from src.training_gates import PerformanceRegressionGate, GateConfig
            
            print("\n" + "=" * 80)
            print("Running Performance Regression Gate")
            print("=" * 80)
            
            # Load gate configuration
            gate_config = GateConfig.from_yaml(Path(args.gates_config))
            
            # Create gate
            performance_gate = PerformanceRegressionGate(gate_config, mlflow_tracker)
            
            # Get the last test_stats from solver (if available)
            # This assumes the solver stores the last evaluation results
            if hasattr(solver, 'last_test_stats') and hasattr(solver, 'last_coco_evaluator'):
                gate_result = performance_gate.validate(
                    coco_evaluator=solver.last_coco_evaluator,
                    test_stats=solver.last_test_stats,
                    production_model_name=gate_config.performance_regression.production_model_name
                )
                
                # Log result to MLflow
                if mlflow_tracker:
                    gate_result.log_to_mlflow(mlflow_tracker, step=solver.last_epoch)
                
                # Check if gate passed
                if not gate_result.passed:
                    print(f"\n✗ Performance Regression Gate FAILED: {gate_result.message}")
                    print("\nSuggestions:")
                    print("  - Train for more epochs")
                    print("  - Adjust hyperparameters (learning rate, batch size)")
                    print("  - Check if dataset quality is sufficient")
                    print("  - Review diagnostics logged to MLflow")
                    
                    performance_gate_passed = False
                else:
                    print(f"\n✓ Performance Regression Gate PASSED: {gate_result.message}")
            else:
                print("⚠ Warning: No evaluation results available")
                print("  Skipping Performance Regression Gate")
                print("  Make sure validation runs during training")
        
        # ========== ONNX EXPORT & MODEL REGISTRATION ==========
        if args.export_onnx and not args.test_only and dist_utils.is_main_process():
            # Only export if performance gate passed (or not enabled)
            if not performance_gate_passed:
                print("\n" + "=" * 80)
                print("✗ Skipping ONNX export - Performance Regression Gate failed")
                print("=" * 80)
                
                if mlflow_tracker:
                    mlflow_tracker.end_run(status="FAILED")
                
                sys.exit(1)
            
            # Get output_dir from config or args
            output_dir = args.output_dir if args.output_dir else getattr(cfg, 'output_dir', './output')
            best_checkpoint = Path(output_dir) / 'best.pth'
            
            if best_checkpoint.exists():
                # Export to ONNX
                onnx_path = export_to_onnx(args, best_checkpoint, output_dir)
                
                # Log as artifact (always)
                if mlflow_tracker:
                    mlflow_tracker.log_artifacts(
                        onnx_path,
                        artifact_type="onnx_models"
                    )
                
                # Register to Model Registry (if requested)
                if args.register_model and model_logger:
                    try:
                        # Get configuration
                        num_classes = getattr(cfg, 'num_classes', 1)
                        backbone = model_version_info.backbone
                        
                        # Generate model names
                        registry_name, artifact_path, file_name = ModelNamingStrategy.generate_model_name(
                            task_type="detection",
                            num_classes=num_classes,
                            backbone=backbone.lower(),
                            dataset="polyp",
                            version=None
                        )
                        
                        model_type = "detector" if num_classes == 1 else "classifier"
                        
                        # Parse configuration
                        print("  Parsing configuration...")
                        config_parser = ConfigParser(args.config)
                        hyperparameters = config_parser.extract_hyperparameters()
                        architecture_summary = config_parser.get_model_architecture_summary()
                        training_summary = config_parser.get_training_summary()
                        
                        print(f"  Architecture: {architecture_summary}")
                        print(f"  Extracted {len(hyperparameters)} hyperparameters")
                        
                        # Create comprehensive metadata
                        metadata = MetadataManager.create_model_metadata(
                            model_type=model_type,
                            task="object_detection",
                            framework="RT-DETR",
                            backbone=backbone,
                            input_size=args.input_size,
                            num_classes=num_classes,
                            model_version=args.model_version,
                            dataset_version=args.dataset_version,
                            training_config=hyperparameters
                        )
                        
                        # Add architecture summary
                        metadata["model.architecture"] = architecture_summary
                        
                        # Add system metrics info if enabled
                        if args.enable_system_metrics:
                            metadata["system_metrics.enabled"] = "true"
                            metadata["system_metrics.interval"] = str(args.metrics_interval)
                            metadata["system_metrics.gpu_enabled"] = str(not args.disable_gpu_metrics)
                        
                        # Create tags
                        tags = MetadataManager.create_model_tags(
                            model_type=model_type,
                            backbone=backbone,
                            dataset_version=args.dataset_version,
                            stage="development"
                        )
                        
                        # Add system metrics tag
                        if args.enable_system_metrics:
                            tags["system_metrics"] = "enabled"
                        
                        # Generate description
                        additional_info = f"""
**Architecture**: {architecture_summary}

**Training Configuration**:
- Optimizer: {training_summary.get('optimizer', {}).get('type', 'N/A')}
- Learning Rate: {training_summary.get('optimizer', {}).get('lr', 'N/A')}
- Batch Size: {training_summary.get('batch_size', 'N/A')}
- Epochs: {training_summary.get('epochs', 'N/A')}
- Mixed Precision: {args.use_amp}

**System Monitoring**:
- System Metrics: {'Enabled' if args.enable_system_metrics else 'Disabled'}
- Metrics Interval: {args.metrics_interval}s
- GPU Monitoring: {'Enabled' if not args.disable_gpu_metrics else 'Disabled'}

**Hyperparameters**: {len(hyperparameters)} parameters logged
"""
                        
                        description = MetadataManager.generate_model_description(
                            model_type=model_type,
                            num_classes=num_classes,
                            backbone=backbone,
                            input_size=args.input_size,
                            dataset_version=args.dataset_version,
                            model_version=args.model_version,
                            additional_info=additional_info
                        )
                        
                        # Get environment dependencies
                        pip_requirements = EnvironmentDetector.get_core_requirements()
                        
                        # Log model with modern API
                        model_uri = model_logger.log_onnx_model(
                            onnx_model_path=onnx_path,
                            artifact_path=artifact_path,
                            model_name=registry_name,
                            model_version=args.model_version,
                            input_size=args.input_size,
                            num_classes=num_classes,
                            metadata=metadata,
                            pip_requirements=pip_requirements,
                            registered_model_name=registry_name,
                            tags=tags,
                            description=description,
                            alias=args.model_alias
                        )
                        
                        if model_uri:
                            print(f"\n✓ Model registered successfully!")
                            print(f"  Registry: models:/{registry_name}/latest")
                            if args.model_alias:
                                print(f"  Alias: {args.model_alias}")
                        
                    except Exception as e:
                        print(f"⚠ Warning: Failed to register model: {e}")
                        print("  ONNX model is still available as artifact")
            else:
                print(f"⚠ Warning: Best checkpoint not found at {best_checkpoint}")
        
        # ========== CLEANUP ==========
        if system_metrics_logger:
            print("\n" + "=" * 80)
            print("Stopping system metrics logging")
            print("=" * 80)
            system_metrics_logger.stop()
        
        # ========== SUCCESS ==========
        if mlflow_tracker:
            mlflow_tracker.end_run(status="FINISHED")
        
        print("\n" + "=" * 80)
        print("✓ Training pipeline completed successfully")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n✗ Training failed with error: {e}")
        
        # Stop system metrics logger
        if system_metrics_logger:
            system_metrics_logger.stop()
        
        if mlflow_tracker:
            mlflow_tracker.end_run(status="FAILED")
        
        raise e
    
    finally:
        dist_utils.cleanup()


if __name__ == '__main__':
    main()
