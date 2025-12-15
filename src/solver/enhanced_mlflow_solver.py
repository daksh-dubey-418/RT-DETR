"""
Enhanced MLflow Detection Solver with Robust Tracking

This solver integrates the enhanced MLflow tracking system with:
- Structured metric logging (losses, scores, LRs organized)
- Proper model versioning
- Best model tracking
- Comprehensive artifact management
"""

import time
import json
import datetime
import os
import torch

from .det_solver import DetSolver
from .det_engine import train_one_epoch, evaluate
from ..misc import dist_utils

from .mlflow_tracker import MLflowTracker
from .mlflow_config import MLflowConfig, ModelVersionInfo


class EnhancedMLflowDetSolver(DetSolver):
    """
    Enhanced Detection Solver with robust MLflow tracking
    
    Features:
    - Organized metric logging by category
    - Model versioning and registration
    - Best model tracking with automatic logging
    - Comprehensive parameter and artifact logging
    """
    
    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        
        # Initialize MLflow tracker only on main process
        self.mlflow_tracker = None
        
        if dist_utils.is_main_process():
            # Extract MLflow configuration from cfg if available
            mlflow_config = self._create_mlflow_config(cfg)
            model_version_info = self._create_model_version_info(cfg)
            
            self.mlflow_tracker = MLflowTracker(
                config=mlflow_config,
                model_version_info=model_version_info,
                enable_tracking=True
            )
            
            print("✓ EnhancedMLflowDetSolver initialized with robust tracking")
        else:
            print("EnhancedMLflowDetSolver: Non-main process, MLflow disabled")
    
    def _create_mlflow_config(self, cfg) -> MLflowConfig:
        """Create MLflow configuration from training config"""
        return MLflowConfig(
            tracking_uri=getattr(cfg, 'mlflow_tracking_uri', 'http://127.0.0.1:5000'),
            experiment_name=getattr(cfg, 'mlflow_experiment_name', 'Polyp-Detection'),
            run_name=getattr(cfg, 'mlflow_run_name', None),
            tags={
                'task': 'object_detection',
                'dataset': 'polyp',
                'framework': 'pytorch',
            },
            log_model_checkpoints=True,
            registered_model_name='rtdetr-polyp-detector'
        )
    
    def _create_model_version_info(self, cfg) -> ModelVersionInfo:
        """Create model version information from config"""
        # Extract backbone info from config
        backbone = "ResNet18"  # Default
        if hasattr(cfg, 'PResNet') and hasattr(cfg.PResNet, 'depth'):
            backbone = f"ResNet{cfg.PResNet.depth}"
        
        return ModelVersionInfo(
            model_name="RT-DETR",
            version="1.0.0",
            backbone=backbone,
            input_size=getattr(cfg, 'input_size', 640),
            dataset_version="1.0",
            pretrained_weights=getattr(cfg, 'tuning', None)
        )
    
    def fit(self):
        """Training loop with enhanced MLflow tracking"""
        print("=" * 80)
        print("Starting training with Enhanced MLflow Tracking")
        print("=" * 80)
        
        self.train()
        args = self.cfg
        
        # Count trainable parameters
        n_parameters = sum([p.numel() for p in self.model.parameters() if p.requires_grad])
        print(f"Number of trainable parameters: {n_parameters:,}")
        
        # Log parameters to MLflow
        if self.mlflow_tracker:
            # Log training-specific parameters (avoid duplicates from config)
            self.mlflow_tracker.log_params({
                'trainable_parameters': n_parameters,
                'total_epochs': args.epoches,
                'clip_max_norm': args.clip_max_norm,
            })
        
        # Training state
        best_stat = {'epoch': -1}
        start_time = time.time()
        start_epoch = self.last_epoch + 1
        
        print(f"\nTraining from epoch {start_epoch} to {args.epoches}")
        print("-" * 80)
        
        for epoch in range(start_epoch, args.epoches):
            epoch_start_time = time.time()
            
            # Set epoch for data loaders
            self.train_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)
            
            # ========== TRAINING PHASE ==========
            train_stats = train_one_epoch(
                self.model,
                self.criterion,
                self.train_dataloader,
                self.optimizer,
                self.device,
                epoch,
                max_norm=args.clip_max_norm,
                print_freq=args.print_freq,
                ema=self.ema,
                scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer
            )
            
            # Update learning rate scheduler
            if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                self.lr_scheduler.step()
            
            self.last_epoch += 1
            
            # ========== LOG TRAINING METRICS ==========
            if self.mlflow_tracker:
                # Log training losses (organized)
                self.mlflow_tracker.log_training_metrics(train_stats, epoch)
                
                # Log learning rates
                self.mlflow_tracker.log_learning_rates(self.optimizer, epoch)
            
            # ========== SAVE CHECKPOINTS ==========
            if self.output_dir:
                checkpoint_paths = [self.output_dir / 'last.pth']
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f"checkpoint{epoch:04}.pth")
                
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(
                        self.state_dict(),
                        checkpoint_path
                    )
                    
                    # Log checkpoint to MLflow
                    if self.mlflow_tracker and checkpoint_path.name != 'last.pth':
                        self.mlflow_tracker.log_model_checkpoint(
                            checkpoint_path,
                            checkpoint_type=f"epoch_{epoch}"
                        )
            
            # ========== VALIDATION PHASE ==========
            module = self.ema.module if self.ema else self.model
            
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device
            )
            
            # ========== LOG VALIDATION METRICS ==========
            if self.mlflow_tracker:
                # Log COCO metrics
                if 'coco_eval_bbox' in test_stats:
                    self.mlflow_tracker.log_coco_metrics(
                        test_stats['coco_eval_bbox'],
                        epoch,
                        prefix='val'
                    )
            
            # ========== TRACK BEST MODEL ==========
            for k in test_stats:
                # Log to tensorboard
                if self.writer and dist_utils.is_main_process():
                    for i, v in enumerate(test_stats[k]):
                        self.writer.add_scalar(f"Test/{k}_{i}", v, epoch)
                
                # Track best model
                if k in best_stat:
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]
                
                # Save best model
                if best_stat['epoch'] == epoch and self.output_dir:
                    best_path = self.output_dir / "best.pth"
                    dist_utils.save_on_master(
                        self.state_dict(),
                        best_path
                    )
                    
                    # Log best model to MLflow
                    if self.mlflow_tracker and k == 'coco_eval_bbox':
                        self.mlflow_tracker.log_best_model(
                            metric_value=test_stats[k][0],
                            epoch=epoch,
                            checkpoint_path=best_path
                        )
            
            # ========== EPOCH SUMMARY ==========
            epoch_time = time.time() - epoch_start_time
            print(f"\nEpoch {epoch} Summary:")
            print(f"  Time: {epoch_time:.2f}s")
            print(f"  Best stat: {best_stat}")
            print("-" * 80)
            
            # ========== LOG TO FILE ==========
            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                **{f'test_{k}': v for k, v in test_stats.items()},
                'epoch': epoch,
                'n_parameters': n_parameters,
                'epoch_time': epoch_time
            }
            
            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")
                
                # Save COCO evaluation results
                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if 'bbox' in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f"{epoch:03}.pth")
                        for name in filenames:
                            torch.save(
                                coco_evaluator.coco_eval["bbox"].eval,
                                self.output_dir / "eval" / name
                            )
        
        # ========== TRAINING COMPLETE ==========
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        
        print("\n" + "=" * 80)
        print(f"Training completed in {total_time_str}")
        print(f"Best model at epoch {best_stat['epoch']}")
        print("=" * 80)
        
        # ========== LOG FINAL ARTIFACTS ==========
        if self.mlflow_tracker and self.output_dir:
            print("\nLogging final artifacts to MLflow...")
            
            # Log configuration file
            if hasattr(self.cfg, 'config_file') and os.path.exists(self.cfg.config_file):
                self.mlflow_tracker.log_artifacts(
                    self.cfg.config_file,
                    artifact_type="configs"
                )
            
            # Log training log
            log_path = self.output_dir / 'log.txt'
            if log_path.exists():
                self.mlflow_tracker.log_artifacts(
                    log_path,
                    artifact_type="logs"
                )
            
            # Save run information
            self.mlflow_tracker.save_run_info(self.output_dir)
            
            print("✓ All artifacts logged successfully")
    
    def val(self):
        """Validation with MLflow logging"""
        return super().val()
