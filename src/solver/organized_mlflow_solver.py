"""
Organized MLflow Detection Solver

Uses experiment_tracking modules for organized metric logging:
- scores/ (AP, AR metrics)
- losses/ (training losses)  
- lr/ (learning rates)
- system/ (hardware metrics)
"""

import time
import json
import datetime
import mlflow
import os
import torch

from .det_solver import DetSolver
from .det_engine import train_one_epoch, evaluate
from ..misc import dist_utils

# Use refactored metric organizer
from ..experiment_tracking.utils.metrics import MetricOrganizer


class OrganizedMLflowDetSolver(DetSolver):
    """Detection solver with organized MLflow metric logging"""
    
    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        
        self.use_mlflow = dist_utils.is_main_process() and mlflow.active_run() is not None
        if self.use_mlflow:
            print("OrganizedML flowDetSolver: MLflow run detected. Organized logging enabled.")
        else:
            print("OrganizedMLflowDetSolver: No active MLflow run.")
    
    def fit(self):
        print("Start training (OrganizedMLflowDetSolver)")
        self.train()
        args = self.cfg
        
        n_parameters = sum([p.numel() for p in self.model.parameters() if p.requires_grad])
        print(f"Number of trainable parameters: {n_parameters}")
        if self.use_mlflow:
            mlflow.log_param("trainable_parameters", n_parameters)
        
        best_stat = {'epoch': -1}
        start_time = time.time()
        start_epoch = self.last_epoch + 1
        
        for epoch in range(start_epoch, args.epoches):
            self.train_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)
            
            # Training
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
            
            if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                self.lr_scheduler.step()
            
            self.last_epoch += 1
            
            # Save checkpoints
            if self.output_dir:
                checkpoint_paths = [self.output_dir / 'last.pth']
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f"checkpoint{epoch:04}.pth")
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)
            
            # Validation
            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device
            )
            
            # ========== ORGANIZED MLFLOW LOGGING ==========
            if self.use_mlflow:
                # 1. Training losses (organized)
                loss_metrics = {k: v for k, v in train_stats.items() if 'loss' in k}
                organized_losses = MetricOrganizer.organize_metrics(
                    loss_metrics,
                    prefix="train",
                    use_groups=True
                )
                mlflow.log_metrics(organized_losses, step=epoch)
                
                # 2. Learning rates (organized)
                lr_metrics = {}
                for j, pg in enumerate(self.optimizer.param_groups):
                    lr_metrics[f"lr_pg_{j}"] = pg['lr']
                organized_lrs = MetricOrganizer.organize_metrics(
                    lr_metrics,
                    prefix="train",
                    use_groups=True
                )
                mlflow.log_metrics(organized_lrs, step=epoch)
                
                # 3. Validation scores (organized)
                if 'coco_eval_bbox' in test_stats:
                    coco_metrics = test_stats['coco_eval_bbox']
                    metric_names = [
                        "AP", "AP50", "AP75",
                        "AP_small", "AP_medium", "AP_large",
                        "AR_1", "AR_10", "AR_100",
                        "AR_small", "AR_medium", "AR_large"
                    ]
                    
                    score_metrics = {
                        name: value for name, value in zip(metric_names, coco_metrics)
                        if value > -1.0
                    }
                    
                    organized_scores = MetricOrganizer.organize_metrics(
                        score_metrics,
                        prefix="val",
                        use_groups=True
                    )
                    mlflow.log_metrics(organized_scores, step=epoch)
            
            # Track best model
            for k in test_stats:
                if self.writer and dist_utils.is_main_process():
                    for i, v in enumerate(test_stats[k]):
                        self.writer.add_scalar(f"Test/{k}_{i}", v, epoch)
                
                if k in best_stat:
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]
                
                # Save best model
                if best_stat['epoch'] == epoch and self.output_dir:
                    dist_utils.save_on_master(self.state_dict(), self.output_dir / "best.pth")
                    
                    if self.use_mlflow and k == 'coco_eval_bbox':
                        mlflow.log_metric("best/AP", test_stats[k][0], step=epoch)
                        mlflow.log_metric("best/epoch", epoch, step=epoch)
            
            print(f"best stat: {best_stat}")
            
            # Log to file
            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                **{f'test_{k}': v for k, v in test_stats.items()},
                'epoch': epoch,
                'n_parameters': n_parameters
            }
            
            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")
                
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
        
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print(f"Training time {total_time_str}")
        
        # Log final artifacts
        if self.use_mlflow and self.output_dir:
            print("Logging final artifacts to MLflow...")
            
            best_path = self.output_dir / "best.pth"
            if os.path.exists(best_path):
                mlflow.log_artifact(str(best_path), artifact_path="model_checkpoints")
            
            log_path = self.output_dir / 'log.txt'
            if os.path.exists(log_path):
                mlflow.log_artifact(str(log_path))
    
    def val(self):
        return super().val()
