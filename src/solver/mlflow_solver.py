import time 
import json 
import datetime 
import mlflow 
import os 
import torch

from .det_solver import DetSolver 
from .det_engine import train_one_epoch, evaluate 
from ..misc import dist_utils, profiler_utils 


class MLflowDetSolver(DetSolver):

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        
        self.use_mlflow = dist_utils.is_main_process() and mlflow.active_run() is not None 
        if self.use_mlflow:
            print("MLflowDetSolver: MLflow run detected. Logging will be enabled.")
        else:
            print("MLflowDetSolver: No active MLflow run. Proceeding without MLflow logging.")


    def fit(self, ):
        print("Start training (MLflowDetSolver)")
        self.train()
        args = self.cfg

        n_parameters = sum([p.numel() for p in self.model.parameters() if p.requires_grad])
        print(f"Number of trainable parameters: {n_parameters}")
        if self.use_mlflow:
            mlflow.log_param("trainable_parameters", n_parameters)

        best_stat = {'epoch': -1, }
        start_time = time.time()
        start_epoch = self.last_epoch + 1 

        for epoch in range(start_epoch, args.epoches):
            
            self.train_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)
                
            train_stats = train_one_epoch(
                self.model, 
                self.criterion,
                self.train_dataloader, 
                self.optimizer, 
                self.device, 
                epoch, 
                max_norm=args.clip_max_norm,
                print_freq = args.print_freq,
                ema=self.ema,
                scaler=self.scaler, 
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer
            )
            
            if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                self.lr_scheduler.step()
                
            self.last_epoch += 1
            
            if self.output_dir:
                checkpoint_paths = [self.output_dir / 'last.pth']
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f"checkpoint{epoch:04}.pth")
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(
                        self.state_dict(),
                        checkpoint_path
                    )
                    
            module = self.ema.module if self.ema else self.model

            test_stats, coco_evaluator = evaluate(
                module, 
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device
            )
            
            #! MLFlow Logging:
            if self.use_mlflow:
                
                #! TRAINING STATS LOGGING:
                # mlflow.log_metrics({
                #     f"train_{k}": v for k, v in train_stats.items()
                # }, step=epoch)
                #* LOSS values
                train_loss_metrics = {f"train_{k}": v for k, v in train_stats.items() if 'loss' in k or k == 'loss'}
                mlflow.log_metrics(train_loss_metrics, step=epoch)

                #* LR values
                lr_metrics = {}
                for j, pg in enumerate(self.optimizer.param_groups):
                    lr_metrics[f"train_lr_pg_{j}"] = pg['lr']
                mlflow.log_metrics(lr_metrics, step=epoch)

                # TEST STATS LOGGING:
                # if 'bbox' in test_stats:
                #     coco_metrics = test_stats['bbox']
                #     mlflow.log_metric("test_AP", coco_metrics[0], step=epoch)
                #     mlflow.log_metric("test_AP50", coco_metrics[1], step=epoch)
                #     mlflow.log_metric("test_AP75", coco_metrics[2], step=epoch)
                #     mlflow.log_metric("test_AP_small", coco_metrics[3], step=epoch)
                #     mlflow.log_metric("test_AP_medium", coco_metrics[4], step=epoch)
                #     mlflow.log_metric("test_AP_large", coco_metrics[5], step=epoch)

            
            for k in test_stats:
                if self.writer and dist_utils.is_main_process():
                    for i, v in enumerate(test_stats[k]):
                        self.writer.add_scalar(f"Test/{k}_{i}".format(k), v, epoch)
                    
                if self.use_mlflow and k == "coco_eval_bbox":
                    coco_metrics = test_stats[k]
                    metric_names = [
                        "AP_all_100", "AP_50", "AP_75",
                        "AP_small", "AP_medium", "AP_large",
                        "AR_1", "AR_10", "AR_100", 
                        "AR_small", "AR_medium", "AR_large",
                        "AR_50", "AR_75"
                    ]
                    
                    metric_dict = {
                        f"test_{name}": value for name, value in zip(metric_names, coco_metrics) if value > -1.0
                    }
                    mlflow.log_metrics(metric_dict, step=epoch)
                
                if k in best_stat:
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]
                
                if best_stat['epoch'] == epoch and self.output_dir:
                    dist_utils.save_on_master(self.state_dict(), 
                                              self.output_dir / "best.pth")

                    if self.use_mlflow and k == 'coco_eval_bbox':
                        mlflow.log_metric("best_AP_all_100",
                                          test_stats[k][0], step=epoch)
                        mlflow.log_metric("best_epoch", epoch, step=epoch)

                                                        
            # primary_metric_key = 'coco_eval_bbox'
            # if primary_metric_key in test_stats:
            #     primary_metric = test_stats[primary_metric_key][0] 
            
            # if 'AP' not in best_stat:
            #     best_stat['AP'] = 0.0
                
            # if primary_metric > best_stat['AP']:
            #     best_stat['AP'] = primary_metric
            #     best_stat['epoch'] = epoch
            #     if self.output_dir:
            #         print(f"New best model found at epoch [{epoch}] with AP: {primary_metric}")
            #         best_path = self.output_dir / "best.pth"
            #         dist_utils.save_on_master(self.state_dict(), best_path)

            #         if self.use_mlflow:
            #             mlflow.log_metrics("best_AP", primary_metric, step=epoch)
            #             mlflow.log_metric("best_epoch", epoch, step=epoch)

            print(f"best stat: {best_stat}")

            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                **{f'test_{k}': v for k, v in test_stats.items()},
                'epoch': epoch,
                'n_parameters': n_parameters
            }
            
            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                #! Removing coco eval log saving logic - integrated in mlflow
                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if 'bbox' in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f"{epoch:03}.pth")
                        for name in filenames: 
                            torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                       self.output_dir / "eval" / name)
        
                                       
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds = int(total_time)))
        print(f"Training time {total_time_str}")

        #! MLflow logging [After training completion]
        if self.use_mlflow and self.output_dir:
            print(f"Logging final training artifacts to MLflow...")

            best_path = self.output_dir / "best.pth"
            if os.path.exists(best_path):
                mlflow.log_artifacts(str(best_path),
                                     artifact_path="model_checkpoints")
            else:
                print("Warning: 'best.pth' not found. Skipping artifact logging.")

            log_path = self.output_dir / 'log.txt'
            if os.path.exists(log_path):
                mlflow.log_artifacts(str(log_path))

            print(f"Training 'fit' method complete.")
            # print("Exporting model to ONNX for deployment...")
            # try:
            #     self.load_model(best_path)
            
            
    def val(self, ):
        return super().val()
        
        # self.eval()

        # module = self.ema.module if self.ema else self.model
        # test_stats, coco_evaluator = evaluate(
        #     module, 
        #     self.criterion,
        #     self.postprocessor,
        #     self.val_dataloader,
        #     self.evaluator,
        #     self.device
        # )
        
        # if self.output_dir:
        #     dist_utils.save_on_master(
        #         coco_evaluator.coco_eval["bbox"].eval,
        #         self.output_dir / "eval.pth"
        #     )
            
        # return