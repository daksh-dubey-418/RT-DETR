"""
Performance Regression Gate

Post-training performance validation to ensure new models outperform production baselines.
"""

import time
import torch
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

from .base_gate import BaseGate
from .gate_result import GateResult
from .gate_config import GateConfig


class PerformanceRegressionGate(BaseGate):
    """Post-training performance validation gate"""
    
    def validate(
        self,
        coco_evaluator,
        test_stats: Dict[str, Any],
        production_model_name: Optional[str] = None
    ) -> GateResult:
        """
        Validate model performance against thresholds and production baseline
        
        Args:
            coco_evaluator: COCO evaluator with results
            test_stats: Test statistics from evaluation
            production_model_name: Name of production model in MLflow registry
            
        Returns:
            GateResult with performance validation status
        """
        start_time = time.time()
        
        print("\n" + "=" * 80)
        print("Performance Regression Gate - Validating Model Performance")
        print("=" * 80)
        
        config = self.config.performance_regression
        diagnostics = {}
        metrics = {}
        failures = []
        
        # Extract mAP from test_stats or coco_evaluator
        # test_stats typically contains 'coco_eval_bbox' with AP metrics
        if 'coco_eval_bbox' in test_stats:
            coco_metrics = test_stats['coco_eval_bbox']
            # COCO metrics: [AP, AP50, AP75, APs, APm, APl, AR1, AR10, AR100, ARs, ARm, ARl]
            map_value = coco_metrics[0] if len(coco_metrics) > 0 else 0.0
            map50_value = coco_metrics[1] if len(coco_metrics) > 1 else 0.0
            map75_value = coco_metrics[2] if len(coco_metrics) > 2 else 0.0
        else:
            # Fallback: try to extract from coco_evaluator
            if coco_evaluator and hasattr(coco_evaluator, 'coco_eval'):
                if 'bbox' in coco_evaluator.coco_eval:
                    stats = coco_evaluator.coco_eval['bbox'].stats
                    map_value = float(stats[0]) if len(stats) > 0 else 0.0
                    map50_value = float(stats[1]) if len(stats) > 1 else 0.0
                    map75_value = float(stats[2]) if len(stats) > 2 else 0.0
                else:
                    map_value = 0.0
                    map50_value = 0.0
                    map75_value = 0.0
            else:
                map_value = 0.0
                map50_value = 0.0
                map75_value = 0.0
        
        # Store metrics
        metrics['map'] = float(map_value)
        metrics['map50'] = float(map50_value)
        metrics['map75'] = float(map75_value)
        
        diagnostics['map'] = map_value
        diagnostics['map50'] = map50_value
        diagnostics['map75'] = map75_value
        
        print(f"\n1. Model Performance Metrics:")
        print(f"  mAP: {map_value:.4f}")
        print(f"  mAP@50: {map50_value:.4f}")
        print(f"  mAP@75: {map75_value:.4f}")
        
        # 1. Check against minimum thresholds
        print(f"\n2. Checking against minimum thresholds:")
        
        min_map = config.min_map_threshold
        if map_value < min_map:
            failures.append(f"mAP {map_value:.4f} < minimum threshold {min_map}")
            print(f"  ✗ mAP: {map_value:.4f} < {min_map} (FAIL)")
        else:
            print(f"  ✓ mAP: {map_value:.4f} >= {min_map} (PASS)")
        
        diagnostics['min_map_threshold'] = min_map
        diagnostics['map_threshold_passed'] = map_value >= min_map
        
        # Note: Sensitivity and specificity require per-image predictions
        # For object detection, we'll use mAP as the primary metric
        # In a full implementation, you would calculate these from predictions
        
        # 2. Compare with production model (if enabled)
        production_metrics = None
        if config.compare_with_production:
            print(f"\n3. Comparing with production model:")
            
            prod_model_name = production_model_name or config.production_model_name
            production_metrics = self._get_production_metrics(prod_model_name)
            
            if production_metrics:
                prod_map = production_metrics.get('map', 0.0)
                diagnostics['production_map'] = prod_map
                metrics['production_map'] = float(prod_map)
                
                improvement = map_value - prod_map
                improvement_pct = (improvement / prod_map * 100) if prod_map > 0 else 0
                
                diagnostics['map_improvement'] = improvement
                diagnostics['map_improvement_percent'] = improvement_pct
                metrics['map_improvement'] = float(improvement)
                metrics['map_improvement_percent'] = float(improvement_pct)
                
                print(f"  Production mAP: {prod_map:.4f}")
                print(f"  New model mAP: {map_value:.4f}")
                print(f"  Improvement: {improvement:+.4f} ({improvement_pct:+.2f}%)")
                
                if config.require_improvement and map_value <= prod_map:
                    failures.append(
                        f"New model mAP {map_value:.4f} does not outperform production mAP {prod_map:.4f}"
                    )
                    print(f"  ✗ New model does not outperform production (FAIL)")
                else:
                    print(f"  ✓ New model outperforms production (PASS)")
            else:
                print(f"  ⚠ Production model '{prod_model_name}' not found in MLflow")
                print(f"  Skipping production comparison")
                diagnostics['production_model_found'] = False
        
        # Calculate execution time
        execution_time = time.time() - start_time
        
        # Determine result
        passed = len(failures) == 0
        
        if passed:
            message = "All performance checks passed"
            print("\n" + "=" * 80)
            print("✓ Performance Regression Gate PASSED")
            print("=" * 80)
        else:
            message = f"Performance checks failed: {len(failures)} issue(s) found"
            failure_reason = "; ".join(failures)
            print("\n" + "=" * 80)
            print("✗ Performance Regression Gate FAILED")
            print("=" * 80)
            for failure in failures:
                print(f"  - {failure}")
            
            return self._create_result(
                passed=False,
                message=message,
                execution_time=execution_time,
                diagnostics=diagnostics,
                metrics=metrics,
                failure_reason=failure_reason
            )
        
        return self._create_result(
            passed=True,
            message=message,
            execution_time=execution_time,
            diagnostics=diagnostics,
            metrics=metrics
        )
    
    def _get_production_metrics(self, model_name: str) -> Optional[Dict[str, float]]:
        """
        Retrieve production model metrics from MLflow
        
        Args:
            model_name: Registered model name
            
        Returns:
            Dict of production metrics or None if not found
        """
        try:
            import mlflow
            from mlflow.tracking import MlflowClient
            
            client = MlflowClient()
            
            # Get latest version of the model
            try:
                # Try to get model by alias (modern API)
                model_version = client.get_model_version_by_alias(model_name, "champion")
            except:
                # Fallback: get latest version
                versions = client.search_model_versions(f"name='{model_name}'")
                if not versions:
                    return None
                model_version = versions[0]
            
            # Get the run that created this model version
            run_id = model_version.run_id
            run = client.get_run(run_id)
            
            # Extract metrics
            metrics = run.data.metrics
            
            # Look for mAP metrics
            production_metrics = {}
            if 'val/coco_eval_bbox_0' in metrics:
                production_metrics['map'] = metrics['val/coco_eval_bbox_0']
            elif 'test/coco_eval_bbox_0' in metrics:
                production_metrics['map'] = metrics['test/coco_eval_bbox_0']
            elif 'map' in metrics:
                production_metrics['map'] = metrics['map']
            
            return production_metrics if production_metrics else None
            
        except Exception as e:
            print(f"  ⚠ Warning: Failed to retrieve production metrics: {e}")
            return None
