"""
Experiment Tracking Constants

Application-level constants that don't change across environments.
"""

from typing import Dict

# Metric organization prefixes
METRIC_PREFIX_TRAIN = "train"
METRIC_PREFIX_VAL = "val"
METRIC_PREFIX_TEST = "test"

# Metric categories
METRIC_CATEGORY_LOSSES = "losses"
METRIC_CATEGORY_SCORES = "scores"
METRIC_CATEGORY_LR = "learning_rates"
METRIC_CATEGORY_METRICS = "metrics"
METRIC_CATEGORY_SYSTEM = "system"

# COCO metric names mapping
COCO_METRIC_NAMES: Dict[str, str] = {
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

# Loss metric names mapping
LOSS_METRIC_NAMES: Dict[str, str] = {
    'loss': 'total_loss',
    'loss_bbox': 'bbox_loss',
    'loss_giou': 'giou_loss',
    'loss_class': 'class_loss',
}

# Optimizer parameter group names
PARAM_GROUP_NAMES: Dict[int, str] = {
    0: "backbone",
    1: "encoder",
    2: "decoder",
}

# Artifact paths
ARTIFACT_PATH_CHECKPOINTS = "checkpoints"
ARTIFACT_PATH_CONFIGS = "configs"
ARTIFACT_PATH_LOGS = "logs"
ARTIFACT_PATH_ONNX = "onnx_models"
ARTIFACT_PATH_ARTIFACTS = "artifacts"

# Model aliases (replacing deprecated stages)
MODEL_ALIAS_CHAMPION = "champion"
MODEL_ALIAS_CHALLENGER = "challenger"
MODEL_ALIAS_STAGING = "staging"
MODEL_ALIAS_ARCHIVED = "archived"

# Core packages for ONNX inference
CORE_PACKAGES = {
    'mlflow', 'onnx', 'onnxruntime', 'onnxruntime-gpu',
    'numpy', 'opencv-python', 'pillow'
}
