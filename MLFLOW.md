# MLflow Integration Guide
# RT-DETR Training Pipeline - Refactored Architecture

## Overview

This guide covers the **refactored MLflow integration** for RT-DETR polyp detection training. The new architecture uses modular `experiment_tracking/` components for organized metric logging, model versioning, and production-ready MLOps workflows.

**Last Updated:** November 2025  
**Architecture:** Refactored (experiment_tracking modules)

---

## Table of Contents

1. [Architecture](#architecture)
2. [Quick Start](#quick-start)
3. [Core Components](#core-components)
4. [Training Scripts](#training-scripts)
5. [Organized Metrics](#organized-metrics)
6. [Safety Gates](#safety-gates)
7. [System Metrics](#system-metrics)
8. [Model Registry](#model-registry)
9. [Configuration](#configuration)
10. [Testing & Deployment](#testing--deployment)

---

## Architecture

### New Refactored Structure

```
├── src/
│   ├── experiment_tracking/          # NEW: Refactored MLflow modules
│   │   ├── config/
│   │   │   ├── settings.py          # Pydantic settings (.env support)
│   │   │   └── constants.py         # Metric prefixes, categories
│   │   ├── core/
│   │   │   └── tracker.py           # ExperimentTracker (main)
│   │   ├── logging/
│   │   │   └── model_logger.py      # ModelLogger (modern API)
│   │   ├── metadata/
│   │   │   ├── model_info.py        # ModelVersionInfo
│   │   │   ├── metadata_manager.py  # Metadata creation
│   │   │   └── config_parser.py     # Config parsing
│   │   ├── monitoring/
│   │   │   └── system_metrics.py    # SystemMetricsLogger
│   │   ├── utils/
│   │   │   ├── metrics.py           # MetricOrganizer (key!)
│   │   │   ├── checkpoint_manager.py # Cleanup utils
│   │   │   ├── safe_client.py       # Deduplication
│   │   │   └── signature.py         # Model signatures
│   │   ├── versioning/
│   │   │   └── model_versioning.py  # ModelVersioning
│   │   └── visualization/
│   │       └── mlflow_native.py     # MLflow native charts
│   │
│   ├── solver/
│   │   ├── organized_mlflow_solver.py  # NEW: Organized metrics solver
│   │   ├── mlflow_solver.py            # Basic MLflow solver
│   │   └── det_solver.py                # Base detection solver
│   │
│   └── training_gates/
│       ├── data_sanity_gate.py
│       ├── loss_explosion_gate.py
│       └── performance_regression_gate.py
│
└── tools/
    ├── train_mlflow.py              # Production training script
    └── post_training.py             # Checkpoint cleanup
```

### Training Pipeline Flow

```
┌─────────────────────────────────────────┐
│   tools/train_mlflow.py                 │
│   - CLI argument parsing                │
│   - Initializes ExperimentTracker       │
│   - Starts MLflow run                   │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│   Safety Gates (Pre-Training)           │
│   - DataSanityGate                      │
│   - Validates dataset quality           │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│   OrganizedMLflowDetSolver              │
│   - Runs training loop                  │
│   - Logs ORGANIZED metrics:             │
│     • scores/val/AP                     │
│     • losses/train/total                │
│     • lr/train/lr_pg_0                  │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│   System Metrics (Parallel)             │
│   - CPU, GPU, Memory monitoring         │
│   - Logged to system/* namespace        │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│   Model Export & Registration           │
│   - ONNX export                         │
│   - ModelLogger.log_onnx_model()        │
│   - Sets alias (challenger/champion)    │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│   Post-Training (Optional)              │
│   - tools/post_training.py              │
│   - Checkpoint cleanup (60% storage)    │
└─────────────────────────────────────────┘
```

---

## Quick Start

### 1. Start MLflow Server

```bash
# Local testing
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db

# Network testing
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

### 2. Run Training

```bash
python tools/train_mlflow.py \
  -c configs/rtdetr/rtdetr_r18vd_6x_coco_enhanced_mlflow.yml \
  -t weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth \
  --mlflow-tracking-uri http://192.168.1.50:5000 \
  --mlflow-experiment-name "Polyp-Detection" \
  --mlflow-run-name "baseline-v1.0" \
  --dataset-version "1.0" \
  --register-model \
  --model-alias challenger \
  --enable-system-metrics \
  --enable-data-sanity-gate \
  --export-onnx
```

### 3. View Results

Open MLflow UI: `http://192.168.1.50:5000`

---

## Core Components

### ExperimentTracker
**Location:** `src/experiment_tracking/core/tracker.py`

Main orchestrator for MLflow operations.

**Features:**
- Start/end runs
- Log parameters, metrics, artifacts
- Environment-based config (.env support)
- Clean modern API

**Usage:**
```python
tracker = ExperimentTracker(
    tracking_uri="http://localhost:5000",
    experiment_name="Polyp-Detection",
    run_name="experiment-1",
    enable_tracking=True
)

tracker.start_run()
tracker.log_params({"lr": 0.001, "epochs": 50})
tracker.log_metrics({"val/ap": 0.85}, step=10)
tracker.end_run(status="FINISHED")
```

### MetricOrganizer
**Location:** `src/experiment_tracking/utils/metrics.py`

**THE KEY COMPONENT** - Organizes metrics into clean hierarchies.

**Metric Structure:**
```
scores/        # Model performance (AP, AR)
  ├── val/AP
  ├── val/AP50
  ├── val/AP75
  └── val/AR_*

losses/        # Training losses
  ├── train/total
  ├── train/class_loss
  └── train/bbox_loss

lr/            # Learning rates
  └── train/lr_pg_*

system/        # Hardware metrics
  ├── gpu_0/utilization_percent
  ├── gpu_0/memory_percent
  └── cpu/utilization_percent
```

**Usage:**
```python
from src.experiment_tracking.utils.metrics import MetricOrganizer

# Organize metrics
raw_metrics = {
    "ap": 0.85,
    "ap50": 0.92,
    "loss": 0.45
}

organized = MetricOrganizer.organize_metrics(
    raw_metrics,
    prefix="val",
    use_groups=True
)
# Result: {
#   "scores/val/ap": 0.85,
#   "scores/val/ap50": 0.92,
#   "losses/val/loss": 0.45
# }

mlflow.log_metrics(organized, step=epoch)
```

### OrganizedMLflowDetSolver
**Location:** `src/solver/organized_mlflow_solver.py`

Detection solver with integrated organized metric logging.

**Features:**
- Extends `DetSolver`
- Uses `MetricOrganizer` for all metrics
- Logs to structured namespaces
- Tracks best model automatically

### ModelLogger
**Location:** `src/experiment_tracking/logging/model_logger.py`

Modern MLflow API for model registration (no deprecation warnings).

**Features:**
- ONNX model logging
- Aliases (champion/challenger/staging) - MLflow 2.9+
- Comprehensive metadata
- Automated signature generation

**Usage:**
```python
model_logger = ModelLogger()

model_uri = model_logger.log_onnx_model(
    onnx_model_path="output/model.onnx",
    artifact_path="onnx_models",
    model_name="polyp-detector",
    model_version="1.0.0",
    registered_model_name="polyp-detector-resnet18",
    alias="challenger",
    metadata={"accuracy": 0.92}
)
```

### SystemMetricsLogger
**Location:** `src/experiment_tracking/monitoring/system_metrics.py`

Hardware monitoring with automatic MLflow logging.

**Metrics Tracked:**
- GPU: Utilization, memory, temperature
- CPU: Utilization per core
- Memory: Used, available, percent
- Disk: Usage, I/O

**Usage:**
```python
def metrics_callback(metrics, step):
    mlflow.log_metrics(metrics, step=step)

logger = SystemMetricsLogger(
    log_callback=metrics_callback,
    interval=30,  # seconds
    enable_gpu=True
)

logger.start()
# ... training happens ...
logger.stop()
```

---

## Training Scripts

### tools/train_mlflow.py
**Production-ready training script with all features.**

**Command-line Arguments:**

**Core Training:**
- `-c, --config`: Config file (required)
- `-t, --tuning`: Pretrained weights path
- `--use-amp`: Enable mixed precision
- `--output-dir`: Output directory

**MLflow:**
- `--mlflow-tracking-uri`: MLflow server URI
- `--mlflow-experiment-name`: Experiment name
- `--mlflow-run-name`: Run name
- `--dataset-version`: Dataset version (e.g., "1.0")
- `--model-version`: Model version (e.g., "1.0.0")
- `--register-model`: Register to Model Registry
- `--model-alias`: Set alias (challenger/champion/staging)

**System Metrics:**
- `--enable-system-metrics`: Enable hardware monitoring
- `--metrics-interval`: Logging interval (default: 60s)
- `--disable-gpu-metrics`: Disable GPU monitoring
- `--enable-network-metrics`: Enable network I/O tracking

**Safety Gates:**
- `--enable-data-sanity-gate`: Pre-training validation
- `--enable-loss-explosion-gate`: Runtime monitoring
- `--enable-performance-gate`: Post-training validation

**ONNX Export:**
- `--export-onnx`: Export to ONNX format
- `--input-size`: Input image size (default: 640)
- `--onnx-simplify`: Simplify ONNX graph
- `--onnx-check`: Validate ONNX model

**Example:**
```bash
python tools/train_mlflow.py \
  -c configs/rtdetr/rtdetr_r18vd_6x_coco_enhanced_mlflow.yml \
  -t weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth \
  --mlflow-tracking-uri http://192.168.1.50:5000 \
  --mlflow-experiment-name "Polyp-Detection" \
  --mlflow-run-name "resnet18-v1.0-ds1.0" \
  --dataset-version "1.0" \
  --model-version "1.0.0" \
  --register-model \
  --model-alias challenger \
  --enable-system-metrics \
  --metrics-interval 30 \
  --enable-data-sanity-gate \
  --export-onnx \
  --input-size 640
```

### tools/post_training.py
**Checkpoint cleanup and post-processing.**

**Features:**
- Deletes intermediate checkpoints
- Keeps only `best.pth` and `last.pth`
- Saves ~60% storage
- Logs cleanup stats to MLflow

**Usage:**
```bash
python tools/post_training.py \
  --output-dir output/training_run_1 \
  --run-id <mlflow_run_id> \
  --mlflow-uri http://192.168.1.50:5000
```

---

## Organized Metrics

### Why Organized Metrics?

**Before (Flat):**
```
train_loss
train_loss_bbox
train_lr_pg_0
test_AP
test_AP50
test_AR_1
gpu_0_utilization
```

**After (Organized):**
```
scores/
  val/AP
  val/AP50
  val/AR_1

losses/
  train/total
  train/bbox

lr/
  train/lr_pg_0

system/
  gpu_0/utilization_percent
```

### Configuration

In config file (`rtdetr_r18vd_6x_coco_enhanced_mlflow.yml`):
```yaml
task: organized_mlflow_detection  # Use organized solver
```

### Custom Categorization

Edit `src/experiment_tracking/utils/metrics.py`:

```python
class MetricGroup(Enum):
    SCORES = "scores"       # AP, AR metrics
    LOSSES = "losses"       # Training losses
    LEARNING_RATE = "lr"   # Learning rates
    SYSTEM = "system"       # Hardware
    CUSTOM = "custom"       # Your custom group
```

---

## Safety Gates

### DataSanityGate
**Pre-training validation**

Validates dataset before training starts.

**Checks:**
- Minimum sample counts (train/val)
- Dataset version match
- Image file existence
- Annotation quality
- Corruption detection

**Logged to:** MLflow Parameters (not metrics - cleaner!)

### LossExplosionGate
**Runtime monitoring**

Detects training failures in real-time.

**Checks:**
- NaN/Inf detection
- Loss explosion (10x increase)
- Gradient explosion
- Consecutive loss increases

### PerformanceRegressionGate
**Post-training validation**

Ensures model meets minimum quality.

**Checks:**
- Minimum AP threshold
- Comparison vs production model
- No catastrophic drops

---

## System Metrics

### Metrics Logged

**GPU (per device):**
- `system/gpu_{id}/utilization_percent`
- `system/gpu_{id}/memory_percent`
- `system/gpu_{id}/memory_used_mb`
- `system/gpu_{id}/temperature_celsius`

**CPU:**
- `system/cpu/utilization_percent`
- `system/cpu/count`

**Memory:**
- `system/memory/used_percent`
- `system/memory/available_mb`

**Disk:**
- `system/disk/used_percent`
- `system/disk/available_gb`

### Viewing in MLflow UI

1. Go to your run
2. Click "Metrics" tab
3. Expand "system/" folder
4. Select metrics to visualize

---

## Model Registry

### Aliases (Modern API)

**MLflow 2.9+ uses aliases instead of stages:**

| Alias | Purpose |
|-------|---------|
| `champion` | Current production model |
| `challenger` | New model being evaluated |
| `staging` | Model in staging environment |
| `archived` | Archived/deprecated model |

### Registering Models

**Automatic (during training):**
```bash
python tools/train_mlflow.py \
  ... \
  --register-model \
  --model-alias challenger
```

**Programmatic:**
```python
from src.experiment_tracking.logging.model_logger import ModelLogger

logger = ModelLogger()
model_uri = logger.log_onnx_model(
    onnx_model_path="model.onnx",
    registered_model_name="polyp-detector-resnet18",
    alias="challenger"
)
```

### Promoting Models

```python
from src.experiment_tracking.versioning.model_versioning import ModelVersioning

versioning = ModelVersioning()

# Promote challenger to champion
versioning.promote_model(
    model_name="polyp-detector-resnet18",
    version=3,
    new_alias="champion"
)

# Archive old champion
versioning.set_model_alias(
    model_name="polyp-detector-resnet18",
    version=2,
    alias="archived"
)
```

---

## Configuration

### Environment Variables (.env)

**Optional but recommended**

Create `.env` file:
```bash
# MLflow Server
MLFLOW_TRACKING_URI=http://192.168.1.50:5000
MLFLOW_EXPERIMENT_NAME=Polyp-Detection

# AWS (for production)
# MLFLOW_ARTIFACT_ROOT=s3://my-bucket/mlflow-artifacts

# Model Registry
MLFLOW_REGISTERED_MODEL_PREFIX=rtdetr-polyp
```

**CLI args override .env values!**

### Config Files

**For detection (single-class):**
```yaml
# configs/rtdetr/rtdetr_r18vd_6x_coco_enhanced_mlflow.yml
task: organized_mlflow_detection

PResNet:
  depth: 18

optimizer:
  lr: 0.0001
  type: AdamW
```

---

## Testing & Deployment

### Local Testing

```bash
# 1. Start MLflow server
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db

# 2. Quick test (3 epochs)
python tools/train_mlflow.py \
  -c configs/test_config.yml \
  --mlflow-tracking-uri http://localhost:5000 \
  --mlflow-run-name "quick-test" \
  --dataset-version "test"

# 3. Check MLflow UI
open http://localhost:5000
```

### Network Testing

```bash
# Start server (accessible from network)
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db

# From another machine
python tools/train_mlflow.py \
  --mlflow-tracking-uri http://192.168.1.50:5000 \
  ...
```

### Production Deployment

See [MLOps.md](MLOps.md) for:
- AWS infrastructure setup
- RDS + S3 backend
- ECS MLflow server
- EC2 training instances
- Authentication & security

---

## Troubleshooting

### Metrics Not Organized

**Problem:** Seeing flat metric names (e.g., `train_loss` instead of `losses/train/total`)

**Solution:** Check config uses correct task:
```yaml
task: organized_mlflow_detection  # NOT "detection" or "mlflow_detection"
```

### Gate Metrics Cluttering UI

**Problem:** Gate results showing in Metrics tab

**Solution:** Fixed! Gates now log to Parameters tab only.

### Model Registration Fails

**Problem:** `AttributeError: 'MlflowClient' object has no attribute 'create_model_version'`

**Solution:** Using modern API - already fixed in `ModelLogger.log_onnx_model()`.

### System Metrics Not Logging

**Problem:** No `system/*` metrics

**Solution:**
1. Check `--enable-system-metrics` flag used
2. GPU drivers installed (for GPU metrics)
3. Check MLflow UI under "system/" namespace

---

## Migration Guide

### From Old mlflow_integration/ to New experiment_tracking/

**Old code:**
```python
from src.mlflow_integration.model_logger_v2 import ModelLoggerV2
from src.solver.mlflow_tracker import MLflowTracker
```

**New code:**
```python
from src.experiment_tracking.logging.model_logger import ModelLogger
from src.experiment_tracking.core.tracker import ExperimentTracker
```

**Config change:**
```yaml
# Old
task: enhanced_mlflow_detection

# New
task: organized_mlflow_detection
```

---

## Best Practices

1. **Always use organized metrics** - Set `task: organized_mlflow_detection`
2. **Version datasets** - Use `--dataset-version` flag
3. **Enable gates** - At minimum: `--enable-data-sanity-gate`
4. **System metrics optional** - Use for debugging, disable for faster training
5. **Checkpoint cleanup** - Run `post_training.py` to save storage
6. **Test locally first** - Before production deployment
7. **Use aliases** - `challenger` → `champion` workflow
8. **Meaningful run names** - E.g., `resnet18-v1.0-ds1.0-lr0.0001`

---

## Next Steps

- See [VERSIONING_GUIDE.md](VERSIONING_GUIDE.md) for dataset/model versioning strategies
- See [MLOps.md](MLOps.md) for AWS production deployment
- See [implementation_plan.md](implementation_plan.md) for ML strategies

---

**Documentation Version:** 2.0  
**Last Updated:** November 2025  
**Architecture:** Refactored (experiment_tracking)
