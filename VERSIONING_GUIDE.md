# Dataset & Model Versioning Guide
# RT-DETR Polyp Detection - Production ML Strategy

## Overview

This guide provides comprehensive strategies for managing dataset versions, model versions, and training workflows for the RT-DETR polyp detection project. It covers both use cases: **single-class detection** and **multi-class classification**.

**Last Updated:** November 2025

---

## Table of Contents

1. [Use Cases](#use-cases)
2. [Dataset Versioning](#dataset-versioning)
3. [Model Versioning](#model-versioning)
4. [Training Strategies](#training-strategies)
5. [Workflow Automation](#workflow-automation)
6. [CI/CD Integration](#cicd-integration)
7. [Best Practices](#best-practices)

---

## Use Cases

### Use Case 1: Polyp Detection (Single-Class)
**Objective:** Detect polyps in colonoscopy videos/images

**Classes:** 1 (`polyp`)

**Metrics:**
- Sensitivity (Recall) ≥ 90%
- Real-time performance ≥ 25 FPS

**Model Registry Name:** `polyp-detector-resnet18`

**MLflow Experiment:** `Polyp-Detection`

### Use Case 2: Polyp Classification (Multi-Class)
**Objective:** Detect AND classify polyp types

**Classes:** 2 (`adenoma`, `hyperplastic`)

**Metrics:**
- Sensitivity ≥ 85%
- Specificity ≥ 80% (classification accuracy)
- Real-time performance ≥ 25 FPS

**Model Registry Name:** `polyp-classifier-resnet18`

**MLflow Experiment:** `Polyp-Classification`

---

## Dataset Versioning

### Semantic Versioning for Datasets

**Format:** `v<major>.<minor>.<patch>`

```
v1.0.0 → v1.1.0 → v1.2.0 → v2.0.0
  │        │        │         │
  │        │        │         └─ Major: New classes, format changes
  │        │        └─────────── Patch: Bug fixes, corrections
  │        └──────────────────── Minor: New data added
  └───────────────────────────── Initial release
```

### Versioning Rules

#### Major Version (v2.0.0)
**When to bump:**
- Change from single-class to multi-class
- New classes added
- Annotation format changed
- Dataset merge/split

**Example:**
```
v1.x.x → v2.0.0
Reason: Added classification (adenoma vs hyperplastic)
```

#### Minor Version (v1.1.0)
**When to bump:**
- New images/videos added
- Significant data augmentation
- Re-annotation of existing data
- Quality improvements

**Example:**
```
v1.0.0 → v1.1.0
Reason: Added 50 new polyp cases from clinical trial
```

#### Patch Version (v1.0.1)
**When to bump:**
- Fixed incorrect annotations
- Removed duplicates
- Metadata corrections
- Documentation updates

**Example:**
```
v1.0.0 → v1.0.1
Reason: Fixed 15 mislabeled bounding boxes
```

### Dataset Directory Structure

```
datasets/
├── polyp-detection-v1.0.0/         # Single-class detection
│   ├── annotations/
│   │   ├── instances_train2017.json
│   │   ├── instances_val2017.json
│   │   └── instances_test2017.json       # Hold-out test set
│   ├── train2017/                         # Training images
│   ├── val2017/                           # Validation images
│   ├── test2017/                          # Test images (benchmark)
│   ├── dataset.json                       # Metadata (see below)
│   └── README.md
│
├── polyp-detection-v1.1.0/         # Updated dataset
│   ├── ...
│   └── dataset.json
│
└── polyp-classification-v1.0.0/    # Multi-class
    ├── annotations/
    │   ├── instances_train2017.json       # 2 classes
    │   ├── instances_val2017.json
    │   └── instances_test2017.json
    ├── train2017/
    ├── val2017/
    ├── test2017/
    ├── dataset.json
    └── README.md
```

### dataset.json Schema

```json
{
  "version": "1.2.0",
  "use_case": "polyp-detection",
  "num_classes": 1,
  "classes": ["polyp"],
  "split_sizes": {
    "train": 426,
    "val": 107,
    "test": 50
  },
  "data_sources": [
    "Kvasir-SEG",
    "CVC-ClinicDB",
    "In-house data batch 1"
  ],
  "annotation_quality": {
    "reviewed_by": "Dr. John Doe (Gastroenterologist)",
    "inter_annotator_agreement": 0.95,
    "annotation_tool": "CVAT"
  },
  "statistics": {
    "total_images": 583,
    "total_annotations": 612,
    "avg_polyps_per_image": 1.05,
    "image_resolution": "variable (512-1920px)"
  },
  "changelog": [
    {
      "version": "1.2.0",
      "date": "2025-01-15",
      "changes": "Added 50 new cases with challenging lighting conditions",
      "added_by": "Data Team"
    },
    {
      "version": "1.1.0",
      "date": "2025-01-01",
      "changes": "Re-annotated 30 low-quality images"
    },
    {
      "version": "1.0.0",
      "date": "2024-12-01",
      "changes": "Initial dataset release"
    }
  ],
  "validation": {
    "sanity_checks_passed": true,
    "missing_images": 0,
    "corrupt_images": 0,
    "min_bbox_size": 10,
    "max_bbox_size": 512
  }
}
```

---

## Model Versioning

### Semantic Versioning for Models

**Format:** `v<major>.<minor>.<patch>`

```
v1.0.0 → v1.1.0 → v1.2.0 → v2.0.0
  │        │        │         │
  │        │        │         └─ Major: Architecture change, new use case
  │        │        └─────────── Patch: Bug fix, small update
  │        └──────────────────── Minor: Dataset update, hyperparameter tuning
  └───────────────────────────── Initial release
```

### Versioning Rules

#### Major Version (v2.0.0)
- Architecture change (ResNet18 → ResNet50)
- New use case (detection → classification)
- Breaking changes in inference API

#### Minor Version (v1.1.0)
- Trained on new dataset version
- Hyperparameter tuning
- Performance improvements

#### Patch Version (v1.0.1)
- Bug fixes (post-processing, NMS)
- Metadata corrections
- Re-export with fixes

### MLflow Model Registry Structure

```
MLflow Model Registry
│
├── polyp-detector-resnet18                    # Registry name
│   ├── Version 1 (v1.0.0)
│   │   ├── Alias: "champion" (production)
│   │   ├── Dataset: v1.0.0
│   │   └── AP: 0.85
│   │
│   ├── Version 2 (v1.1.0)
│   │   ├── Alias: "archived"
│   │   ├── Dataset: v1.1.0
│   │   └── AP: 0.87
│   │
│   └── Version 3 (v1.2.0)
│       ├── Alias: "challenger" (candidate)
│       ├── Dataset: v1.2.0
│       └── AP: 0.89
│
└── polyp-classifier-resnet18                  # Multi-class
    ├── Version 1 (v1.0.0)
    │   ├── Alias: "champion"
    │   ├── Dataset: classification-v1.0.0
    │   └── mAP: 0.82
    │
    └── Version 2 (v1.1.0)
        ├── Alias: "challenger"
        ├── Dataset: classification-v1.1.0
        └── mAP: 0.84
```

### Model Aliases (Modern MLflow API)

| Alias | Purpose | CI/CD Stage |
|-------|---------|-------------|
| `champion` | Current production | Deployed to production |
| `challenger` | New model candidate | Staging/testing |
| `staging` | Pre-production testing | QA environment |
| `archived` | Deprecated/old version | Rollback option |

---

## Training Strategies

### Decision Matrix: Fine-Tune vs Train from Scratch

| Scenario | Strategy | Reason | Epochs |
|----------|----------|--------|--------|
| **New dataset version (minor)** | Fine-tune from last checkpoint | Faster convergence, retains features | 20-30 |
| **New dataset version (major)** | Train from pretrained weights | Fundamental changes, start fresh | 50-100 |
| **New use case (classification)** | Train from pretrained weights | Different task | 50-100 |
| **Dataset bug fix (patch)** | Fine-tune from last checkpoint | Minimal changes | 10-20 |
| **Performance regression** | Train from pretrained weights | Try different hyperparams | 50-100 |
| **Hyperparameter tuning** | Train from pretrained weights | Avoid overfitting to old config | 50-100 |

### Use Case 1: Single-Class Detection

#### Initial Training (v1.0.0)
```bash
python tools/train_mlflow.py \
  -c configs/rtdetr/rtdetr_r18vd_6x_coco_enhanced_mlflow.yml \
  -t weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth \
  --mlflow-experiment-name "Polyp-Detection" \
  --mlflow-run-name "v1.0.0-resnet18-ds1.0" \
  --model-version "1.0.0" \
  --dataset-version "1.0" \
  --register-model \
  --model-alias challenger \
  --enable-data-sanity-gate
```

**Config:**
```yaml
task: organized_mlflow_detection
epochs: 50
lr: 0.0001
batch_size: 4
num_classes: 1
```

#### Incremental Update (v1.1.0)
```bash
# Download best checkpoint from v1.0.0
mlflow artifacts download \
  --run-id <v1.0.0_run_id> \
  --artifact-path model_checkpoints/best.pth

# Fine-tune from previous version
python tools/train_mlflow.py \
  -c configs/rtdetr/rtdetr_r18vd_6x_coco_enhanced_mlflow.yml \
  -t runs/<v1.0.0_run_id>/artifacts/model_checkpoints/best.pth \
  --mlflow-run-name "v1.1.0-resnet18-ds1.1-finetune" \
  --model-version "1.1.0" \
  --dataset-version "1.1" \
  --register-model \
  --model-alias challenger
```

**Config Changes:**
```yaml
epochs: 30          # Fewer epochs for fine-tuning
lr: 0.00001         # Lower learning rate
```

### Use Case 2: Multi-Class Classification

#### Initial Training (v1.0.0)
```bash
python tools/train_mlflow.py \
  -c configs/rtdetr/rtdetr_r18vd_classification.yml \
  -t weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth \
  --mlflow-experiment-name "Polyp-Classification" \
  --mlflow-run-name "v1.0.0-resnet18-clf-ds1.0" \
  --model-version "1.0.0" \
  --dataset-version "1.0" \
  --register-model \
  --model-alias challenger
```

**Config:**
```yaml
task: organized_mlflow_detection
epochs: 100         # More epochs for harder task
lr: 0.0001
num_classes: 2      # adenoma, hyperplastic
```

### Training Configuration Template

```yaml
# configs/rtdetr/rtdetr_r18vd_6x_coco_enhanced_mlflow.yml
task: organized_mlflow_detection

output_dir: ./output/v1.1.0

PResNet:
  depth: 18
  freeze_at: 2        # Freeze early layers for small datasets
  freeze_norm: False
  pretrained: True

optimizer:
  type: AdamW
  lr: 0.0001          # Initial: 0.0001, Fine-tune: 0.00001
  weight_decay: 0.0001

epochs: 50            # Initial: 50-100, Fine-tune: 20-30
batch_size: 4
input_size: 640
```

---

## Workflow Automation

### Automated Training Script

Create `scripts/automated_training.py`:

```python
"""
Automated training workflow with dataset/model versioning
"""
import argparse
import subprocess
from pathlib import Path
import mlflow

def get_latest_checkpoint(model_name: str, alias: str = "champion"):
    """Get latest checkpoint from MLflow registry"""
    client = mlflow.MlflowClient()
    model_version = client.get_model_version_by_alias(model_name, alias)
    run_id = model_version.run_id
    
    # Download checkpoint
    local_path = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="model_checkpoints/best.pth"
    )
    return local_path

def determine_strategy(old_version: str, new_version: str):
    """Determine training strategy based on version bump"""
    old_major, old_minor, old_patch = old_version.split('.')
    new_major, new_minor, new_patch = new_version.split('.')
    
    if new_major != old_major:
        return "fresh", 100, 0.0001  # epochs, lr
    elif new_minor != old_minor:
        return "finetune", 30, 0.00001
    else:  # patch
        return "finetune", 20, 0.00001

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--use-case', choices=['detection', 'classification'], required=True)
    parser.add_argument('--model-version', required=True)
    parser.add_argument('--dataset-version', required=True)
    parser.add_argument('--previous-version', help='Previous model version for fine-tuning')
    args = parser.parse_args()
    
    # Configure based on use case
    if args.use_case == 'detection':
        config = 'configs/rtdetr/rtdetr_r18vd_6x_coco_enhanced_mlflow.yml'
        experiment = 'Polyp-Detection'
        model_name = 'polyp-detector-resnet18'
    else:
        config = 'configs/rtdetr/rtdetr_r18vd_classification.yml'
        experiment = 'Polyp-Classification'
        model_name = 'polyp-classifier-resnet18'
    
    # Determine training strategy
    if args.previous_version:
        strategy, epochs, lr = determine_strategy(args.previous_version, args.model_version)
    else:
        strategy, epochs, lr = "fresh", 100, 0.0001
    
    # Get checkpoint
    if strategy == "finetune":
        checkpoint = get_latest_checkpoint(model_name)
    else:
        checkpoint = "weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth"
    
    # Build command
    cmd = [
        "python", "tools/train_mlflow.py",
        "-c", config,
        "-t", checkpoint,
        "--mlflow-experiment-name", experiment,
        "--mlflow-run-name", f"v{args.model_version}-{args.use_case}-ds{args.dataset_version}",
        "--model-version", args.model_version,
        "--dataset-version", args.dataset_version,
        "--register-model",
        "--model-alias", "challenger",
        "--enable-data-sanity-gate",
        "--export-onnx"
    ]
    
    print(f"Strategy: {strategy}")
    print(f"Epochs: {epochs}, LR: {lr}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Command: {' '.join(cmd)}")
    
    # Run training
    subprocess.run(cmd, check=True)

if __name__ == '__main__':
    main()
```

**Usage:**
```bash
# Fresh training (new dataset)
python scripts/automated_training.py \
  --use-case detection \
  --model-version 1.0.0 \
  --dataset-version 1.0

# Fine-tuning (dataset update)
python scripts/automated_training.py \
  --use-case detection \
  --model-version 1.1.0 \
  --dataset-version 1.1 \
  --previous-version 1.0.0
```

---

## CI/CD Integration

### Azure DevOps Pipeline Example

```yaml
# azure-pipelines.yml
trigger:
  branches:
    include:
      - main
  paths:
    include:
      - datasets/polyp-detection-v*/*

variables:
  MLFLOW_TRACKING_URI: 'http://mlflow.internal:5000'
  PYTHON_VERSION: '3.11'

stages:
  - stage: Training
    jobs:
      - job: TrainModel
        pool:
          vmImage: 'ubuntu-latest'
        
        steps:
          - task: UsePythonVersion@0
            inputs:
              versionSpec: $(PYTHON_VERSION)
          
          - script: |
              pip install -r requirements.txt
            displayName: 'Install dependencies'
          
          - script: |
              # Extract version from dataset path
              DATASET_VERSION=$(echo $(Build.SourceBranch) | grep -oP 'v\K[0-9.]+')
              
              python scripts/automated_training.py \
                --use-case detection \
                --model-version auto \
                --dataset-version $DATASET_VERSION \
                --mlflow-uri $(MLFLOW_TRACKING_URI)
            displayName: 'Train model'
          
          - script: |
              # Run CI gates (video benchmarking)
              python scripts/ci_gate_runner.py \
                --model models:polyp-detector-resnet18@challenger \
                --benchmarks benchmarks/detection/
            displayName: 'CI Gates'
          
          - task: PublishTestResults@2
            inputs:
              testResultsFiles: '**/test-results.xml'
            displayName: 'Publish test results'
```

### GitHub Actions Example

```yaml
# .github/workflows/train.yml
name: Model Training

on:
  push:
    paths:
      - 'datasets/polyp-detection-v*/**'

jobs:
  train:
    runs-on: ubuntu-latest
    
    steps:
      - uses: actions/checkout@v3
      
      - name: Setup Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.11'
      
      - name: Install dependencies
        run: pip install -r requirements.txt
      
      - name: Train model
        env:
          MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
        run: |
          python scripts/automated_training.py \
            --use-case detection \
            --model-version auto \
            --dataset-version $(git describe --tags)
      
      - name: Run CI gates
        run: |
          python scripts/ci_gate_runner.py \
            --model models:polyp-detector-resnet18@challenger
```

---

## Best Practices

### Dataset Management

1. **Always version datasets** - Use semantic versioning
2. **Maintain dataset.json** - Track metadata rigorously
3. **Hold-out test set** - Never train on test data
4. **Version control annotations** - Track changes in Git
5. **Document changes** - Meaningful changelog entries
6. **Validate before training** - Use DataSanityGate

### Model Management

1. **Semantic versioning** - Clear version scheme
2. **Link to dataset version** - Always tag dataset version used
3. **Challenger → Champion** - Test before promoting
4. **Keep old versions** - Archive, don't delete
5. **Meaningful tags** - Use MLflow tags extensively
6. **Document experiments** - Rationale for each run

### Training Workflows

1. **Start with champion** - Fine-tune from best model
2. **Lower LR for fine-tuning** - 10x lower than initial
3. **Fewer epochs for fine-tuning** - 30-50% of initial
4. **Monitor overfitting** - Watch val/train gap
5. **Enable all gates** - Catch issues early
6. **Clean up checkpoints** - Save storage

### Naming Conventions

**Datasets:**
```
polyp-detection-v1.2.0
polyp-classification-v1.0.0
```

**Models:**
```
model_version: "1.2.0"
registry_name: "polyp-detector-resnet18"
```

**MLflow runs:**
```
v1.2.0-resnet18-ds1.2-finetune
v1.0.0-resnet18-clf-ds1.0-fresh
```

**Artifacts:**
```
model_checkpoints/best.pth
onnx_models/polyp-detector-v1.2.0.onnx
configs/training_config_v1.2.0.yml
```

---

## Version Compatibility Matrix

| Model Version | Dataset Version | MLflow Experiment | Status |
|---------------|-----------------|-------------------|--------|
| v1.0.0 | v1.0 | Polyp-Detection | Champion |
| v1.1.0 | v1.1 | Polyp-Detection | Archived |
| v1.2.0 | v1.2 | Polyp-Detection | Challenger |
| v2.0.0 | classification-v1.0 | Polyp-Classification | Staging |

---

## Rollback Procedure

### If new model performs worse:

```python
from src.experiment_tracking.versioning.model_versioning import ModelVersioning

versioning = ModelVersioning()

# Revert champion to previous version
versioning.set_model_alias(
    model_name="polyp-detector-resnet18",
    version=1,  # Old champion
    alias="champion"
)

# Archive failed challenger
versioning.set_model_alias(
    model_name="polyp-detector-resnet18",
    version=2,  # Failed challenger
    alias="archived"
)
```

---

## Next Steps

- See [MLFLOW.md](MLFLOW.md) for MLflow integration details
- See [MLOps.md](MLOps.md) for AWS production deployment
- See [implementation_plan.md](implementation_plan.md) for testing strategies

---

**Documentation Version:** 1.0  
**Last Updated:** November 2025
