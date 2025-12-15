# RT-DETR Polyp Detection & Classification

Real-time polyp detection and classification system based on RT-DETR with modular data pipelines and inference system.

---

## 🚀 Quick Start

### 1. Setup
```bash
pip install -r requirements.txt
```

### 2. Run Inference
```bash
# Classification with tracker
python scripts/run_inference.py --config scripts/config.yaml

# High-resolution mode
python scripts/run_inference.py --config scripts/config_highres.yaml
```

### 3. Prepare Dataset
```bash
# Detection dataset
python -m data_pipelines.cli_detection \
    --base-dir ./my_project \
    --api-url http://your-server:8000/api/v1/dataset-versions/detail \
    --dataset-version-ids 42 \
    --step full

# Classification dataset
python -m data_pipelines.cli_classification \
    --base-dir ./my_project \
    --api-url http://your-server:8000/api/v1/dataset-versions/detail \
    --dataset-version-ids 42 \
    --step full
```

---

## 📁 Project Structure

```
RT-DETR-Polyp-Detection/
├── scripts/                    # Inference system
│   ├── config.yaml            # Configurations
│   ├── run_inference.py       # Main entry point
│   ├── core/                  # Core modules
│   └── README.md              # Complete guide
├── data_pipelines/            # Dataset preparation
│   ├── cli_detection.py       # Detection pipeline CLI
│   ├── cli_classification.py  # Classification pipeline CLI
│   ├── core/                  # Core utilities
│   └── README.md              # Pipeline guide
├── tracker/                   # ByteTrack module
├── src/                       # Training code
└── configs/                   # Training configs
```

---

## 🎯 Features

### Inference System
- ✅ Real-time detection & classification
- ✅ ByteTrack integration
- ✅ EMA smoothing for stable classification
- ✅ High-resolution support (letterbox)
- ✅ YAML-based configuration
- ✅ GPU acceleration (CUDA)

### Data Pipelines
- ✅ Automated dataset preparation
- ✅ API + S3 integration
- ✅ COCO format conversion
- ✅ Dataset cleaning & validation
- ✅ Configurable via YAML

---

## 📚 Documentation

| Document | Purpose |
|----------|---------|
| **scripts/README.md** | Complete inference guide |
| **data_pipelines/README.md** | Dataset pipeline guide |
| **data_pipelines/MIGRATION_GUIDE.md** | Migration from old scripts |
| **PERFORMANCE_AND_FIXES_ANALYSIS.md** | Technical analysis |

---

## 🔧 Configuration

### Inference
Edit `scripts/config.yaml`:
```yaml
model:
  path: "./output/model.onnx"
  score_threshold: 0.70

video:
  source: 2  # Camera index or video path

tracker:
  enabled: true
  track_thresh: 0.45

smoothing:
  enabled: true
  ema_alpha: 0.65
```

### Data Pipeline
Edit pipeline configs or use CLI arguments:
```bash
python -m data_pipelines.cli_detection \
    --base-dir ./project \
    --step full \
    --dry-run  # Test first
```

---

## 🎓 Use Cases

### Inference

| Use Case | Command |
|----------|---------|
| **Classification + Tracker** | `python scripts/run_inference.py --config scripts/config.yaml` |
| **High-Resolution** | `python scripts/run_inference.py --config scripts/config_highres.yaml` |
| **Detection Only** | `python scripts/run_inference.py --config scripts/config_detection.yaml` |
| **No Tracker** | `python scripts/run_inference.py --config scripts/config_no_tracker.yaml` |

### Data Preparation

| Task | Command |
|------|---------|
| **Detection Dataset** | `python -m data_pipelines.cli_detection --step full` |
| **Classification Dataset** | `python -m data_pipelines.cli_classification --step full` |
| **Download Only** | `--step download` |
| **Organize Only** | `--step organize` |

---

## 🧪 Testing

```bash
# Test inference system
python scripts/test_inference.py

# Test data pipelines
python -m data_pipelines.cli_detection --step full --dry-run
```

---

## 📊 Model Zoo

### Base Models

| Model | Dataset | Input Size | AP<sup>val</sup> | #Params(M) | FPS |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **RT-DETRv2-S** | COCO | 640 | 48.1 | 20 | 217 |
| **RT-DETRv2-M** | COCO | 640 | 49.9 | 31 | 161 |
| **RT-DETRv2-L** | COCO | 640 | 53.4 | 42 | 108 |

---

## 🛠️ Requirements

```
Python >= 3.8
PyTorch >= 2.0
CUDA >= 11.0 (for GPU)
```

See `requirements.txt` for complete list.

---

## 📝 License

This project is based on [RT-DETR](https://github.com/lyuwenyu/RT-DETR).

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

---

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**Ready to use!** 🎉

See detailed documentation in `scripts/README.md` and `data_pipelines/README.md`.

---

################################################
################################################

# Overall Working functionality (Commands):

## 1. Data Preparation:

### Data preparation:

*[NOTE: Use `data_pipelines.cli_classification` for classification dataset preparation and `data_pipelines.cli_detection` for detection dataset preparation]*

**1. Data Downloader:**
- This let us downloads the data from the created dataset versions.
```python
python -m data_pipelines.cli_classification --base-dir data --step download --api-url YOUR_API_URL --dataset-version-ids 1 2 3
```

**2. Data Organizer:**
- Using this command we generally organize the data into images and masks format properly and also color code fixing happens here.

```python
python -m data_pipelines.cli_classification --base-dir data --step organize
```

**3. Data Cleaning:**
- This command removes the corrupted and unmatched files from the dataset.

```python
python -m data_pipelines.cli_classification --base-dir data --step clean
```

**4: Manually Merge unlicensed dataset:**
```python
Copy-Item -Recurse path\to\unlicensed\images\* data\classification_dataset\images\
Copy-Item -Recurse path\to\unlicensed\masks\* data\classification_dataset\masks\
```

**5. Prepare COCO:**

```python
python -m data_pipelines.cli_classification --base-dir data --step prepare
```

**6: Move prepared data to root (manually):**
Move-Item data\coco_classification .\coco_classification

## 2. Training:

- start the training by taking the pretrained weights.

```python
python tools/train.py -c configs/rtdetr/rtdetr_r18vd_6x_coco_v3.yml -t weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth --use-amp
```
## 3. Onnx export:

```python
python tools/export.py -c configs/rtdetr/rtdetr_r18vd_6x_coco_v3.yml -r output/to/best.pth -o output/to/best.onnx -s 640 --check --simplify
```

## 4. Trained Model Upload:

- Delete all the unnecessary checkpoint files first.
- Use the `s3_tools` package to upload the trained model to the S3 bucket.

- Following command will list automatically detect all the models present in the `output/` folder.

```python
python -m s3_tools list

- Select the model name and run the following command and it will upload the trained model to the s3 bucket (Check the `s3_tools/config.yml` for S3 Prefixes setup. Also many more cool functionalities included in argparse can be founded by `python -m s3_tools --help`)

```python
python -m s3_sync upload --model <model_name> 
```

