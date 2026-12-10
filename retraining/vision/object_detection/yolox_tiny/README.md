# YOLOX-Tiny Retraining Guide

Use this guide to train or fine-tune YOLOX-Tiny on a customer COCO-format
dataset and export a checkpoint to ONNX and TFLite for deployment. LibreYOLO
provides the training API; each run is saved in a timestamped directory so
its configuration, logs, metrics, and weights remain together.


## Start Here

From this directory, the standard workflow is:

1. Prepare the dataset and update `config.yaml`.
2. Run `python train.py` and locate the resulting `best.pt` checkpoint.
3. Convert the checkpoint to TFLite with
  `python tflite_conversion.py --weights <path-to-best.pt> --data config.yaml`
4. Compile the INT8 TFLite into TensorFlow Lite Micro C sources for the MCU;
   see [Compile for the MCU (TFLM)](#5-compile-for-the-mcu-tflm).

## Prerequisites

1. **Python 3.10** installed.
2. **Training venv** — from the repository root, navigate to this guide's
   directory and create a dedicated virtual environment:

   **Windows PowerShell**

   ```powershell
   cd retraining\vision\object_detection\yolox_tiny
   py -3.10 -m venv .venv_yolox_retraining
   .\.venv_yolox_retraining\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   **Ubuntu / bash**

   ```bash
   cd retraining/vision/object_detection/yolox_tiny
   python3.10 -m venv .venv_yolox_retraining
   source .venv_yolox_retraining/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Compiler venv** (`.ruhmi_venv`) — required only for [Step 5 — Compile for
   the MCU (TFLM)](#5-compile-for-the-mcu-tflm). See the [top-level
   README](../../../../README.md) for setup instructions. The TFLM path also
   needs `tensorflow` and `ethos-u-vela` installed in this venv.
4. A COCO-format dataset with separate training and validation images and
   annotation JSON files.
5. An NVIDIA GPU is recommended for training. CPU training is supported but
   may be substantially slower.

## Folder Structure

```text
yolox_tiny/
├── config.yaml              # Dataset, class, and training configuration
├── requirements.txt         # Python dependencies
├── train.py                 # LibreYOLO training entry point
├── tflite_conversion.py     # Checkpoint to ONNX/TFLite conversion
├── README.md                # This file
├── dataset/                 # Customer datasets (location is configurable)
├── model/                   # Starting weights and converted artefacts
└── checkpoints/             # Timestamped training runs
```

## 1. Prepare the Dataset

Use this layout for a COCO-format dataset. Replace `<dataset-name>` with your
dataset directory and update the paths in `config.yaml` to match its files.

```text
dataset/<dataset-name>/
├── images/
│   ├── train/                         # Training images
│   ├── valid/                         # Validation images
│   └── test/                          # Held-out test images (optional)
└── annotations/
    ├── train/_annotations.coco.json
    ├── valid/_annotations.coco.json
    └── test/_annotations.coco.json    # Optional
```

The COCO annotation JSON files must identify their images and categories and
provide bounding boxes for annotated objects. Make sure each referenced image
exists and that the category set matches the configured class names.

## 2. Configure Training

Edit [`config.yaml`](config.yaml). Dataset paths are resolved relative to the
directory specified by `path` (usually `.` relative to this training folder).

```yaml
path: .
train: dataset/<dataset-name>/images/train
val: dataset/<dataset-name>/images/valid
test: dataset/<dataset-name>/images/test

annotations:
  train: dataset/<dataset-name>/annotations/train/_annotations.coco.json
  val: dataset/<dataset-name>/annotations/valid/_annotations.coco.json
  test: dataset/<dataset-name>/annotations/test/_annotations.coco.json

nc: 3
names:
  0: class_a
  1: class_b
  2: class_c
```

`nc` must equal the number of entries in `names` and the number of dataset
categories. Use zero-based contiguous keys for `names`. The `test` entries are
optional; remove both if your dataset has no held-out test split.

### Training Options

The `training` section controls run length and hardware. For example:

```yaml
training:
  epochs: 200          # total passes over the training set
  batch: 4             # lower if you hit CUDA out-of-memory
  image_size: 416      # input side (multiple of 32)
  device: auto         # auto | cpu | "0" (single GPU index)
  workers: 2
  optimizer: sgd
  lr0: 0.01
  save_period: 10
  eval_interval: 10
  val_loss: true
  max_det: 300
  save_plots: true     # loss/accuracy PNGs at end
  log_interval: 10
```

Choose `image_size` to match the model input required by deployment; the
conversion script reads it from `config.yaml`.

### Starting Weights

`retraining.retraining_model_path` accepts `null` (train from scratch) or
`LibreYOLOXt.pt` (fine-tune from pretrained YOLOX-Tiny weights). The training
script downloads `LibreYOLOXt.pt` into `model/` if that option is selected and
the weights are not already available.

| Starting weights | `freeze` | Training behavior |
|---|---|---|
| `null` | `null` | Train all layers from scratch |
| `LibreYOLOXt.pt` | `null` | Fine-tune all layers |
| `LibreYOLOXt.pt` | `backbone` | Freeze the backbone and train the detection head |

Example fine-tuning configuration:

```yaml
retraining:
  retraining_model_path: LibreYOLOXt.pt
  freeze: backbone
```

## 3. Train

Run training from this directory with the virtual environment active:

```bash
python train.py
```

The script validates the configuration, creates a new
`checkpoints/run-<timestamp>/` directory, runs training and periodic
validation, and records the run configuration and logs. Training behavior is
configured in `config.yaml`; `train.py` does not require CLI arguments.


Each run stores its outputs in its own directory. Exact auxiliary files can
vary with the configuration and training result.

```text
checkpoints/run-<timestamp>/
├── train_config.yaml       # Configuration used for this run
├── train.log               # Training output
├── metrics.jsonl           # Logged training and validation metrics
├── accuracy_curve.png      # Accuracy plot
├── loss_curve.png          # Loss plot
└── weights/
    ├── best.pt             # Best checkpoint; use this for conversion
    ├── last.pt             # Latest checkpoint
    └── epoch_<N>.pt        # Periodic checkpoints (every save_period epochs)
```

Use `weights/best.pt` for conversion and deployment unless you specifically
need the most recent checkpoint.

## 4. Convert to ONNX and TFLite

Pass the checkpoint produced by the training run:

```bash
python tflite_conversion.py \
  --weights checkpoints/run-<timestamp>/weights/best.pt \
  --data config.yaml \
  --mode both
```

The converter reads `nc` and `training.image_size` from `config.yaml` and writes
artefacts to `model/`. The input size must match the size stored in the
checkpoint; if `training.image_size` differs from it, conversion stops with an
error. If `training.image_size` is not set, the checkpoint's size is used.

Conversion stages:

1. The retrained PyTorch checkpoint is exported to ONNX FP32.
2. ONNX is converted to TFLite FP32 when `--mode fp32` or `--mode both` is
   selected.
3. ONNX is converted to TFLite INT8 when `--mode int8` or `--mode both` is
   selected. INT8 conversion uses representative calibration images. The converter reads images from the `val` directory in the
configuration YAML, falling back to `train` if `val` is not set. To use a separate
calibration directory, set `val` to that directory in the YAML.

| Option | Default | Description |
|---|---|---|
| `--weights` | Required | Input checkpoint, normally `weights/best.pt` |
| `--data` | `config.yaml` next to the script | Dataset and model configuration YAML |
| `--mode` | `both` | `fp32`, `int8`, or `both` |
| `--suffix` | `custom_trained` | Output filename suffix |
| `--calib-num` | `100` | Maximum calibration images to use for INT8; at least 10 supported images must be available |
| `--force` | Off | Remove existing ONNX and TFLite outputs before conversion |

Expected default output names:

```text
model/
├── yolox_tiny_custom_trained_224.onnx
├── yolox_tiny_custom_trained_224_FP32.tflite
└── yolox_tiny_custom_trained_224_INT8.tflite
```

The ONNX file is generated for each run. `--mode fp32` skips INT8
quantization; it does not require calibration images.

## 5. Compile for the MCU (TFLM)

Compile the INT8 TFLite model into TensorFlow Lite Micro C sources for the
RA8P1 target with
[`mcu_compile_tflm.py`](https://github.com/renesas/ruhmi-mcu-tflm/blob/main/scripts/mcu_compile_tflm.py).
Activate the compiler venv (`.ruhmi_venv`) and run the commands from the
repository root. Choose the backend that matches your deployment: `--cpu` for
the Arm Cortex-M (CMSIS-NN) path or `--npu` for the Ethos-U55 accelerator
(requires an INT8 model; non-quantized operators fall back to the CPU).

```bash
# CPU (CMSIS-NN)
python ../ruhmi-mcu-tflm/scripts/mcu_compile_tflm.py \
  retraining/vision/object_detection/yolox_tiny/model/yolox_tiny_custom_trained_224_INT8.tflite \
  retraining/vision/object_detection/yolox_tiny/embedded_c \
  --cpu

# NPU (Ethos-U55)
python ../ruhmi-mcu-tflm/scripts/mcu_compile_tflm.py \
  retraining/vision/object_detection/yolox_tiny/model/yolox_tiny_custom_trained_224_INT8.tflite \
  retraining/vision/object_detection/yolox_tiny/embedded_c \
  --npu
```


Each run writes a target-specific folder under `embedded_c/`, named
`<model-stem>_<CPU|NPU>_tflm[_external]`. The `_external` suffix is added
when the model file exceeds `--memory-threshold` (default 0.8 MB) or when
`--external` is passed; for NPU builds this also enables Vela's external
memory (OSPI) configuration. For the default 224 INT8 model this produces (the filename follows `training.image_size`):

```text
embedded_c/
├── yolox_tiny_custom_trained_224_INT8_CPU_tflm_external/
│   ├── deploy/src/          # model.cc, model.h, model_data.c, model_data.h
│   └── reference/           # Reference .tflite used for the build
└── yolox_tiny_custom_trained_224_INT8_NPU_tflm_external/
    ├── deploy/src/          # Generated TFLM C sources
    ├── reference/
    └── vela/                # Vela-optimized .tflite, summary CSV, vela_report.txt
```

Copy the generated `deploy/src/` sources into the RA8P1 firmware project to
run inference on-device. For compiler options and YAML-mode usage, see the
[RUHMI tools README](../../../../ruhmi_tools/README.md).

---

## License / Provenance

| Component | Source | Licence |
|-----------|--------|---------|
| YOLOX-Tiny  original weights | [Megvii YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | Apache 2.0 |
| Training framework and API | [LibreYOLO](https://github.com/LibreYOLO/libreyolo) | MIT |
