# MCUNet-in0 Retraining Guide

Use this guide to train or fine-tune MCUNet-in0 on a customer
image-classification dataset arranged for torchvision `ImageFolder`, and
export a checkpoint to ONNX and TFLite for deployment. Each run is saved in a
timestamped directory so its configuration, logs, metrics, and weights remain
together.


## Start Here

From this directory, the standard workflow is:

1. Prepare the dataset and update `config.yaml`.
2. Run `python train.py` and locate the resulting `best.pth` checkpoint.
3. Convert the checkpoint to TFLite with
   `python tflite_conversion.py --weights <path-to-best.pth> --data config.yaml`
4. Compile the INT8 TFLite into TensorFlow Lite Micro C sources for the MCU;
   see [Compile for the MCU (TFLM)](#5-compile-for-the-mcu-tflm).

## Prerequisites

1. **Python 3.10** installed.
2. **Training venv** — from the repository root, navigate to this guide's
   directory and create a dedicated virtual environment:

   **Windows PowerShell**

   ```powershell
   cd retraining\vision\image_classification\mcunet
   py -3.10 -m venv .venv_mcunet_retraining
   .\.venv_mcunet_retraining\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   **Ubuntu / bash**

   ```bash
   cd retraining/vision/image_classification/mcunet
   python3.10 -m venv .venv_mcunet_retraining
   source .venv_mcunet_retraining/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Compiler venv** (`.ruhmi_venv`) — required only for [Step 5 — Compile for
   the MCU (TFLM)](#5-compile-for-the-mcu-tflm). See the [top-level
   README](../../../../README.md) for setup instructions. The TFLM path also
   needs `tensorflow` and `ethos-u-vela` installed in this venv.
4. A labeled image-classification dataset with separate training and
   validation splits, organized as one directory per class.
5. An NVIDIA GPU is recommended for training. CPU training is supported but
   may be substantially slower.

## Folder Structure

```text
mcunet/
├── config.yaml              # Dataset and training configuration
├── requirements.txt         # Python dependencies
├── train.py                 # MCUNet-in0 training entry point
├── tflite_conversion.py     # Checkpoint to ONNX/TFLite conversion
├── README.md                # This file
├── dataset/                 # Customer datasets (location is configurable)
├── model/                   # Starting weights and converted artefacts
└── checkpoints/             # Timestamped training runs
```

## 1. Prepare the Dataset

The training pipeline uses torchvision `ImageFolder`. Use this layout, with
one directory per class in each split. Replace `<dataset-name>` with your
dataset directory and update the paths in `config.yaml` to match.

```text
dataset/<dataset-name>/
├── train/                   # Training images
│   ├── class_a/
│   └── class_b/
├── valid/                   # Validation images
│   ├── class_a/
│   └── class_b/
└── test/                    # Held-out test images (optional)
    ├── class_a/
    └── class_b/
```

Class directory names must match across splits. Class IDs are assigned in
sorted folder-name order, and the class count and names are read from the
`train` split. Keep the optional `test` split held out from training and
model selection.

## 2. Configure Training

Edit [`config.yaml`](config.yaml). Dataset paths are resolved relative to the
directory specified by `path` (usually `.` relative to this folder), or can be
absolute paths.

```yaml
path: .
train: dataset/<dataset-name>/train
val: dataset/<dataset-name>/valid
test: dataset/<dataset-name>/test
```

### Training Options

The `training` section controls run length and hardware. For example:

```yaml
training:
  epochs: 300
  batch: 128           # lower if you hit CUDA out-of-memory
  image_size: 48       # null -> MCUNet-in0 native resolution (48)
  device: auto         # auto | cpu | cuda | cuda:<N>
  workers: 0
  seed: 42
  optimizer: sgd       # sgd | adam | adamw
  lr0: 0.05
  save_period: 100     # write last.pth and epoch_<N>.pth every N epochs
  eval_interval: 100   # validate every N epochs
  save_plots: true     # loss/accuracy PNGs at end
  log_interval: 100
```

Choose `image_size` to match the model input required by deployment; the
conversion script reads it from `config.yaml`.

### Starting Weights

`retraining.retraining_model_path` accepts `null` (train from scratch) or
`mcunet-in0.pth` (fine-tune from pretrained MCUNet-in0 weights). The training
script downloads `mcunet-in0.pth` into `model/` if that option is selected and
the weights are not already available.

| Starting weights | `freeze` | Training behavior |
|---|---|---|
| `null` | `null` | Train all layers from scratch |
| `mcunet-in0.pth` | `null` | Fine-tune all layers |
| `mcunet-in0.pth` | `backbone` | Freeze the backbone and train the classifier |

Example fine-tuning configuration:

```yaml
retraining:
  retraining_model_path: mcunet-in0.pth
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
├── labels.txt              # Class names, one per line, in output-index order
├── train.log               # Training output
├── metrics.jsonl           # Logged training and validation metrics
├── accuracy_curve.png      # Accuracy plot
├── loss_curve.png          # Loss plot
└── weights/
    ├── best.pth            # Best validation top-1 checkpoint; use this for conversion
    ├── last.pth            # Latest checkpoint
    └── epoch_<N>.pth       # Periodic checkpoints (every save_period epochs)
```

Use `weights/best.pth` for conversion and deployment unless you specifically
need the most recent checkpoint.

## 4. Convert to ONNX and TFLite

Pass the checkpoint produced by the training run:

```bash
python tflite_conversion.py \
  --weights checkpoints/run-<timestamp>/weights/best.pth \
  --data config.yaml \
  --mode both
```

The converter reads `training.image_size` from `config.yaml` and writes
artefacts to `model/`. The input size must match the size stored in the
checkpoint; if `training.image_size` differs from it, conversion stops with an
error. If `training.image_size` is not set, the checkpoint's size is used.

Conversion stages:

1. The retrained PyTorch checkpoint is exported to ONNX FP32.
2. ONNX is converted to TFLite FP32 when `--mode fp32` or `--mode both` is
   selected.
3. ONNX is converted to TFLite INT8 when `--mode int8` or `--mode both` is
   selected. INT8 conversion uses representative calibration images read from
   the `val` directory in the configuration YAML, falling back to `train` if
   `val` is not set. To use a separate calibration directory, set `val` to
   that directory in the YAML. Its class folders must match the run's
   `labels.txt`.
4. Both models are reloaded to check their input/output shapes. The script
   prints the INT8 quantization parameters needed by the firmware and writes
   the class order to `model/labels.txt`.

| Option | Default | Description |
|---|---|---|
| `--weights` | Required | Input checkpoint, normally `weights/best.pth` |
| `--data` | `config.yaml` | Dataset and model configuration YAML |
| `--mode` | `both` | `fp32`, `int8`, or `both` |
| `--calib-num` | `1000` | Maximum calibration images to use for INT8; at least 10 images must be available |

Expected output names for the native 48×48 input:

```text
model/
├── mcunet_custom_trained_48.onnx
├── mcunet_custom_trained_48_FP32.tflite
├── mcunet_custom_trained_48_INT8.tflite
└── labels.txt                        # Class names in output-index order
```

The size in the filenames follows `training.image_size`. Temporary conversion
and calibration files are removed after conversion. `--mode fp32` skips INT8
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
  retraining/vision/image_classification/mcunet/model/mcunet_custom_trained_48_INT8.tflite \
  retraining/vision/image_classification/mcunet/embedded_c \
  --cpu

# NPU (Ethos-U55)
python ../ruhmi-mcu-tflm/scripts/mcu_compile_tflm.py \
  retraining/vision/image_classification/mcunet/model/mcunet_custom_trained_48_INT8.tflite \
  retraining/vision/image_classification/mcunet/embedded_c \
  --npu
```

Replace `48` with the `training.image_size` used for your run.

Each run writes a target-specific folder under `embedded_c/`, named
`<model-stem>_<CPU|NPU>_tflm[_external]`. The `_external` suffix is added
when the model file exceeds `--memory-threshold` (default 0.8 MB) or when
`--external` is passed; for NPU builds this also enables Vela's external
memory (OSPI) configuration. For the 48 INT8 model this produces:

```text
embedded_c/
├── mcunet_custom_trained_48_INT8_CPU_tflm/
│   ├── deploy/src/          # model.cc, model.h, model_data.c, model_data.h
│   └── reference/           # Reference .tflite used for the build
└── mcunet_custom_trained_48_INT8_NPU_tflm/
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
| MCUNet-in0 original weights | [MIT HAN Lab MCUNet](https://github.com/mit-han-lab/mcunet) | MIT |
