# KWS DS-CNN Retraining Guide

Use this guide to train or fine-tune the MLCommons Tiny keyword-spotting
DS-CNN on a customer keyword dataset, and export the checkpoint to TFLite FP32 / INT8 for the RA8P1. Each
run is saved in a timestamped directory so its configuration, logs, metrics,
and weights remain together.



## Start Here

From this directory, the standard workflow is:

1. Prepare the dataset and update `config.yaml`.
2. Run `python train.py` and locate the resulting `best.keras` checkpoint.
3. Convert the checkpoint to TFLite with
   `python tflite_conversion.py --weights <path-to-best.keras> --data config.yaml`.
4. Compile the INT8 TFLite into TensorFlow Lite Micro C sources for the MCU; see [Compile for the MCU (TFLM)](#5-compile-for-the-mcu-tflm).


## Prerequisites

1. **Python 3.10** installed.
2. **Training venv** — from the repository root, navigate to this guide's
   directory and create a dedicated virtual environment:

   **Windows PowerShell**

   ```powershell
   cd retraining\audio\audio_classification\key_word_spotting
   py -3.10 -m venv .venv_kws_retraining
   .\.venv_kws_retraining\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   **Ubuntu / bash**

   ```bash
   cd retraining/audio/audio_classification/key_word_spotting
   python3.10 -m venv .venv_kws_retraining
   source .venv_kws_retraining/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

   On Linux, `requirements.txt` installs `tensorflow[and-cuda]`, which brings
   the CUDA libraries for an NVIDIA GPU. 

3. **Compiler venv** (`.ruhmi_venv`) — required only for [Step 5 — Compile for
   the MCU (TFLM)](#5-compile-for-the-mcu-tflm). See the [top-level
   README](../../../../README.md) for setup instructions. The TFLM path also
   needs `tensorflow` and `ethos-u-vela` installed in this venv.
4. An NVIDIA GPU is recommended. The model is small (≈25k parameters), so CPU
   training is practical but slower, because MFCC extraction and the training
   steps share the CPU.

## Folder Structure

```text
key_word_spotting/
├── config.yaml              # Dataset and training configuration
├── requirements.txt         # Python dependencies
├── train.py                 # DS-CNN training entry point
├── tflite_conversion.py     # Checkpoint to TFLite FP32/INT8 conversion
├── utils/
│   ├── audio_dataset.py     # WAV loading + MFCC front-end shared by all scripts
│   └── model.py             # DS-CNN architecture (build_ds_cnn) used by train.py
├── README.md                # This file
├── dataset/                 # Customer datasets (location is configurable)
├── model/                   # Starting weights (auto-downloaded) and converted artefacts
└── checkpoints/             # Timestamped training runs
```

## 1. Prepare the Dataset

Use this layout, with one directory per keyword in each split. Every clip must
be a **16 kHz, mono, 16-bit PCM WAV**; clips shorter than 1 second are
zero-padded and longer clips are truncated to 1 second.

```text
dataset/<dataset-name>/
├── train/                   # Training clips
│   ├── class_a/*.wav
│   └── class_b/*.wav
├── valid/                   # Validation clips (model selection + INT8 calibration)
│   ├── class_a/*.wav
│   └── class_b/*.wav
└── test/                    # Held-out test clips (optional)
    ├── class_a/*.wav
    └── class_b/*.wav
```

Class directory names must match across splits. Class IDs are assigned in
sorted folder-name order, and the class count and names are read from the
`train` split. Only files ending in `.wav` are loaded. Keep the optional `test`
split held out from training and model selection.


**Silence / unknown classes.** For a deployable detector, add a class of
background-only clips (for example `_silence_`) and a class of non-keyword
speech (for example `_unknown_`); otherwise every sound is mapped to one of
the keywords. These are ordinary class folders.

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

The `training` section controls run length, optimization, and augmentation.
Both `training:` and `retraining:` sections are required. Unknown keys are
rejected so typos fail fast.

```yaml
training:
  epochs: 36
  batch: 100
  device: auto              # auto | cpu | cuda | cuda:<N>
  seed: 42
  lr0: 0.0005               # Adam learning rate
  lr_scheduler: step        # step | cosine | none
  time_shift_ms: 100        # random time shift in [-N, +N] ms
  save_period: 10           # write last.keras and epoch_<N>.keras every N epochs
  eval_interval: 1          # validate every N epochs
  save_plots: true          # loss/accuracy PNGs at end
  log_interval: 200         # per-step progress every N batches
```

`lr_scheduler: step` keeps `lr0` until epoch 12, then uses `lr0/5` until 24,
`lr0/25` until 36, and `lr0/50` afterwards. With `lr0: 0.0005`, this is the
MLCommons reference schedule.

The model input is fixed at a 49×10 MFCC feature map (1 s at 16 kHz, 30 ms
window, 20 ms hop, 40 mel bins over 20–4000 Hz, 10 coefficients). These values
are not configurable, because they must match the RA8P1 C preprocessing.

### Starting Weights

`retraining.retraining_model_path` accepts `null` (train from scratch) or
`kws_ref_model` (fine-tune from the pretrained MLCommons Tiny DS-CNN). The
training script downloads the `kws_ref_model` SavedModel into `model/` on
first use, loads its weights into the Keras 3 DS-CNN, and verifies the rebuilt
model against the original SavedModel before training.


| Starting weights | `freeze` | Training behavior |
|---|---|---|
| `null` | `null` | Train all layers from scratch |
| `kws_ref_model` | `null` | Fine-tune all layers |
| `kws_ref_model` | `backbone` | Freeze everything except the final Dense classifier |

Example fine-tuning configuration:

```yaml
retraining:
  retraining_model_path: kws_ref_model
  freeze: null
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
├── train_config.yaml       # Configuration used for this run (+ class order)
├── labels.txt              # Class names, one per line, in output-index order
├── train.log               # Training output
├── metrics.jsonl           # Per-epoch loss, accuracy, and learning rate
├── accuracy_curve.png      # Accuracy plot
├── loss_curve.png          # Loss plot
└── weights/
    ├── best.keras          # Best validation-accuracy checkpoint; use this for conversion
    ├── last.keras          # Latest checkpoint
    └── epoch_<N>.keras     # Periodic checkpoints (every save_period epochs)
```


## 4. Convert to TFLite

Pass the checkpoint produced by the training run:

```bash
python tflite_conversion.py \
  --weights checkpoints/run-<timestamp>/weights/best.keras \
  --data config.yaml \
  --mode both
```

The converter checks that the checkpoint input is the fixed 49×10×1 MFCC map
and writes artefacts to `model/`. Conversion runs on the CPU, so a TensorFlow
`failed call to cuInit` message in the log is expected and harmless.

Conversion stages:

1. The Keras checkpoint is converted to TFLite FP32 when `--mode fp32` or
   `--mode both` is selected.
2. The Keras checkpoint is quantized to a fully integer TFLite INT8 model
   (int8 input and output) when `--mode int8` or `--mode both` is selected.
   Calibration uses class-balanced MFCC features from the `val` directory in
   the configuration YAML, falling back to `train` if `val` is not set. Its
   class folders must match the run's `labels.txt`.
3. Both models are reloaded to check their input/output shapes. The script
   prints the INT8 quantization parameters and the class list needed by the
   firmware, and writes the class order to `model/labels.txt`.

| Option | Default | Description |
|---|---|---|
| `--weights` | Required | Input checkpoint, normally `weights/best.keras` |
| `--data` | `config.yaml` | Dataset and model configuration YAML |
| `--mode` | `both` | `fp32`, `int8`, or `both` |
| `--calib-num` | `1000` | Maximum calibration clips for INT8; at least 10 must be available |

Expected output:

```text
model/
├── kws_custom_trained_FP32.tflite    # input [1, 49, 10, 1] float32 -> [1, nc] float32
├── kws_custom_trained_INT8.tflite    # input [1, 49, 10, 1] int8    -> [1, nc] int8
└── labels.txt                        # Class names in output-index order
```

Temporary conversion files are removed after conversion. `--mode fp32` skips
INT8 quantization; it does not require calibration clips.

The output layer is softmax, so outputs are probabilities. In the INT8 model,
they are dequantized with `OUTPUT_SCALE` / `OUTPUT_ZP`; do not apply softmax
again.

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
  retraining/audio/audio_classification/key_word_spotting/model/kws_custom_trained_INT8.tflite \
  retraining/audio/audio_classification/key_word_spotting/embedded_c \
  --cpu

# NPU (Ethos-U55)
python ../ruhmi-mcu-tflm/scripts/mcu_compile_tflm.py \
  retraining/audio/audio_classification/key_word_spotting/model/kws_custom_trained_INT8.tflite \
  retraining/audio/audio_classification/key_word_spotting/embedded_c \
  --npu
```

Each run writes a target-specific folder under `embedded_c/`, named
`<model-stem>_<CPU|NPU>_tflm[_external]`. The `_external` suffix is added
when the model file exceeds `--memory-threshold` (default 0.8 MB) or when
`--external` is passed; for NPU builds this also enables Vela's external
memory (OSPI) configuration. For the INT8 model this produces:

```text
embedded_c/
├── kws_custom_trained_INT8_CPU_tflm/
│   ├── deploy/src/          # model.cc, model.h, model_data.c, model_data.h
│   └── reference/           # Reference .tflite used for the build
└── kws_custom_trained_INT8_NPU_tflm/
    ├── deploy/src/          # Generated TFLM C sources
    ├── reference/
    └── vela/                # Vela-optimized .tflite, summary CSV, vela_report.txt
```

Copy the generated `deploy/src/` sources into the RA8P1 firmware project to
run inference on-device. For compiler options and YAML-mode usage, see the
[RUHMI tools README](../../../../ruhmi_tools/README.md).


## License / Provenance

| Component | Source | Licence |
|-----------|--------|---------|
| DS-CNN architecture, training recipe, `kws_ref_model` weights | [MLCommons Tiny](https://github.com/mlcommons/tiny/tree/master/benchmark/training/keyword_spotting) | Apache 2.0 |
