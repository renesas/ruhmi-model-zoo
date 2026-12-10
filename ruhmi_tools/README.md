# RUHMI Framework AI MCU Compiler

This page explains how to compile the Model Zoo models for Renesas RA8P1 microcontrollers (Cortex-M85 + Ethos-U55 NPU) with the RUHMI Framework AI MCU Compiler TFLM backend.

The compiler is not part of this repository. Clone [ruhmi-mcu-tflm](https://github.com/renesas/ruhmi-mcu-tflm) next to `ruhmi-model-zoo` and set up its venv (`.ruhmi_venv`) as described in its [installation guide](https://github.com/renesas/ruhmi-mcu-tflm/blob/main/install/README.md). All commands below are run from the `ruhmi-model-zoo` root and expect the compiler at `../ruhmi-mcu-tflm`:

```text
<workspace>/
├── ruhmi-mcu-tflm/      ← compiler (scripts/mcu_compile_tflm.py)
└── ruhmi-model-zoo/               ← this repository
```

| Script | Backend | Input formats | Compiler venv |
|--------|---------|---------------|---------------|
| [`scripts/mcu_compile_tflm.py`](https://github.com/renesas/ruhmi-mcu-tflm/blob/main/scripts/mcu_compile_tflm.py) | TensorFlow Lite Micro / CMSIS-NN / Vela | `.tflite` | `.ruhmi_venv` |

Full compiler documentation: [scripts README](https://github.com/renesas/ruhmi-mcu-tflm/blob/main/scripts/README.md) · [TFLM backend guide](https://github.com/renesas/ruhmi-mcu-tflm/blob/main/docs/tflm_backend/README.md)

## Overview

The script handles the full pipeline: model loading, quantization (FP32 → INT8), C-code generation, and optional host-based validation. It supports **two input modes**:

| Mode | When to use |
|------|-------------|
| **YAML config** | Reproducible builds, CI pipelines, complex multi-field configs |
| **CLI arguments** | Quick one-off compilations, notebook cells, scripting |

## Configuration Reference (`config.yaml`) — YAML Mode

Each model's `python/config.yaml` uses the schema below. Only `model_path`, `output_dir` and `target` are **required**; everything else has sensible defaults.

```yaml
# =============================================================================
# Required fields
# =============================================================================
model_path: /path/to/model.tflite   # Path to model file or directory
output_dir: /path/to/output         # Output directory for compiled C-code
target: cpu                         # 'cpu' (CMSIS-NN) or 'npu' (Ethos-U55)

# =============================================================================
# Quantization
# =============================================================================
quantize: false       # Set true to quantize FP32 model to INT8 before deployment
calib_data: ''        # Path to calibration data (.npy file or directory). Empty = random data
calib_num: 5          # Number of calibration samples to generate when calib_data is empty

# =============================================================================
# External memory
# =============================================================================
external: false       # Force external memory mode (NPU: Vela OSPI | CPU: directory naming)
memory_threshold: 0.8 # Model size threshold (MB) for auto-detecting external memory need

# =============================================================================
# Vela configuration (NPU only)
# =============================================================================
memory_mode: Sram_Only     # 'Sram_Only' or 'Shared_Sram'
optimization: Performance  # 'Performance' or 'Size'
suffix: ''                 # Suffix appended to generated C symbols / file names (multi-model apps)

# =============================================================================
# Evaluation / Output
# =============================================================================
host_evaluate: false   # Host invocation smoke test (CPU only)
result: ''             # Path for JUnit XML output (leave empty to skip)
```

> [!NOTE]
> Use **absolute paths** for `model_path` and `output_dir` if you run the compiler from outside the repository root.

## Integration with the Model Zoo

Each model in the Model Zoo (e.g. `vision/image_classification/resnet8/`) includes a `python/config.yaml` pre-configured for that model, with `output_dir` set to `embedded_c/src_mcu`. The `.tflite` files are not included in the repository; create them first with the model's `python/download_model.py` (model README Step 2). The typical workflow is:

1. Check `model_path` and `output_dir` in the model's `python/config.yaml` (use `embedded_c/src_mcu_npu` with `target: npu`).
2. Activate the compiler venv (`.ruhmi_venv`).
3. Run the script in **YAML mode** from the repository root:

```bash
python ../ruhmi-mcu-tflm/scripts/mcu_compile_tflm.py vision/image_classification/resnet8/python/config.yaml
```

Alternatively, use **CLI mode** for a quick one-off compile without editing a config file:

```bash
# CPU path
python ../ruhmi-mcu-tflm/scripts/mcu_compile_tflm.py \
    vision/image_classification/mobilenetv1/python/model/mobilenet_v1_INT8.tflite \
    vision/image_classification/mobilenetv1/embedded_c/src_mcu \
    --cpu

# NPU path
python ../ruhmi-mcu-tflm/scripts/mcu_compile_tflm.py \
    vision/image_classification/mobilenetv1/python/model/mobilenet_v1_INT8.tflite \
    vision/image_classification/mobilenetv1/embedded_c/src_mcu_npu \
    --npu
```

The script writes the generated files to `<output_dir>/<model>_<CPU|NPU>_tflm[_external]/deploy/src/` (`model.h`, `model.cc`, `model_data.c`, `model_data.h`).

> [!NOTE]
> Unknown keys in `config.yaml` are not rejected: the compiler only prints a warning and ignores them. Check the console output for such warnings if a setting seems to have no effect.

Refer to each model's README (e.g. [ResNet8 README](../vision/image_classification/resnet8/README.md)) for model-specific compilation instructions.
