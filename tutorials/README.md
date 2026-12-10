# Tutorials

This folder contains end-to-end Jupyter Notebook tutorials that walk through the full deployment pipeline for the Renesas RA8P1 MCU (Cortex-M85 + Ethos-U55 NPU) using the RUHMI Framework stack.

Each tutorial covers the complete workflow: model acquisition → conversion → quantization → inference validation → RUHMI AI MCU compilation (TFLM backend) → embedded C generation.

---

## Available Tutorials

| # | Notebook | Task | Models Covered |
|---|----------|------|----------------|
| 01 | [`image_classification.ipynb`](image_classification.ipynb) | Image Classification | MobileNetV1 (0.25×), MobileNetV2 (1.0×) |
| 02 | [`object_detection.ipynb`](object_detection.ipynb) | Object Detection | YOLOX-Tiny (224×224) |
| 03 | [`audio_classification.ipynb`](audio_classification.ipynb) | Audio Classification (KWS) | DS-CNN (12-class Keyword Spotting) |

---

## Prerequisites

1. **Python 3.10** installed.
2. **Jupyter** — install via `pip install jupyter` or use VS Code's built-in notebook support.
3. **RUHMI TFLM compiler dependencies** — required for compilation sections. Install them from [`requirements-tflm.txt`](https://github.com/renesas/ruhmi-mcu-tflm/blob/main/requirements-tflm.txt) as described in the [ruhmi-mcu-tflm installation guide](https://github.com/renesas/ruhmi-mcu-tflm/blob/main/install/README.md). Compilation uses [`ruhmi-mcu-tflm/scripts/mcu_compile_tflm.py`](https://github.com/renesas/ruhmi-mcu-tflm/blob/main/scripts/mcu_compile_tflm.py).

> [!NOTE]
> Sample images and audio, model files and datasets are not included in this repository. Set the input and dataset paths in each notebook's configuration cell: `USER_IMAGE_DIR` / `CALIB_DIR` (Tutorial 01), `USER_IMAGE_DIR` / `COCO_VAL_DIR` (Tutorial 02) and `USER_AUDIO_DIR` / `SPEECH_COMMANDS_DIR` (Tutorial 03). Without a calibration dataset, the notebooks calibrate the INT8 model on random synthetic data and print a warning. That model runs, but its accuracy is noticeably lower; use it for flow testing and latency/memory checks only. For deployment, calibrate with real data.

---

## Quick Start

1. Create and activate a virtual environment:

    **Windows PowerShell**
    > **Note:** If venv activation is blocked by PowerShell execution policy ("running scripts is disabled"), run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the same PowerShell window, then run the activation command again.

    ```powershell
    cd tutorials
    py -3.10 -m venv .venv_tutorials
    .\.venv_tutorials\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install jupyter ipykernel
    python -m pip install --upgrade ipywidgets
    python -m ipykernel install --user --name=venv_tutorials --display-name "Python (venv_tutorials)"
    ```

    **Ubuntu / bash**

    ```bash
    cd tutorials
    python3.10 -m venv .venv_tutorials
    source .venv_tutorials/bin/activate
    pip install --upgrade pip
    pip install jupyter ipykernel
    pip install --upgrade ipywidgets
    python -m ipykernel install --user --name=venv_tutorials --display-name "Python (venv_tutorials)"
    ```

2. **Select the kernel in VS Code** — click the kernel picker (top-right of the notebook) and choose **"Python (venv_tutorials)"**.

   The kernel name stored in the notebooks (`model_zoo`, `jupyter_venv`) differs from `venv_tutorials`; select the kernel manually (a headless `jupyter nbconvert --execute` needs `--ExecutePreprocessor.kernel_name=venv_tutorials`).

3. Launch Jupyter or open the notebook in VS Code:

    ```bash
    jupyter notebook
    ```

4. Each notebook installs its own dependencies in the first code cell — just run all cells sequentially.

> [!NOTE]
> The notebooks pin different framework versions (Tutorials 01 and 03: TensorFlow 2.21; Tutorial 02: TensorFlow 2.19 with a different NumPy and PyTorch). Running them in one virtual environment makes each notebook up- or downgrade the packages of the previous one and pip may report conflicts. Use one virtual environment (and kernel) per tutorial, e.g. `.venv_tutorial_01`, or restart the kernel after the install cell when switching.

---

## Tutorial Pipelines

### Tutorial 01 — Image Classification

```
tf.keras.applications (ImageNet weights)
    → TFLite FP32
    → TFLite INT8 (post-training quantization)
    → RUHMI TFLM compiler → C source for RA8P1
```

### Tutorial 02 — Object Detection

```
YOLOX-Tiny .pth (Megvii, COCO 80 classes)
    → ONNX FP32 (torch.onnx.export)
    → TFLite FP32 / INT8 (onnx2tf)
    → RUHMI TFLM compiler → C source for RA8P1
```

### Tutorial 03 — Audio Classification (KWS)

```
DS-CNN SavedModel (MLCommons Tiny, Speech Commands v0.02)
    → TFLite FP32
    → TFLite INT8 (MFCC calibration data)
    → RUHMI TFLM compiler → C source for RA8P1
```

---

## Folder Contents

```
tutorials/
├── README.md                          ← This file
├── image_classification.ipynb         ← Tutorial 01
├── object_detection.ipynb             ← Tutorial 02
└── audio_classification.ipynb         ← Tutorial 03
```
---
