# RUHMI Model Zoo

RUHMI Model zoo is a collection of models, notebooks, and model build scripts curated for Renesas Embedded platforms. It demonstrates how to evaluate, quantize, compile and run neural network models for on-device inference using the RUHMI Framework stack.

The repo provides scripts that download models from their upstream sources, end-to-end workflows (conversion, quantization, compilation, inference) and embedded C integration code for running them on the RA8P1, together with on-target latency results and upstream reference accuracy figures.

![RUHMI Model Zoo Overview](./assets/model_zoo_overview.png)

## Highlights

- Target board: Renesas RA8P1 (Cortex-M85 + Ethos-U55 NPU)
- Compiled with the [RUHMI Framework AI MCU Compiler](https://github.com/renesas/ruhmi-mcu-tflm) (TFLM backend): CMSIS-NN on the Cortex-M85, Vela on the Ethos-U55
- Model files are not distributed with this repository: each model's `python/download_model.py` downloads the upstream weights and converts / quantizes them
- Each model is compiled locally for the CPU (`embedded_c/src_mcu`) and CPU+NPU (`embedded_c/src_mcu_npu`); the generated C code is not included in the repository
- Python 3.10 is the preferred runtime for all venvs (Windows and Ubuntu)
- Per-model `requirements.txt` files are provided for inference dependencies (so you can create a model-specific venv)

## Repository layout

Top-level structure (important folders):

- `ruhmi_tools/` — How to compile the zoo models with the RUHMI Framework AI MCU Compiler (configuration reference, YAML and CLI usage).
- `tutorials/` — Notebooks that show end-to-end examples per task. E.g. `Image Classification, Object Detection etc`
- `vision/` — Vision model collections organized by task (image classification, object detection, face detection, face recognition, pose estimation, depth estimation, segmentation).
- `audio/` — Audio model collections organized by task (audio classification / keyword spotting, noise suppression, speech recognition).
- `real_time_analytics/` — Real-time analytic model collections organized by task (e.g. anomaly detection).

## Available Models

| Task | Models | README |
|------|:------:|--------|
| Image Classification | 10 | [View models](vision/image_classification/README.md) |
| Object Detection | 3 | [View models](vision/object_detection/README.md) |
| Face Detection | 1 | [View models](vision/face_detection/README.md) |
| Face Recognition | 1 | [View models](vision/face_recognition/README.md) |
| Facial Landmark | 1 | [View models](vision/facial_landmark/README.md) |
| Pose Estimation | 1 | [View models](vision/pose_estimation/README.md) |
| Depth Estimation | 1 | [View models](vision/depth_estimation/README.md) |
| Segmentation | 1 | [View models](vision/segmentation/README.md) |
| Audio Classification | 2 | [View models](audio/audio_classification/README.md) |
| Noise Suppression | 1 | [View models](audio/noise_suppression/README.md) |
| Speech Recognition | 1 | [View models](audio/speech_recognition/README.md) |
| Anomaly Detection | 2 | [View models](real_time_analytics/anomaly_detection/README.md) |

> Each task README contains a detailed table of all models with dataset, input shape, upstream download link, and per-model links.

## Design and usage notes

- Notebooks: The notebooks in `tutorials/` are runnable examples. They contain guidance for preprocessing and inference. If you'd like to run a different model in a notebook, copy the preprocess/postprocess code from that model's `inference.py` into the notebook.
- Per-model venvs: Since different inference examples may require different Python packages (and because RUHMI compiler dependencies can conflict with inference packages), we recommend creating a separate venv for:
	1. Compilation — a dedicated compiler venv: `.ruhmi_venv`.
	2. Inference per model — create a venv per model or per notebook using the model's `requirements.txt`.
- Quantization constants: the scale and zero-point values in each model's `embedded_c/model_metadata.h` belong to the reference INT8 build used for the performance figures. A model you build yourself has different values; take them from the `model.h` generated for YOUR model (model README Step 4/5) before using `preprocess()`/`postprocess()`.
- Licences: first-party code is BSD-3-Clause. Code derived from or vendored from third-party projects, and third-party models and datasets, keep their original licences; see [LICENSE.md](LICENSE.md), in particular its "Third-party notices" section.

## Quick start

1. Install prerequisites & clone the repos

    - **Python 3.10** — required for all virtual environments.

    Clone the model zoo and the [RUHMI Framework AI MCU Compiler (TFLM backend)](https://github.com/renesas/ruhmi-mcu-tflm) side by side — the compile commands in this repo expect `../ruhmi-mcu-tflm`:

    ```bash
    git clone https://github.com/renesas/ruhmi-mcu-tflm.git
    git clone https://github.com/renesas/ruhmi-model-zoo.git
    cd ruhmi-model-zoo
	```

2. Compiler installation (one-time) — create and configure the compiler venv

    The RUHMI compilation toolchain should run in its own environment. Create a dedicated venv and use it only when compiling or quantizing models.

    **Compiler venv** (`.ruhmi_venv`) — install the dependencies of the RUHMI Framework AI MCU Compiler TFLM backend from [ruhmi-mcu-tflm](https://github.com/renesas/ruhmi-mcu-tflm), following its [installation guide](https://github.com/renesas/ruhmi-mcu-tflm/blob/main/install/README.md):

    ```bash
    python3.10 -m venv .ruhmi_venv
    source .ruhmi_venv/bin/activate
    pip install --upgrade pip
    pip install -r ../ruhmi-mcu-tflm/requirements-tflm.txt
    ```

    Compile a model from the repository root with `python ../ruhmi-mcu-tflm/scripts/mcu_compile_tflm.py <model>/python/config.yaml` (see [ruhmi_tools/README.md](ruhmi_tools/README.md)).

3. Inference venv setup (per model)

    Each model includes a `requirements.txt` in its `python/` directory. Create a dedicated venv for the model you want to run:

    ```bash
    cd vision/image_classification/mobilenetv1/python   # your model's python/ folder
    python3.10 -m venv .venv_inference
    source .venv_inference/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
    ```

    > In most cases inference dependencies are similar across models (TensorFlow, NumPy, Pillow). You can reuse the same venv across models in the same task category, but a per-model venv is the safest approach to avoid version conflicts.

    Then run `python download_model.py` from the model's `python/` directory to download the upstream weights and build the `.tflite` models (model README Step 2). Inference runs on your own images or audio files; no samples are included.

    > [!NOTE]
    > The Python workflows were tested mainly on Linux (Ubuntu). On Windows, some `requirements.txt` files pin package versions that have no Windows build (for example `ai-edge-litert`, `tensorflow-io-gcs-filesystem`, `pesq`); if `pip install` fails, relax or update the failing pin.

4. Benchmark model on platform (per model)

    Compile each model for CPU and CPU+NPU (model README Step 4) to generate the model in `.c`/`.h` format (`embedded_c/src_mcu{,_npu}`). The models can be ported into the [inference benchmarking project](https://github.com/renesas/ruhmi-mcu-tflm/tree/main/docs/benchmark) to quickly measure the inference cycles. The builds support Renesas FSP 6.6.0 and 6.7.0; performance figures were measured with FSP 6.6.0.

### Virtual Environment Best Practices

1. Keep the compiler venv (`.ruhmi_venv`) dedicated to compilation tasks. Avoid installing model runtime packages there.

2. Inference venv (per model) — runtime and notebook environments

    Create a small, model-specific venv for running inference, notebooks, and examples. This keeps runtime dependencies (numpy, pillow, torch, etc.) isolated and easy to reproduce.

    Why this split is helpful

    - The compiler venv (`.ruhmi_venv`) isolates heavy, possibly native or low-level dependencies required for conversion.
    - Inference venvs are lightweight and per-model, so running experiments and notebooks is safer and faster.



3. Run a tutorial notebook

    Activate a model venv, install `notebook` or `jupyterlab` if needed, then open the notebook in `tutorials/` and follow the instructions.

    ```bash
    pip install notebook
    pip install jupyter ipykernel
    pip install --upgrade ipywidgets
    jupyter notebook tutorials/image_classification.ipynb
    ```
