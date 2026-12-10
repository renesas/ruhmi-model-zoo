# EfficientViT — Image Classification (ImageNet-1k)

EfficientViT ([Liu et al., CVPR 2023](https://arxiv.org/abs/2305.07027)) is a family of lightweight vision transformers built around **cascaded group attention** and a memory-efficient sandwich layout, designed for high throughput on resource-constrained hardware. This folder packages the two smallest variants — **M0** and **M2** — each taking a single 224×224 RGB image and predicting a 1000-class ImageNet-1k distribution. It contains everything needed to obtain the models, run inference, compile them for the Renesas RA8P1 (Cortex-M85 + Ethos-U55 NPU) using the RUHMI toolchain, and integrate them into embedded firmware.

---

## Model Details

| Field | Value |
|-------|-------|
| **Model name** | EfficientViT (M0 and M2 variants) |
| **Task** | Image classification |
| **Framework** | PyTorch checkpoint → ONNX → TF SavedModel → TFLite |
| **Dataset** | ImageNet-1k (1000 classes) |
| **Input shape** | `(1, 224, 224, 3)` — NHWC RGB; resize 256 (bicubic) → centre-crop 224 → ImageNet mean/std normalisation |
| **Output shape** | `(1, 1000)` — per-class logits; `softmax` + top-k for predictions |
| **Source** | [EfficientViT (microsoft/Cream)](https://github.com/microsoft/Cream/tree/main/EfficientViT) — weights via the [EfficientViT Model Zoo release](https://github.com/xinyuliu-jeffrey/EfficientViT_Model_Zoo) |

---

## Model Report Card

### Reference Accuracy (upstream)

Published by the original model authors. These figures were not measured on the models produced by this repository.

| Metric | Value | Setting | Source |
|--------|-------|---------|--------|
| Top-1 (%) — M0 | 63.2 (Top-5 85.2) | FP32, 224×224, ImageNet-1k val | [EfficientViT classification (microsoft/Cream)](https://github.com/microsoft/Cream/blob/main/EfficientViT/classification/README.md) |
| Top-1 (%) — M2 | 70.8 (Top-5 90.2) | FP32, 224×224, ImageNet-1k val | [EfficientViT classification (microsoft/Cream)](https://github.com/microsoft/Cream/blob/main/EfficientViT/classification/README.md) |

> [!NOTE]
> INT8 deployment is typically within ~1–4 points of the FP32 reference; results depend on preprocessing and calibration data. Validate on your own data.

- **Top-1** — fraction of images whose highest-probability class is correct.
- **Top-5** — fraction of images whose correct class is within the five highest-probability predictions.

> [!NOTE]
> M2 is larger and more accurate than M0; pick the variant that fits your memory and latency budget. Both share the same input contract, preprocessing, and 1000-class output.

> [!NOTE]
> This model is deployed with the TensorFlow Lite for Microcontrollers (TFLM) runtime. `FSP 6.6.0` and `FSP 6.7.0` are supported; performance figures were measured with FSP 6.6.0.

> [!NOTE]
> This model contains six-dimensional INT8 Transpose operators, which the TFLM Transpose kernel rejects during initialization. The CPU reference builds used for the performance figures register a reference Transpose implementation that supports up to six dimensions; the NPU builds are not affected. See [cmsis_nn_transpose_rank_limit.md](https://github.com/renesas/ruhmi-mcu-tflm/blob/main/docs/known_issues/cmsis_nn_transpose_rank_limit.md) for background.

### Inference Performance (RA8P1)

Measured on-target (Cortex-M85 @ 1 GHz, Ethos-U55 NPU @ 500 MHz). AI-only latency per inference call.

**TFLM backend**

| Variant | Weights | Activations | CPU (us) | NPU (us) |
|---------|---------------|----------------|:--------:|:--------:|
| M0 | External SDRAM | Internal SRAM | 142951 | 30785 |
| M2 | External SDRAM | Internal SRAM | 304815 | 43340 |

> [!NOTE]
> FSP 6.6.0 contains a known issue that increases NPU inference latency. NPU latency results shown here were obtained with the recommended workaround applied. See [ethosu_cache_maintenance_overhead.md](https://github.com/renesas/ruhmi-mcu-tflm/blob/main/docs/known_issues/ethosu_cache_maintenance_overhead.md) for details.

## Folder Structure

```
efficientvit/
├── README.md                      ← This file
├── python/                        ← Inference scripts and model files
│   ├── download_model.py          ← Fetch checkpoints → ONNX → SavedModel → FP32/INT8 TFLite (M0, M2)
│   ├── inference.py               ← Single-image classification (M0/M2, FP32 or INT8)
│   ├── config_m0.yaml             ← RUHMI (TFLM) compiler configuration — M0
│   ├── config_m2.yaml             ← RUHMI (TFLM) compiler configuration — M2
│   ├── requirements.txt           ← Pinned Python dependencies
│   ├── utils/                     ← EfficientViT model factory + ImageNet label map
│   │   ├── build.py               ← M0..M5 model factory and config registry
│   │   ├── efficientvit.py        ← EfficientViT architecture
│   │   └── imagenet_class_index.json
│   └── model/                     ← created by Step 2
│       ├── efficientvit_m0_224x224_fp32.tflite
│       ├── efficientvit_m0_224x224_int8.tflite
│       ├── efficientvit_m2_224x224_fp32.tflite
│       └── efficientvit_m2_224x224_int8.tflite
└── embedded_c/                    ← Embedded C code for MCU deployment (TFLM backend build)
    ├── m0/
    │   ├── model_metadata.h       ← Compile-time tensor / quantisation constants (M0)
    │   ├── preprocessing.h / .c
    │   ├── postprocessing.h / .c
    │   ├── src_mcu/               ← CPU-only (CMSIS-NN) model, generated by Step 4 (not included)
    │   └── src_mcu_npu/           ← Ethos-U55 NPU-accelerated (Vela) model, generated by Step 4 (not included)
    └── m2/
        ├── model_metadata.h       ← Compile-time tensor / quantisation constants (M2)
        ├── preprocessing.h / .c
        ├── postprocessing.h / .c
        ├── src_mcu/               ← generated by Step 4 (not included)
        └── src_mcu_npu/           ← generated by Step 4 (not included)
```

---

## Prerequisites

> [!IMPORTANT]
> **ImageNet-1k images are for academic research only and are NOT redistributable under a commercial licence.**
> They are **not bundled with this repository** and are only required to calibrate the INT8 models on real data or evaluate accuracy — not for single-image inference.
> To calibrate INT8 with real data, supply your own copy of the ILSVRC2012 validation set, obtained directly from [image-net.org](https://image-net.org/download.php). Pass its directory with `--calib-dir`.

1. **Python 3.10** installed.
2. **Inference venv** — create a dedicated virtual environment from `python/`:

   **Ubuntu / bash**

   ```bash
   cd vision/image_classification/efficientvit/python
   python3.10 -m venv .venv_efficientvit
   source .venv_efficientvit/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

   **Windows PowerShell**

   ```powershell
   cd vision\image_classification\efficientvit\python
   py -3.10 -m venv .venv_efficientvit
   .\.venv_efficientvit\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

3. **Compiler venv** (`.ruhmi_venv`, TFLM backend) — required only for [Step 4](#step-4--compile-for-ra8p1-ruhmi). See the [top-level README](../../../README.md) for setup instructions.

---

## Step 1 — Obtain the Model

Model files are not distributed with this repository. The pretrained ImageNet-1k checkpoints (`efficientvit_m0.pth`, `efficientvit_m2.pth`) are published in the [EfficientViT Model Zoo v1.0 release](https://github.com/xinyuliu-jeffrey/EfficientViT_Model_Zoo/releases/tag/v1.0) (`https://github.com/xinyuliu-jeffrey/EfficientViT_Model_Zoo/releases/download/v1.0/<name>.pth`). [Step 2](#step-2--build-the-models) downloads and converts them to TFLite automatically for both variants.

---

## Step 2 — Build the Models

`download_model.py` fetches the pretrained EfficientViT checkpoint, swaps the classifier head to a Conv2D head, exports to ONNX → TF SavedModel, and produces FP32 and full-integer INT8 TFLite models. INT8 calibration uses ImageNet validation images.

Activate the **inference venv** and navigate to `python/`.

**M0 — both FP32 + INT8 (default)**

```bash
python download_model.py --variant m0 --calib-dir /path/to/ILSVRC2012_img_val
```

**M2 — both FP32 + INT8**

```bash
python download_model.py --variant m2 --calib-dir /path/to/ILSVRC2012_img_val
```

**FP32 only (no calibration images needed)**

```bash
python download_model.py --variant m0 --mode fp32
```

Output files are written to `python/model/`:
- `efficientvit_m0_224x224_fp32.tflite`, `efficientvit_m0_224x224_int8.tflite`
- `efficientvit_m2_224x224_fp32.tflite`, `efficientvit_m2_224x224_int8.tflite`

Optional flags:

| Flag | Description |
|------|-------------|
| `--calib-num N` | Number of ImageNet images used for INT8 calibration (default: `1000`) |
| `--force-download` | Rebuild the ONNX / SavedModel / TFLite artefacts even if cached copies exist |
| `--mode` | `fp32`, `int8` or `all` (case-insensitive; default `all`) |

Intermediate ONNX / SavedModel files (~90 MB) are cached in `python/model/cache/`, which is git-ignored together with the generated `.tflite` files; no other files are written into the repository tree.

> [!NOTE]
> Real INT8 calibration uses the ImageNet-1k validation images, which are research use only and user-provided (see [Prerequisites](#prerequisites)); the script does not download them. Point the script at them with `--calib-dir`; both a flat `ILSVRC2012_img_val/` folder and a layout with one subfolder per synset are accepted (calibration uses a seeded random subset of the images found, no label file is needed). If the given `--calib-dir` does not exist, the script stops with an error.

> [!NOTE]
> If you omit `--calib-dir` (and no `python/Datasets/ILSVRC2012_img_val` link exists), the script calibrates the INT8 model on random synthetic data and prints a warning. That model runs, but its accuracy is noticeably lower (for M0 the top-1 drops to a few percent); use it for flow testing and latency/memory checks only. For deployment, calibrate with real data.

> [!NOTE]
> When you pass `--calib-dir` and an INT8 model already exists (for example one built earlier without calibration data), the script rebuilds the INT8 model with the real images and prints `[INFO] rebuilding INT8 with real calibration data`.

---

## Step 3 — Run Inference (Python)

Activate the **inference venv** and navigate to `python/`:

**Ubuntu / bash**

```bash
cd vision/image_classification/efficientvit/python
source .venv_efficientvit/bin/activate
```

**Windows PowerShell**

```powershell
cd vision\image_classification\efficientvit\python
.\.venv_efficientvit\Scripts\Activate.ps1
```

**Run on a single image (M0, FP32 default)**

```bash
python inference.py /path/to/your_image.jpg --variant m0
```

**Run the M2 INT8 model**

```bash
python inference.py /path/to/your_image.jpg --variant m2 --model model/efficientvit_m2_224x224_int8.tflite
```

Prints the top-5 ImageNet predictions (class id, label, probability).

Flags:

| Flag | Required | Description |
|------|:--------:|-------------|
| `image` / `--image` | ✓ | Path to input image (JPEG/PNG) |
| `--variant` | — | EfficientViT variant: `m0` or `m2` (default: `m0`) |
| `--model` | — | Path to a TFLite model; if omitted, the default FP32 model for the selected variant is used |
| `--top-k` | — | Number of top predictions to print (default: `5`) |

**Example output (M2, FP32 model):**

```
Model   : model/efficientvit_m2_224x224_fp32.tflite  (FP32)
Image   : your_image.jpg
Top-K   : 5

────────────────────────────────────────────────────────────
Rank    Class   Label                                Probability
────────────────────────────────────────────────────────────
  1       598   home_theater                            0.087800
  2       651   microwave                              0.066807
  3       762   restaurant                             0.052699
  4       799   sliding_door                            0.045932
  5       851   television                             0.035541
────────────────────────────────────────────────────────────
```

---

## Step 4 — Compile for RA8P1 (RUHMI)

This step requires the `.tflite` models generated in [Step 2](#step-2--build-the-models). This step converts an INT8 TFLite model into C-code for the RA8P1 MCU using the **TFLM backend**. Activate the **compiler venv** (`.ruhmi_venv`). Each variant has its own config file.

| Backend | Script | Output directory |
|---------|--------|-------------------|
| TensorFlow Lite Micro | `ruhmi-mcu-tflm/scripts/mcu_compile_tflm.py` | `embedded_c/<variant>/{src_mcu, src_mcu_npu}` |

### 4.1 — Edit the compile configuration

Open `python/config_m0.yaml` (or `config_m2.yaml`) and verify the paths match your system:

```yaml
model_path: vision/image_classification/efficientvit/python/model/efficientvit_m0_224x224_int8.tflite
output_dir: vision/image_classification/efficientvit/embedded_c/m0/src_mcu
target: cpu        # 'cpu' → CMSIS-NN  |  'npu' → Ethos-U55 NPU
quantize: false    # model is already INT8
external: false
```

> [!IMPORTANT]
> Use **absolute paths** if running the compiler from outside the repo root.

> [!TIP]
> For NPU deployment set `target: npu` and point `output_dir` to the matching `src_mcu_npu` subdirectory.

### 4.2 — Run the compiler

Navigate back to the **repository root** and run the TFLM compiler with `.ruhmi_venv` active:

```bash
# Windows PowerShell
cd C:\Users\<you>\ruhmi-model-zoo
python ..\ruhmi-mcu-tflm\scripts\mcu_compile_tflm.py vision\image_classification\efficientvit\python\config_m0.yaml

# Ubuntu / bash
cd ~/ruhmi-model-zoo
python ../ruhmi-mcu-tflm/scripts/mcu_compile_tflm.py vision/image_classification/efficientvit/python/config_m0.yaml
```

Swap `config_m0.yaml` for `config_m2.yaml` to build the M2 variant. The compiled C-code is written to `<output_dir>/<stem>_<CPU|NPU>_tflm[_external]/deploy/src/` (e.g. `embedded_c/m0/src_mcu/efficientvit_m0_224x224_int8_CPU_tflm_external/deploy/src/`); update `output_dir` to the `src_mcu_npu` subdirectory for the NPU build.

> [!NOTE]
> These models are large: the compiler switches to external memory by itself, and the output folder then carries the `_external` suffix (also with `external: false` in the config).

> [!NOTE]
> The TFLM backend only accepts `.tflite` inputs.

> [!NOTE]
> The compiler generates `model.cc` with the default Transpose registration, which does not support six-dimensional Transpose. For the CPU build, register the reference Transpose implementation below (ranks 1–6, INT8 only), as was done for the reference build. Without it `ModelInit()` fails with `Transpose op only supports 1D-5D input arrays`. Background: [cmsis_nn_transpose_rank_limit.md](https://github.com/renesas/ruhmi-mcu-tflm/blob/main/docs/known_issues/cmsis_nn_transpose_rank_limit.md).

> [!WARNING]
> Running Step 4 again regenerates `model.cc` and **overwrites** the patched file. Re-apply the snippet after every compiler run.

<details>
<summary>Rank-6 reference Transpose for the generated <code>model.cc</code> (CPU build)</summary>

Add the includes to `model.cc` after the licence header (before the other code):

```cpp
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/transpose.h"
```

Add these functions inside the `extern "C"` block, before `ModelInit()`:

```cpp
static TfLiteStatus ReferenceTransposePrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, tflite::NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, tflite::NumOutputs(node), 1);

  tflite::TransposeContext op_context(context, node);
  const int rank = tflite::NumDimensions(op_context.input);
  TF_LITE_ENSURE_MSG(context, (rank > 0) && (rank <= 6),
                     "Transpose supports ranks 1 through 6");
  TF_LITE_ENSURE_EQ(context, op_context.input->type, kTfLiteInt8);
  TF_LITE_ENSURE_TYPES_EQ(context, op_context.input->type, op_context.output->type);
  TF_LITE_ENSURE_MSG(context, tflite::IsConstantTensor(op_context.perm),
                     "Transpose permutation must be constant");
  TF_LITE_ENSURE_EQ(context, tflite::NumDimensions(op_context.perm), 1);
  TF_LITE_ENSURE_EQ(context, op_context.perm->dims->data[0], rank);
  TF_LITE_ENSURE_EQ(context, tflite::NumDimensions(op_context.output), rank);

  const int32_t* permutation_data = tflite::GetTensorData<int32_t>(op_context.perm);
  bool seen_dimensions[6] = {false};
  for (int dimension = 0; dimension < rank; ++dimension) {
    const int32_t source_dimension = permutation_data[dimension];
    TF_LITE_ENSURE_MSG(context, (source_dimension >= 0) && (source_dimension < rank),
                       "Transpose permutation is out of bounds");
    TF_LITE_ENSURE_MSG(context, !seen_dimensions[source_dimension],
                       "Transpose permutation contains duplicates");
    seen_dimensions[source_dimension] = true;
    TF_LITE_ENSURE_EQ(context, op_context.output->dims->data[dimension],
                      op_context.input->dims->data[source_dimension]);
    TF_LITE_ENSURE_MSG(context, op_context.output->dims->data[dimension] > 0,
                       "Transpose dimensions must be positive");
  }
  return kTfLiteOk;
}

static TfLiteStatus ReferenceTransposeEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* permutation = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  const int32_t* permutation_data = tflite::micro::GetTensorData<int32_t>(permutation);

  size_t input_strides[6];
  size_t output_size = 1U;
  const int rank = input->dims->size;
  input_strides[rank - 1] = 1U;
  for (int dimension = rank - 1; dimension >= 0; --dimension) {
    output_size *= (size_t)output->dims->data[dimension];
    if (dimension > 0) {
      input_strides[dimension - 1] =
          input_strides[dimension] * (size_t)input->dims->data[dimension];
    }
  }

  const int8_t* input_data = tflite::micro::GetTensorData<int8_t>(input);
  int8_t* output_data = tflite::micro::GetTensorData<int8_t>(output);
  for (size_t output_index = 0U; output_index < output_size; ++output_index) {
    size_t remainder = output_index;
    size_t input_index = 0U;
    for (int dimension = rank - 1; dimension >= 0; --dimension) {
      const size_t output_dimension = (size_t)output->dims->data[dimension];
      const size_t coordinate = remainder % output_dimension;
      remainder /= output_dimension;
      input_index += coordinate * input_strides[permutation_data[dimension]];
    }
    output_data[output_index] = input_data[input_index];
  }
  return kTfLiteOk;
}
```

In `ModelInit()`, replace `resolver.AddTranspose();` with:

```cpp
resolver.AddTranspose(tflite::micro::RegisterOp(
    nullptr, ReferenceTransposePrepare, ReferenceTransposeEval));
```

</details>

---

## Step 5 — Embedded C Integration

> [!NOTE]
> This model is deployed with the TensorFlow Lite for Microcontrollers (TFLM) runtime. The deployed models use **full-integer INT8** weights, activations, and I/O.

Each variant's `embedded_c/<variant>/` folder (`m0` or `m2`) contains portable, board-independent files you can drop into any bare-metal or RTOS project.

| File | Purpose |
|------|--------|
| `model_metadata.h` | Compile-time constants — tensor shapes, quantisation params, resize/crop geometry, ImageNet mean/std, top-k |
| `preprocessing.h` / `preprocessing.c` | Bicubic-resize + centre-crop + ImageNet normalise RGB → quantized `[224, 224, 3]` int8 tensor |
| `postprocessing.h` / `postprocessing.c` | Dequantize int8 `[1000]` logits → softmax → top-k `(class_id, probability)` |

> [!NOTE]
> `preprocessing.c` places its scratch buffers (~803 KiB) in a `.ram_noinit` section; your linker script must provide that section. Both C files use `<math.h>` (`expf`, `floor`/`fabs` etc.), so link with `-lm`.

---

### 5.1 — Add files to your project

Copy the following into your firmware project (or add them to your include paths), using the subtree for the variant you are deploying:

```
embedded_c/<variant>/
├── model_metadata.h
├── preprocessing.h
├── preprocessing.c
├── postprocessing.h
└── postprocessing.c
```

Also copy the compiled model artifacts generated in [Step 4](#step-4--compile-for-ra8p1-ruhmi). The compiler writes them to `<output_dir>/<stem>_<CPU|NPU>_tflm[_external]/deploy/src/` — copy the files from that `deploy/src` folder:

- **CPU-only (TFLM / CMSIS-NN):** `embedded_c/<variant>/src_mcu/efficientvit_<variant>_224x224_int8_CPU_tflm[_external]/deploy/src/`
- **NPU-accelerated (Ethos-U55, Vela):** `embedded_c/<variant>/src_mcu_npu/efficientvit_<variant>_224x224_int8_NPU_tflm[_external]/deploy/src/`

---

### 5.2 — `model_metadata.h` — Key constants

```c
#include "model_metadata.h"
```

| Macro | Value | Description |
|-------|-------|-------------|
| `MODEL_INPUT_H` | `224` | Input height |
| `MODEL_INPUT_W` | `224` | Input width |
| `MODEL_INPUT_CHANNELS` | `3` | Input channels (RGB) |
| `MODEL_INPUT_ELEMENTS` | `150528` | Flat input size (224 × 224 × 3) |
| `MODEL_OUTPUT_CLASSES` | `1000` | ImageNet-1k class count |
| `RESIZE_SIZE` | `256` | Bicubic resize target before centre-crop (256 / 224 = 1 / 0.875) |
| `CROP_LEFT` / `CROP_TOP` | `16` | Centre-crop offset inside the 256 × 256 resized image |
| `MODEL_INPUT_SCALE` | `0.01865844801f` | INT8 input quantisation scale (shared by M0 and M2) |
| `MODEL_INPUT_ZERO_POINT` | `-14` | INT8 input zero-point (shared by M0 and M2) |
| `MODEL_OUTPUT_SCALE` | M0: `0.06742870808f` · M2: `0.05672957003f` | INT8 output dequantisation scale (per variant) |
| `MODEL_OUTPUT_ZERO_POINT` | M0: `-50` · M2: `-54` | INT8 output zero-point (per variant) |
| `IMAGENET_MEAN_{R,G,B}` | `0.485f, 0.456f, 0.406f` | Per-channel normalisation mean |
| `IMAGENET_STD_{R,G,B}` | `0.229f, 0.224f, 0.225f` | Per-channel normalisation std |
| `TOP_K_PREDICTIONS` | `5` | Number of predictions returned by `postprocess()` |

> [!NOTE]
> The quantization constants in `model_metadata.h` (`MODEL_INPUT_SCALE`, `MODEL_INPUT_ZERO_POINT`, `MODEL_OUTPUT_SCALE`, `MODEL_OUTPUT_ZERO_POINT`) match the reference build used for the performance figures. Scale and zero-point depend on the calibration data, so a model you build yourself has different values (the output constants in particular; a model calibrated on synthetic data differs by a factor of 2–4). Take them from the generated `model.h` — `INPUT_SCALE_<tensor>`, `INPUT_ZERO_POINT_<tensor>`, `OUTPUT_SCALE_<tensor>`, `OUTPUT_ZERO_POINT_<tensor>` (or the `model_quantize_*()` / `model_dequantize_*()` helpers) — and update `model_metadata.h`. Otherwise the class order stays correct but the returned probabilities are skewed. Tensor arena size: use `TENSOR_ARENA_SIZE` from the generated `model.cc`.

---

### 5.3 — Preprocessing — `preprocess()`

**API:**

```c
#include "preprocessing.h"

void preprocess(const uint8_t *p_src_rgb888,
                int32_t        src_w,
                int32_t        src_h,
                int8_t        *p_dst_int8);
```

Converts an RGB888 image (`src_h × src_w × 3`, uint8) into the quantized `[224, 224, 3]` int8 model input: bicubic resize to 256 × 256, centre-crop to 224 × 224, ImageNet mean/std normalisation, then INT8 quantisation. `src_h` must be ≤ `1024`. The resize follows Pillow's bicubic filter with anti-aliasing, so for the same frame the result is close to `inference.py`.

**Typical call:**

```c
#include "model_metadata.h"
#include "preprocessing.h"

static int8_t s_input[MODEL_INPUT_ELEMENTS];   /* 150528 bytes */

preprocess(rgb_buf, cam_width, cam_height, s_input);
/* s_input is ready to pass to the TFLM inference call */
```

---

### 5.4 — Postprocessing — `postprocess()`

**API:**

```c
#include "postprocessing.h"

typedef struct
{
    int32_t class_id   [TOP_K_PREDICTIONS];
    float   probability[TOP_K_PREDICTIONS];
} TopKResult_t;

void postprocess(const int8_t *p_output_int8,
                 float        *p_scores,
                 TopKResult_t *p_result);

float dequantize_output(int8_t q_int8);
```

Dequantizes the int8 `[1000]` logits, applies softmax into the caller-provided `p_scores` buffer, and fills `p_result` with the top-`TOP_K_PREDICTIONS` classes in descending order. `dequantize_output()` dequantizes a single logit.

**Typical call:**

```c
#include "model_metadata.h"
#include "postprocessing.h"

static float        s_scores[MODEL_OUTPUT_CLASSES];   /* scratch buffer */
static TopKResult_t s_topk;

postprocess(model_output_q, s_scores, &s_topk);
for (int k = 0; k < TOP_K_PREDICTIONS; k++)
    printf("#%d class=%d prob=%.4f\n", k + 1, (int)s_topk.class_id[k], s_topk.probability[k]);
```

---

## License / Provenance

| Component | Source | Licence |
|-----------|--------|---------|
| EfficientViT model & weights | [EfficientViT (microsoft/Cream)](https://github.com/microsoft/Cream/tree/main/EfficientViT); weights via the [EfficientViT Model Zoo release](https://github.com/xinyuliu-jeffrey/EfficientViT_Model_Zoo) | MIT |
| ImageNet-1k dataset | [ImageNet](https://image-net.org/download.php) | Research use only — not redistributable; user-provided for calibration/evaluation, not downloaded by this repository |
