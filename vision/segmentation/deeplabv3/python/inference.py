#!/usr/bin/env python3
# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single-image TFLite inference for DeepLabV3 MobileNetV2 (257 input).

Supports both FP32 and INT8 models and saves a colorized segmentation mask plus
an overlay image.

IMPORTANT - preprocessing:
  The model's own embedded metadata (NormalizationOptions mean=127.5,
  std=127.5) states pixels must be scaled to [-1, 1]: (pixel - 127.5) / 127.5.
  This differs from models that expect [0, 1] or raw [0, 255] input, so do not
  copy the normalization from another model without checking its metadata.

Usage:
    python inference.py path/to/image.jpg
    python inference.py path/to/image.jpg --model model/deeplabv3_257_int8_logits.tflite
    python inference.py --image path/to/image.jpg --output-dir output/
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import cv2
from PIL import Image
import tensorflow as tf

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False

import itertools
import threading
import time


class Spinner:
    """Console spinner for blocking calls that have no discrete progress steps."""

    def __init__(self, message: str = "Working"):
        self.message = message
        self._stop_event = threading.Event()
        self._thread = None

    def _spin(self) -> None:
        for ch in itertools.cycle("|/-\\"):
            if self._stop_event.is_set():
                break
            print(f"\r  {self.message}... {ch}", end="", flush=True)
            time.sleep(0.1)
        print("\r" + " " * (len(self.message) + 8) + "\r", end="", flush=True)

    def __enter__(self) -> "Spinner":
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
        return False


def _progress(iterable, **kwargs):
    """Wrap iterable with a tqdm progress bar if tqdm is available, else return as-is."""
    if _HAS_TQDM:
        return tqdm(iterable, **kwargs)
    return iterable


# ───────────────────────────────────────────────────────────────────────────────
# Configuration
# ────────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "deeplabv3_257_fp32.tflite"
OUTPUT_DIR = BASE_DIR / "output"

PASCAL_VOC_LABELS = np.asarray([
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
    "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tv",
])


def create_pascal_label_colormap() -> np.ndarray:
    """Build the standard 256-entry Pascal VOC label-to-RGB colormap."""
    colormap = np.zeros((256, 3), dtype=np.int32)
    ind = np.arange(256, dtype=np.int32)
    for shift in reversed(range(8)):
        for channel in range(3):
            colormap[:, channel] |= ((ind >> channel) & 1) << shift
        ind >>= 3
    return colormap


def label_to_color_image(label_map: np.ndarray) -> np.ndarray:
    """Map a 2-D array of class indices to an RGB image via the Pascal VOC colormap."""
    if label_map.ndim != 2:
        raise ValueError(f"Expected 2-D label map, got {label_map.shape}")
    colormap = create_pascal_label_colormap()
    max_label = int(np.max(label_map)) if label_map.size else 0
    if max_label >= len(colormap):
        raise ValueError(f"Label value too large for colormap: {max_label}")
    return colormap[label_map]


def _prepare_input(image_rgb: np.ndarray, input_detail: dict) -> np.ndarray:
    """Resize to the model's input size and convert to the required dtype.

    For float32 models the pixels are scaled to [-1, 1] (model metadata:
    NormalizationOptions mean=127.5, std=127.5). For int8 models the same
    [-1, 1] float value is then quantized using the tensor's own scale/zero
    point.

    Returns
    -------
    (input_tensor, resized_rgb) : tuple
        input_tensor : np.ndarray, shape (1, H, W, 3), model-ready dtype
        resized_rgb  : np.ndarray, shape (H, W, 3), uint8, for overlay visualization
    """
    shape = input_detail["shape"]
    if len(shape) != 4:
        raise ValueError(f"Expected 4D input shape, got {shape}")

    in_h, in_w = int(shape[1]), int(shape[2])
    # Bilinear resize matching the model's original export (TFLite Task Library
    # libyuv bilinear). cv2.INTER_LINEAR is the faithful stock-library proxy and
    # is what the on-device C preprocessing mirrors within a small tolerance.
    resized = cv2.resize(image_rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)

    dtype = input_detail["dtype"]
    if dtype == np.float32:
        # Model metadata specifies NormalizationOptions(mean=127.5, std=127.5),
        # i.e. the graph expects pixels scaled to [-1, 1].
        x = resized.astype(np.float32) / 127.5 - 1.0
    elif dtype == np.int8:
        scale, zero_point = input_detail.get("quantization", (0.0, 0))
        if scale == 0:
            raise ValueError("Invalid int8 input quantization scale=0")
        f = resized.astype(np.float32) / 127.5 - 1.0
        q = np.round(f / scale + zero_point)
        x = np.clip(q, -128, 127).astype(np.int8)
    elif dtype == np.uint8:
        x = resized.astype(np.uint8)
    else:
        raise ValueError(f"Unsupported input dtype: {dtype}")

    return np.expand_dims(x, axis=0), resized


def _dequantize_output(output: np.ndarray, output_detail: dict) -> np.ndarray:
    """Convert the raw output tensor to float32 class scores, dequantizing if needed."""
    dtype = output_detail["dtype"]
    if dtype == np.float32:
        return output.astype(np.float32)
    if dtype in (np.int8, np.uint8):
        scale, zero_point = output_detail.get("quantization", (0.0, 0))
        if scale == 0:
            raise ValueError("Invalid quantized output scale=0")
        return (output.astype(np.float32) - zero_point) * scale
    raise ValueError(f"Unsupported output dtype: {dtype}")


def upsample_argmax_logits(logits: np.ndarray) -> np.ndarray:
    """Segmentation map from the NPU model's 33x33x21 int8 logits (deeplabv3_257_int8_logits.tflite).

    Bit-exact model of embedded_c/postprocessing.c: align_corners bilinear upsampling 33 -> 257 (factor 8,
    integer weights k/8) fused with the argmax over the 21 classes. All classes share one scale/zero-point, so
    the argmax is taken on the integer interpolation sums; ties keep the lowest class index.
    """
    q = logits.reshape(logits.shape[-3:]).astype(np.int32)
    h, w, _ = q.shape
    f = 8
    y = np.arange((h - 1) * f + 1)
    y0 = np.minimum(y // f, h - 2)
    fy = y - y0 * f
    rows = q[y0] * (f - fy)[:, None, None] + q[y0 + 1] * fy[:, None, None]
    x = np.arange((w - 1) * f + 1)
    x0 = np.minimum(x // f, w - 2)
    fx = x - x0 * f
    full = rows[:, x0] * (f - fx)[None, :, None] + rows[:, x0 + 1] * fx[None, :, None]
    return full.argmax(-1).astype(np.int32)


def run_tflite_inference(model_path: Path, image_path: Path):
    """Run the TFLite model on a single image and return the segmentation map.

    Returns
    -------
    (original, resized_rgb, seg_map, input_detail, output_detail) : tuple
        original      : PIL.Image, the original RGB image
        resized_rgb   : np.ndarray (H, W, 3) uint8, model-input-sized RGB image
        seg_map       : np.ndarray (H, W) int32, per-pixel predicted class index
        input_detail  : dict, interpreter input tensor details
        output_detail : dict, interpreter output tensor details
    """
    with Spinner("Loading model"):
        interpreter = tf.lite.Interpreter(model_path=str(model_path))
        interpreter.allocate_tensors()

    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    original = Image.open(image_path).convert("RGB")
    original_rgb = np.asarray(original)

    input_tensor, resized_rgb = _prepare_input(original_rgb, input_detail)
    interpreter.set_tensor(input_detail["index"], input_tensor)
    with Spinner("Running inference"):
        interpreter.invoke()

    output = interpreter.get_tensor(output_detail["index"])
    if tuple(output.shape[1:3]) == (33, 33):
        # NPU deployment model: upsampling + argmax as on the device (no dequantisation needed).
        seg_map = upsample_argmax_logits(output)
    else:
        scores = _dequantize_output(output, output_detail)
        seg_map = np.argmax(scores, axis=-1)
    if seg_map.ndim == 3 and seg_map.shape[0] == 1:
        seg_map = seg_map[0]
    seg_map = seg_map.astype(np.int32)

    return original, resized_rgb, seg_map, input_detail, output_detail


def save_outputs(image_path: Path, output_dir: Path, seg_map: np.ndarray, resized_rgb: np.ndarray):
    """Save a colorized segmentation mask and an overlay image to ``output_dir``.

    Returns
    -------
    (seg_out, overlay_out) : tuple of Path, the two written file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    seg_image = label_to_color_image(seg_map).astype(np.uint8)
    overlay = (0.7 * resized_rgb + 0.3 * seg_image).astype(np.uint8)

    stem = image_path.stem
    seg_out = output_dir / f"{stem}_segmentation.png"
    overlay_out = output_dir / f"{stem}_overlay.png"

    for arr, out_path in _progress(
        [(seg_image, seg_out), (overlay, overlay_out)], desc="  saving outputs", unit="file"
    ):
        Image.fromarray(arr).save(out_path)
    return seg_out, overlay_out


def summarize_mask(seg_map: np.ndarray):
    """Return the (label_name, pixel_count) of the most common non-background class."""
    counts = np.bincount(seg_map.ravel(), minlength=len(PASCAL_VOC_LABELS))
    non_bg = counts[1:]
    if non_bg.size == 0 or np.sum(non_bg) == 0:
        return "background", 0
    top_idx = int(np.argmax(non_bg)) + 1
    return PASCAL_VOC_LABELS[top_idx], int(counts[top_idx])


# ────────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────────
def main() -> int:
    """CLI entry point: run inference on one image and save mask + overlay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", default=None, help="Path to your input image (JPEG/PNG). Required (or use --image).")
    parser.add_argument("--image", dest="image_flag", default=None, help="Path to your input image (alternative to the positional IMAGE).")
    parser.add_argument("--model", default=str(MODEL_PATH), help=f"Path to TFLite model (default: {MODEL_PATH}).")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help=f"Directory for outputs (default: {OUTPUT_DIR}).")
    args = parser.parse_args()

    if args.image and args.image_flag:
        parser.error("Specify only one image input: either positional IMAGE or --image, not both.")

    image_path = Path(args.image_flag or args.image) if (args.image_flag or args.image) else None
    if image_path is None:
        parser.error("an input image is required: pass IMAGE or --image /path/to/your_image.jpg")
    if not image_path.is_file():
        print(f"[ERROR] Input image not found: {image_path}")
        return 1

    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"[ERROR] Model not found: {model_path}")
        return 1

    original, resized_rgb, seg_map, input_detail, output_detail = run_tflite_inference(model_path, image_path)
    seg_out, overlay_out = save_outputs(image_path, Path(args.output_dir), seg_map, resized_rgb)
    label_name, pixel_count = summarize_mask(seg_map)

    print(f"Input image: {image_path}")
    print(f"Model: {model_path}")
    print(f"Original size: {original.size[0]}x{original.size[1]}")
    print(f"Model input shape: {input_detail['shape']}, dtype: {input_detail['dtype']}, quant: {input_detail.get('quantization', (0.0, 0))}")
    print(f"Model output shape: {output_detail['shape']}, dtype: {output_detail['dtype']}, quant: {output_detail.get('quantization', (0.0, 0))}")
    print(f"Dominant class: {label_name} ({pixel_count} pixels)")
    print(f"Segmentation image: {seg_out}")
    print(f"Overlay image: {overlay_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
