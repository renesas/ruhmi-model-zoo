#!/usr/bin/env python3
# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single-image TFLite inference for FastDepth (MobileNet-NNConv5, 224x224 input).

Supports both FP32 and INT8 models and saves a JET-colorized depth
visualization plus the raw metric depth map.

Usage:
    python inference.py path/to/image.jpg
    python inference.py path/to/image.jpg --model model/fastdepth_224x224_int8.tflite
    python inference.py --image path/to/image.jpg --output-dir output/
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
import numpy as np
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


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "fastdepth_224x224_fp32.tflite"
OUTPUT_DIR = BASE_DIR / "output"


def _display(path) -> str:
    """Show paths under python/ relative to it (no absolute paths in the log)."""
    try:
        return str(Path(path).resolve().relative_to(BASE_DIR))
    except ValueError:
        return str(path)


def _quantize(value: np.ndarray, scale: float, zero_point: int, dtype) -> np.ndarray:
    """Quantize a float32 array to ``dtype`` using ``scale``/``zero_point``."""
    info = np.iinfo(dtype)
    q = np.round(value / scale + zero_point)
    return np.clip(q, info.min, info.max).astype(dtype)


def _prepare_input(image_rgb: np.ndarray, input_detail: dict):
    """Resize to the model's input size and convert to the required dtype.

    Pixels are scaled to [0, 1] (pixel / 255.0) per the official FastDepth
    demo preprocessing, then optionally quantized using the tensor's own
    scale/zero point.

    Returns
    -------
    (input_tensor, resized_rgb) : tuple
        input_tensor : np.ndarray, shape (1, H, W, 3), model-ready dtype
        resized_rgb  : np.ndarray, shape (H, W, 3), uint8, for reference
    """
    shape = input_detail["shape"]
    if len(shape) != 4:
        raise ValueError(f"Expected 4D input shape, got {shape}")

    in_h, in_w = int(shape[1]), int(shape[2])
    resized = cv2.resize(image_rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)

    dtype = input_detail["dtype"]
    normalized = resized.astype(np.float32) / 255.0
    if dtype == np.float32:
        x = normalized
    elif dtype in (np.int8, np.uint8):
        scale, zero_point = input_detail.get("quantization", (0.0, 0))
        if scale == 0:
            raise ValueError("Invalid quantized input scale=0")
        x = _quantize(normalized, scale, zero_point, dtype)
    else:
        raise ValueError(f"Unsupported input dtype: {dtype}")

    return np.expand_dims(x, axis=0), resized


def _dequantize_output(output: np.ndarray, output_detail: dict) -> np.ndarray:
    """Convert the raw output tensor to float32 metric depth (meters), dequantizing if needed."""
    dtype = output_detail["dtype"]
    if dtype == np.float32:
        return output.astype(np.float32)
    if dtype in (np.int8, np.uint8):
        scale, zero_point = output_detail.get("quantization", (0.0, 0))
        if scale == 0:
            raise ValueError("Invalid quantized output scale=0")
        return (output.astype(np.float32) - zero_point) * scale
    raise ValueError(f"Unsupported output dtype: {dtype}")


def run_tflite_inference(model_path: Path, image_path: Path):
    """Run the TFLite model on a single image and return the metric depth map.

    Returns
    -------
    (original, resized_rgb, depth_map, input_detail, output_detail) : tuple
        original      : PIL.Image, the original RGB image
        resized_rgb   : np.ndarray (H, W, 3) uint8, model-input-sized RGB image
        depth_map     : np.ndarray (H, W) float32, predicted metric depth (meters)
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
    depth_map = _dequantize_output(output, output_detail)
    depth_map = np.squeeze(depth_map).astype(np.float32)

    return original, resized_rgb, depth_map, input_detail, output_detail


def colorize_depth(depth_map: np.ndarray) -> np.ndarray:
    """Min/max-normalize ``depth_map`` to uint8 and apply a JET colormap (visualization only)."""
    d_min, d_max = float(depth_map.min()), float(depth_map.max())
    span = d_max - d_min if d_max > d_min else 1.0
    normalized = ((depth_map - d_min) / span * 255.0).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)


def save_outputs(image_path: Path, output_dir: Path, depth_map: np.ndarray):
    """Save a JET-colorized depth visualization (PNG) and the raw depth map (.npy).

    Returns
    -------
    (color_out, raw_out) : tuple of Path, the two written file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    color_image = colorize_depth(depth_map)

    stem = image_path.stem
    color_out = output_dir / f"{stem}_depth.png"
    raw_out = output_dir / f"{stem}_depth.npy"

    for arr, out_path, is_image in _progress(
        [(color_image, color_out, True), (depth_map, raw_out, False)],
        desc="  saving outputs", unit="file",
    ):
        if is_image:
            Image.fromarray(arr).save(out_path)
        else:
            np.save(out_path, arr)
    return color_out, raw_out


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def main() -> int:
    """CLI entry point: run inference on one image and save depth visualization + raw map."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", default=None, help="Path to your input image (JPEG/PNG). Required (or use --image).")
    parser.add_argument("--image", dest="image_flag", default=None, help="Path to your input image (alternative to the positional IMAGE).")
    parser.add_argument("--model", default=str(MODEL_PATH), help=f"Path to TFLite model (default: {_display(MODEL_PATH)}).")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help=f"Directory for outputs (default: {_display(OUTPUT_DIR)}).")
    args = parser.parse_args()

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

    original, resized_rgb, depth_map, input_detail, output_detail = run_tflite_inference(model_path, image_path)
    color_out, raw_out = save_outputs(image_path, Path(args.output_dir), depth_map)

    print(f"Input image: {_display(image_path)}")
    print(f"Model: {_display(model_path)}")
    print(f"Original size: {original.size[0]}x{original.size[1]}")
    print(f"Model input shape: {input_detail['shape']}, dtype: {input_detail['dtype']}, quant: {input_detail.get('quantization', (0.0, 0))}")
    print(f"Model output shape: {output_detail['shape']}, dtype: {output_detail['dtype']}, quant: {output_detail.get('quantization', (0.0, 0))}")
    print(f"Depth range: {depth_map.min():.3f} m - {depth_map.max():.3f} m (mean {depth_map.mean():.3f} m)")
    print(f"Depth visualization: {_display(color_out)}")
    print(f"Raw depth map: {_display(raw_out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
