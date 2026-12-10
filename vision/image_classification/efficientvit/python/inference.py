#!/usr/bin/env python3
# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause
"""Single-image TFLite inference for EfficientViT (ImageNet-1k, 224x224).

Supports the M0 and M2 variants (select with ``--variant``) in both FP32 and
INT8 formats. Prints the top-5 ImageNet predictions.

Usage:
    python inference.py path/to/image.jpg
    python inference.py path/to/image.jpg --variant m2 --model model/efficientvit_m2_224x224_int8.tflite
    python inference.py --image path/to/image.jpg --top-k 5
"""

import argparse
import itertools
import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
from PIL import Image
import tensorflow as tf


class Spinner:
    """Console spinner for blocking calls that have no discrete progress steps."""

    def __init__(self, message: str = "Working"):
        self.message = message
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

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


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
VARIANT_SPECS = {
    "m0": {"fp32": "efficientvit_m0_224x224_fp32.tflite", "int8": "efficientvit_m0_224x224_int8.tflite"},
    "m2": {"fp32": "efficientvit_m2_224x224_fp32.tflite", "int8": "efficientvit_m2_224x224_int8.tflite"},
}

MODEL_PATH = BASE_DIR / "model" / VARIANT_SPECS["m0"]["fp32"]
CLASS_INDEX_PATH = BASE_DIR / "utils" / "imagenet_class_index.json"

IMG_SIZE = 224
RESIZE_SIZE = int(IMG_SIZE / 0.875)  # 256, timm default for 224 eval

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resolve_variant(variant: Optional[str] = "m0") -> str:
    if variant is None:
        return "m0"
    key = str(variant).strip().lower().replace("efficientvit-", "").replace("efficientvit_", "")
    if key.startswith("m") and key[1:].isdigit():
        key = f"m{key[1:]}"
    if key not in VARIANT_SPECS:
        raise ValueError(f"Unsupported EfficientViT variant: {variant!r}. Choose from {sorted(VARIANT_SPECS)}")
    return key


def get_default_model_path(variant: Optional[str] = "m0", model_type: str = "fp32") -> Path:
    key = resolve_variant(variant)
    if model_type not in {"fp32", "int8"}:
        raise ValueError(f"Unsupported model type: {model_type!r}")
    return BASE_DIR / "model" / VARIANT_SPECS[key][model_type]


# ──────────────────────────────────────────────────────────────────────────────
# Preprocessing / postprocessing
# ──────────────────────────────────────────────────────────────────────────────
def _quantize(value: np.ndarray, scale: float, zero_point: int, dtype) -> np.ndarray:
    """Quantize a float32 array to ``dtype`` using ``scale``/``zero_point``."""
    info = np.iinfo(dtype)
    q = np.round(value / scale + zero_point)
    return np.clip(q, info.min, info.max).astype(dtype)


def _dequantize_output(output: np.ndarray, output_detail: dict) -> np.ndarray:
    """Convert the raw output tensor to float32, dequantizing if the tensor is int8/uint8."""
    dtype = output_detail["dtype"]
    if dtype == np.float32:
        return output.astype(np.float32)
    if dtype in (np.int8, np.uint8):
        scale, zero_point = output_detail.get("quantization", (0.0, 0))
        if scale == 0:
            raise ValueError("Invalid quantized output scale=0")
        return (output.astype(np.float32) - zero_point) * scale
    raise ValueError(f"Unsupported output dtype: {dtype}")


def _prepare_input(image_pil: Image.Image, input_detail: dict):
    """Resize (256, bicubic) + centre-crop 224 + ImageNet mean/std normalisation,
    then quantize to int8/uint8 if the model requires it.

    Returns
    -------
    (input_tensor, cropped_rgb) : tuple
        input_tensor : np.ndarray, shape (1, 224, 224, 3), model-ready dtype
        cropped_rgb  : np.ndarray, shape (224, 224, 3), uint8, for reference
    """
    shape = input_detail["shape"]
    if len(shape) != 4:
        raise ValueError(f"Expected 4D input shape, got {shape}")
    in_h, in_w = int(shape[1]), int(shape[2])

    resized = image_pil.resize((RESIZE_SIZE, RESIZE_SIZE), Image.BICUBIC)
    left = (RESIZE_SIZE - in_w) // 2
    top = (RESIZE_SIZE - in_h) // 2
    cropped = resized.crop((left, top, left + in_w, top + in_h))
    cropped_rgb = np.asarray(cropped, dtype=np.uint8)

    arr = cropped_rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD

    dtype = input_detail["dtype"]
    if dtype == np.float32:
        x = arr
    elif dtype in (np.int8, np.uint8):
        scale, zero_point = input_detail.get("quantization", (0.0, 0))
        if scale == 0:
            raise ValueError("Invalid quantized input scale=0")
        x = _quantize(arr, scale, zero_point, dtype)
    else:
        raise ValueError(f"Unsupported input dtype: {dtype}")

    return np.expand_dims(x, axis=0), cropped_rgb


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically-stable softmax over the last (only) axis of a 1-D vector."""
    z = logits - float(logits.max())
    e = np.exp(z)
    return e / e.sum()


def _load_class_names():
    """Load the ``idx -> (wnid, human_readable)`` map from ``utils/imagenet_class_index.json``."""
    if not CLASS_INDEX_PATH.is_file():
        raise SystemExit(f"[ERROR] Missing class index file: {CLASS_INDEX_PATH}")
    with open(CLASS_INDEX_PATH, "r") as f:
        raw = json.load(f)
    idx_to_name = {int(k): (v[0], v[1]) for k, v in raw.items()}
    return idx_to_name


# ──────────────────────────────────────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────────────────────────────────────
def run_tflite_inference(model_path: Path, image_path: Path):
    """Run the TFLite model on a single image and return the softmax probability vector.

    Returns
    -------
    (image, cropped_rgb, probs, input_detail, output_detail) : tuple
        image         : PIL.Image, the original RGB image
        cropped_rgb   : np.ndarray (H, W, 3) uint8, model-input-sized RGB image
        probs         : np.ndarray (1000,) float32, softmax probabilities
        input_detail  : dict, interpreter input tensor details
        output_detail : dict, interpreter output tensor details
    """
    with Spinner("Loading model"):
        interpreter = tf.lite.Interpreter(model_path=str(model_path))
        interpreter.allocate_tensors()

    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    image = Image.open(image_path).convert("RGB")
    input_tensor, cropped_rgb = _prepare_input(image, input_detail)
    interpreter.set_tensor(input_detail["index"], input_tensor)

    with Spinner("Running inference"):
        interpreter.invoke()

    output = interpreter.get_tensor(output_detail["index"])
    logits = _dequantize_output(output, output_detail).reshape(-1)
    probs = _softmax(logits)
    return image, cropped_rgb, probs, input_detail, output_detail


def top_k(probs: np.ndarray, k: int, idx_to_name):
    """Return the ``k`` highest-probability (class_id, wnid, human_name, probability) tuples."""
    k = int(max(1, min(k, probs.shape[0])))
    part = np.argpartition(-probs, k - 1)[:k]
    order = part[np.argsort(-probs[part])]
    out = []
    for cid in order:
        cid = int(cid)
        wnid, name = idx_to_name.get(cid, ("?", "?"))
        out.append((cid, wnid, name, float(probs[cid])))
    return out


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def main() -> int:
    """CLI entry point: run inference on one image and print + save the top-K predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", default=None, help="Path to input image (JPEG/PNG).")
    parser.add_argument("--image", dest="image_flag", default=None, help="Path to input image.")
    parser.add_argument("--variant", type=str, default="m0",
                        choices=sorted(VARIANT_SPECS),
                        help="EfficientViT variant to use: m0 or m2.")
    parser.add_argument("--model", default=None,
                        help="Optional path to a TFLite model. If omitted, the default FP32 model for the selected variant is used.")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of top predictions to print (default: 5).")
    args = parser.parse_args()

    image_arg = args.image_flag or args.image
    if image_arg is None:
        print("[ERROR] Missing input image argument")
        return 1
    image_path = Path(image_arg)
    if not image_path.is_file():
        print(f"[ERROR] Input image not found: {image_path}")
        return 1

    model_path = Path(args.model) if args.model else get_default_model_path(args.variant, "fp32")
    if not model_path.is_file():
        print(f"[ERROR] Model not found: {model_path}")
        return 1

    idx_to_name = _load_class_names()
    image, _cropped, probs, input_detail, output_detail = run_tflite_inference(
        model_path, image_path,
    )
    top_entries = top_k(probs, args.top_k, idx_to_name)

    model_type = "INT8" if input_detail["dtype"] == np.int8 else "FP32"
    print(f"\nModel   : {model_path}  ({model_type})")
    print(f"Image   : {image_path}")
    print(f"Top-K   : {args.top_k}")
    print()

    print("─" * 60)
    print(f"{'Rank':<6} {'Class':>6}   {'Label':<35} {'Probability':>12}")
    print("─" * 60)
    for rank, (cid, wnid, name, prob) in enumerate(top_entries, 1):
        print(f"  {rank:<4} {cid:>6}   {name:<35} {prob:>12.6f}")
    print("─" * 60)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
