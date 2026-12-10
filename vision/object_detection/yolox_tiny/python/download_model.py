#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause
"""
YOLOX-Tiny -- Download .pth, Export to ONNX, and Convert to TFLite FP32/INT8
==============================================================================
Downloads the pre-trained YOLOX-Tiny checkpoint (.pth) from the official YOLOX
GitHub release, exports it to ONNX (intermediate), and converts to TFLite FP32/INT8
using onnx2tf with user-provided calibration images (e.g. COCO val2017).
The network definition is the vendored YOLOX code in utils/yolox_model.py
(Megvii, Apache-2.0).

All TFLite outputs are stored under model/ within this project directory.

Pipeline:
  1. Download YOLOX-Tiny .pth from GitHub Releases
  2. PyTorch .pth -> ONNX FP32  (via torch.onnx.export, using local utils/)
  3. ONNX FP32 -> TFLite FP32  (via onnx2tf)
  4. ONNX FP32 -> TFLite INT8  (via onnx2tf + TFLite quantization; uses --calib-dir,
     or random synthetic data if omitted -- noticeably lower accuracy)

Usage:
  python download_model.py --calib-dir /path/to/val2017   # full pipeline (FP32 + INT8)
  python download_model.py --mode fp32              # TFLite FP32 only
  python download_model.py --mode int8 --calib-dir /my/images   # TFLite FP32 + INT8
  python download_model.py --input-size 416         # export at 416x416 (no suffix)
  python download_model.py --input-size 224         # export at 224x224 (default, adds _224 suffix)
  python download_model.py --calib-dir /my/images --calib-num 200   # number of calibration images
  python download_model.py --force                  # re-convert even if files exist
  python download_model.py --skip-convert           # download .pth only, no conversion
"""

import argparse
import os
import shutil
import sys
import urllib.request
from typing import List

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

OUTPUT_DIR  = "model"
PTH_PATH    = os.path.join(OUTPUT_DIR, "yolox_tiny.pth")

# YOLOX-Tiny model defaults
INPUT_SIZE = 224


def _model_paths(input_size: int = INPUT_SIZE):
    """Return (onnx_fp32, onnx_int8, tflite_fp32, tflite_int8) paths.

    When input_size == 416 the names carry no size suffix.  For any other
    size (including the 224 default) a ``_<size>`` suffix
    is inserted, e.g. ``yolox_tiny_224.onnx``.
    """
    if input_size == 416:
        sfx = ""
    else:
        sfx = f"_{input_size}"
    return (
        os.path.join(OUTPUT_DIR, f"yolox_tiny{sfx}.onnx"),
        os.path.join(OUTPUT_DIR, f"yolox_tiny{sfx}_int8.onnx"),
        os.path.join(OUTPUT_DIR, f"yolox_tiny{sfx}_FP32.tflite"),
        os.path.join(OUTPUT_DIR, f"yolox_tiny{sfx}_INT8.tflite"),
    )


# Legacy global paths (default input size, kept for imports)
ONNX_PATH, INT8_PATH, TFLITE_FP32, TFLITE_INT8 = _model_paths(INPUT_SIZE)
NUM_CLASSES        = 80
PAD_VALUE          = 114

# Calibration defaults (calibration images are user-provided via --calib-dir)
CALIB_DIR          = None
DEFAULT_CALIB_NUM  = 100

SYNTHETIC_CALIB_WARNING = (
    "[WARNING] No calibration dataset given (--calib-dir). Calibrating INT8 on random synthetic data.\n"
    "          The INT8 model will run, but its accuracy will be noticeably lower than with real data.\n"
    "          Use it for flow testing and latency/memory measurement only; for deployment pass\n"
    "          --calib-dir /path/to/coco/val2017."
)

# Download URLs
YOLOX_TINY_PTH_URL = (
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
    "yolox_tiny.pth"
)


# --------------------------------------------------------------------------
# Helper utilities
# --------------------------------------------------------------------------
def _download_with_progress(url: str, dest: str) -> None:
    """Download *url* to *dest* with a live progress bar."""
    print(f"Downloading {url}\n         -> {dest} ...")
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    if _HAS_TQDM:
        class _Reporter:
            def __init__(self):
                self.pbar = None
            def __call__(self, block_num, block_size, total_size):
                if self.pbar is None:
                    self.pbar = tqdm(total=total_size, unit="B",
                                     unit_scale=True, desc="  download")
                self.pbar.update(min(block_size, max(0, total_size - self.pbar.n)))
                if block_num * block_size >= total_size:
                    self.pbar.close()
        urllib.request.urlretrieve(url, dest, reporthook=_Reporter())
    else:
        def _report(b, bs, total):
            sys.stdout.write(f"\r  {b*bs/1e6:.1f} / {total/1e6:.1f} MB")
            sys.stdout.flush()
        urllib.request.urlretrieve(url, dest, reporthook=_report)
        sys.stdout.write("\n")


def list_images(folder: str, need: int,
                exts=(".jpg", ".jpeg", ".png", ".bmp")) -> List[str]:
    """Return up to *need* image paths from *folder*."""
    if not folder or not os.path.isdir(folder):
        return []
    out = []
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if f.lower().endswith(exts):
                out.append(os.path.join(root, f))
                if len(out) >= need:
                    return out
    return out


# --------------------------------------------------------------------------
# Preprocessing (matches inference.py exactly)
# --------------------------------------------------------------------------
def preprocess_image(image_path: str, input_size: int = INPUT_SIZE):
    """Load and preprocess a single image for YOLOX-Tiny.

    YOLOX convention: letterbox resize with gray (114) padding,
    float32 0-255 range (no /255 normalisation), HWC -> NCHW.
    """
    import cv2
    import numpy as np

    img = cv2.imread(image_path)
    if img is None:
        return None

    ih, iw = img.shape[:2]
    scale = min(input_size / iw, input_size / ih)
    new_w, new_h = int(iw * scale), int(ih * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    padded = np.full((input_size, input_size, 3), PAD_VALUE, dtype=np.uint8)
    pad_w = (input_size - new_w) // 2
    pad_h = (input_size - new_h) // 2
    padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized

    blob = padded.astype(np.float32).transpose(2, 0, 1)[np.newaxis, ...]  # NCHW
    return blob


# --------------------------------------------------------------------------
# Pipeline functions
# --------------------------------------------------------------------------
def download_checkpoint():
    """Download the pre-trained YOLOX-Tiny checkpoint from GitHub Releases."""
    print("\n" + "=" * 60)
    print("  Download YOLOX-Tiny .pth")
    print("=" * 60)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if os.path.isfile(PTH_PATH):
        size_mb = os.path.getsize(PTH_PATH) / 1024 / 1024
        print(f"[OK] Checkpoint already exists: {PTH_PATH} ({size_mb:.1f} MB)")
        return

    _download_with_progress(YOLOX_TINY_PTH_URL, PTH_PATH)
    size_mb = os.path.getsize(PTH_PATH) / 1024 / 1024
    print(f"[OK] Downloaded: {PTH_PATH} ({size_mb:.1f} MB)")


def export_onnx(input_size: int = INPUT_SIZE):
    """Export the YOLOX-Tiny PyTorch model to ONNX format.

    Uses the self-contained model builder in utils/yolox_model.py.
    No dependency on the external yolox package.
    """
    onnx_path = _model_paths(input_size)[0]

    print("\n" + "=" * 60)
    print(f"  Export PyTorch .pth -> ONNX FP32  ({input_size}x{input_size})")
    print("=" * 60)

    if os.path.isfile(onnx_path):
        size_mb = os.path.getsize(onnx_path) / 1024 / 1024
        print(f"[OK] ONNX already exists: {onnx_path} ({size_mb:.1f} MB)")
        return

    import torch
    from torch import nn
    from utils.yolox_model import build_yolox_tiny, replace_module, SiLU

    # Build model from scratch (YOLOX-Tiny: depth=0.33, width=0.375, depthwise=False)
    print("  Building YOLOX-Tiny architecture ...")
    model = build_yolox_tiny(num_classes=NUM_CLASSES)

    # Load checkpoint
    print(f"  Loading weights from {PTH_PATH} ...")
    ckpt = torch.load(PTH_PATH, map_location="cpu")
    if "model" in ckpt:
        ckpt = ckpt["model"]
    model.load_state_dict(ckpt)
    model.eval()

    # Replace nn.SiLU with export-friendly SiLU for ONNX compatibility
    model = replace_module(model, nn.SiLU, SiLU)
    model.head.decode_in_inference = False

    # Export to ONNX
    dummy_input = torch.randn(1, 3, input_size, input_size)
    print(f"  Exporting ONNX (input: 1x3x{input_size}x{input_size}) ...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["images"],
        output_names=["output"],
        opset_version=18,
    )
    print(f"  ONNX exported: {onnx_path}")

    # Simplify with onnxsim if available
    try:
        import onnx
        from onnxsim import simplify
        onnx_model = onnx.load(onnx_path)
        original_ir = onnx_model.ir_version
        if onnx_model.ir_version > 4:
            onnx_model.ir_version = 4
        model_simp, check = simplify(onnx_model)
        if check:
            model_simp.ir_version = original_ir
            onnx.save(model_simp, onnx_path)
            print("  ONNX simplified with onnxsim")
        else:
            print("  (onnxsim check failed -- keeping unsimplified model)")
    except ImportError:
        print("  (onnxsim not installed -- skipping simplification)")
    except Exception as e:
        print(f"  (onnxsim failed: {e} -- skipping simplification)")

    # Merge external data into a single .onnx file if needed
    try:
        import onnx as _onnx
        _m = _onnx.load(onnx_path, load_external_data=True)
        _onnx.save_model(_m, onnx_path, save_as_external_data=False)
        ext_data = onnx_path + ".data"
        if os.path.exists(ext_data):
            os.remove(ext_data)
            print("  Merged external data into single .onnx file")
    except Exception:
        pass

    size_mb = os.path.getsize(onnx_path) / 1024 / 1024
    print(f"[OK] ONNX FP32 saved: {onnx_path} ({size_mb:.2f} MB)")


# --------------------------------------------------------------------------
# Preprocessing for TFLite (NHWC layout)
# --------------------------------------------------------------------------
def preprocess_image_nhwc(image_path, input_size: int = INPUT_SIZE):
    """Load and letterbox-preprocess a single image for TFLite (NHWC).

    Returns np.ndarray shape (1, H, W, 3) float32 0-255, or None if unreadable.
    """
    import cv2
    import numpy as np

    img = image_path if isinstance(image_path, np.ndarray) else cv2.imread(image_path)
    if img is None:
        return None

    ih, iw = img.shape[:2]
    scale = min(input_size / iw, input_size / ih)
    new_w, new_h = int(iw * scale), int(ih * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    padded = np.full((input_size, input_size, 3), PAD_VALUE, dtype=np.uint8)
    pad_w = (input_size - new_w) // 2
    pad_h = (input_size - new_h) // 2
    padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized

    blob = padded.astype(np.float32)[np.newaxis, ...]  # (1, H, W, 3) NHWC
    return blob


# --------------------------------------------------------------------------
# Convert ONNX -> TFLite FP32
# --------------------------------------------------------------------------
def convert_tflite_fp32(input_size: int = INPUT_SIZE,
                        force: bool = False):
    """Convert the ONNX FP32 model to TFLite FP32 using onnx2tf."""
    onnx_path, _, tflite_fp32, _ = _model_paths(input_size)

    if os.path.isfile(tflite_fp32) and not force:
        size_mb = os.path.getsize(tflite_fp32) / 1024 / 1024
        print(f"  [SKIP] TFLite FP32 already exists: {tflite_fp32} ({size_mb:.1f} MB)")
        return

    if not os.path.isfile(onnx_path):
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    import numpy as np
    import onnx2tf

    # onnx2tf internally needs a small test array for verification
    _test_npy = "calibration_image_sample_data_20x128x128x3_float32.npy"
    if not os.path.isfile(_test_npy):
        np.save(_test_npy, np.random.RandomState(0).rand(20, 128, 128, 3).astype(np.float32))

    saved_model_dir = os.path.join(OUTPUT_DIR, "saved_model_fp32")

    print(f"  Converting {onnx_path} -> TFLite FP32 ...")
    onnx2tf.convert(
        input_onnx_file_path=onnx_path,
        output_folder_path=saved_model_dir,
        copy_onnx_input_output_names_to_tflite=True,
        non_verbose=True,
    )

    # Find the generated .tflite file
    tflite_candidates = []
    for root, _, files in os.walk(saved_model_dir):
        for f in files:
            if f.endswith(".tflite") and "float32" in f.lower():
                tflite_candidates.append(os.path.join(root, f))
    if not tflite_candidates:
        for root, _, files in os.walk(saved_model_dir):
            for f in files:
                if f.endswith(".tflite"):
                    tflite_candidates.append(os.path.join(root, f))

    if not tflite_candidates:
        raise FileNotFoundError(
            f"No .tflite file found in {saved_model_dir}. "
            "onnx2tf conversion may have failed."
        )

    shutil.copy2(tflite_candidates[0], tflite_fp32)
    shutil.rmtree(saved_model_dir, ignore_errors=True)

    size_mb = os.path.getsize(tflite_fp32) / 1024 / 1024
    print(f"[OK] TFLite FP32 saved: {tflite_fp32} ({size_mb:.2f} MB)")


# --------------------------------------------------------------------------
# Convert ONNX -> TFLite INT8 (fully quantized)
# --------------------------------------------------------------------------
def convert_tflite_int8(input_size: int = INPUT_SIZE,
                        calib_dir: str = CALIB_DIR,
                        calib_num: int = DEFAULT_CALIB_NUM,
                        force: bool = False):
    """Convert ONNX FP32 to a fully quantized INT8 TFLite model."""
    onnx_path, _, _, tflite_int8 = _model_paths(input_size)

    if os.path.isfile(tflite_int8) and not force:
        if calib_dir:
            print("  [INFO] rebuilding INT8 with real calibration data")
        else:
            size_mb = os.path.getsize(tflite_int8) / 1024 / 1024
            print(f"  [SKIP] TFLite INT8 already exists: {tflite_int8} ({size_mb:.1f} MB)")
            return

    if not os.path.isfile(onnx_path):
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    import numpy as np
    import tensorflow as tf
    import onnx2tf

    _test_npy = "calibration_image_sample_data_20x128x128x3_float32.npy"
    if not os.path.isfile(_test_npy):
        np.save(_test_npy, np.random.RandomState(0).rand(20, 128, 128, 3).astype(np.float32))

    # Calibration images (user-provided, or synthetic if calib_dir is None)
    if calib_dir is None:
        # 4:3 random BGR images so the letterbox adds the usual 114 padding.
        rng = np.random.default_rng(0)
        calib_paths = [rng.integers(0, 256, (input_size * 3 // 4, input_size, 3), dtype=np.uint8)
                       for _ in range(calib_num)]
        print(f"  Using {len(calib_paths)} synthetic calibration images")
    else:
        calib_paths = list_images(calib_dir, need=calib_num)
        if len(calib_paths) < 10:
            raise FileNotFoundError(
                f"Not enough calibration images in {calib_dir} "
                f"(found {len(calib_paths)}, need at least 10)."
            )
        calib_paths = calib_paths[:calib_num]
        print(f"  Using {len(calib_paths)} calibration images from {calib_dir}")

    # Convert ONNX -> SavedModel
    saved_model_dir = os.path.join(OUTPUT_DIR, "saved_model_int8")

    print(f"  Converting {onnx_path} -> SavedModel ...")
    onnx2tf.convert(
        input_onnx_file_path=onnx_path,
        output_folder_path=saved_model_dir,
        copy_onnx_input_output_names_to_tflite=True,
        non_verbose=True,
    )

    # Determine input layout from SavedModel
    loaded = tf.saved_model.load(saved_model_dir)
    concrete_func = loaded.signatures["serving_default"]
    input_spec = list(concrete_func.structured_input_signature[1].values())[0]
    input_shape = input_spec.shape
    is_nhwc = (len(input_shape) == 4 and input_shape[-1] == 3)

    print(f"  SavedModel input shape: {input_shape}")

    def representative_dataset():
        items = calib_paths
        if _HAS_TQDM:
            items = tqdm(items, desc="  calibrating", unit="img")
        for path in items:
            blob = preprocess_image_nhwc(path, input_size)
            if blob is None:
                continue
            if not is_nhwc:
                blob = blob.transpose(0, 3, 1, 2)
            yield [blob.astype(np.float32)]

    # TFLite INT8 conversion
    print("  Running TFLite INT8 quantization ...")
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()

    with open(tflite_int8, "wb") as f:
        f.write(tflite_model)

    shutil.rmtree(saved_model_dir, ignore_errors=True)

    size_mb = os.path.getsize(tflite_int8) / 1024 / 1024
    print(f"[OK] TFLite INT8 saved: {tflite_int8} ({size_mb:.2f} MB)")


# --------------------------------------------------------------------------
# Verify TFLite models
# --------------------------------------------------------------------------
def verify_tflite(path: str, tag: str):
    """Load a TFLite model and print its IO details."""
    import numpy as np
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    print(f"  [{tag}] input  -> shape={list(inp['shape'])}, "
          f"dtype={inp['dtype'].__name__}")
    print(f"  [{tag}] output -> shape={list(out['shape'])}, "
          f"dtype={out['dtype'].__name__}")

    if inp["dtype"] != np.float32:
        s, z = inp["quantization"]
        print(f"  [{tag}] input  quant: scale={s:.6f}, zero_point={z}")
    if out["dtype"] != np.float32:
        s, z = out["quantization"]
        print(f"  [{tag}] output quant: scale={s:.6f}, zero_point={z}")


# --------------------------------------------------------------------------
# Main entry-point
# --------------------------------------------------------------------------
def main(mode: str = "both",
         input_size: int = INPUT_SIZE,
         calib_dir: str = CALIB_DIR,
         calib_num: int = DEFAULT_CALIB_NUM,
         force: bool = False,
         skip_convert: bool = False):
    
    mode = mode.lower()
    if mode == "all":  # Alias 'all' to 'both'
        mode = "both"

    if mode in ("int8", "both") and not calib_dir:
        print(SYNTHETIC_CALIB_WARNING)
        calib_dir = None
    elif mode in ("int8", "both") and not os.path.isdir(calib_dir):
        sys.exit(f"[ERROR] Calibration image folder not found: --calib-dir {calib_dir}")
    elif mode in ("int8", "both") and len(list_images(calib_dir, need=10)) < 10:
        sys.exit(f"[ERROR] Need at least 10 calibration images in --calib-dir {calib_dir}")
    
    onnx_path, int8_path, tflite_fp32, tflite_int8 = _model_paths(input_size)

    # ── Step 1: Download checkpoint (needed for all modes except skip_convert) ──
    print("\n" + "=" * 60)
    print("  Step 1: Download YOLOX-Tiny Checkpoint")
    print("=" * 60)
    download_checkpoint()
    
    if skip_convert:
        print("\n[SKIP] Conversion (--skip-convert).")
        return

    # ── Step 2: Export ONNX FP32 (intermediate, not in final output) ──
    print("\n" + "=" * 60)
    print("  Step 2: PyTorch .pth → ONNX FP32 (intermediate)")
    print("=" * 60)
    export_onnx(input_size)

    # ── Step 3: Convert to TFLite based on mode ──
    # Mode: fp32 - TFLite FP32 only
    if mode == "fp32":
        print("\n" + "=" * 60)
        print("  Step 3: ONNX FP32 → TFLite FP32")
        print("=" * 60)
        convert_tflite_fp32(input_size, force)
        
        print("\n" + "=" * 60)
        print("  TFLite Verification")
        print("=" * 60)
        if os.path.isfile(tflite_fp32):
            verify_tflite(tflite_fp32, "FP32")
    
    # Mode: int8 or both - TFLite FP32 + INT8
    elif mode in ("int8", "both"):
        print("\n" + "=" * 60)
        print("  Step 3a: ONNX FP32 → TFLite FP32")
        print("=" * 60)
        convert_tflite_fp32(input_size, force)
        
        print("\n" + "=" * 60)
        print("  Step 3b: ONNX FP32 → TFLite INT8")
        print("=" * 60)
        convert_tflite_int8(input_size, calib_dir, calib_num, force)
        
        print("\n" + "=" * 60)
        print("  TFLite Verification")
        print("=" * 60)
        if os.path.isfile(tflite_fp32):
            verify_tflite(tflite_fp32, "FP32")
        if os.path.isfile(tflite_int8):
            verify_tflite(tflite_int8, "INT8")

    # Summary
    print("\n" + "=" * 60)
    print(f"  All done!  YOLOX-Tiny TFLite Model Files ({input_size}x{input_size}):")
    print("=" * 60)
    for label, path in [
        ("PTH  (PyTorch)", PTH_PATH),
        ("TFLite (FP32) ", tflite_fp32),
        ("TFLite (INT8) ", tflite_int8),
    ]:
        if os.path.exists(path):
            sz = os.path.getsize(path) / 1024 / 1024
            print(f"  {label} : {path}  ({sz:.2f} MB)")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLOX-Tiny -- Download .pth, export ONNX FP32, quantize INT8, convert TFLite."
    )
    parser.add_argument(
        "--mode",
        type=str.lower,
        choices=["fp32", "int8", "both", "all"],
        default="both",
        help=(
            "TFLite output mode: "
            "'fp32' = TFLite FP32 only (smallest model); "
            "'int8' = TFLite FP32 + INT8 (quantized); "
            "'both'/'all' = int8 mode (default). "
            "All produce ONLY TFLite models in model/ directory."
        ),
    )
    parser.add_argument(
        "--skip-convert",
        action="store_true",
        help="Download .pth checkpoint only; skip ONNX export and TFLite conversion.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-convert even if output TFLite files already exist.",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=INPUT_SIZE,
        help=f"Input square size for ONNX/TFLite export (default: {INPUT_SIZE}). "
             f"Non-default sizes add a suffix, e.g. yolox_tiny_224.onnx.",
    )
    parser.add_argument(
        "--calib-dir",
        type=str,
        default=CALIB_DIR,
        help="Path to a local folder of calibration images (e.g. COCO val2017) "
             "for INT8. If omitted, INT8 is calibrated on random synthetic data "
             "(lower accuracy).",
    )
    parser.add_argument(
        "--calib-num",
        type=int,
        default=DEFAULT_CALIB_NUM,
        help=f"Number of calibration images for INT8 quantization (default: {DEFAULT_CALIB_NUM}).",
    )
    args = parser.parse_args()
    try:
        main(args.mode, args.input_size, args.calib_dir, args.calib_num,
             force=args.force, skip_convert=args.skip_convert)
    finally:
        # onnx2tf sample stub must not stay in the repo tree.
        if os.path.isfile("calibration_image_sample_data_20x128x128x3_float32.npy"):
            os.remove("calibration_image_sample_data_20x128x128x3_float32.npy")
