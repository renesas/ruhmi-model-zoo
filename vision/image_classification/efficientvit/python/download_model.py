#!/usr/bin/env python3
# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause
"""Build EfficientViT FP32 + full-INT8 TFLite with a 1x1 Conv2D classifier head.

Classifier head surgery
-----------------------
The final classifier is swapped from a ``Linear`` to a mathematically identical
1x1 ``Conv2d`` before export. A plain ``Linear`` exports as a ``FULLY_CONNECTED``
with per-channel int8 weights, which the MCU int8 fully-connected kernel cannot
consume (it needs a single per-tensor weight scale). A 1x1 ``Conv2d`` keeps
per-channel weights - supported by the conv kernel - so the head runs on-device
with identical math.

Pipeline:
  1. Load the selected variant (default M0) with pretrained ImageNet-1k
     weights (fuse=True folds BatchNorm into the preceding Conv2d / Linear).
  2. Swap the fused Linear head for an equivalent 1x1 Conv2d.
  3. torch.onnx.export at opset 17.
  4. onnx2tf -> TensorFlow SavedModel (NHWC).
  5. TFLiteConverter.from_saved_model -> FP32 TFLite.
  6. TFLiteConverter with Optimize.DEFAULT + TFLITE_BUILTINS_INT8 +
     representative_dataset over ImageNet val -> strict full-INT8 TFLite
     (int8 I/O, zero fp32 sub-graphs). Without --calib-dir (and no local
     Datasets/ILSVRC2012_img_val), random synthetic data is used instead
     (noticeably lower accuracy).

Usage:
    python download_model.py
    python download_model.py --mode fp32
    python download_model.py --variant m2 --mode int8 --calib-num 200
    python download_model.py --calib-dir /path/to/ILSVRC2012_img_val
"""

import argparse
import itertools
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False

# Suppress TensorFlow and oneDNN info/warning logs before importing tf
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"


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


def _progress(iterable, **kwargs):
    """Wrap iterable with a tqdm progress bar if tqdm is available, else return as-is."""
    if _HAS_TQDM:
        return tqdm(iterable, **kwargs)
    return iterable


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
CACHE_DIR = MODEL_DIR / "cache"  # inside model/, which is git-ignored (~90 MB)

# ONNX / SavedModel cache names carry a `_convhead` suffix (1x1 Conv2d classifier head).
VARIANT_SPECS = {
    "m0": {"factory": "EfficientViT_M0", "checkpoint": "efficientvit_m0", "fp32": "efficientvit_m0_224x224_fp32.tflite", "int8": "efficientvit_m0_224x224_int8.tflite", "onnx": "efficientvit_m0_convhead.onnx", "saved_model": "saved_model_m0_convhead"},
    "m1": {"factory": "EfficientViT_M1", "checkpoint": "efficientvit_m1", "fp32": "efficientvit_m1_224x224_fp32.tflite", "int8": "efficientvit_m1_224x224_int8.tflite", "onnx": "efficientvit_m1_convhead.onnx", "saved_model": "saved_model_m1_convhead"},
    "m2": {"factory": "EfficientViT_M2", "checkpoint": "efficientvit_m2", "fp32": "efficientvit_m2_224x224_fp32.tflite", "int8": "efficientvit_m2_224x224_int8.tflite", "onnx": "efficientvit_m2_convhead.onnx", "saved_model": "saved_model_m2_convhead"},
    "m3": {"factory": "EfficientViT_M3", "checkpoint": "efficientvit_m3", "fp32": "efficientvit_m3_224x224_fp32.tflite", "int8": "efficientvit_m3_224x224_int8.tflite", "onnx": "efficientvit_m3_convhead.onnx", "saved_model": "saved_model_m3_convhead"},
    "m4": {"factory": "EfficientViT_M4", "checkpoint": "efficientvit_m4", "fp32": "efficientvit_m4_224x224_fp32.tflite", "int8": "efficientvit_m4_224x224_int8.tflite", "onnx": "efficientvit_m4_convhead.onnx", "saved_model": "saved_model_m4_convhead"},
    "m5": {"factory": "EfficientViT_M5", "checkpoint": "efficientvit_m5", "fp32": "efficientvit_m5_224x224_fp32.tflite", "int8": "efficientvit_m5_224x224_int8.tflite", "onnx": "efficientvit_m5_convhead.onnx", "saved_model": "saved_model_m5_convhead"},
}


def resolve_variant(variant: Optional[str] = "m0") -> str:
    """Canonicalize a user-provided EfficientViT variant name."""
    if variant is None:
        return "m0"
    key = str(variant).strip().lower().replace("efficientvit-", "").replace("efficientvit_", "")
    if key.startswith("m") and key[1:].isdigit():
        key = f"m{key[1:]}"
    if key not in VARIANT_SPECS:
        raise ValueError(f"Unsupported EfficientViT variant: {variant!r}. Choose from {sorted(VARIANT_SPECS)}")
    return key


def set_variant_paths(variant: Optional[str] = "m0"):
    """Apply a variant-specific model/cache filename set to module globals."""
    variant_key = resolve_variant(variant)
    spec = VARIANT_SPECS[variant_key]
    globals()["MODEL_VARIANT"] = variant_key
    globals()["FP32_MODEL"] = MODEL_DIR / spec["fp32"]
    globals()["INT8_MODEL"] = MODEL_DIR / spec["int8"]
    globals()["ONNX_PATH"] = CACHE_DIR / spec["onnx"]
    globals()["SAVED_MODEL_DIR"] = CACHE_DIR / spec["saved_model"]
    return spec


IMG_SIZE = 224
RESIZE_SIZE = int(IMG_SIZE / 0.875)  # 256, timm default for 224 eval
CALIB_SEED = 0

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

VAL_DIR_LOCAL = BASE_DIR / "Datasets" / "ILSVRC2012_img_val"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

SYNTHETIC_CALIB_WARNING = (
    "[WARNING] No calibration dataset given (--calib-dir). Calibrating INT8 on random synthetic data.\n"
    "          The INT8 model will run, but its accuracy will be noticeably lower than with real data.\n"
    "          Use it for flow testing and latency/memory measurement only; for deployment pass\n"
    "          --calib-dir /path/to/ILSVRC2012_img_val."
)


# ──────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────────────────────────────────────
def _load_and_preprocess(path):
    """Resize (256, bicubic) + centre-crop 224 + ImageNet mean/std.

    ``path`` may also be a PIL image (synthetic calibration).
    Returns NHWC (1, 224, 224, 3) float32.
    """
    from PIL import Image

    img = path if isinstance(path, Image.Image) else Image.open(path)
    img = img.convert("RGB")
    img = img.resize((RESIZE_SIZE, RESIZE_SIZE), Image.BICUBIC)
    left = (RESIZE_SIZE - IMG_SIZE) // 2
    top = (RESIZE_SIZE - IMG_SIZE) // 2
    img = img.crop((left, top, left + IMG_SIZE, top + IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr[None, ...].astype(np.float32)


def _resolve_val_dir(user_arg: Optional[str]) -> Optional[Path]:
    """Resolve the ImageNet val directory: CLI arg > local Datasets/ link > None (synthetic)."""
    if user_arg:
        p = Path(user_arg).expanduser().resolve()
        if p.is_dir():
            return p
        raise SystemExit(f"[err] --calib-dir does not exist: {p}")
    if VAL_DIR_LOCAL.exists():
        return VAL_DIR_LOCAL.resolve()
    return None


def ensure_dataset(val_dir: Optional[str] = None) -> str:
    """Return a validated ImageNet val directory path (string form)."""
    resolved = _resolve_val_dir(val_dir)
    print(f"[OK]   ImageNet val directory: {resolved}")
    return str(resolved)


def _list_val_images(val_dir: Path):
    """Return sorted image paths under val_dir (flat or synset-subfolder layout)."""
    paths = sorted(p for p in val_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise SystemExit(f"[err] No images found in --calib-dir: {val_dir}")
    return paths


# ──────────────────────────────────────────────────────────────────────────────
# Conv-head wrapper: replace the fused Linear classifier with an equivalent
# 1x1 Conv2d so the exported graph carries a CONV_2D (per-channel weights OK)
# instead of a per-channel FULLY_CONNECTED.
# ──────────────────────────────────────────────────────────────────────────────
def _make_conv_head_model(base):
    """Wrap a fused EfficientViT, swapping its Linear head for a 1x1 Conv2d.

    The returned module reuses ``base``'s backbone verbatim and only replaces
    the final ``pool -> flatten -> Linear`` with ``pool -> Conv2d -> flatten``.
    Weights are copied exactly, so the logits are identical to the stock head.
    """
    import torch

    if getattr(base, "distillation", False):
        raise NotImplementedError(
            "conv-head export assumes a non-distillation EfficientViT head"
        )

    lin = base.head  # fused torch.nn.Linear(in_features, num_classes)
    if not isinstance(lin, torch.nn.Linear):
        raise TypeError(
            f"expected a fused torch.nn.Linear head, got {type(lin).__name__}; "
            "build the model with fuse=True"
        )

    conv = torch.nn.Conv2d(lin.in_features, lin.out_features, kernel_size=1, bias=True)
    with torch.no_grad():
        conv.weight.copy_(lin.weight.view(lin.out_features, lin.in_features, 1, 1))
        conv.bias.copy_(lin.bias)

    class _ConvHeadEfficientViT(torch.nn.Module):
        def __init__(self, backbone, conv_head):
            super().__init__()
            self.base = backbone
            self.conv_head = conv_head

        def forward(self, x):
            b = self.base
            x = b.patch_embed(x)
            x = b.blocks1(x)
            x = b.blocks2(x)
            x = b.blocks3(x)
            x = torch.nn.functional.adaptive_avg_pool2d(x, 1)  # (B, C, 1, 1)
            x = self.conv_head(x)                              # (B, num_classes, 1, 1)
            x = x.flatten(1)                                   # (B, num_classes)
            return x

    model = _ConvHeadEfficientViT(base, conv)
    model.eval()
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Step 1: torch model with fused BatchNorm + 1x1 Conv2d classifier head
# ──────────────────────────────────────────────────────────────────────────────
def _build_fused_model():
    """Load the selected EfficientViT variant (BN folded) and swap the Linear
    classifier head for an equivalent 1x1 Conv2d."""
    sys.path.insert(0, str(BASE_DIR))
    from utils import build as model_build  # noqa: E402

    variant_name = resolve_variant(getattr(sys.modules[__name__], "MODEL_VARIANT", "m0"))
    factory_name = VARIANT_SPECS[variant_name]["factory"]
    factory = getattr(model_build, factory_name)

    print(f"[step] Building EfficientViT-{variant_name.upper()} with pretrained ImageNet-1k weights (fuse=True)")
    with Spinner("Loading pretrained checkpoint"):
        base = factory(pretrained=VARIANT_SPECS[variant_name]["checkpoint"], fuse=True)
    base.eval()

    print("[step] Replacing Linear classifier head with equivalent 1x1 Conv2d")
    model = _make_conv_head_model(base)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[OK]   conv-head model loaded, {n_params/1e6:.3f} M parameters")
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Step 2: ONNX export
# ──────────────────────────────────────────────────────────────────────────────
def _export_onnx(force: bool = False) -> Path:
    """Export the torch model to ONNX opset 17."""
    if ONNX_PATH.exists() and not force:
        size_mb = ONNX_PATH.stat().st_size / (1024 * 1024)
        print(f"[OK]   ONNX cache hit: {ONNX_PATH} ({size_mb:.2f} MB)")
        return ONNX_PATH

    import torch  # noqa: E402

    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    model = _build_fused_model()

    print(f"[step] torch -> ONNX opset 17: {ONNX_PATH.name}")
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with Spinner("Running torch.onnx.export"):
        with torch.no_grad():
            torch.onnx.export(
                model, dummy, str(ONNX_PATH),
                input_names=["input"], output_names=["logits"],
                opset_version=17, do_constant_folding=True, dynamo=False,
            )
    size_mb = ONNX_PATH.stat().st_size / (1024 * 1024)
    print(f"[OK]   Wrote {ONNX_PATH} ({size_mb:.2f} MB)")
    return ONNX_PATH


# ──────────────────────────────────────────────────────────────────────────────
# Step 3: onnx2tf -> SavedModel
# ──────────────────────────────────────────────────────────────────────────────
def _onnx_to_saved_model(force: bool = False) -> Path:
    """Convert the ONNX file to a TF SavedModel via onnx2tf."""
    if SAVED_MODEL_DIR.exists() and not force:
        print(f"[OK]   SavedModel cache hit: {SAVED_MODEL_DIR}")
        return SAVED_MODEL_DIR

    print(f"[step] onnx2tf -> SavedModel: {SAVED_MODEL_DIR.name}/")

    # onnx2tf tries to download a pickled calibration .npy on first use.
    # Pre-create a dummy npy under the expected name in a temp working dir
    # (removed afterwards) so the download path never runs, and allow_pickle
    # for the fallback load (numpy 1.26+ defaults to allow_pickle=False).
    work_dir = tempfile.mkdtemp(prefix="onnx2tf_")
    np.save(
        os.path.join(work_dir, "calibration_image_sample_data_20x128x128x3_float32.npy"),
        np.random.RandomState(0).rand(20, 128, 128, 3).astype(np.float32),
    )

    _orig_load = np.load
    np.load = lambda *a, **kw: _orig_load(*a, **{**kw, "allow_pickle": True})
    try:
        import onnx2tf
        cwd = os.getcwd()
        os.chdir(work_dir)
        try:
            with Spinner("Running onnx2tf.convert"):
                onnx2tf.convert(
                    input_onnx_file_path=str(ONNX_PATH),
                    output_folder_path=str(SAVED_MODEL_DIR),
                    output_signaturedefs=True,
                    non_verbose=True,
                    copy_onnx_input_output_names_to_tflite=True,
                )
        finally:
            os.chdir(cwd)
    finally:
        np.load = _orig_load
        shutil.rmtree(work_dir, ignore_errors=True)

    print(f"[OK]   SavedModel at {SAVED_MODEL_DIR}")
    return SAVED_MODEL_DIR


# ──────────────────────────────────────────────────────────────────────────────
# Step 4: FP32 TFLite
# ──────────────────────────────────────────────────────────────────────────────
def build_fp32(force: bool = False) -> Path:
    """Build the FP32 TFLite artefact, going through ONNX + SavedModel first."""
    if FP32_MODEL.exists() and not force:
        size_mb = FP32_MODEL.stat().st_size / (1024 * 1024)
        print(f"[OK]   FP32 TFLite already exists: {FP32_MODEL} ({size_mb:.2f} MB)")
        return FP32_MODEL

    import tensorflow as tf  # noqa: E402

    _export_onnx(force=force)
    _onnx_to_saved_model(force=force)

    print("[step] SavedModel -> FP32 TFLite")
    with Spinner("Running TFLiteConverter (FP32)"):
        conv = tf.lite.TFLiteConverter.from_saved_model(str(SAVED_MODEL_DIR))
        fp32_bytes = conv.convert()

    FP32_MODEL.parent.mkdir(parents=True, exist_ok=True)
    FP32_MODEL.write_bytes(fp32_bytes)
    size_mb = FP32_MODEL.stat().st_size / (1024 * 1024)
    print(f"[OK]   Wrote {FP32_MODEL} ({size_mb:.2f} MB)")
    return FP32_MODEL


# ──────────────────────────────────────────────────────────────────────────────
# Step 5: strict full-INT8 TFLite (calibrated on ImageNet val)
# ──────────────────────────────────────────────────────────────────────────────
def build_int8(val_dir: Path, num_calib: int, force: bool = False) -> Path:
    """Quantize the SavedModel to strict full-INT8 (int8 I/O), calibrated on
    ``num_calib`` deterministic ImageNet val samples.

    Uses ``TFLiteConverter`` with ``TFLITE_BUILTINS_INT8`` and int8 I/O; this
    path errors if any op cannot be quantised, so a successful conversion
    guarantees zero fp32 sub-graphs.
    """
    if INT8_MODEL.exists() and not force:
        size_mb = INT8_MODEL.stat().st_size / (1024 * 1024)
        print(f"[OK]   INT8 TFLite already exists: {INT8_MODEL} ({size_mb:.2f} MB)")
        return INT8_MODEL

    import tensorflow as tf  # noqa: E402
    from PIL import Image

    # Make sure SavedModel exists (build FP32 as a side-effect if needed).
    if not SAVED_MODEL_DIR.exists():
        _export_onnx(force=False)
        _onnx_to_saved_model(force=False)

    paths = _list_val_images(val_dir) if val_dir is not None else None
    rng = np.random.default_rng(CALIB_SEED)
    if paths is None:
        paths = [Image.fromarray(rng.integers(0, 256, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8))
                 for _ in range(num_calib)]
        print(f"[step] Generating {len(paths)} synthetic calibration images")
    idx = rng.choice(len(paths), size=min(num_calib, len(paths)), replace=False)
    if val_dir is not None:
        print(f"[step] Loading {len(idx)} ImageNet calibration images from {val_dir}")
    calib = np.concatenate(
        [_load_and_preprocess(paths[i]) for i in _progress(idx, desc="  calibrating", unit="img")],
        axis=0,
    )
    print(f"[OK]   Calibration tensor: {calib.shape} {calib.dtype}")

    def representative_dataset():
        for i in range(calib.shape[0]):
            yield [calib[i : i + 1]]

    print(f"[step] SavedModel -> strict full-INT8 TFLite ({calib.shape[0]} samples)")
    with Spinner("Running TFLiteConverter (INT8)"):
        conv = tf.lite.TFLiteConverter.from_saved_model(str(SAVED_MODEL_DIR))
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.representative_dataset = representative_dataset
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        int8_bytes = conv.convert()

    INT8_MODEL.parent.mkdir(parents=True, exist_ok=True)
    INT8_MODEL.write_bytes(int8_bytes)
    size_mb = INT8_MODEL.stat().st_size / (1024 * 1024)
    print(f"[OK]   Wrote {INT8_MODEL} ({size_mb:.2f} MB)")
    return INT8_MODEL


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        type=str,
        default="m0",
        help="EfficientViT variant to build: m0, m1, m2, m3, m4, or m5.",
    )
    parser.add_argument(
        "--mode",
        type=str.lower,
        choices=["fp32", "int8", "all"],
        default="all",
        help="fp32=build FP32 only, int8=build FP32+INT8, all=same as int8",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Rebuild ONNX/SavedModel/tflite artefacts even if cached copies exist.",
    )
    parser.add_argument(
        "--calib-num",
        type=int,
        default=1000,
        help="Number of ImageNet val images used for INT8 calibration (default: 1000).",
    )
    parser.add_argument(
        "--calib-dir",
        type=str,
        default=None,
        help="Local ImageNet val images directory for INT8 calibration; not downloaded "
             "(default: ./Datasets/ILSVRC2012_img_val; if absent, random synthetic "
             "data is used with lower accuracy).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_variant_paths(args.variant)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[cfg]  variant        : {MODEL_VARIANT}")
    print(f"[cfg]  head           : 1x1 Conv2d (CMSIS-NN friendly)")
    print(f"[cfg]  base dir       : {BASE_DIR}")
    print(f"[cfg]  model dir      : {MODEL_DIR}")
    print(f"[cfg]  cache dir      : {CACHE_DIR}")
    print(f"[cfg]  fp32 target    : {FP32_MODEL.name}")
    print(f"[cfg]  int8 target    : {INT8_MODEL.name}")

    # Validate --calib-dir before any build so a bad path never falls back to synthetic data.
    val_dir = None
    if args.mode in {"int8", "all"}:
        val_dir = _resolve_val_dir(args.calib_dir)
        if val_dir is not None:
            _list_val_images(val_dir)

    build_fp32(force=args.force_download)

    if args.mode in {"int8", "all"}:
        if val_dir is None:
            print(SYNTHETIC_CALIB_WARNING)
        print(f"[cfg]  calib dir      : {val_dir or 'synthetic'}")
        print(f"[cfg]  calib samples  : {args.calib_num}")
        rebuild_int8 = args.force_download
        if args.calib_dir and INT8_MODEL.exists() and not rebuild_int8:
            print("[INFO] rebuilding INT8 with real calibration data")
            rebuild_int8 = True
        build_int8(val_dir, args.calib_num, force=rebuild_int8)

    print("[DONE] Download Completed")
    print(f"  FP32: {FP32_MODEL}")
    if args.mode in {"int8", "all"}:
        print(f"  INT8: {INT8_MODEL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
