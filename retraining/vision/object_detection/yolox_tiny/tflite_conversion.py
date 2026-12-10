#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause
"""Convert a retrained YOLOX-Tiny .pt into ONNX + TFLite (FP32/INT8).

Pipeline:
  1. Load the retrained .pt with LibreYOLO (the same LibreYOLO YOLOX-Tiny
     model used by train.py) and check its class count against config.yaml.
  2. Wrap the model so the ONNX graph emits one raw ``(1, N, 5 + nc)`` tensor
     (box regression, sigmoid objectness, sigmoid class scores; no grid decode).
  3. Export ONNX FP32   (torch.onnx.export + onnxsim + external-data merge).
  4. Convert ONNX FP32 -> TFLite FP32   (onnx2tf).
  5. Convert ONNX FP32 -> TFLite INT8   (onnx2tf -> SavedModel -> TFLite
     converter with a representative dataset drawn from the config's val split).
  6. Print IO shape / dtype / quantization for both TFLite outputs, with the
     model_metadata.h

Values taken from config.yaml (next to this script, or via --data):
    training:
        image_size     -> model input size (ONNX export + calib preprocessing)
    nc                 -> number of classes (YOLOX head)
    val                -> calibration image directory (falls back to 'train')

Usage:
  python tflite_conversion.py --weights <path> --data config.yaml
  python tflite_conversion.py --weights <path> --data config.yaml --mode fp32
  python tflite_conversion.py --weights <path> --data config.yaml --mode int8 --calib-num 200
  python tflite_conversion.py --weights <path> --data config.yaml --force   # re-convert from scratch
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import sys
from pathlib import Path
from typing import List, Optional

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False

# ---------------------------------------------------------------------------
# Paths / defaults
# ---------------------------------------------------------------------------
_ORIG_CWD = Path.cwd().resolve()
_HERE = Path(__file__).resolve().parent
_CONFIG_YAML = _HERE / "config.yaml"
_OUTPUT_DIR = _HERE / "model"

MODEL_SIZE = "t"  # train.py only trains YOLOX-tiny
DEFAULT_INPUT_SIZE = 224
DEFAULT_CALIB_NUM = 100
PAD_VALUE = 114
_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
_TEST_NPY_NAME = "calibration_image_sample_data_20x128x128x3_float32.npy"


@contextlib.contextmanager
def _chdir(target: Path):
    """Temporarily chdir into *target*; onnx2tf reads its placeholder from CWD."""
    prev = Path.cwd()
    os.chdir(str(target))
    try:
        yield
    finally:
        os.chdir(str(prev))


def _ensure_test_npy(cwd: Path) -> None:
    """Pre-seed onnx2tf's internal test .npy in *cwd* (overwrite if unreadable)."""
    import numpy as np
    target = cwd / _TEST_NPY_NAME
    if target.is_file():
        try:
            np.load(str(target))
            return
        except Exception:
            try:
                target.unlink()
            except OSError:
                pass
    np.save(
        str(target),
        np.random.RandomState(0).rand(20, 128, 128, 3).astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
def _load_config(config_path: Path) -> dict:
    """Parse the training config.yaml into a mapping."""
    if not config_path.is_file():
        sys.exit(f"[error] Config not found: {config_path}")
    import yaml

    with config_path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict):
        sys.exit(f"[error] {config_path} must contain a YAML mapping.")
    return cfg


def _resolve_calib_dir(cfg: dict, config_path: Path) -> Optional[Path]:
    """Calibration dir from the 'val' split (falls back to 'train')."""
    split_rel = cfg.get("val") or cfg.get("train")
    if not split_rel:
        return None
    root = (config_path.parent / str(cfg.get("path", "."))).resolve()
    return root / str(split_rel)


def _checkpoint_imgsz(checkpoint: Path) -> Optional[int]:
    """Training input size LibreYOLO stored in the checkpoint ('imgsz'), if any."""
    import torch

    ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    imgsz = ckpt.get("imgsz") if isinstance(ckpt, dict) else None
    if isinstance(imgsz, (list, tuple)):
        imgsz = imgsz[0] if imgsz else None
    return int(imgsz) if imgsz else None


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------
def _list_images(folder: Path, need: int) -> List[Path]:
    """Return up to *need* image paths from *folder* (deterministic order)."""
    if folder is None or not folder.is_dir():
        return []
    out: List[Path] = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS:
            out.append(p)
            if len(out) >= need:
                break
    return out


def _model_paths(input_size: int, suffix: str) -> tuple[Path, Path, Path]:
    """Return (onnx_fp32, tflite_fp32, tflite_int8) paths under model/."""
    size_sfx = f"_{input_size}"
    stem = f"yolox_tiny_{suffix}{size_sfx}"
    return (
        _OUTPUT_DIR / f"{stem}.onnx",
        _OUTPUT_DIR / f"{stem}_FP32.tflite",
        _OUTPUT_DIR / f"{stem}_INT8.tflite",
    )


# ---------------------------------------------------------------------------
# Preprocessing (letterbox + gray pad, BGR 0-255; matches the board preprocessing.c)
# ---------------------------------------------------------------------------
def _preprocess_image_nhwc(image_path, input_size: int):
    """Letterbox with gray (114) padding, float32 0-255, NHWC."""
    import cv2
    import numpy as np

    img = cv2.imread(str(image_path))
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

    return padded.astype(np.float32)[np.newaxis, ...]  # (1, H, W, 3)


# ---------------------------------------------------------------------------
# Step 1: PyTorch .pt -> ONNX FP32
# ---------------------------------------------------------------------------
def _export_onnx(retrained_pt: Path, onnx_path: Path,
                 input_size: int, nc: int) -> None:
    print("\n" + "=" * 60)
    print(f"  Step 1: PyTorch .pt -> ONNX FP32  ({input_size}x{input_size})")
    print("=" * 60)

    import torch
    from torch import nn
    from libreyolo import LibreYOLO, LibreYOLOX

    print(f"  Loading retrained checkpoint with LibreYOLO: {retrained_pt}")
    wrapper = LibreYOLO(str(retrained_pt), size=MODEL_SIZE, device="cpu")
    if not isinstance(wrapper, LibreYOLOX) or wrapper.size != MODEL_SIZE:
        raise ValueError(
            f"{retrained_pt} is not a LibreYOLO YOLOX-{MODEL_SIZE} checkpoint "
            f"(got {type(wrapper).__name__}, size={getattr(wrapper, 'size', None)!r})."
        )
    if wrapper.nb_classes != nc:
        raise ValueError(
            f"Checkpoint has {wrapper.nb_classes} classes but config.yaml 'nc' is {nc}. "
            "Use the config.yaml the checkpoint was trained with."
        )
    print(f"  Loaded LibreYOLO YOLOX-{MODEL_SIZE} (nc={nc}).")

    class _ExportSiLU(nn.Module):
        """Explicit x * sigmoid(x) so onnx2tf sees plain Sigmoid/Mul ops."""

        @staticmethod
        def forward(x):
            return x * torch.sigmoid(x)

    class _RawOutputExport(nn.Module):
        """Flatten LibreYOLO's per-level head maps into one (B, N, 5 + nc) tensor."""

        def __init__(self, net: nn.Module) -> None:
            super().__init__()
            self.net = net

        def forward(self, x):
            outputs = self.net(x)  # list of (B, 5 + nc, H, W) per stride
            return torch.cat([o.flatten(start_dim=2) for o in outputs], dim=2).permute(0, 2, 1)

    net = wrapper.model.eval()
    for parent in list(net.modules()):
        for child_name, child in parent.named_children():
            if isinstance(child, nn.SiLU):
                setattr(parent, child_name, _ExportSiLU())
    # Raw head outputs (no grid decode) — the layout the board postprocessing.c decodes.
    net.head.export = False
    net.head.decode_in_inference = False
    model = _RawOutputExport(net).eval()

    dummy_input = torch.randn(1, 3, input_size, input_size)
    print(f"  Exporting ONNX (input: 1x3x{input_size}x{input_size}) ...")
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["images"],
        output_names=["output"],
        opset_version=18,
    )
    print(f"  ONNX exported: {onnx_path}")

    # onnxsim (optional).
    try:
        import onnx
        from onnxsim import simplify
        onnx_model = onnx.load(str(onnx_path))
        original_ir = onnx_model.ir_version
        if onnx_model.ir_version > 4:
            onnx_model.ir_version = 4
        model_simp, check = simplify(onnx_model)
        if check:
            model_simp.ir_version = original_ir
            onnx.save(model_simp, str(onnx_path))
            print("  ONNX simplified with onnxsim.")
        else:
            print("  (onnxsim check failed -- keeping unsimplified model)")
    except ImportError:
        print("  (onnxsim not installed -- skipping simplification)")
    except Exception as exc:
        print(f"  (onnxsim failed: {exc} -- skipping simplification)")

    # Merge external-data blob into a single .onnx.
    try:
        import onnx as _onnx
        _m = _onnx.load(str(onnx_path), load_external_data=True)
        _onnx.save_model(_m, str(onnx_path), save_as_external_data=False)
        ext_data = str(onnx_path) + ".data"
        if os.path.exists(ext_data):
            os.remove(ext_data)
            print("  Merged external data into single .onnx file.")
    except Exception:
        pass

    size_mb = onnx_path.stat().st_size / 1024 / 1024
    print(f"[OK] ONNX FP32 saved: {onnx_path} ({size_mb:.2f} MB)")


# ---------------------------------------------------------------------------
# Step 2a: ONNX FP32 -> TFLite FP32
# ---------------------------------------------------------------------------
def _convert_tflite_fp32(onnx_path: Path, tflite_fp32: Path,
                         input_size: int) -> None:
    print("\n" + "=" * 60)
    print(f"  Step 2a: ONNX FP32 -> TFLite FP32  ({input_size}x{input_size})")
    print("=" * 60)

    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    import onnx2tf

    _ensure_test_npy(_HERE)

    saved_model_dir = _OUTPUT_DIR / "saved_model_fp32"
    print(f"  Converting {onnx_path} -> TFLite FP32 ...")
    with _chdir(_HERE):
        onnx2tf.convert(
            input_onnx_file_path=str(onnx_path),
            output_folder_path=str(saved_model_dir),
            copy_onnx_input_output_names_to_tflite=True,
            non_verbose=True,
        )

    candidates = [p for p in saved_model_dir.rglob("*.tflite")
                  if "float32" in p.name.lower()]
    if not candidates:
        candidates = list(saved_model_dir.rglob("*.tflite"))
    if not candidates:
        raise FileNotFoundError(
            f"No .tflite file found in {saved_model_dir}. "
            "onnx2tf conversion may have failed."
        )

    shutil.copy2(str(candidates[0]), str(tflite_fp32))
    shutil.rmtree(saved_model_dir, ignore_errors=True)

    size_mb = tflite_fp32.stat().st_size / 1024 / 1024
    print(f"[OK] TFLite FP32 saved: {tflite_fp32} ({size_mb:.2f} MB)")


# ---------------------------------------------------------------------------
# Step 2b: ONNX FP32 -> TFLite INT8
# ---------------------------------------------------------------------------
def _convert_tflite_int8(onnx_path: Path, tflite_int8: Path,
                         input_size: int,
                         calib_dir: Path, calib_num: int) -> None:
    print("\n" + "=" * 60)
    print(f"  Step 2b: ONNX FP32 -> TFLite INT8  ({input_size}x{input_size})")
    print("=" * 60)

    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    if not calib_dir.is_dir():
        sys.exit(
            f"[error] Calibration directory does not exist: {calib_dir}. "
            "Fix 'val:' (or 'train:') in config.yaml."
        )

    import numpy as np
    import tensorflow as tf
    import onnx2tf

    _ensure_test_npy(_HERE)

    calib_paths = _list_images(calib_dir, need=calib_num)
    if len(calib_paths) < 10:
        sys.exit(
            f"[error] Not enough calibration images in {calib_dir} "
            f"(found {len(calib_paths)}, need at least 10)."
        )
    print(f"  Using {len(calib_paths)} calibration images from {calib_dir}")

    saved_model_dir = _OUTPUT_DIR / "saved_model_int8"
    print(f"  Converting {onnx_path} -> SavedModel ...")
    with _chdir(_HERE):
        onnx2tf.convert(
            input_onnx_file_path=str(onnx_path),
            output_folder_path=str(saved_model_dir),
            copy_onnx_input_output_names_to_tflite=True,
            non_verbose=True,
        )

    loaded = tf.saved_model.load(str(saved_model_dir))
    concrete_func = loaded.signatures["serving_default"]
    input_spec = list(concrete_func.structured_input_signature[1].values())[0]
    input_shape = input_spec.shape
    is_nhwc = (len(input_shape) == 4 and input_shape[-1] == 3)
    print(f"  SavedModel input shape: {input_shape}")

    def _representative_dataset():
        items = calib_paths
        if _HAS_TQDM:
            items = tqdm(items, desc="  calibrating", unit="img")
        for path in items:
            blob = _preprocess_image_nhwc(path, input_size)
            if blob is None:
                continue
            if not is_nhwc:
                blob = blob.transpose(0, 3, 1, 2)
            yield [blob.astype(np.float32)]

    print("  Running TFLite INT8 quantization ...")
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = _representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()
    tflite_int8.write_bytes(tflite_model)
    shutil.rmtree(saved_model_dir, ignore_errors=True)

    size_mb = tflite_int8.stat().st_size / 1024 / 1024
    print(f"[OK] TFLite INT8 saved: {tflite_int8} ({size_mb:.2f} MB)")


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
def _verify_tflite(path: Path, tag: str) -> None:
    import numpy as np
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(path))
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


# ---------------------------------------------------------------------------
# Firmware metadata (model_metadata.h values)
# ---------------------------------------------------------------------------
# The board preprocessing.c hard-codes int8 = pixel - 128 (scale 1.0, zp -128).
_BOARD_INPUT_QUANT = (1.0, -128)
_STRIDES = (8, 16, 32)


def _print_metadata(tflite_int8: Path, nc: int, input_size: int) -> None:
    """Print the model_metadata.h values the RA8P1 firmware needs for this model."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(tflite_int8))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]

    grids = [input_size // s for s in _STRIDES]
    num_anchors = sum(g * g for g in grids)
    channels = 5 + nc
    if input_size % _STRIDES[-1] or list(out["shape"]) != [1, num_anchors, channels]:
        sys.exit(f"[error] {tflite_int8.name}: output shape {list(out['shape'])} != "
                 f"[1, {num_anchors}, {channels}] expected for image_size={input_size}, nc={nc}.")

    print("  model_metadata.h values for this model:")
    print(f"    #define MODEL_NUM_CLASSES       ({nc}U)")
    print(f"    #define MODEL_INPUT_H           ({input_size})")
    print(f"    #define MODEL_INPUT_W           ({input_size})")
    print(f"    #define MODEL_INPUT_SCALE       ({float(in_scale)!r}f)")
    print(f"    #define MODEL_INPUT_ZERO_POINT  ({int(in_zp)})")
    print(f"    #define MODEL_NUM_ANCHORS       ({num_anchors}U)")
    print(f"    #define MODEL_OUTPUT_CHANNELS   ({channels}U)")
    print(f"    #define MODEL_OUTPUT_SCALE      ({float(out_scale)!r}f)")
    print(f"    #define MODEL_OUTPUT_ZERO_POINT ({int(out_zp)})")
    for stride, grid in zip(_STRIDES, grids):
        print(f"    #define MODEL_GRID_S{stride:<12d}({grid}U)")
    if (float(in_scale), int(in_zp)) != _BOARD_INPUT_QUANT:
        print(f"  [warn] Input quantization {float(in_scale)!r}/{int(in_zp)} differs from "
              f"{_BOARD_INPUT_QUANT}; the board preprocessing.c (int8 = pixel - 128) "
              "must be updated to match.")


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Convert a retrained YOLOX-Tiny .pt into TFLite FP32/INT8. "
            "Class count, input size and calibration data are read from config.yaml."
        ),
    )
    ap.add_argument(
        "--weights", required=True,
        help="Path to retrained checkpoint (e.g. checkpoints/run-XXX/weights/best.pt).",
    )
    ap.add_argument(
        "--data", default=str(_CONFIG_YAML),
        help="Dataset/eval config YAML (default: config.yaml next to this script).",
    )
    ap.add_argument(
        "--mode", choices=["fp32", "int8", "both"], default="both",
        help="Which TFLite outputs to produce (default: both).",
    )
    ap.add_argument(
        "--suffix", default="custom_trained",
        help="Filename suffix for retrained artefacts (default: custom_trained).",
    )
    ap.add_argument(
        "--calib-num", type=int, default=None,
        help=f"Number of calibration images (default: {DEFAULT_CALIB_NUM}).",
    )
    ap.add_argument(
        "--force", action="store_true",
        help="Delete all downstream artefacts (ONNX + TFLite) before running.",
    )
    return ap


def main() -> None:
    args = _build_parser().parse_args()

    config_path = Path(args.data).expanduser()
    config_path = config_path if config_path.is_absolute() else (_ORIG_CWD / config_path)
    config_path = config_path.resolve()
    cfg = _load_config(config_path)
    training_cfg = cfg.get("training") if isinstance(cfg.get("training"), dict) else {}

    # Class count and input size both come from config.yaml.
    nc = cfg.get("nc")
    if not isinstance(nc, int) or nc < 1:
        sys.exit(f"[error] config.yaml must define a positive top-level 'nc' (got {nc!r}).")

    src = Path(args.weights).expanduser()
    if not src.is_absolute():
        src = (_ORIG_CWD / src).resolve()
    else:
        src = src.resolve()
    if not src.is_file():
        sys.exit(f"[error] Retrained .pt not found: {src}")

    # The checkpoint's training size is authoritative; config.yaml must agree.
    trained_size = _checkpoint_imgsz(src)
    configured_size = training_cfg.get("image_size")
    if configured_size and trained_size and int(configured_size) != trained_size:
        sys.exit(
            f"[error] config.yaml training.image_size={configured_size} but the checkpoint "
            f"was trained at {trained_size}. Use the config.yaml the checkpoint was trained with."
        )
    input_size = int(configured_size or trained_size or DEFAULT_INPUT_SIZE)
    if input_size <= 0:
        sys.exit("[error] training.image_size in config.yaml must be positive.")

    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path, tflite_fp32, tflite_int8 = _model_paths(input_size, args.suffix)

    # --force must delete every downstream artefact — otherwise a stale ONNX
    # from a previous run silently feeds the new TFLite conversion.
    if args.force:
        for stale in (onnx_path, tflite_fp32, tflite_int8):
            try:
                stale.unlink()
                print(f"[force] Removed stale artefact: {stale}")
            except FileNotFoundError:
                pass
            except OSError as exc:
                sys.exit(f"[force] Could not remove {stale}: {exc}")

    # Calibration dir comes from config.yaml ('val', falling back to 'train').
    calib_dir = None
    if args.mode in ("int8", "both"):
        calib_dir = _resolve_calib_dir(cfg, config_path)
        if calib_dir is None:
            sys.exit("[error] config.yaml has no 'val' or 'train' split for calibration.")
        if not calib_dir.is_dir():
            sys.exit(f"[error] Calibration directory not found: {calib_dir}")

    calib_num = DEFAULT_CALIB_NUM if args.calib_num is None else args.calib_num
    if calib_num < 1:
        sys.exit(f"[error] --calib-num must be >= 1 (got {calib_num}).")

    print("\n" + "=" * 60)
    print("  Retrained YOLOX-Tiny  ->  TFLite")
    print("=" * 60)
    print(f"  Checkpoint : {src}")
    print(f"  Config     : {config_path}")
    print(f"  Classes    : {nc} (from config.yaml)")
    print(f"  Input size : {input_size}x{input_size} (checkpoint training size)")
    if calib_dir is not None:
        print(f"  Calib dir  : {calib_dir} (from config.yaml)")

    _export_onnx(src, onnx_path, input_size, nc)

    if args.mode in ("fp32", "both"):
        _convert_tflite_fp32(onnx_path, tflite_fp32, input_size)

    if args.mode in ("int8", "both"):
        _convert_tflite_int8(onnx_path, tflite_int8, input_size,
                             calib_dir, calib_num)

    print("\n" + "=" * 60)
    print("  TFLite Verification")
    print("=" * 60)
    if args.mode in ("fp32", "both") and tflite_fp32.is_file():
        _verify_tflite(tflite_fp32, "FP32")
    if args.mode in ("int8", "both") and tflite_int8.is_file():
        _verify_tflite(tflite_int8, "INT8")
        _print_metadata(tflite_int8, nc, input_size)

    print("\n" + "=" * 60)
    print(f"  All done!  Retrained TFLite Model Files "
          f"({input_size}x{input_size}):")
    print("=" * 60)
    for label, path in (
        ("Source .pt    ", src),
        ("ONNX FP32     ", onnx_path),
        ("TFLite (FP32) ", tflite_fp32),
        ("TFLite (INT8) ", tflite_int8),
    ):
        if path.exists():
            sz = path.stat().st_size / 1024 / 1024
            print(f"  {label} : {path}  ({sz:.2f} MB)")
    print("=" * 60)


if __name__ == "__main__":
    main()
