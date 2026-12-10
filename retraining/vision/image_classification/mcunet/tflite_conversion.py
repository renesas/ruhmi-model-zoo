# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause AND MIT
#
# Portions derived from MCUNet (https://github.com/mit-han-lab/mcunet), Copyright (c) 2022 MIT HAN Lab,
# licensed under the MIT License (the patched forward() below follows mcunet/model_zoo proxyless_nets.py).
# See LICENSE.md, Third-party notices.
"""Convert a *retrained* MCUNet-in0 checkpoint to TFLite (INT8-quantizer-compatible).

Loads the best checkpoint produced by the training code (e.g.
checkpoints/run-XXXXXXXX_XXXXXX/weights/best.pth) and reads every other setting
from config.yaml, so only the checkpoint and the config are passed on the CLI.

Values taken from config.yaml:
    val                -> Validation data path for calibration images  (falls back to 'train')
    training:
        image_size     -> model input size (ONNX export + calib preprocessing)

The model's forward method is patched to fuse the global-average-pool
(x.mean(3).mean(2)) into a single mean(dim=(2, 3)), so the TFLite graph has one
MEAN op instead of two. This is optional for TFLM (both forms compile for CPU
and NPU) but keeps the graph slightly smaller and matches the shipped model.

Pipeline:
  1. Build mcunet-in0 architecture (no pretrained weights)
  2. Resize the classifier head to the trained class count, load best.pth
  3. Patch forward() to use fused global-avg-pool
  4. Export to ONNX
  5. Convert ONNX -> TFLite FP32 (via onnx2tf)
  6. Quantize ONNX -> TFLite INT8 (via onnx2tf, using calibration images)
  7. Load each .tflite back, check I/O shapes and print the quantization
     parameters the RA8P1 firmware's model_metadata.h needs; write the class
     order (the run's labels.txt) to model/labels.txt

Usage:
    python tflite_conversion.py --weights checkpoints/run-.../weights/best.pth \
                                --data config.yaml
    python tflite_conversion.py --weights best.pth --data config.yaml --mode fp32
    python tflite_conversion.py --weights best.pth --data config.yaml --mode int8 \
                                --calib-num 500
"""

import argparse
import os
import shutil
import subprocess
import sys
import types
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
DEFAULT_CONFIG = os.path.join(BASE_DIR, "config.yaml")

MCUNET_NET_ID = "mcunet-in0"
INPUT_RESOLUTION = 48

MCUNET_GIT_URL = "https://github.com/mit-han-lab/mcunet.git"
MCUNET_LOCAL_REPO = os.path.join(BASE_DIR, "third_party", "mcunet")


# Config helpers
def _load_config(config_path: str) -> dict:
    if not os.path.isfile(config_path):
        sys.exit(f"[error] Config not found: {config_path}")
    import yaml

    with open(config_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict):
        sys.exit(f"[error] {config_path} must contain a YAML mapping.")
    return cfg


def _resolve_calib_dir(cfg: dict, config_path: str) -> Optional[str]:
    # Calibration uses the 'val' split (fall back to 'train'); 'test' stays
    # untouched for evaluation.
    split_rel = cfg.get("val") or cfg.get("train")
    if not split_rel:
        return None
    root = os.path.abspath(os.path.join(os.path.dirname(config_path), str(cfg.get("path", "."))))
    return os.path.join(root, str(split_rel))


def _run_labels(weights_path: str) -> Optional[List[str]]:
    """Class order saved by train.py (run-*/labels.txt beside weights/), if any."""
    weights_dir = os.path.dirname(os.path.abspath(weights_path))
    for candidate in (os.path.join(os.path.dirname(weights_dir), "labels.txt"),
                      os.path.join(weights_dir, "labels.txt")):
        if os.path.isfile(candidate):
            with open(candidate, encoding="utf-8") as fh:
                names = [line.strip() for line in fh if line.strip()]
            if names:
                return names
    return None


def _folder_classes(folder: str) -> List[str]:
    """Class sub-folders in torchvision ImageFolder order (sorted names)."""
    if not os.path.isdir(folder):
        return []
    return sorted(e.name for e in os.scandir(folder) if e.is_dir())


def verify_tflite(path: str, resolution: int, nc: int) -> None:
    """Check I/O shapes and print the model_metadata.h values for INT8 models."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    in_shape, out_shape = inp["shape"].tolist(), out["shape"].tolist()
    expected_in, expected_out = [1, resolution, resolution, 3], [1, nc]
    if in_shape != expected_in or out_shape != expected_out:
        raise ValueError(
            f"{os.path.basename(path)}: unexpected I/O shapes {in_shape} -> {out_shape}; "
            f"expected {expected_in} -> {expected_out}."
        )
    print(f"  [{os.path.basename(path)}] input {in_shape} {inp['dtype'].__name__}"
          f" -> output {out_shape} {out['dtype'].__name__}")
    if np.issubdtype(inp["dtype"], np.integer):
        in_scale, in_zp = inp["quantization"]
        out_scale, out_zp = out["quantization"]
        print("  model_metadata.h values for this model:")
        print(f"    #define MODEL_NUM_CLASSES   ({nc})")
        print(f"    #define MODEL_INPUT_H       ({resolution})")
        print(f"    #define MODEL_INPUT_W       ({resolution})")
        print(f"    #define INPUT_SCALE         ({in_scale!r}f)")
        print(f"    #define INPUT_ZP            ({in_zp})")
        print(f"    #define OUTPUT_SCALE        ({out_scale!r}f)")
        print(f"    #define OUTPUT_ZP           ({out_zp})")


# Dataset helpers
def list_images(folder: str, need: int,
                exts=(".jpg", ".jpeg", ".png", ".bmp")) -> List[str]:
    if not os.path.isdir(folder):
        return []
    out = []
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if f.lower().endswith(exts):
                out.append(os.path.join(root, f))
                if len(out) >= need:
                    return out
    return out


# Preprocessing: NxN center-crop, normalize to [-1, 1]
def preprocess_image(image_path: str, resolution: int) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    target_short = int(round(resolution * 256 / 224))
    ratio = target_short / min(w, h)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    img = img.resize((new_w, new_h), resample=Image.BILINEAR)
    left = (new_w - resolution) // 2
    top = (new_h - resolution) // 2
    img = img.crop((left, top, left + resolution, top + resolution))
    arr = np.array(img, dtype=np.float32)
    arr = arr / 127.5 - 1.0
    return np.expand_dims(arr, axis=0)


# mcunet repo management
def _ensure_mcunet_repo() -> str:
    if os.path.isdir(os.path.join(MCUNET_LOCAL_REPO, "mcunet")):
        print(f"  mcunet repo already present: {MCUNET_LOCAL_REPO}")
        return MCUNET_LOCAL_REPO

    print(f"  Cloning mcunet repo into {MCUNET_LOCAL_REPO} ...")
    os.makedirs(os.path.dirname(MCUNET_LOCAL_REPO), exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", MCUNET_GIT_URL, MCUNET_LOCAL_REPO],
        check=True,
    )
    return MCUNET_LOCAL_REPO


def _cleanup_mcunet_repo() -> None:
    third_party_dir = os.path.dirname(MCUNET_LOCAL_REPO)
    if os.path.isdir(MCUNET_LOCAL_REPO):
        print(f"  Removing cloned mcunet repo: {MCUNET_LOCAL_REPO}")
        shutil.rmtree(MCUNET_LOCAL_REPO, ignore_errors=True)
    if os.path.isdir(third_party_dir) and not os.listdir(third_party_dir):
        os.rmdir(third_party_dir)
    for mod_name in list(sys.modules.keys()):
        if mod_name == "mcunet" or mod_name.startswith("mcunet."):
            del sys.modules[mod_name]


# Checkpoint helpers
def _checkpoint_resolution(model_path: str) -> Optional[int]:
    """Training input size train.py stored in the checkpoint ('resolution'), if any."""
    import torch

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    value = checkpoint.get("resolution") if isinstance(checkpoint, dict) else None
    return int(value) if value else None


def _unwrap_state_dict(checkpoint) -> Dict[str, "np.ndarray"]:
    """Unwrap upstream/zoo/DataParallel checkpoints into a flat state_dict."""
    obj = checkpoint
    if isinstance(obj, dict):
        for key in ("state_dict", "model", "net", "weights"):
            inner = obj.get(key)
            if isinstance(inner, dict):
                obj = inner
                break
    return {k[7:] if k.startswith("module.") else k: v for k, v in obj.items()}


def _infer_num_classes(state_dict) -> Optional[int]:
    """Read the trained class count from the classifier weight/bias shape."""
    for key in ("classifier.linear.weight", "classifier.weight",
                "classifier.linear.bias", "classifier.bias"):
        value = state_dict.get(key)
        if value is not None:
            return int(value.shape[0])
    for key, value in state_dict.items():
        if "classifier" in key and hasattr(value, "shape") and len(value.shape) >= 1:
            return int(value.shape[0])
    return None


def _resize_classifier(model, nc: int) -> None:
    """Resize the mcunet classifier head to `nc` classes."""
    import math

    import torch.nn as nn

    head = model.classifier
    linear = getattr(head, "linear", head)
    in_features = linear.in_features
    if linear.out_features == nc:
        return
    bias = linear.bias is not None
    new_linear = nn.Linear(in_features, nc, bias=bias)
    stdv = 1.0 / math.sqrt(in_features)
    nn.init.uniform_(new_linear.weight, -stdv, stdv)
    if bias:
        nn.init.zeros_(new_linear.bias)
    if linear is head:
        model.classifier = new_linear
    else:
        head.linear = new_linear
        head.out_features = nc
    print(f"  Resized classifier head: {in_features} -> {nc} classes")


# Build model: trained .pth -> patch forward -> ONNX
def build_model(model_path: str, resolution: int):
    """Load mcunet-in0 arch, load trained weights, patch forward(), export ONNX."""
    import torch

    mcunet_repo = _ensure_mcunet_repo()
    if mcunet_repo not in sys.path:
        sys.path.insert(0, mcunet_repo)

    from mcunet.model_zoo import build_model as mcunet_build

    print(f"Loading retrained checkpoint: {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    state_dict = _unwrap_state_dict(checkpoint)
    nc = _infer_num_classes(state_dict)
    if not nc:
        raise ValueError(
            f"Could not infer the class count from {model_path}; "
            f"no classifier weight/bias found in the checkpoint."
        )
    print(f"  Extracted {len(state_dict)} tensors (nc={nc})")

    print("Building mcunet-in0 architecture (no pretrained weights)...")
    model, native_resolution, description = mcunet_build(
        net_id=MCUNET_NET_ID, pretrained=False
    )
    print(f"  Model: {description}")
    print(f"  Native resolution: {native_resolution}x{native_resolution}")

    _resize_classifier(model, nc)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  [warn] {len(missing)} missing key(s); first: {missing[:3]}")
    if unexpected:
        print(f"  [warn] {len(unexpected)} unexpected key(s); first: {unexpected[:3]}")
    model.eval()
    print(f"  Loaded trained weights. Params: "
          f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    def _patched_forward(self, x):
        x = self.first_conv(x)
        for block in self.blocks:
            x = block(x)
        if self.feature_mix_layer is not None:
            x = self.feature_mix_layer(x)
        x = x.mean(dim=(2, 3))
        x = self.classifier(x)
        return x

    model.forward = types.MethodType(_patched_forward, model)
    print("  Patched forward(): fused global-avg-pool")

    os.makedirs(MODEL_DIR, exist_ok=True)
    onnx_path = os.path.join(MODEL_DIR, f"mcunet_custom_trained_{resolution}.onnx")
    dummy_input = torch.randn(1, 3, resolution, resolution)

    print(f"Exporting to ONNX: {onnx_path}")
    # dynamo=False: the TorchScript exporter emits opset 13 directly; the default
    # dynamo exporter builds opset 18 and logs a version-converter traceback.
    torch.onnx.export(
        model, dummy_input, onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=13,
        dynamic_axes=None,
        dynamo=False,
    )

    # Newer torch exporters externalize weights to a .data sidecar; fold them
    # back so onnx2tf receives a single self-contained .onnx file.
    try:
        import onnx

        merged = onnx.load(onnx_path, load_external_data=True)
        onnx.save_model(merged, onnx_path, save_as_external_data=False)
        ext_data = onnx_path + ".data"
        if os.path.isfile(ext_data):
            os.remove(ext_data)
            print("  Merged external data into single .onnx file")
    except Exception:
        pass
    print(f"  ONNX model saved ({os.path.getsize(onnx_path)/1e6:.2f} MB)")

    del model
    _cleanup_mcunet_repo()

    return onnx_path, nc


# TFLite conversion (via onnx2tf)
def _onnx_to_saved_model(onnx_path: str, saved_model_dir: str) -> str:
    import onnx2tf

    _test_npy = "calibration_image_sample_data_20x128x128x3_float32.npy"
    _created_test_npy = not os.path.isfile(_test_npy)
    if _created_test_npy:
        np.save(_test_npy,
                np.random.RandomState(0).rand(20, 128, 128, 3).astype(np.float32))

    onnx2tf.convert(
        input_onnx_file_path=onnx_path,
        output_folder_path=saved_model_dir,
        copy_onnx_input_output_names_to_tflite=True,
        output_signaturedefs=True,
        non_verbose=True,
    )
    if _created_test_npy and os.path.isfile(_test_npy):
        os.remove(_test_npy)
    return saved_model_dir


def convert_fp32(onnx_path: str, resolution: int) -> str:
    import tensorflow as tf

    saved_model_dir = os.path.join(MODEL_DIR, "_tf_saved_model_fp32")
    print("\nConverting ONNX -> TFLite FP32 via onnx2tf ...")
    _onnx_to_saved_model(onnx_path, saved_model_dir)

    auto_tflite = os.path.join(saved_model_dir, "model_float32.tflite")
    fp32_path = os.path.join(MODEL_DIR, f"mcunet_custom_trained_{resolution}_FP32.tflite")
    if os.path.isfile(auto_tflite):
        shutil.copy2(auto_tflite, fp32_path)
    else:
        print("  Converting SavedModel -> TFLite FP32 ...")
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
        with open(fp32_path, "wb") as f:
            f.write(converter.convert())

    shutil.rmtree(saved_model_dir, ignore_errors=True)
    print(f"  Saved {fp32_path} ({os.path.getsize(fp32_path)/1e6:.2f} MB)")
    return fp32_path


def convert_int8(onnx_path: str, calib_paths: List[str], resolution: int) -> str:
    import onnx2tf

    print(f"\nPreparing {len(calib_paths)} calibration images ...")
    calib_npy_path = os.path.join(MODEL_DIR, "_calib_data.npy")
    imgs = []
    iterator = tqdm(calib_paths, desc="  Preprocessing") if _HAS_TQDM else calib_paths
    for i, p in enumerate(iterator, 1):
        if not _HAS_TQDM:
            sys.stdout.write(f"\r  Preprocessing: {i}/{len(calib_paths)}")
            sys.stdout.flush()
        imgs.append(preprocess_image(p, resolution)[0])
    if not _HAS_TQDM:
        sys.stdout.write("\n")
    np.save(calib_npy_path, np.stack(imgs).astype(np.float32))
    print(f"  Calibration data saved: {calib_npy_path}")

    _test_npy = "calibration_image_sample_data_20x128x128x3_float32.npy"
    _created_test_npy = not os.path.isfile(_test_npy)
    if _created_test_npy:
        np.save(_test_npy,
                np.random.RandomState(0).rand(20, 128, 128, 3).astype(np.float32))

    out_dir = os.path.join(MODEL_DIR, "_onnx2tf_int8_out")
    print("  Converting ONNX -> TFLite INT8 via onnx2tf ...")
    onnx2tf.convert(
        input_onnx_file_path=onnx_path,
        output_folder_path=out_dir,
        copy_onnx_input_output_names_to_tflite=True,
        output_signaturedefs=True,
        non_verbose=True,
        output_integer_quantized_tflite=True,
        quant_type="per-channel",
        custom_input_op_name_np_data_path=[
            ["input", calib_npy_path, [0, 0, 0], [1, 1, 1]],
        ],
    )

    int8_path = os.path.join(MODEL_DIR, f"mcunet_custom_trained_{resolution}_INT8.tflite")
    model_stem = os.path.splitext(os.path.basename(onnx_path))[0]
    auto_int8 = os.path.join(out_dir, f"{model_stem}_full_integer_quant.tflite")
    if not os.path.isfile(auto_int8):
        candidates = [f for f in os.listdir(out_dir) if "integer_quant" in f]
        if candidates:
            auto_int8 = os.path.join(out_dir, candidates[0])
        else:
            raise FileNotFoundError(
                f"Expected onnx2tf to produce INT8 tflite but not found. "
                f"Available: {os.listdir(out_dir)}"
            )

    shutil.copy2(auto_int8, int8_path)
    shutil.rmtree(out_dir, ignore_errors=True)
    if os.path.isfile(calib_npy_path):
        os.remove(calib_npy_path)
    if _created_test_npy and os.path.isfile(_test_npy):
        os.remove(_test_npy)
    print(f"  Saved {int8_path} ({os.path.getsize(int8_path)/1e6:.2f} MB)")
    return int8_path


def main():
    parser = argparse.ArgumentParser(
        description="Convert a retrained MCUNet-in0 checkpoint to TFLite FP32/INT8 "
                    "(fused global-avg-pool variant). "
                    "Input size and calibration data are read from config.yaml."
    )
    parser.add_argument(
        "--weights", required=True,
        help="Path to the retrained checkpoint "
             "(e.g. checkpoints/run-XXX/weights/best.pth).",
    )
    parser.add_argument(
        "--data", default=DEFAULT_CONFIG,
        help="Dataset/eval config YAML (default: config.yaml).",
    )
    parser.add_argument(
        "--mode", choices=["fp32", "int8", "both", "FP32", "INT8", "BOTH"],
        default="both",
        help="Export mode: fp32, int8, or both (default: both).",
    )
    parser.add_argument(
        "--calib-num", type=int, default=1000,
        help="Max number of calibration images for INT8 quantization (default: 1000).",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.weights):
        sys.exit(f"[error] Retrained checkpoint not found: {args.weights}")

    cfg = _load_config(args.data)
    training_cfg = cfg.get("training", {}) if isinstance(cfg.get("training"), dict) else {}

    # The checkpoint's training size is authoritative; config.yaml must agree.
    trained_size = _checkpoint_resolution(args.weights)
    configured_size = training_cfg.get("image_size")
    if configured_size and trained_size and int(configured_size) != trained_size:
        sys.exit(
            f"[error] config.yaml training.image_size={configured_size} but the checkpoint "
            f"was trained at {trained_size}. Use the config.yaml the checkpoint was trained with."
        )
    resolution = int(configured_size or trained_size or INPUT_RESOLUTION)
    if resolution <= 0:
        sys.exit("[error] training.image_size in config.yaml must be positive.")

    os.makedirs(MODEL_DIR, exist_ok=True)
    mode = args.mode.upper()

    print("\n" + "=" * 64)
    print("  Retrained MCUNet-in0  ->  TFLite  (fused global-avg-pool variant)")
    print("=" * 64)
    print(f"  Checkpoint : {args.weights}")
    print(f"  Config     : {args.data}")
    print(f"  Input size : {resolution}x{resolution} (checkpoint training size)")

    onnx_path, nc = build_model(args.weights, resolution)

    # labels.txt from the training run is the source of truth for the class order.
    class_names = _run_labels(args.weights)
    if class_names and len(class_names) != nc:
        sys.exit(f"[error] Run labels.txt lists {len(class_names)} classes but the "
                 f"checkpoint has {nc} outputs.")

    calib_paths = None
    if mode in ("INT8", "BOTH"):
        calib_dir = _resolve_calib_dir(cfg, args.data)
        if not calib_dir:
            sys.exit("[error] config.yaml has no 'val' or 'train' split for calibration.")
        if not os.path.isdir(calib_dir):
            sys.exit(f"[error] Calibration directory not found: {calib_dir}")
        calib_classes = _folder_classes(calib_dir)
        if class_names and calib_classes and calib_classes != class_names:
            sys.exit(f"[error] Class folders in {calib_dir} do not match the run's labels.txt.\n"
                     f"  model: {class_names}\n  data : {calib_classes}")
        if not class_names and len(calib_classes) == nc:
            class_names = calib_classes
        calib_paths = list_images(calib_dir, need=args.calib_num)
        if len(calib_paths) < 10:
            sys.exit(
                f"[error] Not enough calibration images in {calib_dir} "
                f"(found {len(calib_paths)}, need at least 10)."
            )
        calib_paths = calib_paths[: args.calib_num]
        print(f"\nUsing {len(calib_paths)} calibration images from {calib_dir}")

    outputs: List[str] = []
    if mode in ("FP32", "BOTH"):
        outputs.append(convert_fp32(onnx_path, resolution))
    if mode in ("INT8", "BOTH"):
        outputs.append(convert_int8(onnx_path, calib_paths, resolution))

    print("\nVerifying converted models ...")
    for path in outputs:
        verify_tflite(path, resolution, nc)

    labels_path = os.path.join(MODEL_DIR, "labels.txt")
    if class_names:
        with open(labels_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(class_names) + "\n")
        print(f"\nClass order written to {labels_path}")
    elif os.path.isfile(labels_path):
        os.remove(labels_path)  # a stale file would mislabel the new model
        print(f"\nClass names unknown (no run labels.txt); removed stale {labels_path}")

    print("\n" + "=" * 64)
    print("Done. Models saved in:", MODEL_DIR)
    print("=" * 64)


if __name__ == "__main__":
    main()
