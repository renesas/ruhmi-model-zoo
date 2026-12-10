# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause
"""Convert a *retrained* KWS DS-CNN checkpoint to TFLite FP32 / INT8.

Loads the checkpoint produced by train.py (e.g.
checkpoints/run-XXXXXXXX_XXXXXX/weights/best.keras) and reads every other
setting from config.yaml, so only the checkpoint and the config are passed on
the CLI.

Values taken from config.yaml:
    path, val          -> calibration audio for INT8  (falls back to 'train')

Pipeline:
  1. Load the Keras checkpoint (MFCC (1, 49, 10, 1) in -> softmax (1, nc) out)
  2. Convert Keras -> TFLite FP32 (no optimisation; plain float weights)
  3. Quantize Keras -> TFLite INT8 (full-integer, int8 input/output, per-channel
     weights) with class-balanced MFCC calibration features
  4. Load each .tflite back, check I/O shapes and print the quantization
     parameters the RA8P1 firmware's model_metadata.h needs; write the class
     order (from the run's labels.txt) to model/labels.txt

Usage:
    python tflite_conversion.py --weights checkpoints/run-.../weights/best.keras \
                                --data config.yaml
    python tflite_conversion.py --weights best.keras --data config.yaml --mode fp32
    python tflite_conversion.py --weights best.keras --data config.yaml --mode int8 \
                                --calib-num 500
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import List

import numpy as np
import yaml

# Conversion and calibration are CPU work; keep TensorFlow off the GPU.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
DEFAULT_CONFIG = BASE_DIR / "config.yaml"
OUTPUT_STEM = "kws_custom_trained"
MIN_CALIB_SAMPLES = 10


def _load_config(config_path: Path) -> dict:
    if not config_path.is_file():
        sys.exit(f"[error] Config not found: {config_path}")
    with config_path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict):
        sys.exit(f"[error] {config_path} must contain a YAML mapping.")
    return cfg


def _converter(tf, model, export_dir: Path):
    # A fixed batch-1 signature lets the converter fold Keras 3 Flatten's runtime
    # SHAPE/STRIDED_SLICE/PACK ops, which the MCU would otherwise have to run.
    signature = [tf.TensorSpec([1, *model.input_shape[1:]], tf.float32, name="input")]
    # Explicit quiet export; from_keras_model would print Keras' full export listing.
    model.export(str(export_dir), format="tf_saved_model", verbose=False, input_signature=signature)
    return tf.lite.TFLiteConverter.from_saved_model(str(export_dir))


def _interpreter(tf, path: Path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:  # tf.lite.Interpreter is deprecated but still ships with TF 2.21
        Interpreter = tf.lite.Interpreter
    return Interpreter(model_path=str(path))


def convert_fp32(tf, model, out_path: Path) -> Path:
    print("\nConverting Keras -> TFLite FP32 ...")
    with tempfile.TemporaryDirectory() as tmp:
        out_path.write_bytes(_converter(tf, model, Path(tmp) / "saved_model").convert())
    print(f"  Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


def convert_int8(tf, model, calib: np.ndarray, out_path: Path) -> Path:
    print(f"\nQuantizing Keras -> TFLite INT8 with {len(calib)} calibration samples ...")

    def representative_dataset():
        for sample in calib:
            yield [sample[np.newaxis, ...]]

    with tempfile.TemporaryDirectory() as tmp:
        converter = _converter(tf, model, Path(tmp) / "saved_model")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        out_path.write_bytes(converter.convert())
    print(f"  Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


def verify_tflite(tf, path: Path, input_shape, nc: int) -> None:
    interpreter = _interpreter(tf, path)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    in_shape, out_shape = inp["shape"].tolist(), out["shape"].tolist()
    expected_in, expected_out = [1, *input_shape], [1, nc]
    if in_shape != expected_in or out_shape != expected_out:
        raise ValueError(
            f"{path.name}: unexpected I/O shapes {in_shape} -> {out_shape}; "
            f"expected {expected_in} -> {expected_out}."
        )
    print(f"  [{path.name}] input {in_shape} {inp['dtype'].__name__}"
          f" -> output {out_shape} {out['dtype'].__name__}")
    if np.issubdtype(inp["dtype"], np.integer):
        in_scale, in_zp = inp["quantization"]
        out_scale, out_zp = out["quantization"]
        print("  model_metadata.h values for this model:")
        print(f"    #define INPUT_SCALE        {in_scale!r}f")
        print(f"    #define INPUT_ZP           {in_zp}")
        print(f"    #define OUTPUT_SCALE       {out_scale!r}f")
        print(f"    #define OUTPUT_ZP          {out_zp}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a retrained KWS DS-CNN checkpoint to TFLite FP32/INT8. "
                    "Calibration data are read from config.yaml."
    )
    parser.add_argument("--weights", required=True,
                        help="Path to the retrained checkpoint (e.g. checkpoints/run-XXX/weights/best.keras).")
    parser.add_argument("--data", default=str(DEFAULT_CONFIG),
                        help="Dataset/eval config YAML (default: config.yaml).")
    parser.add_argument("--mode", choices=["fp32", "int8", "both", "FP32", "INT8", "BOTH"], default="both",
                        help="Export mode: fp32, int8, or both (default: both).")
    parser.add_argument("--calib-num", type=int, default=1000,
                        help="Max number of calibration clips for INT8 quantization (default: 1000).")
    args = parser.parse_args()

    weights = Path(args.weights).expanduser().resolve()
    config_path = Path(args.data).expanduser().resolve()
    if not weights.is_file() or weights.suffix != ".keras":
        sys.exit(f"[error] Retrained .keras checkpoint not found: {weights}")
    if args.calib_num < MIN_CALIB_SAMPLES:
        sys.exit(f"[error] --calib-num must be at least {MIN_CALIB_SAMPLES}.")
    cfg = _load_config(config_path)
    mode = args.mode.upper()

    import tensorflow as tf
    import keras

    sys.path.insert(0, str(BASE_DIR))
    from utils.audio_dataset import (
        INPUT_SHAPE, balanced_feature_samples, check_wavs, find_training_labels, index_split,
        list_classes, resolve_dataset_dir,
    )

    print("\n" + "=" * 64)
    print("  Retrained KWS DS-CNN  ->  TFLite")
    print("=" * 64)
    print(f"  Checkpoint : {weights}")
    print(f"  Config     : {config_path}")

    model = keras.models.load_model(str(weights), compile=False)
    nc = int(model.output_shape[-1])
    if tuple(model.input_shape[1:]) != INPUT_SHAPE:
        sys.exit(f"[error] Checkpoint input {model.input_shape[1:]} != expected MFCC shape {INPUT_SHAPE}.")
    print(f"  Input      : MFCC {INPUT_SHAPE}   classes: {nc}")

    # labels.txt from the training run is the source of truth for the firmware class order.
    class_names: List[str] = find_training_labels(weights) or []
    if class_names and len(class_names) != nc:
        sys.exit(f"[error] labels.txt lists {len(class_names)} classes but the checkpoint has {nc} outputs.")

    calib = None
    if mode in ("INT8", "BOTH"):
        split_key = "val" if cfg.get("val") else "train" if cfg.get("train") else None
        if split_key is None:
            sys.exit("[error] config.yaml has no 'val' or 'train' split for calibration.")
        calib_dir = resolve_dataset_dir(config_path, cfg, split_key)
        try:
            calib_classes = list_classes(calib_dir)
            paths, labels = index_split(calib_dir, calib_classes)
        except ValueError as error:
            sys.exit(f"[error] {error}")
        if class_names and calib_classes != class_names:
            sys.exit(f"[error] Class folders in {calib_dir} do not match the run's labels.txt.\n"
                     f"  model: {class_names}\n  data : {calib_classes}")
        if len(calib_classes) != nc:
            sys.exit(f"[error] Checkpoint has {nc} classes but {calib_dir} has {len(calib_classes)} class folders.")
        class_names = class_names or calib_classes
        print(f"\nExtracting MFCC calibration features from {calib_dir} ...")
        try:
            check_wavs(paths)
        except ValueError as error:
            sys.exit(f"[error] {error}")
        calib = balanced_feature_samples(paths, labels, nc, args.calib_num)
        if len(calib) < MIN_CALIB_SAMPLES:
            sys.exit(f"[error] Not enough calibration clips in {calib_dir} "
                     f"(found {len(calib)}, need at least {MIN_CALIB_SAMPLES}).")
        print(f"  Using {len(calib)} class-balanced clips (~{len(calib) // nc} per class)")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    outputs: List[Path] = []
    if mode in ("FP32", "BOTH"):
        outputs.append(convert_fp32(tf, model, MODEL_DIR / f"{OUTPUT_STEM}_FP32.tflite"))
    if mode in ("INT8", "BOTH"):
        outputs.append(convert_int8(tf, model, calib, MODEL_DIR / f"{OUTPUT_STEM}_INT8.tflite"))

    print("\nVerifying converted models ...")
    for path in outputs:
        verify_tflite(tf, path, INPUT_SHAPE, nc)
    labels_path = MODEL_DIR / "labels.txt"
    if class_names:
        print(f"    #define MODEL_NUM_CLASSES  {nc}")
        print("    #define KWS_CLASS_NAMES    { " + ", ".join(f'"{c}"' for c in class_names) + " }")
        labels_path.write_text("\n".join(class_names) + "\n", encoding="utf-8")
        print(f"  Class order written to {labels_path}")
    elif labels_path.exists():
        labels_path.unlink()  # a stale file would mislabel the new models
        print(f"  Class names unknown (no run labels.txt); removed stale {labels_path}")

    print("\n" + "=" * 64)
    print(f"Done. Models saved in: {MODEL_DIR}")
    print("=" * 64)


if __name__ == "__main__":
    main()
