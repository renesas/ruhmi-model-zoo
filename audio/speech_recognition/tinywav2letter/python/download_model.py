# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause
"""Download TinyWav2Letter model artifacts from ARM ML-zoo and generate FP32 TFLite.

Sources:
  - pruned_tiny_wav2letter (SavedModel format) — ARM ML-zoo (Apache-2.0)
  - tiny_wav2letter_pruned_int8.tflite (pruned INT8 model) — ARM ML-zoo (Apache-2.0)
  Training data (per Arm): LibriSpeech (CC BY 4.0) and Fluent Speech Commands
  (academic, non-commercial use only). No dataset is downloaded by this script.

Pipeline:
  1. Download tiny_wav2letter_pruned_int8.tflite to model/ over HTTPS (no git/git-lfs)
  2. Download SavedModel files of pruned_tiny_wav2letter to model/
  3. Convert SavedModel to FP32 TFLite (via tf.lite.TFLiteConverter.from_saved_model)

Usage:
    python download_model.py
    python download_model.py --mode fp32
    python download_model.py --mode int8
    python download_model.py --mode both
"""

import argparse
import os
import sys
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# GitHub /raw/ resolves the Git LFS objects, so no clone is needed.
RAW_URL = "https://github.com/ARM-software/ML-zoo/raw/master/"
SPARSE_DIR = "models/speech_recognition/tiny_wav2letter/tflite_pruned_int8"
REPO_SAVED_MODEL = f"{SPARSE_DIR}/recreate_code/saved_models/pruned_tiny_wav2letter"
REPO_INT8 = f"{SPARSE_DIR}/tiny_wav2letter_pruned_int8.tflite"
SAVED_MODEL_FILES = [
    "saved_model.pb",
    "variables/variables.index",
    "variables/variables.data-00000-of-00001",
]


def _download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    print(f"  Downloading {os.path.basename(dest)} ...")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    if os.path.getsize(tmp) < 1024 and open(tmp, "rb").read(64).startswith(b"version https://git-lfs"):
        os.remove(tmp)
        sys.exit(f"ERROR: got a Git LFS pointer instead of the file: {url}")
    os.replace(tmp, dest)
    print(f"  Saved {dest} ({os.path.getsize(dest) / 1e6:.2f} MB)")


def ensure_artifacts(mode: str) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)

    dest_saved_model = os.path.join(MODEL_DIR, "pruned_tiny_wav2letter")
    dest_int8 = os.path.join(MODEL_DIR, "tiny_wav2letter_pruned_int8.tflite")

    if mode in ("fp32", "both") and not os.path.isfile(
            os.path.join(dest_saved_model, "variables", SAVED_MODEL_FILES[-1])):
        print("\nDownloading pruned_tiny_wav2letter SavedModel from Arm ML-zoo ...")
        for rel in SAVED_MODEL_FILES:
            _download(f"{RAW_URL}{REPO_SAVED_MODEL}/{rel}", os.path.join(dest_saved_model, *rel.split("/")))
    if mode in ("int8", "both") and not os.path.isfile(dest_int8):
        print("\nDownloading INT8 model from Arm ML-zoo ...")
        _download(f"{RAW_URL}{REPO_INT8}", dest_int8)


def convert_fp32() -> str:
    import tensorflow as tf

    saved_model_dir = os.path.join(MODEL_DIR, "pruned_tiny_wav2letter")
    fp32_out = os.path.join(MODEL_DIR, "tiny_wav2letter_pruned_fp32.tflite")

    if not os.path.isdir(saved_model_dir):
        sys.exit(f"ERROR: SavedModel directory not found: {saved_model_dir}")

    print("\nLoading SavedModel as Keras model ...")
    model = tf.keras.models.load_model(saved_model_dir)

    # Wrap with fixed input shape (1, 296, 39) for TFLite export
    static_in = tf.keras.layers.Input((296, 39), batch_size=1)
    static_model = tf.keras.models.Model(
        inputs=[static_in], outputs=[model.call(static_in)]
    )

    print("Converting to FP32 TFLite ...")
    converter = tf.lite.TFLiteConverter.from_keras_model(static_model)
    tflite_bytes = converter.convert()

    with open(fp32_out, "wb") as f:
        f.write(tflite_bytes)
    print(f"  FP32 TFLite saved: {fp32_out} ({len(tflite_bytes) / 1e6:.2f} MB)")
    return fp32_out


def main():
    parser = argparse.ArgumentParser(
        description="Download TinyWav2Letter artifacts and generate FP32 TFLite."
    )
    parser.add_argument(
        "--mode",
        type=str.lower,
        choices=["fp32", "int8", "both"],
        default="both",
        help="Select outputs: fp32, int8, or both (default: both).",
    )
    args = parser.parse_args()

    try:
        ensure_artifacts(args.mode)
    except OSError as e:
        sys.exit(f"ERROR: download failed: {e}. Check the network/proxy and re-run.")

    if args.mode in ["fp32", "both"]:
        convert_fp32()
    elif args.mode == "int8":
        print("\nINT8 mode selected: using downloaded tiny_wav2letter_pruned_int8.tflite as-is.")

    print("\nDone. Files in model/:")
    for name in sorted(os.listdir(MODEL_DIR)):
        p = os.path.join(MODEL_DIR, name)
        if os.path.isdir(p):
            print(f"  {name}/ (SavedModel directory)")
        else:
            print(f"  {name}  ({os.path.getsize(p) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
