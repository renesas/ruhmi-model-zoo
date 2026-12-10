# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause
#
# The pre-trained VWW model (vww_96.h5) is from the MLCommons Tiny benchmark:
#   https://github.com/mlcommons/tiny
# The model is licensed under the Apache License, Version 2.0.
#
# Calibration dataset: COCO val2014 (person/notperson subset), user-provided.
# COCO annotations are licensed under CC BY 4.0; the images are Flickr images
# subject to the Flickr Terms of Use and their individual licences.
# See https://cocodataset.org/#termsofuse for details.
# This script does not download COCO; pass a local copy with --calib-dir or
# --coco-dir / --coco-ann.
"""
Download the Visual Wake Words (VWW) pre-trained model from MLCommons Tiny and
convert it to TFLite (FP32 and/or INT8).

The H5 model is downloaded automatically from:
  https://github.com/mlcommons/tiny/blob/master/benchmark/training/visual_wake_words/trained_models/vww_96.h5

INT8 quantization uses a VWW calibration dataset (person + notperson images
derived from COCO val2014) that you provide locally:
  1. --calib-dir pointing to an existing VWW dataset (person/ + notperson/)
     → use it
  2. otherwise, --coco-dir (COCO val2014 images) and --coco-ann
     (instances_val2014.json) → create the VWW subset in --calib-dir
  3. nothing given → INT8 calibrated on random synthetic data (warning;
     noticeably lower accuracy). A path that is given but unusable is an error.

Outputs (in model/):
  vww_96_FP32.tflite  — float32 model
  vww_96_INT8.tflite  — fully int8 quantised model (input/output int8)

Usage:
  python download_model.py --calib-dir /path/to/vww_coco_val2014       # FP32 + INT8
  python download_model.py --mode fp32                                 # FP32 only
  python download_model.py --mode int8 --coco-dir /path/to/coco/val2014 \
      --coco-ann /path/to/coco/annotations/instances_val2014.json
  python download_model.py --calib-dir /path/to/vww_coco_val2014 --calib-num 500
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import urllib.request

import h5py
import numpy as np

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR   = os.path.join(SCRIPT_DIR, "model")
FP32_OUT     = os.path.join(OUTPUT_DIR, "vww_96_FP32.tflite")
INT8_OUT     = os.path.join(OUTPUT_DIR, "vww_96_INT8.tflite")

DEFAULT_VWW_DIR    = os.path.join(OUTPUT_DIR, "vww_coco_val2014")

MODEL_URL      = (
    "https://github.com/mlcommons/tiny/raw/refs/heads/master/"
    "benchmark/training/visual_wake_words/trained_models/vww_96.h5"
)

INPUT_SIZE     = 96
MIN_AREA_RATIO = 0.005   # minimum bbox-area / image-area to count as "person"

SYNTHETIC_CALIB_WARNING = (
    "[WARNING] No calibration dataset given (--calib-dir). Calibrating INT8 on random synthetic data.\n"
    "          The INT8 model will run, but its accuracy will be noticeably lower than with real data.\n"
    "          Use it for flow testing and latency/memory measurement only; for deployment pass\n"
    "          --calib-dir /path/to/vww_coco_val2014 (or --coco-dir/--coco-ann)."
)


# ──────────────────────────────────────────────────────────────────────────────
# Download helper
# ──────────────────────────────────────────────────────────────────────────────
def _download_with_progress(url: str, dest: str) -> None:
    print(f"Downloading {url}\n         → {dest} ...")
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


# ──────────────────────────────────────────────────────────────────────────────
# Model download + Keras 3 patch
# ──────────────────────────────────────────────────────────────────────────────
def download_h5(dest_dir: str) -> str:
    """Download vww_96.h5 from MLCommons Tiny (Apache 2.0) if not present."""
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, "vww_96.h5")
    if os.path.isfile(dest):
        size_mb = os.path.getsize(dest) / 1e6
        print(f"  Model already exists: {dest} ({size_mb:.1f} MB) — skipping.")
        return dest
    _download_with_progress(MODEL_URL, dest)
    print(f"  Saved → {dest} ({os.path.getsize(dest)/1e6:.1f} MB)")
    return dest


def patch_h5(src_path: str) -> str:
    """
    Patch the H5 for Keras 3 compatibility.
    Older Keras saved 'groups' in DepthwiseConv2D config; Keras 3.x rejects it.
    Returns path to a patched temp copy (the caller removes it).
    """
    fd, patched = tempfile.mkstemp(suffix=".h5", prefix="vww_96_patched_")
    os.close(fd)
    shutil.copy2(src_path, patched)
    with h5py.File(patched, "r+") as f:
        raw = f.attrs["model_config"]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        config = json.loads(raw)

        def _strip(obj):
            if isinstance(obj, dict):
                if obj.get("class_name") == "DepthwiseConv2D":
                    obj.get("config", {}).pop("groups", None)
                for v in obj.values():
                    _strip(v)
            elif isinstance(obj, list):
                for v in obj:
                    _strip(v)

        _strip(config)
        f.attrs["model_config"] = json.dumps(config)
    print(f"  Patched H5 (Keras 3 compat) → {patched}")
    return patched


# ──────────────────────────────────────────────────────────────────────────────
# VWW dataset (derived from user-provided COCO val2014)
# ──────────────────────────────────────────────────────────────────────────────
def _count_images(d: str) -> int:
    if not os.path.isdir(d):
        return 0
    return sum(1 for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))


def _find_annotations(val2014_dir: str):
    candidates = [
        os.path.join(val2014_dir, "..", "annotations", "instances_val2014.json"),
    ]
    for c in candidates:
        p = os.path.normpath(c)
        if os.path.isfile(p):
            return p
    return None


def _link_or_copy(src: str, dst: str) -> None:
    """Symlink to save disk space; fall back to a copy where symlinks are unavailable."""
    if os.path.lexists(dst):
        return
    try:
        os.symlink(os.path.abspath(src), dst)
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)


def _build_vww_subset(val2014_dir: str, ann_path: str, output_dir: str) -> str:
    """
    Split COCO val2014 into person/ and notperson/ subdirectories.
    Images are symlinked (or copied if symlinks are unavailable) at original resolution.
    """
    print(f"  Loading annotations from {ann_path} ...")
    with open(ann_path) as f:
        coco = json.load(f)
    print(f"    {len(coco['images'])} images, {len(coco['annotations'])} annotations")

    person_cat_ids = {c["id"] for c in coco["categories"] if c["name"] == "person"}
    img_dims = {img["id"]: (img["width"], img["height"]) for img in coco["images"]}

    person_ids = set()
    for ann in coco["annotations"]:
        if ann["category_id"] not in person_cat_ids or ann.get("iscrowd", 0):
            continue
        iid = ann["image_id"]
        if iid in person_ids:
            continue
        w, h = img_dims.get(iid, (1, 1))
        bbox = ann["bbox"]
        if (bbox[2] * bbox[3]) / (w * h) >= MIN_AREA_RATIO:
            person_ids.add(iid)

    person_dir    = os.path.join(output_dir, "person")
    notperson_dir = os.path.join(output_dir, "notperson")
    os.makedirs(person_dir, exist_ok=True)
    os.makedirs(notperson_dir, exist_ok=True)

    n_p = n_np = n_skip = 0
    items = list(enumerate(coco["images"]))
    iterator = tqdm(items, desc="  creating VWW subset", unit="img") if _HAS_TQDM else items
    for idx, img_info in iterator:
        src = os.path.join(val2014_dir, img_info["file_name"])
        if not os.path.isfile(src):
            n_skip += 1
            continue
        if img_info["id"] in person_ids:
            _link_or_copy(src, os.path.join(person_dir, img_info["file_name"]))
            n_p += 1
        else:
            _link_or_copy(src, os.path.join(notperson_dir, img_info["file_name"]))
            n_np += 1
        if not _HAS_TQDM and (idx + 1) % 2000 == 0:
            print(f"    {idx+1}/{len(items)} ...")

    with open(os.path.join(output_dir, "labels.txt"), "w") as f:
        f.write("notperson\nperson\n")

    print(f"  VWW subset created: {n_p} person, {n_np} notperson, {n_skip} skipped")
    return output_dir


def ensure_vww_dataset(vww_dir: str, val2014_dir: str = None, ann_path: str = None):
    """
    Return the VWW calibration dataset dir (person/ + notperson/), or None.

    The dataset is derived from a local, user-provided COCO val2014 copy
    (annotations CC BY 4.0; images subject to Flickr terms, see
    cocodataset.org/#termsofuse). Nothing is downloaded.

    Priority:
      1. VWW subset already present in vww_dir  → use it
      2. COCO val2014 images + annotations given  → create subset in vww_dir
      3. Otherwise  → None
    """
    n_person    = _count_images(os.path.join(vww_dir, "person"))
    n_notperson = _count_images(os.path.join(vww_dir, "notperson"))
    if n_person > 0 and n_notperson > 0:
        print(f"  VWW dataset found: {vww_dir}")
        print(f"    person: {n_person}, notperson: {n_notperson}")
        return vww_dir

    print(f"  VWW dataset not found at {vww_dir}")

    if not val2014_dir or _count_images(val2014_dir) == 0:
        return None
    ann_path = ann_path or _find_annotations(val2014_dir)
    if not ann_path or not os.path.isfile(ann_path):
        sys.exit("[ERROR] COCO annotations (instances_val2014.json) not found. "
                 "Pass them with --coco-ann.")

    print(f"  Using annotations: {ann_path}")
    print(f"  Creating VWW subset at {vww_dir} ...")
    _build_vww_subset(val2014_dir, ann_path, vww_dir)
    return vww_dir


# ──────────────────────────────────────────────────────────────────────────────
# Calibration dataset generator
# ──────────────────────────────────────────────────────────────────────────────
def build_representative_dataset(vww_dir: str, num_samples: int, img_size: int):
    """
    Return a generator function that yields float32 [0, 1] images from the
    VWW dataset, balanced across person/ and notperson/. If ``vww_dir`` is
    None, random uint8 images go through the same preprocessing instead.
    """
    from PIL import Image as PILImage

    def _collect(d: str, n: int):
        paths = sorted(
            os.path.join(d, f)
            for f in os.listdir(d)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        step = max(1, len(paths) // n)
        return paths[::step][:n]

    half     = num_samples // 2
    if vww_dir is None:
        rng = np.random.default_rng(0)
        selected = [
            PILImage.fromarray(rng.integers(0, 256, (img_size, img_size, 3), dtype=np.uint8))
            for _ in range(num_samples)
        ]
        print(f"  Calibration: {len(selected)} synthetic images")
    else:
        selected = (
            _collect(os.path.join(vww_dir, "person"),    half) +
            _collect(os.path.join(vww_dir, "notperson"), num_samples - half)
        )
        print(f"  Calibration: {len(selected)} images ({half} person + {num_samples - half} notperson)")

    def gen():
        items = tqdm(selected, desc="  calibrating", unit="img") if _HAS_TQDM else selected
        for p in items:
            img = p if isinstance(p, PILImage.Image) else PILImage.open(p)
            img = img.convert("RGB").resize((img_size, img_size), PILImage.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            yield [arr[np.newaxis, ...]]

    return gen


# ──────────────────────────────────────────────────────────────────────────────
# TFLite conversion
# ──────────────────────────────────────────────────────────────────────────────
def convert_fp32(model, output_path: str) -> None:
    import tensorflow as tf
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    buf = converter.convert()
    with open(output_path, "wb") as f:
        f.write(buf)
    print(f"  FP32 TFLite saved: {output_path}  ({len(buf)/1024:.1f} KB)")


def convert_int8(model, output_path: str, rep_gen) -> None:
    import tensorflow as tf
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type  = tf.int8
    converter.inference_output_type = tf.int8
    buf = converter.convert()
    with open(output_path, "wb") as f:
        f.write(buf)
    print(f"  INT8 TFLite saved: {output_path}  ({len(buf)/1024:.1f} KB)")


def verify_tflite(path: str, tag: str) -> None:
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    print(f"  [{tag}] input  → shape={list(inp['shape'])}, dtype={inp['dtype'].__name__}")
    print(f"  [{tag}] output → shape={list(out['shape'])}, dtype={out['dtype'].__name__}")
    if inp["dtype"] != np.float32:
        s, z = inp["quantization"]
        print(f"  [{tag}] input  quant: scale={s:.6f}, zero_point={z}")
    if out["dtype"] != np.float32:
        s, z = out["quantization"]
        print(f"  [{tag}] output quant: scale={s:.6f}, zero_point={z}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Download VWW model from MLCommons Tiny & convert to TFLite."
    )
    parser.add_argument(
        "--mode",
        type=str.lower,
        choices=["fp32", "int8", "both"],
        default="both",
        help="Export mode: fp32 (FP32 only), int8 (INT8 only), both (default).",
    )
    parser.add_argument(
        "--calib-num",
        type=int,
        default=1000,
        help="Number of calibration images for INT8 quantization (default: 1000).",
    )
    parser.add_argument(
        "--calib-dir",
        type=str,
        default=None,
        help=f"Path to a local VWW calibration dataset (person/ + notperson/). "
             f"If it does not exist, it is created there from --coco-dir/--coco-ann "
             f"(default: {DEFAULT_VWW_DIR}). If no dataset is given or found, INT8 "
             f"is calibrated on random synthetic data (lower accuracy).",
    )
    parser.add_argument(
        "--coco-dir",
        type=str,
        default=None,
        help="Path to a local COCO 2014 val2014 image folder, used to build the "
             "VWW subset if --calib-dir has none. Not downloaded by this script.",
    )
    parser.add_argument(
        "--coco-ann",
        type=str,
        default=None,
        help="Path to COCO instances_val2014.json (default: "
             "<coco-dir>/../annotations/instances_val2014.json).",
    )
    args = parser.parse_args()

    if args.coco_ann and not args.coco_dir and args.mode in ("int8", "both"):
        sys.exit("[ERROR] --coco-ann needs --coco-dir (COCO val2014 image folder).")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    mode = args.mode

    # ── Download + patch H5 ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Downloading VWW model (H5) from MLCommons Tiny")
    print("=" * 60)
    h5_path     = download_h5(OUTPUT_DIR)
    patched_h5  = patch_h5(h5_path)

    # ── Load Keras model ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Loading Keras model")
    print("=" * 60)
    import tensorflow as tf
    try:
        model = tf.keras.models.load_model(patched_h5)
    finally:
        os.remove(patched_h5)  # the model is fully loaded; the temp copy is no longer needed
    print(f"  Input  shape : {model.input_shape}")
    print(f"  Output shape : {model.output_shape}")
    print(f"  Parameters   : {model.count_params():,}")

    # ── Ensure VWW calibration dataset ────────────────────────────────────────
    if mode in ("int8", "both"):
        print("\n" + "=" * 60)
        print("Locating VWW calibration dataset (user-provided COCO val2014)")
        print("=" * 60)
        vww_dir = ensure_vww_dataset(args.calib_dir or DEFAULT_VWW_DIR,
                                     args.coco_dir, args.coco_ann)
        if vww_dir is None:
            if args.calib_dir or args.coco_dir:
                sys.exit("[ERROR] No usable VWW dataset in --calib-dir and no COCO "
                         "val2014 images in --coco-dir. Check the paths "
                         "(COCO is not downloaded by this script; see "
                         "https://cocodataset.org/#download).")
            print(SYNTHETIC_CALIB_WARNING)

    # ── FP32 conversion ───────────────────────────────────────────────────────
    if mode in ("fp32", "both"):
        print("\n" + "=" * 60)
        print("Converting to FP32 TFLite")
        print("=" * 60)
        convert_fp32(model, FP32_OUT)
        verify_tflite(FP32_OUT, "FP32")

    # ── INT8 conversion ───────────────────────────────────────────────────────
    if mode in ("int8", "both"):
        print("\n" + "=" * 60)
        print("Converting to INT8 TFLite (calibrating with "
              + ("VWW dataset" if vww_dir else "synthetic data") + ")")
        print("=" * 60)
        rep_gen = build_representative_dataset(vww_dir, args.calib_num, INPUT_SIZE)
        convert_int8(model, INT8_OUT, rep_gen)
        verify_tflite(INT8_OUT, "INT8")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("All done!")
    if mode in ("fp32", "both"):
        print(f"  FP32 : {FP32_OUT}")
    if mode in ("int8", "both"):
        print(f"  INT8 : {INT8_OUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
