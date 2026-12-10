#!/usr/bin/env python3
# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause

"""Download DeepLabV3 257x257 FP32 TFLite and export full INT8 TFLite.

Model: DeepLabV3 (MobileNetV2 backbone + ASPP head), TensorFlow Lite Task
Library hosted export.
  - Input: 257x257x3, float32 pixels normalized to [-1, 1]
    (per the model's own embedded metadata: NormalizationOptions mean=127.5,
    std=127.5 -- verified against the model's TFLITE_METADATA flatbuffer).
  - Output: 257x257x21 per-class scores (Pascal VOC, 21 classes incl. background)

Outputs (mode int8/all):
  - model/deeplabv3_257_int8.tflite         full-integer INT8 model (257x257x21 output)
  - model/deeplabv3_257_int8_logits.tflite  same INT8 model without the final 33->257 resize
                                            (33x33x21 output); compile this one for the Ethos-U55 NPU

Usage:
    python download_model.py
    python download_model.py --mode fp32
    python download_model.py --mode int8 --calib-dir /path/to/JPEGImages --calib-num 500
"""

import argparse
import os
import sys
import urllib.request
from pathlib import Path
from typing import List, Optional

import numpy as np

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
FP32_MODEL = MODEL_DIR / "deeplabv3_257_fp32.tflite"
INT8_MODEL = MODEL_DIR / "deeplabv3_257_int8.tflite"
INT8_LOGITS_MODEL = MODEL_DIR / "deeplabv3_257_int8_logits.tflite"  # NPU deployment model (33x33x21 output)

MODEL_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/models/tflite/"
    "task_library/image_segmentation/rpi/lite-model_deeplabv3_1_metadata_2.tflite"
)

VOC_LOCAL = BASE_DIR / "Datasets" / "VOCdevkit" / "VOC2012" / "JPEGImages"

SYNTHETIC_CALIB_WARNING = (
    "[WARNING] No calibration dataset given (--calib-dir). Calibrating INT8 on random synthetic data.\n"
    "          The INT8 model will run, but its accuracy will be noticeably lower than with real data.\n"
    "          Use it for flow testing and latency/memory measurement only; for deployment pass\n"
    "          --calib-dir /path/to/VOCdevkit/VOC2012/JPEGImages."
)


# ──────────────────────────────────────────────────────────────────────────────
# 1. FP32 download
# ──────────────────────────────────────────────────────────────────────────────
def _download_with_progress(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest``, showing a tqdm progress bar when available."""
    print(f"Downloading {url}\n         -> {dest} ...")
    dest.parent.mkdir(parents=True, exist_ok=True)

    if _HAS_TQDM:
        class _Reporter:
            def __init__(self):
                self.pbar = None

            def __call__(self, block_num, block_size, total_size):
                if self.pbar is None:
                    self.pbar = tqdm(total=total_size, unit="B", unit_scale=True, desc="  download")
                downloaded = block_num * block_size
                self.pbar.update(min(block_size, max(0, total_size - self.pbar.n)))
                if downloaded >= total_size:
                    self.pbar.close()

        urllib.request.urlretrieve(url, str(dest), reporthook=_Reporter())
        return

    def _report(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            print(f"\r  {downloaded/1e6:.1f} / {total_size/1e6:.1f} MB", end="")
        else:
            print(f"\r  {downloaded/1e6:.1f} MB", end="")

    urllib.request.urlretrieve(url, str(dest), reporthook=_report)
    print()


def _list_images(folder: Path, need: Optional[int]) -> List[Path]:
    """Recursively list up to ``need`` image files under ``folder`` (all if ``need`` is None)."""
    if not folder.is_dir():
        return []
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    out: List[Path] = []
    with Spinner(f"Scanning {folder.name} for calibration images"):
        for root, _, files in os.walk(folder):
            for name in sorted(files):
                p = Path(root) / name
                if p.suffix.lower() in exts:
                    out.append(p)
                    if need is not None and len(out) >= need:
                        return out
    return out


def _resolve_default_calib_dir() -> Optional[Path]:
    """Return the local VOC JPEGImages directory (python/Datasets/...), if it exists."""
    if VOC_LOCAL.is_dir():
        return VOC_LOCAL
    return None


def download_fp32(force: bool = False) -> Path:
    """Download the FP32 TFLite model, skipping if it already exists (unless ``force``)."""
    if FP32_MODEL.exists() and not force:
        size_mb = FP32_MODEL.stat().st_size / (1024 * 1024)
        print(f"[OK] FP32 model already exists: {FP32_MODEL} ({size_mb:.2f} MB)")
        return FP32_MODEL

    _download_with_progress(MODEL_URL, FP32_MODEL)
    size_mb = FP32_MODEL.stat().st_size / (1024 * 1024)
    print(f"[OK] Downloaded FP32 model: {FP32_MODEL} ({size_mb:.2f} MB)")
    return FP32_MODEL


# ──────────────────────────────────────────────────────────────────────────────
# 2. INT8 quantization (full-integer, calibrated)
# ──────────────────────────────────────────────────────────────────────────────
def quantize_fp32_to_int8(
    model_path: Path,
    output_path: Path,
    calib_dir: Optional[Path],
    num_samples: Optional[int],
    calib_dir_explicit: bool = False,
) -> Path:
    """Full-integer post-training quantize ``model_path`` to INT8, calibrated on
    ``calib_dir`` images (or deterministic random data if unavailable).

    Calibration samples are normalized to [-1, 1] to match the FP32 model's
    own NormalizationOptions metadata (mean=127.5, std=127.5).
    """
    try:
        import cv2
        import tensorflow as tf
        from tensorflow.lite.python.optimize import calibrator
    except ImportError as exc:
        raise RuntimeError(
            "This script requires tensorflow and opencv-python in the active environment."
        ) from exc

    print("[step] Quantizing FP32 -> full INT8 TFLite ...")
    model_content = model_path.read_bytes()

    with Spinner("Probing model input shape"):
        probe = tf.lite.Interpreter(model_content=model_content)
        probe.allocate_tensors()
    input_details = probe.get_input_details()
    input_shape = input_details[0]["shape"]
    in_h, in_w = int(input_shape[1]), int(input_shape[2])

    image_paths: List[Path] = []
    if calib_dir is not None:
        need = None if num_samples is None else max(1, num_samples)
        image_paths = _list_images(calib_dir, need)

    if image_paths:
        print(f"[step] Using calibration images from {calib_dir} ({len(image_paths)} samples)")
    elif calib_dir is not None and calib_dir_explicit:
        raise FileNotFoundError(f"No calibration images found in {calib_dir}")
    else:
        print(SYNTHETIC_CALIB_WARNING)

    random_count = 100 if num_samples is None else max(1, num_samples)

    def representative_dataset():
        rng = np.random.default_rng(0)

        if image_paths:
            import cv2

            for p in _progress(image_paths, desc="  calibrating", unit="img"):
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
                # Model metadata specifies NormalizationOptions(mean=127.5, std=127.5),
                # i.e. the graph expects pixels scaled to [-1, 1].
                arr = resized.astype(np.float32) / 127.5 - 1.0
                yield [arr[np.newaxis, ...]]
            return

        for _ in _progress(range(random_count), desc="  calibrating (random)", unit="sample"):
            batch = []
            for d in input_details:
                shape = [int(x) if int(x) > 0 else 1 for x in d["shape"]]
                dtype = d["dtype"]
                if dtype == np.float32:
                    # Match NormalizationOptions(mean=127.5, std=127.5): range [-1, 1].
                    arr = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
                else:
                    arr = np.zeros(shape, dtype=dtype)
                batch.append(arr)
            yield batch

    cal = calibrator.Calibrator(model_content)
    quantized = cal.calibrate_and_quantize(
        representative_dataset,
        input_type=tf.int8,
        output_type=tf.int8,
        allow_float=False,
        activations_type=tf.int8,
        bias_type=tf.int32,
        resize_input=True,
        disable_per_channel=False,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(quantized)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Wrote INT8 model: {output_path} ({size_mb:.2f} MB)")
    return output_path


# ──────────────────────────────────────────────────────────────────────────────
# 3. NPU deployment model: drop the final 33x33 -> 257x257 RESIZE_BILINEAR
# ──────────────────────────────────────────────────────────────────────────────
def export_logits_model(int8_path: Path, output_path: Path) -> Path:
    """Write a copy of the INT8 model whose graph output is the 33x33x21 logits.

    The final op upsamples the logits 33x33 -> 257x257 (align_corners, factor 8); for deployment this
    upsampling is performed together with the argmax in the postprocessing (embedded_c/postprocessing.c).

    The edit is done in place on the flatbuffer bytes (operator count - 1, graph output index -> the resize
    input); every other byte, including all weights and quantisation parameters, is unchanged, so the result
    is identical for every TensorFlow / flatbuffers version.
    """
    from tensorflow.lite.python import schema_py_generated as schema

    data = bytearray(int8_path.read_bytes())
    model = schema.Model.GetRootAsModel(data, 0)
    if model.SubgraphsLength() != 1:
        raise RuntimeError("Expected a single-subgraph model")
    graph = model.Subgraphs(0)
    count = graph.OperatorsLength()
    last = graph.Operators(count - 1)
    code = model.OperatorCodes(last.OpcodeIndex())
    opcode = max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
    if opcode != schema.BuiltinOperator.RESIZE_BILINEAR:
        raise RuntimeError("Last operator is not RESIZE_BILINEAR; model already converted?")
    options = schema.ResizeBilinearOptions()
    table = last.BuiltinOptions()
    options.Init(table.Bytes, table.Pos)
    source, result = last.Inputs(0), last.Outputs(0)
    if (not options.AlignCorners() or options.HalfPixelCenters()
            or list(graph.Tensors(source).ShapeAsNumpy()) != [1, 33, 33, 21]
            or list(graph.Tensors(result).ShapeAsNumpy()) != [1, 257, 257, 21]
            or graph.OutputsLength() != 1 or graph.Outputs(0) != result):
        raise RuntimeError("Unexpected final RESIZE_BILINEAR; refusing to modify the model")

    def vector_start(slot: int) -> int:  # first element of a SubGraph vector field
        offset = graph._tab.Offset(slot)
        return graph._tab.Vector(offset)

    operators, outputs = vector_start(10), vector_start(8)  # SubGraph.operators / SubGraph.outputs
    struct_count = int.from_bytes(data[operators - 4:operators], "little")
    if struct_count != count:
        raise RuntimeError("Unexpected operator vector layout")
    data[operators - 4:operators] = (count - 1).to_bytes(4, "little")
    data[outputs:outputs + 4] = int(source).to_bytes(4, "little", signed=True)

    output_path.write_bytes(bytes(data))
    print(f"[OK] Wrote NPU logits model: {output_path} (output {graph.Tensors(source).Name().decode()} 1x33x33x21)")
    return output_path


# ──────────────────────────────────────────────────────────────────────────────
# 4. CLI
# ──────────────────────────────────────────────────────────────────────────────
def _parse_calib_num(raw_value: str) -> Optional[int]:
    """Parse ``--calib-num`` as either an integer count or ``all``."""
    value = str(raw_value).strip().lower()
    if value in ("", "all"):
        return None
    try:
        parsed = int(value)
    except ValueError as exc:  # pragma: no cover - argparse handles the final error message
        raise argparse.ArgumentTypeError("--calib-num must be an integer or 'all'") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("--calib-num must be a positive integer or 'all'")
    return parsed


def parse_args():
    """Parse command-line arguments for the download/quantize pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        type=str.lower,
        choices=["fp32", "int8", "all"],
        default="all",
        help="fp32=download only, int8=download+quantize, all=same as int8",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download FP32 model even if it already exists.",
    )
    parser.add_argument(
        "--calib-dir",
        type=str,
        default=None,
        help="Directory with calibration images (must contain images, error otherwise). "
        "If omitted, the script tries python/Datasets/VOCdevkit/VOC2012/JPEGImages and otherwise uses synthetic data.",
    )
    parser.add_argument(
        "--calib-num",
        type=_parse_calib_num,
        default=1000,
        help="Representative sample count or 'all' (use all available calibration images).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    calib_dir = None
    if args.mode in ("int8", "all"):
        if args.calib_dir:
            calib_dir = Path(args.calib_dir).expanduser().resolve()
            if not _list_images(calib_dir, 1):
                raise FileNotFoundError(f"No calibration images found in {calib_dir}")
            if INT8_MODEL.exists():
                print("[INFO] rebuilding INT8 with real calibration data")
        else:
            calib_dir = _resolve_default_calib_dir()

    fp32_path = download_fp32(force=args.force_download)
    if args.mode in ("int8", "all"):
        if calib_dir is None:
            print("[warn] No default VOC calibration directory found.")
        else:
            print(f"[info] Calibration directory: {calib_dir}")

        quantize_fp32_to_int8(
            fp32_path,
            INT8_MODEL,
            calib_dir=calib_dir,
            num_samples=args.calib_num,
            calib_dir_explicit=bool(args.calib_dir),
        )
        export_logits_model(INT8_MODEL, INT8_LOGITS_MODEL)

    print("[DONE] Pipeline completed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
