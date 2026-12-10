#!/usr/bin/env python3
# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause

"""Download FastDepth 224x224 FP32 TFLite and export full INT8 TFLite.

Model: FastDepth (Wofk et al., ICRA 2019), MobileNet encoder + depthwise
NNConv5 decoder with additive skip connections, PINTO model-zoo entry
146_FastDepth.
  - Input: 224x224x3 RGB, float32 pixels normalized to [0, 1]
    (pixel / 255.0).
  - Output: 224x224x1 single-channel metric depth in meters (raw, not
    min/max-normalized).

Calibration data: 795-image NYU Depth V2 *train* split (model's own
training domain), user-provided via --calib-dir; the 654-image *test*
split is not used.

Usage:
    python download_model.py --calib-dir /path/to/NYUDepthV2
    python download_model.py --mode fp32
    python download_model.py --mode int8 --calib-num 300 --calib-dir /path/to/NYUDepthV2
    python download_model.py --mode int8 --calib-dir /path/to/NYUDepthV2
"""

import argparse
import os
import shutil
import sys
import tarfile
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
        self.status = ""
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def _spin(self) -> None:
        last_line_len = 0
        for ch in itertools.cycle("|/-\\"):
            if self._stop_event.is_set():
                break
            with self._lock:
                status = self.status
            line = f"\r  {self.message}... {status} {ch}" if status else f"\r  {self.message}... {ch}"
            print(line, end="", flush=True)
            last_line_len = max(last_line_len, len(line) - 1)
            time.sleep(0.1)
        print("\r" + " " * last_line_len + "\r", end="", flush=True)

    def set_status(self, status: str) -> None:
        with self._lock:
            self.status = status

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
FP32_MODEL = MODEL_DIR / "fastdepth_224x224_fp32.tflite"
INT8_MODEL = MODEL_DIR / "fastdepth_224x224_int8.tflite"

IN_H, IN_W = 224, 224

# NYU Depth V2 ground truth is Kinect-captured and capped at ~10 m; any FP32
# model output pixel above this is a boundary-artifact spike (a handful of
# NYU train images trigger these), not real depth. Calibrating on those
# spikes blows up the INT8 output tensor's min/max range and makes the
# quantization step size far coarser than necessary, so they are excluded
# from the calibration pool below.
MAX_PLAUSIBLE_DEPTH_M = 10.0

TARBALL_URL = "https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/146_FastDepth/resources.tar.gz"
TARBALL_MEMBER = "saved_model_224x224/model_float32.tflite"

NYU_DIR = BASE_DIR / "Datasets" / "NYUDepthV2"

SYNTHETIC_CALIB_WARNING = (
    "[WARNING] No calibration dataset given (--calib-dir). Calibrating INT8 on random synthetic data.\n"
    "          The resulting INT8 model gives a flat/saturated depth map (about 1.43 m everywhere), so use it\n"
    "          for flow and latency/memory tests only. Real calibration data is required for useful output:\n"
    "          pass --calib-dir /path/to/NYUDepthV2."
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


def _fetch_from_tarball(dest: Path) -> None:
    """Download the full PINTO resources.tar.gz and extract only the FP32 model."""
    tmp_tar = MODEL_DIR / "_resources.tar.gz"
    _download_with_progress(TARBALL_URL, tmp_tar)
    print(f"[step] Extracting {TARBALL_MEMBER} ...")
    with tarfile.open(tmp_tar, "r:gz") as tar:
        member = tar.getmember(TARBALL_MEMBER)
        with tar.extractfile(member) as src, open(dest, "wb") as dst:
            shutil.copyfileobj(src, dst)
    tmp_tar.unlink(missing_ok=True)


def download_fp32(force: bool = False) -> Path:
    """Obtain the FP32 TFLite model, skipping if it already exists (unless ``force``)."""
    if FP32_MODEL.exists() and not force:
        size_mb = FP32_MODEL.stat().st_size / (1024 * 1024)
        print(f"[OK] FP32 model already exists: {FP32_MODEL} ({size_mb:.2f} MB)")
        return FP32_MODEL

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("[step] Downloading FP32 model from the PINTO model zoo mirror ...")
    _fetch_from_tarball(FP32_MODEL)

    size_mb = FP32_MODEL.stat().st_size / (1024 * 1024)
    print(f"[OK] FP32 model ready: {FP32_MODEL} ({size_mb:.2f} MB)")
    return FP32_MODEL


# ──────────────────────────────────────────────────────────────────────────────
# 2. NYU Depth V2 calibration images
# ──────────────────────────────────────────────────────────────────────────────
def _nyu_train_indices(splits_path: Path) -> Optional[List[int]]:
    """Return the official 0-based NYU Depth V2 *train* split indices, if available."""
    if not splits_path.is_file():
        return None
    import scipy.io

    splits = scipy.io.loadmat(str(splits_path))
    return [int(i) - 1 for i in splits["trainNdxs"].ravel()]


def _nyu_rgb_image(h5file, index: int) -> np.ndarray:
    """Read one NYU Depth V2 RGB image (H, W, 3) uint8 at ``index`` from an open h5py.File.

    The .mat (v7.3/HDF5) stores images with MATLAB's column-major axis order,
    so h5py exposes them reversed as (N, 3, W, H); transpose back to (H, W, 3).
    """
    raw = h5file["images"][index]  # (3, W, H) uint8
    return np.transpose(raw, (2, 1, 0))


def _select_calibration_images(model_path: Path, train_idx: List[int], count: int, mat_path: Path) -> List[int]:
    """Pick ``count`` train-split indices whose FP32 output stays within
    ``MAX_PLAUSIBLE_DEPTH_M`` at every pixel.

    A handful of NYU train images make the FP32 model emit a boundary-artifact
    spike far beyond any real depth value (up to ~139 m observed, vs a ~10 m
    ground-truth sensor cap). Including one such image in the representative
    dataset forces the calibrator to size the INT8 output tensor's min/max
    range around that spike, making every other image's quantization step far
    coarser than necessary. Screening them out keeps the output scale tight.
    """
    import cv2
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    rng = np.random.default_rng(0)
    candidates = list(rng.permutation(train_idx))

    selected: List[int] = []
    skipped = 0

    import h5py

    with h5py.File(str(mat_path), "r") as f:
        with Spinner("Selecting calibration images") as spinner:
            spinner.set_status(f"0/{count} selected")
            for idx in candidates:
                if len(selected) >= count:
                    break
                rgb = _nyu_rgb_image(f, idx)
                resized = cv2.resize(rgb, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
                arr = (resized.astype(np.float32) / 255.0)[np.newaxis, ...]
                interpreter.set_tensor(inp["index"], arr)
                interpreter.invoke()
                pred = interpreter.get_tensor(out["index"])
                if float(pred.max()) > MAX_PLAUSIBLE_DEPTH_M:
                    skipped += 1
                    spinner.set_status(f"{len(selected)}/{count} selected")
                    continue
                selected.append(idx)
                spinner.set_status(f"{len(selected)}/{count} selected")

    print(f"[step] Selected {len(selected)} calibration image(s)")

    if skipped:
        print(f"[step] Skipped {skipped} train image(s) with implausible (>{MAX_PLAUSIBLE_DEPTH_M:.0f} m) FP32 output spikes")

    return selected


# ──────────────────────────────────────────────────────────────────────────────
# 3. INT8 quantization (full-integer, calibrated on NYU Depth V2 train images)
# ──────────────────────────────────────────────────────────────────────────────
def quantize_fp32_to_int8(
    model_path: Path,
    output_path: Path,
    num_samples: Optional[int],
    nyu_dir: Path = NYU_DIR,
    calib_dir_explicit: bool = False,
) -> Path:
    """Full-integer post-training quantize ``model_path`` to INT8.

    Calibration uses real NYU Depth V2 *train*-split RGB frames (the model's
    own training domain) when the dataset is available locally, normalized to
    [0, 1] to match the FP32 model's official preprocessing (pixel / 255.0).
    Falls back to deterministic random [0, 1] data otherwise.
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

    nyu_mat = nyu_dir / "nyu_depth_v2_labeled.mat"
    nyu_splits = nyu_dir / "splits.mat"

    train_idx = _nyu_train_indices(nyu_splits)
    use_nyu = train_idx is not None and nyu_mat.is_file()

    count = 300 if num_samples is None else max(1, num_samples)
    if use_nyu:
        train_idx = _select_calibration_images(model_path, train_idx, count, nyu_mat)
        print(f"[step] Calibrating on {len(train_idx)} NYU Depth V2 train-split images")
    else:
        if calib_dir_explicit:
            raise FileNotFoundError(
                f"NYU Depth V2 files not found in {nyu_dir}: "
                "expected nyu_depth_v2_labeled.mat and splits.mat"
            )
        print(f"[warn] NYU Depth V2 dataset not found under {nyu_dir}")
        print(SYNTHETIC_CALIB_WARNING)

    def representative_dataset():
        if use_nyu:
            import h5py

            with h5py.File(str(nyu_mat), "r") as f:
                for idx in _progress(train_idx, desc="  calibrating", unit="img"):
                    rgb = _nyu_rgb_image(f, idx)
                    resized = cv2.resize(rgb, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
                    arr = resized.astype(np.float32) / 255.0
                    yield [arr[np.newaxis, ...]]
            return

        rng = np.random.default_rng(0)
        for _ in _progress(range(count), desc="  calibrating (random)", unit="sample"):
            arr = rng.uniform(0.0, 1.0, size=(1, IN_H, IN_W, 3)).astype(np.float32)
            yield [arr]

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
    print(f"[step] INT8 model ready: {output_path} ({size_mb:.2f} MB)")
    return output_path


# ──────────────────────────────────────────────────────────────────────────────
# 4. CLI
# ──────────────────────────────────────────────────────────────────────────────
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
        help="Re-fetch FP32 model even if it already exists.",
    )
    parser.add_argument(
        "--calib-num",
        type=int,
        default=300,
        help="Number of NYU Depth V2 train-split images to calibrate on (default: 300).",
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help=(
            "Directory holding the NYU Depth V2 calibration files "
            "(nyu_depth_v2_labeled.mat + splits.mat). If given, both files must exist "
            "(error otherwise). If omitted, python/Datasets/NYUDepthV2 is used when present, "
            "else random synthetic calibration data."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    explicit = args.calib_dir is not None
    nyu_dir = args.calib_dir if explicit else NYU_DIR

    if explicit and args.mode in ("int8", "all"):
        if not (nyu_dir / "nyu_depth_v2_labeled.mat").is_file() or not (nyu_dir / "splits.mat").is_file():
            raise FileNotFoundError(
                f"NYU Depth V2 files not found in {nyu_dir}: "
                "expected nyu_depth_v2_labeled.mat and splits.mat"
            )
        if INT8_MODEL.exists():
            print("[INFO] rebuilding INT8 with real calibration data")

    fp32_path = download_fp32(force=args.force_download)
    int8_path: Optional[Path] = None
    if args.mode in ("int8", "all"):
        int8_path = quantize_fp32_to_int8(
            fp32_path, INT8_MODEL, num_samples=args.calib_num, nyu_dir=nyu_dir,
            calib_dir_explicit=explicit,
        )

    print("[DONE] Download Completed")
    print(f"  FP32: {fp32_path}")
    if int8_path is not None:
        print(f"  INT8: {int8_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
