# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause
"""Download RNNoise model artifacts for this project.

Pipeline:
    1. INT8: download rnnoise_INT8.tflite directly from Arm ML-zoo over HTTPS
       (no git or git-lfs needed).

Usage:
    python download_model.py                 # fetch INT8 model (default)
    python download_model.py --force         # overwrite existing artifacts
"""
from __future__ import annotations

import argparse
import contextlib
import sys
import threading
import time
import urllib.request
from pathlib import Path

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False

# Paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

MODEL_INT8 = MODEL_DIR / "rnnoise_INT8.tflite"

# Arm ML-zoo INT8 source (GitHub /raw/ resolves the Git LFS object)
ARM_MODEL_URL = (
    "https://github.com/ARM-software/ML-zoo/raw/master/"
    "models/noise_suppression/RNNoise/tflite_int8/rnnoise_INT8.tflite"
)

EXPECTED_INT8_SIZE = 113_472


@contextlib.contextmanager
def spinner(msg: str):
    """Show a lightweight spinner while a blocking operation runs."""
    stop = threading.Event()
    chars = "|/-\\"
    t0 = time.time()

    def _spin() -> None:
        i = 0
        while not stop.is_set():
            elapsed = time.time() - t0
            sys.stdout.write(
                f"\r  {chars[i % len(chars)]} {msg} ... {elapsed:5.1f}s")
            sys.stdout.flush()
            i += 1
            stop.wait(0.1)

    th = threading.Thread(target=_spin, daemon=True)
    th.start()
    try:
        yield
    finally:
        stop.set()
        th.join()
        elapsed = time.time() - t0
        sys.stdout.write(f"\r  + {msg} ... done ({elapsed:.1f}s)\n")
        sys.stdout.flush()


def _verify_int8(path: Path) -> bool:
    """Return True if path matches the expected Arm INT8 model size."""
    if not path.exists():
        print(f"  [-] Not present: {path}")
        return False
    size = path.stat().st_size
    if size != EXPECTED_INT8_SIZE:
        print(
            f"  [!] Size mismatch: got {size} B, expected {EXPECTED_INT8_SIZE} B")
        if size < 1024:
            print("      Looks like a Git-LFS pointer file, not the model.")
        return False
    return True
# -----------------------------------------------------------------------------
# INT8 flow
# -----------------------------------------------------------------------------


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with spinner(f"downloading {dest.name}"):
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 16):
                f.write(chunk)
    tmp.replace(dest)


def _prepare_int8(force: bool) -> int:
    if MODEL_INT8.exists() and not force and _verify_int8(MODEL_INT8):
        print("  INT8 model already present.")
        return 0

    print("[int8 1/2] Downloading INT8 model from Arm ML-zoo...")
    try:
        _download(ARM_MODEL_URL, MODEL_INT8)
    except OSError as e:
        print(f"\n  [!] Download failed: {e}. Check network/proxy.")
        MODEL_INT8.with_suffix(".tflite.part").unlink(missing_ok=True)
        return 2

    print("[int8 2/2] Checking downloaded file...")
    if not _verify_int8(MODEL_INT8):
        MODEL_INT8.unlink(missing_ok=True)
        print("  INT8 download finished but verification FAILED.")
        return 2
    print("  INT8 model ready.")
    return 0


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch the RNNoise INT8 model artifact.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download or regenerate even if valid artifacts already exist.",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("  RNNoise model download / build")
    print("=" * 72)
    print(f"  INT8 target   : {MODEL_INT8}")
    print(f"  INT8 source   : {ARM_MODEL_URL}")
    print()

    status = 0

    s = _prepare_int8(force=args.force)
    if s != 0:
        status = s

    print()
    if status == 0:
        print("Done.")
    else:
        print("Completed with errors.")
    return status


if __name__ == "__main__":
    sys.exit(main())
