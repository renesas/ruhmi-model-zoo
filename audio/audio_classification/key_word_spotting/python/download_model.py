# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause
"""
Download the KWS DS-CNN SavedModel from MLCommons Tiny and convert it to
TFLite (float32 and/or int8).

The SavedModel is downloaded from:
  https://github.com/mlcommons/tiny/tree/master/benchmark/training/
  keyword_spotting/trained_models/kws_ref_model

Int8 quantization uses a user-provided local directory of 16 kHz mono WAV
files (e.g. the Google Speech Commands v0.02 validation split, CC BY 4.0),
passed with --calib-dir.  No dataset is downloaded.  Without --calib-dir the
INT8 model is calibrated on random synthetic noise waveforms (lower accuracy;
for flow testing and latency/memory measurement only).

Outputs (in model/):
  kws_ref_model_FP32.tflite  – float32 model
  kws_ref_model_INT8.tflite  – fully int8 quantized model (input/output int8)

Usage:
  python download_model.py --calib-dir /path/to/speech_commands_val   # both
  python download_model.py --mode fp32                                # fp32 only
  python download_model.py --mode int8 --calib-dir /path/to/wavs --calib-num 500
"""

import argparse
import os
import sys
import urllib.request

import numpy as np

# TensorFlow's TFLite fallback conversion path can attempt to initialize GPU
# support even when the model is converted on CPU. Disabling CUDA here avoids
# noisy runtime failures in environments without working CUDA libraries.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

try:
    import tensorflow as tf
except Exception:
    print("TensorFlow is required to run this script. "
          "Install it with: pip install tensorflow")
    raise

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False


# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(HERE, "model")

FP32_OUT = os.path.join(OUTPUT_DIR, "kws_ref_model_FP32.tflite")
INT8_OUT = os.path.join(OUTPUT_DIR, "kws_ref_model_INT8.tflite")

SAVED_MODEL_DIR = os.path.join(OUTPUT_DIR, "kws_ref_model")

# GitHub raw URLs for the SavedModel files
_BASE_RAW = (
    "https://github.com/mlcommons/tiny/raw/master/"
    "benchmark/training/keyword_spotting/trained_models/kws_ref_model"
)
SAVED_MODEL_FILES = {
    "saved_model.pb":                         f"{_BASE_RAW}/saved_model.pb",
    "variables/variables.data-00000-of-00001": f"{_BASE_RAW}/variables/variables.data-00000-of-00001",
    "variables/variables.index":               f"{_BASE_RAW}/variables/variables.index",
}

# 12-class keyword labels – order must match the training label map
# (Google Speech Commands v0.02 via tensorflow_datasets)
KWS_LABELS = [
    "down", "go", "left", "no", "off", "on",
    "right", "stop", "up", "yes", "silence", "unknown",
]

# Audio / feature extraction settings (must match training)
SAMPLE_RATE            = 16000
DESIRED_SAMPLES        = 16000      # 1 second @ 16 kHz
WINDOW_SIZE_SAMPLES    = 480        # 30 ms
WINDOW_STRIDE_SAMPLES  = 320        # 20 ms
NUM_MEL_BINS           = 40
DCT_COEFFICIENT_COUNT  = 10
LOWER_EDGE_HZ          = 20.0
UPPER_EDGE_HZ          = 4000.0


# ──────────────────────────────────────────────────────────────────────────────
# Helper utilities
# ──────────────────────────────────────────────────────────────────────────────
def _download_with_progress(url: str, dest: str) -> None:
    """Download *url* → *dest* with a live progress bar."""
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


def list_wavs(folder: str, need: int) -> list:
    """Return up to *need* .wav file paths from *folder* (recursive)."""
    if not os.path.isdir(folder):
        return []
    out = []
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if f.lower().endswith(".wav"):
                out.append(os.path.join(root, f))
                if len(out) >= need:
                    return out
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 1. Download SavedModel
# ══════════════════════════════════════════════════════════════════════════════
def download_saved_model(dest_dir: str) -> str:
    """Download the KWS DS-CNN SavedModel from GitHub if not already present.

    Returns the path to the SavedModel directory.
    """
    pb_path = os.path.join(dest_dir, "saved_model.pb")
    if os.path.isfile(pb_path):
        print(f"  ✅ SavedModel already exists: {dest_dir} — skipping download.")
        return dest_dir

    print(f"  Downloading SavedModel to {dest_dir} ...")
    for rel_path, url in SAVED_MODEL_FILES.items():
        dest = os.path.join(dest_dir, rel_path)
        _download_with_progress(url, dest)

    print(f"  ✅ SavedModel downloaded: {dest_dir}")
    return dest_dir


# ══════════════════════════════════════════════════════════════════════════════
# 2. MFCC feature extraction (matches training pipeline)
# ══════════════════════════════════════════════════════════════════════════════
def extract_mfcc(audio: np.ndarray) -> np.ndarray:
    """Extract MFCC features from a float32 audio waveform.

    Parameters
    ----------
    audio : np.ndarray, shape (16000,), float32 normalised to [-1, 1]

    Returns
    -------
    np.ndarray, shape (49, 10, 1), float32
    """
    stfts = tf.signal.stft(
        audio,
        frame_length=WINDOW_SIZE_SAMPLES,
        frame_step=WINDOW_STRIDE_SAMPLES,
        window_fn=tf.signal.hann_window,
    )
    spectrograms = tf.abs(stfts)
    num_spectrogram_bins = stfts.shape[-1]

    linear_to_mel_weight_matrix = tf.signal.linear_to_mel_weight_matrix(
        NUM_MEL_BINS,
        num_spectrogram_bins,
        SAMPLE_RATE,
        LOWER_EDGE_HZ,
        UPPER_EDGE_HZ,
    )
    mel_spectrograms = tf.tensordot(spectrograms, linear_to_mel_weight_matrix, 1)
    log_mel_spectrograms = tf.math.log(mel_spectrograms + 1e-6)
    mfccs = tf.signal.mfccs_from_log_mel_spectrograms(log_mel_spectrograms)
    mfccs = mfccs[..., :DCT_COEFFICIENT_COUNT]
    mfccs = tf.reshape(mfccs, [mfccs.shape[0], DCT_COEFFICIENT_COUNT, 1])
    return mfccs.numpy()


def preprocess_wav(wav_path: str) -> np.ndarray:
    """Load a WAV file and return MFCC features of shape (49, 10, 1).

    Replicates the training preprocessing:
      audio_float = audio.astype(float32)
      audio_float = audio_float / max(audio_float)
      audio_float = pad_or_truncate(audio_float, 16000)
      mfcc = extract_mfcc(audio_float)
    """
    raw = tf.io.read_file(wav_path)
    audio, sr = tf.audio.decode_wav(raw, desired_channels=1)
    audio = tf.squeeze(audio, axis=-1).numpy()  # shape (N,)

    # Normalise: divide by max (matching training code)
    max_val = np.max(audio)
    if max_val > 0:
        audio = audio / max_val
    elif max_val < 0:
        audio = audio / (-max_val)

    # Pad or truncate to 1 second
    if len(audio) < DESIRED_SAMPLES:
        audio = np.pad(audio, (0, DESIRED_SAMPLES - len(audio)))
    else:
        audio = audio[:DESIRED_SAMPLES]

    return extract_mfcc(audio)


# ══════════════════════════════════════════════════════════════════════════════
# 3. Build representative dataset for int8 calibration
# ══════════════════════════════════════════════════════════════════════════════
def build_representative_dataset(calib_dir: str, num_samples: int):
    """Return a generator function that yields float32 MFCC features
    of shape (1, 49, 10, 1) preprocessed on-the-fly from WAV files.

    Balanced sampling: picks an equal number of WAVs from each keyword
    sub-folder (like VWW's person/notperson balanced sampling).
    """
    # Collect WAV files per sub-folder for balanced sampling
    subdirs = sorted([
        d for d in os.listdir(calib_dir)
        if os.path.isdir(os.path.join(calib_dir, d))
    ])

    if subdirs:
        # Balanced sampling across keyword sub-folders
        per_class = max(1, num_samples // len(subdirs))
        selected = []
        for subdir in subdirs:
            subdir_path = os.path.join(calib_dir, subdir)
            wavs = sorted([
                os.path.join(subdir_path, f)
                for f in os.listdir(subdir_path)
                if f.lower().endswith(".wav")
            ])
            # Evenly space the selection across the class
            step = max(1, len(wavs) // per_class)
            selected.extend(wavs[::step][:per_class])

        selected = selected[:num_samples]
    else:
        # Flat directory — just list WAVs
        selected = list_wavs(calib_dir, need=num_samples)

    if not selected:
        raise FileNotFoundError(
            f"No WAV files found in {calib_dir}"
        )

    print(f"  Calibration: {len(selected)} WAV files from {calib_dir}")
    if subdirs:
        print(f"    ({per_class} per class × {len(subdirs)} classes, "
              f"balanced sampling)")

    def gen():
        items = selected
        if _HAS_TQDM:
            items = tqdm(items, desc="  calibrating", unit="sample")
        for path in items:
            mfcc = preprocess_wav(path).astype(np.float32)  # (49, 10, 1)
            yield [mfcc[np.newaxis, ...]]  # shape (1, 49, 10, 1)

    return gen


def build_synthetic_dataset(num_samples: int):
    """Return a generator yielding MFCCs (1, 49, 10, 1) of random noise
    waveforms (16 kHz, 1 s, range [-1, 1]) for INT8 calibration without data.
    """
    rng = np.random.default_rng(0)
    print(f"  Calibration: {num_samples} synthetic noise waveforms")

    def gen():
        items = range(num_samples)
        if _HAS_TQDM:
            items = tqdm(items, desc="  calibrating", unit="sample")
        for _ in items:
            audio = rng.uniform(-1.0, 1.0, DESIRED_SAMPLES).astype(np.float32)
            mfcc = extract_mfcc(audio).astype(np.float32)
            yield [mfcc[np.newaxis, ...]]

    return gen


# ══════════════════════════════════════════════════════════════════════════════
# 4. Convert to TFLite
# ══════════════════════════════════════════════════════════════════════════════
def _get_converter(saved_model_dir: str):
    """Return a TFLite converter, falling back to the v1 API if v2 fails."""
    try:
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
        return converter
    except (AttributeError, Exception) as e:
        print(f"  ⚠️  v2 converter failed ({e}), using tf.compat.v1 fallback")
        converter = tf.compat.v1.lite.TFLiteConverter.from_saved_model(
            saved_model_dir)
        return converter


def convert_float32(saved_model_dir: str, output_path: str):
    """SavedModel → float32 TFLite."""
    converter = _get_converter(saved_model_dir)
    buf = converter.convert()
    with open(output_path, "wb") as f:
        f.write(buf)
    print(f"  ✓ float32 : {output_path}  ({len(buf)/1024:.1f} KB)")
    return buf


def convert_int8(saved_model_dir: str, output_path: str, rep_dataset_gen):
    """SavedModel → fully int8 quantized TFLite (input/output also int8)."""
    converter = _get_converter(saved_model_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_dataset_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    buf = converter.convert()
    with open(output_path, "wb") as f:
        f.write(buf)
    print(f"  ✓ int8    : {output_path}  ({len(buf)/1024:.1f} KB)")
    return buf


# ══════════════════════════════════════════════════════════════════════════════
# 5. Verify
# ══════════════════════════════════════════════════════════════════════════════
def verify_tflite(path: str, tag: str) -> None:
    """Load a TFLite model and print IO details + run dummy inference."""
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    print(f"  [{tag}] input  → shape={list(inp['shape'])}, "
          f"dtype={inp['dtype'].__name__}")
    print(f"  [{tag}] output → shape={list(out['shape'])}, "
          f"dtype={out['dtype'].__name__}")

    if inp["dtype"] != np.float32:
        s, z = inp["quantization"]
        print(f"  [{tag}] input  quant: scale={s:.6f}, zero_point={z}")
    if out["dtype"] != np.float32:
        s, z = out["quantization"]
        print(f"  [{tag}] output quant: scale={s:.6f}, zero_point={z}")

    # Sanity check shapes
    expected_input_shape = [1, 49, 10, 1]
    expected_output_shape = [1, 12]
    assert list(inp["shape"]) == expected_input_shape, \
        f"Unexpected input shape: {list(inp['shape'])} " \
        f"(expected {expected_input_shape})"
    assert list(out["shape"]) == expected_output_shape, \
        f"Unexpected output shape: {list(out['shape'])} " \
        f"(expected {expected_output_shape})"

    # Dummy inference
    dummy_input = np.zeros(expected_input_shape, dtype=inp["dtype"])
    interp.set_tensor(inp["index"], dummy_input)
    interp.invoke()
    output = interp.get_tensor(out["index"])

    if inp["dtype"] == np.float32:
        probs = output[0]
        predicted = int(np.argmax(probs))
        print(f"  [{tag}] dummy inference → class {predicted} "
              f"({KWS_LABELS[predicted]}), conf={probs[predicted]:.4f}")
    else:
        out_scale, out_zp = out["quantization"]
        probs_f = (output[0].astype(np.float32) - out_zp) * out_scale
        predicted = int(np.argmax(probs_f))
        print(f"  [{tag}] dummy inference → class {predicted} "
              f"({KWS_LABELS[predicted]}), conf={probs_f[predicted]:.4f}")

    print(f"  [{tag}] ✓ verification passed")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def main(mode: str = "all", calib_num: int = 1000,
         calib_dir: str = None):
    """
    Download the KWS SavedModel and convert to TFLite.

    Parameters
    ----------
    mode : str
        "fp32" → FP32 TFLite only.
        "int8" → INT8 TFLite only.
        "both" → Both FP32 + INT8.
    calib_num : int
        Number of calibration samples for INT8 quantization.
    calib_dir : str
        Local directory with 16 kHz WAV files (user-provided).
        Without it INT8 is calibrated on random synthetic data.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Step 1: Download SavedModel ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 1: Downloading KWS SavedModel")
    print("=" * 60)
    sm_dir = download_saved_model(SAVED_MODEL_DIR)

    # ── Step 2: Verify SavedModel loads correctly ──────────────────────
    print("\n" + "=" * 60)
    print("STEP 2: Verifying SavedModel")
    print("=" * 60)
    try:
        loaded = tf.saved_model.load(sm_dir)
        sigs = list(loaded.signatures.keys())
        print(f"  SavedModel loaded: {sm_dir}")
        print(f"  Signatures       : {sigs}")
        if "serving_default" in loaded.signatures:
            sig = loaded.signatures["serving_default"]
            inp_info = {
                k: v.shape.as_list()
                for k, v in sig.structured_input_signature[1].items()
            }
            out_info = {
                k: v.shape.as_list()
                for k, v in sig.structured_outputs.items()
            }
            print(f"  Input  shapes    : {inp_info}")
            print(f"  Output shapes    : {out_info}")
    except Exception as e:
        print(f"  ⚠️  SavedModel verification skipped (non-fatal): {e}")
        print(f"  Proceeding with conversion — TFLiteConverter handles this separately.")

    # ── Step 3: Check calibration dataset (INT8 only) ────────────────────
    if mode in ("int8", "both", "all"):
        print("\n" + "=" * 60)
        print("STEP 3: Checking calibration dataset")
        print("=" * 60)
        if not calib_dir:
            print(
                "[WARNING] No calibration dataset given (--calib-dir). "
                "Calibrating INT8 on random synthetic data.\n"
                "          The INT8 model will run, but its accuracy will be "
                "noticeably lower than with real data.\n"
                "          Use it for flow testing and latency/memory "
                "measurement only; for deployment pass\n"
                "          --calib-dir /path/to/speech_commands_val."
            )
        elif not list_wavs(calib_dir, need=1):
            print(f"  ERROR: --calib-dir {calib_dir} does not exist or "
                  "contains no .wav files.")
            sys.exit(1)
        else:
            calib_dir = os.path.abspath(calib_dir)
            print(f"  ✅ Calibration data: {calib_dir}")

    # ── Step 4: Convert to FP32 TFLite ───────────────────────────────────
    if mode in ("fp32", "both", "all"):
        step_num = 3 if mode == "fp32" else 4
        print("\n" + "=" * 60)
        print(f"STEP {step_num}: Converting to FP32 TFLite")
        print("=" * 60)
        convert_float32(sm_dir, FP32_OUT)
        verify_tflite(FP32_OUT, "FP32")

    # ── Step 5: Convert to INT8 TFLite ───────────────────────────────────
    if mode in ("int8", "both", "all"):
        step_num = 4 if mode == "int8" else 5
        print("\n" + "=" * 60)
        print(f"STEP {step_num}: Converting to INT8 TFLite")
        print("=" * 60)
        if calib_dir:
            rep_gen = build_representative_dataset(calib_dir, calib_num)
        else:
            rep_gen = build_synthetic_dataset(calib_num)
        convert_int8(sm_dir, INT8_OUT, rep_gen)
        verify_tflite(INT8_OUT, "INT8")

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("All done!")
    print("=" * 60)
    if mode in ("fp32", "both", "all"):
        print(f"  FP32 : {FP32_OUT}")
    if mode in ("int8", "both", "all"):
        print(f"  INT8 : {INT8_OUT}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download KWS DS-CNN SavedModel from MLCommons Tiny "
                    "& convert to TFLite (FP32 / INT8)."
    )
    parser.add_argument(
        "--mode",
        type=str.lower,
        choices=["fp32", "int8", "both"],
        default="both",
        help="Export mode (case-insensitive): fp32 (FP32 only), int8 (INT8 "
             "only), both (FP32 + INT8). Default: both.",
    )
    parser.add_argument(
        "--calib-num",
        type=int,
        default=1000,
        help="Number of calibration samples for INT8 quantization "
             "(default: 1000).",
    )
    parser.add_argument(
        "--calib-dir",
        type=str,
        default=None,
        help="Local directory of 16 kHz mono WAV files for INT8 "
             "calibration (e.g. Speech Commands v0.02 validation split; "
             "keyword sub-folders are sampled evenly). Without it INT8 is "
             "calibrated on random synthetic data (lower accuracy).",
    )
    args = parser.parse_args()
    main(args.mode, args.calib_num, args.calib_dir)
