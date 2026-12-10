# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause
"""WAV-folder dataset + MFCC front-end shared by train.py and
tflite_conversion.py, so every stage sees byte-identical model inputs.

Feature extraction follows the MLCommons Tiny keyword-spotting reference
(benchmark/training/keyword_spotting/get_dataset.py, feature_type='mfcc') and
the RA8P1 C front-end in ruhmi-model-zoo (key_word_spotting/embedded_c):

    16 kHz mono WAV -> divide by max(|x|) -> zero-pad/truncate to 16000
    -> STFT (480 window, 320 hop, Hann) -> |.| -> 40 mel bins (20-4000 Hz)
    -> log(mel + 1e-6) -> DCT, keep 10 coefficients -> (49, 10, 1) float32

The audio constants are fixed on purpose: changing them changes the model
input shape and breaks parity with the deployed C preprocessing.
"""
from __future__ import annotations

import wave
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf

SAMPLE_RATE = 16000
CLIP_SAMPLES = 16000                 # 1 second
WINDOW_SIZE_SAMPLES = 480            # 30 ms
WINDOW_STRIDE_SAMPLES = 320          # 20 ms
NUM_MEL_BINS = 40
LOWER_EDGE_HZ = 20.0
UPPER_EDGE_HZ = 4000.0
DCT_COEFFICIENT_COUNT = 10
SPECTROGRAM_LENGTH = 1 + (CLIP_SAMPLES - WINDOW_SIZE_SAMPLES) // WINDOW_STRIDE_SAMPLES  # 49
INPUT_SHAPE: Tuple[int, int, int] = (SPECTROGRAM_LENGTH, DCT_COEFFICIENT_COUNT, 1)

# --- Folder discovery --------------------------------------------------------
def resolve_base_dir(config_path: Path, cfg: Dict) -> Path:
    """Dataset root 'path' with '~' expanded; relative to the config file's folder."""
    base = Path(str(cfg.get("path", "."))).expanduser()
    return (base if base.is_absolute() else config_path.parent / base).resolve()


def resolve_dataset_dir(config_path: Path, cfg: Dict, key: str) -> Path:
    """Resolve cfg[key] ('~' expanded) against resolve_base_dir unless absolute."""
    value = Path(str(cfg[key])).expanduser()
    return (value if value.is_absolute() else resolve_base_dir(config_path, cfg) / value).resolve()


def list_classes(split_dir: Path) -> List[str]:
    """Sorted class-folder names (list index == class id)."""
    if not split_dir.is_dir():
        raise ValueError(f"Dataset folder not found: {split_dir}")
    classes = sorted(
        p.name for p in split_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )
    if not classes:
        raise ValueError(f"No class folders found under {split_dir}")
    return classes


def list_wavs(folder: Path) -> List[Path]:
    # Exact '.wav' suffix filter skips partial downloads such as '*.wav.truncated'.
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")


def index_split(split_dir: Path, class_names: Sequence[str]) -> Tuple[List[str], List[int]]:
    """Return (wav_paths, labels) for every '<split_dir>/<class>/*.wav' file."""
    paths: List[str] = []
    labels: List[int] = []
    for label, name in enumerate(class_names):
        class_dir = split_dir / name
        if not class_dir.is_dir():
            continue
        for wav in list_wavs(class_dir):
            paths.append(str(wav))
            labels.append(label)
    if not paths:
        raise ValueError(f"No .wav files found under {split_dir}")
    return paths, labels


def find_training_labels(model_path: Path) -> Optional[List[str]]:
    """Class order the model was trained with, from labels.txt beside the model
    (model/ after conversion) or in its run folder (run-*/weights/../labels.txt)."""
    for candidate in (model_path.parent / "labels.txt", model_path.parent.parent / "labels.txt"):
        if candidate.is_file():
            names = [line.strip() for line in candidate.read_text(encoding="utf-8").splitlines()]
            return [name for name in names if name]
    return None


def check_wavs(paths: Sequence[str], max_listed: int = 10) -> None:
    """Fail fast on WAVs that tf.audio.decode_wav would reject mid-training.

    Only headers are read (about 2 s per 100k clips). Python's `wave` module
    accepts the same PCM format tag as tf.audio.decode_wav. Empty or non-mono
    WAVs are rejected because training requires usable mono audio.
    """
    problems: List[str] = []
    for path in paths:
        try:
            with wave.open(str(path), "rb") as wav:
                rate = wav.getframerate()
                width = wav.getsampwidth()
                channels = wav.getnchannels()
                frames = wav.getnframes()
        except (wave.Error, EOFError, OSError) as error:
            problems.append(f"{path}: unreadable WAV ({error})")
            continue
        issues = []
        if rate != SAMPLE_RATE:
            issues.append(f"{rate} Hz")
        if width != 2:
            issues.append(f"{8 * width}-bit")
        if channels != 1:
            issues.append(f"{channels} channels")
        if frames == 0:
            issues.append("no audio frames")
        if issues:
            problems.append(f"{path}: {', '.join(issues)}")
    if problems:
        listed = "\n  ".join(problems[:max_listed])
        more = f"\n  ... and {len(problems) - max_listed} more" if len(problems) > max_listed else ""
        raise ValueError(
            f"{len(problems)} WAV file(s) must be non-empty, mono, "
            f"{SAMPLE_RATE} Hz 16-bit PCM (convert them first):\n  {listed}{more}"
        )


# --- Audio + MFCC ------------------------------------------------------------
def decode_wav(path: tf.Tensor) -> tf.Tensor:
    """Read a 16 kHz mono PCM WAV as float32 samples in [-1, 1]."""
    audio, sample_rate = tf.audio.decode_wav(tf.io.read_file(path), desired_channels=1)
    tf.debugging.assert_equal(
        sample_rate, SAMPLE_RATE,
        message="WAV files must be sampled at 16 kHz (resample the dataset first).",
    )
    return tf.squeeze(audio, axis=-1)


def normalize_and_fit(audio: tf.Tensor) -> tf.Tensor:
    """Peak-normalise and zero-pad / truncate to exactly CLIP_SAMPLES."""
    audio = audio[:CLIP_SAMPLES]
    # max(|x|), floored at one int16 LSB, exactly as the RA8P1 C front-end does.
    peak = tf.maximum(tf.reduce_max(tf.abs(audio)), 1.0 / 32768.0)
    audio = audio / peak
    return tf.pad(audio, [[0, CLIP_SAMPLES - tf.shape(audio)[0]]])


def compute_mfcc(audio: tf.Tensor) -> tf.Tensor:
    """(CLIP_SAMPLES,) float32 -> (49, 10, 1) MFCC feature map."""
    stfts = tf.signal.stft(
        audio,
        frame_length=WINDOW_SIZE_SAMPLES,
        frame_step=WINDOW_STRIDE_SAMPLES,
        fft_length=None,
        window_fn=tf.signal.hann_window,
    )
    spectrograms = tf.abs(stfts)
    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        NUM_MEL_BINS, int(stfts.shape[-1]), SAMPLE_RATE, LOWER_EDGE_HZ, UPPER_EDGE_HZ,
    )
    log_mel = tf.math.log(tf.tensordot(spectrograms, mel_matrix, 1) + 1e-6)
    mfccs = tf.signal.mfccs_from_log_mel_spectrograms(log_mel)[..., :DCT_COEFFICIENT_COUNT]
    return tf.reshape(mfccs, INPUT_SHAPE)


def wav_to_features(path: tf.Tensor) -> tf.Tensor:
    return compute_mfcc(normalize_and_fit(decode_wav(path)))


# --- Augmentation (training split only) --------------------------------------
def _augment(audio: tf.Tensor, seed: tf.Tensor, time_shift_samples: int) -> tf.Tensor:
    """Randomly shift `audio` by up to +/- time_shift_samples, zero-filling the gap."""
    if time_shift_samples > 0:
        padded = tf.pad(audio, [[time_shift_samples, time_shift_samples]])
        start = tf.random.stateless_uniform(
            [], seed, minval=0, maxval=2 * time_shift_samples + 1, dtype=tf.int32,
        )
        audio = padded[start:start + CLIP_SAMPLES]
    return audio


# --- tf.data pipelines -------------------------------------------------------
def build_dataset(
    paths: Sequence[str],
    labels: Sequence[int],
    batch_size: int,
    training: bool = False,
    seed: int = 0,
    augmentation: Optional[Dict[str, float]] = None,
) -> tf.data.Dataset:
    """Batched (features, label) dataset. Eval splits are cached after MFCC."""
    ds = tf.data.Dataset.from_tensor_slices(
        (tf.constant(list(paths)), tf.constant(list(labels), dtype=tf.int32))
    )
    if not training:
        ds = ds.map(
            lambda p, y: (wav_to_features(p), y), num_parallel_calls=tf.data.AUTOTUNE,
        ).cache()
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    aug = augmentation or {}
    time_shift_samples = int(round(float(aug.get("time_shift_ms", 0.0)) * SAMPLE_RATE / 1000.0))

    def _train_map(item, rng_seed):
        path, label = item
        audio = normalize_and_fit(decode_wav(path))
        audio = _augment(audio, rng_seed, time_shift_samples)
        return compute_mfcc(audio), label

    ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    # Per-element stateless seeds keep augmentation reproducible yet fresh every epoch.
    rng = tf.data.Dataset.random(seed=seed, rerandomize_each_iteration=True).batch(2)
    ds = tf.data.Dataset.zip((ds, rng)).map(_train_map, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def balanced_feature_samples(
    paths: Sequence[str], labels: Sequence[int], nc: int, limit: int,
) -> np.ndarray:
    """Class-balanced (N, 49, 10, 1) features for INT8 calibration, N = min(limit, len(paths)).

    Classes are drawn round-robin, each from an evenly spaced ordering of its
    files, so small or uneven classes still fill the requested count.
    """
    per_class = max(1, limit // max(1, nc))
    by_class: Dict[int, List[str]] = {}
    for path, label in zip(paths, labels, strict=True):
        by_class.setdefault(int(label), []).append(path)
    queues: List[List[str]] = []
    for label in sorted(by_class):
        files = by_class[label]
        step = max(1, len(files) // per_class)
        spread = files[::step]
        queues.append(spread + [f for i, f in enumerate(files) if i % step])
    selected: List[str] = []
    for rank in range(max((len(q) for q in queues), default=0)):
        for queue in queues:
            if rank < len(queue) and len(selected) < limit:
                selected.append(queue[rank])
    return np.stack([wav_to_features(tf.constant(p)).numpy() for p in selected]).astype(np.float32)
