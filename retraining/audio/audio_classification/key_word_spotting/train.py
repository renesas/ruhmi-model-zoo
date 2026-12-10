# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause
"""train.py -- config-driven wrapper for the MLCommons Tiny KWS DS-CNN.

Two mutually-exclusive modes (selected purely by ``retraining.retraining_model_path``):

    A. Train from scratch                -> ``retraining_model_path: null``,
                                            ``freeze: null``
    B. Retrain from the canonical            ``retraining_model_path: kws_ref_model``,
       pretrained checkpoint             ->  ``freeze: null | backbone``

The reference code (mlcommons/tiny benchmark/training/keyword_spotting) is a
set of argparse scripts around a Keras-2 ``model.fit`` call that downloads
Speech Commands through tensorflow_datasets. This wrapper re-implements its
DS-CNN, optimizer, loss and LR schedule on Keras 3 and trains on a folder of
WAV files (one sub-folder per class), so customers can retrain on their own
keywords. It owns the metrics ledger, plotting, ETA reporting and log tee, and
follows ``AI_docker/Retraining/TRAIN_PY_TEMPLATE.md``.

Usage:
    python train.py           # reads config.yaml next to this script
"""
from __future__ import annotations

import json
import math
import shutil
import signal
import sys
import time
import traceback
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

import numpy as np
import tensorflow as tf
import keras
from keras import layers

from utils.model import DS_CNN_DS_BLOCKS, MODEL_VARIANT, build_ds_cnn
from utils.audio_dataset import (
    INPUT_SHAPE,
    build_dataset,
    check_wavs,
    index_split,
    list_classes,
    resolve_base_dir,
    resolve_dataset_dir,
)


# --- Fixed constants (Section 6, item 5) ----------------------------------
CONFIG_PATH: Path = Path(__file__).with_name("config.yaml")
MODEL_DIR: Path = Path(__file__).with_name("model")
CANONICAL_PRETRAINED: str = "kws_ref_model"
OUTPUT_PROJECT: Path = Path(__file__).with_name("checkpoints")
RUN_NAME_PREFIX: str = "run-"

# The pretrained checkpoint is the upstream Keras-2 SavedModel directory.
PRETRAINED_URL: str = (
    "https://github.com/mlcommons/tiny/raw/master/benchmark/training/"
    "keyword_spotting/trained_models/kws_ref_model"
)
DOWNLOAD_TIMEOUT_S: int = 60
PRETRAINED_FILES: Tuple[str, ...] = (
    "saved_model.pb",
    "variables/variables.index",
    "variables/variables.data-00000-of-00001",
)
# Output order of the pretrained classifier (tfds 'speech_commands' label map).
PRETRAINED_LABELS: Tuple[str, ...] = (
    "down", "go", "left", "no", "off", "on",
    "right", "stop", "up", "yes", "_silence_", "_unknown_",
)

# Upstream step_function: 5e-4 / 1e-4 / 2e-5 / 1e-5 at epochs 0 / 12 / 24 / 36,
# expressed as multiples of lr0 so it reproduces upstream for lr0=0.0005.
STEP_LR_BOUNDARIES: Tuple[int, ...] = (12, 24, 36)
STEP_LR_FACTORS: Tuple[float, ...] = (1.0, 0.2, 0.04, 0.02)

# --- Schema constants (Section 6, item 6) ---------------------------------
DATASET_KEYS: Tuple[str, ...] = ("path", "train", "val")
OPTIONAL_DATASET_KEYS: Tuple[str, ...] = ("test",)
RETRAINING_KEYS: frozenset = frozenset({"freeze", "retraining_model_path"})
TRAINING_KEYS: frozenset = frozenset({
    "epochs", "batch", "device", "seed", "lr0", "lr_scheduler",
    "time_shift_ms",
    "save_period", "eval_interval", "save_plots", "log_interval",
})
ALLOWED_TOP_LEVEL: frozenset = frozenset({
    "training", "retraining", *DATASET_KEYS, *OPTIONAL_DATASET_KEYS,
})
LR_SCHEDULERS: frozenset = frozenset({"step", "cosine", "none"})

# Freeze targets the wrapper understands (Section 4.4, Input #11).
FREEZE_TARGETS: frozenset = frozenset({"backbone"})


# --- Small helpers (Section 6, item 7) ------------------------------------
def _require_mapping(value: Any, key: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(
            f"[config] '{key}' in {CONFIG_PATH.name} must be a YAML mapping, "
            f"got {type(value).__name__}."
        )
    return value


def _reject_unknown(section: str, keys: Iterable[str], allowed: Iterable[str]) -> None:
    unknown = sorted(set(keys) - set(allowed))
    if unknown:
        raise ValueError(
            f"[config] Unknown key(s) in '{section}' of {CONFIG_PATH.name}: {unknown}. "
            f"Allowed: {sorted(allowed)}."
        )


def _check_range(training: Dict[str, Any], key: str, default: float,
                 low: float, high: float = math.inf, integer: bool = False) -> None:
    value = training.get(key, default)
    ok_type = isinstance(value, int) if integer else isinstance(value, (int, float))
    non_finite = isinstance(value, float) and not math.isfinite(value)
    if isinstance(value, bool) or not ok_type or non_finite or not (low <= value <= high):
        bound = f">= {low}" if high == math.inf else f"in [{low}, {high}]"
        kind = "an integer" if integer else "a number"
        raise ValueError(
            f"[config] 'training.{key}' in {CONFIG_PATH.name} must be {kind} {bound}; got {value!r}."
        )


# --- Checkpoint helpers (Section 6, item 8) -------------------------------
# Keras-2 SavedModel attribute names, in Keras-3 `layer.weights` order.
_CHECKPOINT_ATTRS: Dict[type, Tuple[str, ...]] = {
    layers.Conv2D: ("kernel", "bias"),
    layers.DepthwiseConv2D: ("depthwise_kernel", "bias"),
    layers.BatchNormalization: ("gamma", "beta", "moving_mean", "moving_variance"),
    layers.Dense: ("kernel", "bias"),
}


def _read_pretrained_variables(saved_model_dir: Path) -> List[Dict[str, np.ndarray]]:
    """Read per-layer weights from the SavedModel object-graph checkpoint."""
    reader = tf.train.load_checkpoint(str(saved_model_dir / "variables" / "variables"))
    per_layer: Dict[int, Dict[str, np.ndarray]] = {}
    for name in reader.get_variable_to_shape_map():
        parts = name.split("/")
        if len(parts) == 4 and parts[0].startswith("layer_with_weights-") \
                and parts[2:] == [".ATTRIBUTES", "VARIABLE_VALUE"]:
            index = int(parts[0].rsplit("-", 1)[1])
            per_layer.setdefault(index, {})[parts[1]] = reader.get_tensor(name)
    return [per_layer[i] for i in sorted(per_layer)]


def detect_checkpoint_variant(per_layer: List[Dict[str, np.ndarray]]) -> Optional[str]:
    """Return MODEL_VARIANT if the checkpoint has the DS-CNN layer signature."""
    expected = 2 + 4 * DS_CNN_DS_BLOCKS + 1  # conv+bn, 4x(dw+bn+pw+bn), dense
    if len(per_layer) != expected:
        return None
    if "depthwise_kernel" not in per_layer[2] or "kernel" not in per_layer[-1]:
        return None
    return MODEL_VARIANT


# --- Retraining path resolution (Section 6, item 9) -----------------------
def _resolve_retraining_path(value: Optional[str]) -> str:
    if value in (None, "", False):
        return ""
    if value != CANONICAL_PRETRAINED:
        raise ValueError(
            f"[config] retraining.retraining_model_path in {CONFIG_PATH.name} must be "
            f"either null or '{CANONICAL_PRETRAINED}'; got {value!r}."
        )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return str(MODEL_DIR / CANONICAL_PRETRAINED)


# --- Config loader (Section 6, item 10) -----------------------------------
def load_config() -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Return (weights_path_or_empty, training, full_cfg)."""
    if not CONFIG_PATH.is_file():
        raise ValueError(f"[config] {CONFIG_PATH} not found.")
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        try:
            cfg = yaml.safe_load(f)
        except yaml.YAMLError as error:
            raise ValueError(f"[config] {CONFIG_PATH.name} is not valid YAML: {error}") from error
    cfg = _require_mapping(cfg, "<root>")
    _reject_unknown("<root>", cfg.keys(), ALLOWED_TOP_LEVEL)

    for section in ("training", "retraining"):
        if section not in cfg:
            raise ValueError(f"[config] Missing '{section}:' section in {CONFIG_PATH.name}.")
    training = _require_mapping(cfg["training"], "training")
    retraining = _require_mapping(cfg["retraining"], "retraining")
    _reject_unknown("retraining", retraining.keys(), RETRAINING_KEYS)

    overlap = sorted(set(training.keys()) & set(retraining.keys()))
    if overlap:
        raise ValueError(
            f"[config] Key(s) present in both 'training' and 'retraining' of "
            f"{CONFIG_PATH.name}: {overlap}."
        )

    # 4.3 fixed output layout: strip and warn about stray project/name/exist_ok
    for stray in ("project", "name", "exist_ok"):
        if stray in training:
            training.pop(stray)
            print(f"[config] Ignoring 'training.{stray}': the wrapper owns run-folder layout.")
    # This wrapper owns the training loop, so a typo would otherwise be silently ignored.
    _reject_unknown("training", training.keys(), TRAINING_KEYS)

    for k in DATASET_KEYS:
        if not cfg.get(k):
            raise ValueError(f"[config] Missing dataset key '{k}' in {CONFIG_PATH.name}.")

    for key, default in (("epochs", 36), ("batch", 100), ("save_period", 10),
                         ("eval_interval", 1), ("log_interval", 200)):
        _check_range(training, key, default, 1, integer=True)
    _check_range(training, "seed", 42, 0, 2**32 - 1, integer=True)  # NumPy's seed range
    _check_range(training, "lr0", 0.0005, 1e-12)
    _check_range(training, "time_shift_ms", 100, 0, 500)
    if not isinstance(training.get("save_plots", True), bool):
        raise ValueError(
            f"[config] 'training.save_plots' in {CONFIG_PATH.name} must be true or false; "
            f"got {training['save_plots']!r}."
        )
    device = str(training.get("device", "auto")).lower()
    if device not in ("auto", "cpu", "cuda") and not (device.startswith("cuda:") and device[5:].isdigit()):
        raise ValueError(
            f"[config] 'training.device' in {CONFIG_PATH.name} must be auto, cpu, cuda or "
            f"cuda:<N>; got {training.get('device')!r}."
        )
    scheduler = str(training.get("lr_scheduler", "step") or "none").lower()
    if scheduler not in LR_SCHEDULERS:
        raise ValueError(
            f"[config] 'training.lr_scheduler' in {CONFIG_PATH.name} must be one of "
            f"{sorted(LR_SCHEDULERS)}; got {training.get('lr_scheduler')!r}."
        )

    weights_path = _resolve_retraining_path(retraining.get("retraining_model_path"))

    # 4.4 freeze / from-scratch coupling
    freeze = retraining.get("freeze")
    if freeze not in (None, False, 0) and freeze not in FREEZE_TARGETS:
        raise ValueError(
            f"[config] 'retraining.freeze' in {CONFIG_PATH.name} must be null or one of "
            f"{sorted(FREEZE_TARGETS)}; got {freeze!r}."
        )
    if not weights_path and freeze not in (None, False, 0):
        raise ValueError(
            f"[config] 'retraining.freeze' must be null when training from scratch "
            f"(retraining_model_path is null in {CONFIG_PATH.name}). Either set "
            f"freeze: null or retraining_model_path: {CANONICAL_PRETRAINED}."
        )

    return weights_path, training, cfg


# --- Save-dir resolution (Section 6, item 11) -----------------------------
def _resolve_save_dir(base_project: Path, name: str) -> Path:
    base_project.mkdir(parents=True, exist_ok=True)
    target = base_project / name
    target.mkdir(parents=False, exist_ok=False)  # never overwrite a prior run
    return target


# --- Plotting (Section 6, item 12 + Section 4.10) -------------------------
def plot_training_metrics(save_dir: Path) -> None:
    metrics_path = save_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        print(f"[plot] {metrics_path} not found; nothing to plot.")
        return

    records: List[Dict[str, Any]] = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and "epoch" in rec:
                records.append(rec)
    if not records:
        print("[plot] No usable records with an 'epoch' index; nothing to plot.")
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib is not installed (pip install matplotlib to enable plots).")
        return

    def _chart(series_keys: Tuple[str, ...], ylabel: str, title: str,
               filename: str, ylim: Optional[Tuple[float, float]]) -> bool:
        series = [(k, [(r["epoch"], r[k]) for r in records if r.get(k) is not None])
                  for k in series_keys]
        series = [(k, pts) for k, pts in series if pts]
        if not series:
            return False
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for name, pts in series:
            ax.plot([e for e, _ in pts], [v for _, v in pts], label=name, marker=".")
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(save_dir / filename, dpi=150)
        plt.close(fig)
        return True

    if not _chart(("train_loss", "val_loss"), "loss",
                  f"{MODEL_VARIANT} training loss", "loss_curve.png", None):
        print("[plot] No loss metrics found; loss_curve.png not generated.")
    if not _chart(("train_accuracy", "val_accuracy"), "accuracy",
                  f"{MODEL_VARIANT} accuracy", "accuracy_curve.png", (0, 1.05)):
        print("[plot] No accuracy metrics found; accuracy_curve.png not generated.")


# --- ETA callback (Section 6, item 13 + Section 4.7) ----------------------
def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m}m {s}s"


class EpochEtaCallback(keras.callbacks.Callback):
    """Prints one ETA line per epoch (Section 4.7)."""

    def __init__(self, epochs: int) -> None:
        super().__init__()
        self._epochs = epochs
        self._epoch_seconds: List[float] = []
        self._t0 = time.perf_counter()

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        self._t0 = time.perf_counter()

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        logs = logs or {}
        self._epoch_seconds.append(time.perf_counter() - self._t0)
        avg = sum(self._epoch_seconds) / len(self._epoch_seconds)
        done = epoch + 1
        remaining = _format_duration(avg * max(0, self._epochs - done))
        loss_items = {"accuracy": logs.get("accuracy", 0.0)}
        item_str = " | ".join(f"{k}: {float(v):.4f}" for k, v in loss_items.items())
        print(
            f"[train] Epoch {done}/{self._epochs} completed | "
            f"loss: {float(logs.get('loss', float('nan'))):.4f} | {item_str} | "
            f"remaining: {remaining}"
        )


# --- Log-tee (Section 6, item 14 + Section 4.8) ---------------------------
class _TeeStream:
    """Duplicates writes to a terminal stream and a file handle.

    __getattr__ forwards unknown attribute access to the terminal so callers
    that probe isatty()/fileno() (tqdm, rich, absl, ...) keep working.
    """

    def __init__(self, terminal, file):
        self._terminal = terminal
        self._file = file

    def write(self, data):
        self._terminal.write(data)
        try:
            self._file.write(data)
        except (OSError, ValueError):
            pass
        return len(data) if isinstance(data, str) else 0

    def flush(self):
        self._terminal.flush()
        try:
            self._file.flush()
        except (OSError, ValueError):
            pass

    def __getattr__(self, name):
        return getattr(self._terminal, name)


class LogCaptureCallback:
    """Tee-writes stdout + stderr to <save_dir>/train.log (Section 4.8).

    Started right after the run folder is created (not at Keras' train-begin)
    so dataset indexing and model construction are captured too.
    """

    def __init__(self, save_dir: Path) -> None:
        self._save_dir = save_dir
        self._file = None
        self._stdout = None
        self._stderr = None

    def on_train_start(self) -> None:
        self._file = open(self._save_dir / "train.log", "a", buffering=1, encoding="utf-8")
        self._stdout, self._stderr = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(self._stdout, self._file)
        sys.stderr = _TeeStream(self._stderr, self._file)

    def on_train_end(self) -> None:
        if self._stdout is not None:
            sys.stdout = self._stdout
        if self._stderr is not None:
            sys.stderr = self._stderr
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
        self._file = self._stdout = self._stderr = None


# 4.6 validation-artefact redirect: not applicable -- validation runs inside
# this wrapper and writes nothing outside the run folder. Skipped by design.


# --- Training-loop callbacks ----------------------------------------------
class PeriodicValidation(keras.callbacks.Callback):
    """Validates every `interval` epochs (and on the last one) and injects
    val_loss / val_accuracy into the shared epoch logs for later callbacks."""

    def __init__(self, val_ds: tf.data.Dataset, interval: int, epochs: int) -> None:
        super().__init__()
        self._val_ds = val_ds
        self._interval = interval
        self._epochs = epochs

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        done = epoch + 1
        if logs is None or not (done % self._interval == 0 or done == self._epochs):
            return
        result = self.model.evaluate(self._val_ds, verbose=0, return_dict=True)
        logs["val_loss"] = float(result["loss"])
        logs["val_accuracy"] = float(result["accuracy"])
        print(
            f"[train] Epoch {done}/{self._epochs} val_loss={logs['val_loss']:.4f} "
            f"val_accuracy={logs['val_accuracy']:.4f}"
        )


class StepLogger(keras.callbacks.Callback):
    def __init__(self, interval: int, steps: int, epochs: int) -> None:
        super().__init__()
        self._interval = interval
        self._steps = steps
        self._epochs = epochs
        self._epoch = 0

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        self._epoch = epoch + 1

    def on_train_batch_end(self, batch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        if (batch + 1) % self._interval or not logs:
            return
        print(
            f"[train] Epoch {self._epoch}/{self._epochs} step {batch + 1}/{self._steps} "
            f"loss={float(logs['loss']):.4f} accuracy={float(logs['accuracy']):.4f} "
            f"lr={_current_lr(self.model):.6f}"
        )


class MetricsAndCheckpoints(keras.callbacks.Callback):
    """Appends one JSON record per epoch to metrics.jsonl and saves
    best.keras (best val_accuracy), last.keras and epoch_<N>.keras."""

    def __init__(self, save_dir: Path, save_period: int, epochs: int) -> None:
        super().__init__()
        self._metrics_path = save_dir / "metrics.jsonl"
        self._weights_dir = save_dir / "weights"
        self._weights_dir.mkdir(parents=True, exist_ok=True)
        self._save_period = save_period
        self._epochs = epochs
        self.best_accuracy = -1.0

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        logs = logs or {}
        done = epoch + 1
        record: Dict[str, Any] = {
            "epoch": done,
            "train_loss": float(logs.get("loss", float("nan"))),
            "train_accuracy": float(logs.get("accuracy", float("nan"))),
            "lr": _current_lr(self.model),
        }
        if "val_loss" in logs:
            record["val_loss"] = float(logs["val_loss"])
            record["val_accuracy"] = float(logs["val_accuracy"])
        with self._metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        if record.get("val_accuracy", -1.0) > self.best_accuracy:
            self.best_accuracy = record["val_accuracy"]
            best_path = self._weights_dir / "best.keras"
            self.model.save(best_path)
            print(f"[train] New best val_accuracy={self.best_accuracy:.4f} -> saved {best_path}")
        if done % self._save_period == 0 or done == self._epochs:
            self.model.save(self._weights_dir / "last.keras")
            if done % self._save_period == 0:
                epoch_path = self._weights_dir / f"epoch_{done}.keras"
                self.model.save(epoch_path)
                print(f"[train] Saved periodic checkpoint -> {epoch_path}")


def _current_lr(model: keras.Model) -> float:
    return float(keras.ops.convert_to_numpy(model.optimizer.learning_rate))


# --- Device summary (Section 6, item 16 + Section 4.5) --------------------
def _describe_device(preferred: str) -> bool:
    """Restrict TF to the requested device; returns True when a GPU is used."""
    want = (preferred or "auto").lower()
    gpus = tf.config.list_physical_devices("GPU")
    if want == "cpu":
        selected: List[Any] = []
    elif want == "auto" or want == "cuda":
        selected = gpus[:1]
    elif want.startswith("cuda:") and want[5:].isdigit():
        idx = int(want[5:])
        if idx >= len(gpus):
            print(f"[train] {preferred} requested but only {len(gpus)} GPU(s) visible; falling back to CPU.")
            selected = []
        else:
            selected = [gpus[idx]]
    else:
        raise ValueError(f"[config] Unknown training.device value: {preferred!r} (auto | cpu | cuda | cuda:<N>).")
    if want.startswith("cuda") and not gpus:
        print("[train] CUDA requested but no GPU is visible to TensorFlow; falling back to CPU.")
    tf.config.set_visible_devices(selected, "GPU")
    for gpu in selected:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"[train] Device: {'GPU' if selected else 'CPU'}"
          f"{f' ({selected[0].name})' if selected else ''}")
    return bool(selected)


# 4.5 CPU auto-adapt: no GPU-only knobs are exposed (mixed precision is left
# out on purpose; it gives no speed-up on a 23k-parameter model).


# --- Model construction (architecture lives in utils/model.py) -------------
def _canonical_label(name: str) -> str:
    return name.strip("_").lower()


def _head_permutation(class_names: List[str]) -> Optional[List[int]]:
    """Pretrained-head column for each folder class, or None if the class sets differ."""
    reference = [_canonical_label(n) for n in PRETRAINED_LABELS]
    folder = [_canonical_label(n) for n in class_names]
    if sorted(folder) != sorted(reference):
        return None
    return [reference.index(name) for name in folder]


def _download_pretrained(target: Path) -> None:
    print(f"[train] Auto-downloading pretrained weights from {PRETRAINED_URL} ...")
    for rel in PRETRAINED_FILES:
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        # urlretrieve has no timeout; a stalled connection would hang training forever.
        with urllib.request.urlopen(f"{PRETRAINED_URL}/{rel}", timeout=DOWNLOAD_TIMEOUT_S) as response, \
                tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        tmp.replace(dest)
    print(f"[train] Cached pretrained weights to {target}.")


def _verify_against_saved_model(model: keras.Model, saved_model_dir: Path) -> None:
    """Compare a 12-class rebuild with the original SavedModel on random input."""
    probe = tf.random.stateless_normal((4, *INPUT_SHAPE), seed=(1, 2)).numpy() * 10.0
    try:
        # The TF1 loader only runs the serving graph; tf.saved_model.load would
        # also try (and fail) to revive the Keras-2 optimizer objects. Both sides
        # run on CPU so GPU TF32 math cannot cause a false mismatch.
        cpu_only = tf.compat.v1.ConfigProto(device_count={"GPU": 0})
        tf_logger = tf.get_logger()
        previous_level = tf_logger.level
        tf_logger.setLevel("ERROR")  # hide the loader's deprecation notice
        try:
            with tf.Graph().as_default() as graph, \
                    tf.compat.v1.Session(graph=graph, config=cpu_only) as sess:
                meta = tf.compat.v1.saved_model.loader.load(sess, ["serve"], str(saved_model_dir))
                signature = meta.signature_def["serving_default"]
                expected = sess.run(
                    next(iter(signature.outputs.values())).name,
                    {next(iter(signature.inputs.values())).name: probe},
                )
        finally:
            tf_logger.setLevel(previous_level)
        with tf.device("/CPU:0"):
            actual = model(probe, training=False).numpy()
        diff = float(np.max(np.abs(expected - actual)))
    except Exception as exc:  # verification is advisory; never block training on it
        print(f"[train] Warning: could not cross-check against the SavedModel ({exc}).")
        return
    if diff > 1e-4:
        raise ValueError(
            f"[train] Rebuilt DS-CNN disagrees with {saved_model_dir} (max |diff| = {diff:.2e})."
        )
    print(f"[train] Verified pretrained weights against the SavedModel (max |diff| = {diff:.1e}).")


def _build_model_for_mode(weights_path: str, class_names: List[str]) -> keras.Model:
    """Return the DS-CNN for Mode A (random init) or Mode B (pretrained)."""
    nc = len(class_names)
    if not weights_path:
        print(f"[train] Building {MODEL_VARIANT} from scratch (random init, {nc} classes).")
        return build_ds_cnn(nc)

    local = Path(weights_path)
    if all((local / rel).is_file() for rel in PRETRAINED_FILES):
        print(f"[train] Using cached weights: {local}")
    else:
        _download_pretrained(local)

    per_layer = _read_pretrained_variables(local)
    if detect_checkpoint_variant(per_layer) != MODEL_VARIANT:
        raise ValueError(f"[train] {local} does not look like {MODEL_VARIANT} checkpoint.")

    reference = build_ds_cnn(len(PRETRAINED_LABELS))
    weighted = [layer for layer in reference.layers if layer.weights]
    for layer, saved in zip(weighted, per_layer, strict=True):
        layer.set_weights([saved[attr] for attr in _CHECKPOINT_ATTRS[type(layer)]])
    _verify_against_saved_model(reference, local)

    perm = _head_permutation(class_names)
    if perm is not None:
        kernel, bias = reference.layers[-1].get_weights()
        reference.layers[-1].set_weights([kernel[:, perm], bias[perm]])
        print("[train] Reusing the pretrained classifier head (columns reordered to folder order).")
        return reference

    model = build_ds_cnn(nc)
    for src, dst in zip(reference.layers[:-1], model.layers[:-1], strict=True):
        dst.set_weights(src.get_weights())
    print(f"[train] New classifier head for {nc} classes (class names differ from the "
          f"{len(PRETRAINED_LABELS)} pretrained classes); all other layers keep pretrained weights.")
    return model


def _apply_freeze(model: keras.Model, freeze: Optional[str]) -> None:
    if freeze in (None, False, 0):
        return
    # Non-trainable BatchNormalization runs in inference mode in Keras 3, so
    # the frozen backbone's running statistics stay fixed too.
    for layer in model.layers[:-1]:
        layer.trainable = False
    print("[train] Frozen backbone; training the final Dense classifier only.")


def _lr_schedule(training: Dict[str, Any], epochs: int):
    name = str(training.get("lr_scheduler", "step") or "none").lower()
    lr0 = float(training.get("lr0", 0.0005))
    if name == "none":
        return None
    if name == "step":
        def step(epoch: int, _lr: float) -> float:
            stage = sum(epoch >= b for b in STEP_LR_BOUNDARIES)
            return lr0 * STEP_LR_FACTORS[stage]
        return step

    def cosine(epoch: int, _lr: float) -> float:
        return lr0 * 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, epochs)))
    return cosine


# --- Data -----------------------------------------------------------------
def _build_datasets(
    cfg: Dict[str, Any], training: Dict[str, Any], seed: int,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str], int]:
    train_dir = resolve_dataset_dir(CONFIG_PATH, cfg, "train")
    val_dir = resolve_dataset_dir(CONFIG_PATH, cfg, "val")
    if train_dir == val_dir:
        raise ValueError(
            f"[config] 'train' and 'val' in {CONFIG_PATH.name} both resolve to {train_dir}; "
            f"best.keras would be selected on training data."
        )

    class_names = list_classes(train_dir)
    val_classes = list_classes(val_dir)
    if val_classes != class_names:
        raise ValueError(
            f"[config] train/val expose different class folders: "
            f"train={class_names} val={val_classes}."
        )

    batch = int(training.get("batch", 100))
    train_paths, train_labels = index_split(train_dir, class_names)
    val_paths, val_labels = index_split(val_dir, class_names)
    present = set(train_labels)
    empty = [name for i, name in enumerate(class_names) if i not in present]
    if empty:
        raise ValueError(f"[config] Class folder(s) with no training .wav files in {train_dir}: {empty}.")
    check_wavs(train_paths + val_paths)
    augmentation = {
        "time_shift_ms": float(training.get("time_shift_ms", 100)),
    }
    train_ds = build_dataset(train_paths, train_labels, batch, training=True, seed=seed,
                             augmentation=augmentation)
    val_ds = build_dataset(val_paths, val_labels, batch)
    print(f"[train] Data: train={len(train_paths)} ({train_dir}) val={len(val_paths)} ({val_dir})")
    return train_ds, val_ds, class_names, math.ceil(len(train_paths) / batch)


# --- main() (Section 6, item 17) -----------------------------------------
def main() -> None:
    weights_path, training, cfg = load_config()
    epochs = int(training.get("epochs", 36))
    seed = int(training.get("seed", 42))

    run_name = f"{RUN_NAME_PREFIX}{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    save_dir = _resolve_save_dir(OUTPUT_PROJECT, run_name)
    log_capture = LogCaptureCallback(save_dir)
    log_capture.on_train_start()
    print(f"[train] Run directory: {save_dir}")

    interrupted = False
    started = False
    save_plots = bool(training.get("save_plots", True))
    try:
        _describe_device(str(training.get("device", "auto")))
        keras.utils.set_random_seed(seed)
        train_ds, val_ds, class_names, steps = _build_datasets(cfg, training, seed)
        print(
            "[train] Class IDs (sorted folder order): "
            + ", ".join(f"{i}->{c}" for i, c in enumerate(class_names))
        )
        # Persist the resolved config + class order alongside the run; an absolute
        # 'path' keeps it usable as --data for tflite_conversion.py.
        base_dir = resolve_base_dir(CONFIG_PATH, cfg)
        with (save_dir / "train_config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump({**cfg, "path": str(base_dir), "class_names": class_names}, f, sort_keys=False)
        (save_dir / "labels.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")

        model = _build_model_for_mode(weights_path, class_names)
        _apply_freeze(model, cfg.get("retraining", {}).get("freeze"))
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=float(training.get("lr0", 0.0005))),
            loss=keras.losses.SparseCategoricalCrossentropy(),
            metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        )
        n_trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
        print(f"[train] Model: {MODEL_VARIANT} input={INPUT_SHAPE} classes={len(class_names)} "
              f"trainable params={n_trainable}")

        callbacks: List[keras.callbacks.Callback] = []
        schedule = _lr_schedule(training, epochs)
        if schedule is not None:
            callbacks.append(keras.callbacks.LearningRateScheduler(schedule))
        # PeriodicValidation must run before the callbacks that read val_* logs.
        callbacks += [
            PeriodicValidation(val_ds, int(training.get("eval_interval", 1)), epochs),
            StepLogger(int(training.get("log_interval", 200)), steps, epochs),
            MetricsAndCheckpoints(save_dir, int(training.get("save_period", 10)), epochs),
            EpochEtaCallback(epochs),
        ]

        started = True
        model.fit(train_ds, epochs=epochs, callbacks=callbacks, verbose=0)
        print(f"[train] Done. Weights: {save_dir / 'weights'}")
    except KeyboardInterrupt:
        interrupted = True
        print("[train] Interrupted by user.")
    except Exception:
        print("[train] Exception during training.")
        traceback.print_exc()  # while the tee is active, so train.log keeps the stack trace
        raise
    finally:
        if started and save_plots:
            try:
                plot_training_metrics(save_dir)
            except Exception as plot_exc:  # never mask the training error
                print(f"[plot] Plot generation failed: {plot_exc}")
        elif started:
            print("[plot] Plot generation disabled by save_plots=false.")
        log_capture.on_train_end()

    if interrupted:
        sys.exit(128 + signal.SIGINT)


if __name__ == "__main__":
    main()
