#!/usr/bin/env python3
# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause
"""Config-driven YOLOX-tiny training wrapper for LibreYOLO.

Reads config.yaml (next to this file) and trains the YOLOX-tiny architecture
in one of two modes controlled by ``retraining.retraining_model_path``::

    retraining_model_path: null            # train from scratch (freeze must be null)
    retraining_model_path: LibreYOLOXt.pt  # auto-download tiny pretrained weights

Usage:
    python train.py
"""

from __future__ import annotations

import atexit
import json
import shutil
import signal
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import TextIO

import yaml

from libreyolo import LibreYOLO, LibreYOLOX
from libreyolo.training.callbacks import TrainEpochEvent
from libreyolo.utils.serialization import load_untrusted_torch_file


# -----------------------------------------------------------------------------
# Fixed configuration — this wrapper only supports YOLOX-tiny.
# -----------------------------------------------------------------------------
CONFIG_PATH = Path(__file__).with_name("config.yaml")
MODEL_DIR = Path(__file__).with_name("model")
MODEL_SIZE = "t"
CANONICAL_TINY_WEIGHTS = f"LibreYOLOX{MODEL_SIZE}.pt"

# Fixed output layout — every run lands under this project folder.
OUTPUT_PROJECT = Path(__file__).with_name("checkpoints")
RUN_NAME_PREFIX = "run-"

# Allowed YAML keys per section. Any other key raises a clear error.
DATASET_KEYS = ("path", "train", "val", "names")
# 'test' is accepted but optional; training never reads it.
OPTIONAL_DATASET_KEYS = ("test",)
RETRAINING_KEYS = {"freeze", "retraining_model_path"}
# Any other top-level key (e.g. a leftover 'model:' block) is rejected.
ALLOWED_TOP_LEVEL = {
    *DATASET_KEYS, *OPTIONAL_DATASET_KEYS, "training", "retraining", "nc", "annotations",
}


def _require_mapping(config: dict, key: str) -> dict:
    """Return a required configuration section as a mapping.

    Args:
        config: Parsed top-level YAML configuration.
        key: Name of the section to retrieve.

    Returns:
        The section value as a dictionary.

    Raises:
        ValueError: If the section is missing or is not a mapping.
    """
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(
            f"'{key}' must be a YAML mapping in {CONFIG_PATH.name} "
            f"(a block of key: value lines under '{key}:')."
        )
    return value


def _reject_unknown(section: str, values: dict, allowed: set[str]) -> None:
    """Reject configuration keys that are not in the section's allowlist.

    Args:
        section: Human-readable name of the configuration section.
        values: Parsed values belonging to the section.
        allowed: Keys supported by the section.

    Raises:
        ValueError: If ``values`` contains unsupported keys.
    """
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown '{section}' parameter(s) in {CONFIG_PATH.name}: "
            f"{', '.join(unknown)}. Allowed: {', '.join(sorted(allowed))}."
        )


def _unwrap_state_dict(state_dict: dict) -> dict:
    """Extract the weight mapping from common wrapped checkpoint formats.

    Args:
        state_dict: Checkpoint mapping, possibly containing a nested model.

    Returns:
        The first recognized nested weight mapping, or ``state_dict`` itself.
    """
    for key in ("ema", "ema_net", "net", "model", "state_dict"):
        nested = state_dict.get(key)
        if isinstance(nested, dict):
            return nested
    return state_dict


def detect_checkpoint_size(checkpoint: str) -> str | None:
    """Detect the YOLOX model size encoded in a checkpoint.

    Args:
        checkpoint: Path to the checkpoint file.

    Returns:
        The detected YOLOX size letter, or ``None`` if it cannot be detected.
    """
    loaded = load_untrusted_torch_file(
        checkpoint, map_location="cpu", context="size detection"
    )
    if not isinstance(loaded, dict):
        return None
    return LibreYOLOX.detect_size(_unwrap_state_dict(loaded))


def _resolve_retraining_path(value: str) -> str:
    """Return "" (train from scratch) or the local path where tiny weights live.

    Only two YAML values are accepted for ``retraining.retraining_model_path``:
      * null / ""            -> train from scratch
      * ``LibreYOLOXt.pt``   -> auto-download tiny pretrained weights to ./model/
    Any other value is rejected with a clear message.

    Args:
        value: Configured pretrained-weight filename, or an empty string.

    Returns:
        An empty string for scratch training, or the resolved local weight path.

    Raises:
        ValueError: If ``value`` is not one of the supported settings.
    """
    if not value:
        return ""

    if value == CANONICAL_TINY_WEIGHTS:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        return str((MODEL_DIR / CANONICAL_TINY_WEIGHTS).resolve())

    raise ValueError(
        f"'retraining.retraining_model_path' must be either null (train from scratch) "
        f"or '{CANONICAL_TINY_WEIGHTS}' (auto-download tiny pretrained weights). "
        f"Got: {value!r}."
    )


def load_config() -> tuple[str, int, dict]:
    """Load the YAML configuration and prepare arguments for training.

    Returns:
        A tuple containing the pretrained-weight path (empty for scratch
        training), class count, and keyword arguments for ``LibreYOLO.train``.

    Raises:
        FileNotFoundError: If the adjacent configuration file is missing.
        ValueError: If the configuration has invalid types, keys, or values.
    """
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Config file not found: {CONFIG_PATH}")

    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file) or {}

    if not isinstance(config, dict):
        raise ValueError(
            f"{CONFIG_PATH.name} must contain a YAML mapping at the top level "
            "(key: value pairs, not a list or scalar)."
        )

    missing = [key for key in DATASET_KEYS if key not in config]
    if missing:
        raise ValueError(
            f"Missing top-level dataset parameter(s) in {CONFIG_PATH.name}: "
            f"{', '.join(missing)}."
        )

    training_config = _require_mapping(config, "training")
    retraining_config = _require_mapping(config, "retraining")

    # Config exposes 'image_size'; LibreYOLO.train() expects the kwarg 'imgsz'.
    if "image_size" in training_config:
        training_config["imgsz"] = training_config.pop("image_size")

    # YOLOX downsamples by 32; other sizes crash inside the FPN with a tensor-size error.
    imgsz = training_config.get("imgsz")
    if imgsz is not None and (
        isinstance(imgsz, bool) or not isinstance(imgsz, int) or imgsz < 32 or imgsz % 32
    ):
        raise ValueError(
            f"'training.image_size' must be a positive multiple of 32 (e.g. 224, 320, 416); "
            f"got {imgsz!r}."
        )

    unknown_top = sorted(set(config) - ALLOWED_TOP_LEVEL)
    if unknown_top:
        raise ValueError(
            f"Unknown top-level key(s) in {CONFIG_PATH.name}: {', '.join(unknown_top)}. "
            "The old 'model:' block was removed; put 'retraining_model_path' and "
            "'freeze' under 'retraining:'."
        )

    _reject_unknown("retraining", retraining_config, RETRAINING_KEYS)

    # Pull retraining_model_path out so it isn't forwarded to LibreYOLO.train().
    raw_value = retraining_config.pop("retraining_model_path", None)
    if raw_value is None:
        raw_value = ""
    if not isinstance(raw_value, str):
        raise ValueError(
            "'retraining.retraining_model_path' must be null or a string "
            f"('' for scratch, or '{CANONICAL_TINY_WEIGHTS}' to auto-download)."
        )
    weights_path = _resolve_retraining_path(raw_value.strip())

    duplicates = sorted(set(training_config) & set(retraining_config))
    if duplicates:
        raise ValueError(
            f"These fields may not appear in both 'training' and 'retraining' in "
            f"{CONFIG_PATH.name}: {', '.join(duplicates)}."
        )

    # ---- retraining.freeze -------------------------------------------------
    freeze = retraining_config.get("freeze")

    # Identity checks so `freeze: false` isn't silently treated as `0`.
    freeze_disabled = freeze is None or freeze is False or freeze == 0
    if not freeze_disabled and not weights_path:
        raise ValueError(
            "'retraining.freeze' is set but 'retraining.retraining_model_path' is null. "
            "Freezing layers on a randomly-initialized model leaves those layers "
            "untrained and the model will not learn. Fix one of:\n"
            f" - set 'retraining.freeze: null' to train all layers from scratch."
        )

    # ---- nc / names -------------------------------------------------------
    nc = config.get("nc")
    if isinstance(nc, bool) or not isinstance(nc, int) or nc < 1:
        raise ValueError("'nc' must be a positive integer (number of classes).")

    names = config.get("names")
    if not isinstance(names, (dict, list)):
        raise ValueError(
            "'names' must be a mapping like '0: car\\n1: bus' or a list of labels."
        )
    if len(names) != nc:
        raise ValueError(
            f"'nc' is {nc} but 'names' has {len(names)} entries — they must match."
        )

    # ---- assemble the kwargs for LibreYOLO.train() ------------------------
    train_config = {
        **training_config,
        **retraining_config,
        "pretrained": bool(weights_path),
    }

    # Output layout is fixed in this wrapper; ignore any legacy YAML overrides.
    for legacy_key in ("project", "name", "exist_ok"):
        if train_config.pop(legacy_key, None) is not None:
            print(
                f"[config] '{legacy_key}' is ignored; runs are always written "
                f"under '{OUTPUT_PROJECT.name}/{RUN_NAME_PREFIX}<timestamp>' "
                "with exist_ok=false."
            )

    train_config["project"] = str(OUTPUT_PROJECT.resolve())
    train_config["name"] = f"{RUN_NAME_PREFIX}{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    train_config["exist_ok"] = False

    return weights_path, nc, train_config


def _resolve_save_dir(train_config: dict) -> Path | None:
    """Find the output directory created for the configured training run.

    Args:
        train_config: Training arguments containing the project and run name.

    Returns:
        The exact or newest matching run directory, or ``None`` if unavailable.
    """
    project = train_config.get("project")
    name = train_config.get("name")
    if not project or not name:
        return None
    save_dir = Path(project) / str(name)
    if save_dir.exists():
        return save_dir
    # exist_ok=false makes LibreYOLO append 2,3,... — pick the newest match.
    candidates = [p for p in Path(project).glob(f"{name}*") if p.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def plot_training_metrics(save_dir: Path) -> None:
    """Plot available training losses and validation metrics for a run.

    Metrics are read from ``metrics.jsonl``. A loss curve and a validation
    metrics curve are saved independently when their data is available.

    Args:
        save_dir: Training run directory containing the metrics file.
    """
    metrics_file = save_dir / "metrics.jsonl"
    if not metrics_file.exists():
        print(f"[plot] {metrics_file} not found; skipping plots.")
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib is not installed; skipping plots. Install with: pip install matplotlib")
        return

    records: list[dict] = []
    with metrics_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    # Drop records without an epoch — they can't be plotted on the x-axis.
    records = [r for r in records if r.get("epoch") is not None]
    if not records:
        print(f"[plot] {metrics_file} has no usable records; skipping plots.")
        return

    def _series(key: str) -> list[tuple]:
        """Collect epoch/value pairs for a metric present in the records.

        Args:
            key: Metric key to retrieve from each record.

        Returns:
            Epoch/value pairs for records containing that metric.
        """
        return [(r["epoch"], r[key]) for r in records if r.get(key) is not None]

    # (metric_key_in_jsonl, human_label_for_legend)
    loss_candidates = [
        ("train/loss", "train/loss"),
        # 'metrics/loss' appears only when 'training.val_loss: true' is set.
        ("metrics/loss", "val/loss"),
    ]
    acc_candidates = [
        ("metrics/mAP50", "mAP@50"),
        ("metrics/mAP50-95", "mAP@50-95"),
    ]
    loss_series = {label: pts for key, label in loss_candidates if (pts := _series(key))}
    acc_series = {label: pts for key, label in acc_candidates if (pts := _series(key))}

    if loss_series:
        fig, ax = plt.subplots(figsize=(8, 5))
        for label, points in loss_series.items():
            xs, ys = zip(*points)
            ax.plot(xs, ys, marker="o", label=label)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.set_title(f"Training loss - {save_dir.name}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        out = save_dir / "loss_curve.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"[plot] Saved {out}")
    else:
        print("[plot] No loss metrics found; loss_curve.png not generated.")

    if acc_series:
        fig, ax = plt.subplots(figsize=(8, 5))
        for label, points in acc_series.items():
            xs, ys = zip(*points)
            ax.plot(xs, ys, marker="o", label=label)
        ax.set_xlabel("epoch")
        ax.set_ylabel("score")
        ax.set_title(f"Validation metrics - {save_dir.name}")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
        ax.legend()
        fig.tight_layout()
        out = save_dir / "accuracy_curve.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"[plot] Saved {out}")
    else:
        print("[plot] No validation metrics found; accuracy_curve.png not generated.")


def _format_duration(seconds: float) -> str:
    """Format a non-negative duration using compact hour/minute units.

    Args:
        seconds: Duration to format, in seconds.

    Returns:
        A human-readable duration such as ``"2h 03m"`` or ``"18s"``.
    """
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


class FullTrainingEta:
    """Print the estimated time remaining after each completed epoch."""

    def __init__(self) -> None:
        """Initialize the per-epoch timing history."""
        self.epoch_seconds: list[float] = []

    def on_train_epoch_end(self, event: TrainEpochEvent) -> None:
        """Report epoch losses and estimate the remaining training time.

        Args:
            event: Training callback data for the completed epoch.
        """
        self.epoch_seconds.append(float(event.epoch_seconds))
        average_epoch = sum(self.epoch_seconds) / len(self.epoch_seconds)
        completed = event.epoch
        remaining_epochs = max(event.total_epochs - completed, 0)
        remaining = average_epoch * remaining_epochs
        losses = event.train_loss_items
        print(
            f"[train] Epoch {completed}/{event.total_epochs} completed | "
            f"loss: {event.train_loss:.4f}, "
            f"iou: {losses.get('iou', 0.0):.4f}, "
            f"obj: {losses.get('obj', 0.0):.4f}, "
            f"cls: {losses.get('cls', 0.0):.4f}, "
            f"l1: {losses.get('l1', 0.0):.4f} | "
            f"full training remaining: {_format_duration(remaining)}",
            flush=True,
        )


class _TeeStream:
    def __init__(self, terminal: TextIO, log_file: TextIO) -> None:
        """Initialize a stream that mirrors output to a log file.

        Args:
            terminal: Original stream that receives the output.
            log_file: Open log stream receiving the same output.
        """
        self.terminal = terminal
        self.log_file = log_file

    def write(self, text: str) -> int:
        """Write text to both streams and return the terminal's count.

        Args:
            text: Text to write to the terminal and log.

        Returns:
            Number of characters reported written by the terminal stream.
        """
        written = self.terminal.write(text)
        self.log_file.write(text)
        return written

    def flush(self) -> None:
        """Flush buffered output in both underlying streams."""
        self.terminal.flush()
        self.log_file.flush()

    def __getattr__(self, name: str):
        """Delegate stream attributes not defined by this wrapper.

        Args:
            name: Attribute name requested by the caller.

        Returns:
            The corresponding attribute from the terminal stream.
        """
        return getattr(self.terminal, name)


class TrainingLogCapture:
    """Tee stdout and stderr to the run log for the training lifecycle."""

    def __init__(self) -> None:
        """Initialize empty stream and log-file references."""
        self.log_file: TextIO | None = None
        self.stdout: TextIO | None = None
        self.stderr: TextIO | None = None

    def on_train_start(self, event) -> None:
        """Redirect standard output and error to the run's training log.

        Args:
            event: Training-start callback data containing the run directory.
        """
        log_path = Path(event.save_dir) / "train.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = log_path.open("a", encoding="utf-8", buffering=1)
        self.stdout = sys.stdout
        self.stderr = sys.stderr
        sys.stdout = _TeeStream(self.stdout, self.log_file)
        sys.stderr = _TeeStream(self.stderr, self.log_file)

    def on_train_end(self, event) -> None:
        """Restore standard streams after successful training.

        Args:
            event: Training-end callback data (unused).
        """
        self._close()

    def on_train_exception(self, event) -> None:
        """Restore standard streams after a training exception.

        Args:
            event: Training-exception callback data (unused).
        """
        self._close()

    def _close(self) -> None:
        """Restore captured standard streams and close the run log."""
        if self.stdout is not None:
            sys.stdout = self.stdout
            self.stdout = None
        if self.stderr is not None:
            sys.stderr = self.stderr
            self.stderr = None
        if self.log_file is not None:
            self.log_file.close()
            self.log_file = None


def _disable_status_json() -> None:
    # status.json is write-only telemetry for `libreyolo monitor`; nothing reads
    # it. Neutralise only the status write (metrics.jsonl/train.log are separate).
    from libreyolo.training.artifacts import TrainingStatusCallback

    TrainingStatusCallback._write = lambda self, save_dir, **fields: None  # type: ignore[assignment]


def _suppress_validation_val_dir() -> None:
    # The library validator always mkdir()s a save dir; point it at a throwaway
    # temp dir so no val/ folder lands in the run (metrics stay in metrics.jsonl).
    from libreyolo.validation.base import BaseValidator

    tmp = tempfile.mkdtemp(prefix="libreyolo_val_")
    atexit.register(shutil.rmtree, tmp, True)
    orig_setup = BaseValidator._setup

    def _patched_setup(self, **kwargs) -> None:
        self.config.save_dir = tmp
        orig_setup(self, **kwargs)

    BaseValidator._setup = _patched_setup  # type: ignore[assignment]


def _describe_device() -> tuple[bool, str]:
    """Determine CUDA availability and provide a concise device label.

    Returns:
        A pair containing CUDA availability and either ``"GPU"`` or ``"CPU"``.
    """
    import torch

    cuda_avail = bool(torch.cuda.is_available())
    return cuda_avail, "GPU" if cuda_avail else "CPU"


def _adapt_config_to_device(train_config: dict, cuda_available: bool) -> None:
    """Disable training options that require CUDA when using a CPU.

    Args:
        train_config: Mutable training options passed to ``LibreYOLO.train``.
        cuda_available: Whether a CUDA device is available.
    """
    if cuda_available:
        return
    for key, reason in (
        ("amp", "AMP (mixed precision) requires CUDA"),
        ("sync_bn", "SyncBatchNorm requires distributed CUDA"),
        ("cuda_graph", "CUDA graphs require CUDA"),
    ):
        if train_config.get(key):
            print(f"[train] Disabling '{key}' on CPU ({reason}).")
            train_config[key] = False


def main() -> None:
    """Load configuration, build the model, and run YOLOX-tiny training.

    Handles pretrained and scratch initialization, device-specific options,
    training callbacks, output plots, and keyboard interruption.
    """
    weights_path, nc, train_config = load_config()

    if weights_path:
        if Path(weights_path).exists():
            print(f"[train] Using tiny pretrained weights: {weights_path}")
        else:
            print(
                f"[train] '{CANONICAL_TINY_WEIGHTS}' not found locally; "
                f"auto-downloading to {weights_path}."
            )

        model = LibreYOLO(weights_path, size=MODEL_SIZE)
        # LibreYOLO leaves its download lock file behind; it is not needed after loading.
        Path(f"{weights_path}.download.lock").unlink(missing_ok=True)

        # Sanity-check the downloaded/cached weights are actually YOLOX-tiny.
        detected_size = detect_checkpoint_size(weights_path)
        if detected_size is None:
            print(
                f"[train] Warning: '{Path(weights_path).name}' has no YOLOX "
                "stem-channel signature; cannot verify it is a tiny checkpoint."
            )
        elif detected_size != MODEL_SIZE:
            raise ValueError(
                f"Downloaded weights at '{weights_path}' are YOLOX-"
                f"{detected_size}, not YOLOX-{MODEL_SIZE}. Delete the file and "
                "re-run to force a clean download."
            )
    else:
        device = train_config.get("device", "auto") or "auto"
        seed = int(train_config.get("seed", 0) or 0)
        print(
            f"[train] No retraining weights set; building YOLOX-{MODEL_SIZE} "
            f"from scratch with {nc} classes."
        )
        model = LibreYOLOX._from_scratch(
            size=MODEL_SIZE, nb_classes=nc, device=device, seed=seed
        )

    # Device summary and CPU auto-adaptation of GPU-only knobs.
    cuda_available, device_label = _describe_device()
    print(f"[train] Device: {device_label}")
    _adapt_config_to_device(train_config, cuda_available)

    # Disabling status.json and the validation val/ folder; training metrics still land in metrics.jsonl/train.log.
    _disable_status_json()
    _suppress_validation_val_dir()

    interrupted = False
    try:
        model.train(
            data=str(CONFIG_PATH),
            callbacks=[FullTrainingEta(), TrainingLogCapture()],
            **train_config,
        )
    except KeyboardInterrupt:
        interrupted = True
        print("[train] Interrupted by user.")
    except Exception:
        print("[train] Exception during training.")
        raise
    finally:
        if not train_config.get("save_plots", False):
            print("[plot] Plot generation disabled by save_plots=false.")
        else:
            save_dir = _resolve_save_dir(train_config)
            if save_dir is None:
                print("[plot] Could not resolve output directory; skipping plots.")
            else:
                try:
                    plot_training_metrics(save_dir)
                except Exception as exc:
                    print("[plot] Failed to generate plots:", exc)

    if interrupted:
        # Conventional exit code for SIGINT (128 + SIGINT=2).
        sys.exit(128 + signal.SIGINT)


if __name__ == "__main__":
    main()
