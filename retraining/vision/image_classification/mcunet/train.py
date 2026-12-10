# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause AND MIT
#
# Portions derived from MCUNet (https://github.com/mit-han-lab/mcunet), Copyright (c) 2022 MIT HAN Lab,
# licensed under the MIT License (the patched forward() below follows mcunet/model_zoo proxyless_nets.py).
# See LICENSE.md, Third-party notices.
"""train.py -- config-driven wrapper around mit-han-lab/mcunet's mcunet-in0.

Two mutually-exclusive modes (selected purely by ``retraining.retraining_model_path``):

    A. Train from scratch                -> ``retraining_model_path: null``,
                                            ``freeze: null``
    B. Retrain from the canonical            ``retraining_model_path: mcunet-in0.pth``,
       pretrained checkpoint             ->  ``freeze: null | backbone``

Usage:
    python train.py           # reads config.yaml next to this script
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import types
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional; fall back to plain iteration.
    def tqdm(iterable, **_kwargs):  # type: ignore[no-redef]
        return iterable


# --- Fixed constants (Section 6, item 5) ----------------------------------
CONFIG_PATH: Path = Path(__file__).with_name("config.yaml")
MODEL_DIR: Path = Path(__file__).with_name("model")
MODEL_VARIANT: str = "mcunet-in0"
CANONICAL_PRETRAINED: str = "mcunet-in0.pth"
OUTPUT_PROJECT: Path = Path(__file__).with_name("checkpoints")
RUN_NAME_PREFIX: str = "run-"

# mcunet ships only a model factory and has no pip-installed trainer. Instead of
# requiring `pip install git+.../mcunet.git`, clone the repo locally (depth 1)
# and put it on sys.path, mirroring mcu_download_model.py.
MCUNET_GIT_URL: str = "https://github.com/mit-han-lab/mcunet.git"
MCUNET_LOCAL_REPO: Path = Path(__file__).with_name("third_party") / "mcunet"

# Early stopping: halt if val_loss doesn't improve by at least EARLY_STOP_MIN_DELTA
# for this many consecutive validations. best.pth still tracks best val_top1.
EARLY_STOP_PATIENCE: int = 5
EARLY_STOP_MIN_DELTA: float = 0.001


def _ensure_mcunet_repo() -> str:
    """Clone the mcunet repo (depth 1) on first use and return its path."""
    if (MCUNET_LOCAL_REPO / "mcunet").is_dir():
        print(f"[train] Using local mcunet repo: {MCUNET_LOCAL_REPO}")
    else:
        print(f"[train] Cloning mcunet repo into {MCUNET_LOCAL_REPO} ...")
        MCUNET_LOCAL_REPO.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", MCUNET_GIT_URL, str(MCUNET_LOCAL_REPO)],
            check=True,
        )
    return str(MCUNET_LOCAL_REPO)


def _cleanup_mcunet_repo() -> None:
    """Remove the cloned repo and drop mcunet from sys.path / sys.modules.

    Safe to call after the model is built: the constructed nn.Module keeps its
    class references in memory, and checkpointing only serializes state_dict
    tensors -- so training never re-imports mcunet.
    """
    repo = str(MCUNET_LOCAL_REPO)
    third_party_dir = MCUNET_LOCAL_REPO.parent
    if repo in sys.path:
        sys.path.remove(repo)
    if MCUNET_LOCAL_REPO.is_dir():
        print(f"[train] Removing cloned mcunet repo: {MCUNET_LOCAL_REPO}")
        shutil.rmtree(MCUNET_LOCAL_REPO, ignore_errors=True)
    if third_party_dir.is_dir() and not any(third_party_dir.iterdir()):
        third_party_dir.rmdir()
    for mod_name in list(sys.modules.keys()):
        if mod_name == "mcunet" or mod_name.startswith("mcunet."):
            del sys.modules[mod_name]


def _load_mcunet_build_model():
    """Return mcunet.model_zoo.build_model, cloning the repo on first use."""
    repo = _ensure_mcunet_repo()
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from mcunet.model_zoo import build_model as build
    return build

# --- Schema constants (Section 6, item 6) ---------------------------------
DATASET_KEYS: Tuple[str, ...] = ("path", "train", "val")
RETRAINING_KEYS: frozenset = frozenset({"freeze", "retraining_model_path"})
# Every 'training' key train.py reads; anything else (e.g. a typo) is rejected.
TRAINING_KEYS: frozenset = frozenset({
    "epochs", "batch", "image_size", "device", "workers", "seed",
    "optimizer", "lr0", "learning_rate", "weight_decay", "momentum", "nesterov",
    "lr_scheduler", "warmup_epochs", "step_size", "gamma", "grad_clip", "label_smoothing",
    "amp", "save_period", "eval_interval", "val_loss", "save_plots", "log_interval",
})
ALLOWED_TOP_LEVEL: frozenset = frozenset({"training", "retraining", "test", *DATASET_KEYS})

# GPU-only training knobs -- auto-disabled on CPU (Section 4.5, Input #12).
GPU_ONLY_KEYS: Tuple[str, ...] = ("amp",)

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


# --- Checkpoint helpers (Section 6, item 8) -------------------------------
def _unwrap_state_dict(obj: Any) -> Dict[str, torch.Tensor]:
    """Unwrap upstream/zoo/DataParallel checkpoints into a flat state_dict."""
    if not isinstance(obj, dict):
        raise ValueError(f"[config] Loaded checkpoint is not a dict; got {type(obj).__name__}.")
    for key in ("state_dict", "model", "net", "weights"):
        inner = obj.get(key)
        if isinstance(inner, dict) and all(isinstance(k, str) for k in inner.keys()):
            obj = inner
            break
    return {k[7:] if k.startswith("module.") else k: v for k, v in obj.items()}


def detect_checkpoint_variant(state_dict: Dict[str, torch.Tensor]) -> Optional[str]:
    """Best-effort marker check; returns variant name if identifiable, else None.

    mcunet zoo .pths do not embed a variant tag, so we can only sanity-check
    that the state_dict has the expected top-level keys.
    """
    if not any(k.startswith("first_conv.") for k in state_dict):
        return None
    if not any(k.startswith("classifier.") for k in state_dict):
        return None
    return MODEL_VARIANT  # shape mismatch is caught later by load_state_dict.


# --- Retraining path resolution (Section 6, item 9) -----------------------
def _resolve_retraining_path(value: Optional[str]) -> str:
    if value in (None, "", False):
        return ""
    if value != CANONICAL_PRETRAINED:
        raise ValueError(
            f"[config] retraining.retraining_model_path must be either null or "
            f"'{CANONICAL_PRETRAINED}'; got {value!r}."
        )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return str(MODEL_DIR / CANONICAL_PRETRAINED)


# --- Config loader (Section 6, item 10) -----------------------------------
def load_config() -> Tuple[str, int, Dict[str, Any], Dict[str, Any]]:
    """Return (weights_path_or_empty, train_config, full_cfg)."""
    if not CONFIG_PATH.is_file():
        raise ValueError(f"[config] {CONFIG_PATH} not found.")
    with CONFIG_PATH.open("r") as f:
        cfg = yaml.safe_load(f)
    cfg = _require_mapping(cfg, "<root>")
    _reject_unknown("<root>", cfg.keys(), ALLOWED_TOP_LEVEL)

    training = _require_mapping(cfg.get("training", {}), "training")
    retraining = _require_mapping(cfg.get("retraining", {}), "retraining")
    _reject_unknown("retraining", retraining.keys(), RETRAINING_KEYS)

    overlap = sorted(set(training.keys()) & set(retraining.keys()))
    if overlap:
        raise ValueError(
            f"[config] Key(s) present in both 'training' and 'retraining' of "
            f"{CONFIG_PATH.name}: {overlap}."
        )

    for k in DATASET_KEYS:
        if k not in cfg:
            raise ValueError(f"[config] Missing dataset key '{k}' in {CONFIG_PATH.name}.")

    weights_path = _resolve_retraining_path(retraining.get("retraining_model_path"))

    # 4.3 fixed output layout: strip and warn about stray project/name/exist_ok
    for stray in ("project", "name", "exist_ok"):
        if stray in training:
            training.pop(stray)
            print(f"[config] Ignoring 'training.{stray}': the wrapper owns run-folder layout.")
    _reject_unknown("training", training.keys(), TRAINING_KEYS)

    # 4.4 freeze / from-scratch coupling
    freeze = retraining.get("freeze")
    if freeze not in (None, False, 0) and freeze not in FREEZE_TARGETS:
        raise ValueError(
            f"[config] 'retraining.freeze' must be null or one of {sorted(FREEZE_TARGETS)}; "
            f"got {freeze!r}."
        )
    if not weights_path and freeze not in (None, False, 0):
        raise ValueError(
            f"[config] 'retraining.freeze' must be null when training from scratch "
            f"(retraining_model_path is null in {CONFIG_PATH.name})."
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
    with metrics_path.open("r") as f:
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

    epochs = [r["epoch"] for r in records]

    # -- Loss chart --------------------------------------------------------
    loss_series: List[Tuple[str, List[Optional[float]]]] = [
        ("train_loss", [r.get("train_loss") for r in records]),
        ("val_loss", [r.get("val_loss") for r in records]),
    ]
    if any(any(v is not None for v in series) for _, series in loss_series):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for name, series in loss_series:
            xs = [(e, v) for e, v in zip(epochs, series) if v is not None]
            if xs:
                ax.plot([e for e, _ in xs], [v for _, v in xs], label=name, marker=".")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.set_title(f"{MODEL_VARIANT} training loss")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(save_dir / "loss_curve.png", dpi=150)
        plt.close(fig)
    else:
        print("[plot] No loss metrics found; loss_curve.png not generated.")

    # -- Score chart (classification: top-1, top-5) ------------------------
    score_series: List[Tuple[str, List[Optional[float]]]] = [
        ("train_top1", [r.get("train_top1") for r in records]),
        ("val_top1", [r.get("val_top1") for r in records]),
        ("val_top5", [r.get("val_top5") for r in records]),
    ]
    if any(any(v is not None for v in series) for _, series in score_series):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for name, series in score_series:
            xs = [(e, v / 100.0) for e, v in zip(epochs, series) if v is not None]
            if xs:
                ax.plot([e for e, _ in xs], [v for _, v in xs], label=name, marker=".")
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy")
        ax.set_title(f"{MODEL_VARIANT} validation accuracy")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(save_dir / "accuracy_curve.png", dpi=150)
        plt.close(fig)
    else:
        print("[plot] No accuracy metrics found; accuracy_curve.png not generated.")


# --- ETA callback (Section 6, item 13 + Section 4.7) ----------------------
def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m}m {s}s"


class EpochEtaCallback:
    """Prints one ETA line per epoch (Section 4.7).

    The `event` dict is populated by this wrapper's own training loop (mcunet
    has no callback event object). Format matches the template line-by-line.
    """

    def __init__(self) -> None:
        self._epoch_seconds: List[float] = []

    def on_train_epoch_start(self, event: Dict[str, Any]) -> None:
        self._t0 = time.perf_counter()

    def on_train_epoch_end(self, event: Dict[str, Any]) -> None:
        elapsed = time.perf_counter() - getattr(self, "_t0", time.perf_counter())
        self._epoch_seconds.append(elapsed)
        avg = sum(self._epoch_seconds) / len(self._epoch_seconds)
        done = int(event.get("epoch", len(self._epoch_seconds)))
        total = int(event.get("epoch_total", done))
        remaining = _format_duration(avg * max(0, total - done))
        loss = event.get("train_loss", float("nan"))
        loss_items = event.get("train_loss_items", {}) or {}
        item_str = " | ".join(f"{k}: {v:.4f}" for k, v in loss_items.items())
        parts = [
            f"[train] Epoch {done}/{total} completed",
            f"loss: {loss:.4f}",
        ]
        if item_str:
            parts.append(item_str)
        parts.append(f"remaining: {remaining}")
        print(" | ".join(parts))


# --- Log-tee callback (Section 6, item 14 + Section 4.8) ------------------
class _TeeStream:
    """Duplicates writes to a terminal stream and a file handle.

    __getattr__ forwards unknown attribute access to the terminal so callers
    that probe isatty()/fileno() (tqdm, rich, click, ...) keep working.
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
    """Tee-writes stdout + stderr to <save_dir>/train.log (Section 4.8)."""

    def __init__(self, save_dir: Path) -> None:
        self._save_dir = save_dir
        self._file = None
        self._stdout = None
        self._stderr = None

    def on_train_start(self, event: Dict[str, Any]) -> None:
        self._file = open(self._save_dir / "train.log", "a", buffering=1, encoding="utf-8")
        self._stdout, self._stderr = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(self._stdout, self._file)
        sys.stderr = _TeeStream(self._stderr, self._file)

    def on_train_end(self, event: Dict[str, Any]) -> None:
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


# 4.6 validation-artefact redirect: not applicable -- mcunet has no
# library-owned validation config to intercept. Skipped by design.


# --- Device summary + CPU auto-adapt (Section 6, item 16 + Section 4.5) ---
def _describe_device(preferred: str) -> Tuple[torch.device, bool]:
    want = (preferred or "auto").lower()
    if want == "auto":
        use_cuda = torch.cuda.is_available()
    elif want == "cpu":
        use_cuda = False
    elif want.startswith("cuda"):
        if not torch.cuda.is_available():
            print("[train] CUDA requested but not available; falling back to CPU.")
            use_cuda = False
        else:
            use_cuda = True
    else:
        raise ValueError(f"[config] Unknown training.device value: {preferred!r}.")
    device = torch.device(want if use_cuda and want.startswith("cuda") else ("cuda" if use_cuda else "cpu"))
    print(f"[train] Device: {'GPU' if use_cuda else 'CPU'} ({device})")
    return device, use_cuda


def _adapt_config_to_device(train_config: Dict[str, Any], device_is_gpu: bool) -> None:
    if device_is_gpu:
        return
    for key in GPU_ONLY_KEYS:
        if train_config.get(key):
            train_config[key] = False
            print(f"[train] Disabling '{key}' on CPU (mixed-precision autocast requires CUDA).")


# --- Model construction ---------------------------------------------------
def _swap_classifier_head(model: nn.Module, nc: int) -> None:
    """Resize the mcunet classifier head to `nc` classes, preserving bias/init."""
    head = model.classifier
    linear = getattr(head, "linear", head)
    in_features = linear.in_features
    if linear.out_features == nc:
        return
    bias = linear.bias is not None
    new_linear = nn.Linear(in_features, nc, bias=bias)
    stdv = 1.0 / math.sqrt(in_features)
    nn.init.uniform_(new_linear.weight, -stdv, stdv)
    if bias:
        nn.init.zeros_(new_linear.bias)
    if linear is head:
        model.classifier = new_linear
    else:
        head.linear = new_linear
        head.out_features = nc
    print(f"[train] Resized classifier head: {in_features} -> {nc} classes.")


def _patch_forward_fused_gap(model: nn.Module) -> None:
    """Replace the mcunet-in0 forward() with a fused global-avg-pool version.

    Mirrors the patch used by ruhmi-model-zoo's mcunet download_model.py so the
    trained model exports to ONNX with the same op sequence:
        first_conv -> blocks -> (feature_mix_layer) -> mean(dim=(2,3)) -> classifier
    Numerically equivalent to the original AdaptiveAvgPool2d + flatten path.
    """

    def _patched_forward(self, x):  # type: ignore[no-redef]
        x = self.first_conv(x)
        for block in self.blocks:
            x = block(x)
        if getattr(self, "feature_mix_layer", None) is not None:
            x = self.feature_mix_layer(x)
        x = x.mean(dim=(2, 3))
        x = self.classifier(x)
        return x

    model.forward = types.MethodType(_patched_forward, model)
    print("[train] Patched forward(): fused global-avg-pool (matches ruhmi-model-zoo export).")


def _apply_freeze(model: nn.Module, freeze: Optional[str]) -> List[str]:
    if freeze in (None, False, 0):
        return []
    if freeze != "backbone":
        raise ValueError(f"[config] Unsupported freeze target: {freeze!r}.")
    frozen: List[str] = []
    # feature_mix_layer belongs to the feature extractor; freeze it too so
    # 'backbone' is a strict head-only baseline. _train_one_epoch keeps these
    # modules in eval mode so their BatchNorm running stats stay fixed.
    for name in ("first_conv", "blocks", "feature_mix_layer"):
        module = getattr(model, name, None)
        if module is None:
            continue
        for p in module.parameters():
            p.requires_grad = False
        frozen.append(name)
    print(f"[train] Frozen modules: {', '.join(frozen)} (backbone freeze).")
    return frozen


def _build_model_for_mode(
    weights_path: str,
) -> Tuple[nn.Module, int, str]:
    """Return (model, resolution, description). Downloads / caches per Input #7."""
    _mcunet_build_model = _load_mcunet_build_model()
    if weights_path:
        local = Path(weights_path)
        if local.is_file():
            print(f"[train] Using cached weights: {local}")
            model, resolution, description = _mcunet_build_model(MODEL_VARIANT, pretrained=False)
            sd = _unwrap_state_dict(torch.load(str(local), map_location="cpu"))
            if detect_checkpoint_variant(sd) is None:
                print(f"[train] Warning: cached weights at {local} don't look like mcunet weights.")
            missing, unexpected = model.load_state_dict(sd, strict=False)
            if missing:
                print(f"[train] {len(missing)} keys missing from cached weights (first: {missing[:3]}).")
            if unexpected:
                print(f"[train] {len(unexpected)} unexpected keys ignored (first: {unexpected[:3]}).")
        else:
            print(f"[train] Auto-downloading pretrained weights via mcunet.model_zoo (net_id={MODEL_VARIANT})...")
            model, resolution, description = _mcunet_build_model(MODEL_VARIANT, pretrained=True)
            # Snapshot upstream weights locally so future runs skip the network.
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "net_id": MODEL_VARIANT}, str(local))
            print(f"[train] Cached pretrained weights to {local}.")
    else:
        print(f"[train] Building {MODEL_VARIANT} from scratch (random init).")
        model, resolution, description = _mcunet_build_model(MODEL_VARIANT, pretrained=False)

    _patch_forward_fused_gap(model)
    _cleanup_mcunet_repo()
    return model, resolution, description


# --- Data / optimizer / scheduler / loop helpers --------------------------
def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_dataset_path(base: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (base / p)


def _build_data_loaders(
    cfg: Dict[str, Any],
    training: Dict[str, Any],
    resolution: int,
) -> Tuple[DataLoader, DataLoader, int]:
    # Resolve 'path' relative to config.yaml's folder (not the CWD) so training
    # works regardless of where the script is launched from.
    base_value = Path(str(cfg.get("path", "."))).expanduser()
    base = base_value if base_value.is_absolute() else (CONFIG_PATH.parent / base_value)
    base = base.resolve()
    train_dir = _resolve_dataset_path(base, str(cfg["train"]))
    val_dir = _resolve_dataset_path(base, str(cfg["val"]))
    for p in (train_dir, val_dir):
        if not p.is_dir():
            raise ValueError(f"[config] Dataset folder not found: {p}")

    image_size = int(training.get("image_size") or resolution)
    # ---- PREPROCESSING -----------------------------------------------------
    # Byte-for-byte match with mit-han-lab/mcunet eval_torch.build_val_data_loader:
    #   * Normalize with mean=std=0.5 maps ToTensor's [0,1] range to [-1,1]
    #     (equivalent to the deployment calibration `arr / 127.5 - 1.0`).
    #   * Val: Resize short side to round(res*256/224), then CenterCrop(res).
    #   * Train: standard ImageNet RandomResizedCrop + HFlip on top of the same
    #     normalization (upstream ships no trainer, so augmentation is our own).
    normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        normalize,
    ])

    batch = int(training.get("batch", 128))
    workers = int(training.get("workers", 4))
    train_ds = datasets.ImageFolder(str(train_dir), transform=train_tf)
    val_ds = datasets.ImageFolder(str(val_dir), transform=val_tf)
    # BatchNorm cannot train on a single sample, so need at least 2 images.
    if len(train_ds) < 2:
        raise ValueError(
            f"[config] Training set {train_dir} has {len(train_ds)} image(s); need at least 2."
        )
    # drop_last=True avoids a trailing size-1 batch (BatchNorm error), but would
    # leave zero batches when the whole set is smaller than 'batch'.
    drop_last = len(train_ds) >= batch
    if not drop_last:
        print(
            f"[train] Warning: training set ({len(train_ds)} images) is smaller than "
            f"batch ({batch}); training on one batch of {len(train_ds)} per epoch."
        )
    train_loader = DataLoader(
        train_ds, batch_size=batch, shuffle=True, drop_last=drop_last,
        num_workers=workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch, shuffle=False, drop_last=False,
        num_workers=workers, pin_memory=True,
    )
    return train_loader, val_loader, image_size


def _build_optimizer(model: nn.Module, training: Dict[str, Any]) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    name = str(training.get("optimizer", "sgd")).lower()
    lr = float(training.get("lr0", training.get("learning_rate", 0.05)))
    wd = float(training.get("weight_decay", 4.0e-5))
    if name == "sgd":
        return torch.optim.SGD(
            params, lr=lr,
            momentum=float(training.get("momentum", 0.9)),
            nesterov=bool(training.get("nesterov", True)),
            weight_decay=wd,
        )
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    raise ValueError(f"[config] Unknown optimizer {name!r}; use sgd | adam | adamw.")


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    training: Dict[str, Any],
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    name = str(training.get("lr_scheduler", "cosine") or "none").lower()
    epochs = int(training.get("epochs", 1))
    warmup = int(training.get("warmup_epochs", 5) or 0)

    if name == "none":
        return None
    if name == "cosine":
        def lam(epoch: int) -> float:
            if epoch < warmup:
                return (epoch + 1) / max(1, warmup)
            progress = (epoch - warmup) / max(1, epochs - warmup)
            return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lam)
    if name == "step":
        step_size = int(training.get("step_size", 30))
        gamma = float(training.get("gamma", 0.1))

        def lam_step(epoch: int) -> float:
            if epoch < warmup:
                return (epoch + 1) / max(1, warmup)
            return gamma ** ((epoch - warmup) // max(1, step_size))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lam_step)
    raise ValueError(f"[config] Unknown lr_scheduler {name!r}; use cosine | step | none.")


def _accuracy(output: torch.Tensor, target: torch.Tensor, topk: Tuple[int, ...] = (1,)) -> List[float]:
    # ---- POSTPROCESSING ----------------------------------------------------
    # Classification head emits raw logits; top-k ranking equals mit-han-lab/
    # mcunet utils.accuracy() (softmax is order-preserving, so it is omitted).
    # min(k, nc) guards top-5 when the retrained head has fewer than 5 classes.
    maxk = min(max(topk), output.size(1))
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))
    out: List[float] = []
    for k in topk:
        k_eff = min(k, maxk)
        correct_k = correct[:k_eff].reshape(-1).float().sum(0)
        out.append(float(correct_k.mul_(100.0 / batch_size).item()))
    return out


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    epochs: int,
    training: Dict[str, Any],
    scaler: Optional[torch.cuda.amp.GradScaler],
    frozen_modules: Optional[List[str]] = None,
) -> Tuple[float, float]:
    model.train()
    # Frozen feature-extractor modules stay in eval mode so their BatchNorm
    # running stats don't drift during a head-only (backbone-freeze) run.
    for name in frozen_modules or ():
        module = getattr(model, name, None)
        if module is not None:
            module.eval()
    loss_sum = 0.0
    top1_sum = 0.0
    n = 0
    grad_clip = training.get("grad_clip")
    log_interval = int(training.get("log_interval", 50))

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs} [train]")
    for step, (data, target) in enumerate(pbar):
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                output = model(data)
                loss = criterion(output, target)
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            scaler.step(optimizer)
            scaler.update()
        else:
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()

        bs = data.size(0)
        top1 = _accuracy(output.detach(), target, topk=(1,))[0]
        loss_sum += float(loss.item()) * bs
        top1_sum += top1 * bs
        n += bs

        if (step + 1) % log_interval == 0:
            avg_loss = loss_sum / max(1, n)
            avg_top1 = top1_sum / max(1, n)
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"[train] Epoch {epoch}/{epochs} step {step + 1}/{len(loader)} "
                f"loss={avg_loss:.4f} top1={avg_top1:.2f} lr={lr:.6f}"
            )

    return loss_sum / max(1, n), top1_sum / max(1, n)


@torch.no_grad()
def _validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    epochs: int,
) -> Tuple[float, float, float]:
    model.eval()
    loss_sum = 0.0
    top1_sum = 0.0
    top5_sum = 0.0
    n = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs} [val]")
    for data, target in pbar:
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        output = model(data)
        loss = criterion(output, target)
        top1, top5 = _accuracy(output, target, topk=(1, 5))
        bs = data.size(0)
        loss_sum += float(loss.item()) * bs
        top1_sum += top1 * bs
        top5_sum += top5 * bs
        n += bs
    return loss_sum / max(1, n), top1_sum / max(1, n), top5_sum / max(1, n)


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    epoch: int,
    best_top1: float,
    resolution: int,
    cfg: Dict[str, Any],
) -> None:
    torch.save({
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "best_top1": best_top1,
        "net_id": MODEL_VARIANT,
        "resolution": resolution,
        "config": cfg,
    }, str(path))


# --- main() (Section 6, item 17) -----------------------------------------
def main() -> None:
    weights_path, training, cfg = load_config()
    epochs = int(training.get("epochs", 150))
    seed = int(training.get("seed", 42))
    _set_seed(seed)

    device, device_is_gpu = _describe_device(str(training.get("device", "auto")))
    _adapt_config_to_device(training, device_is_gpu)
    cudnn.benchmark = device_is_gpu

    run_name = f"{RUN_NAME_PREFIX}{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    save_dir = _resolve_save_dir(OUTPUT_PROJECT, run_name)
    print(f"[train] Run directory: {save_dir}")

    # Persist the resolved config alongside the run for reproducibility.
    with (save_dir / "train_config.yaml").open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    model, resolution, description = _build_model_for_mode(weights_path)

    train_loader, val_loader, image_size = _build_data_loaders(cfg, training, resolution)
    print(
        f"[train] Data: train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
        f"image_size={image_size}"
    )

    # Class count/names come from the dataset folders (ImageFolder sorted order).
    folder_classes = list(train_loader.dataset.classes)  # list index == class id
    nc = len(folder_classes)
    val_classes = list(val_loader.dataset.classes)
    if val_classes != folder_classes:
        raise ValueError(
            f"[config] train/val expose different class folders: "
            f"train={folder_classes} val={val_classes}."
        )
    print(
        "[train] Class IDs (ImageFolder order): "
        + ", ".join(f"{i}->{c}" for i, c in enumerate(folder_classes))
    )
    # Class order for the firmware / tflite_conversion.py (line N = class id N).
    labels_path = save_dir / "labels.txt"
    labels_path.write_text("\n".join(folder_classes) + "\n", encoding="utf-8")
    print(f"[train] Class order written to {labels_path}")

    _swap_classifier_head(model, nc)
    frozen_modules = _apply_freeze(model, cfg.get("retraining", {}).get("freeze"))
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] Model: {description} (native resolution {resolution}, trainable params {n_params / 1e6:.3f}M)")

    criterion = nn.CrossEntropyLoss(label_smoothing=float(training.get("label_smoothing", 0.1) or 0.0)).to(device)
    optimizer = _build_optimizer(model, training)
    scheduler = _build_scheduler(optimizer, training)
    scaler = torch.cuda.amp.GradScaler() if (training.get("amp", True) and device_is_gpu) else None

    metrics_path = save_dir / "metrics.jsonl"
    metrics_fp = metrics_path.open("a", buffering=1, encoding="utf-8")

    save_period = int(training.get("save_period", 10))
    eval_interval = int(training.get("eval_interval", 1))
    do_validation = bool(training.get("val_loss", True))
    save_plots = bool(training.get("save_plots", True))
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    last_path = weights_dir / "last.pth"
    best_path = weights_dir / "best.pth"

    callbacks = [LogCaptureCallback(save_dir), EpochEtaCallback()]
    for cb in callbacks:
        if hasattr(cb, "on_train_start"):
            cb.on_train_start({"save_dir": save_dir, "epoch_total": epochs})

    best_top1 = 0.0
    best_val_loss = float("inf")
    epochs_no_improve = 0
    interrupted = False
    try:
        for epoch in range(1, epochs + 1):
            for cb in callbacks:
                if hasattr(cb, "on_train_epoch_start"):
                    cb.on_train_epoch_start({"epoch": epoch, "epoch_total": epochs})

            train_loss, train_top1 = _train_one_epoch(
                model, train_loader, optimizer, criterion, device,
                epoch, epochs, training, scaler, frozen_modules,
            )
            if scheduler is not None:
                scheduler.step()
            lr = optimizer.param_groups[0]["lr"]

            do_eval = do_validation and (epoch % eval_interval == 0 or epoch == epochs)
            record: Dict[str, Any] = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_top1": train_top1,
                "lr": lr,
            }
            if do_eval:
                val_loss, val_top1, val_top5 = _validate(
                    model, val_loader, criterion, device, epoch, epochs,
                )
                record.update({"val_loss": val_loss, "val_top1": val_top1, "val_top5": val_top5})
                print(
                    f"[train] Epoch {epoch}/{epochs} val_loss={val_loss:.4f} "
                    f"val_top1={val_top1:.2f} val_top5={val_top5:.2f}"
                )
                if val_top1 > best_top1:
                    best_top1 = val_top1
                    _save_checkpoint(best_path, model, optimizer, scheduler, epoch, best_top1, image_size, cfg)
                    print(f"[train] New best val_top1={best_top1:.2f} -> saved {best_path}")

                # Early stopping (disabled): tracks val_loss independently of best.pth.
                # if val_loss < best_val_loss - EARLY_STOP_MIN_DELTA:
                #     best_val_loss = val_loss
                #     epochs_no_improve = 0
                # else:
                #     epochs_no_improve += 1
                #     print(
                #         f"[train] No val_loss improvement for {epochs_no_improve}/"
                #         f"{EARLY_STOP_PATIENCE} validation(s) (best val_loss={best_val_loss:.4f})."
                #     )

            metrics_fp.write(json.dumps(record) + "\n")

            for cb in callbacks:
                if hasattr(cb, "on_train_epoch_end"):
                    cb.on_train_epoch_end({
                        "epoch": epoch,
                        "epoch_total": epochs,
                        "train_loss": train_loss,
                        "train_loss_items": {"ce": train_loss, "top1": train_top1},
                    })

            if epoch % save_period == 0 or epoch == epochs:
                _save_checkpoint(last_path, model, optimizer, scheduler, epoch, best_top1, image_size, cfg)
                if epoch % save_period == 0:
                    epoch_path = weights_dir / f"epoch_{epoch}.pth"
                    _save_checkpoint(epoch_path, model, optimizer, scheduler, epoch, best_top1, image_size, cfg)
                    print(f"[train] Saved periodic checkpoint -> {epoch_path}")

            # Early stopping (disabled):
            # if epochs_no_improve >= EARLY_STOP_PATIENCE:
            #     _save_checkpoint(last_path, model, optimizer, scheduler, epoch, best_top1, image_size, cfg)
            #     print(
            #         f"[train] Early stopping at epoch {epoch}: val_loss did not improve "
            #         f"by >= {EARLY_STOP_MIN_DELTA} for {EARLY_STOP_PATIENCE} validation(s) "
            #         f"(best val_loss={best_val_loss:.4f}, best val_top1={best_top1:.2f})."
            #     )
            #     break

    except KeyboardInterrupt:
        interrupted = True
        print("[train] Interrupted by user.")
    except Exception:
        print("[train] Exception during training.")
        raise
    finally:
        try:
            metrics_fp.close()
        except OSError:
            pass
        if save_plots:
            try:
                plot_training_metrics(save_dir)
            except Exception as plot_exc:  # never mask the training error
                print(f"[plot] Plot generation failed: {plot_exc}")
        else:
            print("[plot] Plot generation disabled by save_plots=false.")
        for cb in reversed(callbacks):
            try:
                cb.on_train_end({"save_dir": save_dir, "interrupted": interrupted})
            except Exception:
                pass

    if interrupted:
        sys.exit(128 + signal.SIGINT)


if __name__ == "__main__":
    main()
