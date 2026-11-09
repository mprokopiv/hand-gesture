"""Approach B — CNN training on the shared ROI crops (recipe: docs/analysis_protocol.md, Changelog C6).

Protocol (nothing here is tuned per fold):

- **Backbones**: ImageNet-pretrained torchvision ``mobilenet_v2`` and
  ``resnet50`` (``models.cnn.weights``, IMAGENET1K_V1); the last layer is
  replaced by ``Linear(..., 4)``. Each model is split into ``backbone``
  (feature extractor) and ``head`` (the replaced layer, with MobileNetV2's
  original dropout kept in front of it).
- **Regimes**: ``frozen`` — backbone in eval mode, without gradients (its
  forward runs under ``no_grad``) and not in the optimizer, only the head is
  trained; ``finetune`` — backbone learning rate 1e-4. In both regimes every
  BatchNorm layer of the backbone stays in eval mode (running statistics are
  never updated).
- **Data**: every non-dark own frame (approach B does not depend on the
  detector, so frames where MediaPipe found no hand are used too). Crops are
  decoded once, resized to 256x256 and cached in RAM as uint8. On the device
  the batch is (training only) augmented — horizontal flip p=0.5, rotation
  up to 15 degrees, brightness and contrast up to 30 % — then resized
  256 -> 224 (a resize, never a crop, so fingertips are not cut off) and
  ImageNet-normalized.
- **Splits**: the outer folds of approach A (``make_folds.get_outer_split``).
  The fixed validation set is the validation persons of the first pair of
  ``make_folds.inner_splits`` (``folds.seed``); training uses the remaining
  training persons only. Test = all non-dark frames of the fold's persons.
- **Optimization**: AdamW (weight decay 1e-4), head lr 1e-3, micro-batch 16
  with gradient accumulation over 2 steps (effective batch 32), AMP fp16 on
  CUDA, at most 25 epochs, early stopping on validation macro-F1 with
  patience 5; the best epoch's weights predict the test persons. Seeds 42,
  43, 44. On a CUDA out-of-memory error the run is restarted with
  micro-batch 8 x 4 steps (still 32) and ``oom_fallback=True`` is logged.

Every run (backbone, regime, seed, fold) writes
``<predictions_dir>/<backbone>_<regime>_s<seed>_<fold>.csv`` (same columns as
``classical_predictions.csv`` plus ``seed``) and one row of ``runs_log.csv``;
an existing run file is skipped unless ``--force``. The aggregator writes
``cnn_metrics.csv`` (classical_metrics structure, mean over the available
seeds plus ``n_seeds`` and between-seed std) and ``cnn_runs.csv``. K3 latency
(batch 1, from the cached 256x256 uint8 crop to the class: transfer, resize,
normalization, forward, argmax) is measured once per (backbone, regime) on
GPU and CPU into ``cnn_timing.csv``.

torch / torchvision are imported lazily inside functions so the module can
be imported (and the rest of the test suite run) without them.
"""

from __future__ import annotations

import argparse
import gc
import logging
import math
import platform
import random
import re
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pandas as pd

from hand_track.capture.ingest_participant_pack import read_image
from hand_track.models.classical import (
    METRIC_COLUMNS,
    PREDICTION_COLUMNS,
    encode,
    macro_f1,
    proba_columns,
    score_frames,
    to_bool,
)
from hand_track.preprocessing.make_folds import get_outer_split, inner_splits
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

if TYPE_CHECKING:
    import torch
    from torch import nn

logger = logging.getLogger(__name__)

REGIMES = ("frozen", "finetune")
RUN_KEYS = ["backbone", "regime", "seed", "fold"]
RUN_LOG_COLUMNS = [
    *RUN_KEYS,
    "epochs_run",
    "best_epoch",
    "best_val_macro_f1",
    "train_seconds",
    "device",
    "micro_batch",
    "oom_fallback",
]
STD_COLUMNS = ["macro_f1_detected_std", "macro_f1_all_std", "accuracy_detected_std"]
CNN_METRIC_COLUMNS = [*METRIC_COLUMNS, "n_seeds", *STD_COLUMNS]
TIMING_COLUMNS = [
    "backbone",
    "regime",
    "device",
    "device_name",
    "n_frames",
    "warmup",
    "median_ms",
    "mean_ms",
    "p90_ms",
    "torch_threads",
]
RUN_FILE_RE = re.compile(r"^(?P<backbone>.+)_(?P<regime>frozen|finetune)_s(?P<seed>\d+)_(?P<fold>[^_]+)\.csv$")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TABLE_COLUMNS = [
    "frame_id",
    "participant_id",
    "outer_fold",
    "train_only",
    "crop_path",
    "mirrored_fix",
    "gesture",
    "hand",
    "clip_id",
    "lighting_level",
    "background",
    "distance_class",
]


# --- backbones ----------------------------------------------------------------


def _mobilenet_v2(num_classes: int, weights: str | None) -> tuple[nn.Module, nn.Module]:
    from torch import nn
    from torchvision import models

    net = models.mobilenet_v2(weights=getattr(models.MobileNet_V2_Weights, weights) if weights else None)
    # torchvision's forward: features -> global average pool -> flatten -> classifier (Dropout, Linear).
    backbone = nn.Sequential(net.features, nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
    head = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(net.last_channel, num_classes))
    return backbone, head


def _resnet50(num_classes: int, weights: str | None) -> tuple[nn.Module, nn.Module]:
    from torch import nn
    from torchvision import models

    net = models.resnet50(weights=getattr(models.ResNet50_Weights, weights) if weights else None)
    in_features = net.fc.in_features
    net.fc = nn.Identity()
    return net, nn.Linear(in_features, num_classes)


# name -> builder(num_classes, weights) -> (backbone, head); tests replace entries with tiny networks.
BACKBONES: dict[str, Callable[[int, str | None], tuple[Any, Any]]] = {
    "mobilenet_v2": _mobilenet_v2,
    "resnet50": _resnet50,
}


def build_model(backbone: str, num_classes: int, weights: str | None) -> nn.ModuleDict:
    """ModuleDict with ``backbone`` (image -> flat features) and ``head`` (features -> logits)."""
    from torch import nn

    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}; expected one of {list(BACKBONES)}")
    body, head = BACKBONES[backbone](num_classes, weights)
    return nn.ModuleDict({"backbone": body, "head": head})


def forward(model: nn.ModuleDict, x: torch.Tensor, frozen: bool) -> torch.Tensor:
    import torch

    if frozen:
        with torch.no_grad():
            features = model["backbone"](x)
        return model["head"](features)
    return model["head"](model["backbone"](x))


def set_train_mode(model: nn.ModuleDict, frozen: bool) -> None:
    """Head in train mode; backbone BatchNorm always in eval mode; the whole backbone in eval when frozen."""
    from torch import nn

    model.train()
    if frozen:
        model["backbone"].eval()
        return
    for module in model["backbone"].modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


# --- settings -------------------------------------------------------------------


@dataclass(frozen=True)
class TrainSettings:
    backbone: str
    regime: str
    seed: int
    device: str = "cpu"
    max_epochs: int = 25
    patience: int = 5
    micro_batch: int = 16
    accumulation_steps: int = 2
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4  # finetune only; the frozen backbone is not optimized at all (lr 0)
    weight_decay: float = 1e-4
    amp: bool = True
    input_size: int = 224
    weights: str | None = "IMAGENET1K_V1"
    augmentation: dict[str, float] = field(default_factory=dict)  # empty = no augmentation

    @property
    def frozen(self) -> bool:
        return self.regime == "frozen"

    @property
    def use_amp(self) -> bool:
        return self.amp and self.device.startswith("cuda")


def settings_from_config(cfg: dict[str, Any], backbone: str, regime: str, seed: int, device: str) -> TrainSettings:
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}; expected one of {REGIMES}")
    return TrainSettings(
        backbone=backbone,
        regime=regime,
        seed=int(seed),
        device=device,
        max_epochs=int(cfg["max_epochs"]),
        patience=int(cfg["patience"]),
        micro_batch=int(cfg["micro_batch"]),
        accumulation_steps=int(cfg["accumulation_steps"]),
        lr_head=float(cfg["lr_head"]),
        lr_backbone=float(cfg["lr_backbone"][regime]),
        weight_decay=float(cfg["weight_decay"]),
        amp=bool(cfg["amp"]),
        input_size=int(cfg["input_size"]),
        weights=cfg.get("weights") or None,
        augmentation={k: float(v) for k, v in cfg["augmentation"].items()},
    )


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --- data -------------------------------------------------------------------------


def load_table(crops_csv: Path, folds_csv: Path, frames_csv: Path) -> pd.DataFrame:
    """Non-dark frames with fold, crop path and labels; row position = image-cache row."""
    folds = pd.read_csv(folds_csv, dtype=str, keep_default_na=False)
    crops = pd.read_csv(crops_csv, dtype=str, keep_default_na=False)
    frames = pd.read_csv(frames_csv, dtype=str, keep_default_na=False)
    if "mirrored_fix" not in crops.columns:
        crops["mirrored_fix"] = "False"
    crops = crops.rename(columns={"excluded_dark": "crop_dark"})
    table = folds.merge(
        crops[["frame_id", "crop_path", "crop_dark", "mirrored_fix"]], on="frame_id", how="left", validate="1:1"
    ).merge(
        frames[["frame_id", "gesture", "hand", "clip_id", "lighting_level", "background", "distance_class"]],
        on="frame_id",
        how="left",
        validate="1:1",
    )
    table["train_only"] = to_bool(table["train_only"])
    table["mirrored_fix"] = to_bool(table["mirrored_fix"].fillna("False"))
    dark = to_bool(table["excluded_dark"]) | to_bool(table["crop_dark"].fillna("False"))
    table = table[~dark]
    no_crop = table["crop_path"].fillna("").eq("")
    if (no_crop & ~table["train_only"]).any():
        missing = table.loc[no_crop & ~table["train_only"], "frame_id"].head(5).tolist()
        raise ValueError(f"{int((no_crop & ~table['train_only']).sum())} own frame(s) without a crop, e.g. {missing}")
    if (no_crop & table["train_only"]).any():
        logger.warning("%d train-only row(s) without a crop ignored", int((no_crop & table["train_only"]).sum()))
    table = table[~no_crop]
    return table[TABLE_COLUMNS].fillna("").reset_index(drop=True)


def cache_image(rgb: np.ndarray, size: int) -> np.ndarray:
    """An RGB crop as it is cached for the CNN: resized to size x size uint8 (INTER_AREA)."""
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def load_image_cache(paths: list[str], size: int) -> np.ndarray:
    """Decode every crop once and keep it as RGB uint8 (N, size, size, 3) in RAM."""
    cache = np.empty((len(paths), size, size, 3), dtype=np.uint8)
    start = time.perf_counter()
    for i, path in enumerate(paths):
        image = read_image(Path(path))
        if image is None:
            raise OSError(f"could not read crop {path}")
        cache[i] = cache_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), size)
        if (i + 1) % 1000 == 0:
            logger.info("cached %d/%d crops", i + 1, len(paths))
    logger.info(
        "cached %d crops as %dx%d uint8 (%.0f MB) in %.1fs",
        len(paths), size, size, cache.nbytes / 2**20, time.perf_counter() - start,
    )  # fmt: skip
    return cache


@dataclass
class CNNFold:
    fold: str
    train: pd.DataFrame  # training persons minus the validation persons (+ train_only rows)
    val: pd.DataFrame  # the fixed validation persons
    test: pd.DataFrame  # all non-dark frames of the fold's persons
    val_persons: list[str]


def partition_fold(table: pd.DataFrame, fold: str, n_splits: int, folds_seed: int) -> CNNFold:
    """Train / fixed validation / test frames of one outer fold, with every leakage check asserted.

    The validation persons are those of the first ``inner_splits`` pair (seeded with ``folds.seed``),
    so the validation set does not depend on the training seed.
    """
    table = table[~table["outer_fold"].eq("")]
    train_all, test = get_outer_split(table, fold)
    test = test[~test["train_only"]]
    train_persons = sorted(set(train_all.loc[~train_all["train_only"], "participant_id"]))
    val_persons = inner_splits(train_persons, n_splits, folds_seed)[0][1]
    is_val = train_all["participant_id"].isin(val_persons) & ~train_all["train_only"]
    train, val = train_all[~is_val], train_all[is_val]

    test_persons = set(test["participant_id"])
    own_train_persons = set(train.loc[~train["train_only"], "participant_id"])
    assert test_persons, f"{fold}: no test frames"
    assert not own_train_persons & test_persons, f"{fold}: person in train and test"
    assert not own_train_persons & set(val_persons), f"{fold}: person in train and validation"
    assert not set(val_persons) & test_persons, f"{fold}: person in validation and test"
    assert not val["train_only"].any() and not test["train_only"].any(), f"{fold}: train_only row outside train"
    return CNNFold(fold=fold, train=train, val=val, test=test, val_persons=list(val_persons))


# --- tensors and augmentation ---------------------------------------------------------


def augment_batch(x: torch.Tensor, generator: torch.Generator, aug: dict[str, float]) -> torch.Tensor:
    """Per-sample flip, rotation, brightness and contrast on a float [0, 1] NCHW batch on its device.

    Random parameters are drawn from a CPU generator (deterministic on any device) and applied on the device.
    """
    import torch
    import torch.nn.functional as F

    n = x.shape[0]
    flip = torch.rand(n, generator=generator) < aug.get("hflip_p", 0.0)
    angle = (torch.rand(n, generator=generator) * 2 - 1) * math.radians(aug.get("rotation_deg", 0.0))
    bright = 1 + (torch.rand(n, generator=generator) * 2 - 1) * aug.get("brightness", 0.0)
    contrast = 1 + (torch.rand(n, generator=generator) * 2 - 1) * aug.get("contrast", 0.0)
    flip, angle, bright, contrast = (t.to(x.device) for t in (flip, angle, bright, contrast))

    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    cos, sin = torch.cos(angle), torch.sin(angle)
    zero = torch.zeros_like(cos)
    theta = torch.stack([torch.stack([cos, -sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    x = (x * bright[:, None, None, None]).clamp(0, 1)
    grey = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).mean(dim=(1, 2))[:, None, None, None]
    return ((x - grey) * contrast[:, None, None, None] + grey).clamp(0, 1)


def to_input(
    batch_u8: np.ndarray,
    device: str,
    input_size: int,
    augmentation: dict[str, float] | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """uint8 NHWC crops -> (augmented) resized ImageNet-normalized float NCHW tensor on `device`."""
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(np.ascontiguousarray(batch_u8)).to(device).permute(0, 3, 1, 2).float().div_(255)
    if augmentation and generator is not None:
        x = augment_batch(x, generator, augmentation)
    if x.shape[-1] != input_size or x.shape[-2] != input_size:
        x = F.interpolate(x, size=(input_size, input_size), mode="bilinear", align_corners=False, antialias=True)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device)[None, :, None, None]
    std = torch.tensor(IMAGENET_STD, device=x.device)[None, :, None, None]
    return (x - mean) / std


# --- training ------------------------------------------------------------------------


class EarlyStopping:
    """Track the best validation score; stop after `patience` epochs without a strict improvement."""

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best_score = -math.inf
        self.best_epoch = 0
        self.bad_epochs = 0

    def update(self, epoch: int, score: float) -> bool:
        """Record one epoch (1-based); True if it is the new best."""
        if score > self.best_score:
            self.best_score, self.best_epoch, self.bad_epochs = score, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def make_optimizer(model: nn.ModuleDict, settings: TrainSettings) -> torch.optim.Optimizer:
    import torch

    groups = [{"params": list(model["head"].parameters()), "lr": settings.lr_head}]
    if settings.frozen:
        for p in model["backbone"].parameters():
            p.requires_grad_(False)
    else:
        groups.append({"params": list(model["backbone"].parameters()), "lr": settings.lr_backbone})
    return torch.optim.AdamW(groups, weight_decay=settings.weight_decay)


def train_epoch(
    model: nn.ModuleDict,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    cache: np.ndarray,
    rows: np.ndarray,
    labels: np.ndarray,
    settings: TrainSettings,
    generator: torch.Generator,
) -> float:
    """One epoch of micro-batches with gradient accumulation; returns the mean training loss.

    Each optimizer step covers `micro_batch * accumulation_steps` frames; the summed cross-entropy of
    every micro-batch is divided by the step's frame count, so the gradient equals that of one batch.
    """
    import torch
    import torch.nn.functional as F

    set_train_mode(model, settings.frozen)
    order = torch.randperm(len(rows), generator=generator).numpy()
    step_size = settings.micro_batch * settings.accumulation_steps
    total = 0.0
    for start in range(0, len(order), step_size):
        step = order[start : start + step_size]
        optimizer.zero_grad(set_to_none=True)
        for chunk_start in range(0, len(step), settings.micro_batch):
            chunk = step[chunk_start : chunk_start + settings.micro_batch]
            x = to_input(cache[rows[chunk]], settings.device, settings.input_size, settings.augmentation, generator)
            y = torch.as_tensor(labels[chunk], device=settings.device, dtype=torch.long)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=settings.use_amp):
                logits = forward(model, x, settings.frozen)
            loss = F.cross_entropy(logits.float(), y, reduction="sum") / len(step)
            scaler.scale(loss).backward()
            total += float(loss.detach()) * len(step)
        scaler.step(optimizer)
        scaler.update()
    return total / max(len(rows), 1)


def predict_proba(
    model: nn.ModuleDict, cache: np.ndarray, rows: np.ndarray, settings: TrainSettings, batch_size: int
) -> np.ndarray:
    """Softmax probabilities (float64, rows sum to 1) in the fixed class order."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            x = to_input(cache[rows[start : start + batch_size]], settings.device, settings.input_size)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=settings.use_amp):
                logits = forward(model, x, frozen=False)
            out.append(torch.softmax(logits.float(), dim=1).cpu().numpy().astype(np.float64))
    proba = np.concatenate(out) if out else np.zeros((0, 0))
    return proba / proba.sum(axis=1, keepdims=True) if len(proba) else proba


@dataclass
class RunResult:
    test_proba: np.ndarray
    epochs_run: int
    best_epoch: int
    best_val_macro_f1: float
    train_seconds: float
    micro_batch: int
    oom_fallback: bool = False


def train_and_predict(
    settings: TrainSettings,
    cache: np.ndarray,
    fold: CNNFold,
    classes: list[str],
    on_epoch: Callable[[int, float, float, float], None] | None = None,
) -> RunResult:
    """Train one (backbone, regime, seed, fold) run with early stopping; predict the test frames with the best epoch."""
    import torch

    seed_everything(settings.seed)
    model = build_model(settings.backbone, len(classes), settings.weights).to(settings.device)
    optimizer = make_optimizer(model, settings)
    scaler = torch.cuda.amp.GradScaler(enabled=settings.use_amp)
    generator = torch.Generator().manual_seed(settings.seed)

    train_rows, val_rows = fold.train.index.to_numpy(), fold.val.index.to_numpy()
    train_y = encode(fold.train["gesture"], classes)
    val_y = encode(fold.val["gesture"], classes)
    stopper = EarlyStopping(settings.patience)
    best_state = cpu_state(model)
    start = time.perf_counter()
    epoch = 0
    for epoch in range(1, settings.max_epochs + 1):
        epoch_start = time.perf_counter()
        loss = train_epoch(model, optimizer, scaler, cache, train_rows, train_y, settings, generator)
        val_pred = predict_proba(model, cache, val_rows, settings, settings.micro_batch).argmax(axis=1)
        score = macro_f1(val_y, val_pred, len(classes))
        if stopper.update(epoch, score):
            best_state = cpu_state(model)
        if on_epoch is not None:
            on_epoch(epoch, loss, score, time.perf_counter() - epoch_start)
        if stopper.should_stop:
            break
    train_seconds = time.perf_counter() - start

    model.load_state_dict(best_state)
    test_proba = predict_proba(model, cache, fold.test.index.to_numpy(), settings, settings.micro_batch)
    return RunResult(
        test_proba=test_proba,
        epochs_run=epoch,
        best_epoch=stopper.best_epoch,
        best_val_macro_f1=round(float(stopper.best_score), 6),
        train_seconds=round(train_seconds, 2),
        micro_batch=settings.micro_batch,
    )


def cpu_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """A CPU copy of the weights (the best epoch is kept off the 2 GB GPU)."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def is_oom(exc: BaseException) -> bool:
    import torch

    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


def run_with_oom_fallback(
    run: Callable[[TrainSettings], RunResult], settings: TrainSettings, fallback_micro: int, fallback_steps: int
) -> RunResult:
    """Run once; on (CUDA) out-of-memory restart from scratch with a smaller micro-batch, same effective batch."""
    try:
        return run(settings)
    except (RuntimeError, MemoryError) as exc:
        if not is_oom(exc):
            raise
        logger.warning(
            "out of memory with micro-batch %d x %d (%s); restarting with micro-batch %d x %d",
            settings.micro_batch, settings.accumulation_steps, exc.__class__.__name__, fallback_micro, fallback_steps,
        )  # fmt: skip
    # Outside the except block, so the failed attempt's tensors held by the traceback can be freed.
    gc.collect()
    _empty_cuda_cache()
    result = run(replace(settings, micro_batch=fallback_micro, accumulation_steps=fallback_steps))
    result.oom_fallback = True
    return result


def _empty_cuda_cache() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --- outputs -------------------------------------------------------------------------------


def run_name(backbone: str, regime: str, seed: int, fold: str) -> str:
    return f"{backbone}_{regime}_s{seed}_{fold}"


def build_predictions(fold: CNNFold, proba: np.ndarray, settings: TrainSettings, classes: list[str]) -> pd.DataFrame:
    """Predictions in the classical_predictions.csv schema (+ seed): every non-dark test frame has a prediction."""
    predictions = fold.test[["frame_id", "participant_id", "outer_fold", "clip_id", "gesture"]].copy()
    predictions["feature_set"] = settings.backbone
    predictions["pca"] = "none"
    predictions["classifier"] = settings.regime
    predictions["train_fraction"] = 1.0
    predictions["has_prediction"] = True
    predictions["pred"] = np.array(classes)[proba.argmax(axis=1)] if len(proba) else []
    predictions[proba_columns(classes)] = proba
    predictions["seed"] = settings.seed
    return predictions[[*PREDICTION_COLUMNS, *proba_columns(classes), "seed"]].reset_index(drop=True)


def append_run_log(log_csv: Path, row: dict[str, Any]) -> None:
    """Add one run row, replacing an older row of the same (backbone, regime, seed, fold)."""
    new = pd.DataFrame([row], columns=RUN_LOG_COLUMNS)
    if log_csv.is_file():
        old = pd.read_csv(log_csv, dtype={"seed": int, "fold": str})
        key = tuple(row[k] for k in RUN_KEYS)
        old = old[[tuple(r) != key for r in old[RUN_KEYS].itertuples(index=False)]]
        new = pd.concat([old, new], ignore_index=True)
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(log_csv, index=False)


def write_run(out_dir: Path, settings: TrainSettings, fold: str, predictions: pd.DataFrame, result: RunResult) -> Path:
    """Write the run log row first, then the predictions file (via a temp file, so it only exists when complete)."""
    append_run_log(
        out_dir / "runs_log.csv",
        {
            "backbone": settings.backbone,
            "regime": settings.regime,
            "seed": settings.seed,
            "fold": fold,
            "epochs_run": result.epochs_run,
            "best_epoch": result.best_epoch,
            "best_val_macro_f1": result.best_val_macro_f1,
            "train_seconds": result.train_seconds,
            "device": settings.device,
            "micro_batch": result.micro_batch,
            "oom_fallback": result.oom_fallback,
        },
    )
    path = out_dir / f"{run_name(settings.backbone, settings.regime, settings.seed, fold)}.csv"
    tmp = path.with_suffix(".csv.tmp")
    predictions.to_csv(tmp, index=False)
    tmp.replace(path)
    return path


# --- aggregation ---------------------------------------------------------------------------


def read_run_files(out_dir: Path) -> pd.DataFrame | None:
    files = [p for p in sorted(out_dir.glob("*.csv")) if RUN_FILE_RE.match(p.name)]
    if not files:
        return None
    return pd.concat(
        [pd.read_csv(p, keep_default_na=False, na_values=[""], dtype={"outer_fold": str}) for p in files],
        ignore_index=True,
    )


def seed_metrics(predictions: pd.DataFrame, classes: list[str], expected_folds: list[str]) -> pd.DataFrame:
    """classical_metrics-style rows per (backbone, regime, seed); pooled only for seeds with every fold."""
    keys = ["feature_set", "pca", "classifier", "train_fraction"]
    rows = []
    for key, group in predictions.groupby([*keys, "seed"], sort=True):
        base = {**dict(zip(keys, key[:-1])), "seed": key[-1]}
        for fold, frames in group.groupby("outer_fold", sort=True):
            rows.append({**base, "level": "fold", "outer_fold": fold, "participant_id": "",
                         **score_frames(frames, classes)})  # fmt: skip
            for person, person_frames in frames.groupby("participant_id", sort=True):
                rows.append({**base, "level": "person", "outer_fold": fold, "participant_id": person,
                             **score_frames(person_frames, classes)})  # fmt: skip
        if set(expected_folds) <= set(group["outer_fold"]):
            rows.append({**base, "level": "pooled", "outer_fold": "all", "participant_id": "",
                         **score_frames(group, classes)})  # fmt: skip
        else:
            logger.info("%s seed %s: not every fold done yet, no pooled row", key[:-1], key[-1])
    return pd.DataFrame(rows)


def aggregate_metrics(predictions: pd.DataFrame, classes: list[str], expected_folds: list[str]) -> pd.DataFrame:
    """Mean over the available seeds (n_seeds, sample std between seeds; std is NaN with one seed)."""
    per_seed = seed_metrics(predictions, classes, expected_folds)
    if per_seed.empty:
        return pd.DataFrame(columns=CNN_METRIC_COLUMNS)
    group_keys = ["feature_set", "pca", "classifier", "train_fraction", "level", "outer_fold", "participant_id"]
    value_cols = ["n_test_frames", "n_with_prediction", "coverage", "macro_f1_detected", "macro_f1_all",
                  "accuracy_detected"]  # fmt: skip
    grouped = per_seed.groupby(group_keys, sort=False)
    metrics = grouped[value_cols].mean().reset_index()
    stds = grouped[["macro_f1_detected", "macro_f1_all", "accuracy_detected"]].std(ddof=1).reset_index(drop=True)
    metrics[STD_COLUMNS] = stds.to_numpy()
    metrics["n_seeds"] = grouped["seed"].nunique().to_numpy()
    metrics["predict_ms_per_frame"] = np.nan  # K3 latency is measured separately (cnn_timing.csv)
    level_order = {"pooled": 0, "fold": 1, "person": 2}
    metrics = metrics.sort_values(
        ["feature_set", "classifier", "level", "outer_fold", "participant_id"],
        key=lambda s: s.map(level_order) if s.name == "level" else s,
    )
    return metrics[CNN_METRIC_COLUMNS].round(6).reset_index(drop=True)


def aggregate(out_dir: Path, metrics_csv: Path, runs_csv: Path, classes: list[str], expected_folds: list[str]) -> None:
    predictions = read_run_files(out_dir)
    if predictions is None:
        logger.warning("no run files in %s; nothing to aggregate", out_dir)
        return
    metrics = aggregate_metrics(predictions, classes, expected_folds)
    metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_csv, index=False)
    log_csv = out_dir / "runs_log.csv"
    if log_csv.is_file():
        runs = pd.read_csv(log_csv).sort_values(RUN_KEYS)
        runs_csv.parent.mkdir(parents=True, exist_ok=True)
        runs.to_csv(runs_csv, index=False)
    logger.info("wrote %s (%d rows) and %s", metrics_csv, len(metrics), runs_csv)


# --- timing (K3) -------------------------------------------------------------------------


def cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "cpu"


def device_name(device: str) -> str:
    import torch

    return torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else cpu_name()


def measure_latency(
    model: nn.ModuleDict, frames: np.ndarray, device: str, input_size: int, warmup: int, amp: bool
) -> list[float]:
    """Per-frame ms at batch 1 from a cached uint8 crop to the class index (transfer, resize, normalize, forward)."""
    import torch

    use_amp = amp and device.startswith("cuda")
    model.eval()
    times = []
    with torch.no_grad():
        for i in range(warmup + len(frames)):
            frame = frames[i % len(frames)][None]
            if use_amp:
                torch.cuda.synchronize()
            start = time.perf_counter()
            x = to_input(frame, device, input_size)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = forward(model, x, frozen=False)
            int(logits.argmax(dim=1).item())  # .item() waits for the device
            elapsed = (time.perf_counter() - start) * 1000
            if i >= warmup:
                times.append(elapsed)
    return times


def run_timing(
    cfg: dict[str, Any],
    table: pd.DataFrame,
    pairs: list[tuple[str, str]],
    classes: list[str],
    timing_csv: Path,
    force: bool = False,
) -> None:
    """Median batch-1 latency per (backbone, regime) and device, measured once (existing rows are kept)."""
    import torch

    devices = [d for d in cfg["timing_devices"] if not d.startswith("cuda") or torch.cuda.is_available()]
    skipped = sorted(set(cfg["timing_devices"]) - set(devices))
    if skipped:
        logger.warning("timing devices unavailable, skipped: %s", skipped)
    old = pd.read_csv(timing_csv) if timing_csv.is_file() else pd.DataFrame(columns=TIMING_COLUMNS)
    done = set() if force else set(zip(old["backbone"], old["regime"], old["device"]))
    todo = [(b, r, d) for b, r in pairs for d in devices if (b, r, d) not in done]
    if not todo:
        logger.info("timing already measured for every requested pair; skipping")
        return

    n = min(int(cfg["timing_frames"]), len(table))
    sample = np.random.default_rng(int(cfg["timing_seed"])).choice(len(table), size=n, replace=False)
    frames = load_image_cache(table["crop_path"].iloc[np.sort(sample)].tolist(), int(cfg["cache_size"]))
    rows = []
    for backbone, regime, device in todo:
        seed_everything(int(cfg["timing_seed"]))
        model = build_model(backbone, len(classes), cfg.get("weights") or None).to(device)
        times = measure_latency(model, frames, device, int(cfg["input_size"]), int(cfg["timing_warmup"]),
                                bool(cfg["amp"]))  # fmt: skip
        rows.append({
            "backbone": backbone, "regime": regime, "device": device, "device_name": device_name(device),
            "n_frames": len(times), "warmup": int(cfg["timing_warmup"]), "median_ms": statistics.median(times),
            "mean_ms": statistics.fmean(times), "p90_ms": float(np.percentile(times, 90)),
            "torch_threads": torch.get_num_threads(),
        })  # fmt: skip
        logger.info("timing %s/%s on %s: median %.2f ms/frame", backbone, regime, device, rows[-1]["median_ms"])
        del model
        _empty_cuda_cache()
    new_keys = {(r["backbone"], r["regime"], r["device"]) for r in rows}
    old = old[[k not in new_keys for k in zip(old["backbone"], old["regime"], old["device"])]]
    out = pd.concat([df for df in (old, pd.DataFrame(rows, columns=TIMING_COLUMNS)) if not df.empty],
                    ignore_index=True)  # fmt: skip
    timing_csv.parent.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(timing_csv, index=False)
    logger.info("wrote %s", timing_csv)


# --- orchestration ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    backbone: str
    regime: str
    seed: int
    fold: str


def build_queue(backbones: list[str], regimes: list[str], seeds: list[int], folds: list[str]) -> list[Run]:
    """Priority order: (backbone, regime) pairs in the given order; inside a pair seed-major, then fold."""
    return [Run(b, r, s, f) for b in backbones for r in regimes for s in seeds for f in folds]


class Progress:
    """Approximate remaining time of the queue from the epochs and runs finished in this session."""

    def __init__(self, n_runs: int, max_epochs: int) -> None:
        self.n_runs, self.max_epochs = n_runs, max_epochs
        self.done_seconds: list[float] = []

    def eta_seconds(self, epoch: int, epoch_seconds: float) -> float:
        remaining_runs = self.n_runs - len(self.done_seconds) - 1
        per_run = statistics.fmean(self.done_seconds) if self.done_seconds else epoch_seconds * self.max_epochs
        return (self.max_epochs - epoch) * epoch_seconds + max(remaining_runs, 0) * per_run


def setup_logging(log_file: Path) -> logging.Handler:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.setLevel(logging.INFO)
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)
    return handler


def parse_csv_list(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Approach B — CNN training (Changelog C6) with person-level folds.")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument("--pilot", action="store_true", help="Pilot run (models.cnn.pilot) into the pilot dir only.")
    parser.add_argument("--backbones", type=str, default=None, help="Comma list, e.g. mobilenet_v2,resnet50")
    parser.add_argument("--regimes", type=str, default=None, help="Comma list of frozen,finetune")
    parser.add_argument("--folds", type=str, default=None, help="Comma list of outer folds, e.g. F1,F2")
    parser.add_argument("--seeds", type=str, default=None, help="Comma list of seeds, e.g. 42,43")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override models.cnn.max_epochs")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--aggregate", action="store_true", help="Only rebuild cnn_metrics.csv and cnn_runs.csv.")
    parser.add_argument("--timing-only", action="store_true", help="Only measure K3 latency (cnn_timing.csv).")
    parser.add_argument("--force", action="store_true", help="Re-run existing runs (and re-measure timing).")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    args = build_arg_parser(config_path).parse_args(argv)
    config = load_config(args.config)
    cfg, folds_cfg = config["models"]["cnn"], config["folds"]
    handler = setup_logging(Path(cfg["log_file"]))
    try:
        _main(args, config, cfg, folds_cfg)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def _main(args: argparse.Namespace, config: dict[str, Any], cfg: dict[str, Any], folds_cfg: dict[str, Any]) -> None:
    classes = list(config["gesture_classes"])
    all_folds = [str(f) for f in folds_cfg["outer"]]
    out_dir = Path(cfg["pilot_dir"] if args.pilot else cfg["predictions_dir"])
    metrics_csv, runs_csv, timing_csv = Path(cfg["metrics_table"]), Path(cfg["runs_table"]), Path(cfg["timing_table"])

    if args.aggregate:
        aggregate(out_dir, metrics_csv, runs_csv, classes, all_folds)
        return

    table = load_table(
        Path(config["crop"]["output_dir"]) / "crops_all.csv",
        Path(folds_cfg["outer_csv"]),
        Path(config["own_data"]["interim_dir"]) / "frames_all.csv",
    )
    if args.pilot:
        pilot = cfg["pilot"]
        backbones, regimes = [pilot["backbone"]], [pilot["regime"]]
        seeds, folds = [int(pilot["seed"])], [str(pilot["fold"])]
        max_epochs = args.max_epochs or int(pilot["max_epochs"])
    else:
        backbones = parse_csv_list(args.backbones) or list(cfg["backbones"])
        regimes = parse_csv_list(args.regimes) or list(cfg["regimes"])
        seeds = [int(s) for s in parse_csv_list(args.seeds) or cfg["seeds"]]
        folds = parse_csv_list(args.folds) or all_folds
        max_epochs = args.max_epochs or int(cfg["max_epochs"])
    pairs = [(b, r) for b in backbones for r in regimes]

    if args.timing_only:
        run_timing(cfg, table, pairs, classes, timing_csv, force=args.force)
        return

    device = args.device or default_device()
    queue = build_queue(backbones, regimes, seeds, folds)
    todo = [
        r
        for r in queue
        if args.force or not (out_dir / f"{run_name(r.backbone, r.regime, r.seed, r.fold)}.csv").is_file()
    ]
    logger.info("%d run(s) requested, %d to run, %d already done (device=%s, out=%s)",
                len(queue), len(todo), len(queue) - len(todo), device, out_dir)  # fmt: skip

    if todo:
        cache = load_image_cache(table["crop_path"].tolist(), int(cfg["cache_size"]))
        n_splits, folds_seed = int(folds_cfg["inner_n_splits"]), int(folds_cfg["seed"])
        partitions: dict[str, CNNFold] = {}
        progress = Progress(len(todo), max_epochs)
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, run in enumerate(todo, start=1):
            if run.fold not in partitions:
                partitions[run.fold] = partition_fold(table, run.fold, n_splits, folds_seed)
            fold = partitions[run.fold]
            settings = replace(
                settings_from_config(cfg, run.backbone, run.regime, run.seed, device), max_epochs=max_epochs
            )
            name = run_name(run.backbone, run.regime, run.seed, run.fold)
            logger.info("[%d/%d] %s: train=%d frames, val=%s (%d frames), test=%d frames",
                        i, len(todo), name, len(fold.train), fold.val_persons, len(fold.val), len(fold.test))  # fmt: skip

            def on_epoch(epoch: int, loss: float, score: float, seconds: float, _name: str = name) -> None:
                eta = progress.eta_seconds(epoch, seconds)
                logger.info("%s epoch %d: loss=%.4f val macro-F1=%.4f (%.1fs) | queue ETA ~%.0f min",
                            _name, epoch, loss, score, seconds, eta / 60)  # fmt: skip

            def attempt(s: TrainSettings, _fold: CNNFold = fold, _cb: Callable = on_epoch) -> RunResult:
                return train_and_predict(s, cache, _fold, classes, _cb)

            result = run_with_oom_fallback(
                attempt, settings, int(cfg["oom_micro_batch"]), int(cfg["oom_accumulation_steps"])
            )
            progress.done_seconds.append(result.train_seconds)
            used = replace(settings, micro_batch=result.micro_batch)
            path = write_run(out_dir, used, run.fold, build_predictions(fold, result.test_proba, used, classes), result)
            logger.info("%s done: best epoch %d/%d, val macro-F1=%.4f, %.0fs%s -> %s",
                        name, result.best_epoch, result.epochs_run, result.best_val_macro_f1, result.train_seconds,
                        " (OOM fallback)" if result.oom_fallback else "", path)  # fmt: skip
            del result
            gc.collect()
            _empty_cuda_cache()
        del cache

    if args.pilot:
        logger.info("pilot finished; outputs stay in %s (not aggregated)", out_dir)
        return
    aggregate(out_dir, metrics_csv, runs_csv, classes, all_folds)
    run_timing(cfg, table, pairs, classes, timing_csv, force=False)


if __name__ == "__main__":
    main()
