"""Final models for the live demo, trained on every participant (presentation only, not an evaluation).

- **A** (``demo.final.a_model``): the C4 SVM representative, i.e. GEOM ->
  StandardScaler -> PCA 0.95 -> SVM (C 1, RBF, gamma scale, probability),
  built with ``classical.build_pipeline`` (seed ``folds.seed``) and fitted on
  every non-dark own frame with a detected hand of all participants
  (``features_geom.csv``). The whole pipeline is saved with joblib to
  ``demo.models_dir / demo.final.a_file`` next to a JSON sidecar (classes,
  feature columns, participants, frame count).
- **B**: MobileNetV2 fine-tuning with the C6 recipe, seed ``demo.seed``, no
  validation, a fixed number of epochs = median ``best_epoch`` of the main
  runs (``models.cnn.runs_table``, seeds 42/43/44), rounded half up. This is
  ``predict_photos.load_or_train_cnn``: weights whose recipe matches are
  reused, so an existing ``<backbone>_<regime>_all_s<seed>.pt`` is not
  retrained unless ``--force``.

Nothing is written to ``results/``. torch is imported lazily.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from hand_track.demo import predict_photos as dp
from hand_track.models import classical as cl
from hand_track.models import cnn_train as ct
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


# --- paths and settings -------------------------------------------------------------------------


def a_model_path(config: dict[str, Any]) -> Path:
    return Path(config["demo"]["models_dir"]) / config["demo"]["final"]["a_file"]


def cnn_weights_path(config: dict[str, Any]) -> Path:
    demo = config["demo"]
    return Path(demo["models_dir"]) / f"{demo['backbone']}_{demo['regime']}_all_s{int(demo['seed'])}.pt"


def cnn_settings(config: dict[str, Any], device: str) -> ct.TrainSettings:
    """C6 settings of the final CNN with max_epochs = median best_epoch of the main runs."""
    demo, cnn_cfg = config["demo"], config["models"]["cnn"]
    backbone, regime = demo["backbone"], demo["regime"]
    epochs = dp.final_epochs(Path(cnn_cfg["runs_table"]), backbone, regime)
    return replace(ct.settings_from_config(cnn_cfg, backbone, regime, int(demo["seed"]), device), max_epochs=epochs)


# --- approach A ---------------------------------------------------------------------------------


def final_a_training_set(config: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Every non-dark own frame with a detected hand (all participants) and the feature columns."""
    a_cfg = config["demo"]["final"]["a_model"]
    folds = pd.read_csv(config["folds"]["outer_csv"], dtype=str, keep_default_na=False)
    folds["train_only"] = cl.to_bool(folds["train_only"])
    frames_all = pd.read_csv(Path(config["own_data"]["interim_dir"]) / "frames_all.csv", dtype=str)
    table, feature_cols = cl.load_feature_table(
        a_cfg["feature_set"],
        Path(config["normalization"]["output_dir"]),
        Path(config["features"]["output_csv"]),
        folds,
        frames_all,
    )
    train = table[table["found"] & ~table["excluded_dark"] & ~table["train_only"]].reset_index(drop=True)
    return train, feature_cols


def build_final_a(config: dict[str, Any]) -> Pipeline:
    a_cfg = config["demo"]["final"]["a_model"]
    return cl.build_pipeline(a_cfg["feature_set"], cl.pca_label(a_cfg["pca"]), a_cfg["classifier"],
                             dict(a_cfg["params"]), int(config["folds"]["seed"]))  # fmt: skip


def fit_final_a(config: dict[str, Any], train: pd.DataFrame, feature_cols: list[str]) -> Pipeline:
    classes = list(config["gesture_classes"])
    model = build_final_a(config)
    model.fit(train[feature_cols].to_numpy(), cl.encode(train["gesture"], classes))
    return model


def a_meta(config: dict[str, Any], train: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    import sklearn

    a_cfg = config["demo"]["final"]["a_model"]
    return {
        "feature_set": a_cfg["feature_set"],
        "pca": cl.pca_label(a_cfg["pca"]),
        "classifier": a_cfg["classifier"],
        "params": dict(a_cfg["params"]),
        "seed": int(config["folds"]["seed"]),
        "classes": list(config["gesture_classes"]),
        "feature_columns": list(feature_cols),
        "participants": sorted(train["participant_id"].unique().tolist()),
        "n_frames": int(len(train)),
        "sklearn_version": sklearn.__version__,
    }


def save_final_a(model: Pipeline, meta: dict[str, Any], path: Path) -> None:
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def load_final_a(path: Path, classes: list[str]) -> tuple[Pipeline, dict[str, Any]]:
    """The saved pipeline and its sidecar; the class order must match config.yaml -> gesture_classes."""
    import joblib

    meta_path = path.with_suffix(".json")
    if not path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"final model A not found: {path}; run python -m hand_track.demo.train_final")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("classes") != classes:
        raise ValueError(f"{path} was trained for classes {meta.get('classes')}, expected {classes}")
    return joblib.load(path), meta


def train_a(config: dict[str, Any], force: bool = False) -> Path:
    path = a_model_path(config)
    if path.is_file() and path.with_suffix(".json").is_file() and not force:
        logger.info("final model A exists, skipping (use --force to refit): %s", path)
        return path
    train, feature_cols = final_a_training_set(config)
    model = fit_final_a(config, train, feature_cols)
    meta = a_meta(config, train, feature_cols)
    save_final_a(model, meta, path)
    n_components = model.named_steps["pca"].n_components_ if "pca" in model.named_steps else None
    logger.info("final model A: %s on %d frames of %d participants (%s PCA components) -> %s",
                meta["classifier"], meta["n_frames"], len(meta["participants"]), n_components, path)  # fmt: skip
    return path


# --- approach B ---------------------------------------------------------------------------------


def load_final_cnn(config: dict[str, Any], device: str) -> tuple[Any, ct.TrainSettings]:
    """The saved final CNN in eval mode on `device`; the stored recipe must match (no training here)."""
    import torch

    path = cnn_weights_path(config)
    settings = cnn_settings(config, device)
    classes = list(config["gesture_classes"])
    meta_path = path.with_suffix(".json")
    if not path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"final model B not found: {path}; run python -m hand_track.demo.train_final")
    expected = dp.weights_meta(settings, classes)
    stored = json.loads(meta_path.read_text(encoding="utf-8"))
    if {k: stored.get(k) for k in expected} != expected:
        raise ValueError(f"{path} was trained with {stored}, expected {expected}; rerun train_final --force")
    model = ct.build_model(settings.backbone, len(classes), None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.to(device).eval()
    return model, settings


def train_b(config: dict[str, Any], device: str, force: bool = False) -> Path:
    cnn_cfg = config["models"]["cnn"]
    classes = list(config["gesture_classes"])
    settings = cnn_settings(config, device)
    cache_size = int(cnn_cfg["cache_size"])
    path = cnn_weights_path(config)
    logger.info("final model B: %s/%s, seed %d, %d epoch(s) (median best_epoch), device %s", settings.backbone,
                settings.regime, settings.seed, settings.max_epochs, device)  # fmt: skip
    dp.load_or_train_cnn(
        path, settings, classes, lambda: dp.cnn_training_data(config, classes, cache_size),
        (int(cnn_cfg["oom_micro_batch"]), int(cnn_cfg["oom_accumulation_steps"])), force=force,
    )  # fmt: skip
    return path


# --- CLI ------------------------------------------------------------------------------------------


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the final models of A and B on every participant (demo).")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument("--approach", choices=["A", "B", "both"], default="both")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu for B (default: cuda if available)")
    parser.add_argument("--force", action="store_true", help="Refit even if a matching model exists.")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser(config_path).parse_args(argv)
    config = load_config(args.config)
    if args.approach in ("A", "both"):
        train_a(config, force=args.force)
    if args.approach in ("B", "both"):
        train_b(config, args.device or ct.default_device(), force=args.force)


if __name__ == "__main__":
    main()
