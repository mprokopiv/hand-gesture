"""Presentation demo: final models trained on all participants label new hand photos (approaches A and B).

This is an illustration only, not an evaluation: no metrics are computed and
nothing is written to ``results/``. Everything goes to ``config.yaml -> demo``
paths under ``data/interim/demo/`` (ignored by git).

- **Input**: ``demo.input_dir`` photos (``demo.extensions``), already square
  hand regions. EXIF orientation is applied (``PIL.ImageOps.exif_transpose``).
- **Final model A**: kNN on the 38 geometric features of every non-dark own
  frame with a detected hand (``features_geom.csv``), StandardScaler + kNN
  as one pipeline (``classical.build_pipeline``). ``n_neighbors`` comes from
  ``models.classical.classifiers.knn`` and is chosen by mean macro-F1 over
  person-level GroupKFold splits of all participants
  (``make_folds.inner_splits``, ``folds.inner_n_splits``, ``folds.seed``),
  as in C4 (``classical.select_params``). For a new photo the features are
  computed with the pipeline's own functions: MediaPipe with the Stage 1e
  settings (``create_hands_detector`` + ``detect_one``), N2
  (``normalize.normalize_all``) and ``build_feature_matrix.compute_features``.
- **Final model B**: ``demo.backbone`` / ``demo.regime`` with the C6 recipe
  and the ``cnn_train`` functions (256 px cache, 224 px input,
  augmentation, AdamW, micro-batch 16 x 2, backbone BatchNorm in eval mode,
  CUDA OOM fallback) on every non-dark own crop of all participants, without
  validation, seed ``demo.seed``. The number of epochs is the median
  ``best_epoch`` of that backbone/regime in ``models.cnn.runs_table``,
  rounded half up. Weights are saved in ``demo.models_dir`` and reused;
  ``--force`` retrains.
- **Output** in ``demo.output_dir``: ``<photo>_demo.png`` (photo, keypoints
  when a hand is found, Ukrainian captions from ``demo.captions`` /
  ``demo.class_names`` with a decimal comma), ``demo_sheet.png`` (all
  panels in one row) and ``predictions.csv`` (all probabilities of both
  approaches).

torch, torchvision and mediapipe are imported lazily inside functions.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pandas as pd

from hand_track.detection.detect_and_crop import create_hands_detector  # mediapipe is imported inside it
from hand_track.detection.landmarks_on_crops import detect_one, landmarks_csv_columns
from hand_track.evaluation.compare_ab import format_number
from hand_track.features.build_feature_matrix import FINGERS, compute_features, points_from_n2
from hand_track.models import classical as cl
from hand_track.models import cnn_train as ct
from hand_track.preprocessing.make_folds import inner_splits
from hand_track.preprocessing.normalize import normalize_all
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

if TYPE_CHECKING:
    from PIL import Image as PILImage
    from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

PALM_LINKS = [(5, 9), (9, 13), (13, 17)]  # knuckle line; finger chains come from build_feature_matrix.FINGERS


# --- inputs ---------------------------------------------------------------------------------------


def list_photos(input_dir: Path, extensions: list[str]) -> list[Path]:
    exts = {e.lower() for e in extensions}
    return (
        sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in exts) if input_dir.is_dir() else []
    )


def load_photo(path: Path) -> np.ndarray:
    """RGB uint8 array with the EXIF orientation applied."""
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy()


# --- approach A ---------------------------------------------------------------------------------------


def fit_final_knn(config: dict[str, Any]) -> tuple[Pipeline, dict[str, Any], float]:
    """kNN on GEOM over all non-dark frames with a hand; n_neighbors chosen by person-level GroupKFold (C4)."""
    folds_cfg = config["folds"]
    classes = list(config["gesture_classes"])
    folds = pd.read_csv(folds_cfg["outer_csv"], dtype=str, keep_default_na=False)
    folds["train_only"] = cl.to_bool(folds["train_only"])
    frames_all = pd.read_csv(Path(config["own_data"]["interim_dir"]) / "frames_all.csv", dtype=str)
    table, feature_cols = cl.load_feature_table(
        "GEOM",
        Path(config["normalization"]["output_dir"]),
        Path(config["features"]["output_csv"]),
        folds,
        frames_all,
    )
    train = table[table["found"] & ~table["excluded_dark"] & ~table["train_only"]].reset_index(drop=True)
    seed, n_splits = int(folds_cfg["seed"]), int(folds_cfg["inner_n_splits"])
    persons = sorted(train["participant_id"].unique())
    fold = cl.FoldData(train=train, test=train.iloc[0:0], inner=inner_splits(persons, n_splits, seed))
    grid = config["models"]["classical"]["classifiers"]["knn"]
    params, score = cl.select_params(fold, feature_cols, "GEOM", "none", "knn", grid, classes, seed)
    model = cl.build_pipeline("GEOM", "none", "knn", params, seed)
    model.fit(train[feature_cols].to_numpy(), cl.encode(train["gesture"], classes))
    logger.info("final kNN: %s (mean GroupKFold macro-F1 %.4f), %d frames of %d persons", params, score,
                len(train), len(persons))  # fmt: skip
    return model, params, score


def photo_features(hands: Any, rgb: np.ndarray, normalization_cfg: dict[str, Any]) -> tuple[bool, np.ndarray, Any]:
    """(found, (21, 3) normalized landmarks or NaN, 1-row feature table) for one photo, via the pipeline functions."""
    row = detect_one(hands, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), save_world_landmarks=False)
    row["crop_h"], row["crop_w"] = rgb.shape[:2]
    landmarks = pd.DataFrame([row], columns=landmarks_csv_columns(save_world_landmarks=False))  # as Stage 1e
    n2 = normalize_all(landmarks, int(normalization_cfg["wrist_landmark"]),
                       int(normalization_cfg["palm_reference_landmark"]))["N2"]  # fmt: skip
    features = compute_features(points_from_n2(n2))
    found = bool(row["found"]) and not features.isna().any(axis=None)
    xyz = np.array([[row.get(f"{a}{i}", np.nan) for a in "xyz"] for i in range(21)], dtype=float)
    return found, xyz, features


def predict_a(model: Pipeline, features: pd.DataFrame, found: bool, n_classes: int) -> np.ndarray:
    """Class probabilities of the final kNN; all-NaN when no hand was detected."""
    if not found:
        return np.full(n_classes, np.nan)
    return cl.full_proba(model, features.to_numpy(), n_classes)[0]


# --- approach B -------------------------------------------------------------------------------------


def final_epochs(runs_csv: Path, backbone: str, regime: str) -> int:
    """Median best_epoch of the cross-validated runs of this backbone/regime, rounded half up."""
    runs = pd.read_csv(runs_csv)
    best = runs.loc[(runs["backbone"] == backbone) & (runs["regime"] == regime), "best_epoch"].astype(float)
    if best.empty:
        raise ValueError(f"no {backbone}/{regime} runs in {runs_csv}")
    return max(1, int(math.floor(float(np.median(best)) + 0.5)))


def train_all(
    settings: ct.TrainSettings, cache: np.ndarray, labels: np.ndarray, n_classes: int, holder: dict[str, Any]
) -> Any:
    """C6 training on every frame for settings.max_epochs epochs (no validation); weights go to holder['state']."""
    import time

    import torch

    ct.seed_everything(settings.seed)
    model = ct.build_model(settings.backbone, n_classes, settings.weights)
    model = model.to(settings.device)
    optimizer = ct.make_optimizer(model, settings)
    scaler = torch.cuda.amp.GradScaler(enabled=settings.use_amp)
    generator = torch.Generator().manual_seed(settings.seed)
    rows = np.arange(len(cache))
    start = time.perf_counter()
    for epoch in range(1, settings.max_epochs + 1):
        loss = ct.train_epoch(model, optimizer, scaler, cache, rows, labels, settings, generator)
        logger.info("final %s/%s epoch %d/%d: loss %.4f", settings.backbone, settings.regime, epoch,
                    settings.max_epochs, loss)  # fmt: skip
    holder["state"] = ct.cpu_state(model)
    seconds = time.perf_counter() - start
    return ct.RunResult(np.zeros((0, 0)), settings.max_epochs, settings.max_epochs, float("nan"), round(seconds, 2),
                        micro_batch=settings.micro_batch)  # fmt: skip


def weights_meta(settings: ct.TrainSettings, classes: list[str], n_frames: int | None = None) -> dict[str, Any]:
    meta = {"backbone": settings.backbone, "regime": settings.regime, "seed": settings.seed,
            "epochs": settings.max_epochs, "classes": classes}  # fmt: skip
    if n_frames is not None:
        meta["n_frames"] = n_frames
    return meta


def load_or_train_cnn(
    weights_path: Path,
    settings: ct.TrainSettings,
    classes: list[str],
    training_data: Callable[[], tuple[np.ndarray, np.ndarray]],
    oom_fallback: tuple[int, int],
    force: bool = False,
) -> tuple[Any, bool]:
    """(model in eval mode, trained_now). Saved weights are reused when their recipe matches, unless force.

    `training_data` (cache, labels) is only called when training is needed, since caching every crop is slow.
    """
    import torch

    meta_path = weights_path.with_suffix(".json")
    expected = weights_meta(settings, classes)
    reusable = not force and weights_path.is_file() and meta_path.is_file()
    if reusable:
        stored = json.loads(meta_path.read_text(encoding="utf-8"))
        reusable = {k: stored.get(k) for k in expected} == expected
        if not reusable:
            logger.warning("stored weights %s were trained with %s, expected %s; retraining", weights_path,
                           {k: stored.get(k) for k in expected}, expected)  # fmt: skip
    trained = False
    if reusable:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        logger.info("reusing final CNN weights %s", weights_path)
    else:
        cache, labels = training_data()
        holder: dict[str, Any] = {}
        result = ct.run_with_oom_fallback(
            lambda s: train_all(s, cache, labels, len(classes), holder), settings, *oom_fallback
        )
        state = holder["state"]
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, weights_path)
        meta = {**weights_meta(settings, classes, len(labels)), "micro_batch": result.micro_batch,
                "oom_fallback": result.oom_fallback, "train_seconds": result.train_seconds}  # fmt: skip
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info("trained final CNN on %d frames in %.0fs -> %s", len(labels), result.train_seconds, weights_path)
        trained = True
    model = ct.build_model(settings.backbone, len(classes), None)  # architecture only; weights come from `state`
    model.load_state_dict(state)
    model.to(settings.device).eval()
    return model, trained


def predict_b(model: Any, photos: list[np.ndarray], settings: ct.TrainSettings, cache_size: int) -> np.ndarray:
    """Softmax probabilities for the photos, preprocessed exactly like the training crops (cache, resize, norm)."""
    if not photos:
        return np.zeros((0, 0))
    cache = np.stack([ct.cache_image(rgb, cache_size) for rgb in photos])
    return ct.predict_proba(model, cache, np.arange(len(cache)), settings, settings.micro_batch)


# --- output -------------------------------------------------------------------------------------------


def caption_lines(a_proba: np.ndarray, a_found: bool, b_proba: np.ndarray, classes: list[str],
                  demo_cfg: dict[str, Any]) -> list[str]:  # fmt: skip
    """The two Ukrainian caption lines, e.g. 'Підхід A (kNN): кулак 0,93' (texts from demo.captions)."""
    names, captions = demo_cfg["class_names"], demo_cfg["captions"]
    decimals = int(demo_cfg["probability_decimals"])

    def describe(template: str, proba: np.ndarray) -> str:
        best = int(np.argmax(proba))
        return template.format(cls=names[classes[best]], p=format_number(float(proba[best]), decimals))

    line_a = describe(captions["a_found"], a_proba) if a_found else captions["a_missing"]
    return [line_a, describe(captions["b"], b_proba)]


def load_font(paths: list[str], size: int) -> Any:
    """First readable TrueType font from `paths` (a bare file name is also looked up via matplotlib)."""
    from PIL import ImageFont

    for path in paths:
        candidates = [path]
        if not Path(path).is_absolute():
            try:
                import matplotlib

                candidates.append(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / path))
            except ImportError:
                pass
        for candidate in candidates:
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    logger.warning("none of %s could be loaded; using PIL's default font", paths)
    return ImageFont.load_default()


def hand_connections() -> list[tuple[int, int]]:
    """Wrist-to-tip chains of every finger (build_feature_matrix.FINGERS) plus the knuckle line."""
    links = []
    for joints in FINGERS.values():
        chain = [0, *joints]
        links += list(zip(chain[:-1], chain[1:]))
    return links + PALM_LINKS


def render_panel(rgb: np.ndarray, xyz: np.ndarray, found: bool, lines: list[str], font: Any,
                 display_size: int) -> PILImage.Image:  # fmt: skip
    """Photo (fit into display_size), keypoints when found, and the caption lines underneath."""
    from PIL import Image, ImageDraw

    photo = Image.fromarray(rgb)
    scale = display_size / max(photo.size)
    photo = photo.resize((max(1, round(photo.width * scale)), max(1, round(photo.height * scale))))
    draw = ImageDraw.Draw(photo)
    if found:
        pts = [(x * photo.width, y * photo.height) for x, y in xyz[:, :2]]
        width = max(2, display_size // 160)
        for a, b in hand_connections():
            draw.line([pts[a], pts[b]], fill=(255, 255, 255), width=width + 2)
            draw.line([pts[a], pts[b]], fill=(0, 160, 0), width=width)
        r = max(3, display_size // 100)
        for x, y in pts:
            draw.ellipse([x - r, y - r, x + r, y + r], fill=(220, 0, 0), outline=(255, 255, 255))
    line_h = int(font.size * 1.4) if hasattr(font, "size") else 16
    pad = line_h // 3
    panel = Image.new("RGB", (max(photo.width, display_size), photo.height + pad * 2 + line_h * len(lines)), "white")
    panel.paste(photo, ((panel.width - photo.width) // 2, 0))
    text = ImageDraw.Draw(panel)
    for i, line in enumerate(lines):
        text.text((pad, photo.height + pad + i * line_h), line, fill=(0, 0, 0), font=font)
    return panel


def demo_sheet(panels: list[PILImage.Image], gap: int = 12) -> PILImage.Image:
    from PIL import Image

    width = sum(p.width for p in panels) + gap * (len(panels) - 1)
    sheet = Image.new("RGB", (width, max(p.height for p in panels)), "white")
    x = 0
    for panel in panels:
        sheet.paste(panel, (x, 0))
        x += panel.width + gap
    return sheet


def prediction_row(photo: Path, a_found: bool, a_proba: np.ndarray, b_proba: np.ndarray,
                   classes: list[str]) -> dict[str, Any]:  # fmt: skip
    row: dict[str, Any] = {"photo": photo.name, "a_hand_found": a_found,
                           "a_pred": classes[int(np.argmax(a_proba))] if a_found else ""}  # fmt: skip
    row.update({f"a_p_{c}": (float(p) if a_found else np.nan) for c, p in zip(classes, a_proba)})
    row["b_pred"] = classes[int(np.argmax(b_proba))]
    row.update({f"b_p_{c}": float(p) for c, p in zip(classes, b_proba)})
    return row


# --- orchestration -------------------------------------------------------------------------------------


def cnn_training_data(config: dict[str, Any], classes: list[str], cache_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Cache and labels of every non-dark own crop of all participants (no validation split)."""
    table = ct.load_table(
        Path(config["crop"]["output_dir"]) / "crops_all.csv",
        Path(config["folds"]["outer_csv"]),
        Path(config["own_data"]["interim_dir"]) / "frames_all.csv",
    )
    table = table[~table["train_only"]].reset_index(drop=True)
    logger.info("final CNN training set: %d non-dark crops of %d participants", len(table),
                table["participant_id"].nunique())  # fmt: skip
    return ct.load_image_cache(table["crop_path"].tolist(), cache_size), cl.encode(table["gesture"], classes)


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Demo: label new hand photos with the final models of A and B.")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument("--input-dir", type=str, default=None, help="Default: demo.input_dir")
    parser.add_argument("--output-dir", type=str, default=None, help="Default: demo.output_dir")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--force", action="store_true", help="Retrain the final CNN even if weights exist.")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser(config_path).parse_args(argv)
    config = load_config(args.config)
    demo_cfg, cnn_cfg = config["demo"], config["models"]["cnn"]
    classes = list(config["gesture_classes"])
    input_dir = Path(args.input_dir or demo_cfg["input_dir"])
    output_dir = Path(args.output_dir or demo_cfg["output_dir"])
    photos = list_photos(input_dir, list(demo_cfg["extensions"]))
    if not photos:
        logger.error("no photos (%s) in %s", ", ".join(demo_cfg["extensions"]), input_dir)
        return

    knn, _params, _score = fit_final_knn(config)

    backbone, regime, seed = demo_cfg["backbone"], demo_cfg["regime"], int(demo_cfg["seed"])
    epochs = final_epochs(Path(cnn_cfg["runs_table"]), backbone, regime)
    device = args.device or ct.default_device()
    settings = replace(ct.settings_from_config(cnn_cfg, backbone, regime, seed, device), max_epochs=epochs)
    cache_size = int(cnn_cfg["cache_size"])
    weights_path = Path(demo_cfg["models_dir"]) / f"{backbone}_{regime}_all_s{seed}.pt"
    logger.info("final CNN: %s/%s, seed %d, %d epoch(s) (median best_epoch), device %s", backbone, regime, seed,
                epochs, device)  # fmt: skip
    model, _trained = load_or_train_cnn(
        weights_path, settings, classes, lambda: cnn_training_data(config, classes, cache_size),
        (int(cnn_cfg["oom_micro_batch"]), int(cnn_cfg["oom_accumulation_steps"])), force=args.force,
    )  # fmt: skip

    images = [load_photo(p) for p in photos]
    b_probas = predict_b(model, images, settings, cache_size)
    font = load_font(list(demo_cfg["font_paths"]), int(demo_cfg["font_size"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, panels = [], []
    lm_cfg = config["landmarks_on_crops"]
    with create_hands_detector(config["mediapipe"], max_num_hands=int(lm_cfg["max_num_hands"])) as hands:
        for photo, rgb, b_proba in zip(photos, images, b_probas):
            found, xyz, features = photo_features(hands, rgb, config["normalization"])
            a_proba = predict_a(knn, features, found, len(classes))
            lines = caption_lines(a_proba, found, b_proba, classes, demo_cfg)
            panel = render_panel(rgb, xyz, found, lines, font, int(demo_cfg["display_size"]))
            panel.save(output_dir / f"{photo.stem}_demo.png")
            panels.append(panel)
            rows.append(prediction_row(photo, found, a_proba, b_proba, classes))
            logger.info("%s: %s | %s", photo.name, *lines)
    demo_sheet(panels).save(output_dir / "demo_sheet.png")
    pd.DataFrame(rows).round(6).to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8")
    logger.info("wrote %d panel(s), demo_sheet.png and predictions.csv to %s", len(panels), output_dir)


if __name__ == "__main__":
    main()
