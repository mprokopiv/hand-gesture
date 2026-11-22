"""Stage 2a — MediaPipe hand detection, cropping and landmark extraction.

The single place in the pipeline where MediaPipe is used. Batch-processes
raw images from both Stage 1a (`data/raw/webcam/**/*.png`) and Stage 1b
(`data/external/**/*`) — or, when `--input-dir` is passed, only the images
found recursively under that directory, optionally further cut down to a
deterministic random subset via `--limit N --seed S` (positive sampling
for the COCO-Hand-Big pool, see CLAUDE.md -> "Dataset for Detector
Comparison" -> "Sampling (positive)") — running MediaPipe Hands with
``static_image_mode=True`` (these are already-saved static frames, not a
live stream). For every detected hand it:

- extracts the 21 landmarks (x, y, z), and world landmarks too if
  ``config.yaml -> mediapipe.save_world_landmarks`` is true;
- crops the hand bounding box (landmark extent padded by
  ``config.yaml -> detection.bbox_padding``) and saves the crop under
  ``data/interim/cropped/mediapipe/``;
- appends one row to ``data/interim/detections_mediapipe.csv``.

The output CSV/crop paths are namespaced by detector name (``mediapipe``)
so Stage 2b (MMPose, same column schema) can write alongside this stage
without clobbering its output.

No ``gesture_class`` column is written here — labeling is a separate,
dedicated stage (Stage 3).
"""

from __future__ import annotations

import argparse
import logging
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

DETECTOR_NAME = "mediapipe"
NUM_LANDMARKS = 21
BASE_COLUMNS = ["record_id", "source", "source_image_path", "cropped_image_path", "handedness"]
TRAILING_COLUMNS = ["detection_confidence", "timestamp"]


def landmark_columns(prefix: str = "") -> list[str]:
    """Column names for one set of 21 (x, y, z) landmarks, e.g. x0,y0,z0,..."""
    return [f"{prefix}{axis}{i}" for i in range(NUM_LANDMARKS) for axis in ("x", "y", "z")]


def detections_csv_columns(save_world_landmarks: bool) -> list[str]:
    """Full, ordered column list for detections.csv."""
    columns = list(BASE_COLUMNS) + landmark_columns()
    if save_world_landmarks:
        columns += landmark_columns("w")
    return columns + TRAILING_COLUMNS


def iter_raw_images(
    raw_data_dir: str | Path,
    external_data_dir: str | Path,
    input_dir: str | Path | None = None,
) -> list[tuple[Path, str]]:
    """List every raw image to process, paired with its source label.

    When `input_dir` is given, only files found recursively under it are
    processed (source label "input_dir"), and `raw_data_dir` /
    `external_data_dir` are ignored entirely — this lets Stage 2a run
    ad hoc against any folder of images, not just the Stage 1a/1b outputs.

    Otherwise matches the standard architecture table sources:
    `data/raw/webcam/**/*.png` (source "webcam") and
    `data/external/**/*` (source "external").
    """
    if input_dir is not None:
        return [(p, "input_dir") for p in sorted(Path(input_dir).rglob("*")) if p.is_file()]

    webcam_images = sorted((Path(raw_data_dir) / "webcam").rglob("*.png"))
    external_images = sorted(p for p in Path(external_data_dir).rglob("*") if p.is_file())
    return [(p, "webcam") for p in webcam_images] + [(p, "external") for p in external_images]


def apply_sample_limit(images: list[tuple[Path, str]], limit: int, seed: int) -> list[tuple[Path, str]]:
    """Deterministically sample up to `limit` items from `images` (positive sampling for --input-dir).

    Mirrors `build_negative_sample.sample_negative_images`: a seeded
    `random.Random` over `images` (expected to already be in a stable
    order, e.g. as returned by `iter_raw_images`) so the same
    (images, limit, seed) always yields the same subset. If `limit` is
    greater than or equal to the number of available images, returns all
    of them unchanged and logs a warning.
    """
    if limit >= len(images):
        logger.warning(
            "limit (%d) >= available images (%d); processing all available images",
            limit,
            len(images),
        )
        return images
    return random.Random(seed).sample(images, limit)


def compute_bounding_box(
    landmarks_px: list[tuple[float, float]],
    image_width: int,
    image_height: int,
    padding: float,
) -> tuple[int, int, int, int]:
    """Compute a padded bounding box (x0, y0, x1, y1) around pixel-space landmarks.

    `padding` is a fraction of the tight box's width/height, added on every
    side and clipped to the image bounds. This is the same box used both to
    draw a rectangle around the hand and to crop it.
    """
    xs = [x for x, _y in landmarks_px]
    ys = [y for _x, y in landmarks_px]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    pad_x = (x_max - x_min) * padding
    pad_y = (y_max - y_min) * padding

    x0 = max(0, int(round(x_min - pad_x)))
    y0 = max(0, int(round(y_min - pad_y)))
    x1 = min(image_width, int(round(x_max + pad_x)))
    y1 = min(image_height, int(round(y_max + pad_y)))
    return x0, y0, x1, y1


def crop_to_bbox(image: Any, bbox: tuple[int, int, int, int]) -> Any:
    """Crop `image` (H, W, C) to the (x0, y0, x1, y1) bounding box."""
    x0, y0, x1, y1 = bbox
    return image[y0:y1, x0:x1]


def landmarks_to_row_dict(landmarks: list[tuple[float, float, float]], prefix: str = "") -> dict[str, float]:
    """Flatten a list of 21 (x, y, z) landmarks into `{x0: ..., y0: ..., z0: ..., ...}`."""
    row: dict[str, float] = {}
    for i, (x, y, z) in enumerate(landmarks):
        row[f"{prefix}x{i}"] = x
        row[f"{prefix}y{i}"] = y
        row[f"{prefix}z{i}"] = z
    return row


def build_detection_record(
    *,
    record_id: str,
    source: str,
    source_image_path: str | Path,
    cropped_image_path: str | Path,
    handedness: str,
    landmarks: list[tuple[float, float, float]],
    world_landmarks: list[tuple[float, float, float]] | None,
    detection_confidence: float,
    timestamp: str,
    save_world_landmarks: bool,
) -> dict[str, Any]:
    """Assemble one detections.csv row for a single detected hand."""
    row: dict[str, Any] = {
        "record_id": record_id,
        "source": source,
        "source_image_path": str(source_image_path),
        "cropped_image_path": str(cropped_image_path),
        "handedness": handedness,
    }
    row.update(landmarks_to_row_dict(landmarks))
    if save_world_landmarks:
        if world_landmarks is None:
            raise ValueError(f"save_world_landmarks is enabled but no world landmarks were provided for {record_id}")
        row.update(landmarks_to_row_dict(world_landmarks, prefix="w"))
    row["detection_confidence"] = detection_confidence
    row["timestamp"] = timestamp
    return row


def write_detections_csv(csv_path: str | Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    """Write all detection rows to `csv_path`, in the given column order."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(csv_path, index=False)


def process_image(
    hands: Any,
    image_path: Path,
    source: str,
    cropped_dir: Path,
    padding: float,
    save_world_landmarks: bool,
) -> list[dict[str, Any]]:
    """Run hand detection on one image and return its detections.csv rows.

    `hands` is an already-constructed MediaPipe `Hands` instance (or, in
    tests, a stand-in exposing the same `.process()` contract), so this
    function's wiring logic (bbox, crop, row-building) can be exercised
    without a real MediaPipe inference call.
    """
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        logger.warning("could not read image, skipping: %s", image_path)
        return []

    image_height, image_width = image_bgr.shape[:2]
    results = hands.process(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    if not results.multi_hand_landmarks:
        return []

    cropped_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat()
    rows = []
    world_landmarks_list = results.multi_hand_world_landmarks if save_world_landmarks else None

    for hand_index, (hand_landmarks, handedness) in enumerate(
        zip(results.multi_hand_landmarks, results.multi_handedness)
    ):
        landmarks = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
        landmarks_px = [(lm.x * image_width, lm.y * image_height) for lm in hand_landmarks.landmark]
        bbox = compute_bounding_box(landmarks_px, image_width, image_height, padding)

        record_id = f"{source}_{image_path.stem}_{hand_index}"
        cropped_path = cropped_dir / f"{record_id}.png"
        cv2.imwrite(str(cropped_path), crop_to_bbox(image_bgr, bbox))

        world_landmarks = None
        if save_world_landmarks and world_landmarks_list is not None:
            world_landmarks = [(lm.x, lm.y, lm.z) for lm in world_landmarks_list[hand_index].landmark]

        classification = handedness.classification[0]
        rows.append(
            build_detection_record(
                record_id=record_id,
                source=source,
                source_image_path=image_path,
                cropped_image_path=cropped_path,
                handedness=classification.label,
                landmarks=landmarks,
                world_landmarks=world_landmarks,
                detection_confidence=classification.score,
                timestamp=timestamp,
                save_world_landmarks=save_world_landmarks,
            )
        )

    return rows


def create_hands_detector(
    mediapipe_cfg: dict[str, Any], max_num_hands: int | None = None, static_image_mode: bool = True
) -> Any:
    """Build the MediaPipe Hands detector from `config.yaml -> mediapipe`.

    The single place a detector is constructed, shared by Stage 2a,
    `landmarks_on_crops` and the demos. ``static_image_mode=True`` by default
    (saved frames, not a live stream); the live webcam demo passes False and
    then also gets ``min_tracking_confidence``. `max_num_hands` overrides the
    config value when given. Usable as a context manager.
    """
    import mediapipe as mp

    kwargs: dict[str, Any] = {}
    if not static_image_mode:
        kwargs["min_tracking_confidence"] = mediapipe_cfg["min_tracking_confidence"]
    return mp.solutions.hands.Hands(
        static_image_mode=static_image_mode,
        max_num_hands=mediapipe_cfg["max_num_hands"] if max_num_hands is None else max_num_hands,
        min_detection_confidence=mediapipe_cfg["min_detection_confidence"],
        **kwargs,
    )


def resolve_output_paths(paths: dict[str, Any]) -> tuple[Path, Path]:
    """Compute (detections_csv_path, cropped_dir) for this detector from `config.yaml -> paths`.

    Namespaced by `DETECTOR_NAME` so Stage 2b (MMPose) can write its own
    CSV/crops under the same parents without colliding with Stage 2a's.
    """
    cropped_dir = Path(paths["cropped_dir"]) / DETECTOR_NAME
    detections_csv_path = Path(paths["interim_data_dir"]) / f"detections_{DETECTOR_NAME}.csv"
    return detections_csv_path, cropped_dir


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    """Build Stage 2a's CLI parser (kept separate from `main()` so it's testable without MediaPipe)."""
    parser = argparse.ArgumentParser(description="Stage 2a — MediaPipe hand detection and cropping.")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help=(
            "Process only images found recursively under this directory, ignoring the "
            "config.yaml raw/external source paths. CSV/crop outputs still go to the "
            "standard config.yaml-derived paths."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Process a deterministic random subset of N images from --input-dir instead of "
            "all of them (requires --input-dir). Seeded by --seed."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for --limit sampling (default: config.yaml -> split.random_seed).",
    )
    return parser


def parse_args(argv: list[str] | None = None, config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.Namespace:
    """Parse Stage 2a's CLI args, enforcing that --limit is only valid together with --input-dir."""
    parser = build_arg_parser(config_path)
    args = parser.parse_args(argv)
    if args.limit is not None and args.input_dir is None:
        parser.error("--limit requires --input-dir to be set (it samples from an arbitrary input directory).")
    return args


def main(config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
    args = parse_args(config_path=config_path)

    config = load_config(args.config)
    paths = config["paths"]
    mediapipe_cfg = config["mediapipe"]
    padding = config["detection"]["bbox_padding"]
    save_world_landmarks = mediapipe_cfg["save_world_landmarks"]
    seed = args.seed if args.seed is not None else config["split"]["random_seed"]

    detections_csv_path, cropped_dir = resolve_output_paths(paths)

    images = iter_raw_images(paths["raw_data_dir"], paths["external_data_dir"], input_dir=args.input_dir)
    if args.limit is not None:
        images = apply_sample_limit(images, args.limit, seed)
    logger.info("found %d raw image(s) to process", len(images))

    rows: list[dict[str, Any]] = []
    with create_hands_detector(mediapipe_cfg) as hands:
        for image_path, source in images:
            rows.extend(process_image(hands, image_path, source, cropped_dir, padding, save_world_landmarks))

    write_detections_csv(detections_csv_path, rows, detections_csv_columns(save_world_landmarks))
    logger.info("wrote %d detection row(s) to %s", len(rows), detections_csv_path)


if __name__ == "__main__":
    main()
