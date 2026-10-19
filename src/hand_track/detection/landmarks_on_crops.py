"""MediaPipe hand landmarks on own-data ROI crops (approach A) and the hand detection rate.

Runs MediaPipe Hands on every crop listed in ``crops_all.csv`` (Stage 1d),
including frames flagged ``excluded_dark`` (the flag is only carried
over), and writes one row per crop: ``found``, ``score``,
``handedness_mp``, the crop size, the time of the detector call alone
(``time_ms``), and the 21 landmarks (x, y, z) in normalized crop
coordinates — plus world landmarks when ``config.yaml -> mediapipe.
save_world_landmarks`` is true. A crop where no hand is found keeps its
row with NaN landmarks: a detector miss is an error of approach A, never
a reason to drop the frame. No ground truth or manual hand annotation is
used anywhere.

Notes on the MediaPipe outputs:

- ``score`` is the only confidence the MediaPipe Hands solution API
  exposes per hand — the handedness classification score. It is not a
  calibrated detection/presence probability.
- ``handedness_mp`` is kept for diagnostics only. The saved frames are not
  mirrored, so MediaPipe's left/right may be swapped; the hand label used
  everywhere else comes from ``frames_all.csv`` (``hand``).

The detector is built by ``detect_and_crop.create_hands_detector`` (the
same construction as Stage 2a, with ``max_num_hands`` from
``config.yaml -> landmarks_on_crops``).

Outputs: ``landmarks_on_crops.output_csv`` and the detection-rate table
``landmarks_on_crops.rate_table`` (n, k, rate overall and per group, joined
with ``frames_all.csv`` on ``frame_id``). Idempotent: skipped when both
outputs are newer than both input tables, unless ``--force``.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from hand_track.capture.ingest_participant_pack import read_image
from hand_track.detection.detect_and_crop import create_hands_detector, landmark_columns
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

BASE_COLUMNS = [
    "frame_id",
    "participant_id",
    "found",
    "score",
    "handedness_mp",
    "crop_w",
    "crop_h",
    "excluded_dark",
    "time_ms",
]
RATE_COLUMNS = ["group_by", "group", "n", "k", "rate"]


def landmarks_csv_columns(save_world_landmarks: bool) -> list[str]:
    columns = BASE_COLUMNS + landmark_columns()
    if save_world_landmarks:
        columns += landmark_columns("w")
    return columns


def detect_one(hands: Any, image_bgr: np.ndarray, save_world_landmarks: bool) -> dict[str, Any]:
    """Run the detector on one crop; returns found/score/handedness_mp/time_ms and landmark values.

    `hands` is a MediaPipe Hands instance or any stand-in with the same
    `.process(rgb_image)` contract. Only the `.process()` call is timed.
    """
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    start = time.perf_counter()
    results = hands.process(rgb)
    time_ms = (time.perf_counter() - start) * 1000

    row: dict[str, Any] = {"found": False, "score": np.nan, "handedness_mp": "", "time_ms": round(time_ms, 3)}
    if not results.multi_hand_landmarks:
        return row

    row["found"] = True
    classification = results.multi_handedness[0].classification[0]
    row["score"] = float(classification.score)
    row["handedness_mp"] = classification.label
    for i, lm in enumerate(results.multi_hand_landmarks[0].landmark):
        row[f"x{i}"], row[f"y{i}"], row[f"z{i}"] = lm.x, lm.y, lm.z
    world = getattr(results, "multi_hand_world_landmarks", None)
    if save_world_landmarks and world:
        for i, lm in enumerate(world[0].landmark):
            row[f"wx{i}"], row[f"wy{i}"], row[f"wz{i}"] = lm.x, lm.y, lm.z
    return row


def process_crops(crops: pd.DataFrame, hands: Any, save_world_landmarks: bool) -> pd.DataFrame:
    """One output row per crop (in input order); missing landmarks stay NaN."""
    rows = []
    for crop in crops.itertuples(index=False):
        row: dict[str, Any] = {
            "frame_id": crop.frame_id,
            "participant_id": crop.participant_id,
            "excluded_dark": str(crop.excluded_dark).strip().lower() == "true",
        }
        image = read_image(Path(crop.crop_path))
        if image is None:
            logger.warning("could not read crop, recorded as not found: %s", crop.crop_path)
            row.update(found=False, score=np.nan, handedness_mp="", time_ms=np.nan, crop_w=np.nan, crop_h=np.nan)
        else:
            row["crop_h"], row["crop_w"] = image.shape[:2]
            row.update(detect_one(hands, image, save_world_landmarks))
        rows.append(row)
        if len(rows) % 500 == 0:
            logger.info("processed %d/%d crop(s)", len(rows), len(crops))
    return pd.DataFrame(rows, columns=landmarks_csv_columns(save_world_landmarks))


def detection_rate_table(landmarks: pd.DataFrame, frames_all: pd.DataFrame, group_by: list[str]) -> pd.DataFrame:
    """Long table (group_by, group, n, k, rate): overall first, then one block per grouping column.

    Grouping columns other than those already in `landmarks` (e.g. lighting
    level, hand) are taken from `frames_all` via a left join on frame_id, so
    every crop counts even if its frame metadata is missing (group "").
    """
    extra = [c for c in group_by if c not in landmarks.columns and c in frames_all.columns]
    merged = landmarks.merge(frames_all[["frame_id", *extra]], on="frame_id", how="left")
    found = merged["found"].astype(bool)

    rows = [{"group_by": "all", "group": "all", "n": len(merged), "k": int(found.sum())}]
    for column in group_by:
        if column not in merged.columns:
            logger.warning("grouping column %r not available; skipped", column)
            continue
        keys = merged[column].fillna("").astype(str)
        for key, group_found in found.groupby(keys, sort=True):
            rows.append({"group_by": column, "group": key, "n": len(group_found), "k": int(group_found.sum())})

    table = pd.DataFrame(rows, columns=RATE_COLUMNS[:-1])
    table["rate"] = (table["k"] / table["n"]).round(4)
    return table


def outputs_are_fresh(inputs: list[Path], outputs: list[Path]) -> bool:
    if not all(p.is_file() for p in outputs):
        return False
    return min(p.stat().st_mtime for p in outputs) > max(p.stat().st_mtime for p in inputs)


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MediaPipe hand landmarks on own-data ROI crops (approach A).")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument("--crops-csv", type=str, default=None, help="Default: <crop.output_dir>/crops_all.csv")
    parser.add_argument("--frames-csv", type=str, default=None, help="Default: <own_data.interim_dir>/frames_all.csv")
    parser.add_argument("--force", action="store_true", help="Re-run the detector even if outputs are up to date.")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser(config_path).parse_args(argv)
    config = load_config(args.config)
    mediapipe_cfg, cfg = config["mediapipe"], config["landmarks_on_crops"]
    save_world_landmarks = bool(mediapipe_cfg["save_world_landmarks"])

    crops_csv = Path(args.crops_csv or Path(config["crop"]["output_dir"]) / "crops_all.csv")
    frames_csv = Path(args.frames_csv or Path(config["own_data"]["interim_dir"]) / "frames_all.csv")
    output_csv, rate_csv = Path(cfg["output_csv"]), Path(cfg["rate_table"])

    missing = [p for p in (crops_csv, frames_csv) if not p.is_file()]
    if missing:
        logger.error("input table(s) missing: %s", ", ".join(map(str, missing)))
        return
    if not args.force and outputs_are_fresh([crops_csv, frames_csv], [output_csv, rate_csv]):
        logger.info("%s and %s are up to date; skipping (use --force to rebuild)", output_csv, rate_csv)
        return

    crops = pd.read_csv(crops_csv, dtype=str, keep_default_na=False)
    frames_all = pd.read_csv(frames_csv, dtype=str, keep_default_na=False)
    logger.info("running MediaPipe on %d crop(s)", len(crops))
    with create_hands_detector(mediapipe_cfg, max_num_hands=cfg["max_num_hands"]) as hands:
        landmarks = process_crops(crops, hands, save_world_landmarks)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    landmarks.to_csv(output_csv, index=False, encoding="utf-8")
    rates = detection_rate_table(landmarks, frames_all, list(cfg["group_by"]))
    rate_csv.parent.mkdir(parents=True, exist_ok=True)
    rates.to_csv(rate_csv, index=False, encoding="utf-8")

    overall = rates.iloc[0]
    logger.info(
        "found a hand in %d/%d crop(s) (%.1f%%); median time_ms=%.1f; wrote %s and %s",
        overall["k"],
        overall["n"],
        100 * overall["rate"],
        landmarks["time_ms"].median(),
        output_csv,
        rate_csv,
    )


if __name__ == "__main__":
    main()
