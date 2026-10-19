"""Crop the hand region of interest from own-data frames (shared by approaches A and B).

The recording page shows the participant a square guide box and stores it
per frame as normalized ``roi_x, roi_y, roi_w, roi_h`` (0..1). This stage
turns that box into a padded square crop at native resolution — no
detector, no resizing (the CNN resize happens later) — so both the
landmark-based approach (A) and the CNN approach (B) start from exactly
the same pixels.

Crop geometry (`compute_crop_box`): the center is the ROI center, the side
is ``max(w_px, h_px) * (1 + 2 * padding)``; the side is clamped to the
frame's shorter side and the square is shifted (never shrunk further) to
stay inside the frame.

Input: ``<own_data.interim_dir>/frames_all.csv`` (Stage 1c); each JPEG is
``<own_data.packs_dir>/<pack_id>/<filename>``. Output under
``crop.output_dir``: ``<participant_id>/<frame_id>.jpg`` crops and
``crops_all.csv``. Dark frames (``brightness_px < crop.min_brightness_px``)
are still cropped and only flagged via ``excluded_dark`` /
``exclusion_reason`` — nothing is deleted or skipped.

Idempotent: an existing crop file is not re-encoded unless ``--force`` is
passed, and the whole run is skipped when ``crops_all.csv`` is newer than
``frames_all.csv`` and every crop exists.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from hand_track.capture.ingest_participant_pack import read_image
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

CROPS_CSV_COLUMNS = [
    "frame_id",
    "participant_id",
    "crop_path",
    "crop_x",
    "crop_y",
    "crop_side",
    "orig_w",
    "orig_h",
    "brightness_px",
    "excluded_dark",
    "exclusion_reason",
]


def compute_crop_box(
    image_width: int, image_height: int, roi_norm: tuple[float, float, float, float], padding: float
) -> tuple[int, int, int]:
    """Square crop box (x, y, side) in pixels for a normalized ROI (x, y, w, h).

    Center = ROI center; side = max(w_px, h_px) * (1 + 2 * padding), clamped
    to min(image_width, image_height); the square is then shifted to lie
    fully inside the frame.
    """
    roi_x, roi_y, roi_w, roi_h = (float(v) for v in roi_norm)
    if not all(np.isfinite([roi_x, roi_y, roi_w, roi_h])) or roi_w <= 0 or roi_h <= 0:
        raise ValueError(f"invalid ROI {roi_norm!r}")
    if padding < 0:
        raise ValueError(f"padding must be >= 0, got {padding}")

    w_px, h_px = roi_w * image_width, roi_h * image_height
    center_x = roi_x * image_width + w_px / 2
    center_y = roi_y * image_height + h_px / 2
    side = min(int(round(max(w_px, h_px) * (1 + 2 * padding))), image_width, image_height)
    side = max(side, 1)

    x = min(max(int(round(center_x - side / 2)), 0), image_width - side)
    y = min(max(int(round(center_y - side / 2)), 0), image_height - side)
    return x, y, side


def crop_hand(
    image: np.ndarray, roi_norm: tuple[float, float, float, float], padding: float
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Crop the padded square hand region from `image`; returns (crop, (x, y, side)).

    The crop is a view at native resolution (no resizing); copy it if you
    need to modify it independently of `image`.
    """
    height, width = image.shape[:2]
    x, y, side = compute_crop_box(width, height, roi_norm, padding)
    return image[y : y + side, x : x + side], (x, y, side)


def write_jpeg(path: Path, image: np.ndarray, quality: int) -> None:
    """Encode and write a JPEG via imencode + tofile so non-ASCII Windows paths work too."""
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise OSError(f"could not encode JPEG for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer.tofile(str(path))


def crop_frames(
    frames: pd.DataFrame, packs_dir: Path, output_dir: Path, crop_cfg: dict[str, Any], force: bool = False
) -> pd.DataFrame:
    """Crop every frame and return the crops_all table (one row per input frame, in input order)."""
    padding = float(crop_cfg["padding"])
    quality = int(crop_cfg["jpeg_quality"])
    min_brightness = float(crop_cfg["min_brightness_px"])
    rows, written, reused, failed = [], 0, 0, 0

    for frame in frames.itertuples(index=False):
        crop_path = output_dir / str(frame.participant_id) / f"{frame.frame_id}.jpg"
        roi = (frame.roi_x, frame.roi_y, frame.roi_w, frame.roi_h)
        orig_w, orig_h = int(frame.width), int(frame.height)
        box: tuple[int, int, int] | None = None

        if crop_path.is_file() and not force:
            # Geometry depends only on the frame size and ROI, so no decode is needed to reuse a crop.
            box = compute_crop_box(orig_w, orig_h, roi, padding)
            reused += 1
        else:
            image = read_image(packs_dir / str(frame.pack_id) / str(frame.filename))
            if image is None:
                logger.warning("could not read frame, no crop written: %s", frame.frame_id)
                failed += 1
            else:
                orig_h, orig_w = image.shape[:2]
                crop, box = crop_hand(image, roi, padding)
                write_jpeg(crop_path, crop, quality)
                written += 1

        brightness = pd.to_numeric(getattr(frame, "brightness_px", None), errors="coerce")
        dark = bool(pd.notna(brightness) and brightness < min_brightness)
        rows.append(
            {
                "frame_id": frame.frame_id,
                "participant_id": frame.participant_id,
                "crop_path": crop_path.as_posix() if box else "",
                "crop_x": box[0] if box else None,
                "crop_y": box[1] if box else None,
                "crop_side": box[2] if box else None,
                "orig_w": orig_w,
                "orig_h": orig_h,
                "brightness_px": brightness,
                "excluded_dark": dark,
                "exclusion_reason": "dark" if dark else "",
            }
        )

    logger.info("crops: %d written, %d reused, %d failed", written, reused, failed)
    return pd.DataFrame(rows, columns=CROPS_CSV_COLUMNS)


def outputs_are_fresh(frames_csv: Path, crops_csv: Path) -> bool:
    """True if crops_all.csv is newer than frames_all.csv and every crop it lists exists."""
    if not crops_csv.is_file() or crops_csv.stat().st_mtime <= frames_csv.stat().st_mtime:
        return False
    crop_paths = pd.read_csv(crops_csv, usecols=["crop_path"], dtype=str, keep_default_na=False)["crop_path"]
    return all(p and Path(p).is_file() for p in crop_paths)


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Crop the hand ROI (native resolution) from own-data frames.")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument(
        "--frames-csv",
        type=str,
        default=None,
        help="Input table (default: <own_data.interim_dir>/frames_all.csv).",
    )
    parser.add_argument("--packs-dir", type=str, default=None, help="Packs folder (default: own_data.packs_dir).")
    parser.add_argument("--output-dir", type=str, default=None, help="Crop folder (default: crop.output_dir).")
    parser.add_argument("--force", action="store_true", help="Re-encode every crop and rebuild crops_all.csv.")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser(config_path).parse_args(argv)
    config = load_config(args.config)
    own_cfg, crop_cfg = config["own_data"], config["crop"]

    frames_csv = Path(args.frames_csv or Path(own_cfg["interim_dir"]) / "frames_all.csv")
    packs_dir = Path(args.packs_dir or own_cfg["packs_dir"])
    output_dir = Path(args.output_dir or crop_cfg["output_dir"])
    crops_csv = output_dir / "crops_all.csv"

    if not frames_csv.is_file():
        logger.error("input table does not exist: %s (run ingest_participant_pack first)", frames_csv)
        return
    if not args.force and outputs_are_fresh(frames_csv, crops_csv):
        logger.info("%s is up to date; skipping (use --force to rebuild)", crops_csv)
        return

    frames = pd.read_csv(frames_csv, dtype=str, keep_default_na=False)
    crops = crop_frames(frames, packs_dir, output_dir, crop_cfg, force=args.force)
    output_dir.mkdir(parents=True, exist_ok=True)
    crops.to_csv(crops_csv, index=False, encoding="utf-8")
    logger.info("wrote %d row(s) to %s (%d flagged dark)", len(crops), crops_csv, int(crops["excluded_dark"].sum()))


if __name__ == "__main__":
    main()
