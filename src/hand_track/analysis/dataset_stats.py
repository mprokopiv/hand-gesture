"""Dataset statistics for the COCO-Hand image pool (Stage 2a/2b/2c comparison dataset).

Summarizes a folder of images — total count, extension breakdown, and
width/height distribution — and, if a COCO-Hand annotation file is given,
also summarizes the bounding-box annotations: hands-per-image histogram,
bbox area distribution (pixels and as a fraction of the full image area),
and bbox aspect-ratio distribution. See CLAUDE.md -> "Dataset for Detector
Comparison" for the dataset's provenance and why it is used.

Image dimensions are read via `PIL.Image.open()`, which parses only the
file header (no full pixel decode) for common formats — this keeps memory
flat even over the full 26,499-image COCO-Hand-Big pool.
"""

from __future__ import annotations

import argparse
import csv
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any

import pandas as pd
from PIL import Image

from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

DEFAULT_IMAGES_DIR = "data/external/coco_hand"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# COCO-Hand annotation files ship with no header row; xmin/xmax/ymin/ymax is
# the axis-aligned box used for the area/aspect-ratio stats below, x1..y4
# are the (possibly rotated) quadrilateral corners and are parsed but not
# used here.
ANNOTATION_COLUMNS = [
    "image_name",
    "xmin",
    "xmax",
    "ymin",
    "ymax",
    "x1",
    "y1",
    "x2",
    "y2",
    "x3",
    "y3",
    "x4",
    "y4",
]


@dataclass
class ImageStats:
    """Aggregated geometry/extension stats for a folder of images."""

    total_images: int
    extension_counts: dict[str, int]
    widths: list[int]
    heights: list[int]
    sizes: dict[str, tuple[int, int]]  # image filename -> (width, height)


@dataclass
class AnnotationStats:
    """Aggregated stats derived from a COCO-Hand annotation file."""

    hands_per_image: dict[str, int]
    bbox_areas_px: list[float]
    bbox_area_fractions: list[float]
    bbox_aspect_ratios: list[float]


def iter_image_files(images_dir: str | Path) -> list[Path]:
    """List every file under `images_dir` (recursive) with a known image extension."""
    return sorted(p for p in Path(images_dir).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def read_image_size(path: str | Path) -> tuple[int, int]:
    """Return (width, height) for one image without decoding pixel data."""
    with Image.open(path) as img:
        return img.size


def collect_image_stats(image_paths: list[Path]) -> ImageStats:
    """Compute extension counts and width/height distributions for `image_paths`."""
    extension_counts = Counter(p.suffix.lower() for p in image_paths)
    widths: list[int] = []
    heights: list[int] = []
    sizes: dict[str, tuple[int, int]] = {}
    for path in image_paths:
        try:
            width, height = read_image_size(path)
        except Exception:
            logger.warning("could not read image size, skipping: %s", path)
            continue
        widths.append(width)
        heights.append(height)
        sizes[path.name] = (width, height)
    return ImageStats(
        total_images=len(image_paths),
        extension_counts=dict(extension_counts),
        widths=widths,
        heights=heights,
        sizes=sizes,
    )


def load_annotations(annotations_file: str | Path) -> list[dict[str, Any]]:
    """Parse a headerless COCO-Hand annotation CSV into a list of column-name-keyed rows."""
    rows = []
    with Path(annotations_file).open("r", encoding="utf-8", newline="") as f:
        for raw_row in csv.reader(f):
            if not raw_row:
                continue
            rows.append(dict(zip(ANNOTATION_COLUMNS, raw_row)))
    return rows


def aggregate_hands_per_image(annotation_rows: list[dict[str, Any]]) -> dict[str, int]:
    """Count annotated hand instances per image name."""
    return dict(Counter(row["image_name"] for row in annotation_rows))


def hands_per_image_histogram(hands_per_image: dict[str, int]) -> dict[str, int]:
    """Bucket per-image hand counts into '1', '2', '3+'."""
    histogram = {"1": 0, "2": 0, "3+": 0}
    for count in hands_per_image.values():
        if count == 1:
            histogram["1"] += 1
        elif count == 2:
            histogram["2"] += 1
        elif count >= 3:
            histogram["3+"] += 1
    return histogram


def compute_bbox_geometry(row: dict[str, Any]) -> tuple[float, float, float]:
    """Return (width, height, area) for one annotation row's axis-aligned bbox."""
    width = float(row["xmax"]) - float(row["xmin"])
    height = float(row["ymax"]) - float(row["ymin"])
    return width, height, width * height


def compute_bbox_area_fraction(bbox_area_px: float, image_size: tuple[int, int] | None) -> float | None:
    """Return bbox area as a fraction of the full image area, or None if the image size is unknown/degenerate."""
    if image_size is None:
        return None
    width, height = image_size
    image_area = width * height
    if image_area <= 0:
        return None
    return bbox_area_px / image_area


def aggregate_annotation_stats(
    annotation_rows: list[dict[str, Any]], image_sizes: dict[str, tuple[int, int]]
) -> AnnotationStats:
    """Aggregate hands-per-image, bbox area (px + fraction), and bbox aspect ratio from raw annotation rows."""
    bbox_areas_px: list[float] = []
    bbox_area_fractions: list[float] = []
    bbox_aspect_ratios: list[float] = []

    for row in annotation_rows:
        width, height, area = compute_bbox_geometry(row)
        if width <= 0 or height <= 0:
            logger.warning("skipping degenerate bbox for %s: width=%s height=%s", row["image_name"], width, height)
            continue
        bbox_areas_px.append(area)
        bbox_aspect_ratios.append(width / height)
        fraction = compute_bbox_area_fraction(area, image_sizes.get(row["image_name"]))
        if fraction is not None:
            bbox_area_fractions.append(fraction)

    return AnnotationStats(
        hands_per_image=aggregate_hands_per_image(annotation_rows),
        bbox_areas_px=bbox_areas_px,
        bbox_area_fractions=bbox_area_fractions,
        bbox_aspect_ratios=bbox_aspect_ratios,
    )


def _distribution(values: list[float]) -> dict[str, float]:
    """min/max/mean/median for `values`, or NaN for every stat if `values` is empty."""
    if not values:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan"), "median": float("nan")}
    return {"min": min(values), "max": max(values), "mean": mean(values), "median": median(values)}


def build_summary_rows(image_stats: ImageStats, annotation_stats: AnnotationStats | None) -> list[dict[str, Any]]:
    """Flatten image (+ optional annotation) stats into long-format (metric, value) rows."""
    rows: list[dict[str, Any]] = [{"metric": "total_images", "value": image_stats.total_images}]
    for ext, count in sorted(image_stats.extension_counts.items()):
        rows.append({"metric": f"count_ext_{ext}", "value": count})

    for key, value in _distribution([float(w) for w in image_stats.widths]).items():
        rows.append({"metric": f"image_width_{key}", "value": value})
    for key, value in _distribution([float(h) for h in image_stats.heights]).items():
        rows.append({"metric": f"image_height_{key}", "value": value})

    if annotation_stats is not None:
        for bucket, count in hands_per_image_histogram(annotation_stats.hands_per_image).items():
            rows.append({"metric": f"hands_per_image_{bucket}", "value": count})
        for key, value in _distribution(annotation_stats.bbox_areas_px).items():
            rows.append({"metric": f"bbox_area_px_{key}", "value": value})
        for key, value in _distribution(annotation_stats.bbox_area_fractions).items():
            rows.append({"metric": f"bbox_area_fraction_{key}", "value": value})
        for key, value in _distribution(annotation_stats.bbox_aspect_ratios).items():
            rows.append({"metric": f"bbox_aspect_ratio_{key}", "value": value})

    return rows


def write_summary_csv(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    """Write summary `rows` (each a {"metric", "value"} dict) to `output_path`."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(output_path, index=False)


def main(config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
    parser = argparse.ArgumentParser(description="Dataset statistics for the COCO-Hand image pool.")
    parser.add_argument(
        "--images-dir", type=str, default=DEFAULT_IMAGES_DIR, help="Folder of images to summarize (recursive)."
    )
    parser.add_argument(
        "--annotations-file",
        type=str,
        default=None,
        help=(
            "Optional COCO-Hand annotation CSV (headerless: image_name,xmin,xmax,ymin,ymax,"
            "x1,y1,x2,y2,x3,y3,x4,y4). When given, adds hands-per-image, bbox area, and "
            "bbox aspect-ratio stats."
        ),
    )
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    tables_dir = config["paths"]["tables_dir"]

    image_paths = iter_image_files(args.images_dir)
    logger.info("found %d image(s) under %s", len(image_paths), args.images_dir)
    image_stats = collect_image_stats(image_paths)

    annotation_stats = None
    if args.annotations_file:
        annotation_rows = load_annotations(args.annotations_file)
        logger.info("loaded %d annotation row(s) from %s", len(annotation_rows), args.annotations_file)
        annotation_stats = aggregate_annotation_stats(annotation_rows, image_stats.sizes)

    rows = build_summary_rows(image_stats, annotation_stats)
    output_path = Path(tables_dir) / "coco_hand_dataset_stats.csv"
    write_summary_csv(rows, output_path)

    for row in rows:
        logger.info("%s: %s", row["metric"], row["value"])
    print(f"Wrote dataset stats to {output_path}")


if __name__ == "__main__":
    main()
