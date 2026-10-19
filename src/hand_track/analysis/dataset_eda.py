"""Extended EDA visualizations for the COCO-Hand-Big positive pool + negative sample.

`dataset_stats.py` already computes the numeric min/max/mean/median table
(`results/tables/coco_hand_dataset_stats.csv`); this module adds the visual
counterparts, plus a positive-vs-negative comparison, needed to actually
*see* the distributions (skew, clustering, outliers) that summary
statistics alone hide. See CLAUDE.md -> "Dataset for Detector Comparison"
for the dataset's provenance.

Produces six PNG figures under `--output-dir`:

1. `hands_per_image_histogram.png` — hands-per-image bar chart (1 / 2 / 3+).
2. `bbox_area_distribution.png` — bbox area in pixels (log-x scale, since
   the range spans roughly 4 px^2 to 35,670 px^2) and as a fraction of
   image area, side by side.
3. `bbox_aspect_ratio_histogram.png` — bbox width/height ratio distribution.
4. `hand_location_heatmap.png` — 2D density of bbox CENTER positions
   across the frame, showing whether hands cluster centrally, spread
   edge-to-edge, or skew toward a region.
5. `sample_grid_with_bboxes.png` — a deterministic (seeded) grid of
   images with every annotated bbox drawn on top.
6. `positive_vs_negative_comparison.png` — positive vs. negative sets
   compared on on-disk file size (KB). Chosen over a pixel-based proxy
   (brightness/contrast) specifically because it needs *no image
   decoding at all* (`Path.stat()` is a metadata read), so it is cheap to
   compute over the full ~30k-image corpus rather than a subsample, while
   still being a meaningful complexity/compression proxy: JPEG file size
   tracks scene detail and compressibility, and COCO-Hand's hand-centric
   photos vs. COCO's more varied negative scenes are a reasonable place
   to expect a visible difference.

Memory/throughput note: only two of the six figures ever touch decoded
pixel data — (5) the sample grid, which opens a handful of images (one at
a time, not the whole corpus) — and even (6) reads only file metadata, no
decode. Figures (1)-(4) work purely off the annotation file and the
already-computed image-size metadata from `dataset_stats.collect_image_stats`
(itself a header-only read, see that module's docstring). So nothing here
ever holds more than one decoded image in memory at a time, and no
subsampling trade-off was needed to keep the full corpus in scope.

Also writes `results/tables/dataset_eda_summary.csv` — one row per metric,
in addition to (not replacing) `coco_hand_dataset_stats.csv`.
"""

from __future__ import annotations

import argparse
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")  # headless: this module only ever writes PNGs, never shows a window

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from hand_track.analysis.dataset_stats import (
    AnnotationStats,
    _distribution,
    aggregate_annotation_stats,
    collect_image_stats,
    compute_bbox_geometry,
    hands_per_image_histogram,
    iter_image_files,
    load_annotations,
    write_summary_csv,
)
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid")

DEFAULT_POSITIVE_IMAGES_DIR = "data/external/coco_hand/COCO-Hand-Big"
DEFAULT_POSITIVE_ANNOTATIONS_FILE = "data/external/coco_hand/COCO-Hand-Big/COCO-Hand-Big_annotations.txt"
DEFAULT_NEGATIVE_IMAGES_DIR = "data/external/coco_negative"
DEFAULT_OUTPUT_DIR = "results/figures/dataset_eda"

# Fallback frame size for the location heatmap if no positive images could
# be read at all (dataset_stats.py confirmed the real corpus is uniformly
# 480x360; this is only ever used as a last resort).
DEFAULT_FRAME_WIDTH = 480
DEFAULT_FRAME_HEIGHT = 360


# --- pure aggregation/selection logic (unit-tested) -----------------------


def compute_bbox_center(row: dict[str, Any]) -> tuple[float, float]:
    """(center_x, center_y) in pixel space for one annotation row's axis-aligned bbox."""
    center_x = (float(row["xmin"]) + float(row["xmax"])) / 2
    center_y = (float(row["ymin"]) + float(row["ymax"])) / 2
    return center_x, center_y


def compute_bbox_centers(annotation_rows: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """(center_x, center_y) pixel coordinates for every annotated bbox; degenerate boxes are skipped."""
    centers = []
    for row in annotation_rows:
        width, height, _area = compute_bbox_geometry(row)
        if width <= 0 or height <= 0:
            continue
        centers.append(compute_bbox_center(row))
    return centers


def group_annotations_by_image(annotation_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group annotation rows by `image_name`, so every bbox belonging to one image can be drawn together."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in annotation_rows:
        grouped.setdefault(row["image_name"], []).append(row)
    return grouped


def sample_grid_image_names(image_names: list[str], count: int, seed: int) -> list[str]:
    """Deterministically sample `count` image names for the sample grid.

    Same seeded-random pattern used elsewhere in this pipeline
    (`detect_and_crop.apply_sample_limit`, `build_negative_sample.
    sample_negative_images`): the same (image_names, count, seed) always
    yields the same selection. If `count` is >= the number available, all
    image names are used (sorted) and a warning is logged.
    """
    sorted_names = sorted(image_names)
    if count >= len(sorted_names):
        logger.warning("count (%d) >= available images (%d); using all available images", count, len(sorted_names))
        return sorted_names
    return random.Random(seed).sample(sorted_names, count)


def compute_file_sizes_kb(image_paths: list[Path]) -> list[float]:
    """On-disk size in KB for each path — a pure metadata read (`Path.stat`), no image decode."""
    sizes = []
    for path in image_paths:
        try:
            sizes.append(path.stat().st_size / 1024)
        except OSError:
            logger.warning("could not stat file, skipping: %s", path)
    return sizes


def most_common_or_default(values: list[int], default: int) -> int:
    """Most frequent value in `values`, or `default` if `values` is empty."""
    if not values:
        return default
    return Counter(values).most_common(1)[0][0]


def build_positive_vs_negative_rows(
    positive_sizes_kb: list[float], negative_sizes_kb: list[float]
) -> list[dict[str, Any]]:
    """Long-format (metric, value) rows comparing positive/negative on-disk file-size (KB) distributions."""
    rows: list[dict[str, Any]] = []
    for key, value in _distribution(positive_sizes_kb).items():
        rows.append({"metric": f"positive_file_size_kb_{key}", "value": value})
    for key, value in _distribution(negative_sizes_kb).items():
        rows.append({"metric": f"negative_file_size_kb_{key}", "value": value})
    return rows


def build_eda_summary_rows(
    annotation_stats: AnnotationStats,
    bbox_centers: list[tuple[float, float]],
    positive_sizes_kb: list[float],
    negative_sizes_kb: list[float],
) -> list[dict[str, Any]]:
    """Long-format (metric, value) rows summarizing every figure in this module, for dataset_eda_summary.csv."""
    rows: list[dict[str, Any]] = []

    for bucket, count in hands_per_image_histogram(annotation_stats.hands_per_image).items():
        rows.append({"metric": f"hands_per_image_{bucket}", "value": count})
    for key, value in _distribution(annotation_stats.bbox_areas_px).items():
        rows.append({"metric": f"bbox_area_px_{key}", "value": value})
    for key, value in _distribution(annotation_stats.bbox_area_fractions).items():
        rows.append({"metric": f"bbox_area_fraction_{key}", "value": value})
    for key, value in _distribution(annotation_stats.bbox_aspect_ratios).items():
        rows.append({"metric": f"bbox_aspect_ratio_{key}", "value": value})

    center_xs = [c[0] for c in bbox_centers]
    center_ys = [c[1] for c in bbox_centers]
    for key, value in _distribution(center_xs).items():
        rows.append({"metric": f"bbox_center_x_{key}", "value": value})
    for key, value in _distribution(center_ys).items():
        rows.append({"metric": f"bbox_center_y_{key}", "value": value})

    rows.extend(build_positive_vs_negative_rows(positive_sizes_kb, negative_sizes_kb))
    return rows


# --- plotting (not unit-tested; exercised end-to-end via main()) ----------


def plot_hands_per_image_histogram(histogram: dict[str, int], output_path: str | Path) -> None:
    """Bar chart of hands-per-image counts (1 / 2 / 3+) for COCO-Hand-Big.

    UA: Розподіл кількості рук на одному зображенні (1, 2, 3+) у датасеті
    COCO-Hand-Big — ілюструє, що переважна більшість кадрів містить рівно
    одну анотовану руку.
    """
    categories = ["1", "2", "3+"]
    counts = [histogram.get(c, 0) for c in categories]
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=categories, y=counts, ax=ax, color="#4C72B0")
    ax.set_title("Hands per image (COCO-Hand-Big)")
    ax.set_xlabel("Hands per image")
    ax.set_ylabel("Number of images")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_bbox_area_distribution(
    bbox_areas_px: list[float], bbox_area_fractions: list[float], output_path: str | Path
) -> None:
    """Bbox area in pixels (log-x, heavily right-skewed) and as a fraction of image area, side by side.

    UA: Розподіл площі bounding box — у пікселях (логарифмічна шкала, бо
    діапазон дуже широкий) та як частка від площі всього зображення.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    sns.histplot(bbox_areas_px, bins=40, log_scale=(True, False), ax=axes[0], color="#4C72B0")
    axes[0].set_title("Bounding-box area (pixels, log scale)")
    axes[0].set_xlabel("Area (px^2)")
    axes[0].set_ylabel("Count")

    sns.histplot(bbox_area_fractions, bins=40, ax=axes[1], color="#55A868")
    axes[1].set_title("Bounding-box area (fraction of image area)")
    axes[1].set_xlabel("Area fraction")
    axes[1].set_ylabel("Count")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_bbox_aspect_ratio_histogram(bbox_aspect_ratios: list[float], output_path: str | Path) -> None:
    """Bbox width/height aspect-ratio distribution.

    UA: Розподіл співвідношення сторін (ширина/висота) bounding box.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(bbox_aspect_ratios, bins=40, ax=ax, color="#C44E52")
    ax.set_title("Bounding-box aspect ratio (width / height)")
    ax.set_xlabel("Aspect ratio")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_hand_location_heatmap(
    bbox_centers: list[tuple[float, float]], frame_width: int, frame_height: int, output_path: str | Path
) -> None:
    """2D density of bbox center positions within the frame.

    UA: Теплова карта розташування центрів bounding box у межах кадру —
    показує, чи руки зазвичай у центрі кадру, чи рівномірно по всій площі,
    чи тяжіють до країв.
    """
    xs = [c[0] for c in bbox_centers]
    ys = [c[1] for c in bbox_centers]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    _counts, _xedges, _yedges, image = ax.hist2d(
        xs, ys, bins=40, range=[[0, frame_width], [0, frame_height]], cmap="viridis"
    )
    ax.invert_yaxis()  # pixel-space y grows downward, matching image coordinates
    ax.set_title("Hand bbox center locations within the frame")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    fig.colorbar(image, ax=ax, label="Count")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def draw_bboxes_on_image(image_bgr: Any, rows: list[dict[str, Any]]) -> Any:
    """Draw every annotation row's axis-aligned bbox on a copy of `image_bgr` (OpenCV BGR array)."""
    annotated = image_bgr.copy()
    for row in rows:
        x0, y0 = int(float(row["xmin"])), int(float(row["ymin"]))
        x1, y1 = int(float(row["xmax"])), int(float(row["ymax"]))
        cv2.rectangle(annotated, (x0, y0), (x1, y1), (0, 255, 0), 2)
    return annotated


def render_sample_grid(
    images_dir: str | Path,
    grouped_annotations: dict[str, list[dict[str, Any]]],
    image_names: list[str],
    output_path: str | Path,
    grid_size: int = 4,
    thumb_size: int = 240,
) -> None:
    """Render a `grid_size` x `grid_size` grid of `image_names`, with each image's bboxes drawn on top.

    UA: Сітка випадково обраних зображень із намальованими анотованими
    bounding box поверх кожного — для візуальної перевірки якості й
    типовості анотацій.
    """
    images_dir = Path(images_dir)
    thumbnails = []
    for name in image_names:
        image_bgr = cv2.imread(str(images_dir / name))
        if image_bgr is None:
            logger.warning("could not read image for sample grid, skipping: %s", name)
            continue
        annotated = draw_bboxes_on_image(image_bgr, grouped_annotations.get(name, []))
        thumbnails.append(cv2.resize(annotated, (thumb_size, thumb_size)))

    while len(thumbnails) < grid_size * grid_size:
        thumbnails.append(np.zeros((thumb_size, thumb_size, 3), dtype=np.uint8))

    grid_rows = [np.hstack(thumbnails[i : i + grid_size]) for i in range(0, grid_size * grid_size, grid_size)]
    grid_bgr = np.vstack(grid_rows)
    grid_rgb = cv2.cvtColor(grid_bgr, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(grid_rgb)
    ax.axis("off")
    ax.set_title("Sample of COCO-Hand-Big images with annotated bboxes")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_positive_vs_negative_comparison(
    positive_sizes_kb: list[float], negative_sizes_kb: list[float], output_path: str | Path
) -> None:
    """Positive vs. negative sets compared on on-disk file size (KB) — see module docstring for why this metric.

    UA: Порівняння позитивного й негативного наборів за розміром файлу на
    диску (КБ) — proxy складності/деталізації сцени, який не потребує
    декодування зображення.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].hist(positive_sizes_kb, bins=40, alpha=0.6, label="Positive (COCO-Hand-Big)", color="#4C72B0")
    axes[0].hist(negative_sizes_kb, bins=40, alpha=0.6, label="Negative (COCO val2017 subset)", color="#DD8452")
    axes[0].set_title("File size distribution (KB)")
    axes[0].set_xlabel("File size (KB)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    axes[1].boxplot([positive_sizes_kb, negative_sizes_kb], labels=["Positive", "Negative"])
    axes[1].set_title("File size (KB): positive vs negative")
    axes[1].set_ylabel("File size (KB)")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main(config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
    parser = argparse.ArgumentParser(
        description="Extended EDA visualizations for the COCO-Hand-Big positive pool and the negative sample."
    )
    parser.add_argument(
        "--positive-images-dir", type=str, default=DEFAULT_POSITIVE_IMAGES_DIR, help="COCO-Hand-Big images folder."
    )
    parser.add_argument(
        "--positive-annotations-file",
        type=str,
        default=DEFAULT_POSITIVE_ANNOTATIONS_FILE,
        help="COCO-Hand-Big annotation file (headerless: image_name,xmin,xmax,ymin,ymax,x1,y1,x2,y2,x3,y3,x4,y4).",
    )
    parser.add_argument(
        "--negative-images-dir", type=str, default=DEFAULT_NEGATIVE_IMAGES_DIR, help="Negative sample images folder."
    )
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Where to write the PNG figures.")
    parser.add_argument(
        "--sample-grid-size", type=int, default=4, help="Grid side length for the sample bbox grid (default 4x4)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for the sample grid pick (default: config.yaml -> split.random_seed).",
    )
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = args.seed if args.seed is not None else config["split"]["random_seed"]
    tables_dir = config["paths"]["tables_dir"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("loading positive annotations from %s", args.positive_annotations_file)
    annotation_rows = load_annotations(args.positive_annotations_file)

    positive_paths = iter_image_files(args.positive_images_dir)
    logger.info("found %d positive image(s) under %s", len(positive_paths), args.positive_images_dir)
    positive_image_stats = collect_image_stats(positive_paths)
    annotation_stats = aggregate_annotation_stats(annotation_rows, positive_image_stats.sizes)

    negative_paths = iter_image_files(args.negative_images_dir)
    logger.info("found %d negative image(s) under %s", len(negative_paths), args.negative_images_dir)

    positive_sizes_kb = compute_file_sizes_kb(positive_paths)
    negative_sizes_kb = compute_file_sizes_kb(negative_paths)

    bbox_centers = compute_bbox_centers(annotation_rows)
    frame_width = most_common_or_default(positive_image_stats.widths, DEFAULT_FRAME_WIDTH)
    frame_height = most_common_or_default(positive_image_stats.heights, DEFAULT_FRAME_HEIGHT)

    hands_histogram = hands_per_image_histogram(annotation_stats.hands_per_image)
    plot_hands_per_image_histogram(hands_histogram, output_dir / "hands_per_image_histogram.png")
    plot_bbox_area_distribution(
        annotation_stats.bbox_areas_px, annotation_stats.bbox_area_fractions, output_dir / "bbox_area_distribution.png"
    )
    plot_bbox_aspect_ratio_histogram(
        annotation_stats.bbox_aspect_ratios, output_dir / "bbox_aspect_ratio_histogram.png"
    )
    plot_hand_location_heatmap(bbox_centers, frame_width, frame_height, output_dir / "hand_location_heatmap.png")

    grouped_annotations = group_annotations_by_image(annotation_rows)
    grid_image_names = sample_grid_image_names(list(grouped_annotations.keys()), args.sample_grid_size**2, seed)
    render_sample_grid(
        args.positive_images_dir,
        grouped_annotations,
        grid_image_names,
        output_dir / "sample_grid_with_bboxes.png",
        grid_size=args.sample_grid_size,
    )

    plot_positive_vs_negative_comparison(
        positive_sizes_kb, negative_sizes_kb, output_dir / "positive_vs_negative_comparison.png"
    )

    rows = build_eda_summary_rows(annotation_stats, bbox_centers, positive_sizes_kb, negative_sizes_kb)
    summary_path = Path(tables_dir) / "dataset_eda_summary.csv"
    write_summary_csv(rows, summary_path)

    for row in rows:
        logger.info("%s: %s", row["metric"], row["value"])
    print(f"Wrote EDA figures to {output_dir}")
    print(f"Wrote EDA summary to {summary_path}")


if __name__ == "__main__":
    main()
