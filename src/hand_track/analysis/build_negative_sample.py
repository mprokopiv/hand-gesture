"""Build the negative (no-hand) sample used for precision/F1 in Stage 2c Layer 1.

COCO-Hand-Big (the pipeline's main detector-comparison dataset, see
CLAUDE.md -> "Dataset for Detector Comparison") is positive-only: every
image is known to contain a hand, so it can only support recall/detection-
rate metrics on its own. This script draws a separate negative sample from
plain COCO images that do **not** appear in COCO-Hand-Big's annotation list
— a documented proxy for "likely no hand" (not a 100% guarantee, since
COCO-Hand-Big's own coverage is not exhaustive).

Steps:
1. Read the exclusion list — every `image_name` in the COCO-Hand-Big
   annotation file (`--annotations-file`).
2. Resolve the full pool of plain COCO images (`--coco-images-source`):
   either a local folder of already-extracted images, or an http(s) URL to
   a COCO images zip, downloaded and extracted once, then cached across
   runs (see `download_and_extract_coco_pool`). The official source for
   this pool is the COCO 2017 validation split:
   http://images.cocodataset.org/zips/val2017.zip
3. Exclude every pool image whose filename is in the exclusion list.
4. Deterministically sample `--sample-size` images from what remains
   (seeded by `--seed`, default `config.yaml -> split.random_seed`).
5. Copy the selected images into `--output-dir`
   (default `config.yaml -> paths.negative_data_dir`).
6. Print and write a small summary (excluded / available / selected
   counts) to `results/tables/negative_sample_summary.csv`.
"""

from __future__ import annotations

import argparse
import logging
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

from hand_track.analysis.dataset_stats import iter_image_files, load_annotations, write_summary_csv
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

# Official source for the plain-COCO image pool this script draws negatives
# from. Any other COCO images zip URL (or an already-extracted local
# folder) also works via --coco-images-source.
COCO_VAL2017_ZIP_URL = "http://images.cocodataset.org/zips/val2017.zip"

DownloadFn = Callable[[str, Path], None]


def load_exclusion_set(annotations_file: str | Path) -> set[str]:
    """Every `image_name` appearing in the COCO-Hand-Big annotation file, as a set."""
    return {row["image_name"] for row in load_annotations(annotations_file)}


def filter_excluded_images(candidate_paths: list[Path], exclusion_set: set[str]) -> list[Path]:
    """Candidate images whose filename is not in `exclusion_set`, order preserved."""
    return [p for p in candidate_paths if p.name not in exclusion_set]


def sample_negative_images(available_paths: list[Path], sample_size: int, seed: int) -> list[Path]:
    """Deterministically sample up to `sample_size` images from `available_paths`.

    Uses a seeded `random.Random` so the same (available_paths, sample_size,
    seed) always yields the same selection. `available_paths` should be in a
    stable order (e.g. sorted) for this to be reproducible across runs.
    """
    if sample_size >= len(available_paths):
        logger.warning(
            "sample_size (%d) >= available images (%d); using all available images",
            sample_size,
            len(available_paths),
        )
        return sorted(available_paths)
    return random.Random(seed).sample(available_paths, sample_size)


def copy_negative_images(selected_paths: list[Path], output_dir: str | Path) -> list[Path]:
    """Copy every path in `selected_paths` into `output_dir`, returning the destination paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for src in selected_paths:
        dst = output_dir / src.name
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def _urlretrieve(url: str, dest: Path) -> None:
    urllib.request.urlretrieve(url, str(dest))


def download_and_extract_coco_pool(
    cache_dir: str | Path,
    zip_url: str = COCO_VAL2017_ZIP_URL,
    download_fn: DownloadFn | None = None,
) -> Path:
    """Download and extract a COCO images zip into `cache_dir`, cached across runs.

    Skips the download if the zip is already present in `cache_dir`, and
    skips both download and extraction if the extracted `val2017/` folder
    already has content — so a second run against the same `cache_dir` does
    not re-download the archive. `download_fn(url, dest_path)` is injectable
    for tests; defaults to `urllib.request.urlretrieve`.
    """
    cache_dir = Path(cache_dir)
    images_dir = cache_dir / "val2017"
    if images_dir.is_dir() and any(images_dir.iterdir()):
        logger.info("using cached COCO image pool at %s", images_dir)
        return images_dir

    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / Path(zip_url).name
    if zip_path.exists():
        logger.info("using cached archive %s", zip_path)
    else:
        logger.info("downloading %s -> %s", zip_url, zip_path)
        (download_fn or _urlretrieve)(zip_url, zip_path)

    logger.info("extracting %s -> %s", zip_path, cache_dir)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(cache_dir)
    return images_dir


def resolve_coco_image_pool(coco_images_source: str, cache_dir: str | Path) -> Path:
    """Return a local directory of COCO images for `coco_images_source`.

    An http(s) URL is downloaded/extracted (and cached) via
    `download_and_extract_coco_pool`; anything else is treated as an
    already-extracted local folder and returned as-is.
    """
    if coco_images_source.startswith("http://") or coco_images_source.startswith("https://"):
        return download_and_extract_coco_pool(cache_dir, zip_url=coco_images_source)
    return Path(coco_images_source)


def build_summary_rows(num_excluded: int, num_available: int, num_selected: int) -> list[dict[str, Any]]:
    """Long-format (metric, value) summary rows for the negative-sample run."""
    return [
        {"metric": "num_excluded", "value": num_excluded},
        {"metric": "num_available_after_exclusion", "value": num_available},
        {"metric": "num_selected", "value": num_selected},
    ]


def main(config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
    parser = argparse.ArgumentParser(
        description="Build a negative (no-hand) sample from plain COCO images, excluding COCO-Hand-Big."
    )
    parser.add_argument(
        "--annotations-file",
        type=str,
        required=True,
        help=(
            "Path to COCO-Hand-Big_annotations.txt (headerless: image_name,xmin,xmax,ymin,ymax,"
            "x1,y1,x2,y2,x3,y3,x4,y4). Only image_name is used, to build the exclusion list."
        ),
    )
    parser.add_argument(
        "--coco-images-source",
        type=str,
        required=True,
        help=(
            "URL to a COCO images zip (e.g. "
            f"{COCO_VAL2017_ZIP_URL}) or a local path to an already-extracted COCO image pool."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Where to copy the selected negative images (default: config.yaml -> paths.negative_data_dir).",
    )
    parser.add_argument("--sample-size", type=int, default=400, help="Number of negative images to select.")
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed (default: config.yaml -> split.random_seed)."
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Where to cache a downloaded COCO zip/extraction (default: a folder next to --output-dir).",
    )
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = config["paths"]

    output_dir = Path(args.output_dir) if args.output_dir else Path(paths["negative_data_dir"])
    seed = args.seed if args.seed is not None else config["split"]["random_seed"]
    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir.parent / "coco_val2017_source"

    exclusion_set = load_exclusion_set(args.annotations_file)
    logger.info("loaded %d excluded image name(s) from %s", len(exclusion_set), args.annotations_file)

    image_pool_dir = resolve_coco_image_pool(args.coco_images_source, cache_dir)
    candidate_paths = iter_image_files(image_pool_dir)
    logger.info("found %d candidate image(s) under %s", len(candidate_paths), image_pool_dir)

    available_paths = filter_excluded_images(candidate_paths, exclusion_set)
    selected_paths = sample_negative_images(available_paths, args.sample_size, seed)
    copy_negative_images(selected_paths, output_dir)

    rows = build_summary_rows(
        num_excluded=len(exclusion_set),
        num_available=len(available_paths),
        num_selected=len(selected_paths),
    )
    output_path = Path(paths["tables_dir"]) / "negative_sample_summary.csv"
    write_summary_csv(rows, output_path)

    for row in rows:
        print(f"{row['metric']}: {row['value']}")
    print(f"Copied {len(selected_paths)} negative image(s) to {output_dir}")
    print(f"Wrote summary to {output_path}")


if __name__ == "__main__":
    main()
