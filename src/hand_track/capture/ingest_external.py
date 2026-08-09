"""Stage 1b — ingest hand images captured on external devices.

Copies (never moves) hand photos captured on other devices (other laptops'
webcams, phone photos already transferred to this machine via USB, cloud
drive, messaging app, etc.) into ``data/external/`` for later processing.

MediaPipe is never imported or used here — same rule as Stage 1a. This is a
pure file-ingestion step: format conversion (HEIC -> JPEG) and EXIF
orientation correction only. No gesture label is assigned.

Requirements handled here:
- Accepts ``.jpg``, ``.jpeg``, ``.png``, and ``.heic`` (common iPhone
  format). ``.heic`` is converted to ``.jpg`` — OpenCV/MediaPipe cannot read
  HEIC directly.
- Applies EXIF orientation correction (`PIL.ImageOps.exif_transpose`)
  *before* the image is (re-)saved, for every accepted format, not just
  HEIC — phone JPEGs commonly carry the same EXIF rotation metadata. This
  bakes the correct orientation into the pixels once, at ingestion time, so
  every downstream consumer (OpenCV, MediaPipe, neither of which honor EXIF
  orientation) sees an already-upright image.
- Namespaces output filenames with an ingestion batch id (timestamp by
  default) to avoid collisions between batches copied in from different
  devices/sessions.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import pillow_heif
from PIL import Image, ImageOps

from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

# Registers a HEIF/HEIC decoder plugin with PIL, so Image.open() transparently
# handles .heic files exactly like any other format.
pillow_heif.register_heif_opener()

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic"}
HEIC_EXTENSIONS = {".heic"}
BATCH_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"


def is_supported_image(path: Path) -> bool:
    """Return True if `path`'s extension is one Stage 1b accepts."""
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def iter_source_images(source_dir: str | Path) -> list[Path]:
    """List supported image files under `source_dir`, recursively, sorted."""
    source_dir = Path(source_dir)
    return sorted(p for p in source_dir.rglob("*") if p.is_file() and is_supported_image(p))


def make_batch_id(moment: datetime | None = None) -> str:
    """Build the default ingestion batch id: a timestamp string."""
    return (moment or datetime.now()).strftime(BATCH_TIMESTAMP_FORMAT)


def dest_filename(batch_id: str, source_path: Path) -> str:
    """Build the destination filename for one ingested image.

    HEIC sources are renamed to `.jpg` (the format they are converted to);
    every other supported extension is kept, lower-cased. The batch id is
    prefixed to avoid collisions between ingestion runs.
    """
    suffix = source_path.suffix.lower()
    suffix = ".jpg" if suffix in HEIC_EXTENSIONS else suffix
    return f"{batch_id}_{source_path.stem}{suffix}"


def correct_orientation(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation correction, baking rotation into the pixels."""
    corrected = ImageOps.exif_transpose(image)
    return corrected if corrected is not None else image


def ingest_file(source_path: Path, dest_dir: Path, batch_id: str) -> Path:
    """Copy, orientation-correct and (if needed) convert a single image.

    Returns the path the image was written to under `dest_dir`.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / dest_filename(batch_id, source_path)

    with Image.open(source_path) as image:
        corrected = correct_orientation(image)
        if corrected.mode not in ("RGB", "L"):
            corrected = corrected.convert("RGB")
        corrected.save(dest_path)

    return dest_path


def ingest_directory(
    source_dir: str | Path,
    dest_dir: str | Path,
    batch_id: str | None = None,
) -> list[Path]:
    """Ingest every supported image under `source_dir` into `dest_dir`.

    Unsupported files are skipped (and logged), not raised on, since a
    source folder dumped from a phone/laptop commonly also contains videos,
    thumbnails, or sidecar files.
    """
    dest_dir = Path(dest_dir)
    batch_id = batch_id or make_batch_id()

    written: list[Path] = []
    source_dir = Path(source_dir)
    for source_path in source_dir.rglob("*"):
        if not source_path.is_file():
            continue
        if not is_supported_image(source_path):
            logger.info("skipping unsupported file: %s", source_path)
            continue
        written.append(ingest_file(source_path, dest_dir, batch_id))

    logger.info("ingested %d image(s) from %s into %s", len(written), source_dir, dest_dir)
    return written


def main(config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
    parser = argparse.ArgumentParser(description="Stage 1b — ingest external hand images.")
    parser.add_argument("--source", type=str, required=True, help="Folder of external images to ingest")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument("--batch-id", type=str, default=None, help="Override the ingestion batch id")
    args = parser.parse_args()

    config = load_config(args.config)
    dest_dir = config["paths"]["external_data_dir"]

    ingest_directory(args.source, dest_dir, batch_id=args.batch_id)


if __name__ == "__main__":
    main()
