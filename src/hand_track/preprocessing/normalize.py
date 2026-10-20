"""Stage 5 — coordinate normalization N0-N2 for own-data MediaPipe landmarks.

Input: ``landmarks_on_crops.output_csv`` (x0..z20 normalized to the crop,
plus crop_w, crop_h, found, excluded_dark), joined on ``frame_id`` with
``folds.outer_csv`` (outer_fold) and ``frames_all.csv`` (gesture, hand,
lighting_level, background, distance_class).

Schemes (``config.yaml -> normalization.strategies``):

- **N0**: the raw coordinates as in the input file (63 columns x0..z20).
- Pixel coordinates ``u_k = (x_k * crop_w, y_k * crop_h, z_k * crop_w)``:
  the crop is square and MediaPipe's z is on the scale of x.
- **N1**: ``u_k - u_0``, i.e. shifted to the wrist (landmark
  ``normalization.wrist_landmark``).
- **N2**: N1 divided by ``d = ||u_9 - u_0||`` (3D norm, landmark 9 =
  ``normalization.palm_reference_landmark``); NaN when d is 0 or NaN.

N1 and N2 drop the wrist columns (identically 0), leaving 60 columns
x1..z20. Rotation is not normalized. N3 (z-standardization) is deliberately
absent: its parameters must come from the training persons of a fold only,
so it is fitted at model-training time.

Every input row is kept: frames with ``found=False`` keep their row with
NaN coordinates, and ``excluded_dark`` frames keep their flag (they are
excluded later, per docs/analysis_protocol.md). Outputs:
``<normalization.output_dir>/coords_<scheme>.csv``. Idempotent: skipped
when every output is newer than every input, unless ``--force``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hand_track.detection.detect_and_crop import NUM_LANDMARKS
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

KEY_COLUMNS = [
    "frame_id",
    "participant_id",
    "outer_fold",
    "gesture",
    "hand",
    "lighting_level",
    "background",
    "distance_class",
    "found",
    "excluded_dark",
]
FRAME_META_COLUMNS = ["gesture", "hand", "lighting_level", "background", "distance_class"]
SCHEMES = ("N0", "N1", "N2")


def coord_columns(include_wrist: bool = True, wrist: int = 0) -> list[str]:
    """x0,y0,z0,...,x20,y20,z20 (optionally without the wrist landmark's three columns)."""
    return [f"{axis}{i}" for i in range(NUM_LANDMARKS) if include_wrist or i != wrist for axis in ("x", "y", "z")]


def landmarks_array(df: pd.DataFrame) -> np.ndarray:
    """(n, 21, 3) float array from x0..z20 columns; missing values become NaN."""
    values = df[coord_columns()].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return values.reshape(len(df), NUM_LANDMARKS, 3)


def to_pixels(xyz: np.ndarray, crop_w: np.ndarray, crop_h: np.ndarray) -> np.ndarray:
    """u_k = (x * crop_w, y * crop_h, z * crop_w); z uses the x scale, as in MediaPipe."""
    crop_w = np.asarray(crop_w, dtype=float).reshape(-1, 1)
    crop_h = np.asarray(crop_h, dtype=float).reshape(-1, 1)
    u = np.empty_like(xyz, dtype=float)
    u[..., 0] = xyz[..., 0] * crop_w
    u[..., 1] = xyz[..., 1] * crop_h
    u[..., 2] = xyz[..., 2] * crop_w
    return u


def normalize_n1(u: np.ndarray, wrist: int = 0) -> np.ndarray:
    """Shift every landmark so the wrist is at the origin."""
    return u - u[:, wrist : wrist + 1, :]


def normalize_n2(u: np.ndarray, wrist: int = 0, palm: int = 9) -> np.ndarray:
    """N1 divided by the 3D wrist-to-palm distance d; rows with d == 0 or NaN become all-NaN."""
    shifted = normalize_n1(u, wrist)
    d = np.linalg.norm(shifted[:, palm, :], axis=1)
    valid = np.isfinite(d) & (d > 0)
    out = np.full_like(shifted, np.nan)
    out[valid] = shifted[valid] / d[valid, None, None]
    return out


def array_to_frame(arr: np.ndarray, include_wrist: bool, wrist: int = 0) -> pd.DataFrame:
    keep = [i for i in range(NUM_LANDMARKS) if include_wrist or i != wrist]
    return pd.DataFrame(arr[:, keep, :].reshape(len(arr), -1), columns=coord_columns(include_wrist, wrist))


def normalize_all(landmarks: pd.DataFrame, wrist: int = 0, palm: int = 9) -> dict[str, pd.DataFrame]:
    """{scheme: coordinate table} for N0, N1, N2, row-aligned with `landmarks`."""
    xyz = landmarks_array(landmarks)
    found = landmarks["found"].astype(str).str.lower().eq("true").to_numpy()
    xyz[~found] = np.nan  # a frame without a detected hand never carries coordinates
    crop_w = pd.to_numeric(landmarks["crop_w"], errors="coerce").to_numpy()
    crop_h = pd.to_numeric(landmarks["crop_h"], errors="coerce").to_numpy()
    u = to_pixels(xyz, crop_w, crop_h)
    return {
        "N0": array_to_frame(xyz, include_wrist=True),
        "N1": array_to_frame(normalize_n1(u, wrist), include_wrist=False, wrist=wrist),
        "N2": array_to_frame(normalize_n2(u, wrist, palm), include_wrist=False, wrist=wrist),
    }


def build_keys(landmarks: pd.DataFrame, folds: pd.DataFrame, frames_all: pd.DataFrame) -> pd.DataFrame:
    """Key columns for every landmark row (left joins on frame_id, so no row is ever lost)."""
    keys = landmarks[["frame_id", "participant_id", "found", "excluded_dark"]].copy()
    keys = keys.merge(folds[["frame_id", "outer_fold"]], on="frame_id", how="left")
    keys = keys.merge(frames_all[["frame_id", *FRAME_META_COLUMNS]], on="frame_id", how="left")
    if len(keys) != len(landmarks):
        raise ValueError("frame_id is not unique in folds_outer.csv or frames_all.csv")
    for flag in ("found", "excluded_dark"):
        keys[flag] = keys[flag].astype(str).str.lower().eq("true")
    missing_fold = keys["outer_fold"].isna().sum()
    if missing_fold:
        logger.warning("%d frame(s) without outer_fold in folds_outer.csv", missing_fold)
    return keys[KEY_COLUMNS]


def outputs_are_fresh(inputs: list[Path], outputs: list[Path]) -> bool:
    if not all(p.is_file() for p in outputs):
        return False
    return min(p.stat().st_mtime for p in outputs) > max(p.stat().st_mtime for p in inputs)


def input_paths(config: dict[str, Any]) -> tuple[Path, Path, Path]:
    return (
        Path(config["landmarks_on_crops"]["output_csv"]),
        Path(config["folds"]["outer_csv"]),
        Path(config["own_data"]["interim_dir"]) / "frames_all.csv",
    )


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 5 — N0/N1/N2 normalization of own-data landmarks.")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument("--force", action="store_true", help="Rebuild outputs even if they are up to date.")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser(config_path).parse_args(argv)
    config = load_config(args.config)
    cfg = config["normalization"]
    schemes = [s for s in cfg["strategies"] if s in SCHEMES]
    unknown = sorted(set(cfg["strategies"]) - set(SCHEMES))
    if unknown:
        raise ValueError(f"unknown normalization strategies {unknown}; this stage implements {list(SCHEMES)}")

    inputs = list(input_paths(config))
    output_dir = Path(cfg["output_dir"])
    outputs = [output_dir / f"coords_{scheme}.csv" for scheme in schemes]
    missing = [p for p in inputs if not p.is_file()]
    if missing:
        logger.error("input table(s) missing: %s", ", ".join(map(str, missing)))
        return
    if not args.force and outputs_are_fresh(inputs, outputs):
        logger.info("coords_*.csv in %s are up to date; skipping (use --force to rebuild)", output_dir)
        return

    landmarks_csv, folds_csv, frames_csv = inputs
    landmarks = pd.read_csv(landmarks_csv, dtype=str, keep_default_na=False)
    folds = pd.read_csv(folds_csv, dtype=str, keep_default_na=False)
    frames_all = pd.read_csv(frames_csv, dtype=str, keep_default_na=False)

    keys = build_keys(landmarks, folds, frames_all)
    tables = normalize_all(landmarks, cfg["wrist_landmark"], cfg["palm_reference_landmark"])
    output_dir.mkdir(parents=True, exist_ok=True)
    for scheme, path in zip(schemes, outputs):
        table = pd.concat([keys, tables[scheme]], axis=1)
        table.to_csv(path, index=False, encoding="utf-8")
        n_valid = int(tables[scheme].notna().all(axis=1).sum())
        logger.info("%s: %d row(s), %d with coordinates -> %s", scheme, len(table), n_valid, path)


if __name__ == "__main__":
    main()
