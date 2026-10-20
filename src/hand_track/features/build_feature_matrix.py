"""Stage 6 — 38 geometric hand features from N2-normalized landmarks (3D).

Input: ``<normalization.output_dir>/coords_<features.input_strategy>.csv``
(N2 from Stage 5: wrist at the origin, scaled by the wrist-to-palm
distance; columns x1..z20). Features per frame, with fingers
thumb (1-4), index (5-8), middle (9-12), ring (13-16), pinky (17-20):

- 14 flexion angles ``theta_<finger>_<joint>`` = arccos(q.r / |q||r|) at
  joint b with q = a - b, r = c - b (cosine clamped to [-1, 1]):
  index..pinky at mcp (0, MCP, PIP), pip (MCP, PIP, DIP), dip (PIP, DIP,
  TIP); thumb at mcp = 2 (1, 2, 3) and ip = 3 (2, 3, 4).
- 10 fingertip distances ``dist_<f1>_<f2>`` for every pair of tips
  (4, 8, 12, 16, 20).
- 5 tip-to-wrist distances ``dist_<finger>_wrist``.
- 5 extension ratios ``ext_<finger>`` = ||TIP - MCP|| / sum of the three
  phalanx lengths (thumb: ||p4 - p2|| / (||p3 - p2|| + ||p4 - p3||));
  1 for a straight finger.
- 4 spread angles ``spread_<f1>_<f2>`` between g_f = TIP - MCP of adjacent
  fingers (thumb MCP = 2): thumb-index, index-middle, middle-ring,
  ring-pinky.

Angles and ratios are invariant to translation, scale and rotation; the
distances are in units of the wrist-to-palm distance (N2), so they are
invariant to translation and scale. Frames with ``found=False`` (or no
valid N2 coordinates) keep their row with NaN features.

Outputs: ``features.output_csv`` (key columns + 38 features) and
``features.summary_table`` (feature, n_valid, n_nan, mean, std, min, max
over frames with found=True and excluded_dark=False; no personal data).
Idempotent: skipped when both outputs are newer than the input, unless
``--force``.
"""

from __future__ import annotations

import argparse
import logging
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from hand_track.detection.detect_and_crop import NUM_LANDMARKS
from hand_track.preprocessing.normalize import KEY_COLUMNS, coord_columns
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

WRIST = 0
# finger -> (MCP, PIP, DIP, TIP); for the thumb (CMC, MCP, IP, TIP).
FINGERS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
FINGER_NAMES = list(FINGERS)
TIPS = {name: joints[3] for name, joints in FINGERS.items()}


def angle_triplets() -> dict[str, tuple[int, int, int]]:
    """theta_<finger>_<joint> -> (a, b, c), the angle being measured at b."""
    triplets = {"theta_thumb_mcp": (1, 2, 3), "theta_thumb_ip": (2, 3, 4)}
    for name in FINGER_NAMES[1:]:
        mcp, pip, dip, tip = FINGERS[name]
        triplets[f"theta_{name}_mcp"] = (WRIST, mcp, pip)
        triplets[f"theta_{name}_pip"] = (mcp, pip, dip)
        triplets[f"theta_{name}_dip"] = (pip, dip, tip)
    return triplets


def direction_base(finger: str) -> int:
    """Base point of g_f = TIP - base: MCP, or landmark 2 for the thumb."""
    return 2 if finger == "thumb" else FINGERS[finger][0]


SPREAD_PAIRS = [("thumb", "index"), ("index", "middle"), ("middle", "ring"), ("ring", "pinky")]
FEATURE_COLUMNS = (
    list(angle_triplets())
    + [f"dist_{a}_{b}" for a, b in combinations(FINGER_NAMES, 2)]
    + [f"dist_{name}_wrist" for name in FINGER_NAMES]
    + [f"ext_{name}" for name in FINGER_NAMES]
    + [f"spread_{a}_{b}" for a, b in SPREAD_PAIRS]
)


def vector_angle(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Angle (rad) between row vectors q and r, cosine clamped to [-1, 1]; NaN for zero-length vectors."""
    denom = np.linalg.norm(q, axis=-1) * np.linalg.norm(r, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.einsum("...i,...i->...", q, r) / denom
    cos = np.where(denom > 0, cos, np.nan)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def joint_angle(points: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
    return vector_angle(points[:, a] - points[:, b], points[:, c] - points[:, b])


def _dist(points: np.ndarray, i: int, j: int) -> np.ndarray:
    return np.linalg.norm(points[:, i] - points[:, j], axis=-1)


def compute_features(points: np.ndarray) -> pd.DataFrame:
    """38 features for an (n, 21, 3) array of landmarks (any frame; NaN rows give NaN features)."""
    features: dict[str, np.ndarray] = {}
    for column, (a, b, c) in angle_triplets().items():
        features[column] = joint_angle(points, a, b, c)
    for f1, f2 in combinations(FINGER_NAMES, 2):
        features[f"dist_{f1}_{f2}"] = _dist(points, TIPS[f1], TIPS[f2])
    for name in FINGER_NAMES:
        features[f"dist_{name}_wrist"] = _dist(points, TIPS[name], WRIST)
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        if name == "thumb":  # chord / path over landmarks 2, 3, 4
            chord, path = _dist(points, tip, pip), _dist(points, dip, pip) + _dist(points, tip, dip)
        else:
            chord = _dist(points, tip, mcp)
            path = _dist(points, pip, mcp) + _dist(points, dip, pip) + _dist(points, tip, dip)
        with np.errstate(invalid="ignore", divide="ignore"):
            features[f"ext_{name}"] = np.where(path > 0, chord / path, np.nan)
    for f1, f2 in SPREAD_PAIRS:
        g1 = points[:, TIPS[f1]] - points[:, direction_base(f1)]
        g2 = points[:, TIPS[f2]] - points[:, direction_base(f2)]
        features[f"spread_{f1}_{f2}"] = vector_angle(g1, g2)
    return pd.DataFrame(features, columns=FEATURE_COLUMNS)


def points_from_n2(coords: pd.DataFrame) -> np.ndarray:
    """(n, 21, 3) from N2 columns x1..z20, re-inserting the wrist at the origin (NaN for rows without data)."""
    values = coords[coord_columns(include_wrist=False)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    rest = values.reshape(len(coords), NUM_LANDMARKS - 1, 3)
    wrist = np.zeros((len(coords), 1, 3))
    wrist[np.isnan(rest).any(axis=(1, 2))] = np.nan
    return np.concatenate([wrist, rest], axis=1)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Per-feature n_valid, n_nan, mean, std, min, max over found & not excluded_dark frames."""
    found = table["found"].astype(str).str.lower().eq("true")
    dark = table["excluded_dark"].astype(str).str.lower().eq("true")
    subset = table.loc[found & ~dark, FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "n_valid": subset.notna().sum().to_numpy(),
            "n_nan": subset.isna().sum().to_numpy(),
            "mean": subset.mean().to_numpy(),
            "std": subset.std().to_numpy(),
            "min": subset.min().to_numpy(),
            "max": subset.max().to_numpy(),
        }
    ).round(6)


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 6 — 38 geometric hand features from N2 coordinates.")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument("--force", action="store_true", help="Rebuild outputs even if they are up to date.")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser(config_path).parse_args(argv)
    config = load_config(args.config)
    cfg = config["features"]
    input_csv = Path(config["normalization"]["output_dir"]) / f"coords_{cfg['input_strategy']}.csv"
    output_csv, summary_csv = Path(cfg["output_csv"]), Path(cfg["summary_table"])

    if not input_csv.is_file():
        logger.error("input table missing: %s (run preprocessing.normalize first)", input_csv)
        return
    outputs = [output_csv, summary_csv]
    if (
        not args.force
        and all(p.is_file() for p in outputs)
        and min(p.stat().st_mtime for p in outputs) > input_csv.stat().st_mtime
    ):
        logger.info("%s and %s are up to date; skipping (use --force to rebuild)", output_csv, summary_csv)
        return

    coords = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    features = compute_features(points_from_n2(coords))
    table = pd.concat([coords[KEY_COLUMNS].reset_index(drop=True), features], axis=1)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False, encoding="utf-8")
    summary = summarize(table)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_csv, index=False, encoding="utf-8")
    n_valid = int(features.notna().all(axis=1).sum())
    logger.info("%d row(s), %d with all 38 features -> %s; summary -> %s", len(table), n_valid, output_csv, summary_csv)


if __name__ == "__main__":
    main()
