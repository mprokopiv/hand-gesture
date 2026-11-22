"""Descriptive Pearson correlation of the 38 geometric features (Changelog C13; no model is changed).

Input: ``features_geom.csv`` (Stage 6) joined with the outer folds via
``classical.load_feature_table("GEOM", ...)``; own frames with a detected
hand that are not ``excluded_dark``.

- (a) one Pearson matrix per outer fold on the training persons of that fold
  (``make_folds.get_outer_split``);
- (b) one matrix on all frames together (illustration only).

Outputs (``analysis.feature_correlation``): the full matrix (b), the pairs
with ``|r_all| >= threshold`` together with the smallest and largest
per-fold r and ``stable_all_folds`` (|r| >= threshold with the same sign in
every fold), and a heat map with the features grouped as in
``build_feature_matrix.FEATURE_COLUMNS`` (flexion angles, tip-tip distances,
tip-wrist distances, extension ratios, spread angles), group boundaries
drawn as lines, range -1..1 on a diverging palette; ticks are the feature
numbers (the ``no`` column of the matrix table), captions come from
``analysis.feature_correlation.labels``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hand_track.evaluation import compare_ab as ca
from hand_track.features.build_feature_matrix import FEATURE_COLUMNS
from hand_track.models import classical as cl
from hand_track.preprocessing.make_folds import get_outer_split
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

PAIR_COLUMNS = ["feature_1", "feature_2", "r_all", "r_min_fold", "r_max_fold", "stable_all_folds"]


def load_features(config: dict[str, Any]) -> pd.DataFrame:
    """Non-dark own frames with a detected hand: keys, outer_fold and the 38 features."""
    folds = pd.read_csv(config["folds"]["outer_csv"], dtype=str, keep_default_na=False)
    folds["train_only"] = cl.to_bool(folds["train_only"])
    frames_all = pd.read_csv(Path(config["own_data"]["interim_dir"]) / "frames_all.csv", dtype=str)
    table, _cols = cl.load_feature_table("GEOM", Path(config["normalization"]["output_dir"]),
                                         Path(config["features"]["output_csv"]), folds, frames_all)  # fmt: skip
    table = table[table["found"] & ~table["excluded_dark"] & ~table["train_only"]]
    return table[["frame_id", "participant_id", "outer_fold", *FEATURE_COLUMNS]].reset_index(drop=True)


def pearson(frames: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix of the features in FEATURE_COLUMNS order."""
    return frames[FEATURE_COLUMNS].astype(float).corr(method="pearson")


def fold_matrices(frames: pd.DataFrame, outer_folds: list[str]) -> dict[str, pd.DataFrame]:
    """One matrix per outer fold, on the training persons of that fold only."""
    out = {}
    for fold in outer_folds:
        train, test = get_outer_split(frames, fold)
        assert not set(train["participant_id"]) & set(test["participant_id"]), f"{fold}: test person in train"
        out[fold] = pearson(train)
    return out


def correlated_pairs(r_all: pd.DataFrame, per_fold: dict[str, pd.DataFrame], threshold: float) -> pd.DataFrame:
    """Pairs (upper triangle) with |r_all| >= threshold, with the per-fold range and stability flag."""
    rows = []
    features = list(r_all.columns)
    for i, f1 in enumerate(features):
        for f2 in features[i + 1 :]:
            r = float(r_all.loc[f1, f2])
            if abs(r) < threshold:
                continue
            fold_r = np.array([float(m.loc[f1, f2]) for m in per_fold.values()])
            stable = bool(np.all(np.abs(fold_r) >= threshold) and np.all(np.sign(fold_r) == np.sign(r)))
            rows.append({"feature_1": f1, "feature_2": f2, "r_all": r, "r_min_fold": fold_r.min(),
                         "r_max_fold": fold_r.max(), "stable_all_folds": stable})  # fmt: skip
    pairs = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    return pairs.reindex(pairs["r_all"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def feature_groups(features: list[str], groups: list[dict[str, str]]) -> list[tuple[str, int, int]]:
    """(group name, first index, last index + 1) for the contiguous groups of the configured rules."""

    def matches(name: str, rule: dict[str, str]) -> bool:
        ok = name.startswith(rule["prefix"])
        if "suffix" in rule:
            ok &= name.endswith(rule["suffix"])
        if "suffix_not" in rule:
            ok &= not name.endswith(rule["suffix_not"])
        return ok

    spans = []
    start = 0
    for rule in groups:
        end = start
        while end < len(features) and matches(features[end], rule):
            end += 1
        if end == start:
            raise ValueError(f"feature group {rule['name']!r} is empty at position {start}")
        spans.append((rule["name"], start, end))
        start = end
    if start != len(features):
        raise ValueError(f"features after position {start} belong to no group: {features[start:start + 3]}")
    return spans


def heatmap(r_all: pd.DataFrame, labels: dict[str, Any], path: Path, dpi: int) -> dict[str, list[str]]:
    plt = ca.setup_matplotlib()
    n = len(r_all)
    spans = feature_groups(list(r_all.columns), labels["groups"])
    fig, ax = plt.subplots(figsize=(ca.FIGURE_WIDTH_IN, ca.FIGURE_WIDTH_IN * 0.92))
    image = ax.imshow(r_all.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    for _name, _start, end in spans[:-1]:
        ax.axhline(end - 0.5, color="black", linewidth=1.0)
        ax.axvline(end - 0.5, color="black", linewidth=1.0)
    numbers = [ca.format_number(i + 1) for i in range(n)]
    ax.set_xticks(range(n), numbers, fontsize=6)
    ax.set_yticks(range(n), numbers, fontsize=6)
    ax.tick_params(length=2)
    ax.set_xlabel(labels["axis"])
    for name, start, end in spans:  # group names along the top, wrapped to the group width
        ax.text((start + end - 1) / 2, -1.2, ca.wrap_label(name, max(12, 3 * (end - start))), ha="center",
                va="bottom", fontsize=7)  # fmt: skip
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02, ticks=np.linspace(-1, 1, 9))
    bar.ax.yaxis.set_major_formatter(ca.comma_formatter())
    bar.set_label(labels["colorbar"])
    return ca.save_figure(fig, path, dpi)


def run(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    cfg = config["analysis"]["feature_correlation"]
    frames = load_features(config)
    outer = [str(f) for f in config["folds"]["outer"]]
    r_all = pearson(frames)
    per_fold = fold_matrices(frames, outer)
    pairs = correlated_pairs(r_all, per_fold, float(cfg["threshold"]))
    matrix = r_all.copy()
    matrix.insert(0, "no", range(1, len(matrix) + 1))
    for key, table in (("matrix_table", matrix.rename_axis("feature").reset_index()), ("pairs_table", pairs)):
        Path(cfg[key]).parent.mkdir(parents=True, exist_ok=True)
        table.round(6).to_csv(cfg[key], index=False)
    heatmap(r_all, cfg["labels"], Path(cfg["figure"]), int(cfg["figure_dpi"]))
    logger.info("%d frames of %d persons; %d pair(s) with |r| >= %s, %d stable in every fold", len(frames),
                frames["participant_id"].nunique(), len(pairs), cfg["threshold"],
                int(pairs["stable_all_folds"].sum()))  # fmt: skip
    for row in pairs.itertuples(index=False):
        logger.info("  %-22s %-22s r=%+.3f folds [%+.3f, %+.3f]%s", row.feature_1, row.feature_2, row.r_all,
                    row.r_min_fold, row.r_max_fold, "" if row.stable_all_folds else "  (not stable)")  # fmt: skip
    return {"matrix": r_all, "pairs": pairs, "folds": per_fold}


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Descriptive Pearson correlation of the 38 geometric features.")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser(config_path).parse_args(argv)
    run(load_config(args.config))


if __name__ == "__main__":
    main()
