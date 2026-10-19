"""Fixed person-level folds for own data (outer test folds + inner validation splits).

The outer layout is fixed in ``config.yaml -> folds.outer`` (fold id ->
list of participant ids) and was chosen before any result was seen — see
``docs/analysis_protocol.md``. Every participant is the test set of exactly
one outer fold, and all frames of a person always share that fold, so no
person ever appears in both train and test of the same fold.

Inside an outer training set, ``inner_splits`` produces deterministic
(train_persons, val_persons) pairs with ``GroupKFold`` over participants
(persons are shuffled with ``folds.seed`` first, since ``GroupKFold`` itself
has no seed). The first pair is the fixed validation split for the CNN.

Optional public data: if ``folds.public_frames_csv`` exists, its rows with
``train_only=True`` are appended with ``outer_fold="train_only"`` and are
always train, never test; if the file is missing this is silently skipped.

Outputs: ``folds.outer_csv`` (frame_id, participant_id, outer_fold,
excluded_dark, train_only) and ``folds.summary_table`` — frame counts per
outer_fold x participant x lighting x background x distance x gesture,
excluding ``excluded_dark`` frames (counts only, no personal data).
Idempotent: skipped when both outputs are newer than every input (including
config.yaml, which holds the layout), unless ``--force``.
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

TRAIN_ONLY_FOLD = "train_only"
OUTER_COLUMNS = ["frame_id", "participant_id", "outer_fold", "excluded_dark", "train_only"]
SUMMARY_KEYS = ["outer_fold", "participant_id", "lighting_level", "background", "distance_class", "gesture"]


def person_to_fold(outer: dict[str, list[str]]) -> dict[str, str]:
    """Invert the fold layout; a person listed in two folds is an error."""
    mapping: dict[str, str] = {}
    for fold, persons in outer.items():
        for person in persons:
            assert person not in mapping, f"{person} is listed in both {mapping.get(person)} and {fold}"
            mapping[str(person)] = str(fold)
    return mapping


def assign_outer_folds(frames: pd.DataFrame, outer: dict[str, list[str]]) -> pd.Series:
    """outer_fold per frame; every participant in `frames` must be covered by the layout."""
    mapping = person_to_fold(outer)
    persons = set(frames["participant_id"].astype(str))
    uncovered = sorted(persons - set(mapping))
    if uncovered:
        raise ValueError(f"participant(s) not in config.yaml -> folds.outer: {', '.join(uncovered)}")
    unused = sorted(set(mapping) - persons)
    if unused:
        logger.warning("participant(s) in folds.outer without frames: %s", ", ".join(unused))
    return frames["participant_id"].astype(str).map(mapping)


def get_outer_split(df: pd.DataFrame, outer_fold: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train_df, test_df) for one outer fold; train_only rows are always train, never test."""
    train_only = df["train_only"].astype(bool) if "train_only" in df.columns else pd.Series(False, index=df.index)
    is_test = (df["outer_fold"] == outer_fold) & ~train_only
    return df[~is_test], df[is_test]


def inner_splits(train_persons: list[str], n_splits: int, seed: int) -> list[tuple[list[str], list[str]]]:
    """Deterministic person-level (train_persons, val_persons) pairs via GroupKFold.

    Persons are sorted and shuffled with `seed` (GroupKFold has no seed of
    its own), then each person is one group, so a person is never split
    between train and validation. The first pair is the fixed validation
    split used for the CNN.
    """
    persons = sorted({str(p) for p in train_persons})
    if n_splits < 2 or n_splits > len(persons):
        raise ValueError(f"n_splits={n_splits} needs 2 <= n_splits <= {len(persons)} persons")
    random.Random(seed).shuffle(persons)
    shuffled = np.array(persons)
    # GroupKFold orders groups by their label, so the group ids must encode the seeded
    # order; person names as labels would make the result independent of the seed.
    group_ids = np.arange(len(shuffled))
    splits = []
    for train_idx, val_idx in GroupKFold(n_splits=n_splits).split(shuffled, groups=group_ids):
        splits.append((sorted(shuffled[train_idx].tolist()), sorted(shuffled[val_idx].tolist())))
    return splits


def check_folds(folds: pd.DataFrame, frames: pd.DataFrame, outer: dict[str, list[str]]) -> None:
    """Assert the leakage and coverage invariants of the outer layout (own frames only)."""
    own = folds[~folds["train_only"]]
    per_person = own.groupby("participant_id")["outer_fold"].nunique()
    assert (per_person == 1).all(), f"frames of one person in several folds: {per_person[per_person > 1].to_dict()}"
    tested = {p: [f for f, ps in outer.items() if p in ps] for p in own["participant_id"].unique()}
    assert all(len(f) == 1 for f in tested.values()), f"each person must be in exactly one test fold: {tested}"

    labelled = own.merge(frames[["frame_id", "gesture", "hand"]], on="frame_id", how="left")
    all_gestures, all_hands = set(labelled["gesture"]), set(labelled["hand"])
    for fold in outer:
        train, test = get_outer_split(folds, fold)
        leak = set(train["participant_id"]) & set(test["participant_id"])
        assert not leak, f"{fold}: person(s) in both train and test: {sorted(leak)}"
        test_labels = labelled[labelled["outer_fold"] == fold]
        missing_g = all_gestures - set(test_labels["gesture"])
        missing_h = all_hands - set(test_labels["hand"])
        assert not missing_g, f"{fold}: test fold lacks gesture(s) {sorted(missing_g)}"
        assert not missing_h, f"{fold}: test fold lacks hand(s) {sorted(missing_h)}"


def build_folds(
    frames: pd.DataFrame, crops: pd.DataFrame, outer: dict[str, list[str]], public: pd.DataFrame | None = None
) -> pd.DataFrame:
    """folds_outer table: own frames with their outer fold, plus optional train-only public rows."""
    dark = crops.set_index("frame_id")["excluded_dark"].astype(str).str.lower().eq("true")
    folds = pd.DataFrame(
        {
            "frame_id": frames["frame_id"],
            "participant_id": frames["participant_id"].astype(str),
            "outer_fold": assign_outer_folds(frames, outer),
            "excluded_dark": frames["frame_id"].map(dark).eq(True),  # frames without a crop row count as not dark
            "train_only": False,
        }
    )
    if public is not None and not public.empty:
        train_only = public["train_only"].astype(str).str.lower().eq("true") if "train_only" in public else None
        if train_only is None or not train_only.all():
            n_bad = len(public) if train_only is None else int((~train_only).sum())
            logger.warning("%d public row(s) without train_only=True ignored (public data is never test)", n_bad)
        public = public[train_only] if train_only is not None else public.iloc[0:0]
        folds = pd.concat(
            [
                folds,
                pd.DataFrame(
                    {
                        "frame_id": public["frame_id"],
                        "participant_id": public.get("participant_id", ""),
                        "outer_fold": TRAIN_ONLY_FOLD,
                        "excluded_dark": False,
                        "train_only": True,
                    }
                ),
            ],
            ignore_index=True,
        )
    check_folds(folds, frames, outer)
    return folds[OUTER_COLUMNS]


def fold_summary(folds: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Frame counts per outer fold x person x condition x gesture, without excluded_dark frames."""
    own = folds[~folds["train_only"] & ~folds["excluded_dark"]]
    merged = own[["frame_id", "outer_fold"]].merge(frames, on="frame_id", how="left")
    return merged.groupby(SUMMARY_KEYS, sort=True).size().rename("n_frames").reset_index()


def outputs_are_fresh(inputs: list[Path], outputs: list[Path]) -> bool:
    if not all(p.is_file() for p in outputs):
        return False
    return min(p.stat().st_mtime for p in outputs) > max(p.stat().st_mtime for p in inputs if p.is_file())


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fixed person-level folds for own data.")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument("--force", action="store_true", help="Rebuild outputs even if they are up to date.")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser(config_path).parse_args(argv)
    config: dict[str, Any] = load_config(args.config)
    cfg = config["folds"]
    frames_csv = Path(config["own_data"]["interim_dir"]) / "frames_all.csv"
    crops_csv = Path(config["crop"]["output_dir"]) / "crops_all.csv"
    public_csv = Path(cfg["public_frames_csv"])
    outer_csv, summary_csv = Path(cfg["outer_csv"]), Path(cfg["summary_table"])

    missing = [p for p in (frames_csv, crops_csv) if not p.is_file()]
    if missing:
        logger.error("input table(s) missing: %s", ", ".join(map(str, missing)))
        return
    inputs = [frames_csv, crops_csv, Path(args.config), public_csv]
    if not args.force and outputs_are_fresh(inputs, [outer_csv, summary_csv]):
        logger.info("%s and %s are up to date; skipping (use --force to rebuild)", outer_csv, summary_csv)
        return

    frames = pd.read_csv(frames_csv, dtype=str, keep_default_na=False)
    crops = pd.read_csv(crops_csv, dtype=str, keep_default_na=False)
    public = pd.read_csv(public_csv, dtype=str, keep_default_na=False) if public_csv.is_file() else None
    if public is None:
        logger.info("no public frames table at %s; own data only", public_csv)

    folds = build_folds(frames, crops, cfg["outer"], public)
    outer_csv.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(outer_csv, index=False, encoding="utf-8")
    summary = fold_summary(folds, frames)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_csv, index=False, encoding="utf-8")

    for fold in cfg["outer"]:
        train, test = get_outer_split(folds, fold)
        train_persons = sorted(set(train.loc[~train["train_only"], "participant_id"]))
        inner = inner_splits(train_persons, cfg["inner_n_splits"], cfg["seed"])
        logger.info(
            "%s: test=%s (%d frames, %d dark) | train=%s (%d frames) | fixed CNN val=%s",
            fold,
            sorted(set(test["participant_id"])),
            len(test),
            int(test["excluded_dark"].sum()),
            train_persons,
            len(train),
            inner[0][1],
        )
    logger.info("wrote %s (%d rows) and %s (%d rows)", outer_csv, len(folds), summary_csv, len(summary))


if __name__ == "__main__":
    main()
