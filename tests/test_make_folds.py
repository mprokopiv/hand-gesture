"""Unit tests for fixed person-level folds (hand_track.preprocessing.make_folds).

Synthetic frames only: 8 persons x 4 gestures x 2 hands x 2 lighting
levels, no real participant data.
"""

from pathlib import Path

import pandas as pd
import pytest

from hand_track.preprocessing import make_folds as mf
from tests._timing import age_files

OUTER = {"F1": ["P03", "P05"], "F2": ["P06", "P01"], "F3": ["P09", "P08"], "F4": ["P02", "P07"]}
PERSONS = [p for persons in OUTER.values() for p in persons]
GESTURES = ["fist", "open_palm", "one_finger", "two_fingers"]


def make_frames(persons: list[str] = PERSONS) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for person in persons:
        for gesture in GESTURES:
            for hand in ["right", "left"]:
                for lighting in ["normal", "low"]:
                    rows.append(
                        {
                            "frame_id": f"{person}_S1_{lighting}_{hand}_{gesture}_f1",
                            "participant_id": person,
                            "lighting_level": lighting,
                            "background": "plain",
                            "distance_class": "near",
                            "gesture": gesture,
                            "hand": hand,
                        }
                    )
    frames = pd.DataFrame(rows)
    # P03's low-light frames are dark, everyone else's are not.
    dark = (frames["participant_id"] == "P03") & (frames["lighting_level"] == "low")
    crops = pd.DataFrame({"frame_id": frames["frame_id"], "excluded_dark": dark.map({True: "True", False: "False"})})
    return frames, crops


def test_no_person_leaks_between_train_and_test() -> None:
    folds = mf.build_folds(*make_frames(), OUTER)
    assert set(folds.columns) == set(mf.OUTER_COLUMNS)
    tested = []
    for fold, persons in OUTER.items():
        train, test = mf.get_outer_split(folds, fold)
        assert set(test["participant_id"]) == set(persons)
        assert not set(train["participant_id"]) & set(test["participant_id"])
        assert len(train) + len(test) == len(folds)
        tested += sorted(set(test["participant_id"]))
    assert sorted(tested) == sorted(PERSONS)  # every person is tested exactly once
    assert (folds.groupby("participant_id")["outer_fold"].nunique() == 1).all()


def test_person_outside_config_is_an_error() -> None:
    frames, crops = make_frames(PERSONS + ["P10"])
    with pytest.raises(ValueError, match="P10"):
        mf.build_folds(frames, crops, OUTER)


def test_person_listed_in_two_folds_is_an_error() -> None:
    with pytest.raises(AssertionError, match="P05"):
        mf.build_folds(*make_frames(), {**OUTER, "F4": ["P02", "P07", "P05"]})


def test_test_fold_missing_a_gesture_is_an_error() -> None:
    frames, crops = make_frames()
    keep = ~((frames["participant_id"].isin(OUTER["F3"])) & (frames["gesture"] == "fist"))
    with pytest.raises(AssertionError, match="F3: test fold lacks gesture"):
        mf.build_folds(frames[keep], crops[keep], OUTER)


def test_inner_splits_are_deterministic_and_never_mix_persons() -> None:
    persons = ["P06", "P01", "P09", "P08", "P02", "P07"]
    first = mf.inner_splits(persons, 3, 42)
    assert first == mf.inner_splits(list(reversed(persons)), 3, 42)  # order of the input does not matter
    assert len(first) == 3
    val_union = []
    for train, val in first:
        assert not set(train) & set(val)
        assert sorted(train + val) == sorted(persons)
        assert len(val) == 2
        val_union += val
    assert sorted(val_union) == sorted(persons)  # each person validates exactly once


def test_inner_splits_seed_changes_the_layout_and_bad_n_splits_raises() -> None:
    persons = ["P06", "P01", "P09", "P08", "P02", "P07"]
    layouts = {tuple(tuple(v) for _, v in mf.inner_splits(persons, 3, seed)) for seed in range(10)}
    assert len(layouts) > 1
    with pytest.raises(ValueError):
        mf.inner_splits(persons, 7, 42)


def test_fold_summary_excludes_dark_frames() -> None:
    frames, crops = make_frames()
    folds = mf.build_folds(frames, crops, OUTER)
    summary = mf.fold_summary(folds, frames)
    assert list(summary.columns) == mf.SUMMARY_KEYS + ["n_frames"]
    p03 = summary[summary["participant_id"] == "P03"]
    assert set(p03["lighting_level"]) == {"normal"}  # all of P03's low-light frames were dark
    assert summary["n_frames"].sum() == len(frames) - 8


def test_train_only_public_rows_are_never_test() -> None:
    frames, crops = make_frames()
    public = pd.DataFrame(
        {"frame_id": ["pub_1", "pub_2", "pub_3"], "participant_id": ["X", "Y", "Z"], "train_only": ["True"] * 3}
    )
    folds = mf.build_folds(frames, crops, OUTER, public)
    assert (folds.loc[folds["train_only"], "outer_fold"] == mf.TRAIN_ONLY_FOLD).all()
    for fold in OUTER:
        train, test = mf.get_outer_split(folds, fold)
        assert not test["train_only"].any()
        assert {"pub_1", "pub_2", "pub_3"} <= set(train["frame_id"])


def test_main_is_idempotent_and_skips_missing_public(tmp_path: Path) -> None:
    frames, crops = make_frames()
    frames.to_csv(tmp_path / "frames_all.csv", index=False)
    crops.to_csv(tmp_path / "crops_all.csv", index=False)
    outer_csv, summary_csv = tmp_path / "processed" / "folds_outer.csv", tmp_path / "tables" / "fold_summary.csv"
    layout = "\n".join(f"    {fold}: [{', '.join(persons)}]" for fold, persons in OUTER.items())
    config = tmp_path / "config.yaml"
    config.write_text(
        f"own_data:\n  interim_dir: '{tmp_path.as_posix()}'\ncrop:\n  output_dir: '{tmp_path.as_posix()}'\n"
        f"folds:\n  outer:\n{layout}\n  inner_n_splits: 3\n  seed: 42\n"
        f"  outer_csv: '{outer_csv.as_posix()}'\n  summary_table: '{summary_csv.as_posix()}'\n"
        f"  public_frames_csv: '{(tmp_path / 'missing_public.csv').as_posix()}'\n",
        encoding="utf-8",
    )
    # inputs compared by mtime: frames_all, crops_all and config.yaml (the public table is missing on purpose)
    age_files(tmp_path / "frames_all.csv", tmp_path / "crops_all.csv", config)
    mf.main(argv=["--config", str(config)])
    assert pd.read_csv(outer_csv).shape[0] == len(frames)
    mtimes = [outer_csv.stat().st_mtime_ns, summary_csv.stat().st_mtime_ns]
    mf.main(argv=["--config", str(config)])  # up to date -> skipped
    assert [outer_csv.stat().st_mtime_ns, summary_csv.stat().st_mtime_ns] == mtimes
    age_files(outer_csv, summary_csv)  # so a rewrite under --force is guaranteed to change the mtime
    mtimes = [outer_csv.stat().st_mtime_ns, summary_csv.stat().st_mtime_ns]
    mf.main(argv=["--config", str(config), "--force"])
    assert outer_csv.stat().st_mtime_ns != mtimes[0]
