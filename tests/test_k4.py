"""Unit tests for K4 data efficiency (hand_track.models.k4).

Synthetic data only: persons x gestures x clips x 5 frames; no training of a
CNN, no real data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hand_track.models import k4
from hand_track.models.cnn_train import RUN_FILE_RE

CLASSES = ["fist", "open_palm", "one_finger", "two_fingers"]
OUTER = {"F1": ["P01"], "F2": ["P02"], "F3": ["P03"], "F4": ["P04"]}
FOLD_OF = {p: f for f, ps in OUTER.items() for p in ps}


def make_frames(clips_per_stratum: int = 8, frames_per_clip: int = 5) -> pd.DataFrame:
    rows = []
    for person, fold in FOLD_OF.items():
        for gesture in CLASSES:
            for c in range(clips_per_stratum):
                for f in range(frames_per_clip):
                    rows.append({"frame_id": f"{person}_{gesture}_c{c}_f{f}", "participant_id": person,
                                 "outer_fold": fold, "gesture": gesture,
                                 # clip ids repeat across persons, as in the real data
                                 "clip_id": f"E1_{gesture}_c{c}", "train_only": False, "found": f != 0})  # fmt: skip
    return pd.DataFrame(rows)


def clip_set(frames: pd.DataFrame) -> set[tuple[str, str]]:
    return set(zip(frames["participant_id"], frames["clip_id"]))


# --- subsample_clips ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(("fraction", "expected"), [(0.10, 1), (0.25, 2), (0.50, 4), (0.01, 1), (0.6, 5)])
def test_stratified_by_participant_and_gesture(fraction: float, expected: int) -> None:
    frames = make_frames(clips_per_stratum=8)
    sub = k4.subsample_clips(frames, fraction, seed=42)
    per_stratum = sub.drop_duplicates(["participant_id", "clip_id"]).groupby(["participant_id", "gesture"]).size()
    assert len(per_stratum) == len(FOLD_OF) * len(CLASSES)  # every participant x gesture stratum is kept
    assert set(per_stratum) == {expected}  # round_half_up(fraction * 8), at least one clip


def test_deterministic_for_a_seed() -> None:
    frames = make_frames()
    a = k4.subsample_clips(frames, 0.25, seed=42)
    b = k4.subsample_clips(frames.sample(frac=1, random_state=0), 0.25, seed=42)  # input order does not matter
    assert clip_set(a) == clip_set(b)
    assert clip_set(a) != clip_set(k4.subsample_clips(frames, 0.25, seed=43))


def test_clips_are_never_split() -> None:
    frames = make_frames()
    sub = k4.subsample_clips(frames, 0.25, seed=42)
    sizes = sub.groupby(["participant_id", "clip_id"]).size()
    assert (sizes == 5).all()  # every kept clip keeps all of its frames
    full = frames.groupby(["participant_id", "clip_id"]).size()
    assert (full.loc[sizes.index] == sizes).all()


def test_clip_key_includes_participant() -> None:
    frames = make_frames()
    sub = k4.subsample_clips(frames, 0.50, seed=42)
    # the same clip_id of different persons is chosen independently
    chosen = {p: set(sub.loc[sub["participant_id"] == p, "clip_id"]) for p in FOLD_OF}
    assert len({frozenset(c) for c in chosen.values()}) > 1


def test_fractions_are_nested() -> None:
    frames = make_frames()
    s10, s25, s50 = (clip_set(k4.subsample_clips(frames, f, seed=42)) for f in (0.10, 0.25, 0.50))
    assert s10 <= s25 <= s50 and len(s10) < len(s25) < len(s50)


def test_fraction_one_returns_everything() -> None:
    frames = make_frames()
    full = k4.subsample_clips(frames, 1.0, seed=42)
    pd.testing.assert_frame_equal(full, frames)


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5])
def test_invalid_fraction(fraction: float) -> None:
    with pytest.raises(ValueError):
        k4.subsample_clips(make_frames(), fraction, seed=42)


def test_mixed_gesture_clip_is_rejected() -> None:
    frames = make_frames()
    frames.loc[0, "gesture"] = "open_palm"  # first clip of P01/fist now has two gestures
    with pytest.raises(ValueError, match="more than one gesture"):
        k4.subsample_clips(frames, 0.5, seed=42)


@pytest.mark.parametrize("fold", list(OUTER))
@pytest.mark.parametrize("fraction", [0.10, 0.50, 1.0])
def test_training_subsample_has_no_test_persons(fold: str, fraction: float) -> None:
    table = make_frames()
    sub, test = k4.training_subsample(table, fold, fraction, seed=42)
    assert set(sub["participant_id"]) == set(FOLD_OF) - set(OUTER[fold])  # no person is dropped
    assert set(test["participant_id"]) == set(OUTER[fold])
    assert len(test) == int((table["outer_fold"] == fold).sum())  # the test persons stay complete
    if fraction == 1.0:
        assert len(sub) == int((table["outer_fold"] != fold).sum())


def test_train_only_rows_are_not_subsampled_into_own_training() -> None:
    table = make_frames()
    table.loc[table["participant_id"] == "P04", "train_only"] = True
    sub, _test = k4.training_subsample(table, "F1", 1.0, seed=42)
    assert "P04" not in set(sub["participant_id"])


# --- names, K4 rule, curve and figure ------------------------------------------------------------------------


def test_run_file_names_stay_out_of_the_main_runs() -> None:
    cfg = {"b_model": {"backbone": "mobilenet_v2", "regime": "finetune", "seeds": [42, 43, 44]},
           "b_predictions_dir": "cnn"}  # fmt: skip
    assert k4.b_seeds(cfg) == [42, 43, 44]
    assert k4.b_run_path(cfg, 0.10, "F3", 44).name == "mobilenet_v2_finetune_s44_frac010_F3.csv"
    path = k4.b_run_path(cfg, 0.25, "F1", 42)
    assert path.name == "mobilenet_v2_finetune_s42_frac025_F1.csv"
    assert [k4.fraction_tag(f) for f in (0.10, 0.25, 0.50, 1.0)] == ["frac010", "frac025", "frac050", "frac100"]
    assert not RUN_FILE_RE.match(path.name)  # compare_ab / cnn_train aggregation never pick K4 runs up
    match = k4.K4_FILE_RE.match(path.name)
    assert match["stem"] == "mobilenet_v2_finetune_s42" and match["pct"] == "025" and match["fold"] == "F1"


def test_k4_value_rule() -> None:
    fractions = [0.10, 0.25, 0.50]
    pooled = {0.10: 0.80, 0.25: 0.86, 0.50: 0.89, 1.0: 0.90}
    k, target, status = k4.k4_value(pooled, fractions, 0.95)
    assert (k, status) == (0.25, "ok") and target == pytest.approx(0.855)  # 0.86 >= 0.855, 0.80 is not
    assert k4.k4_value({**pooled, 0.10: 0.855}, fractions, 0.95)[0] == 0.10  # equality counts
    assert k4.k4_value({0.10: 0.1, 0.25: 0.1, 0.50: 0.1, 1.0: 0.9}, fractions, 0.95)[0] == 1.0
    assert k4.k4_value({0.10: 0.9, 1.0: 0.9}, fractions, 0.95)[2] == "incomplete"


def curve_preds(accuracy_by_fraction: dict[float, float]) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for fraction, acc in accuracy_by_fraction.items():
        for person, fold in FOLD_OF.items():
            for i in range(40):
                gesture = CLASSES[i % 4]
                right = rng.random() < acc
                has = i % 10 != 0
                rows.append({"model_id": "A_knn_GEOM_pcanone", "train_fraction": fraction, "outer_fold": fold,
                             "participant_id": person, "clip_id": f"c{i // 5}", "gesture": gesture,
                             "has_prediction": has,
                             "pred": (gesture if right else CLASSES[(i + 1) % 4]) if has else ""})  # fmt: skip
    return pd.DataFrame(rows)


def test_curve_and_summary() -> None:
    preds = curve_preds({0.10: 0.6, 0.25: 0.9, 0.50: 0.95, 1.0: 0.97})
    preds = preds[~((preds["train_fraction"] == 0.10) & (preds["outer_fold"] == "F4"))]  # 0.10 misses a fold
    sizes = pd.DataFrame([{"model_id": "A_knn_GEOM_pcanone", "train_fraction": f, "outer_fold": fold,
                           "n_train_frames": int(100 * f), "n_train_clips": int(20 * f)}
                          for f in (0.10, 0.25, 0.50, 1.0) for fold in OUTER])  # fmt: skip
    curve = k4.build_curve(preds, sizes, CLASSES, list(OUTER))
    assert list(curve.columns) == k4.CURVE_COLUMNS
    pooled = curve[curve["outer_fold"] == "all"]
    assert sorted(pooled["train_fraction"]) == [0.25, 0.50, 1.0]  # no pooled row without every fold
    fold_rows = curve[curve["outer_fold"] != "all"]
    assert (fold_rows["coverage"] < 1).all() and (fold_rows["macro_f1_all"] < fold_rows["macro_f1_detected"]).all()
    summary = k4.build_summary(curve, [0.10, 0.25, 0.50], 0.95, ["A_knn_GEOM_pcanone"])
    assert summary["status"].iloc[0] == "incomplete" and np.isnan(summary["K4"].iloc[0])
    # 0.10 clearly below 95 % of the full value; 0.25, 0.50 and 1.0 equal (every detected frame right)
    complete = k4.build_curve(curve_preds({0.10: 0.5, 0.25: 1.0, 0.50: 1.0, 1.0: 1.0}), sizes, CLASSES,
                              list(OUTER))  # fmt: skip
    row = k4.build_summary(complete, [0.10, 0.25, 0.50], 0.95, ["A_knn_GEOM_pcanone"]).iloc[0]
    assert row["status"] == "ok" and row["K4"] == 0.25
    assert row["target_macro_f1"] == pytest.approx(0.95 * row["macro_f1_full"])


def test_figure_is_written_with_ukrainian_labels(tmp_path: Path) -> None:
    labels = {"series": {"A_knn": "Підхід A, kNN"},
              "axis": {"train_fraction": "Частка навчальної вибірки, %",
                       "macro_f1_with_failures": "Макроусереднена F1-міра (відмову детектора враховано як помилку)"}}  # fmt: skip
    sizes = pd.DataFrame(columns=["model_id", "train_fraction", "outer_fold", "n_train_frames", "n_train_clips"])
    curve = k4.build_curve(curve_preds({0.10: 0.6, 0.25: 0.9, 0.50: 0.95, 1.0: 0.97}), sizes, CLASSES, list(OUTER))
    path = tmp_path / "k4.png"
    k4.k4_figure(curve, ["A_knn_GEOM_pcanone"], labels, "Мінімум і максимум", path, dpi=60)
    assert path.is_file() and path.stat().st_size > 0


# --- approach B over training seeds ------------------------------------------------------------------------------

B_ID = "B_mobilenet_v2_finetune"


def seed_preds(f1_by_seed_fraction: dict[tuple[str, float], float]) -> pd.DataFrame:
    """B predictions whose per-fold accuracy is set per (seed, fraction); every frame has a prediction."""
    rows = []
    for (seed, fraction), acc in f1_by_seed_fraction.items():
        for person, fold in FOLD_OF.items():
            for i in range(40):
                gesture = CLASSES[i % 4]
                right = i < round(acc * 40)
                rows.append({"model_id": B_ID, "seed": seed, "train_fraction": fraction, "outer_fold": fold,
                             "participant_id": person, "clip_id": f"c{i // 5}", "gesture": gesture,
                             "has_prediction": True, "pred": gesture if right else CLASSES[(i + 1) % 4]})  # fmt: skip
    return pd.DataFrame(rows)


def sizes_for(model: str) -> pd.DataFrame:
    return pd.DataFrame([{"model_id": model, "train_fraction": f, "outer_fold": fold, "n_train_frames": int(100 * f),
                          "n_train_clips": int(20 * f)} for f in (0.10, 0.25, 0.50, 1.0) for fold in OUTER])  # fmt: skip


def test_seed_mean_rows_average_the_seeds() -> None:
    accuracy = {("42", 0.10): 0.5, ("43", 0.10): 0.7, ("44", 0.10): 0.9, ("42", 1.0): 1.0, ("43", 1.0): 1.0,
                ("44", 1.0): 1.0}  # fmt: skip
    curve = k4.build_curve(seed_preds(accuracy), sizes_for(B_ID), CLASSES, list(OUTER), expected_seeds={B_ID: 3})
    assert list(curve.columns) == k4.CURVE_COLUMNS
    pooled = curve[(curve["outer_fold"] == "all") & (curve["train_fraction"] == 0.10)].set_index("seed")
    assert set(pooled.index) == {"42", "43", "44", "mean"}
    per_seed = pooled.loc[["42", "43", "44"], "macro_f1_all"]
    mean = pooled.loc["mean"]
    assert mean["macro_f1_all"] == pytest.approx(per_seed.mean())  # mean of the per-seed pooled macro-F1
    assert mean["macro_f1_all_min"] == pytest.approx(per_seed.min())
    assert mean["macro_f1_all_max"] == pytest.approx(per_seed.max())
    assert mean["n_seeds"] == 3 and (pooled.loc[["42", "43", "44"], "n_seeds"] == 1).all()
    assert pooled.loc[["42", "43", "44"], "macro_f1_all_min"].isna().all()  # range only on mean rows
    fold_means = curve[(curve["seed"] == "mean") & (curve["outer_fold"] != "all")]
    assert len(fold_means) == 2 * len(OUTER)  # fold-level means too (two fractions)


def test_missing_seed_gives_no_mean_and_incomplete_k4() -> None:
    accuracy = {("42", f): 1.0 for f in (0.10, 0.25, 0.50, 1.0)}
    accuracy.update({("43", f): 1.0 for f in (0.10, 0.25, 0.50, 1.0)})
    accuracy[("44", 1.0)] = 1.0  # seed 44 has only the main run so far
    curve = k4.build_curve(seed_preds(accuracy), sizes_for(B_ID), CLASSES, list(OUTER), expected_seeds={B_ID: 3})
    means = curve[(curve["seed"] == "mean") & (curve["outer_fold"] == "all")]
    assert sorted(means["train_fraction"]) == [1.0]
    row = k4.build_summary(curve, [0.10, 0.25, 0.50], 0.95, [B_ID]).iloc[0]
    assert row["status"] == "incomplete" and np.isnan(row["K4"])  # never from a subset of the seeds


def test_k4_of_b_uses_the_seed_mean() -> None:
    # 0.25: seeds 0.80 / 0.85 / 1.00 -> one seed alone passes, the mean does not; 0.50: every seed passes
    accuracy = {("42", 0.10): 0.5, ("43", 0.10): 0.5, ("44", 0.10): 0.5,
                ("42", 0.25): 0.8, ("43", 0.25): 0.85, ("44", 0.25): 1.0,
                ("42", 0.50): 1.0, ("43", 0.50): 1.0, ("44", 0.50): 1.0,
                ("42", 1.0): 1.0, ("43", 1.0): 1.0, ("44", 1.0): 1.0}  # fmt: skip
    curve = k4.build_curve(seed_preds(accuracy), sizes_for(B_ID), CLASSES, list(OUTER), expected_seeds={B_ID: 3})
    pooled = curve[(curve["outer_fold"] == "all") & (curve["train_fraction"] == 0.25)].set_index("seed")
    target = 0.95 * curve[(curve["outer_fold"] == "all") & (curve["train_fraction"] == 1.0)
                          & (curve["seed"] == "mean")]["macro_f1_all"].iloc[0]  # fmt: skip
    assert pooled.loc["44", "macro_f1_all"] >= target > pooled.loc["mean", "macro_f1_all"]
    row = k4.build_summary(curve, [0.10, 0.25, 0.50], 0.95, [B_ID]).iloc[0]
    assert row["status"] == "ok" and row["K4"] == 0.50 and row["n_seeds"] == 3
    assert row["macro_f1_frac025"] == pytest.approx(pooled.loc["mean", "macro_f1_all"])


def test_approach_a_rows_are_unchanged_by_seeds() -> None:
    preds = pd.concat([curve_preds({0.10: 0.6, 1.0: 0.97}).assign(seed=""),
                       seed_preds({("42", 1.0): 1.0, ("43", 1.0): 1.0, ("44", 1.0): 1.0})])  # fmt: skip
    sizes = pd.concat([sizes_for("A_knn_GEOM_pcanone"), sizes_for(B_ID)])
    curve = k4.build_curve(preds, sizes, CLASSES, list(OUTER), expected_seeds={B_ID: 3})
    a = curve[curve["model_id"] == "A_knn_GEOM_pcanone"]
    assert set(a["seed"]) == {""} and (a["n_seeds"] == 1).all()  # A: one run, no mean rows
    chosen = k4.summary_rows(curve)
    assert set(zip(chosen["model_id"], chosen["seed"])) == {("A_knn_GEOM_pcanone", ""), (B_ID, "mean")}


def test_seed_range_on_the_figure(tmp_path: Path) -> None:
    labels = {"series": {"B_mobilenet_v2_finetune": "Підхід B, MobileNetV2 (донавчання)"},
              "axis": {"train_fraction": "Частка навчальної вибірки, %",
                       "macro_f1_with_failures": "Макроусереднена F1-міра (відмову детектора враховано як помилку)"}}  # fmt: skip
    accuracy = {(s, f): a for s, a in (("42", 0.7), ("43", 0.8), ("44", 0.9)) for f in (0.10, 1.0)}
    curve = k4.build_curve(seed_preds(accuracy), sizes_for(B_ID), CLASSES, list(OUTER), expected_seeds={B_ID: 3})
    path = tmp_path / "k4.png"
    k4.k4_figure(curve, [B_ID], labels, "Мінімум і максимум за трьома реалізаціями навчання", path, dpi=60)
    assert path.is_file() and path.stat().st_size > 0
