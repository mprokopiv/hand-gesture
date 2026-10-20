"""Unit tests for approach A classical models (hand_track.models.classical).

Synthetic data only: 8 persons x 4 gestures, Gaussian class clusters in a
6-D feature space, some frames without a detected hand and some flagged
excluded_dark. Grids are tiny to keep the suite fast.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hand_track.models import classical as cl
from hand_track.preprocessing.normalize import KEY_COLUMNS

CLASSES = ["fist", "open_palm", "one_finger", "two_fingers"]
OUTER = {"F1": ["P03", "P05"], "F2": ["P06", "P01"], "F3": ["P09", "P08"], "F4": ["P02", "P07"]}
FOLD_OF = {p: f for f, ps in OUTER.items() for p in ps}
FEATURES = [f"f{i}" for i in range(6)]
GRIDS = {
    "knn": {"n_neighbors": [3, 5], "weights": ["distance"]},
    "svm": {"C": [1], "kernel": ["rbf"], "gamma": ["scale"], "probability": [True]},
    "random_forest": {"n_estimators": [20], "max_depth": [None]},
}


def make_table(seed: int = 0, frames_per_class: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=3.0, size=(4, 6))
    rows = []
    for person in FOLD_OF:
        offset = rng.normal(scale=0.3, size=6)
        for c, gesture in enumerate(CLASSES):
            for i in range(frames_per_class):
                values = centers[c] + offset + rng.normal(size=6)
                found = i != 0  # first frame of every (person, gesture) has no detected hand
                row = {
                    "frame_id": f"{person}_S1_E1_R-near_{gesture}_f{i}",
                    "participant_id": person,
                    "outer_fold": FOLD_OF[person],
                    "gesture": gesture,
                    "hand": "right",
                    "lighting_level": "normal",
                    "background": "plain",
                    "distance_class": "near",
                    "found": found,
                    "excluded_dark": i == 1,  # one dark frame per (person, gesture)
                    "clip_id": f"E1_R-near_{gesture}_c{i // 5}",
                    "train_only": False,
                }
                row.update({f: (v if found else np.nan) for f, v in zip(FEATURES, values)})
                rows.append(row)
    return pd.DataFrame(rows)


def run(table: pd.DataFrame, feature_set: str = "N3", pca: str = "0.95", classifier: str = "knn", fold: str = "F1",
        fraction: float = 1.0):  # fmt: skip
    return cl.run_fold(table, FEATURES, feature_set, pca, classifier, GRIDS[classifier], fold, CLASSES, 3, 42, fraction)


def test_valid_combinations_apply_pca_only_after_a_scaler() -> None:
    combos = cl.valid_combinations(["N0", "N1", "N2", "N3", "GEOM"], ["none", 0.95])
    assert combos == [("N0", "none"), ("N1", "none"), ("N2", "none"), ("N3", "none"), ("N3", "0.95"),
                      ("GEOM", "none"), ("GEOM", "0.95")]  # fmt: skip
    steps = [name for name, _ in cl.build_pipeline("GEOM", "0.95", "svm", {"C": 1}, 42).steps]
    assert steps == ["scaler", "pca", "clf"]
    assert [n for n, _ in cl.build_pipeline("N1", "none", "knn", {}, 42).steps] == ["clf"]


def test_scaler_and_pca_fitted_on_training_persons_only() -> None:
    table = make_table()
    _, _, model_a = run(table)
    changed = table.copy()
    test_rows = changed["outer_fold"] == "F1"
    changed.loc[test_rows, FEATURES] = changed.loc[test_rows, FEATURES] * 100 + 50  # wildly different test data
    _, _, model_b = run(changed)
    assert model_a.named_steps["scaler"].mean_ == pytest.approx(model_b.named_steps["scaler"].mean_)
    assert model_a.named_steps["scaler"].scale_ == pytest.approx(model_b.named_steps["scaler"].scale_)
    assert model_a.named_steps["pca"].components_ == pytest.approx(model_b.named_steps["pca"].components_)


def test_no_person_leaks_and_dark_frames_never_used() -> None:
    table = make_table()
    for fold, persons in OUTER.items():
        data = cl.partition_fold(table, fold, 3, 42)
        assert set(data.test["participant_id"]) == set(persons)
        assert not set(data.train["participant_id"]) & set(persons)
        assert data.train["found"].all()
        assert not data.train["excluded_dark"].any() and not data.test["excluded_dark"].any()
        for inner_train, inner_val in data.inner:
            assert not set(inner_train) & set(inner_val)
            assert not (set(inner_train) | set(inner_val)) & set(persons)
    predictions, _, _ = run(table)
    dark_ids = set(table.loc[table["excluded_dark"], "frame_id"])
    assert not dark_ids & set(predictions["frame_id"])


def test_not_found_test_frames_are_kept_without_prediction() -> None:
    table = make_table()
    predictions, _, _ = run(table)
    expected = table[(table["outer_fold"] == "F1") & ~table["excluded_dark"]]
    assert len(predictions) == len(expected)
    missing = predictions[~predictions["has_prediction"]]
    assert set(missing["frame_id"]) == set(expected.loc[~expected["found"], "frame_id"])
    assert (missing["pred"] == "").all()
    assert missing[cl.proba_columns(CLASSES)].isna().all(axis=None)


@pytest.mark.parametrize("classifier", ["knn", "svm", "random_forest"])
def test_probabilities_sum_to_one_in_fixed_class_order(classifier: str) -> None:
    predictions, _, _ = run(make_table(), "N3", "none", classifier)
    has = predictions[predictions["has_prediction"]]
    proba = has[cl.proba_columns(CLASSES)].to_numpy()
    assert proba.sum(axis=1) == pytest.approx(1.0)
    assert cl.proba_columns(CLASSES) == ["p_fist", "p_open_palm", "p_one_finger", "p_two_fingers"]
    assert (has["pred"].to_numpy() == np.array(CLASSES)[proba.argmax(axis=1)]).all()
    assert (has["pred"] == has["gesture"]).mean() > 0.8  # well-separated clusters are learned


def test_deterministic_with_seed() -> None:
    a, params_a, _ = run(make_table(), "GEOM", "0.95", "random_forest")
    b, params_b, _ = run(make_table(), "GEOM", "0.95", "random_forest")
    pd.testing.assert_frame_equal(a, b)
    assert params_a["params"] == params_b["params"]


def test_train_fraction_is_stratified_subsample() -> None:
    table = make_table(frames_per_class=20)
    pool = table[table["found"] & ~table["excluded_dark"]]
    sub = cl.subsample_training(pool, 0.5, 42)
    counts = sub.groupby(["participant_id", "gesture"]).size()
    assert len(counts) == 32 and (counts == 9).all()  # round(0.5 * 18) per person x gesture
    pd.testing.assert_frame_equal(sub, cl.subsample_training(pool, 0.5, 42))
    tiny = cl.subsample_training(pool, 0.01, 42)
    assert (tiny.groupby(["participant_id", "gesture"]).size() == 1).all()  # never empties a stratum
    data = cl.partition_fold(table, "F1", 3, 42, 0.5)
    assert len(data.train) == 6 * 4 * 9


def test_macro_f1_all_not_above_detected() -> None:
    table = make_table()
    predictions, params, _ = run(table)
    metrics = cl.compute_metrics(predictions, pd.DataFrame([params]), CLASSES)
    fold_row = metrics[metrics["level"] == "fold"].iloc[0]
    assert fold_row["coverage"] < 1
    assert fold_row["macro_f1_all"] <= fold_row["macro_f1_detected"]
    assert set(metrics["level"]) == {"pooled", "fold", "person"}
    assert set(metrics.loc[metrics["level"] == "person", "participant_id"]) == {"P03", "P05"}
    assert fold_row["predict_ms_per_frame"] >= 0


def test_score_frames_counts_undetected_as_errors() -> None:
    frames = pd.DataFrame(
        {
            "gesture": ["fist", "fist", "open_palm", "open_palm"],
            "has_prediction": [True, False, True, True],
            "pred": ["fist", "", "open_palm", "open_palm"],
        }
    )
    scores = cl.score_frames(frames, CLASSES)
    assert scores["coverage"] == 0.75 and scores["accuracy_detected"] == 1.0
    assert scores["macro_f1_detected"] == pytest.approx(0.5)  # 2 of 4 classes present, both perfect
    assert scores["macro_f1_all"] == pytest.approx((2 / 3 + 1) / 4)  # fist recall 1/2 -> F1 2/3


def write_inputs(tmp_path: Path) -> Path:
    table = make_table()
    out = tmp_path / "processed"
    out.mkdir()
    keys = [c for c in KEY_COLUMNS]
    table[keys + FEATURES].to_csv(out / "coords_N2.csv", index=False)
    table[["frame_id", "participant_id", "outer_fold", "excluded_dark", "train_only"]].to_csv(
        tmp_path / "folds_outer.csv", index=False
    )
    table[["frame_id", "clip_id"]].to_csv(tmp_path / "frames_all.csv", index=False)
    layout = "\n".join(f"    {f}: [{', '.join(ps)}]" for f, ps in OUTER.items())
    config = tmp_path / "config.yaml"
    config.write_text(
        "gesture_classes: [fist, open_palm, one_finger, two_fingers]\n"
        f"own_data:\n  interim_dir: '{tmp_path.as_posix()}'\n"
        f"normalization:\n  output_dir: '{out.as_posix()}'\n"
        f"features:\n  output_csv: '{(out / 'features_geom.csv').as_posix()}'\n"
        f"folds:\n  outer:\n{layout}\n  inner_n_splits: 3\n  seed: 42\n"
        f"  outer_csv: '{(tmp_path / 'folds_outer.csv').as_posix()}'\n"
        "models:\n  classical:\n    feature_sets: [N3]\n    pca: [none]\n    classifiers:\n"
        "      knn: {n_neighbors: [3], weights: [distance]}\n"
        f"    predictions_csv: '{(tmp_path / 'pred' / 'p.csv').as_posix()}'\n"
        f"    metrics_table: '{(tmp_path / 'tables' / 'm.csv').as_posix()}'\n"
        f"    params_table: '{(tmp_path / 'tables' / 'params.csv').as_posix()}'\n",
        encoding="utf-8",
    )
    return config


def test_main_skips_existing_combinations_and_force_recomputes(tmp_path: Path) -> None:
    config = write_inputs(tmp_path)
    cl.main(argv=["--config", str(config), "--folds", "F1,F2"])
    params = pd.read_csv(tmp_path / "tables" / "params.csv")
    assert sorted(params["outer_fold"]) == ["F1", "F2"]
    predictions = pd.read_csv(tmp_path / "pred" / "p.csv", keep_default_na=False)
    assert list(predictions.columns) == cl.PREDICTION_COLUMNS + cl.proba_columns(CLASSES)

    cl.main(argv=["--config", str(config)])  # F1, F2 skipped; F3, F4 added
    params = pd.read_csv(tmp_path / "tables" / "params.csv")
    assert sorted(params["outer_fold"]) == ["F1", "F2", "F3", "F4"]
    metrics = pd.read_csv(tmp_path / "tables" / "m.csv", keep_default_na=False)
    pooled = metrics[metrics["level"] == "pooled"].iloc[0]
    assert pooled["n_test_frames"] == 8 * 4 * 9  # every non-dark frame of all persons, detected or not
    assert len(pd.read_csv(tmp_path / "pred" / "p.csv")) == 8 * 4 * 9

    mtime = (tmp_path / "pred" / "p.csv").stat().st_mtime_ns
    cl.main(argv=["--config", str(config)])  # all done: predictions untouched
    assert (tmp_path / "pred" / "p.csv").stat().st_mtime_ns == mtime
    cl.main(argv=["--config", str(config), "--folds", "F1", "--force"])
    assert len(pd.read_csv(tmp_path / "pred" / "p.csv")) == 8 * 4 * 9  # replaced, not duplicated

    cl.main(argv=["--config", str(config), "--folds", "F1", "--train-fraction", "0.5"])
    params = pd.read_csv(tmp_path / "tables" / "params.csv")
    assert sorted(params["train_fraction"].unique()) == [0.5, 1.0]
