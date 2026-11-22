"""Approach A — classical classifiers (kNN, SVM, Random Forest) with person-level cross-validation.

Implements the classical part of ``docs/analysis_protocol.md``:

- **Feature sets**: N0, N1, N2 (coordinates as in ``coords_<N>.csv``); N3 =
  N2 + StandardScaler; GEOM = ``features_geom.csv`` + StandardScaler. PCA
  (``pca = 0.95``, explained-variance fraction) is only applied after a
  scaler, i.e. to N3 and GEOM; N0-N2 run with ``pca = none`` only.
- **Leakage control**: scaler, PCA and classifier form one sklearn
  ``Pipeline`` that is only ever fitted on training frames of training
  persons — never on validation or test frames.
- **Outer loop**: for every outer fold (``make_folds.get_outer_split``) the
  test persons are that fold's persons and the training persons the other
  six. ``excluded_dark`` frames are removed from train, validation and
  test. Training and validation use ``found=True`` frames only.
- **Inner loop**: hyperparameters are chosen with ``make_folds.inner_splits``
  (3 person-level splits) by mean validation macro-F1; the best setting is
  refitted on all training persons and evaluated on the test persons.
- **Test frames without a detected hand stay in the predictions** with
  ``has_prediction=False`` and no prediction/probabilities: they are errors
  of approach A, counted in ``macro_f1_all``.

The class order is fixed by ``config.yaml -> gesture_classes``
([fist, open_palm, one_finger, two_fingers]); labels are encoded as their
index in that order, so probability columns and the argmax tie-break (lowest
index wins) follow it. The predicted class is the argmax of
``predict_proba``.

``--train-fraction`` (default 1.0) subsamples the training pool stratified by
person x gesture with ``folds.seed`` (needed for criterion K4).

Outputs: ``models.classical.predictions_csv`` (ignored by git),
``models.classical.metrics_table`` (fold, pooled and per-person rows) and
``models.classical.params_table`` (selected hyperparameters, inner macro-F1
and the measured predict time). Idempotent: (feature_set, pca, classifier,
outer_fold, train_fraction) combinations already present are skipped;
``--force`` recomputes them. Metrics are rebuilt from the stored predictions
on every run.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from hand_track.preprocessing.make_folds import get_outer_split, inner_splits
from hand_track.preprocessing.normalize import KEY_COLUMNS
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

# feature_set -> (source table, scaled?)
FEATURE_SETS = {
    "N0": ("N0", False),
    "N1": ("N1", False),
    "N2": ("N2", False),
    "N3": ("N2", True),
    "GEOM": ("GEOM", True),
}
CLASSIFIERS = {"knn": KNeighborsClassifier, "svm": SVC, "random_forest": RandomForestClassifier}
NO_PCA = "none"
COMBO_KEYS = ["feature_set", "pca", "classifier", "outer_fold", "train_fraction"]
PREDICTION_COLUMNS = [
    "frame_id",
    "participant_id",
    "outer_fold",
    "clip_id",
    "gesture",
    "feature_set",
    "pca",
    "classifier",
    "train_fraction",
    "has_prediction",
    "pred",
]
METRIC_COLUMNS = [
    "feature_set",
    "pca",
    "classifier",
    "train_fraction",
    "level",
    "outer_fold",
    "participant_id",
    "n_test_frames",
    "n_with_prediction",
    "coverage",
    "macro_f1_detected",
    "macro_f1_all",
    "accuracy_detected",
    "predict_ms_per_frame",
]
PARAM_COLUMNS = [*COMBO_KEYS, "params", "inner_macro_f1", "n_train_frames", "predict_ms_per_frame"]


def proba_columns(classes: list[str]) -> list[str]:
    return [f"p_{c}" for c in classes]


def to_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().eq("true")


def pca_label(pca: Any) -> str:
    return NO_PCA if pca in (None, NO_PCA, "None") else str(float(pca))


def valid_combinations(feature_sets: list[str], pcas: list[Any]) -> list[tuple[str, str]]:
    """(feature_set, pca) pairs allowed by the protocol: PCA only after a scaler (N3, GEOM)."""
    combos = []
    for feature_set in feature_sets:
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"unknown feature set {feature_set!r}; expected one of {list(FEATURE_SETS)}")
        for pca in dict.fromkeys(pca_label(p) for p in pcas):
            if pca != NO_PCA and not FEATURE_SETS[feature_set][1]:
                logger.info("skipping %s with pca=%s: PCA is only applied after a scaler", feature_set, pca)
                continue
            combos.append((feature_set, pca))
    return combos


def build_pipeline(feature_set: str, pca: str, classifier: str, params: dict[str, Any], seed: int) -> Pipeline:
    """[StandardScaler] -> [PCA] -> classifier, fitted as one unit so nothing sees non-training data."""
    steps: list[tuple[str, Any]] = []
    if FEATURE_SETS[feature_set][1]:
        steps.append(("scaler", StandardScaler()))
    if pca != NO_PCA:
        steps.append(("pca", PCA(n_components=float(pca), svd_solver="full", random_state=seed)))
    estimator_cls = CLASSIFIERS[classifier]
    kwargs = dict(params)
    if classifier in ("svm", "random_forest"):
        kwargs["random_state"] = seed
    if classifier == "random_forest":
        kwargs.setdefault("n_jobs", -1)
    steps.append(("clf", estimator_cls(**kwargs)))
    return Pipeline(steps)


# --- data -------------------------------------------------------------------


def load_feature_table(
    feature_set: str, normalization_dir: Path, features_csv: Path, folds: pd.DataFrame, frames_all: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    """Key columns (+ clip_id, authoritative outer_fold/train_only) and the feature matrix of one feature set."""
    source = FEATURE_SETS[feature_set][0]
    path = features_csv if source == "GEOM" else normalization_dir / f"coords_{source}.csv"
    table = pd.read_csv(path, keep_default_na=True)
    feature_cols = [c for c in table.columns if c not in KEY_COLUMNS]
    table = table.drop(columns=["outer_fold"]).merge(
        folds[["frame_id", "outer_fold", "train_only"]], on="frame_id", how="left", validate="one_to_one"
    )
    table = table.merge(frames_all[["frame_id", "clip_id"]], on="frame_id", how="left", validate="one_to_one")
    for flag in ("found", "excluded_dark", "train_only"):
        table[flag] = to_bool(table[flag])
    return table, feature_cols


def subsample_training(train: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Stratified (participant x gesture) subsample of the training pool; at least one frame per stratum."""
    if fraction >= 1.0:
        return train
    if not 0 < fraction < 1:
        raise ValueError(f"train fraction must be in (0, 1], got {fraction}")
    parts = []
    for _key, group in train.groupby(["participant_id", "gesture"], sort=True):
        n = max(1, int(round(fraction * len(group))))
        parts.append(group.sample(n=n, random_state=seed))
    return pd.concat(parts).sort_index()


@dataclass
class FoldData:
    train: pd.DataFrame  # found, not dark, (sub)sampled training frames of training persons
    test: pd.DataFrame  # all non-dark frames of the test persons (found or not)
    inner: list[tuple[list[str], list[str]]]  # (train_persons, val_persons)


def partition_fold(
    table: pd.DataFrame, outer_fold: str, n_splits: int, seed: int, train_fraction: float = 1.0
) -> FoldData:
    """Train/test frames and inner person splits for one outer fold, with every leakage check asserted."""
    table = table[~table["excluded_dark"]]
    train, test = get_outer_split(table, outer_fold)
    train = subsample_training(train[train["found"]], train_fraction, seed)
    train_persons = sorted(set(train.loc[~train["train_only"], "participant_id"]))
    test_persons = set(test["participant_id"])
    assert not set(train_persons) & test_persons, f"{outer_fold}: person in train and test"
    inner = inner_splits(train_persons, n_splits, seed)
    for inner_train, inner_val in inner:
        assert not set(inner_train) & set(inner_val), f"{outer_fold}: person in inner train and validation"
        assert not (set(inner_train) | set(inner_val)) & test_persons, f"{outer_fold}: test person in inner split"
    return FoldData(train=train, test=test, inner=inner)


# --- fitting ----------------------------------------------------------------


def encode(gestures: pd.Series, classes: list[str]) -> np.ndarray:
    index = {c: i for i, c in enumerate(classes)}
    unknown = sorted(set(gestures) - set(index))
    if unknown:
        raise ValueError(f"gesture(s) {unknown} not in gesture_classes {classes}")
    return gestures.map(index).to_numpy()


def full_proba(model: Pipeline, x: np.ndarray, n_classes: int) -> np.ndarray:
    """predict_proba with one column per class in the fixed order (absent training classes get 0)."""
    proba = np.zeros((len(x), n_classes))
    proba[:, model.classes_] = model.predict_proba(x)
    return proba


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    return float(f1_score(y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0))


def select_params(
    fold: FoldData,
    feature_cols: list[str],
    feature_set: str,
    pca: str,
    classifier: str,
    grid: dict[str, list[Any]],
    classes: list[str],
    seed: int,
) -> tuple[dict[str, Any], float]:
    """Best grid point by mean validation macro-F1 over the inner person splits (first one wins ties)."""
    best_params, best_score = None, -1.0
    train = fold.train
    for params in ParameterGrid(grid):
        scores = []
        for inner_train, inner_val in fold.inner:
            tr = train[train["participant_id"].isin(inner_train) | train["train_only"]]
            va = train[train["participant_id"].isin(inner_val) & ~train["train_only"]]
            model = build_pipeline(feature_set, pca, classifier, params, seed)
            model.fit(tr[feature_cols].to_numpy(), encode(tr["gesture"], classes))
            pred = full_proba(model, va[feature_cols].to_numpy(), len(classes)).argmax(axis=1)
            scores.append(macro_f1(encode(va["gesture"], classes), pred, len(classes)))
        score = float(np.mean(scores))
        if score > best_score:
            best_params, best_score = params, score
    return dict(best_params), best_score


def predict_test_frames(
    model: Pipeline,
    test: pd.DataFrame,
    feature_cols: list[str],
    classes: list[str],
    feature_set: str,
    pca: str,
    classifier: str,
    train_fraction: float,
) -> tuple[pd.DataFrame, float]:
    """Predictions (PREDICTION_COLUMNS + probabilities) for every test frame and the predict time per frame.

    Frames without a detected hand stay in the output with has_prediction=False and no pred/probabilities.
    """
    test = test[~test["train_only"]]
    has = test["found"].to_numpy()
    proba = np.full((len(test), len(classes)), np.nan)
    start = time.perf_counter()
    if has.any():
        proba[has] = full_proba(model, test.loc[has, feature_cols].to_numpy(), len(classes))
    elapsed_ms = (time.perf_counter() - start) * 1000
    ms_per_frame = elapsed_ms / has.sum() if has.any() else np.nan

    predictions = test[["frame_id", "participant_id", "outer_fold", "clip_id", "gesture"]].copy()
    predictions["feature_set"], predictions["pca"], predictions["classifier"] = feature_set, pca, classifier
    predictions["train_fraction"] = float(train_fraction)
    predictions["has_prediction"] = has
    predictions["pred"] = np.where(has, np.array(classes)[np.nan_to_num(proba).argmax(axis=1)], "")
    predictions[proba_columns(classes)] = proba
    return predictions.reset_index(drop=True), ms_per_frame


def run_fold(
    table: pd.DataFrame,
    feature_cols: list[str],
    feature_set: str,
    pca: str,
    classifier: str,
    grid: dict[str, list[Any]],
    outer_fold: str,
    classes: list[str],
    n_splits: int,
    seed: int,
    train_fraction: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, Any], Pipeline]:
    """Tune on inner splits, refit on all training persons, predict the test persons of one outer fold."""
    fold = partition_fold(table, outer_fold, n_splits, seed, train_fraction)
    if fold.train[feature_cols].isna().any(axis=None):
        raise ValueError(f"{feature_set}/{outer_fold}: NaN features in found training frames")
    params, inner_score = select_params(fold, feature_cols, feature_set, pca, classifier, grid, classes, seed)
    model = build_pipeline(feature_set, pca, classifier, params, seed)
    model.fit(fold.train[feature_cols].to_numpy(), encode(fold.train["gesture"], classes))

    predictions, ms_per_frame = predict_test_frames(
        model, fold.test, feature_cols, classes, feature_set, pca, classifier, train_fraction
    )
    params_row = {
        "feature_set": feature_set,
        "pca": pca,
        "classifier": classifier,
        "outer_fold": outer_fold,
        "train_fraction": float(train_fraction),
        "params": json.dumps(params, sort_keys=True),
        "inner_macro_f1": round(inner_score, 6),
        "n_train_frames": len(fold.train),
        "predict_ms_per_frame": ms_per_frame,
    }
    return predictions, params_row, model


# --- metrics ----------------------------------------------------------------


def score_frames(frames: pd.DataFrame, classes: list[str]) -> dict[str, Any]:
    """Coverage and macro-F1 / accuracy; an undetected frame is the extra prediction "none"."""
    has = to_bool(frames["has_prediction"])
    y_true = frames["gesture"].to_numpy()
    y_all = np.where(has, frames["pred"].astype(str), "none")
    detected_true, detected_pred = y_true[has.to_numpy()], y_all[has.to_numpy()]
    n, k = len(frames), int(has.sum())

    def f1(t: np.ndarray, p: np.ndarray) -> float:
        return float(f1_score(t, p, labels=classes, average="macro", zero_division=0)) if len(t) else np.nan

    return {
        "n_test_frames": n,
        "n_with_prediction": k,
        "coverage": k / n if n else np.nan,
        "macro_f1_detected": f1(detected_true, detected_pred),
        "macro_f1_all": f1(y_true, y_all),
        "accuracy_detected": float(accuracy_score(detected_true, detected_pred)) if k else np.nan,
    }


def compute_metrics(predictions: pd.DataFrame, params: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Fold-, pooled- and person-level metric rows for every (feature_set, pca, classifier, train_fraction)."""
    rows = []
    timing = params.set_index(COMBO_KEYS)["predict_ms_per_frame"]
    model_keys = ["feature_set", "pca", "classifier", "train_fraction"]
    for key, group in predictions.groupby(model_keys, sort=True):
        base = dict(zip(model_keys, key))
        total_ms = total_frames = 0.0
        for fold, frames in group.groupby("outer_fold", sort=True):
            ms = float(timing.get((*key[:3], fold, key[3]), np.nan))
            scores = score_frames(frames, classes)
            rows.append({**base, "level": "fold", "outer_fold": fold, "participant_id": "", **scores,
                         "predict_ms_per_frame": ms})  # fmt: skip
            if np.isfinite(ms):
                total_ms += ms * scores["n_with_prediction"]
                total_frames += scores["n_with_prediction"]
            for person, person_frames in frames.groupby("participant_id", sort=True):
                rows.append({**base, "level": "person", "outer_fold": fold, "participant_id": person,
                             **score_frames(person_frames, classes), "predict_ms_per_frame": ms})  # fmt: skip
        pooled_ms = total_ms / total_frames if total_frames else np.nan
        rows.append({**base, "level": "pooled", "outer_fold": "all", "participant_id": "",
                     **score_frames(group, classes), "predict_ms_per_frame": pooled_ms})  # fmt: skip
    metrics = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    level_order = {"pooled": 0, "fold": 1, "person": 2}
    metrics = metrics.sort_values(
        [*model_keys, "level", "outer_fold", "participant_id"],
        key=lambda s: s.map(level_order) if s.name == "level" else s,
    )
    return metrics.round(6).reset_index(drop=True)


# --- orchestration ------------------------------------------------------------


def read_existing(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path, keep_default_na=False, na_values=[""]) if path.is_file() else None


def drop_combos(df: pd.DataFrame | None, combos: set[tuple[Any, ...]]) -> pd.DataFrame | None:
    if df is None or df.empty or not combos:
        return df
    keys = list(zip(*(df[c] for c in COMBO_KEYS)))
    return df[[tuple(_norm_key(k)) not in combos for k in keys]]


def _norm_key(key: tuple[Any, ...]) -> tuple[Any, ...]:
    feature_set, pca, classifier, fold, fraction = key
    return str(feature_set), pca_label(pca), str(classifier), str(fold), float(fraction)


def parse_csv_list(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Approach A — kNN / SVM / RF with person-level CV.")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument("--feature-sets", type=str, default=None, help="Comma list, e.g. N2,GEOM (default: all)")
    parser.add_argument("--classifiers", type=str, default=None, help="Comma list of knn,svm,random_forest")
    parser.add_argument("--pca", type=str, default=None, help="Comma list of none,0.95 (default: config)")
    parser.add_argument("--folds", type=str, default=None, help="Comma list of outer folds, e.g. F1,F2")
    parser.add_argument("--train-fraction", type=float, default=1.0, help="Stratified training subsample (K4)")
    parser.add_argument("--force", action="store_true", help="Recompute combinations that already exist.")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser(config_path).parse_args(argv)
    config = load_config(args.config)
    cfg, folds_cfg = config["models"]["classical"], config["folds"]
    classes = list(config["gesture_classes"])
    seed, n_splits = int(folds_cfg["seed"]), int(folds_cfg["inner_n_splits"])

    feature_sets = parse_csv_list(args.feature_sets) or list(cfg["feature_sets"])
    classifiers = parse_csv_list(args.classifiers) or list(cfg["classifiers"])
    pcas = parse_csv_list(args.pca) or list(cfg["pca"])
    outer_folds = parse_csv_list(args.folds) or list(folds_cfg["outer"])
    unknown = sorted(set(classifiers) - set(cfg["classifiers"]))
    if unknown:
        raise ValueError(f"unknown classifier(s) {unknown}; configured: {list(cfg['classifiers'])}")

    predictions_csv, metrics_csv, params_csv = (
        Path(cfg["predictions_csv"]),
        Path(cfg["metrics_table"]),
        Path(cfg["params_table"]),
    )
    folds = pd.read_csv(folds_cfg["outer_csv"], dtype=str, keep_default_na=False)
    folds["train_only"] = to_bool(folds["train_only"])
    frames_all = pd.read_csv(Path(config["own_data"]["interim_dir"]) / "frames_all.csv", dtype=str)
    normalization_dir, features_csv = (
        Path(config["normalization"]["output_dir"]),
        Path(config["features"]["output_csv"]),
    )

    old_predictions, old_params = read_existing(predictions_csv), read_existing(params_csv)
    done = set() if old_params is None else {_norm_key(k) for k in zip(*(old_params[c] for c in COMBO_KEYS))}
    fraction = float(args.train_fraction)
    combos = [
        (fs, pca, clf, fold)
        for fs, pca in valid_combinations(feature_sets, pcas)
        for clf in classifiers
        for fold in outer_folds
    ]
    todo = [c for c in combos if args.force or (*c, fraction) not in done]
    logger.info(
        "%d combination(s) requested, %d to run, %d already done", len(combos), len(todo), len(combos) - len(todo)
    )

    new_predictions, new_params, tables = [], [], {}
    for i, (feature_set, pca, classifier, fold) in enumerate(todo, start=1):
        if feature_set not in tables:
            tables[feature_set] = load_feature_table(feature_set, normalization_dir, features_csv, folds, frames_all)
        table, feature_cols = tables[feature_set]
        start = time.perf_counter()
        predictions, params_row, _model = run_fold(
            table, feature_cols, feature_set, pca, classifier, cfg["classifiers"][classifier], fold, classes,
            n_splits, seed, fraction,
        )  # fmt: skip
        new_predictions.append(predictions)
        new_params.append(params_row)
        logger.info(
            "[%d/%d] %s pca=%s %s %s: inner macro-F1=%.3f, params=%s (%.1fs)",
            i, len(todo), feature_set, pca, classifier, fold, params_row["inner_macro_f1"], params_row["params"],
            time.perf_counter() - start,
        )  # fmt: skip

    if new_params:
        recomputed = {_norm_key((r["feature_set"], r["pca"], r["classifier"], r["outer_fold"], r["train_fraction"]))
                      for r in new_params}  # fmt: skip
        all_predictions = pd.concat(
            [df for df in (drop_combos(old_predictions, recomputed), *new_predictions) if df is not None],
            ignore_index=True,
        )
        all_params = pd.concat(
            [df for df in (drop_combos(old_params, recomputed), pd.DataFrame(new_params)) if df is not None],
            ignore_index=True,
        )
        predictions_csv.parent.mkdir(parents=True, exist_ok=True)
        all_predictions[PREDICTION_COLUMNS + proba_columns(classes)].to_csv(predictions_csv, index=False)
        params_csv.parent.mkdir(parents=True, exist_ok=True)
        all_params[PARAM_COLUMNS].to_csv(params_csv, index=False)
    elif old_predictions is None:
        logger.warning("nothing to run and no stored predictions; no metrics written")
        return
    else:
        all_predictions, all_params = old_predictions, old_params

    all_predictions["pca"] = all_predictions["pca"].map(pca_label)
    all_params["pca"] = all_params["pca"].map(pca_label)
    metrics = compute_metrics(all_predictions, all_params, classes)
    metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_csv, index=False)
    logger.info("wrote %s (%d rows), %s, %s", metrics_csv, len(metrics), params_csv, predictions_csv)


if __name__ == "__main__":
    main()
