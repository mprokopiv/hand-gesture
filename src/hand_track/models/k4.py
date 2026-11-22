"""K4 — data efficiency (docs/analysis_protocol.md section 4, Changelog C14).

K4 is the smallest training fraction (``models.k4.fractions`` plus 1.0) at
which the pooled out-of-fold macro-F1 over all non-dark test frames (an
undetected frame of approach A is an error) reaches ``models.k4.threshold``
(0.95) of the 1.0 value. The 1.0 values come from the main runs
(``classical_predictions.csv``, the seed-42 CNN run files); only the smaller
fractions are trained here.

Subsampling (``subsample_clips``): per outer fold, from the training persons
only, at clip level — a clip (participant_id + clip_id) is kept or dropped
as a whole, so near-identical frames of one clip never end up split across
fractions. Clips are stratified by participant x gesture, at least one clip
per stratum, ``n = round_half_up(fraction * clips in stratum)``. Every
stratum is permuted once with ``models.k4.seed`` and the first ``n`` clips
are kept, so the subsets are deterministic and nested (10 % inside 25 %
inside 50 %). Persons are never dropped; test persons and the fixed
validation persons of approach B stay complete.

- **Approach A**: the three C4 representatives (``compare_ab.
  select_a_representatives``) with, per fold, the hyperparameters selected
  at train fraction 1.0 (``classical_selected_params.csv``; no new search).
  The training frames are the frames of the kept clips with a detected hand;
  scaler, PCA and classifier are one pipeline fitted on them only. The
  frame-level ``classical --train-fraction`` option is not used, because it
  splits clips and re-runs the search.
- **Approach B**: ``models.k4.b_model`` (MobileNetV2, finetune, seed 42) with
  the C6 recipe of ``cnn_train`` unchanged (``train_and_predict``, OOM
  fallback); only the training persons' clips are subsampled. Run files
  ``<backbone>_<regime>_s<seed>_frac<NNN>_<fold>.csv`` sit next to the main
  runs (the name does not match ``cnn_train.RUN_FILE_RE``, so the main
  aggregators ignore them) with ``k4_runs_log.csv``; existing runs are
  skipped, ``--force`` re-runs.

Outputs (``--aggregate``, also after every A/B run): ``k4_curve.csv`` (fold
and pooled rows per model and fraction; pooled n_train_* are fold means),
``k4_summary.csv`` and the figure ``k4_learning_curves.png`` (labels from
``evaluation.article.labels``, decimal comma).

CLI: ``--approach A`` / ``--approach B`` (``--fractions``, ``--folds``,
``--device``, ``--force``), ``--aggregate``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hand_track.evaluation import compare_ab as ca
from hand_track.models import classical as cl
from hand_track.models import cnn_train as ct
from hand_track.preprocessing.make_folds import get_outer_split
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

CLIP_KEY = ["participant_id", "clip_id"]
STRATA = ["participant_id", "gesture"]
FULL = 1.0
CURVE_COLUMNS = ["model_id", "train_fraction", "outer_fold", "macro_f1_all", "macro_f1_detected", "coverage",
                 "n_train_frames", "n_train_clips"]  # fmt: skip
A_RUN_COLUMNS = ["model_id", "train_fraction", "outer_fold", "params", "n_train_frames", "n_train_clips",
                 "predict_ms_per_frame"]  # fmt: skip
B_RUN_COLUMNS = [*ct.RUN_LOG_COLUMNS, "train_fraction", "n_train_frames", "n_train_clips"]
K4_FILE_RE = re.compile(r"^(?P<stem>.+)_frac(?P<pct>\d{3})_(?P<fold>[^_]+)\.csv$")


# --- subsampling ---------------------------------------------------------------------------------------


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def subsample_clips(frames: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Clip-level subsample stratified by participant x gesture; whole clips only; fraction 1.0 = everything.

    Each stratum's clips (sorted) are permuted once with one seeded generator in sorted stratum order and the
    first max(1, round_half_up(fraction * n)) are kept, so the result is deterministic and nested in fraction.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"train fraction must be in (0, 1], got {fraction}")
    if fraction >= FULL:
        return frames
    gestures = frames.groupby(CLIP_KEY)["gesture"].nunique()
    if (gestures > 1).any():
        raise ValueError(f"clip(s) with more than one gesture: {gestures[gestures > 1].index.tolist()[:3]}")
    clips = frames[[*CLIP_KEY, "gesture"]].drop_duplicates(CLIP_KEY).sort_values(CLIP_KEY)
    rng = np.random.default_rng(seed)
    kept = []
    for _stratum, group in clips.groupby(STRATA, sort=True):
        order = rng.permutation(len(group))
        n = max(1, round_half_up(fraction * len(group)))
        kept.append(group.iloc[order[:n]][CLIP_KEY])
    keep = pd.MultiIndex.from_frame(pd.concat(kept))
    return frames[pd.MultiIndex.from_frame(frames[CLIP_KEY]).isin(keep)]


def n_clips(frames: pd.DataFrame) -> int:
    return int(frames[CLIP_KEY].drop_duplicates().shape[0])


def training_subsample(table: pd.DataFrame, outer_fold: str, fraction: float, seed: int) -> tuple[pd.DataFrame,
                                                                                                    pd.DataFrame]:  # fmt: skip
    """(subsampled training frames, test frames) of one outer fold; own training persons only, no test person."""
    train_all, test = get_outer_split(table, outer_fold)
    own = train_all[~train_all["train_only"]] if "train_only" in train_all else train_all
    sub = subsample_clips(own, fraction, seed)
    leak = set(sub["participant_id"]) & set(test["participant_id"])
    assert not leak, f"{outer_fold}: test person(s) {sorted(leak)} in the training subsample"
    return sub, test


def fraction_tag(fraction: float) -> str:
    """0.25 -> 'frac025' (the K4 identifier in run file names)."""
    return f"frac{round_half_up(fraction * 100):03d}"


# --- approach A ---------------------------------------------------------------------------------------------


def a_representatives(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(C4 representatives, selected-params table) from classical_selected_params.csv."""
    params = pd.read_csv(config["models"]["classical"]["params_table"], dtype=str, keep_default_na=False)
    reps = ca.select_a_representatives(params, list(config["models"]["classical"]["classifiers"]),
                                       len(config["folds"]["outer"]))  # fmt: skip
    return reps, params


def selected_params(params: pd.DataFrame, rep: Any, outer_fold: str) -> dict[str, Any]:
    """Hyperparameters chosen at train fraction 1.0 for this representative and fold."""
    sel = params[(params["classifier"] == rep.classifier) & (params["feature_set"] == rep.feature_set)
                 & (params["pca"] == rep.pca) & (params["outer_fold"] == outer_fold)
                 & (params["train_fraction"].astype(float) == FULL)]  # fmt: skip
    if len(sel) != 1:
        raise ValueError(f"expected one 1.0 params row for {rep.model_id} {outer_fold}, found {len(sel)}")
    return json.loads(sel["params"].iloc[0])


def load_a_tables(config: dict[str, Any], feature_sets: set[str]) -> dict[str, tuple[pd.DataFrame, list[str]]]:
    folds = pd.read_csv(config["folds"]["outer_csv"], dtype=str, keep_default_na=False)
    folds["train_only"] = cl.to_bool(folds["train_only"])
    frames_all = pd.read_csv(Path(config["own_data"]["interim_dir"]) / "frames_all.csv", dtype=str)
    out = {}
    for fs in sorted(feature_sets):
        table, cols = cl.load_feature_table(fs, Path(config["normalization"]["output_dir"]),
                                            Path(config["features"]["output_csv"]), folds, frames_all)  # fmt: skip
        out[fs] = (table[~table["excluded_dark"]].reset_index(drop=True), cols)
    return out


def run_a(config: dict[str, Any], fractions: list[float], outer_folds: list[str], force: bool = False) -> None:
    k4 = config["models"]["k4"]
    classes = list(config["gesture_classes"])
    seed, model_seed = int(k4["seed"]), int(config["folds"]["seed"])
    reps, params = a_representatives(config)
    pred_csv, runs_csv = Path(k4["a_predictions_csv"]), Path(k4["a_runs_table"])
    old_pred = (pd.read_csv(pred_csv, keep_default_na=False, na_values=[""], dtype={"pca": str, "outer_fold": str})
                if pred_csv.is_file() else None)  # fmt: skip
    old_runs = pd.read_csv(runs_csv) if runs_csv.is_file() else None
    done = set() if old_runs is None else {(m, float(f), str(o)) for m, f, o in
                                           old_runs[["model_id", "train_fraction", "outer_fold"]].itertuples(index=False)}  # fmt: skip
    tables = load_a_tables(config, set(reps["feature_set"]))
    new_pred, new_runs = [], []
    for rep in reps.itertuples(index=False):
        table, feature_cols = tables[rep.feature_set]
        for fraction in fractions:
            for fold in outer_folds:
                key = (rep.model_id, float(fraction), fold)
                if key in done and not force:
                    continue
                sub, test = training_subsample(table, fold, fraction, seed)
                train = sub[sub["found"]]
                if train[feature_cols].isna().any(axis=None):
                    raise ValueError(f"{rep.model_id} {fold}: NaN features in found training frames")
                p = selected_params(params, rep, fold)
                model = cl.build_pipeline(rep.feature_set, rep.pca, rep.classifier, p, model_seed)
                model.fit(train[feature_cols].to_numpy(), cl.encode(train["gesture"], classes))
                preds, ms = cl.predict_test_frames(model, test, feature_cols, classes, rep.feature_set, rep.pca,
                                                   rep.classifier, fraction)  # fmt: skip
                new_pred.append(preds.assign(model_id=rep.model_id))
                new_runs.append({"model_id": rep.model_id, "train_fraction": float(fraction), "outer_fold": fold,
                                 "params": json.dumps(p, sort_keys=True), "n_train_frames": len(train),
                                 "n_train_clips": n_clips(sub), "predict_ms_per_frame": ms})  # fmt: skip
                logger.info("A %s %s %s: %d frames / %d clips, params %s", rep.model_id, fraction_tag(fraction),
                            fold, len(train), n_clips(sub), p)  # fmt: skip
    if not new_runs:
        logger.info("approach A: every requested K4 run exists (use --force to recompute)")
        return
    redo = {(r["model_id"], r["train_fraction"], r["outer_fold"]) for r in new_runs}

    def keep(df: pd.DataFrame | None) -> pd.DataFrame | None:
        if df is None:
            return None
        keys = zip(df["model_id"], df["train_fraction"].astype(float), df["outer_fold"].astype(str))
        return df[[k not in redo for k in keys]]

    preds = pd.concat([d for d in (keep(old_pred), *new_pred) if d is not None and not d.empty], ignore_index=True)
    runs = pd.concat([d for d in (keep(old_runs), pd.DataFrame(new_runs)) if d is not None and not d.empty],
                     ignore_index=True)  # fmt: skip
    pred_csv.parent.mkdir(parents=True, exist_ok=True)
    preds[["model_id", *cl.PREDICTION_COLUMNS, *cl.proba_columns(classes)]].to_csv(pred_csv, index=False)
    runs[A_RUN_COLUMNS].sort_values(["model_id", "train_fraction", "outer_fold"]).to_csv(runs_csv, index=False)
    logger.info("approach A: %d run(s) written to %s", len(new_runs), pred_csv)


# --- approach B -----------------------------------------------------------------------------------------------


def b_run_path(k4: dict[str, Any], fraction: float, fold: str) -> Path:
    b = k4["b_model"]
    name = f"{b['backbone']}_{b['regime']}_s{int(b['seed'])}_{fraction_tag(fraction)}_{fold}.csv"
    return Path(k4["b_predictions_dir"]) / name


def append_b_log(log_csv: Path, row: dict[str, Any]) -> None:
    new = pd.DataFrame([row], columns=B_RUN_COLUMNS)
    if log_csv.is_file():
        old = pd.read_csv(log_csv, dtype={"fold": str})
        key = (row["fold"], float(row["train_fraction"]))
        old = old[[(f, float(t)) != key for f, t in zip(old["fold"], old["train_fraction"])]]
        new = pd.concat([old, new], ignore_index=True)
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(log_csv, index=False)


def b_fold(table: pd.DataFrame, outer_fold: str, fraction: float, config: dict[str, Any]) -> ct.CNNFold:
    """cnn_train's fold (fixed validation persons removed from training) with the training clips subsampled."""
    folds_cfg = config["folds"]
    part = ct.partition_fold(table, outer_fold, int(folds_cfg["inner_n_splits"]), int(folds_cfg["seed"]))
    sub = subsample_clips(part.train, fraction, int(config["models"]["k4"]["seed"]))
    persons = set(sub["participant_id"])
    assert not persons & set(part.test["participant_id"]), f"{outer_fold}: test person in the B subsample"
    assert not persons & set(part.val_persons), f"{outer_fold}: validation person in the B subsample"
    return replace(part, train=sub)


def run_b(config: dict[str, Any], fractions: list[float], outer_folds: list[str], device: str,
          force: bool = False) -> None:  # fmt: skip
    k4, cnn_cfg = config["models"]["k4"], config["models"]["cnn"]
    classes = list(config["gesture_classes"])
    b = k4["b_model"]
    queue = [(f, fold) for f in fractions for fold in outer_folds]
    todo = [(f, fold) for f, fold in queue if force or not b_run_path(k4, f, fold).is_file()]
    logger.info("approach B: %d run(s) requested, %d to run, %d already done (device=%s)", len(queue), len(todo),
                len(queue) - len(todo), device)  # fmt: skip
    if not todo:
        return
    table = ct.load_table(Path(config["crop"]["output_dir"]) / "crops_all.csv", Path(config["folds"]["outer_csv"]),
                          Path(config["own_data"]["interim_dir"]) / "frames_all.csv")  # fmt: skip
    cache = ct.load_image_cache(table["crop_path"].tolist(), int(cnn_cfg["cache_size"]))
    progress = ct.Progress(len(todo), int(cnn_cfg["max_epochs"]))
    for i, (fraction, fold_id) in enumerate(todo, start=1):
        fold = b_fold(table, fold_id, fraction, config)
        settings = ct.settings_from_config(cnn_cfg, b["backbone"], b["regime"], int(b["seed"]), device)
        name = b_run_path(k4, fraction, fold_id).stem
        logger.info("[%d/%d] %s: train=%d frames / %d clips, val=%s (%d frames), test=%d frames", i, len(todo), name,
                    len(fold.train), n_clips(fold.train), fold.val_persons, len(fold.val), len(fold.test))  # fmt: skip

        def on_epoch(epoch: int, loss: float, score: float, seconds: float, _name: str = name) -> None:
            logger.info("%s epoch %d: loss=%.4f val macro-F1=%.4f (%.1fs) | queue ETA ~%.0f min", _name, epoch, loss,
                        score, seconds, progress.eta_seconds(epoch, seconds) / 60)  # fmt: skip

        def attempt(s: ct.TrainSettings, _fold: ct.CNNFold = fold, _cb: Any = on_epoch) -> ct.RunResult:
            return ct.train_and_predict(s, cache, _fold, classes, _cb)

        result = ct.run_with_oom_fallback(attempt, settings, int(cnn_cfg["oom_micro_batch"]),
                                          int(cnn_cfg["oom_accumulation_steps"]))  # fmt: skip
        progress.done_seconds.append(result.train_seconds)
        used = replace(settings, micro_batch=result.micro_batch)
        preds = ct.build_predictions(fold, result.test_proba, used, classes).assign(train_fraction=float(fraction))
        append_b_log(Path(k4["b_runs_log"]), {
            "backbone": b["backbone"], "regime": b["regime"], "seed": int(b["seed"]), "fold": fold_id,
            "epochs_run": result.epochs_run, "best_epoch": result.best_epoch,
            "best_val_macro_f1": result.best_val_macro_f1, "train_seconds": result.train_seconds, "device": device,
            "micro_batch": result.micro_batch, "oom_fallback": result.oom_fallback, "train_fraction": float(fraction),
            "n_train_frames": len(fold.train), "n_train_clips": n_clips(fold.train),
        })  # fmt: skip
        path = b_run_path(k4, fraction, fold_id)
        tmp = path.with_suffix(".csv.tmp")
        preds.to_csv(tmp, index=False)
        tmp.replace(path)
        logger.info("%s done: best epoch %d/%d, val macro-F1=%.4f, %.0fs -> %s", name, result.best_epoch,
                    result.epochs_run, result.best_val_macro_f1, result.train_seconds, path)  # fmt: skip


# --- aggregation ------------------------------------------------------------------------------------------------


def curve_predictions(config: dict[str, Any], reps: pd.DataFrame) -> pd.DataFrame:
    """Frame predictions of every K4 model and fraction (1.0 from the main runs), with model_id/train_fraction."""
    k4, classes = config["models"]["k4"], list(config["gesture_classes"])
    keep = ["model_id", "train_fraction", "outer_fold", "participant_id", "clip_id", "gesture", "has_prediction",
            "pred"]  # fmt: skip
    parts = []
    main_a = pd.read_csv(config["models"]["classical"]["predictions_csv"], keep_default_na=False, na_values=[""],
                         dtype={"pca": str, "outer_fold": str})  # fmt: skip
    main_a = main_a[main_a["train_fraction"].astype(float) == FULL]
    for rep in reps.itertuples(index=False):
        sel = main_a[(main_a["classifier"] == rep.classifier) & (main_a["feature_set"] == rep.feature_set)
                     & (main_a["pca"] == rep.pca)]  # fmt: skip
        parts.append(sel.assign(model_id=rep.model_id, train_fraction=FULL))
    if Path(k4["a_predictions_csv"]).is_file():
        parts.append(pd.read_csv(k4["a_predictions_csv"], keep_default_na=False, na_values=[""],
                                 dtype={"outer_fold": str, "pca": str}))  # fmt: skip
    b = k4["b_model"]
    b_id = ca.b_model_id(b["backbone"], b["regime"])
    stem = f"{b['backbone']}_{b['regime']}_s{int(b['seed'])}"
    b_dir = Path(k4["b_predictions_dir"])
    main_b = Path(config["models"]["cnn"]["predictions_dir"])
    for path in sorted(main_b.glob(f"{stem}_*.csv")):
        match = ct.RUN_FILE_RE.match(path.name)
        if match and match["backbone"] == b["backbone"] and match["regime"] == b["regime"]:
            parts.append(pd.read_csv(path, keep_default_na=False, dtype={"outer_fold": str})
                         .assign(model_id=b_id, train_fraction=FULL))  # fmt: skip
    for path in sorted(b_dir.glob(f"{stem}_frac*_*.csv")):
        match = K4_FILE_RE.match(path.name)
        if match and match["stem"] == stem:
            parts.append(pd.read_csv(path, keep_default_na=False, dtype={"outer_fold": str})
                         .assign(model_id=b_id, train_fraction=int(match["pct"]) / 100))  # fmt: skip
    preds = pd.concat(parts, ignore_index=True)
    preds["has_prediction"] = cl.to_bool(preds["has_prediction"])
    preds["pred"] = preds["pred"].fillna("").astype(str)
    preds["train_fraction"] = preds["train_fraction"].astype(float).round(4)
    unknown = set(preds["gesture"]) - set(classes)
    if unknown:
        raise ValueError(f"unknown gesture(s) {unknown}")
    return preds[keep]


def train_sizes(config: dict[str, Any], reps: pd.DataFrame, fractions: list[float]) -> pd.DataFrame:
    """n_train_frames / n_train_clips for every model, fraction and fold (deterministic, recomputed)."""
    seed = int(config["models"]["k4"]["seed"])
    rows = []
    tables = load_a_tables(config, set(reps["feature_set"]))
    for rep in reps.itertuples(index=False):
        table, _cols = tables[rep.feature_set]
        for fraction in fractions:
            for fold in config["folds"]["outer"]:
                sub, _test = training_subsample(table, str(fold), fraction, seed)
                rows.append({"model_id": rep.model_id, "train_fraction": round(fraction, 4), "outer_fold": str(fold),
                             "n_train_frames": int(sub["found"].sum()), "n_train_clips": n_clips(sub)})  # fmt: skip
    b = config["models"]["k4"]["b_model"]
    table = ct.load_table(Path(config["crop"]["output_dir"]) / "crops_all.csv", Path(config["folds"]["outer_csv"]),
                          Path(config["own_data"]["interim_dir"]) / "frames_all.csv")  # fmt: skip
    for fraction in fractions:
        for fold in config["folds"]["outer"]:
            fold_b = b_fold(table, str(fold), fraction, config)
            rows.append({"model_id": ca.b_model_id(b["backbone"], b["regime"]), "train_fraction": round(fraction, 4),
                         "outer_fold": str(fold), "n_train_frames": len(fold_b.train),
                         "n_train_clips": n_clips(fold_b.train)})  # fmt: skip
    return pd.DataFrame(rows)


def build_curve(preds: pd.DataFrame, sizes: pd.DataFrame, classes: list[str], all_folds: list[str]) -> pd.DataFrame:
    """Fold rows plus a pooled row ('all') per model and fraction once every fold is present."""
    rows = []
    for (model, fraction), group in preds.groupby(["model_id", "train_fraction"], sort=True):
        sz = sizes[(sizes["model_id"] == model) & (sizes["train_fraction"] == fraction)].set_index("outer_fold")
        for fold, frames in group.groupby("outer_fold", sort=True):
            s = cl.score_frames(frames, classes)
            rows.append({"model_id": model, "train_fraction": fraction, "outer_fold": fold,
                         "macro_f1_all": s["macro_f1_all"], "macro_f1_detected": s["macro_f1_detected"],
                         "coverage": s["coverage"], "n_train_frames": sz["n_train_frames"].get(fold, np.nan),
                         "n_train_clips": sz["n_train_clips"].get(fold, np.nan)})  # fmt: skip
        if set(all_folds) <= set(group["outer_fold"]):
            s = cl.score_frames(group, classes)
            rows.append({"model_id": model, "train_fraction": fraction, "outer_fold": "all",
                         "macro_f1_all": s["macro_f1_all"], "macro_f1_detected": s["macro_f1_detected"],
                         "coverage": s["coverage"], "n_train_frames": sz["n_train_frames"].mean(),
                         "n_train_clips": sz["n_train_clips"].mean()})  # fmt: skip
    return pd.DataFrame(rows, columns=CURVE_COLUMNS)


def k4_value(pooled: dict[float, float], fractions: list[float], threshold: float) -> tuple[float, float, str]:
    """(K4, threshold value, status): smallest fraction with pooled F1 >= threshold * F1(1.0)."""
    if FULL not in pooled or any(f not in pooled for f in fractions):
        return float("nan"), float("nan"), "incomplete"
    target = threshold * pooled[FULL]
    for fraction in sorted([*fractions, FULL]):
        if pooled[fraction] >= target:
            return fraction, target, "ok"
    return FULL, target, "ok"  # unreachable: F1(1.0) always meets its own threshold


def build_summary(curve: pd.DataFrame, fractions: list[float], threshold: float, models: list[str]) -> pd.DataFrame:
    pooled = curve[curve["outer_fold"] == "all"]
    rows = []
    for model in models:
        values = dict(zip(pooled.loc[pooled["model_id"] == model, "train_fraction"],
                          pooled.loc[pooled["model_id"] == model, "macro_f1_all"]))  # fmt: skip
        k4, target, status = k4_value(values, fractions, threshold)
        row = {"model_id": model, "K4": k4, "macro_f1_full": values.get(FULL, np.nan), "threshold": threshold,
               "target_macro_f1": target, "status": status}  # fmt: skip
        row.update({f"macro_f1_{fraction_tag(f)}": values.get(round(f, 4), np.nan) for f in [*fractions, FULL]})
        rows.append(row)
    return pd.DataFrame(rows)


def k4_figure(curve: pd.DataFrame, models: list[str], labels: dict[str, Any], path: Path, dpi: int) -> None:
    """Pooled macro-F1 (detector failure = error) against the training fraction in %, one line per model."""
    plt = ca.setup_matplotlib()
    pooled = curve[curve["outer_fold"] == "all"]
    fig, ax = plt.subplots(figsize=(ca.FIGURE_WIDTH_IN, 3.6))
    ticks = sorted(pooled["train_fraction"].unique() * 100)
    for model in models:
        data = pooled[pooled["model_id"] == model].sort_values("train_fraction")
        if data.empty:
            continue
        colour, linestyle, marker, filled, width = ca.style_for(model)
        ax.plot(data["train_fraction"] * 100, data["macro_f1_all"], color=colour, linestyle=linestyle,
                marker=marker, linewidth=width, markersize=5, markerfacecolor=colour if filled else "white",
                markeredgecolor=colour, label=ca.series_label(model, labels))  # fmt: skip
    ax.set_xticks(ticks)
    ax.set_xlim(0, 105)
    # A fixed, honest y range (as in the article figures): small differences must not look large.
    low = float(np.nanmin(pooled["macro_f1_all"])) if not pooled.empty else 0.8
    ax.set_ylim(min(0.8, math.floor(low * 10) / 10), 1.0)
    ax.set_xlabel(labels["axis"]["train_fraction"])
    ax.set_ylabel(ca.wrap_label(labels["axis"]["macro_f1_with_failures"], 34))
    ca.apply_number_format(ax)
    handles, names = ax.get_legend_handles_labels()
    ca.legend_below(ax, handles, names, ncol=2)
    ca.save_figure(fig, path, dpi)


def aggregate(config: dict[str, Any]) -> None:
    k4, classes = config["models"]["k4"], list(config["gesture_classes"])
    fractions = [float(f) for f in k4["fractions"]]
    reps, _params = a_representatives(config)
    preds = curve_predictions(config, reps)
    sizes = train_sizes(config, reps, [*fractions, FULL])
    curve = build_curve(preds, sizes, classes, [str(f) for f in config["folds"]["outer"]])
    b = k4["b_model"]
    models = [*reps["model_id"], ca.b_model_id(b["backbone"], b["regime"])]
    summary = build_summary(curve, fractions, float(k4["threshold"]), models)
    for key, table in (("curve_table", curve), ("summary_table", summary)):
        Path(k4[key]).parent.mkdir(parents=True, exist_ok=True)
        table.round(6).to_csv(k4[key], index=False)
    k4_figure(curve, models, config["evaluation"]["article"]["labels"], Path(k4["figure"]), int(k4["figure_dpi"]))
    for row in summary.itertuples(index=False):
        logger.info("K4 %-30s %s (F1 at 1.0 %.4f, status %s)", row.model_id, row.K4, row.macro_f1_full, row.status)
    logger.info("wrote %s, %s and %s", k4["curve_table"], k4["summary_table"], k4["figure"])


# --- CLI --------------------------------------------------------------------------------------------------------


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="K4 data efficiency: subsampled training runs and the K4 summary.")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--approach", choices=["A", "B"], help="Run the K4 fractions of approach A or B.")
    mode.add_argument("--aggregate", action="store_true", help="Only rebuild k4_curve/k4_summary and the figure.")
    parser.add_argument("--fractions", type=str, default=None, help="Comma list (default: models.k4.fractions)")
    parser.add_argument("--folds", type=str, default=None, help="Comma list of outer folds (default: all)")
    parser.add_argument("--device", type=str, default=None, help="B only: cuda or cpu (default: cuda if available)")
    parser.add_argument("--force", action="store_true", help="Recompute runs that already exist.")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    args = build_arg_parser(config_path).parse_args(argv)
    config = load_config(args.config)
    k4 = config["models"]["k4"]
    handler = ct.setup_logging(Path(k4["log_file"]))
    try:
        fractions = [float(f) for f in (ct.parse_csv_list(args.fractions) or k4["fractions"])]
        bad = [f for f in fractions if not 0 < f < FULL]
        if bad:
            raise ValueError(f"K4 fractions must be in (0, 1): {bad} (1.0 comes from the main runs)")
        folds = ct.parse_csv_list(args.folds) or [str(f) for f in config["folds"]["outer"]]
        if args.approach == "A":
            run_a(config, fractions, folds, force=args.force)
        elif args.approach == "B":
            run_b(config, fractions, folds, args.device or ct.default_device(), force=args.force)
        aggregate(config)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    main()
