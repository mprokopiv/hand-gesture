"""Comparison of approaches A and B for the article (docs/analysis_protocol.md, C4, C8, C9, C12).

Builds the long prediction table itself from the stage outputs — no manual
bundle — and writes article tables and figures under
``evaluation.article.output_dir`` (``results/article``).

Models:

- **Approach A**: one representative per classifier family (C4): the
  (feature_set, pca) with the highest mean *inner-validation* macro-F1 over
  all outer folds in ``classical_selected_params.csv`` (train_fraction 1.0).
  Test results are never used for the choice.
- **Approach B**: every run in ``models.cnn.predictions_dir`` (not the pilot
  folder), one model per (backbone, regime), one run per seed.

Only non-dark test frames are analysed. Definitions (fixed; identical to the
reviewed reference analysis):

- **macro-F1 (all frames)**: per-class F1 averaged over the 4 gestures, where
  an undetected frame of approach A is an error of its true class (it adds a
  false negative; the extra class "none" is not averaged). **Coverage** is
  the share of frames with a prediction; **macro-F1 (detected)** uses those
  frames only. For B, values are averaged over seeds.
- **K2** = worst group macro-F1 / pooled macro-F1 per grouping column.
- **Primary contrast** (C12): ``primary.a_model`` vs ``primary.b_model`` with
  ``primary.b_seed``, pooled macro-F1 over all frames; difference B - A.
  Uncertainty: person-cluster bootstrap (``bootstrap_n`` resamples of the
  persons with replacement, ``seed``; percentile 95 % CI) and the exact
  two-sided sign-flip test on per-person differences (all 2^n sign
  assignments; p = share with |mean| >= |observed mean|).
- **Clip level**: clip key = (participant_id, clip_id) — clip ids repeat
  across persons. Clip prediction = argmax of the mean probability vector
  over frames with a prediction (ties: lowest class index); a clip without
  any predicted frame is an error ("none"). Clip accuracy A vs B with the
  person-cluster bootstrap and the sign-flip test on per-person clip
  accuracy; McNemar is reported as descriptive only (clips of one person are
  dependent).
- **ECE**: M = ``ece_bins`` equal-width confidence bins over frames with a
  prediction (B: mean over seeds).

Outputs: ``tables/T1..T10*.csv`` and ``figures/Fig2..Fig5*.png`` (dpi
``figure_dpi``, 16 cm wide, grey-scale-safe styles, no titles). Every figure
caption comes from ``evaluation.article.labels`` (Ukrainian, scientific
style); numbers use a decimal comma, a typographic minus and a no-break space
between thousands (``format_number``). Idempotent: skipped when every output is newer than every input
(including config.yaml); ``--force`` rebuilds.
"""

from __future__ import annotations

import argparse
import itertools
import textwrap
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

from hand_track.models.cnn_train import RUN_FILE_RE, cpu_name
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

GROUP_COLUMNS = ["lighting_level", "background", "distance_class"]
META_COLUMNS = [
    "frame_id", "participant_id", "outer_fold", "clip_id", "gesture", "hand", "lighting_level", "background",
    "distance_class", "excluded_dark", "mirrored_fix", "mediapipe_found", "mediapipe_ms",
]  # fmt: skip
TABLE_NAMES = [
    "T1_pooled", "T2_by_lighting_level", "T2_by_background", "T2_by_distance_class", "T3_by_person",
    "T4_primary_contrast", "T5_clip_level", "T6_ece", "T7_sensitivity_mirrored", "T8_primary_by_lighting",
    "T9_timing_comparison", "T10_seed_robustness",
]  # fmt: skip
FIGURE_NAMES = ["Fig2_detector_coverage_by_lighting", "Fig3_macro_f1_by_lighting", "Fig4_per_person",
                "Fig5_primary_difference"]  # fmt: skip
CONTRAST_COLUMNS = [
    "metric", "value", "ci_low", "ci_high", "p_value", "sign_flip_count", "sign_flip_total", "p_boot_diff_le_0",
    "persons_b_better", "n_persons", "n_units", "a_model", "b_model", "b_seed", "n_bootstrap", "note",
]  # fmt: skip


def to_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().eq("true")


def proba_columns(classes: list[str]) -> list[str]:
    return [f"p_{c}" for c in classes]


# --- inputs -------------------------------------------------------------------------------


def a_model_id(classifier: str, feature_set: str, pca: str) -> str:
    return f"A_{classifier}_{feature_set}_pca{pca}"


def b_model_id(backbone: str, regime: str) -> str:
    return f"B_{backbone}_{regime}"


def select_a_representatives(params: pd.DataFrame, classifiers: list[str], n_folds: int) -> pd.DataFrame:
    """C4: per classifier, the (feature_set, pca) with the highest mean inner-validation macro-F1 over all folds.

    Only configurations evaluated on every outer fold (train_fraction 1.0) compete; the first one wins ties.
    """
    params = params[params["train_fraction"].astype(float) == 1.0].copy()
    params["pca"] = params["pca"].astype(str)
    params["inner_macro_f1"] = params["inner_macro_f1"].astype(float)
    mean = (
        params.groupby(["classifier", "feature_set", "pca"], sort=True)
        .agg(mean_inner_macro_f1=("inner_macro_f1", "mean"), n_folds=("outer_fold", "nunique"))
        .reset_index()
    )
    mean = mean[mean["n_folds"] == n_folds]
    rows = []
    for classifier in classifiers:
        candidates = mean[mean["classifier"] == classifier]
        if candidates.empty:
            raise ValueError(f"no complete configuration for classifier {classifier!r}")
        rows.append(candidates.loc[candidates["mean_inner_macro_f1"].idxmax()])
    best = pd.DataFrame(rows).reset_index(drop=True)
    best["model_id"] = [a_model_id(*r) for r in best[["classifier", "feature_set", "pca"]].itertuples(index=False)]
    return best


def load_meta(frames_csv: Path, crops_csv: Path, landmarks_csv: Path, folds_csv: Path) -> pd.DataFrame:
    """One row per own frame (dark ones included) with conditions, flags and the MediaPipe result."""
    frames = pd.read_csv(frames_csv, dtype=str, keep_default_na=False)
    crops = pd.read_csv(crops_csv, dtype=str, keep_default_na=False)
    marks = pd.read_csv(landmarks_csv, dtype=str, keep_default_na=False, usecols=["frame_id", "found", "time_ms"])
    folds = pd.read_csv(folds_csv, dtype=str, keep_default_na=False)
    if "mirrored_fix" not in crops.columns:
        crops["mirrored_fix"] = "False"
    meta = (
        frames.merge(crops[["frame_id", "excluded_dark", "mirrored_fix"]], on="frame_id", how="left", validate="1:1")
        .merge(
            marks.rename(columns={"found": "mediapipe_found", "time_ms": "mediapipe_ms"}),
            on="frame_id",
            how="left",
            validate="1:1",
        )
        .merge(
            folds[["frame_id", "outer_fold", "excluded_dark"]].rename(columns={"excluded_dark": "fold_dark"}),
            on="frame_id",
            how="left",
            validate="1:1",
        )
    )
    meta["excluded_dark"] = to_bool(meta["excluded_dark"]) | to_bool(meta["fold_dark"])
    for col in ("mirrored_fix", "mediapipe_found"):
        meta[col] = to_bool(meta[col])
    meta["mediapipe_ms"] = pd.to_numeric(meta["mediapipe_ms"], errors="coerce")
    return meta[META_COLUMNS]


def load_predictions(
    classical_csv: Path, cnn_dir: Path, representatives: pd.DataFrame, classes: list[str]
) -> pd.DataFrame:
    """Long table: frame_id, approach, model_id, seed, has_prediction, pred, p_<class>."""
    probas = proba_columns(classes)
    a = pd.read_csv(classical_csv, dtype=str, keep_default_na=False)
    a = a[a["train_fraction"].astype(float) == 1.0]
    parts = []
    for rep in representatives.itertuples(index=False):
        sel = a[(a["classifier"] == rep.classifier) & (a["feature_set"] == rep.feature_set) & (a["pca"] == rep.pca)]
        if sel.empty:
            raise ValueError(f"no predictions for representative {rep.model_id}")
        parts.append(sel.assign(approach="A", model_id=rep.model_id, seed=""))
    run_files = sorted(p for p in cnn_dir.glob("*.csv") if RUN_FILE_RE.match(p.name))
    if not run_files:
        raise ValueError(f"no CNN run files in {cnn_dir}")
    for path in run_files:
        b = pd.read_csv(path, dtype=str, keep_default_na=False)
        parts.append(b.assign(approach="B", model_id=[b_model_id(f, c) for f, c in zip(b["feature_set"],
                                                                                      b["classifier"])]))  # fmt: skip
    logger.info("approach B: %d run file(s) from %s", len(run_files), cnn_dir)
    long = pd.concat(parts, ignore_index=True)
    long["has_prediction"] = to_bool(long["has_prediction"])
    long["seed"] = pd.to_numeric(long["seed"], errors="coerce").astype("Int64")
    for col in probas:
        long[col] = pd.to_numeric(long[col], errors="coerce")
    long["pred"] = long["pred"].where(long["has_prediction"], "")
    return long[["frame_id", "approach", "model_id", "seed", "has_prediction", "pred", *probas]]


def build_analysis_table(predictions: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Predictions joined with frame metadata; non-dark frames only; every run must cover the same frames."""
    d = predictions.merge(meta, on="frame_id", how="left", validate="m:1")
    if d["gesture"].isna().any() or d["gesture"].eq("").any():
        raise ValueError("predictions contain frames that are not in frames_all.csv")
    n_dark = int(d["excluded_dark"].sum())
    if n_dark:
        logger.warning("dropping %d prediction row(s) of excluded_dark frames", n_dark)
    d = d[~d["excluded_dark"]].copy()
    d["run"] = d["model_id"] + "|" + d["seed"].astype("string").fillna("na")
    frame_sets = d.groupby("run")["frame_id"].agg(lambda s: frozenset(s))
    sizes = d.groupby("run").size()
    if frame_sets.nunique() != 1 or (sizes != sizes.iloc[0]).any():
        raise ValueError(f"runs do not cover the same test frames: {sizes.to_dict()}")
    expected = set(meta.loc[~meta["excluded_dark"], "frame_id"])
    if set(frame_sets.iloc[0]) != expected:
        logger.warning("runs cover %d of %d non-dark frames", len(frame_sets.iloc[0]), len(expected))
    clip_labels = d.drop_duplicates("frame_id").groupby(["participant_id", "clip_id"])["gesture"].nunique()
    if (clip_labels != 1).any():
        raise ValueError("a (participant_id, clip_id) clip has more than one gesture")
    return d.reset_index(drop=True)


def build_participant_display(participants: Any) -> dict[str, int]:
    """Display number per participant: 1..n in ascending order of the internal codes (deterministic)."""
    return {p: i for i, p in enumerate(sorted({str(p) for p in participants}), start=1)}


def check_participant_display(configured: dict[str, Any] | None, participants: Any) -> dict[str, int]:
    """The explicit evaluation.article.participant_display must equal the mapping built from the data."""
    expected = build_participant_display(participants)
    actual = {str(k): int(v) for k, v in (configured or {}).items()}
    if actual != expected:
        raise ValueError(
            "config.yaml -> evaluation.article.participant_display does not match the participants in the data; "
            f"expected {expected}, configured {actual}"
        )
    return expected


def add_participant_no(table: pd.DataFrame, display: dict[str, int]) -> pd.DataFrame:
    """Insert participant_no (display number) right after participant_id; the original codes stay."""
    table = table.copy()
    table.insert(table.columns.get_loc("participant_id") + 1, "participant_no", table["participant_id"].map(display))
    if table["participant_no"].isna().any():
        raise ValueError("participant without a display number")
    table["participant_no"] = table["participant_no"].astype(int)
    return table


def model_order(d: pd.DataFrame, classifiers: list[str], backbones: list[str], regimes: list[str]) -> list[str]:
    present = set(d["model_id"])
    a = [m for c in classifiers for m in sorted(present) if m.startswith(f"A_{c}_")]
    b = [b_model_id(bb, r) for bb in backbones for r in regimes if b_model_id(bb, r) in present]
    return a + b


# --- metrics -----------------------------------------------------------------------------------


def class_counts(gesture: np.ndarray, pred: np.ndarray, classes: list[str]) -> np.ndarray:
    """(n_classes, 3) array of (tp, fp, fn); an undetected frame (pred "") is a false negative of its class."""
    gesture, pred = np.asarray(gesture), np.asarray(pred)
    return np.array(
        [[np.sum((gesture == c) & (pred == c)), np.sum((gesture != c) & (pred == c)),
          np.sum((gesture == c) & (pred != c))] for c in classes],
        dtype=float,
    )  # fmt: skip


def f1_from_counts(counts: np.ndarray) -> np.ndarray | float:
    """Macro-F1 from (..., n_classes, 3) counts; a class with no tp, fp or fn scores 0."""
    counts = np.asarray(counts, dtype=float)
    tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0).mean(axis=-1)
    return float(f1) if np.ndim(f1) == 0 else f1


def macro_f1(frames: pd.DataFrame, classes: list[str]) -> float:
    return f1_from_counts(class_counts(frames["gesture"], frames["pred"], classes))


def person_counts(frames: pd.DataFrame, persons: list[str], classes: list[str]) -> np.ndarray:
    """(n_persons, n_classes, 3) counts in the given person order."""
    return np.stack([class_counts(*frames.loc[frames["participant_id"] == p, ["gesture", "pred"]].T.to_numpy(),
                                  classes) for p in persons])  # fmt: skip


def bootstrap_indices(n_persons: int, n_resamples: int, seed: int) -> np.ndarray:
    """(n_resamples, n_persons) person indices drawn with replacement (one fresh generator per call)."""
    return np.random.default_rng(seed).integers(0, n_persons, size=(n_resamples, n_persons))


def percentile_ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def sign_flip_test(diffs: np.ndarray) -> tuple[int, int, float]:
    """Exact two-sided sign-flip test: (count, 2^n, p) with count = #sign vectors with |mean| >= |observed mean|."""
    diffs = np.asarray(diffs, dtype=float)
    observed = abs(diffs.mean())
    signs = np.array(list(itertools.product([-1, 1], repeat=len(diffs))))
    means = np.abs((signs * np.abs(diffs)).mean(axis=1))
    count = int(np.sum(means >= observed - 1e-12))
    return count, len(signs), count / len(signs)


def clip_predictions(frames: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Clip rule: argmax of the mean probabilities over predicted frames; no predicted frame -> "none".

    Clips are keyed by (participant_id, clip_id); ties go to the lowest class index (np.argmax).
    """
    probas = proba_columns(classes)
    key = ["participant_id", "clip_id"]
    truth = frames.groupby(key, sort=True)["gesture"].first()
    with_pred = frames[frames["has_prediction"]]
    mean = with_pred.groupby(key, sort=True)[probas].mean()
    pred = pd.Series(np.array(classes)[np.argmax(mean.to_numpy(), axis=1)], index=mean.index)
    out = pd.DataFrame({"true": truth, "pred": pred.reindex(truth.index).fillna("none")})
    return out


def mcnemar(ok_a: np.ndarray, ok_b: np.ndarray) -> dict[str, Any]:
    """Descriptive McNemar: exact binomial for < 25 discordant pairs, else chi2 with continuity correction."""
    b = int(np.sum(ok_a & ~ok_b))
    c = int(np.sum(~ok_a & ok_b))
    n = b + c
    if n == 0:
        test, p = "none (no discordant clips)", 1.0
    elif n < 25:
        test, p = "exact binomial", float(binomtest(b, n, 0.5).pvalue)
    else:
        test, p = "McNemar chi2 (continuity)", float(chi2.sf((abs(b - c) - 1) ** 2 / n, 1))
    return {"both_right": int(np.sum(ok_a & ok_b)), "a_only_right": b, "b_only_right": c,
            "both_wrong": int(np.sum(~ok_a & ~ok_b)), "test": test, "p": p}  # fmt: skip


def expected_calibration_error(frames: pd.DataFrame, classes: list[str], n_bins: int) -> float:
    x = frames[frames["has_prediction"]]
    if x.empty:
        return float("nan")
    conf = x[proba_columns(classes)].max(axis=1).to_numpy()
    correct = (x["pred"] == x["gesture"]).to_numpy()
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return float(sum(np.mean(bins == k) * abs(correct[bins == k].mean() - conf[bins == k].mean())
                     for k in range(n_bins) if np.any(bins == k)))  # fmt: skip


# --- tables ----------------------------------------------------------------------------------------


def runs_of(d: pd.DataFrame, model: str) -> list[pd.DataFrame]:
    return [g for _run, g in d[d["model_id"] == model].groupby("run", sort=True)]


def pooled_table(d: pd.DataFrame, models: list[str], classes: list[str]) -> pd.DataFrame:
    rows = []
    for model in models:
        per_run = []
        for g in runs_of(d, model):
            det = g[g["has_prediction"]]
            per_run.append({
                "macro_f1_all": macro_f1(g, classes), "coverage": g["has_prediction"].mean(),
                "macro_f1_detected": macro_f1(det, classes) if len(det) else np.nan,
                "accuracy_detected": (det["pred"] == det["gesture"]).mean() if len(det) else np.nan,
            })  # fmt: skip
        s = pd.DataFrame(per_run)
        rows.append({
            "model": model, "approach": model[0], "n_runs": len(s), "n_frames": len(runs_of(d, model)[0]),
            "coverage": s["coverage"].mean(), "macro_f1_detected": s["macro_f1_detected"].mean(),
            "accuracy_detected": s["accuracy_detected"].mean(), "macro_f1_all": s["macro_f1_all"].mean(),
            "macro_f1_all_sd": s["macro_f1_all"].std(ddof=1) if len(s) > 1 else np.nan,
            "macro_f1_all_min": s["macro_f1_all"].min(), "macro_f1_all_max": s["macro_f1_all"].max(),
        })  # fmt: skip
    return pd.DataFrame(rows)


def group_table(d: pd.DataFrame, models: list[str], column: str, pooled: pd.Series, classes: list[str]) -> pd.DataFrame:
    """Seed-mean macro-F1 (all frames) per level of `column`, plus pooled and K2 = min over levels / pooled."""
    levels = sorted(d[column].unique())
    table = pd.DataFrame(
        {lv: [np.mean([macro_f1(g[g[column] == lv], classes) for g in runs_of(d, m)]) for m in models]
         for lv in levels},
        index=pd.Index(models, name="model"),
    )  # fmt: skip
    table["pooled"] = pooled.reindex(models).to_numpy()
    table["K2_min_over_pooled"] = table[levels].min(axis=1) / table["pooled"]
    return table.reset_index()


@dataclass
class Primary:
    a: pd.DataFrame  # aligned frames of the A model
    b: pd.DataFrame  # aligned frames of the B model (primary seed)
    persons: list[str]
    table: pd.DataFrame
    person_diff: pd.Series
    boot_diff_ci: tuple[float, float]
    diff: float


def contrast_row(metric: str, value: float, ci: tuple[float, float] | None = None, **extra: Any) -> dict[str, Any]:
    row = {c: np.nan for c in CONTRAST_COLUMNS}
    row.update(metric=metric, value=value, note="")
    if ci is not None:
        row["ci_low"], row["ci_high"] = ci
    row.update(extra)
    return row


def primary_contrast(d: pd.DataFrame, cfg: dict[str, Any], classes: list[str]) -> Primary:
    pcfg = cfg["primary"]
    a_model, b_model, b_seed = pcfg["a_model"], pcfg["b_model"], int(pcfg["b_seed"])
    n_boot, seed = int(cfg["bootstrap_n"]), int(cfg["seed"])
    a = d[d["model_id"] == a_model].set_index("frame_id")
    b = d[(d["model_id"] == b_model) & (d["seed"] == b_seed)].set_index("frame_id")
    if a.empty or b.empty:
        raise ValueError(f"primary models missing: {a_model} ({len(a)} rows), {b_model} seed {b_seed} ({len(b)})")
    common = a.index.intersection(b.index)
    a, b = a.loc[common].reset_index(), b.loc[common].reset_index()
    persons = sorted(a["participant_id"].unique())
    ca, cb = person_counts(a, persons, classes), person_counts(b, persons, classes)
    point_a, point_b = f1_from_counts(ca.sum(0)), f1_from_counts(cb.sum(0))
    idx = bootstrap_indices(len(persons), n_boot, seed)
    boot_a, boot_b = f1_from_counts(ca[idx].sum(1)), f1_from_counts(cb[idx].sum(1))
    boot_diff = boot_b - boot_a
    person_diff = pd.Series(f1_from_counts(cb) - f1_from_counts(ca), index=persons)
    count, total, p = sign_flip_test(person_diff.to_numpy())
    common_extra = {"n_persons": len(persons), "n_units": len(common), "a_model": a_model, "b_model": b_model,
                    "b_seed": b_seed, "n_bootstrap": n_boot}  # fmt: skip
    table = pd.DataFrame([
        contrast_row("macro_f1_all_A", point_a, percentile_ci(boot_a), **common_extra),
        contrast_row("macro_f1_all_B", point_b, percentile_ci(boot_b), **common_extra),
        contrast_row("diff_B_minus_A", point_b - point_a, percentile_ci(boot_diff), p_value=p,
                     sign_flip_count=count, sign_flip_total=total, p_boot_diff_le_0=float(np.mean(boot_diff <= 0)),
                     persons_b_better=int((person_diff > 0).sum()), **common_extra,
                     note="frames; person-cluster bootstrap; exact two-sided sign-flip on per-person macro-F1"),
    ], columns=CONTRAST_COLUMNS)  # fmt: skip
    return Primary(a, b, persons, table, person_diff, percentile_ci(boot_diff), point_b - point_a)


@dataclass
class ClipLevel:
    table: pd.DataFrame
    person_diff: pd.Series
    diff: float
    ci: tuple[float, float]


def clip_level(primary: Primary, cfg: dict[str, Any], classes: list[str]) -> ClipLevel:
    ka, kb = clip_predictions(primary.a, classes), clip_predictions(primary.b, classes)
    if not ka.index.equals(kb.index):
        raise ValueError("A and B do not share the same clips")
    ok_a = (ka["pred"] == ka["true"]).to_numpy()
    ok_b = (kb["pred"] == kb["true"]).to_numpy()
    per_person = (
        pd.DataFrame({"participant_id": ka.index.get_level_values(0), "ok_a": ok_a, "ok_b": ok_b})
        .groupby("participant_id", sort=True)
        .agg(n_a=("ok_a", "sum"), n_b=("ok_b", "sum"), n=("ok_a", "size"))
    )
    n_a, n_b, n = (per_person[c].to_numpy(dtype=float) for c in ("n_a", "n_b", "n"))
    idx = bootstrap_indices(len(per_person), int(cfg["bootstrap_n"]), int(cfg["seed"]))
    boot = n_b[idx].sum(1) / n[idx].sum(1) - n_a[idx].sum(1) / n[idx].sum(1)
    acc_a, acc_b = n_a.sum() / n.sum(), n_b.sum() / n.sum()
    person_diff = pd.Series(n_b / n - n_a / n, index=per_person.index)
    count, total, p = sign_flip_test(person_diff.to_numpy())
    mc = mcnemar(ok_a, ok_b)
    extra = {"n_persons": len(per_person), "n_units": len(ka), "a_model": primary.table["a_model"].iloc[0],
             "b_model": primary.table["b_model"].iloc[0], "b_seed": primary.table["b_seed"].iloc[0],
             "n_bootstrap": int(cfg["bootstrap_n"])}  # fmt: skip
    no_detection = int((ka["pred"] == "none").sum())
    table = pd.DataFrame([
        contrast_row("clip_accuracy_A", acc_a, **extra),
        contrast_row("clip_accuracy_B", acc_b, **extra),
        contrast_row("diff_B_minus_A", acc_b - acc_a, percentile_ci(boot), p_value=p, sign_flip_count=count,
                     sign_flip_total=total, p_boot_diff_le_0=float(np.mean(boot <= 0)),
                     persons_b_better=int((person_diff > 0).sum()), **extra,
                     note="clips; person-cluster bootstrap; exact two-sided sign-flip on per-person clip accuracy"),
        contrast_row("mcnemar_p_descriptive", mc["p"], p_value=mc["p"], **extra,
                     note=(f"{mc['test']}; both right {mc['both_right']}, A only {mc['a_only_right']}, "
                           f"B only {mc['b_only_right']}, both wrong {mc['both_wrong']}; descriptive only: "
                           "clips of one person are dependent, McNemar assumes independent pairs")),
        contrast_row("clips_A_without_detected_frame", no_detection, **extra,
                     note=f"{no_detection} of {len(ka)} clips ({100 * no_detection / len(ka):.1f} %) count as errors"),
    ], columns=CONTRAST_COLUMNS)  # fmt: skip
    return ClipLevel(table, person_diff, acc_b - acc_a, percentile_ci(boot))


def person_table(d: pd.DataFrame, models: list[str], primary: Primary, clips: ClipLevel,
                 classes: list[str]) -> pd.DataFrame:  # fmt: skip
    persons = sorted(d["participant_id"].unique())
    table = pd.DataFrame(
        {m: [np.mean([macro_f1(g[g["participant_id"] == p], classes) for g in runs_of(d, m)]) for p in persons]
         for m in models},
        index=pd.Index(persons, name="participant_id"),
    )  # fmt: skip
    a_runs = runs_of(d, models[0])[0]
    table["coverage_A"] = a_runs.groupby("participant_id")["has_prediction"].mean()
    table["mirrored_frames"] = d.drop_duplicates("frame_id").groupby("participant_id")["mirrored_fix"].sum()
    table["primary_diff_B_minus_A"] = primary.person_diff
    table["primary_clip_accuracy_diff_B_minus_A"] = clips.person_diff
    return table.reset_index()


def ece_table(d: pd.DataFrame, models: list[str], classes: list[str], n_bins: int) -> pd.DataFrame:
    rows = []
    for model in models:
        runs = runs_of(d, model)
        rows.append({"model": model, "ece": np.mean([expected_calibration_error(g, classes, n_bins) for g in runs]),
                     "coverage": np.mean([g["has_prediction"].mean() for g in runs]), "n_runs": len(runs),
                     "n_bins": n_bins})  # fmt: skip
    return pd.DataFrame(rows)


def sensitivity_table(d: pd.DataFrame, models: list[str], classes: list[str]) -> pd.DataFrame:
    rows = []
    for model in models:
        runs = runs_of(d, model)
        full = np.mean([macro_f1(g, classes) for g in runs])
        kept = np.mean([macro_f1(g[~g["mirrored_fix"]], classes) for g in runs])
        rows.append({"model": model, "all_frames": full, "without_mirrored": kept, "delta": kept - full,
                     "n_frames_all": len(runs[0]), "n_frames_kept": int((~runs[0]["mirrored_fix"]).sum())})  # fmt: skip
    return pd.DataFrame(rows)


def primary_by_group(primary: Primary, column: str, cfg: dict[str, Any], classes: list[str]) -> pd.DataFrame:
    rows = []
    for level in sorted(primary.a[column].unique()):
        sa, sb = primary.a[primary.a[column] == level], primary.b[primary.b[column] == level]
        ca, cb = person_counts(sa, primary.persons, classes), person_counts(sb, primary.persons, classes)
        point_a, point_b = f1_from_counts(ca.sum(0)), f1_from_counts(cb.sum(0))
        idx = bootstrap_indices(len(primary.persons), int(cfg["bootstrap_n"]), int(cfg["seed"]))
        boot = f1_from_counts(cb[idx].sum(1)) - f1_from_counts(ca[idx].sum(1))
        lo, hi = percentile_ci(boot)
        rows.append({column: level, "n_frames": len(sa), "A": point_a, "B": point_b, "diff_B_minus_A": point_b - point_a,
                     "ci_low": lo, "ci_high": hi})  # fmt: skip
    return pd.DataFrame(rows)


def timing_table(
    d: pd.DataFrame, representatives: pd.DataFrame, params: pd.DataFrame, cnn_timing: pd.DataFrame | None
) -> pd.DataFrame:
    """K3 per frame: A = median MediaPipe time on the crop + mean classifier time; B = median CNN batch-1 time."""
    frames = d.drop_duplicates("frame_id")
    mp_median = float(frames["mediapipe_ms"].median())
    params = params[params["train_fraction"].astype(float) == 1.0]
    rows = []
    for rep in representatives.itertuples(index=False):
        sel = params[(params["classifier"] == rep.classifier) & (params["feature_set"] == rep.feature_set)
                     & (params["pca"].astype(str) == rep.pca)]  # fmt: skip
        clf_ms = float(sel["predict_ms_per_frame"].astype(float).mean())
        rows.append({"model": rep.model_id, "approach": "A", "device": "cpu", "device_name": cpu_name(),
                     "detector_ms": mp_median, "classifier_ms": clf_ms, "total_ms": mp_median + clf_ms,
                     "note": "MediaPipe .process() median over non-dark test crops (CPU) + mean batch predict time "
                             "per frame over folds; no GPU path for approach A"})  # fmt: skip
    if cnn_timing is not None:
        for t in cnn_timing.itertuples(index=False):
            rows.append({"model": b_model_id(t.backbone, t.regime), "approach": "B", "device": t.device,
                         "device_name": t.device_name, "detector_ms": 0.0, "classifier_ms": float(t.median_ms),
                         "total_ms": float(t.median_ms),
                         "note": f"median batch-1 latency over {t.n_frames} crops after {t.warmup} warm-up "
                                 "(cached 256 px crop to class)"})  # fmt: skip
    else:
        logger.warning("no cnn_timing.csv; T9 has approach A rows only")
    return pd.DataFrame(rows)


def seed_table(d: pd.DataFrame, cfg: dict[str, Any], classes: list[str]) -> pd.DataFrame:
    pcfg = cfg["primary"]
    f1_a = macro_f1(d[d["model_id"] == pcfg["a_model"]], classes)
    b = d[d["model_id"] == pcfg["b_model"]]
    rows = [{"seed": int(s), "a_model": pcfg["a_model"], "b_model": pcfg["b_model"], "macro_f1_all_A": f1_a,
             "macro_f1_all_B": macro_f1(g, classes), "diff_B_minus_A": macro_f1(g, classes) - f1_a}
            for s, g in b.groupby("seed", sort=True)]  # fmt: skip
    return pd.DataFrame(rows)


# --- figure data ----------------------------------------------------------------------------------


def coverage_by_level(meta: pd.DataFrame, column: str, levels: list[str], n_boot: int, seed: int) -> pd.DataFrame:
    """Share of non-dark crops with a MediaPipe hand per level, with a person-cluster bootstrap 95 % CI."""
    frames = meta[~meta["excluded_dark"]]
    persons = sorted(frames["participant_id"].unique())
    rows = []
    for level in levels:
        sub = frames[frames[column] == level]
        found = sub.groupby("participant_id")["mediapipe_found"].sum().reindex(persons, fill_value=0).to_numpy(float)
        n = sub.groupby("participant_id").size().reindex(persons, fill_value=0).to_numpy(float)
        idx = bootstrap_indices(len(persons), n_boot, seed)
        totals = n[idx].sum(1)
        boot = np.divide(found[idx].sum(1), totals, out=np.full(len(idx), np.nan), where=totals > 0)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rows.append({column: level, "n_frames": int(n.sum()), "coverage": found.sum() / n.sum(), "ci_low": lo,
                     "ci_high": hi})  # fmt: skip
    return pd.DataFrame(rows)


def f1_by_level_ci(d: pd.DataFrame, model: str, column: str, levels: list[str], n_boot: int, seed: int,
                   classes: list[str]) -> pd.DataFrame:  # fmt: skip
    """Seed-mean macro-F1 per level with a person-cluster bootstrap CI (same resampled persons for every seed)."""
    runs = runs_of(d, model)
    persons = sorted(runs[0]["participant_id"].unique())
    rows = []
    for level in levels:
        counts = [person_counts(g[g[column] == level], persons, classes) for g in runs]
        idx = bootstrap_indices(len(persons), n_boot, seed)
        boot = np.mean([f1_from_counts(c[idx].sum(1)) for c in counts], axis=0)
        point = np.mean([f1_from_counts(c.sum(0)) for c in counts])
        lo, hi = percentile_ci(boot)
        rows.append({column: level, "macro_f1": point, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


# --- figures ---------------------------------------------------------------------------------------
# Every visible string comes from config.yaml -> evaluation.article.labels; this code holds no caption text.
# Numbers on the figures use format_number (decimal comma, typographic minus, no-break space for thousands).

GREYS = ["#000000", "#404040", "#7a7a7a", "#a8a8a8"]
FIGURE_WIDTH_IN = 6.3  # 16 cm
NBSP = " "
MINUS = "−"


def format_number(value: float, decimals: int = 0) -> str:
    """Decimal comma, typographic minus and a no-break space between thousands, e.g. -1234.5 -> '−1 234,5'."""
    rounded = round(float(value), decimals)
    text = f"{abs(rounded):,.{decimals}f}".replace(",", NBSP).replace(".", ",")
    return f"{MINUS}{text}" if rounded < 0 else text


def tick_decimals(locs: Any, max_decimals: int = 4) -> int:
    """Fewest decimals that represent every tick location exactly."""
    locs = np.asarray(locs, dtype=float)
    for decimals in range(max_decimals + 1):
        if np.all(np.abs(np.round(locs, decimals) - locs) < 1e-9):
            return decimals
    return max_decimals


def comma_formatter() -> Any:
    from matplotlib.ticker import Formatter

    class CommaFormatter(Formatter):
        decimals = 0

        def set_locs(self, locs: Any) -> None:
            super().set_locs(locs)
            self.decimals = tick_decimals(locs)

        def __call__(self, x: float, pos: int | None = None) -> str:
            return format_number(x, self.decimals)

    return CommaFormatter()


def apply_number_format(ax: Any, axes: str = "xy") -> None:
    if "x" in axes:
        ax.xaxis.set_major_formatter(comma_formatter())
    if "y" in axes:
        ax.yaxis.set_major_formatter(comma_formatter())


def setup_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # DejaVu Serif is the Cyrillic-capable fallback. "standard" bbox keeps the exact 16 cm width; the
    # constrained layout keeps every label and the legend inside the figure.
    rc = {
        "font.family": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.unicode_minus": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "standard",
        "figure.constrained_layout.use": True,
    }
    plt.rcParams.update(rc)
    return plt


def series_label(model: str, labels: dict[str, Any]) -> str:
    """Legend label of a model: exact model id first (B), else its 'A_<classifier>' family prefix."""
    series = labels["series"]
    if model in series:
        return series[model]
    family = next((key for key in series if model.startswith(key + "_")), None)
    if family is None:
        raise KeyError(f"no legend label for {model!r} in evaluation.article.labels.series")
    return series[family]


def level_label(column: str, level: str, labels: dict[str, Any]) -> str:
    return labels.get(column, {}).get(level, level)


def wrap_label(text: str, width: int = 45) -> str:
    """Break a long axis label over lines (wording unchanged)."""
    return textwrap.fill(text, width=width, break_long_words=False)


def legend_below(ax: Any, handles: list[Any], names: list[str], ncol: int) -> None:
    """Figure legend below the axes (constrained layout reserves the space), so it never covers data."""
    ax.figure.legend(handles, names, loc="outside lower center", ncol=ncol, frameon=False)


def ci_handle(labels: dict[str, Any]) -> tuple[Any, str]:
    """Legend entry for the error bars (black whisker with caps)."""
    from matplotlib.lines import Line2D

    return Line2D([], [], color="black", marker="|", markersize=8, linestyle="-", linewidth=1), labels["ci"]


def figure_texts(fig: Any) -> list[str]:
    """Every visible non-empty text on the figure (axis labels, ticks, legends, annotations, titles)."""
    from matplotlib.text import Text

    fig.canvas.draw()
    texts = [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    return list(dict.fromkeys(texts))


def figure_titles(fig: Any) -> list[str]:
    titles = [ax.get_title(loc=loc) for ax in fig.axes for loc in ("left", "center", "right")]
    if fig._suptitle is not None:
        titles.append(fig._suptitle.get_text())
    return [t for t in titles if t]


def save_figure(fig: Any, path: Path, dpi: int) -> dict[str, list[str]]:
    """Save and close; returns the figure's texts and titles (for the label report and the tests)."""
    plt = setup_matplotlib()
    report = {"texts": figure_texts(fig), "titles": figure_titles(fig)}
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return report


def add_panel_labels(axes: list[Any], labels: dict[str, Any]) -> None:
    """Cyrillic panel letters (labels.panels) for figures with several panels; nothing for a single panel."""
    if len(axes) < 2:
        return
    for ax, letter in zip(axes, labels["panels"]):
        ax.text(-0.08, 1.02, letter, transform=ax.transAxes, ha="right", va="bottom", fontsize=9)


def fig_coverage(cov: pd.DataFrame, column: str, labels: dict[str, Any]) -> Any:
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 3.2))
    x = np.arange(len(cov))
    pct, lo, hi = cov["coverage"] * 100, cov["ci_low"] * 100, cov["ci_high"] * 100
    bars = ax.bar(x, pct, color="#d9d9d9", edgecolor="black", linewidth=0.8, width=0.55)
    for bar, hatch in zip(bars, itertools.cycle(["", "//", "..", "xx"])):
        bar.set_hatch(hatch)
    ax.errorbar(x, pct, yerr=[pct - lo, hi - pct], fmt="none", ecolor="black", capsize=4, linewidth=1)
    for xi, value in zip(x, pct):
        ax.text(xi, 2, format_number(value, 1), ha="center", va="bottom", fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})  # fmt: skip
    ticks = [f"{level_label(column, lv, labels)}\n{labels['count'].format(n=format_number(n))}"
             for lv, n in zip(cov[column], cov["n_frames"])]  # fmt: skip
    ax.set_xticks(x, ticks)
    ax.set_ylim(0, 100)
    ax.set_ylabel(wrap_label(labels["axis"]["detector_coverage"], 34))
    ax.set_xlabel(labels["axis"][column])
    apply_number_format(ax, "y")
    handle, text = ci_handle(labels)
    legend_below(ax, [handle], [text], ncol=1)
    return fig


MODEL_STYLES = {
    # model prefix -> (colour, linestyle, marker, filled, linewidth); markers and line styles differ for every
    # series, so the figure stays readable in black and white.
    "A_knn": (GREYS[0], "-", "o", True, 1.6),
    "A_svm": (GREYS[1], "--", "s", True, 1.2),
    "A_random_forest": (GREYS[2], ":", "^", True, 1.2),
    "B_mobilenet_v2_finetune": (GREYS[0], "-.", "D", False, 1.6),
    "B_resnet50_finetune": (GREYS[1], (0, (5, 1, 1, 1, 1, 1)), "v", False, 1.2),
    "B_mobilenet_v2_frozen": (GREYS[3], "-.", "d", False, 0.9),
    "B_resnet50_frozen": (GREYS[3], (0, (5, 1, 1, 1, 1, 1)), "x", False, 0.9),
}


def style_for(model: str) -> tuple[Any, ...]:
    for prefix, style in MODEL_STYLES.items():
        if model.startswith(prefix):
            return style
    return (GREYS[2], "-", ".", True, 1.0)


def fig_f1_by_level(table: pd.DataFrame, cis: dict[str, pd.DataFrame], column: str, levels: list[str],
                    labels: dict[str, Any]) -> Any:  # fmt: skip
    plt = setup_matplotlib()
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 3.9))
    models = table["model"].tolist()
    x = np.arange(len(levels))
    offsets = np.linspace(-0.18, 0.18, len(models))
    for model, offset in zip(models, offsets):
        colour, linestyle, marker, filled, width = style_for(model)
        values = table.set_index("model").loc[model, levels].to_numpy(dtype=float)
        ax.plot(x + offset, values, color=colour, linestyle=linestyle, marker=marker, linewidth=width,
                markersize=5, markerfacecolor=colour if filled else "white", markeredgecolor=colour,
                label=series_label(model, labels))  # fmt: skip
        if model in cis:
            ci = cis[model].set_index(column).loc[levels]
            ax.errorbar(x + offset, ci["macro_f1"], yerr=[ci["macro_f1"] - ci["ci_low"], ci["ci_high"] - ci["macro_f1"]],
                        fmt="none", ecolor=colour, capsize=3, linewidth=0.9)  # fmt: skip
    ax.set_xticks(x, [level_label(column, lv, labels) for lv in levels])
    ax.set_xlabel(labels["axis"][column])
    ax.set_ylabel(wrap_label(labels["axis"]["macro_f1_with_failures"], 34))
    low = float(np.nanmin(table[levels].to_numpy(dtype=float)))
    ax.set_ylim(min(0.5, np.floor(low * 10) / 10), 1.0)
    apply_number_format(ax, "y")
    # Legend below the axes: approach A in the first column, approach B in the second, the CI entry last.
    handles, names = ax.get_legend_handles_labels()
    a_items = [(h, n) for h, n, m in zip(handles, names, models) if m.startswith("A_")]
    b_items = [(h, n) for h, n, m in sorted(zip(handles, names, models), key=lambda t: t[2].endswith("_frozen"))
               if not m.startswith("A_")]  # fmt: skip
    a_items.append(ci_handle(labels))
    blank = (Line2D([], [], linestyle="none"), "")
    a_items += [blank] * (len(b_items) - len(a_items))
    b_items += [blank] * (len(a_items) - len(b_items))
    ordered = a_items + b_items
    legend_below(ax, [h for h, _ in ordered], [n for _, n in ordered], ncol=2)
    return fig


def fig_per_person(primary: Primary, display: dict[str, int], labels: dict[str, Any], classes: list[str]) -> Any:
    """Per-person macro-F1 of the primary pair; persons are shown by their display number (1..n), never by code."""
    plt = setup_matplotlib()
    persons = sorted(primary.persons, key=lambda p: display[p])
    f1_a = [macro_f1(primary.a[primary.a["participant_id"] == p], classes) for p in persons]
    f1_b = [macro_f1(primary.b[primary.b["participant_id"] == p], classes) for p in persons]
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 0.3 * len(persons) + 1.0))
    y = np.arange(len(persons))[::-1]
    for yi, a_val, b_val in zip(y, f1_a, f1_b):
        ax.plot([a_val, b_val], [yi, yi], color=GREYS[2], linewidth=1, zorder=1)
    a_model, b_model = primary.table["a_model"].iloc[0], primary.table["b_model"].iloc[0]
    ax.scatter(f1_a, y, marker="o", s=36, facecolor="white", edgecolor="black", zorder=2,
               label=series_label(a_model, labels))  # fmt: skip
    ax.scatter(f1_b, y, marker="s", s=32, facecolor="black", edgecolor="black", zorder=3,
               label=series_label(b_model, labels))  # fmt: skip
    ax.set_yticks(y, [format_number(display[p]) for p in persons])
    ax.set_xlabel(labels["axis"]["macro_f1"])
    ax.set_ylabel(labels["axis"]["participant"])
    ax.set_xlim(np.floor((min(min(f1_a), min(f1_b)) - 0.02) * 20) / 20, 1.0)
    apply_number_format(ax, "x")
    handles, names = ax.get_legend_handles_labels()
    legend_below(ax, handles, names, ncol=2)
    return fig


def fig_primary_difference(primary: Primary, clips: ClipLevel, by_level: pd.DataFrame, column: str,
                           levels: list[str], labels: dict[str, Any]) -> Any:  # fmt: skip
    """B - A in percentage points: all frames (macro-F1), clips (accuracy) and every lighting level."""
    plt = setup_matplotlib()
    rows_cfg = labels["difference_rows"]
    level_rows = by_level.set_index(column).loc[levels]
    rows = [(rows_cfg["frames"], primary.diff, *primary.boot_diff_ci, "o", "black"),
            (rows_cfg["clips"], clips.diff, *clips.ci, "s", "black")]  # fmt: skip
    rows += [(labels[f"{column}_rows"][lv], r["diff_B_minus_A"], r["ci_low"], r["ci_high"], "D", "white")
             for lv, r in level_rows.iterrows()]  # fmt: skip
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 0.36 * len(rows) + 1.0))
    y = np.arange(len(rows))[::-1].astype(float)
    y[2:] -= 0.5  # gap between the overall rows and the per-level rows
    for yi, (_label, value, lo, hi, marker, face) in zip(y, rows):
        value, lo, hi = 100 * value, 100 * lo, 100 * hi  # percentage points
        ax.errorbar(value, yi, xerr=[[value - lo], [hi - value]], fmt=marker, color="black", markerfacecolor=face,
                    markersize=6, capsize=3, linewidth=1)  # fmt: skip
    ax.axvline(0, color=GREYS[2], linestyle="--", linewidth=0.8)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel(labels["axis"]["difference"])
    apply_number_format(ax, "x")
    handle, text = ci_handle(labels)
    legend_below(ax, [handle], [text], ncol=1)
    return fig


# --- orchestration ------------------------------------------------------------------------------------


def outputs_are_fresh(inputs: list[Path], outputs: list[Path]) -> bool:
    if not all(p.is_file() for p in outputs):
        return False
    existing = [p for p in inputs if p.is_file()]
    return bool(existing) and min(p.stat().st_mtime for p in outputs) > max(p.stat().st_mtime for p in existing)


def input_paths(config: dict[str, Any], config_path: Path) -> list[Path]:
    cnn_dir = Path(config["models"]["cnn"]["predictions_dir"])
    return [
        Path(config["models"]["classical"]["predictions_csv"]),
        Path(config["models"]["classical"]["params_table"]),
        Path(config["models"]["cnn"]["timing_table"]),
        Path(config["own_data"]["interim_dir"]) / "frames_all.csv",
        Path(config["crop"]["output_dir"]) / "crops_all.csv",
        Path(config["landmarks_on_crops"]["output_csv"]),
        Path(config["folds"]["outer_csv"]),
        config_path,
        *sorted(p for p in cnn_dir.glob("*.csv") if RUN_FILE_RE.match(p.name)),
    ]


def output_paths(out_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    tables = {name: out_dir / "tables" / f"{name}.csv" for name in TABLE_NAMES}
    figures = {name: out_dir / "figures" / f"{name}.png" for name in FIGURE_NAMES}
    return tables, figures


def run_analysis(config: dict[str, Any], out_dir: Path) -> dict[str, dict[str, list[str]]]:
    """Write every table and figure; returns {figure name: {"texts": [...], "titles": [...]}}."""
    cfg = config["evaluation"]["article"]
    classes = list(config["gesture_classes"])
    cnn_cfg, cls_cfg = config["models"]["cnn"], config["models"]["classical"]
    classifiers = list(cls_cfg["classifiers"])
    labels = cfg["labels"]
    n_boot, seed, dpi = int(cfg["bootstrap_n"]), int(cfg["seed"]), int(cfg["figure_dpi"])

    params = pd.read_csv(cls_cfg["params_table"], dtype=str, keep_default_na=False)
    representatives = select_a_representatives(params, classifiers, len(config["folds"]["outer"]))
    for rep in representatives.itertuples(index=False):
        logger.info("A representative (C4): %s, mean inner macro-F1 %.6f over %d folds", rep.model_id,
                    rep.mean_inner_macro_f1, rep.n_folds)  # fmt: skip
    meta = load_meta(
        Path(config["own_data"]["interim_dir"]) / "frames_all.csv",
        Path(config["crop"]["output_dir"]) / "crops_all.csv",
        Path(config["landmarks_on_crops"]["output_csv"]),
        Path(config["folds"]["outer_csv"]),
    )
    predictions = load_predictions(Path(cls_cfg["predictions_csv"]), Path(cnn_cfg["predictions_dir"]),
                                   representatives, classes)  # fmt: skip
    d = build_analysis_table(predictions, meta)
    display = check_participant_display(cfg.get("participant_display"), d["participant_id"].unique())
    models = model_order(d, classifiers, list(cnn_cfg["backbones"]), list(cnn_cfg["regimes"]))
    logger.info("%d model(s), %d run(s), %d frames per run", len(models), d["run"].nunique(),
                len(d) // d["run"].nunique())  # fmt: skip

    tables, figures = output_paths(out_dir)
    t1 = pooled_table(d, models, classes)
    pooled = t1.set_index("model")["macro_f1_all"]
    out: dict[str, pd.DataFrame] = {"T1_pooled": t1}
    for column in GROUP_COLUMNS:
        out[f"T2_by_{column}"] = group_table(d, models, column, pooled, classes)
    primary = primary_contrast(d, cfg, classes)
    clips = clip_level(primary, cfg, classes)
    out["T3_by_person"] = add_participant_no(person_table(d, models, primary, clips, classes), display)
    out["T4_primary_contrast"] = primary.table
    out["T5_clip_level"] = clips.table
    out["T6_ece"] = ece_table(d, models, classes, int(cfg["ece_bins"]))
    out["T7_sensitivity_mirrored"] = sensitivity_table(d, models, classes)
    by_lighting = primary_by_group(primary, "lighting_level", cfg, classes)
    out["T8_primary_by_lighting"] = by_lighting
    timing_csv = Path(cnn_cfg["timing_table"])
    cnn_timing = pd.read_csv(timing_csv) if timing_csv.is_file() else None
    out["T9_timing_comparison"] = timing_table(d, representatives, params, cnn_timing)
    out["T10_seed_robustness"] = seed_table(d, cfg, classes)

    for name, table in out.items():
        tables[name].parent.mkdir(parents=True, exist_ok=True)
        table.round(6).to_csv(tables[name], index=False)
    logger.info("wrote %d tables to %s", len(out), tables["T1_pooled"].parent)

    levels = [lv for lv in cfg["lighting_order"] if lv in set(d["lighting_level"])]
    levels += sorted(set(d["lighting_level"]) - set(levels))
    ci_models = [cfg["primary"]["a_model"], cfg["primary"]["b_model"]]
    cis = {m: f1_by_level_ci(d, m, "lighting_level", levels, n_boot, seed, classes) for m in ci_models}
    coverage = coverage_by_level(meta, "lighting_level", levels, n_boot, seed)
    built = {
        "Fig2_detector_coverage_by_lighting": fig_coverage(coverage, "lighting_level", labels),
        "Fig3_macro_f1_by_lighting": fig_f1_by_level(
            out["T2_by_lighting_level"], cis, "lighting_level", levels, labels
        ),
        "Fig4_per_person": fig_per_person(primary, display, labels, classes),
        "Fig5_primary_difference": fig_primary_difference(
            primary, clips, by_lighting, "lighting_level", levels, labels
        ),
    }
    reports = {name: save_figure(fig, figures[name], dpi) for name, fig in built.items()}
    logger.info("wrote %d figures to %s", len(reports), figures["Fig2_detector_coverage_by_lighting"].parent)
    log_summary(out)
    return reports


def log_summary(out: dict[str, pd.DataFrame]) -> None:
    t1 = out["T1_pooled"].set_index("model")
    for model, row in t1.iterrows():
        logger.info("T1 %-32s macro-F1 all %.4f (coverage %.4f, %d run(s))", model, row["macro_f1_all"],
                    row["coverage"], row["n_runs"])  # fmt: skip
    for name in ("T4_primary_contrast", "T5_clip_level"):
        for row in out[name].itertuples(index=False):
            p_text = (f", p = {int(row.sign_flip_count)}/{int(row.sign_flip_total)}"
                      if pd.notna(row.sign_flip_count) else "")  # fmt: skip
            ci_text = f" [{row.ci_low:+.3f}, {row.ci_high:+.3f}]" if pd.notna(row.ci_low) else ""
            logger.info("%s %-30s %.4f%s%s", name[:2], row.metric, row.value, ci_text, p_text)
    for row in out["T8_primary_by_lighting"].itertuples(index=False):
        logger.info("T8 %-10s B - A %+.3f [%+.3f, %+.3f]", row.lighting_level, row.diff_B_minus_A, row.ci_low,
                    row.ci_high)  # fmt: skip


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Article comparison of approaches A and B (tables and figures).")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument("--output-dir", type=str, default=None, help="Default: evaluation.article.output_dir")
    parser.add_argument("--force", action="store_true", help="Rebuild even if every output is up to date.")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser(config_path).parse_args(argv)
    config = load_config(args.config)
    out_dir = Path(args.output_dir or config["evaluation"]["article"]["output_dir"])
    tables, figures = output_paths(out_dir)
    if not args.force and outputs_are_fresh(input_paths(config, Path(args.config)),
                                            [*tables.values(), *figures.values()]):  # fmt: skip
        logger.info("%s is up to date; skipping (use --force to rebuild)", out_dir)
        return
    run_analysis(config, out_dir)


if __name__ == "__main__":
    main()
