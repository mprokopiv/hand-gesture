"""Unit tests for the article A-vs-B comparison (hand_track.evaluation.compare_ab).

Synthetic data only: 4 persons (one per outer fold), 2 lighting levels, 4
gestures x 2 clips x 5 frames, some dark frames and some frames without a
detected hand; three A families and two B models with two seeds each. The
bootstrap is small to keep the suite fast. No network, no real data.
"""

from pathlib import Path

import re

import numpy as np
import pandas as pd
import pytest
import yaml

from hand_track.evaluation import compare_ab as ca
from tests._timing import age_files

CLASSES = ["fist", "open_palm", "one_finger", "two_fingers"]
PROBA = [f"p_{c}" for c in CLASSES]
PERSONS = {"P01": "F1", "P02": "F2", "P03": "F3", "P04": "F4"}
# Same caption dictionary as config.yaml -> evaluation.article.labels (the code must take every caption from it).
LABELS = {
    "terms": {"roi": "область кисті", "image": "зображення", "clip": "відеофрагмент", "hand": "кисть",
              "approach_a": "підхід A (ключові точки)", "approach_b": "підхід B (ЗНМ)", "geom": "геометричні ознаки",
              "finetune": "донавчання", "frozen": "заморожена основа", "training_run": "реалізація навчання",
              "participant_code": "код учасника"},
    "series": {"A_knn": "Підхід A, kNN", "A_svm": "Підхід A, SVM", "A_random_forest": "Підхід A, RF",
               "B_mobilenet_v2_finetune": "Підхід B, MobileNetV2 (донавчання)",
               "B_resnet50_finetune": "Підхід B, ResNet50 (донавчання)",
               "B_mobilenet_v2_frozen": "Підхід B, MobileNetV2 (заморожена основа)",
               "B_resnet50_frozen": "Підхід B, ResNet50 (заморожена основа)"},
    "axis": {"lighting_level": "Умови освітлення", "background": "Фон", "distance_class": "Відстань",
             "detector_coverage": "Частка зображень області кисті, на яких виявлено кисть, %",
             "macro_f1": "Макроусереднена F1-міра",
             "macro_f1_with_failures": "Макроусереднена F1-міра (відмова детектора = помилка)",
             "participant": "Номер учасника", "difference": "Різниця показників якості (B − A), п. п."},
    "ci": "95 % ДІ", "count": "n = {n}", "panels": ["а)", "б)", "в)", "г)"],
    "difference_rows": {"frames": "Усі зображення", "clips": "Відеофрагменти"},
    "lighting_level": {"normal": "нормальне", "bright": "яскраве", "low": "знижене", "backlit": "контрове"},
    "lighting_level_rows": {"normal": "Нормальне освітлення", "bright": "Яскраве освітлення",
                            "low": "Знижене освітлення", "backlit": "Контрове освітлення"},
    "background": {"plain": "однорідний", "cluttered": "складний"},
    "distance_class": {"near": "близько", "far": "далеко"},
}  # fmt: skip
CYRILLIC = re.compile(r"[Ѐ-ӿ]")
FORBIDDEN = ["кроп", "кліп", "фото", "знайдено руку", "seed"]


def frames(rows: list[tuple[str, str, str, bool, str]]) -> pd.DataFrame:
    """(participant_id, clip_id, gesture, has_prediction, pred) rows with one-hot probabilities."""
    df = pd.DataFrame(rows, columns=["participant_id", "clip_id", "gesture", "has_prediction", "pred"])
    for c in CLASSES:
        df[f"p_{c}"] = np.where(df["has_prediction"], (df["pred"] == c).astype(float), np.nan)
    df["pred"] = df["pred"].where(df["has_prediction"], "")
    return df


# --- metric definitions -------------------------------------------------------------------------


def test_undetected_frames_lower_macro_f1() -> None:
    df = frames([("P01", "c1", g, True, g) for g in CLASSES] + [("P01", "c2", "fist", False, ""),
                                                                ("P01", "c3", "open_palm", False, "")])  # fmt: skip
    detected = ca.macro_f1(df[df["has_prediction"]], CLASSES)
    everything = ca.macro_f1(df, CLASSES)
    assert detected == pytest.approx(1.0)
    assert everything < detected
    # fist: tp 1, fn 1 -> F1 2/3; open_palm the same; the other two classes stay 1; "none" is not averaged
    assert everything == pytest.approx((2 / 3 + 2 / 3 + 1 + 1) / 4)


def test_f1_from_counts_is_vectorized() -> None:
    counts = np.array([[[1, 0, 1], [0, 0, 0], [2, 1, 0], [0, 1, 1]]], dtype=float)
    assert ca.f1_from_counts(counts)[0] == pytest.approx(ca.f1_from_counts(counts[0]))


@pytest.mark.parametrize("n", [3, 5, 9])
def test_sign_flip_all_same_sign(n: int) -> None:
    count, total, p = ca.sign_flip_test(np.linspace(0.01, 0.05, n))
    assert (count, total) == (2, 2**n) and p == pytest.approx(2 / 2**n)
    count_neg, _, _ = ca.sign_flip_test(-np.linspace(0.01, 0.05, n))
    assert count_neg == 2


def test_sign_flip_symmetric_differences_give_p_one() -> None:
    _, _, p = ca.sign_flip_test(np.array([0.1, -0.1, 0.2, -0.2]))
    assert p == 1.0


def test_bootstrap_is_deterministic() -> None:
    a = ca.bootstrap_indices(9, 500, 42)
    assert np.array_equal(a, ca.bootstrap_indices(9, 500, 42))
    assert not np.array_equal(a, ca.bootstrap_indices(9, 500, 43))
    assert a.shape == (500, 9) and a.min() >= 0 and a.max() <= 8


def test_clip_key_includes_participant() -> None:
    """Regression: clip ids repeat across persons; merging them would mix two persons' frames into one clip."""
    df = frames(
        [("P01", "E1_fist_c0", "fist", True, "fist")] * 5 + [("P02", "E1_fist_c0", "fist", True, "open_palm")] * 5
    )
    clips = ca.clip_predictions(df, CLASSES)
    assert len(clips) == 2
    assert clips.loc[("P01", "E1_fist_c0"), "pred"] == "fist"
    assert clips.loc[("P02", "E1_fist_c0"), "pred"] == "open_palm"


def test_clip_rule_tie_and_clip_without_prediction() -> None:
    df = frames([("P01", "tie", "open_palm", True, "open_palm"), ("P01", "tie", "open_palm", True, "fist"),
                 ("P01", "tie", "open_palm", False, ""),  # does not vote
                 ("P01", "none", "fist", False, ""), ("P01", "none", "fist", False, "")])  # fmt: skip
    clips = ca.clip_predictions(df, CLASSES)
    assert clips.loc[("P01", "tie"), "pred"] == "fist"  # 0.5 / 0.5 tie -> lowest class index
    assert clips.loc[("P01", "none"), "pred"] == "none"  # no predicted frame -> error
    assert (clips["pred"] == clips["true"]).sum() == 0


def test_clip_rule_uses_mean_probabilities() -> None:
    df = frames([("P01", "c", "fist", True, "fist")] * 2 + [("P01", "c", "fist", True, "one_finger")] * 3)
    df.loc[:1, PROBA] = [0.9, 0.1, 0.0, 0.0]
    df.loc[2:, PROBA] = [0.4, 0.0, 0.6, 0.0]
    assert ca.clip_predictions(df, CLASSES).loc[("P01", "c"), "pred"] == "fist"  # mean 0.6 vs 0.36


def test_representative_is_chosen_by_inner_validation() -> None:
    params = pd.DataFrame([
        {"feature_set": fs, "pca": pca, "classifier": "knn", "outer_fold": f, "train_fraction": "1.0",
         "inner_macro_f1": score}
        for fs, pca, score in [("N0", "none", 0.95), ("GEOM", "none", 0.90)] for f in ["F1", "F2"]
    ] + [{"feature_set": "N2", "pca": "none", "classifier": "knn", "outer_fold": "F1", "train_fraction": "1.0",
          "inner_macro_f1": 0.99}])  # fmt: skip
    best = ca.select_a_representatives(params, ["knn"], n_folds=2)
    assert best["model_id"].tolist() == ["A_knn_N0_pcanone"]  # N2 is incomplete (one fold only)
    assert best["mean_inner_macro_f1"].iloc[0] == pytest.approx(0.95)


def test_series_label_from_dictionary() -> None:
    assert ca.series_label("A_random_forest_GEOM_pca0.95", LABELS) == "Підхід A, RF"
    assert ca.series_label("A_knn_N0_pcanone", LABELS) == "Підхід A, kNN"
    assert ca.series_label("B_mobilenet_v2_finetune", LABELS) == "Підхід B, MobileNetV2 (донавчання)"
    with pytest.raises(KeyError):
        ca.series_label("B_unknown_finetune", LABELS)


@pytest.mark.parametrize(
    ("value", "decimals", "expected"),
    [(0.8739, 2, "0,87"), (-4.25, 1, "−4,2"), (1356, 0, "1 356"), (1234567.891, 2, "1 234 567,89"),
     (-0.0001, 2, "0,00"), (100, 0, "100")],
)  # fmt: skip
def test_format_number_decimal_comma(value: float, decimals: int, expected: str) -> None:
    assert ca.format_number(value, decimals) == expected


def test_tick_decimals() -> None:
    assert ca.tick_decimals([0.0, 0.2, 0.4]) == 1
    assert ca.tick_decimals([0.65, 0.7, 0.75]) == 2
    assert ca.tick_decimals([-10, 0, 10]) == 0


def test_plotting_code_has_no_hardcoded_cyrillic() -> None:
    """(a) every caption comes from evaluation.article.labels: the module source holds no Cyrillic text."""
    source = Path(ca.__file__).read_text(encoding="utf-8")
    assert not CYRILLIC.search(source), CYRILLIC.findall(source)[:10]


# --- end to end ------------------------------------------------------------------------------------


def write_inputs(tmp_path: Path) -> Path:
    """All stage outputs compare_ab reads, plus a config; returns the config path."""
    rng = np.random.default_rng(0)
    rows = []
    for person, fold in PERSONS.items():
        for lighting in ("normal", "low"):
            for gesture in CLASSES:
                for clip in range(2):
                    for f in range(5):
                        rows.append({"frame_id": f"{person}_{lighting}_{gesture}_c{clip}_f{f}", "participant_id": person,
                                     "outer_fold": fold, "clip_id": f"E_{lighting}_{gesture}_c{clip}",
                                     "gesture": gesture, "hand": "right" if clip == 0 else "left",
                                     "lighting_level": lighting, "background": "plain" if f < 3 else "cluttered",
                                     "distance_class": "near" if clip == 0 else "far"})  # fmt: skip
    meta = pd.DataFrame(rows)
    meta["excluded_dark"] = np.arange(len(meta)) % 37 == 0
    meta["mirrored_fix"] = (meta["participant_id"] == "P01") & (meta["hand"] == "left")
    meta["found"] = ~((meta["lighting_level"] == "low") & (rng.random(len(meta)) < 0.4))
    meta["time_ms"] = rng.uniform(20, 40, len(meta)).round(3)

    own, crops, marks, processed, pred_dir, tables = (tmp_path / d for d in
                                                       ("own", "crops", "marks", "processed", "cnn", "tables"))  # fmt: skip
    for d in (own, crops, marks, processed, pred_dir, tables):
        d.mkdir()
    meta[["frame_id", "participant_id", "clip_id", "gesture", "hand", "lighting_level", "background",
          "distance_class"]].to_csv(own / "frames_all.csv", index=False)  # fmt: skip
    meta[["frame_id", "participant_id", "excluded_dark", "mirrored_fix"]].to_csv(crops / "crops_all.csv", index=False)
    meta[["frame_id", "participant_id", "found", "time_ms"]].to_csv(marks / "landmarks.csv", index=False)
    meta.assign(train_only=False)[["frame_id", "participant_id", "outer_fold", "excluded_dark", "train_only"]].to_csv(
        processed / "folds_outer.csv", index=False
    )
    test = meta[~meta["excluded_dark"]]

    def predict(frame: pd.DataFrame, accuracy: float, gen: np.random.Generator) -> np.ndarray:
        proba = gen.dirichlet(np.ones(4), len(frame)) * 0.5
        right = gen.random(len(frame)) < accuracy
        target = np.where(right, [CLASSES.index(g) for g in frame["gesture"]], gen.integers(0, 4, len(frame)))
        proba[np.arange(len(frame)), target] += 0.5
        return proba

    keys = ["frame_id", "participant_id", "outer_fold", "clip_id", "gesture"]
    a_parts, param_rows = [], []
    # knn N0: best inner score but worse test accuracy than knn GEOM -> N0 must still be the representative
    a_configs = [("knn", "N0", "none", 0.97, 0.70), ("knn", "GEOM", "none", 0.95, 0.99),
                 ("svm", "GEOM", "0.95", 0.96, 0.85), ("random_forest", "GEOM", "0.95", 0.94, 0.85)]  # fmt: skip
    for i, (clf, fs, pca, inner, accuracy) in enumerate(a_configs):
        proba = predict(test, accuracy, np.random.default_rng(i))
        has = test["found"].to_numpy()
        part = test[keys].assign(feature_set=fs, pca=pca, classifier=clf, train_fraction=1.0, has_prediction=has)
        part["pred"] = np.where(has, np.array(CLASSES)[proba.argmax(1)], "")
        part[PROBA] = np.where(has[:, None], proba, np.nan)
        a_parts.append(part)
        for fold in PERSONS.values():
            param_rows.append({"feature_set": fs, "pca": pca, "classifier": clf, "outer_fold": fold,
                               "train_fraction": 1.0, "params": "{}", "inner_macro_f1": inner,
                               "n_train_frames": 100, "predict_ms_per_frame": 0.02})  # fmt: skip
    pd.concat(a_parts).to_csv(processed / "classical_predictions.csv", index=False)
    pd.DataFrame(param_rows).to_csv(tables / "classical_selected_params.csv", index=False)

    for regime, accuracy in (("finetune", 0.9), ("frozen", 0.6)):
        for seed in (42, 43):
            for person, fold in PERSONS.items():
                frame = test[test["participant_id"] == person]
                proba = predict(frame, accuracy, np.random.default_rng(seed * 10 + int(person[1:])))
                part = frame[keys].assign(feature_set="mobilenet_v2", pca="none", classifier=regime,
                                          train_fraction=1.0, has_prediction=True)  # fmt: skip
                part["pred"] = np.array(CLASSES)[proba.argmax(1)]
                part[PROBA] = proba
                part["seed"] = seed
                part.to_csv(pred_dir / f"mobilenet_v2_{regime}_s{seed}_{fold}.csv", index=False)
    pd.DataFrame([{"backbone": "mobilenet_v2", "regime": r, "device": d, "device_name": d.upper(), "n_frames": 10,
                   "warmup": 2, "median_ms": ms, "mean_ms": ms, "p90_ms": ms, "torch_threads": 4}
                  for r in ("frozen", "finetune") for d, ms in (("cuda", 11.0), ("cpu", 25.0))]).to_csv(
        tables / "cnn_timing.csv", index=False)  # fmt: skip

    t = tmp_path.as_posix()
    config = tmp_path / "config.yaml"
    settings = {
        "gesture_classes": CLASSES,
        "own_data": {"interim_dir": f"{t}/own"},
        "crop": {"output_dir": f"{t}/crops"},
        "landmarks_on_crops": {"output_csv": f"{t}/marks/landmarks.csv"},
        "folds": {"outer": {f: [p] for p, f in PERSONS.items()}, "outer_csv": f"{t}/processed/folds_outer.csv"},
        "models": {
            "classical": {
                "classifiers": {"knn": {}, "svm": {}, "random_forest": {}},
                "predictions_csv": f"{t}/processed/classical_predictions.csv",
                "params_table": f"{t}/tables/classical_selected_params.csv",
            },
            "cnn": {
                "backbones": ["mobilenet_v2", "resnet50"],
                "regimes": ["frozen", "finetune"],
                "predictions_dir": f"{t}/cnn",
                "timing_table": f"{t}/tables/cnn_timing.csv",
            },
        },
        "evaluation": {
            "article": {
                "output_dir": f"{t}/article",
                "bootstrap_n": 200,
                "seed": 42,
                "ece_bins": 10,
                "figure_dpi": 60,
                "primary": {"a_model": "A_knn_N0_pcanone", "b_model": "B_mobilenet_v2_finetune", "b_seed": 42},
                "lighting_order": ["normal", "bright", "low", "backlit"],
                "participant_display": {p: i for i, p in enumerate(sorted(PERSONS), start=1)},
                "labels": LABELS,
            }
        },
    }
    config.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return config


def all_inputs(tmp_path: Path, config: Path) -> list[Path]:
    return [p for p in tmp_path.rglob("*") if p.is_file()] + [config]


def test_main_writes_tables_and_figures(tmp_path: Path) -> None:
    config = write_inputs(tmp_path)
    ca.main(argv=["--config", str(config)])
    tables, figures = ca.output_paths(tmp_path / "article")
    for path in [*tables.values(), *figures.values()]:
        assert path.is_file() and path.stat().st_size > 0, path
    with open(figures["Fig2_detector_coverage_by_lighting"], "rb") as fh:
        assert fh.read(8) == b"\x89PNG\r\n\x1a\n"

    t1 = pd.read_csv(tables["T1_pooled"]).set_index("model")
    # knn N0 has the higher inner score but the lower test accuracy: it is still the representative (C4)
    assert list(t1.index) == ["A_knn_N0_pcanone", "A_svm_GEOM_pca0.95", "A_random_forest_GEOM_pca0.95",
                              "B_mobilenet_v2_frozen", "B_mobilenet_v2_finetune"]  # fmt: skip
    n_test = int((~pd.read_csv(tmp_path / "crops" / "crops_all.csv")["excluded_dark"]).sum())
    assert set(t1["n_frames"]) == {n_test}
    assert t1.loc["B_mobilenet_v2_finetune", "n_runs"] == 2 and t1.loc["B_mobilenet_v2_finetune", "coverage"] == 1
    a = t1.loc["A_knn_N0_pcanone"]
    assert a["coverage"] < 1 and a["macro_f1_all"] < a["macro_f1_detected"]

    t4 = pd.read_csv(tables["T4_primary_contrast"]).set_index("metric")
    diff = t4.loc["diff_B_minus_A"]
    expected_diff = t4.loc["macro_f1_all_B", "value"] - t4.loc["macro_f1_all_A", "value"]
    assert diff["value"] == pytest.approx(expected_diff, abs=2e-6)  # tables are rounded to 6 decimals
    assert diff["ci_low"] <= diff["value"] <= diff["ci_high"]
    assert diff["sign_flip_total"] == 2 ** len(PERSONS) and 0 < diff["p_value"] <= 1
    t5 = pd.read_csv(tables["T5_clip_level"]).set_index("metric")
    assert t5.loc["clip_accuracy_A", "n_units"] == len(PERSONS) * 2 * 4 * 2  # clips keyed by person
    assert "descriptive" in t5.loc["mcnemar_p_descriptive", "note"]
    t9 = pd.read_csv(tables["T9_timing_comparison"])
    assert set(t9["approach"]) == {"A", "B"} and set(t9.loc[t9["approach"] == "B", "device"]) == {"cuda", "cpu"}
    t10 = pd.read_csv(tables["T10_seed_robustness"])
    assert t10["seed"].tolist() == [42, 43]
    t7 = pd.read_csv(tables["T7_sensitivity_mirrored"])
    assert (t7["n_frames_kept"] < t7["n_frames_all"]).all()


def label_words(labels: object) -> set[str]:
    """Every word that occurs anywhere in the caption dictionary."""
    if isinstance(labels, dict):
        return set().union(*(label_words(v) for v in labels.values()))
    if isinstance(labels, list):
        return set().union(*(label_words(v) for v in labels))
    return set(re.findall(r"[^\W\d_]+", str(labels).lower()))


@pytest.fixture(scope="module")
def figure_reports(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, list[str]]]:
    tmp_path = tmp_path_factory.mktemp("figures")
    config = write_inputs(tmp_path)
    return ca.run_analysis(ca.load_config(config), tmp_path / "article")


def test_figure_captions_come_from_dictionary(figure_reports: dict) -> None:
    """(a) every word of every caption on the figures exists in the label dictionary."""
    allowed = label_words(LABELS)
    assert set(figure_reports) == set(ca.FIGURE_NAMES)
    for name, report in figure_reports.items():
        for text in report["texts"]:
            if CYRILLIC.search(text):
                words = set(re.findall(r"[^\W\d_]+", text.lower()))
                assert words <= allowed, (name, text, words - allowed)


def test_figures_contain_no_forbidden_words(figure_reports: dict) -> None:
    """(b) no forbidden wording in any caption."""
    for name, report in figure_reports.items():
        for text in report["texts"]:
            lowered = text.lower()
            assert not [w for w in FORBIDDEN if w in lowered], (name, text)


def test_figures_use_decimal_comma(figure_reports: dict) -> None:
    """(c) no number on any figure uses a point as the decimal separator."""
    for name, report in figure_reports.items():
        for text in report["texts"]:
            assert not re.search(r"\d\.\d", text), (name, text)
    texts = [t for report in figure_reports.values() for t in report["texts"]]
    assert any(re.search(r"\d,\d", t) for t in texts)  # decimal commas are really there


def test_figures_have_no_titles(figure_reports: dict) -> None:
    """(d) no axes title or suptitle."""
    assert all(report["titles"] == [] for report in figure_reports.values())


# --- participant display numbers (8) -------------------------------------------------------------

REAL_CODES = ["P11", "P03", "P07", "P01", "P09", "P05", "P04", "P08", "P06"]  # deliberately unsorted


def test_participant_display_is_a_bijection_onto_1_to_n() -> None:
    display = ca.build_participant_display(REAL_CODES)
    assert sorted(display) == sorted(REAL_CODES)
    assert sorted(display.values()) == list(range(1, 10))  # one-to-one onto 1..9, no gaps


def test_participant_display_follows_ascending_codes() -> None:
    display = ca.build_participant_display(REAL_CODES + ["P03"])  # duplicates do not matter
    assert display == {"P01": 1, "P03": 2, "P04": 3, "P05": 4, "P06": 5, "P07": 6, "P08": 7, "P09": 8, "P11": 9}
    codes_by_number = [code for code, _ in sorted(display.items(), key=lambda kv: kv[1])]
    assert codes_by_number == sorted(codes_by_number)


def test_tenth_participant_rebuilds_mapping_and_stale_constant_fails() -> None:
    constant = ca.build_participant_display(REAL_CODES)
    assert ca.check_participant_display(constant, REAL_CODES) == constant
    with_tenth = REAL_CODES + ["P02"]
    rebuilt = ca.build_participant_display(with_tenth)
    assert rebuilt["P02"] == 2 and rebuilt["P11"] == 10 and sorted(rebuilt.values()) == list(range(1, 11))
    with pytest.raises(ValueError, match="participant_display"):
        ca.check_participant_display(constant, with_tenth)
    with pytest.raises(ValueError, match="participant_display"):
        ca.check_participant_display(None, REAL_CODES)  # the constant is required


def test_stale_participant_display_stops_the_run(tmp_path: Path) -> None:
    """End to end: a constant that misses a participant of the (synthetic) data is an error."""
    config = write_inputs(tmp_path)
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    settings["evaluation"]["article"]["participant_display"] = {"P01": 1, "P02": 2, "P03": 3}  # P04 missing
    config.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="participant_display"):
        ca.main(argv=["--config", str(config), "--force"])


def test_figures_show_numbers_not_codes(figure_reports: dict) -> None:
    """No axis, legend or annotation text looks like a participant code; Fig4 ticks are 1..n in order."""
    for name, report in figure_reports.items():
        for text in report["texts"]:
            for line in text.splitlines():
                assert not re.match(r"^P\d+$", line.strip()), (name, text)
            assert not re.search(r"\bP\d+\b", text), (name, text)
    texts = figure_reports["Fig4_per_person"]["texts"]
    numbers = sorted(int(t) for t in texts if re.fullmatch(r"\d+", t))
    assert numbers == list(range(1, len(PERSONS) + 1))  # every number once, no gaps
    assert LABELS["axis"]["participant"] in texts
    assert not any("†" in t for r in figure_reports.values() for t in r["texts"])  # no dagger anywhere


def test_person_table_has_codes_and_numbers(tmp_path: Path) -> None:
    config = write_inputs(tmp_path)
    ca.main(argv=["--config", str(config)])
    t3 = pd.read_csv(tmp_path / "article" / "tables" / "T3_by_person.csv")
    assert list(t3.columns[:2]) == ["participant_id", "participant_no"]
    assert dict(zip(t3["participant_id"], t3["participant_no"])) == {p: i for i, p in enumerate(sorted(PERSONS), 1)}


def test_dark_frames_are_excluded(tmp_path: Path) -> None:
    config = write_inputs(tmp_path)
    cfg = ca.load_config(config)
    meta = ca.load_meta(tmp_path / "own" / "frames_all.csv", tmp_path / "crops" / "crops_all.csv",
                        tmp_path / "marks" / "landmarks.csv", tmp_path / "processed" / "folds_outer.csv")  # fmt: skip
    params = pd.read_csv(tmp_path / "tables" / "classical_selected_params.csv", dtype=str, keep_default_na=False)
    reps = ca.select_a_representatives(params, list(cfg["models"]["classical"]["classifiers"]), 4)
    d = ca.build_analysis_table(ca.load_predictions(tmp_path / "processed" / "classical_predictions.csv",
                                                    tmp_path / "cnn", reps, CLASSES), meta)  # fmt: skip
    assert not d["excluded_dark"].any()
    assert not set(meta.loc[meta["excluded_dark"], "frame_id"]) & set(d["frame_id"])


def test_main_is_idempotent_and_force_rebuilds(tmp_path: Path) -> None:
    config = write_inputs(tmp_path)
    age_files(*all_inputs(tmp_path, config))  # every input compared by mtime
    ca.main(argv=["--config", str(config)])
    tables, figures = ca.output_paths(tmp_path / "article")
    outputs = [*tables.values(), *figures.values()]
    mtimes = [p.stat().st_mtime_ns for p in outputs]
    ca.main(argv=["--config", str(config)])  # up to date -> skipped
    assert [p.stat().st_mtime_ns for p in outputs] == mtimes

    age_files(*outputs)  # so a rewrite under --force is guaranteed to change every mtime
    mtimes = [p.stat().st_mtime_ns for p in outputs]
    ca.main(argv=["--config", str(config), "--force"])
    assert all(after != before for after, before in zip((p.stat().st_mtime_ns for p in outputs), mtimes))
