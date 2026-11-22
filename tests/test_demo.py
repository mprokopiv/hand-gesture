"""Tests for the live webcam demo (hand_track.demo.live) and its final models (hand_track.demo.train_final).

No camera is used. Synthetic tests replace MediaPipe and the models with
stand-ins. Parity tests on the real data compare the demo's preprocessing
and predictions with the offline pipeline on stored crops; they are skipped
when the data or the final models are not present.
"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from hand_track.demo import live
from hand_track.demo import train_final as tf
from hand_track.features.build_feature_matrix import FEATURE_COLUMNS
from hand_track.preprocessing.crop_roi import compute_crop_box
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

CONFIG = load_config(DEFAULT_CONFIG_PATH)
CLASSES = list(CONFIG["gesture_classes"])
CROPS_CSV = Path(CONFIG["crop"]["output_dir"]) / "crops_all.csv"
FRAMES_CSV = Path(CONFIG["own_data"]["interim_dir"]) / "frames_all.csv"
FEATURES_CSV = Path(CONFIG["features"]["output_csv"])
needs_data = pytest.mark.skipif(
    not (CROPS_CSV.is_file() and FRAMES_CSV.is_file() and FEATURES_CSV.is_file()), reason="own data not present"
)


# --- region from the guide box -----------------------------------------------------------------------


@pytest.mark.parametrize(("width", "height"), [(1280, 720), (720, 1280), (640, 480), (1024, 720)])
@pytest.mark.parametrize("fraction", [0.6, 0.3])
def test_guide_box_is_a_centred_square_of_the_shorter_side(width: int, height: int, fraction: float) -> None:
    x, y, w, h = live.guide_roi(width, height, fraction)
    assert w * width == pytest.approx(fraction * min(width, height)) == pytest.approx(h * height)
    assert x + w / 2 == pytest.approx(0.5) and y + h / 2 == pytest.approx(0.5)
    x0, y0, x1, y1 = live.guide_box_px(width, height, fraction)
    assert abs((x1 - x0) - (y1 - y0)) <= 1 and x0 + x1 == pytest.approx(width, abs=1)


def test_region_is_the_padded_square_of_crop_roi() -> None:
    padding = 0.2
    x, y, side = live.region_box(1280, 720, 0.6, padding)
    assert side == round(0.6 * 720 * (1 + 2 * padding)) == 605  # box + 20 % on each side
    assert (x + side / 2, y + side / 2) == pytest.approx((640, 360), abs=0.5)  # centred like the guide box
    assert (x, y, side) == compute_crop_box(1280, 720, live.guide_roi(1280, 720, 0.6), padding)


def test_region_is_clamped_and_kept_inside_the_frame() -> None:
    x, y, side = live.region_box(640, 480, 0.9, 0.2)  # 0.9 * 480 * 1.4 > 480 -> clamped to the shorter side
    assert side == 480 and y == 0 and 0 <= x and x + side <= 640
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert live.extract_region(frame, (x, y, side)).shape == (480, 480, 3)


def test_region_is_cut_from_the_raw_frame_as_rgb() -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[:, :100] = (255, 0, 0)  # left half blue in BGR
    region = live.extract_region(frame, (40, 0, 100))
    assert region.shape == (100, 100, 3)
    assert tuple(region[0, 0]) == (0, 0, 255) and tuple(region[0, -1]) == (0, 0, 0)  # RGB, not mirrored


@needs_data
def test_region_matches_the_stored_crops() -> None:
    """Every recorded frame: the demo's box equals crops_all's (x, y within 1 px, which is the page's rounding)."""
    frames = pd.read_csv(FRAMES_CSV, dtype=str)
    crops = pd.read_csv(CROPS_CSV, dtype=str)[["frame_id", "crop_x", "crop_y", "crop_side"]]
    table = frames.merge(crops, on="frame_id", validate="one_to_one")
    fractions = CONFIG["demo"]["live"]["roi_fraction"]
    padding = float(CONFIG["crop"]["padding"])
    for row in table.itertuples():
        width, height, fraction = int(row.width), int(row.height), float(fractions[row.distance_class])
        roi = live.guide_roi(width, height, fraction)
        stored_roi = (float(row.roi_x), float(row.roi_y), float(row.roi_w), float(row.roi_h))
        assert roi == pytest.approx(stored_roi, abs=1e-4)
        x, y, side = live.region_box(width, height, fraction, padding)
        assert side == int(row.crop_side)
        assert abs(x - int(row.crop_x)) <= 1 and abs(y - int(row.crop_y)) <= 1


# --- smoothing and the no-hand case ---------------------------------------------------------------------


def test_smoothing_is_the_mean_of_the_last_five_frames() -> None:
    smoother = live.ProbabilitySmoother(5)
    probas = [np.eye(4)[i % 4] for i in range(7)]
    for p in probas[:6]:
        smoother.update(p)
    result = smoother.update(probas[6])
    np.testing.assert_allclose(result, np.mean(probas[2:7], axis=0))
    smoother.reset()
    np.testing.assert_allclose(smoother.update(probas[0]), probas[0])


def test_frames_without_a_hand_are_left_out_of_the_mean() -> None:
    smoother = live.ProbabilitySmoother(5)
    a, b = np.array([0.9, 0.1, 0, 0]), np.array([0.5, 0.5, 0, 0])
    assert smoother.update(a) is not None
    assert smoother.update(None) is None  # no hand now -> nothing shown
    assert smoother.update(None) is None
    np.testing.assert_allclose(smoother.update(b), (a + b) / 2)  # the two hand frames in the window only
    for _ in range(4):
        smoother.update(None)
    np.testing.assert_allclose(smoother.update(b), b)  # a has left the 5-frame window


def test_confidence_state_and_result_text() -> None:
    assert live.confidence_state(None, 0.7) == "none"
    assert live.confidence_state(np.array([0.7, 0.3, 0, 0]), 0.7) == "high"
    assert live.confidence_state(np.array([0.69, 0.31, 0, 0]), 0.7) == "low"
    names = CONFIG["demo"]["class_names"]
    template = CONFIG["demo"]["live"]["texts"]["result"]
    assert live.result_text(np.array([0.97, 0.01, 0.01, 0.01]), CLASSES, names, template, 2) == "Кулак — 0,97"
    assert live.result_text(np.array([0.1, 0.2, 0.2, 0.5]), CLASSES, names, template, 2) == "Два пальці — 0,50"
    assert live.result_text(np.array([0.4, 0.4, 0.1, 0.1]), CLASSES, names, template, 2).startswith("Кулак")


def fake_hands(landmarks: np.ndarray | None) -> SimpleNamespace:
    if landmarks is None:
        result = SimpleNamespace(multi_hand_landmarks=None, multi_handedness=None)
    else:
        points = [SimpleNamespace(x=x, y=y, z=z) for x, y, z in landmarks]
        result = SimpleNamespace(
            multi_hand_landmarks=[SimpleNamespace(landmark=points)],
            multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(score=0.9, label="Right")])],
        )
    return SimpleNamespace(process=lambda rgb: result)


def hand_landmarks() -> np.ndarray:
    rng = np.random.default_rng(1)
    return np.column_stack([rng.uniform(0.2, 0.8, 21), rng.uniform(0.2, 0.8, 21), rng.normal(0, 0.02, 21)])


class FakeModel:
    classes_ = np.arange(4)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        assert x.shape == (1, len(FEATURE_COLUMNS))
        return np.array([[0.1, 0.6, 0.2, 0.1]])


def test_approach_a_without_a_hand_gives_no_prediction() -> None:
    approach = live.ApproachA(FakeModel(), FEATURE_COLUMNS, fake_hands(None), CONFIG["normalization"], 4)
    prediction = approach.predict(np.zeros((120, 160, 3), dtype=np.uint8), (20, 0, 120))
    assert prediction.proba is None and prediction.landmarks is None and prediction.ms >= 0


def test_approach_a_with_a_hand() -> None:
    landmarks = hand_landmarks()
    approach = live.ApproachA(FakeModel(), FEATURE_COLUMNS, fake_hands(landmarks), CONFIG["normalization"], 4)
    prediction = approach.predict(np.zeros((120, 160, 3), dtype=np.uint8), (20, 0, 120))
    np.testing.assert_allclose(prediction.proba, [0.1, 0.6, 0.2, 0.1])
    np.testing.assert_allclose(prediction.landmarks, landmarks)


# --- drawing --------------------------------------------------------------------------------------------


def test_panel_and_overlays_render_without_a_camera() -> None:
    style = live.Style.from_config(CONFIG)
    renderer = live.TextRenderer(list(CONFIG["demo"]["font_paths"]))
    frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
    guide, region = live.guide_box_px(1280, 720, 0.6), live.region_box(1280, 720, 0.6, 0.2)
    preview = np.zeros((224, 224, 3), dtype=np.uint8)
    views = [
        live.PanelView(style.texts["title_a"], np.array([0.9, 0.05, 0.03, 0.02]), 12.3, hand_landmarks()),
        live.PanelView(style.texts["title_a"], None, 8.0),
        live.PanelView(style.texts["title_b"], np.array([0.4, 0.3, 0.2, 0.1]), 30.0, preview=preview),
    ]
    panels = [live.draw_panel(frame, v, guide, region, 25.0, 960, renderer, style) for v in views]
    assert all(p.shape == (540, 960, 3) for p in panels)
    x0, y0 = (round(v * 0.75) for v in guide[:2])
    assert tuple(panels[0][y0, x0 + 40]) == style.colors["high"]  # green frame above the threshold
    assert tuple(panels[1][y0, x0 + 40]) == style.colors["none"]  # red when no hand
    assert tuple(panels[2][y0, x0 + 40]) == style.colors["low"]  # yellow below the threshold
    image = live.compose(panels[:2])
    assert image.shape == (540, 2 * 960 + 6, 3)
    start = live.draw_panel(frame, None, guide, region, 0.0, 1280, renderer, style)
    live.draw_overlays(start, renderer, style, menu=True, help_on=False, dimmed=True, recording=True, toast="x")
    assert start.shape == (720, 1280, 3)


def test_text_sprites_are_cached() -> None:
    renderer = live.TextRenderer(list(CONFIG["demo"]["font_paths"]))
    first = renderer.sprite("Кисть не знайдено", 30, (255, 255, 255))
    assert renderer.sprite("Кисть не знайдено", 30, (255, 255, 255)) is first
    assert first[1].max() > 0.9  # Cyrillic glyphs are drawn


def test_interface_texts_are_ukrainian() -> None:
    texts = CONFIG["demo"]["live"]["texts"]
    lines = [v for k, v in texts.items() if isinstance(v, str)] + texts["menu"] + texts["help"]
    allowed = {"A", "B", "SVM", "MobileNetV2", "D", "R", "S", "H", "Q", "Esc"}
    for line in lines:
        for word in "".join(c if c.isalnum() else " " for c in line).split():
            assert not word.isascii() or word.isdigit() or word in allowed or word in ("gesture", "p", "ms", "fps",
                                                                                        "name"), (line, word)  # fmt: skip


def test_keys() -> None:
    assert live.key_action(ord("1")) == live.MODE_A and live.key_action(ord("3")) == live.MODE_BOTH
    assert live.key_action(ord("d")) == live.key_action(ord("в")) == "dim"
    assert live.key_action(27) == live.key_action(ord("Q")) == "quit"
    assert live.key_action(-1) is None and live.key_action(ord("x")) is None


def test_detector_mode_defaults_to_per_frame_detection() -> None:
    live_cfg = CONFIG["demo"]["live"]
    assert live_cfg["static_image_mode"] is True  # as in the experiment (Stage 1e)
    assert live.detector_static_mode(live_cfg, tracking=False) is True
    assert live.detector_static_mode(live_cfg, tracking=True) is False
    assert live.build_arg_parser().parse_args([]).tracking is False
    assert live.build_arg_parser().parse_args(["--tracking"]).tracking is True


def test_dim_and_output_name() -> None:
    frame = np.full((4, 4, 3), 200, dtype=np.uint8)
    assert int(live.dim_frame(frame, 0.35)[0, 0, 0]) == 70
    from datetime import datetime

    assert live.output_name("demo", ".mp4", datetime(2026, 11, 22, 9, 5, 7)) == "demo_20261122_090507.mp4"


def test_live_import_is_lazy() -> None:
    code = ("import sys, hand_track.demo.live, hand_track.demo.train_final; "
            "print(any(m in sys.modules for m in ('torch', 'torchvision', 'mediapipe')))")  # fmt: skip
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


# --- final models ---------------------------------------------------------------------------------------


def test_final_a_is_the_c4_svm_pipeline() -> None:
    model = tf.build_final_a(CONFIG)
    assert [name for name, _ in model.steps] == ["scaler", "pca", "clf"]
    assert model.named_steps["pca"].n_components == 0.95
    svm = model.named_steps["clf"]
    assert (svm.C, svm.kernel, svm.gamma, svm.probability) == (1, "rbf", "scale", True)


def test_final_a_roundtrip_and_class_check(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, len(FEATURE_COLUMNS)))
    y = np.repeat(np.arange(4), 20)
    x[:, 0] += y * 3
    model = tf.build_final_a(CONFIG).fit(x, y)
    meta = {"classes": CLASSES, "feature_columns": FEATURE_COLUMNS, "participants": ["P01"], "n_frames": 80}
    path = tmp_path / "a.joblib"
    tf.save_final_a(model, meta, path)
    loaded, loaded_meta = tf.load_final_a(path, CLASSES)
    np.testing.assert_allclose(loaded.predict_proba(x[:5]), model.predict_proba(x[:5]))
    assert loaded_meta["feature_columns"] == FEATURE_COLUMNS
    with pytest.raises(ValueError):
        tf.load_final_a(path, CLASSES[::-1])
    with pytest.raises(FileNotFoundError):
        tf.load_final_a(tmp_path / "missing.joblib", CLASSES)


# --- parity with the offline pipeline on stored crops (real data) ------------------------------------------


def sample_crops(n: int = 6) -> pd.DataFrame:
    crops = pd.read_csv(CROPS_CSV, dtype=str)
    features = pd.read_csv(FEATURES_CSV)
    found = features[features["found"].astype(str) == "True"]
    crops = crops[crops["frame_id"].isin(found["frame_id"]) & (crops["excluded_dark"] == "False")]
    picked = crops.iloc[:: max(1, len(crops) // n)].head(n)
    return picked.merge(found[["frame_id", *FEATURE_COLUMNS]], on="frame_id")


def read_crop(path: str) -> np.ndarray:
    from hand_track.capture.ingest_participant_pack import read_image

    image = read_image(Path(path))
    assert image is not None, path
    return image


@needs_data
def test_a_features_match_features_geom_on_stored_crops() -> None:
    pytest.importorskip("mediapipe")
    from hand_track.detection.detect_and_crop import create_hands_detector

    table = sample_crops()
    with create_hands_detector(CONFIG["mediapipe"], max_num_hands=1) as hands:  # Stage 1e settings
        approach = live.ApproachA(None, FEATURE_COLUMNS, hands, CONFIG["normalization"], 4)
        for row in table.itertuples():
            found, _xyz, features = approach.features(cv2.cvtColor(read_crop(row.crop_path), cv2.COLOR_BGR2RGB))
            assert found
            np.testing.assert_allclose(features.to_numpy()[0], [getattr(row, c) for c in FEATURE_COLUMNS],
                                       atol=1e-9)  # fmt: skip


@needs_data
@pytest.mark.skipif(not tf.a_model_path(CONFIG).is_file(), reason="final model A not trained")
def test_a_probabilities_match_the_saved_pipeline() -> None:
    pytest.importorskip("mediapipe")
    from hand_track.detection.detect_and_crop import create_hands_detector

    model, meta = tf.load_final_a(tf.a_model_path(CONFIG), CLASSES)
    table = sample_crops()
    expected = model.predict_proba(table[meta["feature_columns"]].to_numpy())
    with create_hands_detector(CONFIG["mediapipe"], max_num_hands=1) as hands:
        approach = live.ApproachA(model, list(meta["feature_columns"]), hands, CONFIG["normalization"], 4)
        for i, row in enumerate(table.itertuples()):
            crop = read_crop(row.crop_path)
            prediction = approach.predict(crop, (0, 0, crop.shape[0]))  # the crop as a frame, region = whole crop
            np.testing.assert_allclose(prediction.proba, expected[i], atol=1e-9)


@needs_data
def test_b_input_tensor_matches_training_preprocessing() -> None:
    pytest.importorskip("torch")
    from hand_track.models import cnn_train as ct

    cnn_cfg = CONFIG["models"]["cnn"]
    settings = ct.settings_from_config(cnn_cfg, "mobilenet_v2", "finetune", 42, "cpu")
    approach = live.ApproachB(None, settings, int(cnn_cfg["cache_size"]))
    table = sample_crops(3)
    offline = ct.load_image_cache(table["crop_path"].tolist(), int(cnn_cfg["cache_size"]))  # training cache
    for i, row in enumerate(table.itertuples()):
        region = live.extract_region(read_crop(row.crop_path), (0, 0, int(row.crop_side)))
        np.testing.assert_array_equal(approach.cached(region), offline[i])
        demo_tensor = approach.network_input(region)
        offline_tensor = ct.to_input(offline[i : i + 1], "cpu", settings.input_size)
        assert tuple(demo_tensor.shape) == (1, 3, settings.input_size, settings.input_size)
        assert bool((demo_tensor == offline_tensor).all())


@needs_data
@pytest.mark.skipif(not tf.cnn_weights_path(CONFIG).is_file(), reason="final model B not trained")
def test_b_probabilities_match_offline_prediction() -> None:
    pytest.importorskip("torch")
    from hand_track.models import cnn_train as ct

    model, settings = tf.load_final_cnn(CONFIG, "cpu")
    approach = live.ApproachB(model, settings, int(CONFIG["models"]["cnn"]["cache_size"]))
    table = sample_crops(3)
    cache = ct.load_image_cache(table["crop_path"].tolist(), int(CONFIG["models"]["cnn"]["cache_size"]))
    expected = ct.predict_proba(model, cache, np.arange(len(cache)), settings, 1)
    for i, row in enumerate(table.itertuples()):
        crop = read_crop(row.crop_path)
        np.testing.assert_allclose(approach.predict(crop, (0, 0, crop.shape[0])).proba, expected[i], atol=1e-6)
