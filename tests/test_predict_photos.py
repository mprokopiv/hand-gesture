"""Unit tests for the presentation demo (hand_track.demo.predict_photos).

Synthetic data only: no network, no ImageNet weights (the CNN backbone is a
tiny conv net through ``cnn_train.BACKBONES``), no real photos, and MediaPipe
is replaced by a stand-in with the same ``.process()`` contract.
"""

import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from hand_track.demo import predict_photos as dp
from hand_track.models import cnn_train as ct

CLASSES = ["fist", "open_palm", "one_finger", "two_fingers"]
DEMO_CFG = {
    "class_names": {"fist": "кулак", "open_palm": "відкрита долоня", "one_finger": "один палець",
                    "two_fingers": "два пальці"},
    "captions": {"a_found": "Підхід A (kNN): {cls} {p}", "a_missing": "Підхід A: кисть не виявлено",
                 "b": "Підхід B (MobileNetV2): {cls} {p}"},
    "probability_decimals": 2,
}  # fmt: skip
NORMALIZATION = {"wrist_landmark": 0, "palm_reference_landmark": 9}


# --- captions ---------------------------------------------------------------------------------------


def test_caption_uses_class_names_and_decimal_comma() -> None:
    lines = dp.caption_lines(np.array([0.1, 0.7, 0.15, 0.05]), True, np.array([0.02, 0.03, 0.1, 0.85]), CLASSES,
                             DEMO_CFG)  # fmt: skip
    assert lines == ["Підхід A (kNN): відкрита долоня 0,70", "Підхід B (MobileNetV2): два пальці 0,85"]
    assert not any(re.search(r"\d\.\d", line) for line in lines)


def test_caption_when_no_hand_is_detected() -> None:
    lines = dp.caption_lines(np.full(4, np.nan), False, np.array([0.9, 0.05, 0.03, 0.02]), CLASSES, DEMO_CFG)
    assert lines == ["Підхід A: кисть не виявлено", "Підхід B (MobileNetV2): кулак 0,90"]


# --- approach A on a photo -----------------------------------------------------------------------------


def fake_hands(landmarks: np.ndarray | None) -> SimpleNamespace:
    """MediaPipe stand-in: .process() returns the given (21, 3) normalized landmarks, or no hand."""
    if landmarks is None:
        result = SimpleNamespace(multi_hand_landmarks=None, multi_handedness=None)
    else:
        points = [SimpleNamespace(x=x, y=y, z=z) for x, y, z in landmarks]
        result = SimpleNamespace(
            multi_hand_landmarks=[SimpleNamespace(landmark=points)],
            multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(score=0.9, label="Right")])],
        )
    return SimpleNamespace(process=lambda rgb: result)


def synthetic_hand() -> np.ndarray:
    rng = np.random.default_rng(0)
    pts = np.zeros((21, 3))
    pts[0] = [0.5, 0.9, 0.0]
    for finger, joints in enumerate(dp.FINGERS.values()):
        for depth, joint in enumerate(joints, start=1):
            pts[joint] = [0.2 + 0.15 * finger, 0.75 - 0.12 * depth, -0.01 * depth]
    return pts + rng.normal(scale=0.005, size=pts.shape)


def test_photo_features_with_and_without_a_hand() -> None:
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    found, xyz, features = dp.photo_features(fake_hands(synthetic_hand()), rgb, NORMALIZATION)
    assert found and xyz.shape == (21, 3) and np.isfinite(xyz).all()
    assert features.shape == (1, 38) and np.isfinite(features.to_numpy()).all()

    found, xyz, features = dp.photo_features(fake_hands(None), rgb, NORMALIZATION)
    assert not found and np.isnan(xyz).all() and features.isna().all(axis=None)
    assert np.isnan(dp.predict_a(model=None, features=features, found=found, n_classes=4)).all()
    row = dp.prediction_row(Path("x.jpg"), found, np.full(4, np.nan), np.array([0.7, 0.1, 0.1, 0.1]), CLASSES)
    assert row["a_hand_found"] is False and row["a_pred"] == "" and np.isnan(row["a_p_fist"])
    assert row["b_pred"] == "fist"


def test_load_photo_applies_exif_orientation(tmp_path: Path) -> None:
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # stored landscape, displayed rotated by 90 degrees
    Image.new("RGB", (40, 20), "white").save(path, exif=exif)
    assert dp.load_photo(path).shape == (40, 20, 3)


# --- approach B ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("best_epochs", "expected"),
    [([3, 4, 4, 6, 7, 7, 8, 8, 8, 10, 11, 14], 8), ([3, 5, 9], 5), ([6, 7], 7), ([2, 2], 2)],
)
def test_epochs_are_the_median_best_epoch(tmp_path: Path, best_epochs: list[int], expected: int) -> None:
    runs = [{"backbone": "mobilenet_v2", "regime": "finetune", "seed": 42, "fold": f"F{i}", "best_epoch": e}
            for i, e in enumerate(best_epochs)]  # fmt: skip
    runs += [{"backbone": "mobilenet_v2", "regime": "frozen", "seed": 42, "fold": "F1", "best_epoch": 25},
             {"backbone": "resnet50", "regime": "finetune", "seed": 42, "fold": "F1", "best_epoch": 1}]  # fmt: skip
    path = tmp_path / "cnn_runs.csv"
    pd.DataFrame(runs).to_csv(path, index=False)
    assert dp.final_epochs(path, "mobilenet_v2", "finetune") == expected
    with pytest.raises(ValueError):
        dp.final_epochs(path, "resnet50", "frozen")


torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402


def tiny_backbone(num_classes: int, weights: str | None) -> tuple[nn.Module, nn.Module]:
    body = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(1))  # fmt: skip
    return body, nn.Linear(4, num_classes)


def test_cnn_weights_are_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ct, "BACKBONES", {"mobilenet_v2": tiny_backbone})
    settings = ct.TrainSettings(backbone="mobilenet_v2", regime="finetune", seed=42, device="cpu", max_epochs=1,
                                micro_batch=4, accumulation_steps=2, input_size=12, weights=None,
                                augmentation={"hflip_p": 0.5, "rotation_deg": 15, "brightness": 0.3, "contrast": 0.3})  # fmt: skip
    rng = np.random.default_rng(0)
    cache = rng.integers(0, 255, size=(16, 16, 16, 3), dtype=np.uint8)
    labels = np.arange(16) % 4
    calls = []

    def training_data() -> tuple[np.ndarray, np.ndarray]:
        calls.append(1)
        return cache, labels

    path = tmp_path / "models" / "mobilenet_v2_finetune_all_s42.pt"
    model, trained = dp.load_or_train_cnn(path, settings, CLASSES, training_data, (2, 4))
    assert trained and len(calls) == 1 and path.is_file() and path.with_suffix(".json").is_file()
    photos = [rng.integers(0, 255, size=(30, 30, 3), dtype=np.uint8) for _ in range(3)]
    first = dp.predict_b(model, photos, settings, cache_size=16)
    np.testing.assert_allclose(first.sum(axis=1), 1.0, atol=1e-9)

    mtime = path.stat().st_mtime_ns
    model, trained = dp.load_or_train_cnn(path, settings, CLASSES, training_data, (2, 4))
    assert not trained and len(calls) == 1 and path.stat().st_mtime_ns == mtime  # reused, nothing retrained
    np.testing.assert_allclose(dp.predict_b(model, photos, settings, cache_size=16), first)

    model, trained = dp.load_or_train_cnn(path, replace(settings, max_epochs=2), CLASSES, training_data, (2, 4))
    assert trained and len(calls) == 2  # another recipe (epochs) -> retrained

    model, trained = dp.load_or_train_cnn(path, replace(settings, max_epochs=2), CLASSES, training_data, (2, 4),
                                          force=True)  # fmt: skip
    assert trained and len(calls) == 3  # --force retrains


def test_render_panel_and_sheet() -> None:
    font = dp.load_font(["does-not-exist.ttf", "DejaVuSans.ttf"], 14)
    rgb = np.full((50, 50, 3), 128, dtype=np.uint8)
    lines = ["Підхід A: кисть не виявлено", "Підхід B (MobileNetV2): кулак 0,90"]
    with_hand = dp.render_panel(rgb, synthetic_hand(), True, lines, font, 100)
    without = dp.render_panel(rgb, np.full((21, 3), np.nan), False, lines, font, 100)
    assert with_hand.size == without.size and with_hand.width == 100 and with_hand.height > 100
    assert np.asarray(with_hand).std() > np.asarray(without).std() - 1e-9  # keypoints were drawn
    sheet = dp.demo_sheet([with_hand, without], gap=10)
    assert sheet.size == (210, with_hand.height)


def test_heavy_libraries_are_imported_lazily() -> None:
    code = (
        "import sys, hand_track.demo.predict_photos; "
        "print(','.join(m for m in ('torch', 'torchvision', 'mediapipe') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
