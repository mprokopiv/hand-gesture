"""Unit tests for Stage 2 (hand_track.detection.detect_and_crop).

No real MediaPipe inference is used: `process_image` is exercised against a
fake `hands.process()` stand-in exposing the same attribute shape as
MediaPipe's `Hands.process()` result, so the wiring logic (bbox, crop,
CSV row assembly) is tested without a real model. CLI parsing/validation
(`parse_args`) and the `--limit` sampling logic (`apply_sample_limit`) are
tested without importing MediaPipe at all, since neither touches it.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hand_track.detection import detect_and_crop as dac


def test_landmark_columns() -> None:
    columns = dac.landmark_columns()
    assert len(columns) == 63
    assert columns[:3] == ["x0", "y0", "z0"]
    assert columns[-3:] == ["x20", "y20", "z20"]


def test_landmark_columns_with_prefix() -> None:
    assert dac.landmark_columns("w")[:3] == ["wx0", "wy0", "wz0"]


def test_detections_csv_columns_without_world_landmarks() -> None:
    columns = dac.detections_csv_columns(save_world_landmarks=False)
    assert columns[:5] == ["record_id", "source", "source_image_path", "cropped_image_path", "handedness"]
    assert "wx0" not in columns
    assert columns[-2:] == ["detection_confidence", "timestamp"]
    assert len(columns) == 5 + 63 + 2


def test_detections_csv_columns_with_world_landmarks() -> None:
    columns = dac.detections_csv_columns(save_world_landmarks=True)
    assert "wx0" in columns
    assert "wz20" in columns
    assert len(columns) == 5 + 63 + 63 + 2


def test_iter_raw_images_matches_both_sources(tmp_path: Path) -> None:
    raw_data_dir = tmp_path / "raw"
    external_data_dir = tmp_path / "external"
    (raw_data_dir / "webcam" / "session_1").mkdir(parents=True)
    (raw_data_dir / "webcam" / "session_1" / "frame_000000.png").write_bytes(b"x")
    (raw_data_dir / "webcam" / "session_1" / "notes.txt").write_bytes(b"x")  # should be ignored
    external_data_dir.mkdir(parents=True)
    (external_data_dir / "photo.jpg").write_bytes(b"x")

    found = dac.iter_raw_images(raw_data_dir, external_data_dir)

    assert (raw_data_dir / "webcam" / "session_1" / "frame_000000.png", "webcam") in found
    assert (external_data_dir / "photo.jpg", "external") in found
    assert len(found) == 2


def test_iter_raw_images_with_input_dir_overrides_config_sources(tmp_path: Path) -> None:
    raw_data_dir = tmp_path / "raw"
    external_data_dir = tmp_path / "external"
    (raw_data_dir / "webcam" / "session_1").mkdir(parents=True)
    (raw_data_dir / "webcam" / "session_1" / "frame_000000.png").write_bytes(b"x")
    external_data_dir.mkdir(parents=True)
    (external_data_dir / "photo.jpg").write_bytes(b"x")

    input_dir = tmp_path / "custom"
    (input_dir / "nested").mkdir(parents=True)
    (input_dir / "a.jpg").write_bytes(b"x")
    (input_dir / "nested" / "b.png").write_bytes(b"x")

    found = dac.iter_raw_images(raw_data_dir, external_data_dir, input_dir=input_dir)

    assert (input_dir / "a.jpg", "input_dir") in found
    assert (input_dir / "nested" / "b.png", "input_dir") in found
    assert len(found) == 2  # raw_data_dir / external_data_dir contents are ignored


def test_resolve_output_paths_namespaces_by_detector() -> None:
    paths = {"interim_data_dir": "data/interim", "cropped_dir": "data/interim/cropped"}

    detections_csv_path, cropped_dir = dac.resolve_output_paths(paths)

    assert detections_csv_path == Path("data/interim/detections_mediapipe.csv")
    assert cropped_dir == Path("data/interim/cropped/mediapipe")


def test_parse_args_limit_without_input_dir_errors(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as exc_info:
        dac.parse_args(["--limit", "5"])

    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert "--limit" in captured.err
    assert "--input-dir" in captured.err


def test_parse_args_limit_with_input_dir_is_accepted() -> None:
    args = dac.parse_args(["--input-dir", "some/dir", "--limit", "5", "--seed", "7"])

    assert args.input_dir == "some/dir"
    assert args.limit == 5
    assert args.seed == 7


def test_parse_args_defaults_have_no_limit_or_seed() -> None:
    args = dac.parse_args([])

    assert args.input_dir is None
    assert args.limit is None
    assert args.seed is None


def test_apply_sample_limit_is_deterministic_for_same_seed() -> None:
    images = [(Path(f"img_{i}.png"), "input_dir") for i in range(20)]

    first = dac.apply_sample_limit(images, limit=5, seed=42)
    second = dac.apply_sample_limit(images, limit=5, seed=42)

    assert first == second
    assert len(first) == 5
    assert len(set(first)) == 5
    assert all(item in images for item in first)


def test_apply_sample_limit_differs_for_different_seed() -> None:
    images = [(Path(f"img_{i}.png"), "input_dir") for i in range(20)]

    first = dac.apply_sample_limit(images, limit=5, seed=1)
    second = dac.apply_sample_limit(images, limit=5, seed=2)

    assert first != second


def test_apply_sample_limit_returns_all_and_warns_when_limit_exceeds_available(
    caplog: pytest.LogCaptureFixture,
) -> None:
    images = [(Path("a.png"), "input_dir"), (Path("b.png"), "input_dir")]

    with caplog.at_level(logging.WARNING):
        result = dac.apply_sample_limit(images, limit=10, seed=42)

    assert result == images
    assert any("limit" in record.message.lower() for record in caplog.records)


def test_compute_bounding_box_applies_padding_and_clips_to_image() -> None:
    landmarks_px = [(10.0, 10.0), (50.0, 10.0), (50.0, 40.0), (10.0, 40.0)]
    bbox = dac.compute_bounding_box(landmarks_px, image_width=60, image_height=45, padding=0.2)

    # tight box is (10,10)-(50,40): 40 wide, 30 tall -> pad_x=8, pad_y=6
    assert bbox == (2, 4, 58, 45)  # x1 clipped to image_width, y1 clipped to image_height


def test_compute_bounding_box_no_padding() -> None:
    landmarks_px = [(10.0, 20.0), (30.0, 40.0)]
    bbox = dac.compute_bounding_box(landmarks_px, image_width=100, image_height=100, padding=0.0)
    assert bbox == (10, 20, 30, 40)


def test_crop_to_bbox() -> None:
    image = np.arange(100).reshape(10, 10)
    cropped = dac.crop_to_bbox(image, (2, 3, 5, 6))
    assert cropped.shape == (3, 3)
    assert np.array_equal(cropped, image[3:6, 2:5])


def test_landmarks_to_row_dict() -> None:
    landmarks = [(0.1, 0.2, 0.3), (0.4, 0.5, 0.6)]
    row = dac.landmarks_to_row_dict(landmarks)
    assert row == {"x0": 0.1, "y0": 0.2, "z0": 0.3, "x1": 0.4, "y1": 0.5, "z1": 0.6}


def test_landmarks_to_row_dict_with_prefix() -> None:
    row = dac.landmarks_to_row_dict([(1.0, 2.0, 3.0)], prefix="w")
    assert row == {"wx0": 1.0, "wy0": 2.0, "wz0": 3.0}


def test_build_detection_record_without_world_landmarks() -> None:
    row = dac.build_detection_record(
        record_id="webcam_frame_000000_0",
        source="webcam",
        source_image_path="data/raw/webcam/session_1/frame_000000.png",
        cropped_image_path="data/interim/cropped/webcam_frame_000000_0.png",
        handedness="Right",
        landmarks=[(0.0, 0.0, 0.0)] * 21,
        world_landmarks=None,
        detection_confidence=0.98,
        timestamp="2026-08-09T12:00:00",
        save_world_landmarks=False,
    )
    assert row["record_id"] == "webcam_frame_000000_0"
    assert row["handedness"] == "Right"
    assert "wx0" not in row
    assert row["detection_confidence"] == 0.98


def test_build_detection_record_requires_world_landmarks_when_enabled() -> None:
    with pytest.raises(ValueError):
        dac.build_detection_record(
            record_id="r",
            source="webcam",
            source_image_path="p.png",
            cropped_image_path="c.png",
            handedness="Left",
            landmarks=[(0.0, 0.0, 0.0)] * 21,
            world_landmarks=None,
            detection_confidence=0.9,
            timestamp="ts",
            save_world_landmarks=True,
        )


def test_write_detections_csv_roundtrip(tmp_path: Path) -> None:
    columns = dac.detections_csv_columns(save_world_landmarks=False)
    rows = [
        dac.build_detection_record(
            record_id="webcam_frame_000000_0",
            source="webcam",
            source_image_path="a.png",
            cropped_image_path="a_crop.png",
            handedness="Right",
            landmarks=[(float(i), float(i), float(i)) for i in range(21)],
            world_landmarks=None,
            detection_confidence=0.9,
            timestamp="2026-08-09T12:00:00",
            save_world_landmarks=False,
        )
    ]
    csv_path = tmp_path / "detections.csv"

    dac.write_detections_csv(csv_path, rows, columns)

    written = pd.read_csv(csv_path)
    assert list(written.columns) == columns
    assert written.loc[0, "record_id"] == "webcam_frame_000000_0"
    assert "gesture_class" not in written.columns


def test_write_detections_csv_writes_header_only_when_no_rows(tmp_path: Path) -> None:
    columns = dac.detections_csv_columns(save_world_landmarks=False)
    csv_path = tmp_path / "detections.csv"

    dac.write_detections_csv(csv_path, [], columns)

    written = pd.read_csv(csv_path)
    assert list(written.columns) == columns
    assert len(written) == 0


# --- process_image, with a fake MediaPipe Hands stand-in -----------------


class _FakeLandmark:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x, self.y, self.z = x, y, z


class _FakeHandLandmarks:
    def __init__(self, landmarks: list[_FakeLandmark]) -> None:
        self.landmark = landmarks


class _FakeClassification:
    def __init__(self, label: str, score: float) -> None:
        self.label, self.score = label, score


class _FakeHandedness:
    def __init__(self, label: str, score: float) -> None:
        self.classification = [_FakeClassification(label, score)]


class _FakeResults:
    def __init__(self, hand_landmarks, handedness, world_landmarks=None) -> None:
        self.multi_hand_landmarks = hand_landmarks
        self.multi_handedness = handedness
        self.multi_hand_world_landmarks = world_landmarks


class _FakeHands:
    def __init__(self, results: _FakeResults) -> None:
        self._results = results

    def process(self, image_rgb) -> _FakeResults:
        return self._results


def _one_hand_landmarks(base: float = 0.4) -> _FakeHandLandmarks:
    return _FakeHandLandmarks([_FakeLandmark(base + 0.01 * i, base + 0.01 * i, 0.0) for i in range(21)])


def _write_test_image(path: Path, width: int = 100, height: int = 80) -> None:
    import cv2

    image = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.imwrite(str(path), image)


def test_process_image_no_hand_detected_returns_no_rows(tmp_path: Path) -> None:
    image_path = tmp_path / "frame.png"
    _write_test_image(image_path)
    hands = _FakeHands(_FakeResults(hand_landmarks=None, handedness=None))

    rows = dac.process_image(hands, image_path, "webcam", tmp_path / "cropped", padding=0.2, save_world_landmarks=False)

    assert rows == []


def test_process_image_builds_one_row_per_hand_and_saves_crops(tmp_path: Path) -> None:
    image_path = tmp_path / "frame.png"
    _write_test_image(image_path)

    hand_landmarks = [_one_hand_landmarks(0.3), _one_hand_landmarks(0.6)]
    handedness = [_FakeHandedness("Left", 0.95), _FakeHandedness("Right", 0.9)]
    hands = _FakeHands(_FakeResults(hand_landmarks=hand_landmarks, handedness=handedness))

    cropped_dir = tmp_path / "cropped"
    rows = dac.process_image(hands, image_path, "webcam", cropped_dir, padding=0.2, save_world_landmarks=False)

    assert len(rows) == 2
    assert rows[0]["record_id"] == "webcam_frame_0"
    assert rows[1]["record_id"] == "webcam_frame_1"
    assert rows[0]["handedness"] == "Left"
    assert rows[1]["handedness"] == "Right"
    assert rows[0]["source"] == "webcam"
    assert rows[0]["detection_confidence"] == 0.95
    assert Path(rows[0]["cropped_image_path"]).exists()
    assert Path(rows[1]["cropped_image_path"]).exists()
    assert "wx0" not in rows[0]


def test_process_image_includes_world_landmarks_when_enabled(tmp_path: Path) -> None:
    image_path = tmp_path / "frame.png"
    _write_test_image(image_path)

    hand_landmarks = [_one_hand_landmarks(0.5)]
    handedness = [_FakeHandedness("Right", 0.9)]
    world_landmarks = [_FakeHandLandmarks([_FakeLandmark(0.01 * i, 0.02 * i, 0.03 * i) for i in range(21)])]
    hands = _FakeHands(_FakeResults(hand_landmarks, handedness, world_landmarks))

    rows = dac.process_image(
        hands, image_path, "external", tmp_path / "cropped", padding=0.2, save_world_landmarks=True
    )

    assert len(rows) == 1
    assert rows[0]["wx0"] == pytest.approx(0.0)
    assert rows[0]["wz20"] == pytest.approx(0.6)
