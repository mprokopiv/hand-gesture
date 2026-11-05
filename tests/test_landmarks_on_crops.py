"""Unit tests for MediaPipe landmarks on ROI crops (hand_track.detection.landmarks_on_crops).

No MediaPipe model is loaded: the detector is replaced by a stand-in with
the same `.process()` contract (and context-manager protocol), and the
crops are tiny synthetic JPEGs in tmp_path.
"""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from hand_track.detection import landmarks_on_crops as loc
from tests._timing import age_files


def _landmarks(offset: float) -> SimpleNamespace:
    return SimpleNamespace(landmark=[SimpleNamespace(x=offset + i / 100, y=0.5, z=-0.01 * i) for i in range(21)])


class FakeHands:
    """Finds a hand in every image whose mean pixel value is >= `threshold`."""

    def __init__(self, threshold: float = 100) -> None:
        self.threshold = threshold
        self.calls = 0

    def process(self, rgb: np.ndarray) -> SimpleNamespace:
        self.calls += 1
        if rgb.mean() < self.threshold:
            return SimpleNamespace(multi_hand_landmarks=None, multi_handedness=None, multi_hand_world_landmarks=None)
        handedness = SimpleNamespace(classification=[SimpleNamespace(label="Left", score=0.93)])
        return SimpleNamespace(
            multi_hand_landmarks=[_landmarks(0.1)],
            multi_handedness=[handedness],
            multi_hand_world_landmarks=[_landmarks(0.0)],
        )

    def __enter__(self) -> "FakeHands":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def make_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Four 40x40 crops: two bright (hand found), two dark (miss, one of them flagged excluded_dark)."""
    crops_dir = tmp_path / "crops" / "P02"
    crops_dir.mkdir(parents=True)
    specs = [
        ("P02_S1_E1_R-near_fist_f1", 200, False, "right", "normal"),
        ("P02_S1_E1_L-far_fist_f1", 180, False, "left", "normal"),
        ("P02_S1_E5_R-near_fist_f1", 20, False, "right", "low"),
        ("P02_S1_E5_L-far_fist_f1", 3, True, "left", "low"),
    ]
    crop_rows, frame_rows = [], []
    for frame_id, value, dark, hand, lighting in specs:
        path = crops_dir / f"{frame_id}.jpg"
        cv2.imwrite(str(path), np.full((40, 40, 3), value, dtype=np.uint8))
        crop_rows.append(
            {"frame_id": frame_id, "participant_id": "P02", "crop_path": path.as_posix(), "excluded_dark": dark}
        )
        frame_rows.append(
            {
                "frame_id": frame_id,
                "participant_id": "P02",
                "lighting_level": lighting,
                "background": "plain",
                "distance_class": "near" if "near" in frame_id else "far",
                "hand": hand,
                "device_type": "laptop",
            }
        )
    crops_csv, frames_csv = tmp_path / "crops_all.csv", tmp_path / "frames_all.csv"
    pd.DataFrame(crop_rows).to_csv(crops_csv, index=False)
    pd.DataFrame(frame_rows).to_csv(frames_csv, index=False)
    return crops_csv, frames_csv


def run(tmp_path: Path, save_world: bool = True) -> pd.DataFrame:
    crops_csv, _ = make_inputs(tmp_path)
    crops = pd.read_csv(crops_csv, dtype=str, keep_default_na=False)
    return loc.process_crops(crops, FakeHands(), save_world)


@pytest.mark.parametrize("save_world", [True, False])
def test_columns(tmp_path: Path, save_world: bool) -> None:
    landmarks = run(tmp_path, save_world)
    assert list(landmarks.columns) == loc.landmarks_csv_columns(save_world)
    assert landmarks.columns[9:12].tolist() == ["x0", "y0", "z0"] and "z20" in landmarks.columns
    assert ("wx0" in landmarks.columns) is save_world


def test_found_flag_and_nan_on_miss(tmp_path: Path) -> None:
    landmarks = run(tmp_path)
    assert landmarks["found"].tolist() == [True, True, False, False]
    hit, miss = landmarks.iloc[0], landmarks.iloc[2]
    assert hit["score"] == pytest.approx(0.93) and hit["handedness_mp"] == "Left"
    assert hit["x0"] == pytest.approx(0.1) and hit["wx20"] == pytest.approx(0.2)
    assert np.isnan(miss["score"]) and miss["handedness_mp"] == ""
    landmark_cols = loc.landmark_columns() + loc.landmark_columns("w")
    assert landmarks.loc[~landmarks["found"], landmark_cols].isna().all().all()
    assert len(landmarks) == 4  # misses are kept, never dropped


def test_time_crop_size_and_dark_flag(tmp_path: Path) -> None:
    landmarks = run(tmp_path)
    assert (landmarks["time_ms"] >= 0).all()
    assert set(landmarks["crop_w"]) == {40} and set(landmarks["crop_h"]) == {40}
    assert landmarks["excluded_dark"].tolist() == [False, False, False, True]  # carried over, still processed


def test_unreadable_crop_is_recorded_as_not_found(tmp_path: Path) -> None:
    crops_csv, _ = make_inputs(tmp_path)
    crops = pd.read_csv(crops_csv, dtype=str, keep_default_na=False)
    Path(crops["crop_path"][0]).unlink()
    landmarks = loc.process_crops(crops, FakeHands(), True)
    assert len(landmarks) == 4 and not landmarks["found"][0] and np.isnan(landmarks["time_ms"][0])


def test_detection_rate_table_groups(tmp_path: Path) -> None:
    _, frames_csv = make_inputs(tmp_path)
    frames_all = pd.read_csv(frames_csv, dtype=str, keep_default_na=False)
    table = loc.detection_rate_table(run(tmp_path / "run"), frames_all, ["lighting_level", "hand", "excluded_dark"])
    assert list(table.columns) == loc.RATE_COLUMNS
    rows = {(r.group_by, r.group): (r.n, r.k, r.rate) for r in table.itertuples()}
    assert rows[("all", "all")] == (4, 2, 0.5)
    assert rows[("lighting_level", "normal")] == (2, 2, 1.0)
    assert rows[("lighting_level", "low")] == (2, 0, 0.0)
    assert rows[("hand", "left")] == (2, 1, 0.5)
    assert rows[("excluded_dark", "True")] == (1, 0, 0.0)
    assert rows[("excluded_dark", "False")] == (3, 2, pytest.approx(0.6667))


def test_main_is_idempotent_and_force_reruns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    crops_csv, frames_csv = make_inputs(tmp_path)
    fake = FakeHands()
    received: dict[str, object] = {}

    def fake_factory(mediapipe_cfg: dict, max_num_hands: int | None = None) -> FakeHands:
        received["max_num_hands"] = max_num_hands
        return fake

    monkeypatch.setattr(loc, "create_hands_detector", fake_factory)
    output_csv, rate_csv = tmp_path / "out" / "landmarks.csv", tmp_path / "tables" / "rate.csv"
    config = tmp_path / "config.yaml"
    config.write_text(
        "mediapipe:\n  max_num_hands: 2\n  min_detection_confidence: 0.7\n  save_world_landmarks: true\n"
        f"crop:\n  output_dir: '{tmp_path.as_posix()}'\nown_data:\n  interim_dir: '{tmp_path.as_posix()}'\n"
        f"landmarks_on_crops:\n  max_num_hands: 1\n  output_csv: '{output_csv.as_posix()}'\n"
        f"  rate_table: '{rate_csv.as_posix()}'\n  group_by: [participant_id, hand]\n",
        encoding="utf-8",
    )
    age_files(crops_csv, frames_csv)  # the inputs outputs_are_fresh compares by mtime
    loc.main(argv=["--config", str(config)])
    assert received["max_num_hands"] == 1 and fake.calls == 4
    assert pd.read_csv(output_csv).shape[0] == 4
    assert pd.read_csv(rate_csv)["group_by"].tolist() == ["all", "participant_id", "hand", "hand"]

    loc.main(argv=["--config", str(config)])  # up to date -> detector not called again
    assert fake.calls == 4
    loc.main(argv=["--config", str(config), "--force"])
    assert fake.calls == 8
