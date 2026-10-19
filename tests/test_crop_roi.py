"""Unit tests for the shared hand ROI crop step (hand_track.preprocessing.crop_roi).

Synthetic frames only (numpy arrays and tiny JPEGs in tmp_path) — no real
participant data.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from hand_track.preprocessing import crop_roi as cr

CROP_CFG = {"output_dir": "unused", "padding": 0.2, "jpeg_quality": 95, "min_brightness_px": 8}


def roi_for(width: int, height: int, fraction: float) -> tuple[float, float, float, float]:
    """Centered square guide box as the recording page builds it (side = fraction * min(w, h))."""
    side = round(fraction * min(width, height))
    x, y = round((width - side) / 2), round((height - side) / 2)
    return x / width, y / height, side / width, side / height


def test_centered_square_padding_0_2() -> None:
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    crop, (x, y, side) = cr.crop_hand(image, roi_for(1280, 720, 0.3), 0.2)
    assert side == round(216 * 1.4)  # 302
    assert crop.shape == (side, side, 3)
    assert (x + side / 2, y + side / 2) == pytest.approx((640, 360), abs=1)


def test_padding_zero_returns_roi_itself() -> None:
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    _, (x, y, side) = cr.crop_hand(image, roi_for(1280, 720, 0.3), 0.0)
    assert (x, y, side) == (532, 252, 216)


def test_roi_near_edge_is_shifted_inside() -> None:
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    crop, (x, y, side) = cr.crop_hand(image, (0.0, 0.0, 0.1, 0.1 * 1280 / 720), 0.2)
    assert (x, y) == (0, 0)
    assert side == round(128 * 1.4)
    assert crop.shape[:2] == (side, side)

    _, (x, y, side) = cr.crop_hand(image, (0.95, 0.9, 0.05, 0.1), 0.2)
    assert x + side == 1280 and y + side == 720


def test_side_is_clamped_to_shorter_frame_side() -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    crop, (x, y, side) = cr.crop_hand(image, roi_for(640, 480, 0.9), 0.2)
    assert side == 480 and y == 0
    assert 0 <= x <= 640 - 480
    assert crop.shape[:2] == (480, 480)


@pytest.mark.parametrize(("width", "height"), [(720, 1280), (640, 480)])
@pytest.mark.parametrize("fraction", [0.3, 0.6])
def test_portrait_and_small_frames(width: int, height: int, fraction: float) -> None:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    crop, (x, y, side) = cr.crop_hand(image, roi_for(width, height, fraction), 0.2)
    assert side == min(round(fraction * min(width, height) * 1.4), width, height)
    assert crop.shape[:2] == (side, side)
    assert 0 <= x <= width - side and 0 <= y <= height - side
    assert (x + side / 2, y + side / 2) == pytest.approx((width / 2, height / 2), abs=1)


def test_crop_is_native_resolution_view() -> None:
    image = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)
    crop, (x, y, side) = cr.crop_hand(image, (0.4, 0.3, 0.2, 0.4), 0.0)
    assert np.array_equal(crop, image[y : y + side, x : x + side])


@pytest.mark.parametrize("roi", [(0.1, 0.1, 0.0, 0.2), (0.1, 0.1, -0.2, 0.2), (float("nan"), 0.1, 0.2, 0.2)])
def test_invalid_roi_raises(roi: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError):
        cr.compute_crop_box(1280, 720, roi, 0.2)


def make_inputs(tmp_path: Path, brightness: list[float]) -> tuple[Path, Path]:
    """Write one tiny pack (one 64x36 JPEG per brightness value) plus a matching frames_all.csv."""
    packs_dir = tmp_path / "packs"
    frames_dir = packs_dir / "P02_S1_202610191200" / "frames"
    frames_dir.mkdir(parents=True)
    roi = roi_for(64, 36, 0.6)
    rows = []
    for i, value in enumerate(brightness):
        frame_id = f"P02_S1_E1_R-near_fist_f{i + 1}"
        cv2.imwrite(str(frames_dir / f"{frame_id}.jpg"), np.full((36, 64, 3), int(value), dtype=np.uint8))
        rows.append(
            {
                "frame_id": frame_id,
                "participant_id": "P02",
                "pack_id": "P02_S1_202610191200",
                "filename": f"frames/{frame_id}.jpg",
                "roi_x": roi[0],
                "roi_y": roi[1],
                "roi_w": roi[2],
                "roi_h": roi[3],
                "width": 64,
                "height": 36,
                "brightness_px": value,
            }
        )
    frames_csv = tmp_path / "frames_all.csv"
    pd.DataFrame(rows).to_csv(frames_csv, index=False)
    return frames_csv, packs_dir


def test_dark_frames_are_flagged_not_dropped(tmp_path: Path) -> None:
    frames_csv, packs_dir = make_inputs(tmp_path, [3.0, 7.99, 8.0, 120.0])
    frames = pd.read_csv(frames_csv, dtype=str, keep_default_na=False)
    crops = cr.crop_frames(frames, packs_dir, tmp_path / "crops", CROP_CFG)
    assert list(crops.columns) == cr.CROPS_CSV_COLUMNS
    assert crops["excluded_dark"].tolist() == [True, True, False, False]
    assert crops["exclusion_reason"].tolist() == ["dark", "dark", "", ""]
    assert all(Path(p).is_file() for p in crops["crop_path"])  # dark frames are still cropped
    assert set(crops["crop_side"]) == {round(22 * 1.4)}
    assert Path(crops["crop_path"][0]).parent.name == "P02"


def test_main_is_idempotent_and_force_rewrites(tmp_path: Path) -> None:
    frames_csv, packs_dir = make_inputs(tmp_path, [50.0, 120.0])
    output_dir = tmp_path / "crops"
    config = tmp_path / "config.yaml"
    config.write_text(
        f"own_data:\n  packs_dir: '{packs_dir.as_posix()}'\n  interim_dir: '{tmp_path.as_posix()}'\n"
        f"crop:\n  output_dir: '{output_dir.as_posix()}'\n  padding: 0.2\n  jpeg_quality: 95\n"
        "  min_brightness_px: 8\n",
        encoding="utf-8",
    )
    cr.main(argv=["--config", str(config)])
    crops_csv = output_dir / "crops_all.csv"
    crop_files = sorted(output_dir.rglob("*.jpg"))
    assert crops_csv.is_file() and len(crop_files) == 2

    def mtimes() -> list[int]:
        return [p.stat().st_mtime_ns for p in [crops_csv, *crop_files]]

    before = mtimes()
    cr.main(argv=["--config", str(config)])  # up to date -> skipped
    assert mtimes() == before

    crop_files[0].unlink()  # a missing crop makes the run stale; existing crops are reused, not re-encoded
    kept = crop_files[1].stat().st_mtime_ns
    cr.main(argv=["--config", str(config)])
    assert crop_files[0].is_file() and crop_files[1].stat().st_mtime_ns == kept

    cr.main(argv=["--config", str(config), "--force"])
    assert crop_files[1].stat().st_mtime_ns != kept
