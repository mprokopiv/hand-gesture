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
from tests._timing import age_files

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
    age_files(frames_csv)  # the only input outputs_are_fresh compares by mtime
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

    age_files(crop_files[1])  # so a re-encode under --force is guaranteed to change the mtime
    kept = crop_files[1].stat().st_mtime_ns
    cr.main(argv=["--config", str(config), "--force"])
    assert crop_files[1].stat().st_mtime_ns != kept


# ─── horizontal-flip fix (crop.hflip_rules) ──────────────────────────────────

RULES = [{"participant_id": "P01", "hand": "left"}, {"participant_id": "P03", "hand": "left"}]


def make_flip_inputs(tmp_path: Path) -> tuple[pd.DataFrame, Path]:
    """Asymmetric 64x36 frames (white marker in the left half) for several participant/hand pairs."""
    packs_dir = tmp_path / "packs"
    (packs_dir / "pack" / "frames").mkdir(parents=True)
    roi = (0.1, 0.2, 0.3, 0.5)
    rows = []
    for participant, hand in [("P01", "left"), ("P01", "right"), ("P03", "left"), ("P02", "left")]:
        frame_id = f"{participant}_{hand}"
        image = np.full((36, 64, 3), 20, dtype=np.uint8)
        image[10:26, 8:20] = 255
        cv2.imwrite(str(packs_dir / "pack" / "frames" / f"{frame_id}.png"), image)
        rows.append(
            {
                "frame_id": frame_id,
                "participant_id": participant,
                "hand": hand,
                "pack_id": "pack",
                "filename": f"frames/{frame_id}.png",
                "roi_x": roi[0],
                "roi_y": roi[1],
                "roi_w": roi[2],
                "roi_h": roi[3],
                "width": 64,
                "height": 36,
                "brightness_px": 100,
            }
        )
    return pd.DataFrame(rows).astype(str), packs_dir


def marker_center_x(crop_path: str) -> float:
    grey = cv2.imread(crop_path, cv2.IMREAD_GRAYSCALE)
    return float(np.nonzero(grey > 200)[1].mean()) / grey.shape[1]


def test_mirror_roi_formula() -> None:
    assert cr.mirror_roi((0.1, 0.2, 0.3, 0.5)) == pytest.approx((0.6, 0.2, 0.3, 0.5))


def test_needs_hflip_only_for_matching_pairs() -> None:
    assert cr.needs_hflip("P01", "left", RULES) and cr.needs_hflip("P03", "left", RULES)
    assert not cr.needs_hflip("P01", "right", RULES)
    assert not cr.needs_hflip("P02", "left", RULES)
    assert not cr.needs_hflip("P01", "left", None)


def test_crop_hand_mirrored_moves_marker_and_roi() -> None:
    image = np.zeros((36, 64, 3), dtype=np.uint8)
    image[:, :16] = 255  # marker in the left quarter
    roi = (0.0, 0.0, 0.5, 0.5)
    plain, _ = cr.crop_hand_mirrored(image, roi, 0.0, mirror=False)
    flipped, (x, _, side) = cr.crop_hand_mirrored(image, roi, 0.0, mirror=True)
    assert plain[:, : side // 2].mean() > plain[:, side // 2 :].mean()
    assert flipped[:, : side // 2].mean() < flipped[:, side // 2 :].mean()
    assert x == round(0.5 * 64)  # ROI' = 1 - 0 - 0.5


def test_rules_mirror_only_matching_frames(tmp_path: Path) -> None:
    frames, packs_dir = make_flip_inputs(tmp_path)
    cfg = {**CROP_CFG, "hflip_rules": RULES}
    crops = cr.crop_frames(frames, packs_dir, tmp_path / "crops", cfg)
    assert dict(zip(crops["frame_id"], crops["mirrored_fix"])) == {
        "P01_left": True,
        "P01_right": False,
        "P03_left": True,
        "P02_left": False,
    }
    centers = dict(zip(crops["frame_id"], (marker_center_x(p) for p in crops["crop_path"])))
    assert centers["P01_left"] > 0.5 and centers["P03_left"] > 0.5  # marker moved to the right
    assert centers["P01_right"] < 0.5 and centers["P02_left"] < 0.5  # untouched


def test_no_rules_matches_current_behaviour(tmp_path: Path) -> None:
    frames, packs_dir = make_flip_inputs(tmp_path)
    base = cr.crop_frames(frames, packs_dir, tmp_path / "a", CROP_CFG)
    empty = cr.crop_frames(frames, packs_dir, tmp_path / "b", {**CROP_CFG, "hflip_rules": []})
    assert not base["mirrored_fix"].any() and not empty["mirrored_fix"].any()
    cols = [c for c in cr.CROPS_CSV_COLUMNS if c != "crop_path"]
    pd.testing.assert_frame_equal(base[cols], empty[cols])
    for a, b in zip(base["crop_path"], empty["crop_path"]):
        assert np.array_equal(cv2.imread(a), cv2.imread(b))
        assert marker_center_x(a) < 0.5


def test_changing_rules_rebuilds_crops(tmp_path: Path) -> None:
    frames, packs_dir = make_flip_inputs(tmp_path)
    frames_csv = tmp_path / "frames_all.csv"
    frames.to_csv(frames_csv, index=False)
    output_dir = tmp_path / "crops"
    config = tmp_path / "config.yaml"

    def write_config(rules: str) -> None:
        config.write_text(
            f"own_data:\n  packs_dir: '{packs_dir.as_posix()}'\n  interim_dir: '{tmp_path.as_posix()}'\n"
            f"crop:\n  output_dir: '{output_dir.as_posix()}'\n  padding: 0.2\n  jpeg_quality: 95\n"
            f"  min_brightness_px: 8\n  hflip_rules: {rules}\n",
            encoding="utf-8",
        )

    # outputs_are_fresh compares crops_all.csv with frames_all.csv by mtime (the rules enter through the stored
    # mirrored_fix, not the config mtime); back-date the input so a coarse filesystem clock cannot make them equal.
    age_files(frames_csv)

    write_config("[]")
    cr.main(argv=["--config", str(config)])
    crops_csv = output_dir / "crops_all.csv"
    assert not pd.read_csv(crops_csv)["mirrored_fix"].any()
    assert cr.outputs_are_fresh(frames_csv, crops_csv, [])
    assert not cr.outputs_are_fresh(frames_csv, crops_csv, RULES)
    crop_files = {fid: Path(p) for fid, p in pd.read_csv(crops_csv)[["frame_id", "crop_path"]].itertuples(index=False)}
    age_files(*crop_files.values())  # a rebuilt crop is then guaranteed a different mtime; reused ones keep theirs
    before = {fid: p.stat().st_mtime_ns for fid, p in crop_files.items()}

    write_config("[{participant_id: P01, hand: left}]")
    cr.main(argv=["--config", str(config)])
    table = pd.read_csv(crops_csv).set_index("frame_id")
    assert table["mirrored_fix"].to_dict() == {
        "P01_left": True,
        "P01_right": False,
        "P03_left": False,
        "P02_left": False,
    }
    assert marker_center_x(table.loc["P01_left", "crop_path"]) > 0.5  # the affected crop was rebuilt mirrored
    after = {fid: p.stat().st_mtime_ns for fid, p in crop_files.items()}
    assert after["P01_left"] != before["P01_left"]
    for fid in ("P01_right", "P03_left", "P02_left"):  # unaffected crops are reused, not re-encoded
        assert after[fid] == before[fid], fid
        assert marker_center_x(table.loc[fid, "crop_path"]) < 0.5
    assert cr.outputs_are_fresh(frames_csv, crops_csv, [{"participant_id": "P01", "hand": "left"}])
