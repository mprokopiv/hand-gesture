"""Unit tests for the presentation example clips (hand_track.demo.example_clips).

Synthetic data only: three persons, a handful of 5-frame clips built to hit
each selection rule (and each exclusion), tiny crops and stored predictions
written to tmp_path. Nothing is trained.
"""

import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from hand_track.demo import example_clips as ec

CLASSES = ["fist", "open_palm", "one_finger", "two_fingers"]
CLASS_NAMES = {
    "fist": "кулак",
    "open_palm": "відкрита долоня",
    "one_finger": "один палець",
    "two_fingers": "два пальці",
}
LIGHTING = {"normal": "нормальне", "bright": "яскраве", "low": "знижене", "backlit": "контрове"}
CAPTIONS = {
    "tile": "№{no} · {gesture} · яскравість {brightness}",
    "candidate": "кандидат {index}",
    "a_missing": "Підхід A (kNN): кисть не виявлено",
    "a_found": "Підхід A (kNN): {cls}",
    "b": "Підхід B (MobileNetV2): {cls} {p}",
    "context": "Номер учасника: {no}, освітлення: {lighting}",
    "row_context": "Учасник {no} · {gesture} · {lighting} освітлення",
}
# (person, clip_id, gesture, lighting, A detected per frame, A right when detected, B right, B prob, A prob,
#  dark frame, mirrored, brightness)
CLIPS = [
    ("P01", "E5_fist", "fist", "low", [0] * 5, True, True, 0.9, 0.8, False, False, 40.0),  # low #1
    ("P02", "E5_fist", "fist", "backlit", [1] * 5, True, False, 0.9, 0.8, False, False, 30.0),  # same clip_id
    ("P02", "E6_one_finger", "one_finger", "low", [0] * 5, True, True, 0.6, 0.8, False, False, 45.5),  # low #2
    ("P03", "E7_open_palm", "open_palm", "low", [0] * 5, True, False, 0.9, 0.8, False, False, 35.0),  # B wrong
    ("P03", "E8_fist", "fist", "low", [0] * 5, True, True, 0.95, 0.8, True, False, 20.0),  # a dark frame
    ("P01", "E9_fist", "fist", "low", [0] * 5, True, True, 0.99, 0.8, False, True, 50.0),  # mirrored
    (
        "P02",
        "E2_two_fingers",
        "two_fingers",
        "bright",
        [1] * 5,
        True,
        False,
        0.7,
        0.8,
        False,
        False,
        150.0,
    ),  # bright #2
    ("P03", "E2_fist", "fist", "bright", [1, 1, 0, 1, 1], True, False, 0.7, 0.99, False, False, 160.0),  # A misses one
    ("P03", "E3_open_palm", "open_palm", "bright", [1] * 5, True, False, 0.8, 0.95, False, False, 140.0),  # bright #1
    ("P01", "E4_fist", "fist", "bright", [1] * 5, True, True, 0.9, 0.97, False, False, 145.0),  # B right
    ("P01", "E3_one_finger", "one_finger", "normal", [1] * 5, True, False, 0.9, 0.97, False, False, 100.0),  # normal
]


def probs(true: str, right: bool, p: float) -> list[float]:
    target = CLASSES.index(true) if right else (CLASSES.index(true) + 1) % 4
    out = [(1 - p) / 3] * 4
    out[target] = p
    return out


def write_dataset(tmp_path: Path) -> Path:
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    frames, crops, marks, a_rows, b_rows = [], [], [], [], []
    hand = np.column_stack([np.linspace(0.3, 0.7, 21), np.linspace(0.8, 0.2, 21), np.zeros(21)])
    for person, clip_id, gesture, lighting, a_det, a_right, b_right, b_p, a_p, dark, mirrored, bright in CLIPS:
        for i in range(5):
            fid = f"{person}_S1_{clip_id}_f{i + 1}"
            path = crops_dir / f"{fid}.png"
            cv2.imwrite(str(path), np.full((32, 32, 3), int(bright), dtype=np.uint8))
            is_dark = dark and i == 0
            frames.append({"frame_id": fid, "participant_id": person, "clip_id": clip_id, "gesture": gesture,
                           "lighting_level": lighting, "frame_index": i + 1, "hand": "right"})  # fmt: skip
            crops.append({"frame_id": fid, "participant_id": person, "crop_path": path.as_posix(),
                          "brightness_px": bright, "excluded_dark": is_dark, "mirrored_fix": mirrored})  # fmt: skip
            found = bool(a_det[i])
            mark = {"frame_id": fid, "found": found}
            mark.update({f"{a}{k}": (hand[k, j] if found else np.nan) for k in range(21) for j, a in enumerate("xyz")})
            marks.append(mark)
            if is_dark:
                continue  # stored predictions only cover non-dark frames
            a_proba = probs(gesture, a_right, a_p) if found else [np.nan] * 4
            a_rows.append({"frame_id": fid, "classifier": "knn", "feature_set": "GEOM", "pca": "none",
                           "train_fraction": 1.0, "has_prediction": found,
                           "pred": CLASSES[int(np.argmax(a_proba))] if found else "",
                           **dict(zip([f"p_{c}" for c in CLASSES], a_proba))})  # fmt: skip
            b_proba = probs(gesture, b_right, b_p)
            b_rows.append({"frame_id": fid, "participant_id": person, "outer_fold": "F1", "has_prediction": True,
                           "pred": CLASSES[int(np.argmax(b_proba))],
                           **dict(zip([f"p_{c}" for c in CLASSES], b_proba))})  # fmt: skip
    own, landmarks_dir, processed, cnn = (tmp_path / d for d in ("own", "marks", "processed", "cnn"))
    for d in (own, landmarks_dir, processed, cnn):
        d.mkdir()
    pd.DataFrame(frames).to_csv(own / "frames_all.csv", index=False)
    pd.DataFrame(crops).to_csv(crops_dir / "crops_all.csv", index=False)
    pd.DataFrame(marks).to_csv(landmarks_dir / "landmarks.csv", index=False)
    other = pd.DataFrame(a_rows).assign(classifier="svm")  # another family must be ignored
    pd.concat([pd.DataFrame(a_rows), other]).to_csv(processed / "classical_predictions.csv", index=False)
    b = pd.DataFrame(b_rows)
    b.iloc[: len(b) // 2].to_csv(cnn / "mobilenet_v2_finetune_s42_F1.csv", index=False)
    b.iloc[len(b) // 2 :].to_csv(cnn / "mobilenet_v2_finetune_s42_F2.csv", index=False)
    b.assign(p_fist=1.0, p_open_palm=0.0, p_one_finger=0.0, p_two_fingers=0.0, pred="fist").to_csv(
        cnn / "mobilenet_v2_finetune_s43_F1.csv", index=False
    )  # another seed must be ignored

    t = tmp_path.as_posix()
    settings = {
        "gesture_classes": CLASSES,
        "own_data": {"interim_dir": f"{t}/own", "frames_per_clip": 5},
        "crop": {"output_dir": f"{t}/crops"},
        "landmarks_on_crops": {"output_csv": f"{t}/marks/landmarks.csv"},
        "models": {"classical": {"predictions_csv": f"{t}/processed/classical_predictions.csv"},
                   "cnn": {"predictions_dir": f"{t}/cnn"}},
        "evaluation": {"article": {"participant_display": {"P01": 1, "P02": 2, "P03": 3},
                                   "labels": {"lighting_level": LIGHTING}}},
        "demo": {
            "output_dir": f"{t}/demo_out", "font_paths": ["DejaVuSans.ttf"], "class_names": CLASS_NAMES,
            "examples": {
                "a_model": {"classifier": "knn", "feature_set": "GEOM", "pca": "none", "train_fraction": 1.0},
                "b_model": {"backbone": "mobilenet_v2", "regime": "finetune", "seed": 42},
                "low_lighting": ["low", "backlit"], "bright_lighting": ["bright"], "n_candidates": 8,
                "frame_position": 3, "tile_size": 80, "grid_columns": 4, "tile_font_size": 10,
                "figure_width_cm": 16, "figure_dpi": 300, "figure_gap_px": 30, "figure_font_size": 36,
                "row_width_cm": 26, "row_gap_px": 40, "row_font_size_max": 48, "row_font_size_min": 14,
                "brightness_decimals": 1, "probability_decimals": 2, "captions": CAPTIONS,
            },
        },
    }  # fmt: skip
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return config


@pytest.fixture
def prepared(tmp_path: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    config = ec.load_config(write_dataset(tmp_path))
    frames, clips, display = ec.prepare(config)
    return config, frames, clips, display


def keys(df: pd.DataFrame) -> list[tuple[str, str]]:
    return list(zip(df["participant_id"], df["clip_id"]))


def test_candidates_follow_the_rules(prepared) -> None:
    config, _frames, clips, _display = prepared
    groups = ec.select_candidates(clips, config["demo"]["examples"], 5)
    # (a) low/backlit, A no hand on any frame, B right; sorted by B confidence (0.9 before 0.6)
    assert keys(groups["low"]) == [("P01", "E5_fist"), ("P02", "E6_one_finger")]
    # (b) bright, A right on all 5 frames, B wrong; sorted by A confidence (0.95 before 0.8)
    assert keys(groups["bright"]) == [("P03", "E3_open_palm"), ("P02", "E2_two_fingers")]
    excluded = {("P03", "E8_fist"), ("P01", "E9_fist")}  # dark frame, mirrored
    assert not excluded & set(keys(clips[clips["eligible"]].reset_index()))


def test_n_candidates_limits_each_group(prepared) -> None:
    config, _frames, clips, _display = prepared
    groups = ec.select_candidates(clips, {**config["demo"]["examples"], "n_candidates": 1}, 5)
    assert len(groups["low"]) == 1 and len(groups["bright"]) == 1


def test_clip_key_includes_participant(prepared) -> None:
    _config, _frames, clips, _display = prepared
    same_id = clips.xs("E5_fist", level="clip_id")
    assert list(same_id.index) == ["P01", "P02"]  # two clips, not merged
    assert same_id.loc["P01", "a_n_detected"] == 0 and same_id.loc["P02", "a_n_detected"] == 5
    assert same_id.loc["P01", "a_pred"] == "none" and same_id.loc["P02", "a_pred"] == "fist"


def test_shown_frame_is_the_third(prepared) -> None:
    _config, _frames, clips, _display = prepared
    assert clips.loc[("P02", "E6_one_finger"), "shown_frame_id"] == "P02_S1_E6_one_finger_f3"


def test_captions_use_numbers_classes_and_decimal_comma(prepared) -> None:
    config, _frames, clips, display = prepared
    ex = config["demo"]["examples"]
    groups = ec.select_candidates(clips, ex, 5)
    low, bright = groups["low"].iloc[1], groups["bright"].iloc[0]
    assert display == {"P01": 1, "P02": 2, "P03": 3}
    assert ec.tile_lines(low, 1, display[low["participant_id"]], ex, CLASS_NAMES) == [
        "№2 · один палець · яскравість 45,5", "кандидат 1"]  # fmt: skip
    assert ec.example_lines(low, display[low["participant_id"]], ex, CLASS_NAMES, LIGHTING) == [
        "Підхід A (kNN): кисть не виявлено", "Підхід B (MobileNetV2): один палець 0,60",
        "Номер учасника: 2, освітлення: знижене"]  # fmt: skip
    lines = ec.example_lines(bright, display[bright["participant_id"]], ex, CLASS_NAMES, LIGHTING)
    assert lines[0] == "Підхід A (kNN): відкрита долоня" and lines[2].endswith("яскраве")
    assert lines[1] == "Підхід B (MobileNetV2): один палець 0,80"  # B is wrong on this open palm


def test_no_code_or_clip_text_in_any_caption(prepared) -> None:
    config, _frames, clips, display = prepared
    ex = config["demo"]["examples"]
    lines = []
    for group in ec.select_candidates(clips, ex, 5).values():
        for i, c in group.iterrows():
            no = display[c["participant_id"]]
            lines += ec.tile_lines(c, i, no, ex, CLASS_NAMES) + ec.example_lines(c, no, ex, CLASS_NAMES, LIGHTING)
    assert lines
    for line in lines:
        assert not re.match(r"^P\d+$", line.strip()) and not re.search(r"\bP\d+\b", line), line
        assert "clip" not in line.lower() and not re.search(r"E\d+_", line), line
        assert not re.search(r"\d\.\d", line), line


def test_writes_only_to_the_demo_output(tmp_path: Path) -> None:
    config = write_dataset(tmp_path)
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    ec.main(argv=["--config", str(config), "--candidates"])
    ec.main(argv=["--config", str(config), "--pick", "1", "0"])
    ec.main(argv=["--config", str(config), "--pick-low", "0", "1", "--pick-bright", "1"])
    after = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    changed = {p for p in after if before.get(p) != after[p]}
    out = tmp_path / "demo_out"
    assert changed == {out / name for name in ("candidates_low.png", "candidates_bright.png", "example_clips.png",
                                               "example_low.png", "example_bright.png")}  # fmt: skip
    assert all(before[p] == after[p] for p in before)  # no input touched
    from PIL import Image

    with Image.open(out / "example_clips.png") as im:
        assert im.width == round(16 / 2.54 * 300) and round(im.info["dpi"][0]) == 300


def test_pick_out_of_range_and_stale_display(tmp_path: Path) -> None:
    config_path = write_dataset(tmp_path)
    with pytest.raises(ValueError, match="out of range"):
        ec.main(argv=["--config", str(config_path), "--pick", "5", "0"])
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    settings["evaluation"]["article"]["participant_display"] = {"P01": 1, "P02": 2}
    config_path.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="participant_display"):
        ec.main(argv=["--config", str(config_path), "--candidates"])


# --- mode 3: one row per group ----------------------------------------------------------------------------


def count_tiles(path: Path) -> int:
    """Number of non-white runs across the top pixel row (tiles are separated by white gaps)."""
    from PIL import Image

    with Image.open(path) as im:
        row = np.asarray(im.convert("L"))[5]
    dark = row < 250
    return int(dark[0]) + int(np.sum(dark[1:] & ~dark[:-1]))


@pytest.mark.parametrize(("low", "bright"), [(["0", "1"], ["1"]), (["1"], ["0", "1"]), (["0"], ["0"])])
def test_rows_have_one_tile_per_index_and_26_cm(tmp_path: Path, low: list[str], bright: list[str]) -> None:
    from PIL import Image

    config = write_dataset(tmp_path)
    ec.main(argv=["--config", str(config), "--pick-low", *low, "--pick-bright", *bright])
    out = tmp_path / "demo_out"
    for name, indices in (("example_low.png", low), ("example_bright.png", bright)):
        assert count_tiles(out / name) == len(indices), name
        with Image.open(out / name) as im:
            assert im.width == round(26 / 2.54 * 300) and round(im.info["dpi"][0]) == 300


def test_row_layout_is_exact_with_equal_gaps() -> None:
    for n in (1, 2, 3, 4):
        side, xs = ec.row_layout(n, 3071, 40)
        gaps = [b - (a + side) for a, b in zip(xs, xs[1:])]
        assert all(g == 40 for g in gaps)
        assert 0 <= xs[0] and xs[-1] + side <= 3071 and 3071 - (xs[-1] + side) - xs[0] in (0, 1)


def test_row_captions(prepared) -> None:
    config, _frames, clips, display = prepared
    ex = config["demo"]["examples"]
    groups = ec.select_candidates(clips, ex, 5)
    low, bright = groups["low"].iloc[1], groups["bright"].iloc[0]
    assert ec.row_lines(low, display[low["participant_id"]], ex, CLASS_NAMES, LIGHTING) == [
        "Підхід A (kNN): кисть не виявлено", "Підхід B (MobileNetV2): один палець 0,60",
        "Учасник 2 · один палець · знижене освітлення"]  # fmt: skip
    lines = ec.row_lines(bright, display[bright["participant_id"]], ex, CLASS_NAMES, LIGHTING)
    assert lines == ["Підхід A (kNN): відкрита долоня", "Підхід B (MobileNetV2): один палець 0,80",
                     "Учасник 3 · відкрита долоня · яскраве освітлення"]  # fmt: skip
    for line in lines:
        assert not re.search(r"\bP\d+\b", line) and "clip" not in line.lower() and not re.search(r"\d\.\d", line)


def test_fit_font_keeps_captions_inside_the_tile() -> None:
    lines = ["Підхід B (MobileNetV2): відкрита долоня 0,99", "Учасник 9 · відкрита долоня · контрове освітлення"]
    font = ec.fit_font(["DejaVuSans.ttf"], lines, 997, 48, 14)
    assert all(2 * ec.caption_padding(font.size) + font.getlength(line) <= 997 for line in lines)
    bigger = ec.load_font(["DejaVuSans.ttf"], font.size + 1)
    assert font.size == 48 or any(2 * ec.caption_padding(bigger.size) + bigger.getlength(ln) > 997 for ln in lines)


@pytest.mark.parametrize(
    "extra",
    [["--pick-low", "0"], ["--pick-bright", "0"], ["--pick-low", "0", "0", "0", "0", "0", "--pick-bright", "0"],
     ["--pick", "0", "0", "--pick-bright", "0"]],
)  # fmt: skip
def test_row_mode_argument_errors(tmp_path: Path, extra: list[str]) -> None:
    config = write_dataset(tmp_path)
    with pytest.raises(SystemExit):
        ec.main(argv=["--config", str(config), *extra])


def test_row_index_out_of_range(tmp_path: Path) -> None:
    config = write_dataset(tmp_path)
    with pytest.raises(ValueError, match="out of range"):
        ec.main(argv=["--config", str(config), "--pick-low", "0", "--pick-bright", "7"])
