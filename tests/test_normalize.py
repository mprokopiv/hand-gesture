"""Unit tests for Stage 5 normalization (hand_track.preprocessing.normalize).

Uses a synthetic 21-point "hand" — no real landmarks, no MediaPipe.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hand_track.preprocessing import normalize as nz
from tests._timing import age_files


def synthetic_hand(seed: int = 0) -> np.ndarray:
    """(21, 3) crop-normalized coordinates with a non-zero wrist-to-palm distance."""
    rng = np.random.default_rng(seed)
    hand = rng.uniform(0.2, 0.8, size=(21, 3))
    hand[:, 2] = rng.uniform(-0.1, 0.1, size=21)
    hand[9] = hand[0] + [0.0, -0.25, 0.02]
    return hand


def landmarks_df(hands: list[np.ndarray | None], crop: int = 400) -> pd.DataFrame:
    rows = []
    for i, hand in enumerate(hands):
        row = {
            "frame_id": f"P02_S1_E1_R-near_fist_f{i + 1}",
            "participant_id": "P02",
            "found": hand is not None,
            "crop_w": crop,
            "crop_h": crop,
            "excluded_dark": i == 0,
        }
        for k in range(21):
            for a, axis in enumerate("xyz"):
                row[f"{axis}{k}"] = np.nan if hand is None else hand[k, a]
        rows.append(row)
    return pd.DataFrame(rows)


def test_n0_is_raw_and_n1_n2_drop_the_wrist() -> None:
    hand = synthetic_hand()
    tables = nz.normalize_all(landmarks_df([hand]))
    assert tables["N0"].shape[1] == 63
    assert tables["N0"].to_numpy().reshape(21, 3) == pytest.approx(hand)
    for scheme in ("N1", "N2"):
        assert tables[scheme].shape[1] == 60
        assert not {"x0", "y0", "z0"} & set(tables[scheme].columns)
        assert tables[scheme].columns[:3].tolist() == ["x1", "y1", "z1"]


def test_n1_is_pixel_shift_to_wrist() -> None:
    hand = synthetic_hand()
    n1 = nz.normalize_all(landmarks_df([hand], crop=400))["N1"]
    assert n1.loc[0, "x5"] == pytest.approx((hand[5, 0] - hand[0, 0]) * 400)
    assert n1.loc[0, "z5"] == pytest.approx((hand[5, 2] - hand[0, 2]) * 400)


def test_n2_palm_vector_has_unit_norm() -> None:
    n2 = nz.normalize_all(landmarks_df([synthetic_hand(1)]))["N2"]
    assert np.linalg.norm(n2.loc[0, ["x9", "y9", "z9"]].to_numpy(dtype=float)) == pytest.approx(1.0)


def test_n2_distances_invariant_to_shift_and_scale() -> None:
    u = nz.to_pixels(synthetic_hand(2)[None], np.array([400]), np.array([400]))
    moved = u * 3.7 + np.array([120.0, -45.0, 8.0])
    a, b = nz.normalize_n2(u)[0], nz.normalize_n2(moved)[0]
    assert a == pytest.approx(b)
    assert np.linalg.norm(a[8] - a[4]) == pytest.approx(np.linalg.norm(b[8] - b[4]))


def test_zero_palm_distance_gives_nan() -> None:
    hand = synthetic_hand()
    hand[9] = hand[0]
    tables = nz.normalize_all(landmarks_df([hand]))
    assert tables["N2"].isna().all(axis=None)
    assert tables["N1"].notna().all(axis=None)  # N1 does not divide by d


def test_not_found_frame_is_kept_with_nan() -> None:
    lm = landmarks_df([synthetic_hand(), None])
    lm.loc[1, "x3"] = 0.5  # stray value on a not-found row must not leak into the outputs
    tables = nz.normalize_all(lm)
    for table in tables.values():
        assert len(table) == 2
        assert table.iloc[1].isna().all() and table.iloc[0].notna().all()


def write_inputs(tmp_path: Path) -> Path:
    lm = landmarks_df([synthetic_hand(), synthetic_hand(3), None])
    lm.to_csv(tmp_path / "landmarks.csv", index=False)
    pd.DataFrame({"frame_id": lm["frame_id"], "outer_fold": "F4"}).to_csv(tmp_path / "folds.csv", index=False)
    meta = {"gesture": "fist", "hand": "right", "lighting_level": "normal", "background": "plain"}
    pd.DataFrame({"frame_id": lm["frame_id"], **meta, "distance_class": "near"}).to_csv(
        tmp_path / "frames_all.csv", index=False
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        f"landmarks_on_crops:\n  output_csv: '{(tmp_path / 'landmarks.csv').as_posix()}'\n"
        f"folds:\n  outer_csv: '{(tmp_path / 'folds.csv').as_posix()}'\n"
        f"own_data:\n  interim_dir: '{tmp_path.as_posix()}'\n"
        "normalization:\n  strategies: [N0, N1, N2]\n  palm_reference_landmark: 9\n  wrist_landmark: 0\n"
        f"  output_dir: '{(tmp_path / 'out').as_posix()}'\n",
        encoding="utf-8",
    )
    return config


def test_main_writes_keys_and_is_idempotent(tmp_path: Path) -> None:
    config = write_inputs(tmp_path)
    age_files(*nz.input_paths(nz.load_config(config)))  # landmarks, folds and frames_all, compared by mtime
    nz.main(argv=["--config", str(config)])
    outputs = [tmp_path / "out" / f"coords_{s}.csv" for s in nz.SCHEMES]
    n2 = pd.read_csv(outputs[2])
    assert n2.columns[: len(nz.KEY_COLUMNS)].tolist() == nz.KEY_COLUMNS
    assert n2.shape == (3, len(nz.KEY_COLUMNS) + 60)
    assert n2["found"].tolist() == [True, True, False] and n2["excluded_dark"].tolist() == [True, False, False]
    assert set(n2["outer_fold"]) == {"F4"} and n2.loc[2, "x1":].isna().all()

    mtimes = [p.stat().st_mtime_ns for p in outputs]
    nz.main(argv=["--config", str(config)])  # up to date -> skipped
    assert [p.stat().st_mtime_ns for p in outputs] == mtimes
    age_files(*outputs)  # so a rewrite under --force is guaranteed to change the mtimes
    mtimes = [p.stat().st_mtime_ns for p in outputs]
    nz.main(argv=["--config", str(config), "--force"])
    assert [p.stat().st_mtime_ns for p in outputs] != mtimes
