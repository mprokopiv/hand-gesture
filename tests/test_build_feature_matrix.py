"""Unit tests for Stage 6 geometric features (hand_track.features.build_feature_matrix).

Uses synthetic 21-point hands built from straight segments, so the
expected angles and ratios are known exactly.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hand_track.features import build_feature_matrix as bf
from hand_track.preprocessing import normalize as nz
from tests._timing import age_files


def straight_hand() -> np.ndarray:
    """Wrist at the origin, every finger a straight ray from the wrist (all joints collinear)."""
    points = np.zeros((21, 3))
    directions = {"thumb": -50, "index": -15, "middle": 0, "ring": 15, "pinky": 30}
    for name, degrees in directions.items():
        d = np.array([np.sin(np.radians(degrees)), np.cos(np.radians(degrees)), 0.0])
        start = 0.5 if name == "thumb" else 1.0  # thumb CMC (1) is closer to the wrist
        for step, landmark in enumerate(bf.FINGERS[name]):
            points[landmark] = d * (start + 0.4 * step)
    return points


def random_rotation(seed: int = 0) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def test_exactly_38_named_features() -> None:
    assert len(bf.FEATURE_COLUMNS) == 38 == len(set(bf.FEATURE_COLUMNS))
    groups = {p: [c for c in bf.FEATURE_COLUMNS if c.startswith(p)] for p in ("theta_", "dist_", "ext_", "spread_")}
    assert [len(v) for v in groups.values()] == [14, 15, 5, 4]
    assert {"theta_thumb_mcp", "theta_thumb_ip", "theta_index_mcp", "theta_pinky_dip"} <= set(groups["theta_"])
    assert "theta_thumb_dip" not in bf.FEATURE_COLUMNS
    assert {"dist_thumb_index", "dist_ring_pinky", "dist_thumb_wrist", "dist_pinky_wrist"} <= set(groups["dist_"])
    assert groups["spread_"] == ["spread_thumb_index", "spread_index_middle", "spread_middle_ring", "spread_ring_pinky"]
    assert list(bf.compute_features(straight_hand()[None]).columns) == bf.FEATURE_COLUMNS


def test_straight_finger_angle_is_pi_and_extension_is_one() -> None:
    features = bf.compute_features(straight_hand()[None]).iloc[0]
    thetas = features[[c for c in bf.FEATURE_COLUMNS if c.startswith("theta_")]]
    assert thetas.to_numpy() == pytest.approx(np.pi, abs=1e-6)
    assert features[[f"ext_{f}" for f in bf.FINGER_NAMES]].to_numpy() == pytest.approx(1.0)
    assert features["spread_index_middle"] == pytest.approx(np.radians(15))
    assert features["spread_thumb_index"] == pytest.approx(np.radians(35))


def test_bent_joint_gives_90_degrees_and_extension_below_one() -> None:
    points = straight_hand()
    mcp, pip, dip, tip = bf.FINGERS["middle"]  # middle finger runs along +y
    points[dip] = points[pip] + [0.4, 0.0, 0.0]  # bend 90 degrees at PIP
    points[tip] = points[dip] + [0.4, 0.0, 0.0]
    features = bf.compute_features(points[None]).iloc[0]
    assert features["theta_middle_pip"] == pytest.approx(np.pi / 2)
    assert features["theta_middle_dip"] == pytest.approx(np.pi)
    assert features["ext_middle"] < 1


def test_angles_and_extension_invariant_to_shift_scale_rotation() -> None:
    points = straight_hand()
    points[list(bf.FINGERS["index"][2:])] += [0.2, -0.1, 0.15]  # bend the finger so angles are not trivial
    moved = (points @ random_rotation().T) * 2.5 + np.array([10.0, -3.0, 4.0])
    a, b = bf.compute_features(points[None]).iloc[0], bf.compute_features(moved[None]).iloc[0]
    invariant = [c for c in bf.FEATURE_COLUMNS if c.startswith(("theta_", "ext_", "spread_"))]
    assert b[invariant].to_numpy() == pytest.approx(a[invariant].to_numpy())


def test_distances_in_n2_invariant_to_shift_and_scale() -> None:
    points = straight_hand()
    points[9] = points[0] + [0.0, 1.0, 0.0]  # palm reference must be non-degenerate (it is)
    n2_a = nz.normalize_n2(points[None])
    n2_b = nz.normalize_n2((points * 7.0 + [3.0, 1.0, -2.0])[None])
    distances = [c for c in bf.FEATURE_COLUMNS if c.startswith("dist_")]
    fa, fb = bf.compute_features(n2_a).iloc[0], bf.compute_features(n2_b).iloc[0]
    assert fb[distances].to_numpy() == pytest.approx(fa[distances].to_numpy())
    assert np.linalg.norm(n2_a[0, 9]) == pytest.approx(1.0)


def test_nan_rows_give_nan_features() -> None:
    points = np.stack([straight_hand(), np.full((21, 3), np.nan)])
    features = bf.compute_features(points)
    assert features.iloc[0].notna().all() and features.iloc[1].isna().all()


def write_n2(tmp_path: Path) -> Path:
    """coords_N2.csv for one valid and one not-found frame, plus a config pointing at it."""
    n2 = nz.normalize_n2(straight_hand()[None])[0]
    rows = []
    for i, (found, dark) in enumerate([(True, False), (False, False), (True, True)]):
        keys = {c: "x" for c in nz.KEY_COLUMNS}
        keys.update(frame_id=f"f{i}", participant_id="P02", outer_fold="F4", found=found, excluded_dark=dark)
        values = n2[1:].reshape(-1) if found else np.full(60, np.nan)
        rows.append({**keys, **dict(zip(nz.coord_columns(include_wrist=False), values))})
    out_dir = tmp_path / "processed"
    out_dir.mkdir()
    pd.DataFrame(rows).to_csv(out_dir / "coords_N2.csv", index=False)
    config = tmp_path / "config.yaml"
    config.write_text(
        f"normalization:\n  output_dir: '{out_dir.as_posix()}'\n"
        f"features:\n  input_strategy: N2\n  output_csv: '{(out_dir / 'features_geom.csv').as_posix()}'\n"
        f"  summary_table: '{(tmp_path / 'tables' / 'features_summary.csv').as_posix()}'\n",
        encoding="utf-8",
    )
    return config


def test_main_keeps_not_found_rows_and_summarizes(tmp_path: Path) -> None:
    config = write_n2(tmp_path)
    bf.main(argv=["--config", str(config)])
    table = pd.read_csv(tmp_path / "processed" / "features_geom.csv")
    assert list(table.columns) == nz.KEY_COLUMNS + bf.FEATURE_COLUMNS
    assert len(table) == 3 and table.loc[1, bf.FEATURE_COLUMNS].isna().all()
    summary = pd.read_csv(tmp_path / "tables" / "features_summary.csv")
    assert list(summary.columns) == ["feature", "n_valid", "n_nan", "mean", "std", "min", "max"]
    assert summary["feature"].tolist() == bf.FEATURE_COLUMNS
    assert set(summary["n_valid"]) == {1} and set(summary["n_nan"]) == {0}  # only the found, non-dark frame


def test_main_is_idempotent(tmp_path: Path) -> None:
    config = write_n2(tmp_path)
    outputs = [tmp_path / "processed" / "features_geom.csv", tmp_path / "tables" / "features_summary.csv"]
    age_files(tmp_path / "processed" / "coords_N2.csv")  # the input compared by mtime
    bf.main(argv=["--config", str(config)])
    mtimes = [p.stat().st_mtime_ns for p in outputs]
    bf.main(argv=["--config", str(config)])
    assert [p.stat().st_mtime_ns for p in outputs] == mtimes
    age_files(*outputs)  # so a rewrite under --force is guaranteed to change the mtimes
    mtimes = [p.stat().st_mtime_ns for p in outputs]
    bf.main(argv=["--config", str(config), "--force"])
    assert [p.stat().st_mtime_ns for p in outputs] != mtimes
