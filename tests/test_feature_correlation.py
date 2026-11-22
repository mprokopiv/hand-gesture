"""Unit tests for the descriptive feature correlation (hand_track.analysis.feature_correlation)."""

import numpy as np
import pandas as pd
import pytest

from hand_track.analysis import feature_correlation as fc
from hand_track.features.build_feature_matrix import FEATURE_COLUMNS

OUTER = {"F1": ["P01", "P02"], "F2": ["P03", "P04"], "F3": ["P05", "P06"], "F4": ["P07", "P08"]}
GROUPS = [
    {"prefix": "theta_", "name": "Кути згину"},
    {"prefix": "dist_", "suffix_not": "_wrist", "name": "Відстані між кінчиками"},
    {"prefix": "dist_", "suffix": "_wrist", "name": "Відстані від кінчиків до зап'ястя"},
    {"prefix": "ext_", "name": "Ступінь випрямлення"},
    {"prefix": "spread_", "name": "Кути розкриття"},
]


def make_frames(seed: int = 0, n_per_person: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for fold, persons in OUTER.items():
        for person in persons:
            base = rng.normal(size=(n_per_person, len(FEATURE_COLUMNS)))
            base[:, 1] = 2 * base[:, 0] + rng.normal(scale=0.05, size=n_per_person)  # strongly correlated pair
            base[:, 2] = -base[:, 0] + rng.normal(scale=0.05, size=n_per_person)  # strongly anti-correlated
            for i, values in enumerate(base):
                rows.append({"frame_id": f"{person}_{i}", "participant_id": person, "outer_fold": fold,
                             **dict(zip(FEATURE_COLUMNS, values))})  # fmt: skip
    return pd.DataFrame(rows)


def test_matrix_is_symmetric_with_unit_diagonal() -> None:
    r = fc.pearson(make_frames())
    assert list(r.columns) == FEATURE_COLUMNS and list(r.index) == FEATURE_COLUMNS
    np.testing.assert_allclose(r.to_numpy(), r.to_numpy().T, atol=1e-12)
    np.testing.assert_allclose(np.diag(r.to_numpy()), 1.0, atol=1e-12)
    assert (r.to_numpy() <= 1 + 1e-12).all() and (r.to_numpy() >= -1 - 1e-12).all()


def test_fold_matrices_use_training_persons_only() -> None:
    frames = make_frames()
    per_fold = fc.fold_matrices(frames, list(OUTER))
    assert set(per_fold) == set(OUTER)
    train = frames[~frames["participant_id"].isin(OUTER["F2"])]
    pd.testing.assert_frame_equal(per_fold["F2"], fc.pearson(train))
    assert not per_fold["F2"].equals(fc.pearson(frames))


def test_correlated_pairs_and_stability() -> None:
    frames = make_frames()
    r_all = fc.pearson(frames)
    per_fold = fc.fold_matrices(frames, list(OUTER))
    pairs = fc.correlated_pairs(r_all, per_fold, 0.9)
    assert list(pairs.columns) == fc.PAIR_COLUMNS
    found = {(a, b) for a, b in zip(pairs["feature_1"], pairs["feature_2"])}
    f0, f1, f2 = FEATURE_COLUMNS[:3]
    assert {(f0, f1), (f0, f2), (f1, f2)} <= found
    assert pairs["stable_all_folds"].all()
    assert (pairs["r_all"].abs() >= 0.9).all() and (pairs["r_min_fold"] <= pairs["r_max_fold"]).all()
    negative = pairs[(pairs["feature_1"] == f0) & (pairs["feature_2"] == f2)].iloc[0]
    assert negative["r_all"] < -0.9 and negative["r_max_fold"] < 0


def test_unstable_pair_is_flagged() -> None:
    features = FEATURE_COLUMNS[:2]
    r_all = pd.DataFrame([[1.0, 0.95], [0.95, 1.0]], index=features, columns=features)
    folds = {f: r_all.copy() for f in OUTER}
    folds["F3"] = pd.DataFrame([[1.0, 0.85], [0.85, 1.0]], index=features, columns=features)
    pairs = fc.correlated_pairs(r_all, folds, 0.9)
    assert len(pairs) == 1 and not pairs["stable_all_folds"].iloc[0] and pairs["r_min_fold"].iloc[0] == 0.85


def test_feature_groups_follow_the_feature_order() -> None:
    spans = fc.feature_groups(FEATURE_COLUMNS, GROUPS)
    assert [(name, end - start) for name, start, end in spans] == [
        ("Кути згину", 14), ("Відстані між кінчиками", 10), ("Відстані від кінчиків до зап'ястя", 5),
        ("Ступінь випрямлення", 5), ("Кути розкриття", 4)]  # fmt: skip
    with pytest.raises(ValueError):
        fc.feature_groups(FEATURE_COLUMNS, GROUPS[:4])  # spread angles left without a group
