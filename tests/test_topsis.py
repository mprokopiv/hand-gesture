"""Unit tests for TOPSIS (hand_track.analysis.topsis) and the TOPSIS runner's variant logic."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hand_track.analysis import run_topsis as rt
from hand_track.analysis.topsis import sensitivity, topsis, topsis_full, weight_grid

# Hand-computed example. Columns: benefit, benefit, cost; column norms 5, 5, 10.
#   r = [[0.6, 0, 0.6], [0.8, 0.6, 0.8], [0, 0.8, 0]];  w = (0.5, 0.25, 0.25)
#   v = [[0.30, 0, 0.15], [0.40, 0.15, 0.20], [0, 0.20, 0]]
#   ideal = (0.40, 0.20, 0.00), anti-ideal = (0.00, 0.00, 0.20)
#   D*  = (sqrt(0.0725), sqrt(0.0425), sqrt(0.16)) = (0.269258, 0.206155, 0.400000)
#   D°  = (sqrt(0.0925), sqrt(0.1825), sqrt(0.08)) = (0.304138, 0.427200, 0.282843)
#   C   = D° / (D* + D°) = (0.530415, 0.674503, 0.414214)  ->  ranks (2, 1, 3)
X = np.array([[3.0, 0.0, 6.0], [4.0, 3.0, 8.0], [0.0, 4.0, 0.0]])
W = np.array([0.5, 0.25, 0.25])
BENEFIT = np.array([True, True, False])


def test_hand_computed_3x3() -> None:
    res = topsis_full(X, W, BENEFIT)
    np.testing.assert_allclose(res.d_best, [0.269258, 0.206155, 0.4], atol=1e-6)
    np.testing.assert_allclose(res.d_worst, [0.304138, 0.427200, 0.282843], atol=1e-6)
    np.testing.assert_allclose(res.closeness, [0.530415, 0.674503, 0.414214], atol=1e-6)
    closeness, ranks = topsis(X, W, BENEFIT)
    assert list(ranks) == [2, 1, 3]
    np.testing.assert_allclose(closeness, res.closeness)


def test_improving_a_benefit_criterion_never_lowers_closeness() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = rng.uniform(0.1, 1.0, size=(5, 3))
        w = rng.dirichlet(np.ones(3))
        i, j = rng.integers(0, 5), rng.integers(0, 2)  # columns 0 and 1 are benefits
        before = topsis(x, w, BENEFIT)[0][i]
        better = x.copy()
        better[i, j] *= rng.uniform(1.01, 2.0)
        assert topsis(better, w, BENEFIT)[0][i] >= before - 1e-12


def test_invariant_to_scaling_a_column() -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(0.1, 1.0, size=(6, 3))
    base = topsis(x, W, BENEFIT)
    for j, factor in ((0, 1000.0), (1, 0.001), (2, 37.5)):  # e.g. ms -> s, F1 -> %
        scaled = x.copy()
        scaled[:, j] *= factor
        np.testing.assert_allclose(topsis(scaled, W, BENEFIT)[0], base[0], atol=1e-12)
        assert list(topsis(scaled, W, BENEFIT)[1]) == list(base[1])


def test_dominant_alternative_is_first_for_every_weight() -> None:
    x = np.array([[0.95, 0.99, 10.0], [0.80, 0.90, 20.0], [0.90, 0.85, 30.0], [0.70, 0.95, 25.0]])
    grid = weight_grid(3, 0.1, 0.1)
    for w in grid:
        assert topsis(x, w, BENEFIT)[1][0] == 1
    sens = sensitivity(x, BENEFIT, grid)
    assert sens.loc[0, "share_first"] == 1.0 and sens.loc[0, "max_rank"] == 1


def test_weight_grid() -> None:
    g3, g4 = weight_grid(3, 0.1, 0.1), weight_grid(4, 0.1, 0.1)
    assert len(g3) == 36 and len(g4) == 84  # compositions of 7 and 6 extra steps
    for g in (g3, g4):
        np.testing.assert_allclose(g.sum(axis=1), 1.0)
        assert g.min() >= 0.1 - 1e-12
        assert len({tuple(np.round(row, 6)) for row in g}) == len(g)
    with pytest.raises(ValueError):
        weight_grid(3, 0.3, 0.1)


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        topsis(X, W[:2], BENEFIT)
    with pytest.raises(ValueError):
        topsis(np.array([[0.0, 1.0, 1.0], [0.0, 2.0, 1.0]]), W, BENEFIT)  # all-zero column
    with pytest.raises(ValueError):
        topsis(-X, W, BENEFIT)


# --- runner: variants and K4 ---------------------------------------------------------------------------------

CFG = {
    "weight_step": 0.1, "min_weight": 0.1,
    "scenarios": {"equal": [1, 1, 1], "quality": [0.6, 0.2, 0.2]},
    "scenarios_k4": {"equal": [0.25, 0.25, 0.25, 0.25]},
}  # fmt: skip


def matrix(k4: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"model_id": ["A_knn", "A_svm", "B_mobilenet_v2_finetune", "B_resnet50_frozen"],
                         "approach": ["A", "A", "B", "B"], "K1": [0.87, 0.874, 0.904, 0.62],
                         "K2": [0.876, 0.879, 0.985, 0.982], "K2_abs": [0.766, 0.769, 0.891, 0.613],
                         "K3": [39.0, 39.0, 25.5, 67.1], "K4": k4})  # fmt: skip


def test_rank_all_main_and_k4_variants() -> None:
    ranking, sens = rt.rank_all(matrix([0.1, 0.1, 0.25, np.nan]), CFG)
    assert set(ranking["variant"]) == {"main", "k4"}
    k4_rows = ranking[ranking["variant"] == "k4"]
    assert set(k4_rows["model_id"]) == {"A_knn", "A_svm", "B_mobilenet_v2_finetune"}  # only where K4 exists
    assert set(ranking.loc[ranking["variant"] == "main", "scenario"]) == {"equal", "quality"}
    main = sens[sens["variant"] == "main"]
    assert set(main["n_combinations"]) == {36} and set(sens.loc[sens["variant"] == "k4", "n_combinations"]) == {84}
    w = ranking[(ranking["variant"] == "main") & (ranking["scenario"] == "equal")][["w_K1", "w_K2", "w_K3"]]
    np.testing.assert_allclose(w.iloc[0].to_numpy(), [1 / 3] * 3)  # renormalized
    # every variant is ranked under both K2 definitions
    assert set(zip(ranking["variant"], ranking["k2_definition"])) == {
        ("main", "ratio"), ("main", "abs"), ("k4", "ratio"), ("k4", "abs")}  # fmt: skip
    assert set(zip(sens["variant"], sens["k2_definition"])) == set(zip(ranking["variant"], ranking["k2_definition"]))


def test_no_k4_variant_without_k4() -> None:
    ranking, sens = rt.rank_all(matrix([np.nan] * 4), CFG)
    assert set(ranking["variant"]) == {"main"} and set(sens["variant"]) == {"main"}
    assert set(ranking["k2_definition"]) == {"ratio", "abs"}


def test_k4_values_need_a_complete_summary(tmp_path: Path) -> None:
    path = tmp_path / "k4_summary.csv"
    config = {"models": {"k4": {"summary_table": str(path)}}}
    assert rt.k4_values(config) is None  # no file
    pd.DataFrame({"model_id": ["A_knn", "B_x"], "K4": [0.1, np.nan], "status": ["ok", "incomplete"]}).to_csv(
        path, index=False
    )
    assert rt.k4_values(config) is None  # an incomplete model skips the variant
    pd.DataFrame({"model_id": ["A_knn", "B_x"], "K4": [0.1, 0.25], "status": ["ok", "ok"]}).to_csv(path, index=False)
    assert rt.k4_values(config).to_dict() == {"A_knn": 0.1, "B_x": 0.25}


def test_scenario_with_wrong_length_fails() -> None:
    with pytest.raises(ValueError, match="needs 3 weights"):
        rt.rank_all(matrix([np.nan] * 4), {**CFG, "scenarios": {"equal": [1, 1]}})


# --- K2 definitions ---------------------------------------------------------------------------------------------


def test_abs_k2_is_lower_than_ratio_for_a_uniformly_weak_alternative() -> None:
    levels = pd.DataFrame({"backlit": [0.77, 0.61], "bright": [0.94, 0.63], "low": [0.78, 0.62], "normal": [0.91, 0.62]},
                          index=["strong_but_uneven", "uniformly_weak"])  # fmt: skip
    pooled = pd.Series({"strong_but_uneven": 0.874, "uniformly_weak": 0.624})
    ratio, absolute = rt.k2_values(levels, pooled)
    assert absolute["uniformly_weak"] == pytest.approx(0.61)
    assert ratio["uniformly_weak"] == pytest.approx(0.61 / 0.624)
    assert absolute["uniformly_weak"] < ratio["uniformly_weak"]  # abs no longer rewards being evenly weak
    assert ratio["uniformly_weak"] > ratio["strong_but_uneven"]  # ratio does
    assert absolute["uniformly_weak"] < absolute["strong_but_uneven"]  # abs does not


def test_uniformly_weak_alternative_ranks_lower_with_abs_k2() -> None:
    ranking, _sens = rt.rank_all(matrix([np.nan] * 4), CFG)
    equal = ranking[ranking["scenario"] == "equal"].set_index(["k2_definition", "model_id"])["rank"]
    assert equal[("abs", "B_resnet50_frozen")] >= equal[("ratio", "B_resnet50_frozen")]
    assert equal[("abs", "B_resnet50_frozen")] == 4  # last once its low absolute F1 counts


def test_long_decision_matrix_has_both_definitions() -> None:
    long = rt.long_decision_matrix(matrix([0.1, 0.1, 0.25, np.nan]))
    assert list(long.columns) == ["model_id", "approach", "k2_definition", "K1", "K2", "K3", "K4"]
    ratio = long[long["k2_definition"] == "ratio"].set_index("model_id")["K2"]
    absolute = long[long["k2_definition"] == "abs"].set_index("model_id")["K2"]
    assert ratio["A_knn"] == 0.876 and absolute["A_knn"] == 0.766
