"""TOPSIS ranking of approaches A and B (docs/analysis_protocol.md section 4, Changelog C13).

Alternatives: the three C4 representatives of approach A
(``compare_ab.select_a_representatives``) and every approach B backbone x
regime of ``models.cnn`` (metrics averaged over the seeds).

Criteria (from the reported tables, cross-checked against each other):

- **K1** (benefit): pooled out-of-fold macro-F1 over all non-dark test frames,
  undetected frames counted as errors — ``classical_metrics.csv`` /
  ``cnn_metrics.csv`` (level pooled), checked against the article table T1.
- **K2** (benefit), two definitions (column ``k2_definition``): ``ratio`` —
  worst lighting-level macro-F1 divided by K1, the protocol definition and
  the main one (article table T2, ``K2_min_over_pooled``); ``abs`` — the
  worst lighting-level macro-F1 itself, added after the results as a
  sensitivity analysis of the criterion definition (Changelog C13c).
- **K3** (cost): median time per frame on ``analysis.topsis.timing_device``
  (CPU) — article table T9 (A: MediaPipe on the crop + classifier; B: CNN
  batch 1), checked against ``cnn_timing.csv`` for B.
- **K4** (cost, separate variant ``k4``): K4 from ``models.k4.summary_table``,
  only when every model there has status ``ok``; otherwise the variant is
  skipped with a warning.

Weights: the named ``scenarios`` (equal first) and the sensitivity grid
(``weight_step`` on the simplex, every weight >= ``min_weight``). Outputs:
decision matrix, ranking (every variant x K2 definition x scenario),
sensitivity table and the figure ``topsis_sensitivity.png`` (main variant,
one panel per K2 definition; Ukrainian labels).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hand_track.analysis.topsis import sensitivity, topsis_full, weight_grid
from hand_track.evaluation import compare_ab as ca
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

CRITERIA = ["K1", "K2", "K3", "K4"]
BENEFIT = {"K1": True, "K2": True, "K3": False, "K4": False}
# K2 definitions: "ratio" = worst lighting level / K1 (protocol, main); "abs" = worst lighting-level macro-F1
K2_DEFINITIONS = {"ratio": "K2", "abs": "K2_abs"}
CHECK_TOLERANCE = 1e-5


# --- decision matrix ------------------------------------------------------------------------------------------


def article_table(config: dict[str, Any], name: str) -> pd.DataFrame:
    return pd.read_csv(Path(config["evaluation"]["article"]["output_dir"]) / "tables" / f"{name}.csv")


def alternatives(config: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """(A representatives, ordered model ids of all alternatives)."""
    params = pd.read_csv(config["models"]["classical"]["params_table"], dtype=str, keep_default_na=False)
    reps = ca.select_a_representatives(params, list(config["models"]["classical"]["classifiers"]),
                                       len(config["folds"]["outer"]))  # fmt: skip
    cnn = config["models"]["cnn"]
    b_ids = [ca.b_model_id(b, r) for b in cnn["backbones"] for r in cnn["regimes"]]
    return reps, [*reps["model_id"], *b_ids]


def k1_values(config: dict[str, Any], reps: pd.DataFrame) -> pd.Series:
    """Pooled macro-F1 (all frames) from the stage metric tables (B: mean over seeds)."""
    values = {}
    cm = pd.read_csv(config["models"]["classical"]["metrics_table"], dtype={"pca": str})
    cm = cm[(cm["level"] == "pooled") & (cm["train_fraction"].astype(float) == 1.0)]
    for rep in reps.itertuples(index=False):
        row = cm[(cm["classifier"] == rep.classifier) & (cm["feature_set"] == rep.feature_set) & (cm["pca"] == rep.pca)]
        if len(row) != 1:
            raise ValueError(f"expected one pooled classical_metrics row for {rep.model_id}, found {len(row)}")
        values[rep.model_id] = float(row["macro_f1_all"].iloc[0])
    nm = pd.read_csv(config["models"]["cnn"]["metrics_table"])
    nm = nm[nm["level"] == "pooled"]
    for row in nm.itertuples(index=False):
        values[ca.b_model_id(row.feature_set, row.classifier)] = float(row.macro_f1_all)
    return pd.Series(values)


def k2_values(levels: pd.DataFrame, pooled: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(ratio, abs): worst level macro-F1 divided by the pooled macro-F1, and the worst level macro-F1 itself."""
    worst = levels.min(axis=1)
    return worst / pooled, worst


def decision_matrix(config: dict[str, Any]) -> pd.DataFrame:
    """K1..K3 (+ K4 where complete) per alternative, every value cross-checked against the article tables."""
    reps, models = alternatives(config)
    k1 = k1_values(config, reps).reindex(models)
    t1 = article_table(config, "T1_pooled").set_index("model")["macro_f1_all"].reindex(models)
    if k1.isna().any() or t1.isna().any():
        raise ValueError(f"missing K1 for {sorted(set(k1[k1.isna()].index) | set(t1[t1.isna()].index))}")
    worst = (k1 - t1).abs().max()
    if worst > CHECK_TOLERANCE:
        raise ValueError(f"K1 from the metric tables differs from article T1 by {worst:.2e}")

    t2 = article_table(config, "T2_by_lighting_level").set_index("model")
    levels = [c for c in t2.columns if c not in ("pooled", "K2_min_over_pooled")]
    k2, k2_abs = k2_values(t2[levels], t2["pooled"])
    k2, k2_abs = k2.reindex(models), k2_abs.reindex(models)
    if (k2 - t2["K2_min_over_pooled"].reindex(models)).abs().max() > CHECK_TOLERANCE:
        raise ValueError("K2 recomputed from T2 differs from its K2_min_over_pooled column")

    device = config["analysis"]["topsis"]["timing_device"]
    t9 = article_table(config, "T9_timing_comparison")
    k3 = t9[t9["device"] == device].set_index("model")["total_ms"].reindex(models)
    if k3.isna().any():
        raise ValueError(f"no {device} timing for {list(k3[k3.isna()].index)}")
    timing_csv = Path(config["models"]["cnn"]["timing_table"])
    if timing_csv.is_file():
        nt = pd.read_csv(timing_csv)
        nt = nt[nt["device"] == device]
        for row in nt.itertuples(index=False):
            model = ca.b_model_id(row.backbone, row.regime)
            if model in k3 and abs(k3[model] - row.median_ms) > 1e-3:
                raise ValueError(f"K3 of {model}: T9 {k3[model]} != cnn_timing {row.median_ms}")

    table = pd.DataFrame({"model_id": models, "approach": [m[0] for m in models], "K1": k1.to_numpy(),
                          "K2": k2.to_numpy(), "K2_abs": k2_abs.to_numpy(), "K3": k3.to_numpy(),
                          "K4": np.nan})  # fmt: skip
    k4 = k4_values(config)
    if k4 is not None:
        table["K4"] = table["model_id"].map(k4)
    return table


def k4_values(config: dict[str, Any]) -> pd.Series | None:
    """K4 per model when the K4 summary is complete (every model status ok); else None."""
    path = Path(config["models"]["k4"]["summary_table"])
    if not path.is_file():
        logger.warning("no %s; the K4 variant is skipped", path)
        return None
    summary = pd.read_csv(path)
    if summary.empty or (summary["status"] != "ok").any():
        missing = summary.loc[summary["status"] != "ok", "model_id"].tolist()
        logger.warning("K4 is not complete for %s; the K4 variant is skipped (rerun after the K4 runs)", missing)
        return None
    return summary.set_index("model_id")["K4"].astype(float)


# --- rankings ---------------------------------------------------------------------------------------------------


def normalized(weights: list[float]) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    return w / w.sum()


def variants(matrix: pd.DataFrame, cfg: dict[str, Any]) -> list[tuple[str, str, pd.DataFrame, list[str], dict]]:
    """(variant, k2_definition, alternatives, source columns, scenarios).

    'main' uses K1-K3 for all alternatives, 'k4' adds K4 where it exists; each with both K2 definitions.
    """
    out = []
    with_k4 = matrix[matrix["K4"].notna()]
    for definition, k2_column in K2_DEFINITIONS.items():
        out.append(("main", definition, matrix, ["K1", k2_column, "K3"], cfg["scenarios"]))
        if len(with_k4) >= 2:
            out.append(("k4", definition, with_k4, ["K1", k2_column, "K3", "K4"], cfg["scenarios_k4"]))
    return out


def rank_all(matrix: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(ranking rows for every variant x K2 definition x scenario, sensitivity rows per variant x definition)."""
    ranking, sens = [], []
    for variant, definition, alts, columns, scenarios in variants(matrix, cfg):
        criteria = CRITERIA[: len(columns)]  # canonical names K1..K4 (the K2 column depends on the definition)
        x = alts[columns].to_numpy(dtype=float)
        benefit = np.array([BENEFIT[c] for c in criteria])
        for scenario, weights in scenarios.items():
            w = normalized(weights)
            if len(w) != len(criteria):
                raise ValueError(f"scenario {scenario!r} of variant {variant} needs {len(criteria)} weights")
            res = topsis_full(x, w, benefit)
            for i, model in enumerate(alts["model_id"]):
                row = {"variant": variant, "k2_definition": definition, "scenario": scenario, "model_id": model,
                       "closeness": res.closeness[i], "rank": int(res.ranks[i]), "d_best": res.d_best[i],
                       "d_worst": res.d_worst[i]}  # fmt: skip
                row.update({f"w_{c}": wc for c, wc in zip(criteria, w)})
                ranking.append(row)
        grid = weight_grid(len(criteria), float(cfg["weight_step"]), float(cfg["min_weight"]))
        s = sensitivity(x, benefit, grid)
        equal = topsis_full(x, normalized(scenarios["equal"]), benefit).ranks
        s.insert(0, "model_id", alts["model_id"].to_numpy())
        s.insert(0, "k2_definition", definition)
        s.insert(0, "variant", variant)
        s["rank_equal"] = equal
        sens.append(s)
    return pd.DataFrame(ranking), pd.concat(sens, ignore_index=True)


def long_decision_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """The decision matrix once per K2 definition (column k2_definition, K2 holding that definition's value)."""
    blocks = []
    for definition, column in K2_DEFINITIONS.items():
        block = matrix.drop(columns=["K2", "K2_abs"]).assign(K2=matrix[column].to_numpy())
        block.insert(2, "k2_definition", definition)
        blocks.append(block[["model_id", "approach", "k2_definition", "K1", "K2", "K3", "K4"]])
    return pd.concat(blocks, ignore_index=True)


# --- figure -----------------------------------------------------------------------------------------------------


def sensitivity_figure(sens: pd.DataFrame, labels: dict[str, Any], series: dict[str, Any], path: Path,
                       dpi: int) -> dict[str, list[str]]:  # fmt: skip
    """Main variant, one panel per K2 definition: rank range over the weight grid, equal-weight rank and the
    share of weight vectors with rank 1 (right-hand column). Rows follow the equal-weight rank of 'ratio'."""
    plt = ca.setup_matplotlib()
    from matplotlib.lines import Line2D

    main = sens[sens["variant"] == "main"]
    order = main[main["k2_definition"] == "ratio"].sort_values(["rank_equal", "model_id"])["model_id"].tolist()
    names = [ca.series_label(m, {"series": series}) for m in order]
    n = len(order)
    y = np.arange(n)[::-1]
    fig, axes = plt.subplots(1, len(K2_DEFINITIONS), figsize=(ca.FIGURE_WIDTH_IN, 0.42 * n + 1.6), sharey=True)
    for ax, (definition, panel) in zip(axes, zip(K2_DEFINITIONS, labels["panels"])):
        data = main[main["k2_definition"] == definition].set_index("model_id").loc[order]
        for yi, lo, hi, eq, share in zip(y, data["min_rank"], data["max_rank"], data["rank_equal"],
                                         data["share_first"]):  # fmt: skip
            ax.plot([lo, hi], [yi, yi], color="black", linewidth=1.2, marker="|", markersize=8)
            ax.plot([eq], [yi], marker="o", markersize=6, markerfacecolor="white", markeredgecolor="black")
            ax.text(n + 1.1, yi, ca.format_number(share * 100, 0), va="center", ha="right", fontsize=8)
        ax.text(n + 1.1, n - 0.35, labels["share_first_short"], va="bottom", ha="right", fontsize=8)
        ax.set_xlim(0.5, n + 1.2)
        ax.set_xticks(range(1, n + 1))
        ax.set_xlabel(labels["rank"])
        ca.apply_number_format(ax, "x")
        ax.text(0.5, 1.0, f"{panel} {labels['k2_' + definition]}", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=9)  # fmt: skip
    axes[0].set_yticks(y, names)
    axes[0].set_ylim(-0.6, n - 0.1)
    handles = [
        Line2D([], [], color="black", marker="|", markersize=8, linewidth=1.2),
        Line2D([], [], linestyle="none", marker="o", markerfacecolor="white", markeredgecolor="black"),
    ]
    ca.legend_below(axes[-1], handles, [labels["rank_range"], labels["rank_equal"]], ncol=2)
    return ca.save_figure(fig, path, dpi)


# --- CLI ----------------------------------------------------------------------------------------------------------


def run(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    cfg = config["analysis"]["topsis"]
    matrix = decision_matrix(config)
    ranking, sens = rank_all(matrix, cfg)
    tables = (("decision_table", long_decision_matrix(matrix)), ("ranking_table", ranking),
              ("sensitivity_table", sens))  # fmt: skip
    for key, table in tables:
        Path(cfg[key]).parent.mkdir(parents=True, exist_ok=True)
        table.round(6).to_csv(cfg[key], index=False)
    labels = {**cfg["labels"], "panels": config["evaluation"]["article"]["labels"]["panels"]}
    sensitivity_figure(sens, labels, config["evaluation"]["article"]["labels"]["series"], Path(cfg["figure"]),
                       int(cfg["figure_dpi"]))  # fmt: skip
    for row in matrix.itertuples(index=False):
        logger.info("%-30s K1=%.4f K2=%.4f K2_abs=%.4f K3=%.2f ms K4=%s", row.model_id, row.K1, row.K2, row.K2_abs,
                    row.K3, row.K4)  # fmt: skip
    equal = ranking[ranking["scenario"] == "equal"].sort_values(["variant", "k2_definition", "rank"])
    for row in equal.itertuples(index=False):
        logger.info("%s / K2 %s, equal weights: %d. %s (C=%.4f)", row.variant, row.k2_definition, row.rank,
                    row.model_id, row.closeness)  # fmt: skip
    logger.info("wrote %s, %s, %s and %s", cfg["decision_table"], cfg["ranking_table"], cfg["sensitivity_table"],
                cfg["figure"])  # fmt: skip
    return {"matrix": matrix, "ranking": ranking, "sensitivity": sens}


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TOPSIS ranking of approaches A and B with weight sensitivity.")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser(config_path).parse_args(argv)
    run(load_config(args.config))


if __name__ == "__main__":
    main()
