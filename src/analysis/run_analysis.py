"""Run the Lot 7 analyses and write the tables and figures in reports/lot7/.

Usage (from the repository root):

    python -m src.analysis.run_lot7
"""

import matplotlib

matplotlib.use("Agg")  # no window: figures are only saved

import matplotlib.pyplot as plt  # noqa: E402

from src import config  # noqa: E402
from src.analysis.adjustments import adjustment_study, compare_to_reference  # noqa: E402
from src.analysis.errors import (  # noqa: E402
    add_groups,
    collect_predictions,
    common_top_errors,
    error_by_group,
    top_errors,
)
from src.analysis.importance import (  # noqa: E402
    compare_with_eda,
    impurity_importance,
    permutation_importance_raw,
)
from src.analysis.stability import seed_stability, summarize_seeds  # noqa: E402
from src.data.loader import load_data, remove_outliers  # noqa: E402
from src.data.split import split_data  # noqa: E402
from src.models.candidates import CANDIDATE_NAMES, build_candidate  # noqa: E402

OUT = config.REPORTS_DIR / "lot7"


def _bar(series, title, path, top=15):
    top_values = series.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top_values.index, top_values.values)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():  # pragma: no cover (command line entry point)
    OUT.mkdir(parents=True, exist_ok=True)
    df = remove_outliers(load_data(config.TRAIN_PATH))
    X_train, X_val, y_train, y_val = split_data(df)

    # --- 1. Predictions of the three models on the validation set
    models = {name: build_candidate(name) for name in CANDIDATE_NAMES}
    table = add_groups(collect_predictions(models, X_train, y_train, X_val, y_val))
    table.insert(0, "Id", df.loc[table.index, config.ID_COLUMN])
    table.to_csv(OUT / "validation_predictions.csv")

    # --- 2. Errors by price bracket, quality and neighborhood
    for group, min_count in [
        ("price_bracket", 1),
        ("quality_group", 1),
        ("Neighborhood", 8),
    ]:
        result = error_by_group(table, group, CANDIDATE_NAMES, min_count)
        result.round(4).to_csv(OUT / f"errors_by_{group}.csv", index=False)
        print(f"\n== Errors by {group}")
        print(result.round(3).to_string(index=False))

    # --- 3. The 20 largest errors of each model
    for name in CANDIDATE_NAMES:
        top = top_errors(table, name, 20)
        top.insert(0, "Id", table.loc[top.index, "Id"])
        top.round(4).to_csv(OUT / f"top20_errors_{name}.csv", index=False)
    common = common_top_errors(table, CANDIDATE_NAMES, 20)
    print("\n== Houses in the top 20 of all three models (Id):")
    print(list(table.loc[common, "Id"]))

    # --- 4. Feature importance (Random Forest and Ridge)
    forest = models["random_forest"]
    impurity = impurity_importance(forest, X_train)
    impurity.to_csv(
        OUT / "importance_impurity_random_forest.csv", header=["importance"]
    )
    _bar(
        impurity,
        "Random Forest : importance par impureté",
        OUT / "importance_impurity.png",
    )

    for name in ("random_forest", "ridge"):
        permutation = permutation_importance_raw(models[name], X_val, y_val)
        comparison = compare_with_eda(permutation, df)
        comparison.round(5).to_csv(OUT / f"importance_permutation_{name}.csv")
        _bar(
            permutation["importance_mean"],
            f"{name} : importance par permutation (hausse du RMSE-log)",
            OUT / f"importance_permutation_{name}.png",
        )
        print(f"\n== Permutation importance, {name} (top 12) vs EDA rank")
        print(comparison.head(12).round(4).to_string())

    # --- 5. Stability over several seeds
    builders = {
        name: (lambda seed, n=name: build_candidate(n, seed))
        for name in CANDIDATE_NAMES
    }
    results = seed_stability(df, builders, config.STABILITY_SEEDS)
    results.round(5).to_csv(OUT / "seed_stability_runs.csv", index=False)
    summary = summarize_seeds(results)
    summary.round(5).to_csv(OUT / "seed_stability_summary.csv")
    print("\n== Stability over seeds")
    print(summary.round(4).to_string())

    # --- 6. Targeted adjustments (blend, provisional features)
    study = adjustment_study(df, config.STABILITY_SEEDS)
    study.round(5).to_csv(OUT / "adjustments_by_seed.csv")
    verdict = compare_to_reference(study)
    verdict.round(5).to_csv(OUT / "adjustments_summary.csv", index=False)
    print("\n== Targeted adjustments, compared with Ridge")
    print(verdict.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
