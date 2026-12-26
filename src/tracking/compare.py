"""Compare the tracked runs and name the best one without ambiguity (Lot 8).

Selection rule (the same as the selection criteria of Lot 7): lowest mean
cross-validated RMSE-log; ties are broken by the smaller spread between folds,
then by the shorter fit time. The validation set is shown but never used to rank.

Usage (from the repository root):

    python -m src.tracking.compare [--stage baseline-replay]
"""

import argparse

import mlflow
import pandas as pd
from matplotlib.figure import Figure

from src import config
from src.tracking import conventions

COLUMNS = {
    "run_id": "run_id",
    "params.model_name": "model",
    "tags.stage": "stage",
    "tags.author": "author",
    "tags.data_version": "data_version",
    "metrics.cv_rmse_log": "cv_rmse_log",
    "metrics.cv_rmse_log_std": "cv_rmse_log_std",
    "metrics.validation_rmse_log": "validation_rmse_log",
    "metrics.validation_mae": "validation_mae",
    "metrics.validation_rmse": "validation_rmse",
    "metrics.validation_r2": "validation_r2",
    "metrics.fit_seconds": "fit_seconds",
    "start_time": "start_time",
}


def load_runs(stage=None, experiment=config.MLFLOW_EXPERIMENT):
    """Finished runs that have the mandatory tags and the ranking metric."""
    raw = mlflow.search_runs(
        experiment_names=[experiment], filter_string="attributes.status = 'FINISHED'"
    )
    if raw.empty:
        return pd.DataFrame(columns=list(COLUMNS.values()))

    runs = raw.reindex(columns=list(COLUMNS)).rename(columns=COLUMNS)
    runs = runs.dropna(
        subset=["model", "stage", "author", "data_version", "cv_rmse_log"]
    )
    if stage:
        runs = runs[runs["stage"] == stage]
    return runs.reset_index(drop=True)


def latest_per_model(runs):
    """Keep the most recent run of each (model, stage, data version)."""
    key = ["model", "stage", "data_version"]
    return runs.sort_values("start_time").groupby(key, as_index=False).tail(1)


def rank_runs(runs):
    """Sort by the selection rule and add a ``rank`` column (1 = best)."""
    ranked = runs.sort_values(["cv_rmse_log", "cv_rmse_log_std", "fit_seconds"])
    ranked = ranked.reset_index(drop=True)
    ranked.insert(0, "rank", ranked.index + 1)
    return ranked


def best_run(ranked):
    """The run ranked first. Raises if there is no run to choose from."""
    if ranked.empty:
        raise ValueError("No run to compare.")
    return ranked.iloc[0]


def save_report(ranked, out_dir):
    """Write the comparison table (CSV) and a bar chart of the CV error."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ranked.drop(columns=["start_time"]).round(5).to_csv(
        out_dir / "runs_comparison.csv", index=False
    )

    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.bar(ranked["model"], ranked["cv_rmse_log"], yerr=ranked["cv_rmse_log_std"])
    ax.set_ylabel("RMSE-log en validation croisée")
    ax.set_title("Comparaison des runs (plus bas = meilleur)")
    fig.tight_layout()
    fig.savefig(out_dir / "runs_comparison.png", dpi=120)


def main():  # pragma: no cover (command line entry point)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stage", default=None)
    args = parser.parse_args()

    conventions.configure_mlflow()
    ranked = rank_runs(latest_per_model(load_runs(args.stage)))
    best = best_run(ranked)

    show = ["rank", "model", "stage", "cv_rmse_log", "cv_rmse_log_std"]
    show += ["validation_rmse_log", "validation_mae", "fit_seconds"]
    print(ranked[show].round(4).to_string(index=False))
    print(f"\nBest run: {best['model']} (run_id {best['run_id']})")
    save_report(ranked, config.REPORTS_DIR / "lot8")


if __name__ == "__main__":
    main()
