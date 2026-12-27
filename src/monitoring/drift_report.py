"""Drift report: compare the recent predictions of the API with the reference.

    python -m src.monitoring.drift_report --last 200
    python -m src.monitoring.drift_report --reference-file FILE.csv

Exit code: 0 (ok, warning or not enough data), 1 (alert), 2 (no reference).
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.api.prediction_log import PredictionLog
from src.api.settings import get_settings
from src.monitoring import drift_reference as reference_module
from src.monitoring.drift import ALERT, drift_report


def read_journal(log_dir, last=None, since=None):
    """The inputs of the logged predictions, oldest first.

    ``last`` keeps the N most recent ones; ``since`` is an ISO date or time.
    """
    journal = PredictionLog(log_dir)
    records = journal.read(journal.predictions_path)
    rows = [
        {
            **record["inputs"],
            "timestamp": record["timestamp"],
            "model_version": record["model_version"],
        }
        for record in records
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    if since:
        frame = frame[frame["timestamp"] >= since]
    if last:
        frame = frame.tail(last)
    return frame.reset_index(drop=True)


def format_report(report):
    """The report as readable text."""
    lines = [
        f"Drift report: {report['n_current']} recent predictions "
        f"against {report['n_reference']} reference houses",
        f"Overall status: {report['status'].upper()}",
    ]
    if not report["features"]:
        minimum = report["thresholds"]["min_window"]
        lines.append(f"Not enough data: at least {minimum} predictions are needed.")
        return "\n".join(lines)
    for item in report["features"]:
        if item["kind"] == "numeric":
            detail = (
                f"PSI {item['psi']:.3f}, KS {item['ks_statistic']:.3f} "
                f"(p = {item['ks_p_value']:.2g})"
            )
        else:
            detail = (
                f"chi-square {item['chi2_statistic']:.1f} "
                f"(p = {item['chi2_p_value']:.2g})"
            )
        lines.append(f"  {item['feature']:<14} {item['status'].upper():<8} {detail}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--log-dir", default=None, help="default: LOG_DIR setting")
    parser.add_argument(
        "--last", type=int, default=500, help="most recent N predictions"
    )
    parser.add_argument(
        "--since", default=None, help="ISO date, for example 2026-12-25"
    )
    parser.add_argument("--reference-file", default=None)
    parser.add_argument("--save", default=None, help="write the report as JSON")
    args = parser.parse_args(argv)

    settings = get_settings()
    try:
        if args.reference_file:
            reference, version = (
                reference_module.read_reference_file(args.reference_file),
                "file",
            )
        else:
            reference, version = reference_module.load_reference_from_registry(settings)
    except (
        reference_module.ReferenceUnavailable,
        FileNotFoundError,
        ValueError,
    ) as error:
        print(f"No reference: {error}")
        return 2

    current = read_journal(args.log_dir or settings.log_dir, args.last, args.since)
    if current.empty:
        current = pd.DataFrame(columns=reference.columns)
    report = drift_report(reference, current)
    report["reference_version"] = version
    print(format_report(report))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 1 if report["status"] == ALERT else 0


if __name__ == "__main__":
    raise SystemExit(main())
