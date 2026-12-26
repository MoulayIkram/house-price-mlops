"""Command line entry points of the pipeline.

python -m src.pipeline prepare
python -m src.pipeline train
python -m src.pipeline evaluate
python -m src.pipeline all --author wissal [--register] [--no-track]
"""

import argparse
import json
from dataclasses import replace

from src.pipeline import steps
from src.pipeline.settings import DEFAULT_PATH, load_settings
from src.tracking import conventions


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m src.pipeline")
    parser.add_argument("--config", default=str(DEFAULT_PATH))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="validate, clean and split the raw data")
    sub.add_parser("train", help="fit the model on the prepared training data")
    sub.add_parser("evaluate", help="score the saved model and check the thresholds")
    run = sub.add_parser("all", help="prepare, train, evaluate and track in MLflow")
    run.add_argument("--author", required=True)
    run.add_argument("--register", action="store_true", help="register a new version")
    run.add_argument("--no-track", action="store_true", help="do not use MLflow")
    return parser


def main(argv=None):
    """Run one command. Returns 0 on success, 1 if the thresholds are not met."""
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)

    if args.command == "prepare":
        print({key: str(path) for key, path in steps.prepare_data(settings).items()})
        return 0
    if args.command == "train":
        steps.train_model(settings)
        print(f"Model saved in {settings.model_path}")
        return 0
    if args.command == "evaluate":
        report = steps.evaluate_model(settings)
    else:
        if args.register:
            settings = replace(settings, register=True)
        if not args.no_track:
            conventions.configure_mlflow()
        report = steps.run_all(settings, args.author, track=not args.no_track)

    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
