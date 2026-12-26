"""Command line to manage the model life cycle.

python -m src.registry status
python -m src.registry validate --version 3
python -m src.registry promote --version 3
python -m src.registry rollback
"""

import argparse

import mlflow
from mlflow import MlflowClient

from src import config
from src.pipeline.settings import DEFAULT_PATH, load_settings
from src.registry import lifecycle
from src.registry.gate import model_card_is_current

MODEL_CARD = config.PROJECT_ROOT / "docs" / "model_card.md"


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m src.registry")
    parser.add_argument("--config", default=str(DEFAULT_PATH))
    parser.add_argument("--tracking-uri", default=config.MLFLOW_TRACKING_URI)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="list the versions with status and aliases")
    for name in ("validate", "promote"):
        sub.add_parser(name).add_argument("--version", required=True)
    sub.choices["validate"].add_argument(
        "--skip-tests", action="store_true", help="demo only: do not run pytest"
    )
    sub.add_parser("rollback", help="go back to the previous champion")
    sub.add_parser(
        "bootstrap", help="first deployment only: make a version the champion"
    ).add_argument("--version", required=True)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_registry_uri(args.tracking_uri)
    client, name = MlflowClient(), settings.registered_model_name

    if args.command == "status":
        for row in lifecycle.overview(client, name):
            print(row)
        return 0

    if args.command == "validate":
        tests = True if args.skip_tests else lifecycle.run_test_suite()
        result = lifecycle.validate_version(
            client,
            name,
            args.version,
            settings,
            tests_passed=tests,
            model_card_ok=model_card_is_current(MODEL_CARD, args.version),
        )
        print(result.checks)
        for reason in result.reasons:
            print(" -", reason)
        print("VALIDATED" if result.passed else "REJECTED")
        return 0 if result.passed else 1

    if args.command == "promote":
        old = lifecycle.promote(client, name, args.version)
        print(f"Version {args.version} is the champion (replaced: {old}).")
        return 0
    if args.command == "bootstrap":
        lifecycle.bootstrap_champion(client, name, args.version)
        print(f"Version {args.version} is the first champion.")
        return 0
    restored, withdrawn = lifecycle.rollback(client, name)
    print(f"Rolled back: champion is version {restored} (withdrawn: {withdrawn}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
