"""Simulate the full life cycle in a throw-away registry (your real one is untouched).

    python -m src.registry.simulate

Scenario: linear regression is champion; a weak model is rejected; Ridge is
better and replaces it; then a roll back restores the linear regression.
"""

import tempfile
from dataclasses import replace
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from sklearn.dummy import DummyRegressor

from src.evaluation.cv import _predict_prices
from src.evaluation.metrics import evaluate
from src.models.pipeline import build_pipeline
from src.pipeline import steps
from src.pipeline.settings import load_settings
from src.registry import lifecycle
from src.registry.gate import model_card_is_current
from src.tracking import conventions


def _register_weak_model(settings):
    """Register a deliberately bad model (always predicts the mean price)."""
    X_train, y_train = steps._read_split(settings.processed_dir / steps.TRAIN_FILE)
    X_val, y_val = steps._read_split(settings.processed_dir / steps.VALIDATION_FILE)
    model = build_pipeline(DummyRegressor(strategy="mean")).fit(X_train, y_train)
    metrics = evaluate(y_val, _predict_prices(model, X_val))

    with mlflow.start_run(run_name="dummy__simulation"):
        mlflow.set_tags({"author": "simulation", "stage": "simulation"})
        for key, value in metrics.items():
            mlflow.log_metric(f"validation_{key}", value)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=settings.registered_model_name,
            serialization_format="cloudpickle",
        )
    return info.registered_model_version


def _register_pipeline_model(settings, model_name):
    registered = replace(settings, model_name=model_name, register=True)
    return steps.run_all(registered, author="simulation")["registered_version"]


def run_simulation(workdir=None):
    """Run the scenario and return the list of what happened (one text per step)."""
    workdir = Path(workdir or tempfile.mkdtemp(prefix="registry_simulation_"))
    uri = f"sqlite:///{(workdir / 'mlflow.db').as_posix()}"
    conventions.configure_mlflow(uri, "simulation", workdir / "artifacts")

    settings = replace(
        load_settings(),
        processed_dir=workdir / "processed",
        model_path=workdir / "model.joblib",
        metrics_path=workdir / "metrics.json",
    )
    client, name = MlflowClient(), settings.registered_model_name
    card = workdir / "model_card.md"
    story = []

    def submit(version):
        card.write_text(f"- **Version du registre :** {version}\n", encoding="utf-8")
        result = lifecycle.validate_version(
            client,
            name,
            version,
            settings,
            tests_passed=True,
            model_card_ok=model_card_is_current(card, version),
        )
        status = "validated" if result.passed else "REJECTED"
        story.append(f"Version {version}: {status} {result.reasons}")
        return result

    v1 = _register_pipeline_model(settings, "linear")
    submit(v1)
    lifecycle.promote(client, name, v1)
    story.append(
        f"1. Linear regression (v{v1}) validated and promoted: first champion."
    )

    v2 = _register_weak_model(settings)
    if not submit(v2).passed:
        story.append(f"2. Weak model (v{v2}) rejected; the champion is unchanged.")

    v3 = _register_pipeline_model(settings, "ridge")
    submit(v3)
    lifecycle.promote(client, name, v3)
    story.append(f"3. Ridge (v{v3}) is better, validated and promoted.")

    restored, _ = lifecycle.rollback(client, name)
    story.append(f"4. Roll back: the champion is version {restored} again.")
    story.append(f"Final state: {lifecycle.overview(client, name)}")
    return story


if __name__ == "__main__":
    for line in run_simulation():
        print(line)
