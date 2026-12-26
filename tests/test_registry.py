import mlflow
import pytest
from mlflow import MlflowClient
from sklearn.linear_model import LinearRegression

import src.registry.__main__ as registry_cli
from src.pipeline.settings import load_settings
from src.registry import lifecycle
from src.registry.__main__ import main
from src.registry.gate import model_card_is_current, run_gate, validation_metrics
from src.registry.simulate import run_simulation
from src.tracking import conventions
from tests.test_pipeline import write_config

NAME = "TestModel"
GOOD = {"rmse_log": 0.12, "mae": 14_000}
LIMITS = {"max_rmse_log": 0.16, "max_mae": 16_300}


def gate(candidate=GOOD, production=None, tests=True, card=True, **limits):
    return run_gate(
        "2",
        candidate,
        production,
        tests_passed=tests,
        model_card_ok=card,
        **{**LIMITS, **limits},
    )


# --- Gate -----------------------------------------------------------------------


def test_good_model_passes_every_check():
    result = gate(production={"rmse_log": 0.13, "mae": 15_000})

    assert result.passed
    assert all(result.checks.values())
    assert result.reasons == []


def test_first_deployment_has_no_degradation_check():
    assert gate(production=None).checks["no_degradation"]


def test_absolute_error_threshold_blocks():
    result = gate(candidate={"rmse_log": 0.17, "mae": 14_000})

    assert not result.passed
    assert not result.checks["absolute_error"]


def test_degradation_blocks_even_under_the_absolute_threshold():
    result = gate(candidate=GOOD, production={"rmse_log": 0.11, "mae": 14_000})

    assert not result.passed
    assert result.checks["absolute_error"]
    assert not result.checks["no_degradation"]


def test_tolerated_degradation():
    production = {"rmse_log": 0.118, "mae": 14_000}

    assert not gate(production=production).passed
    assert gate(production=production, max_degradation=0.05).passed


def test_failed_tests_and_old_model_card_block():
    assert not gate(tests=False).passed
    assert not gate(card=False).passed


def test_missing_metric_is_an_error():
    with pytest.raises(ValueError, match="mae"):
        gate(candidate={"rmse_log": 0.1})


def test_validation_metrics_strips_the_prefix():
    metrics = {"validation_mae": 1.0, "cv_rmse_log": 0.1, "validation_r2": 0.9}

    assert validation_metrics(metrics) == {"mae": 1.0, "r2": 0.9}


def test_model_card_version_check(tmp_path):
    card = tmp_path / "card.md"
    card.write_text("- **Version du registre :** 3\n", encoding="utf-8")

    assert model_card_is_current(card, 3)
    assert not model_card_is_current(card, 4)
    card.write_text("- **Version du registre :** à compléter.\n", encoding="utf-8")
    assert not model_card_is_current(card, 3)
    assert not model_card_is_current(tmp_path / "missing.md", 3)


def test_model_card_header_does_not_hide_the_version(tmp_path):
    card = tmp_path / "card.md"
    card.write_text(
        "*Version du registre, date et métriques : voir le Lot 10.*\n"
        "- **Version du registre :** 1\n",
        encoding="utf-8",
    )

    assert model_card_is_current(card, 1)
    assert not model_card_is_current(card, 10)


# --- Life cycle -----------------------------------------------------------------


@pytest.fixture
def registry(tmp_path):
    old_tracking, old_registry = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    conventions.configure_mlflow(uri, "test-registry", tmp_path / "artifacts")
    yield uri, MlflowClient()
    mlflow.set_tracking_uri(old_tracking)
    mlflow.set_registry_uri(old_registry)


def register(rmse_log, mae=14_000):
    """Register a tiny model whose run carries the given validation metrics."""
    with mlflow.start_run():
        mlflow.log_metrics({"validation_rmse_log": rmse_log, "validation_mae": mae})
        model = LinearRegression().fit([[0], [1]], [0, 1])
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name=NAME)
    return str(info.registered_model_version)


def validate(client, version, **kwargs):
    options = {"tests_passed": True, "model_card_ok": True, **kwargs}
    return lifecycle.validate_version(client, NAME, version, load_settings(), **options)


def alias(client, name):
    return str(client.get_model_version_by_alias(NAME, name).version)


def test_new_version_is_a_candidate(registry):
    _, client = registry
    version = register(0.12)

    assert lifecycle.get_status(client, NAME, version) == lifecycle.CANDIDATE


def test_cannot_promote_a_version_that_was_not_validated(registry):
    _, client = registry
    version = register(0.12)

    with pytest.raises(ValueError, match="validated"):
        lifecycle.promote(client, NAME, version)


def test_validate_then_promote_first_version(registry):
    _, client = registry
    version = register(0.12)

    assert validate(client, version).passed
    assert lifecycle.promote(client, NAME, version) is None

    assert alias(client, "champion") == version
    assert lifecycle.get_status(client, NAME, version) == lifecycle.PRODUCTION


def test_rejected_version_cannot_be_promoted(registry):
    _, client = registry
    first = register(0.12)
    validate(client, first)
    lifecycle.promote(client, NAME, first)
    worse = register(0.14)

    result = validate(client, worse)

    assert not result.passed
    assert lifecycle.get_status(client, NAME, worse) == lifecycle.REJECTED
    with pytest.raises(ValueError):
        lifecycle.promote(client, NAME, worse)
    assert alias(client, "champion") == first


def test_failed_tests_reject_a_good_model(registry):
    _, client = registry
    version = register(0.12)

    assert not validate(client, version, tests_passed=False).passed


def test_promotion_keeps_the_previous_champion_and_rollback_restores_it(registry):
    _, client = registry
    old = register(0.13)
    validate(client, old)
    lifecycle.promote(client, NAME, old)
    new = register(0.12)
    validate(client, new)

    assert lifecycle.promote(client, NAME, new) == old
    assert alias(client, "previous_champion") == old
    assert lifecycle.get_status(client, NAME, old) == lifecycle.ARCHIVED

    assert lifecycle.rollback(client, NAME) == (old, new)
    assert alias(client, "champion") == old
    assert alias(client, "previous_champion") == new
    assert lifecycle.get_status(client, NAME, old) == lifecycle.PRODUCTION


def test_rollback_without_previous_champion_fails(registry):
    _, client = registry

    with pytest.raises(ValueError, match="previous"):
        lifecycle.rollback(client, NAME)


def test_overview_lists_status_and_aliases(registry):
    _, client = registry
    version = register(0.12)
    validate(client, version)
    lifecycle.promote(client, NAME, version)

    row = lifecycle.overview(client, NAME)[0]

    assert (row["status"], row["aliases"]) == ("production", "champion")


def test_cli_status_validate_promote_rollback(registry, tmp_path, monkeypatch):
    uri, client = registry
    card = tmp_path / "model_card.md"
    card.write_text("- **Version du registre :** 99\n", encoding="utf-8")
    monkeypatch.setattr(registry_cli, "MODEL_CARD", card)  # not the real card
    base = ["--config", str(write_config(tmp_path)), "--tracking-uri", uri]
    first, second = register(0.13), register(0.12)

    assert main([*base, "validate", "--version", first, "--skip-tests"]) == 1  # card
    # the card mentions version 99 only: the gate blocks versions 1 and 2
    assert lifecycle.get_status(client, NAME, first) == lifecycle.REJECTED
    assert main([*base, "status"]) == 0
    with pytest.raises(ValueError):
        main([*base, "promote", "--version", second])
    with pytest.raises(ValueError):
        main([*base, "rollback"])


# --- Full scenario --------------------------------------------------------------


def test_full_simulation(tmp_path):
    old_tracking, old_registry = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    try:
        story = run_simulation(tmp_path)
    finally:
        mlflow.set_tracking_uri(old_tracking)
        mlflow.set_registry_uri(old_registry)

    assert any("rejected" in line for line in story)
    final = story[-1]
    assert "'status': 'production', 'aliases': 'champion'" in final
    assert "'status': 'rejected'" in final
    assert "'status': 'archived', 'aliases': 'previous_champion'" in final
