"""Life cycle of the registered model: validate, promote, roll back.

* Alias ``champion``: the production version (the API loads this alias).
* Alias ``previous_champion``: the version that was in production before, kept
  so that a roll back is one command.
* Tag ``status`` of a version: candidate, validated, rejected, production, archived.
"""

import subprocess
import sys

from mlflow.exceptions import MlflowException

from src import config
from src.registry.gate import GateResult, run_gate, validation_metrics

CHAMPION = "champion"
PREVIOUS = "previous_champion"
STATUS_TAG = "status"
CANDIDATE, VALIDATED, REJECTED = "candidate", "validated", "rejected"
PRODUCTION, ARCHIVED = "production", "archived"


def _alias_version(client, name, alias):
    """Version number (str) behind an alias, or None if the alias does not exist."""
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def _set_status(client, name, version, status):
    client.set_model_version_tag(name, str(version), STATUS_TAG, status)


def get_status(client, name, version):
    """Status of a version; a version without tag is a candidate."""
    tags = client.get_model_version(name, str(version)).tags
    return tags.get(STATUS_TAG, CANDIDATE)


def version_metrics(client, name, version):
    """Validation metrics logged in the run that produced a version."""
    run_id = client.get_model_version(name, str(version)).run_id
    return validation_metrics(client.get_run(run_id).data.metrics)


def run_test_suite():
    """Run the whole test suite; True if it passed (takes a few minutes)."""
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x"], cwd=config.PROJECT_ROOT
    )
    return done.returncode == 0


def validate_version(
    client, name, version, settings, *, tests_passed, model_card_ok
) -> GateResult:
    """Run the gate for a version and tag it ``validated`` or ``rejected``."""
    champion = _alias_version(client, name, CHAMPION)
    production = version_metrics(client, name, champion) if champion else None

    result = run_gate(
        version,
        version_metrics(client, name, version),
        production,
        tests_passed=tests_passed,
        model_card_ok=model_card_ok,
        max_rmse_log=settings.max_rmse_log,
        max_mae=settings.max_mae,
        max_degradation=settings.max_degradation,
    )
    _set_status(client, name, version, VALIDATED if result.passed else REJECTED)
    return result


def promote(client, name, version):
    """Put a validated version in production. Returns the version it replaces."""
    version = str(version)
    status = get_status(client, name, version)
    if status != VALIDATED:
        raise ValueError(
            f"Version {version} has status '{status}': only a validated version "
            "can be promoted."
        )

    old = _alias_version(client, name, CHAMPION)
    if old == version:
        raise ValueError(f"Version {version} is already the champion.")
    if old:
        client.set_registered_model_alias(name, PREVIOUS, old)
        _set_status(client, name, old, ARCHIVED)
    client.set_registered_model_alias(name, CHAMPION, version)
    _set_status(client, name, version, PRODUCTION)
    return old


def bootstrap_champion(client, name, version):
    """First deployment only: make a version the champion without the gate.

    Refused as soon as a champion exists: every later version must go through
    ``validate_version`` and ``promote``.
    """
    existing = _alias_version(client, name, CHAMPION)
    if existing:
        raise ValueError(
            f"Version {existing} is already the champion: use validate and promote."
        )
    client.set_registered_model_alias(name, CHAMPION, str(version))
    _set_status(client, name, version, PRODUCTION)


def rollback(client, name):
    """Go back to the previous champion. Returns (restored, withdrawn) versions."""
    previous = _alias_version(client, name, PREVIOUS)
    if previous is None:
        raise ValueError("Nothing to roll back to: there is no previous champion.")

    current = _alias_version(client, name, CHAMPION)
    client.set_registered_model_alias(name, CHAMPION, previous)
    _set_status(client, name, previous, PRODUCTION)
    if current:
        client.set_registered_model_alias(name, PREVIOUS, current)
        _set_status(client, name, current, ARCHIVED)
    return previous, current


def overview(client, name):
    """One line per version: number, status, aliases and validation RMSE-log."""
    aliases = {}
    for alias in (CHAMPION, PREVIOUS):
        version = _alias_version(client, name, alias)
        if version:
            aliases.setdefault(version, []).append(alias)

    rows = []
    for mv in sorted(
        client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version)
    ):
        metrics = version_metrics(client, name, mv.version)
        rows.append(
            {
                "version": mv.version,
                "status": mv.tags.get(STATUS_TAG, CANDIDATE),
                "aliases": ",".join(aliases.get(str(mv.version), [])),
                "rmse_log": metrics.get("rmse_log"),
            }
        )
    return rows
