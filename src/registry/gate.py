"""The validation gate: may a model version become the production model?

Four checks must all pass:
1. absolute error: the validation metrics respect the project thresholds;
2. no degradation: the candidate is not worse than the current champion;
3. tests: the test suite passed;
4. model card: it mentions the version of the candidate.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from src.pipeline.steps import check_thresholds

METRIC_PREFIX = "validation_"
MODEL_CARD_PATTERN = re.compile(r"\*\*Version du registre\s*:\*\*\s*(\d+)")


@dataclass(frozen=True)
class GateResult:
    version: str
    passed: bool
    checks: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)


def validation_metrics(run_metrics):
    """Keep the ``validation_*`` metrics of a run and drop the prefix."""
    return {
        name[len(METRIC_PREFIX) :]: value
        for name, value in run_metrics.items()
        if name.startswith(METRIC_PREFIX)
    }


def _require(metrics, who):
    missing = [key for key in ("rmse_log", "mae") if key not in metrics]
    if missing:
        raise ValueError(f"{who} has no validation metric(s): {missing}")


def model_card_is_current(path, version):
    """True if the model card contains ``Version du registre ... <version>``."""
    path = Path(path)
    if not path.exists():
        return False
    found = MODEL_CARD_PATTERN.search(path.read_text(encoding="utf-8"))
    return bool(found) and found.group(1) == str(version)


def run_gate(
    version,
    candidate,
    production,
    *,
    tests_passed,
    model_card_ok,
    max_rmse_log,
    max_mae,
    max_degradation=0.0,
):
    """Evaluate the four checks. ``production`` is None for a first deployment."""
    _require(candidate, f"Version {version}")
    reasons = []

    broken = check_thresholds(candidate, max_rmse_log, max_mae)
    reasons += [f"absolute error: {text}" for text in broken]

    degradation_ok = True
    if production is not None:
        _require(production, "The champion")
        limit = production["rmse_log"] * (1 + max_degradation)
        degradation_ok = candidate["rmse_log"] <= limit
        if not degradation_ok:
            reasons.append(
                f"degradation: rmse_log {candidate['rmse_log']:.4f} is worse than "
                f"the champion ({production['rmse_log']:.4f})"
            )

    if not tests_passed:
        reasons.append("tests: the test suite did not pass")
    if not model_card_ok:
        reasons.append(f"model card: it does not mention version {version}")

    checks = {
        "absolute_error": not broken,
        "no_degradation": degradation_ok,
        "tests_passed": bool(tests_passed),
        "model_card_current": bool(model_card_ok),
    }
    return GateResult(str(version), all(checks.values()), checks, reasons)
