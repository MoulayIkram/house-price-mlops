"""Send realistic traffic to the API, unchanged or drifted (for the demonstration).

    python -m src.monitoring.drift_replay --url http://127.0.0.1:8000 --n 200
    python -m src.monitoring.drift_replay --n 200 --scenario unit_error

The houses come from the validation part of the dataset, which the model has not
seen. The scenarios are those of ``src.monitoring.drift_simulate``.
"""

import argparse
import json
import urllib.request

import numpy as np

from src import config
from src.data.loader import load_data, remove_outliers
from src.data.split import split_data
from src.monitoring.drift_simulate import SCENARIOS

DEFAULT_SEED = config.RANDOM_STATE


def build_payloads(n, scenario="unchanged", seed=DEFAULT_SEED):
    """``n`` requests built from validation houses, with the scenario applied."""
    if scenario not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario '{scenario}'. Choose from {list(SCENARIOS)}."
        )
    df = remove_outliers(load_data(config.TRAIN_PATH))
    _, X_val, _, _ = split_data(df)
    columns = config.DRIFT_NUMERIC_FEATURES + config.DRIFT_CATEGORICAL_FEATURES
    pool = X_val[columns].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    window = pool.sample(n=n, replace=n > len(pool), random_state=seed).copy()
    window = SCENARIOS[scenario](window, rng)
    return [
        {
            key: (value if isinstance(value, str) else int(value))
            for key, value in row.items()
        }
        for row in window.to_dict(orient="records")
    ]


def post_prediction(url, payload):
    request = urllib.request.Request(
        f"{url}/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status == 200
    except Exception:
        return False


def replay(url, n, scenario="unchanged", seed=DEFAULT_SEED):
    """Send the requests. Returns the number of accepted and failed predictions."""
    results = [post_prediction(url, p) for p in build_payloads(n, scenario, seed)]
    return {"sent": n, "accepted": sum(results), "failed": n - sum(results)}


def main(argv=None):  # pragma: no cover (command line entry point)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--scenario", default="unchanged", choices=list(SCENARIOS))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    result = replay(args.url, args.n, args.scenario, args.seed)
    print(result)
    return 0 if result["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
