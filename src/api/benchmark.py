"""Measure the latency and the throughput of a running API.

python -m src.api.benchmark --url http://127.0.0.1:8000 --requests 200 --workers 4
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SAMPLE_HOUSE = {
    "OverallQual": 7,
    "GrLivArea": 1710,
    "YearBuilt": 2003,
    "Neighborhood": "CollgCr",
}
OBJECTIVE_P95_MS = 200.0


def _one_call(url, payload):
    """Duration in ms of one /predict call, or None if it failed."""
    request = urllib.request.Request(
        f"{url}/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
    except Exception:
        return None
    return (time.perf_counter() - start) * 1000


def run_benchmark(url, payload=None, requests=200, workers=4):
    """Send ``requests`` predictions with ``workers`` parallel clients."""
    payload = payload or SAMPLE_HOUSE
    _one_call(url, payload)  # warm-up: the first call loads the model

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda _: _one_call(url, payload), range(requests)))
    elapsed = time.perf_counter() - start

    durations = np.array([r for r in results if r is not None])
    errors = results.count(None)
    if durations.size == 0:
        raise RuntimeError("Every request failed: is the API running?")
    return {
        "requests": requests,
        "workers": workers,
        "errors": errors,
        "mean_ms": round(float(durations.mean()), 2),
        "p50_ms": round(float(np.percentile(durations, 50)), 2),
        "p95_ms": round(float(np.percentile(durations, 95)), 2),
        "p99_ms": round(float(np.percentile(durations, 99)), 2),
        "throughput_rps": round(requests / elapsed, 1),
    }


def main(argv=None):  # pragma: no cover (command line entry point)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--objective-p95-ms", type=float, default=OBJECTIVE_P95_MS)
    args = parser.parse_args(argv)

    report = run_benchmark(args.url, requests=args.requests, workers=args.workers)
    print(json.dumps(report, indent=2))
    ok = report["errors"] == 0 and report["p95_ms"] <= args.objective_p95_ms
    print("OBJECTIVE MET" if ok else "OBJECTIVE NOT MET")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
