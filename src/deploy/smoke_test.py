"""Smoke test of a running API: is it up, does it predict, does it log?

python -m src.deploy.smoke_test --url http://127.0.0.1:8000

Works on a local API as well as on the Docker deployment. Exit code 0 if every
check passes, 1 otherwise.
"""

import argparse
import json
import time
import urllib.error
import urllib.request

SAMPLE_HOUSE = {
    "OverallQual": 7,
    "GrLivArea": 1710,
    "YearBuilt": 2003,
    "Neighborhood": "CollgCr",
}
PRICE_RANGE = (20_000, 1_000_000)  # a plausible price for this house, in dollars


def _call(method, url, payload=None, timeout=15):
    """Return (status code, JSON body). HTTP errors are returned, not raised."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}")


def wait_until_healthy(base_url, timeout=90, interval=2):
    """Poll /health until it answers 200; False if it never does."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if _call("GET", f"{base_url}/health", timeout=5)[0] == 200:
                return True
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(interval)
    return False


def run_checks(base_url):
    """Run the checks; returns a list of (name, passed, detail)."""
    results = []

    def check(name, passed, detail=""):
        results.append((name, bool(passed), detail))

    status, body = _call("GET", f"{base_url}/health")
    check("health is ok", status == 200 and body.get("status") == "ok", body)

    status, body = _call("GET", f"{base_url}/model-info")
    check("model info has a version", status == 200 and "version" in body, body)

    status, body = _call("POST", f"{base_url}/predict", SAMPLE_HOUSE)
    price = body.get("estimated_price", 0) if status == 200 else 0
    check(
        "prediction is plausible",
        status == 200 and PRICE_RANGE[0] < price < PRICE_RANGE[1],
        f"status {status}, price {price}",
    )

    bad = {**SAMPLE_HOUSE, "OverallQual": 11}
    check(
        "invalid input is rejected (422)",
        _call("POST", f"{base_url}/predict", bad)[0] == 422,
    )

    prediction_id = body.get("prediction_id") if status == 200 else None
    if prediction_id:
        status, _ = _call(
            "POST",
            f"{base_url}/predictions/{prediction_id}/actual",
            {"actual_price": 215000},
        )
        check("real price can be attached (201)", status == 201, f"status {status}")
    else:
        check("real price can be attached (201)", False, "no prediction_id")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args(argv)

    if not wait_until_healthy(args.url, args.timeout):
        print(f"FAIL: the API at {args.url} is not healthy after {args.timeout} s.")
        return 1
    results = run_checks(args.url)
    for name, passed, detail in results:
        label = "PASS" if passed else "FAIL"
        print(f"{label} {name}" + ("" if passed else f" {detail}"))
    ok = all(passed for _, passed, _ in results)
    print("SMOKE TEST PASSED" if ok else "SMOKE TEST FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
