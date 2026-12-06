"""Prediction journal: one JSON line per prediction, real prices added later.

``predictions.jsonl`` holds what the API answered; ``actuals.jsonl`` holds the
real sale prices received afterwards. Both are linked by ``prediction_id`` and
are the input of the monitoring (error and drift).
"""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path


class PredictionLog:
    def __init__(self, directory):
        directory = Path(directory)
        self.predictions_path = directory / "predictions.jsonl"
        self.actuals_path = directory / "actuals.jsonl"
        self._lock = threading.Lock()

    def _append(self, path, record):
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def record_prediction(
        self, prediction_id, inputs, estimated_price, model_version, timestamp
    ):
        """Append one prediction. ``inputs`` are the house features only."""
        self._append(
            self.predictions_path,
            {
                "prediction_id": prediction_id,
                "timestamp": timestamp,
                "model_version": model_version,
                "inputs": inputs,
                "estimated_price": estimated_price,
            },
        )

    def read(self, path):
        """All records of a journal file (empty list if it does not exist)."""
        if not path.exists():
            return []
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def has_prediction(self, prediction_id):
        return any(
            record["prediction_id"] == prediction_id
            for record in self.read(self.predictions_path)
        )

    def record_actual(self, prediction_id, actual_price):
        """Attach the real sale price to an earlier prediction."""
        self._append(
            self.actuals_path,
            {
                "prediction_id": prediction_id,
                "actual_price": actual_price,
                "received_at": datetime.now(timezone.utc).isoformat(),
            },
        )
