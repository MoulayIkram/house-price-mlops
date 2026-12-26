"""Structured (JSON) logging for the API, without any request content."""

import json
import logging
import sys
from datetime import datetime, timezone

LOGGER_NAME = "house_prices_api"
# Only these extra fields are written: no body, no header, no address.
ALLOWED_FIELDS = (
    "request_id",
    "method",
    "path",
    "status",
    "duration_ms",
    "model_version",
    "error",
)


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        for field in ALLOWED_FIELDS:
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        if record.exc_info and record.exc_info[1] is not None:
            payload["exception"] = type(record.exc_info[1]).__name__
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level="INFO"):
    """Send JSON lines to the standard output. Safe to call several times."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    return logger
