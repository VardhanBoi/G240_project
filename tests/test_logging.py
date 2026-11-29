import json
import logging

from fishcatch.logging_config import JsonFormatter, configure_logging


def _record(**extra):
    r = logging.LogRecord("t", logging.INFO, __file__, 1, "prediction made", (), None)
    r.__dict__.update(extra)
    return r


def test_formatter_emits_one_json_line_with_extras():
    line = JsonFormatter().format(_record(prediction=123.4, latency_ms=2.5))
    obj = json.loads(line)
    assert "\n" not in line and obj["message"] == "prediction made"
    assert obj["prediction"] == 123.4 and obj["level"] == "INFO"


def test_configure_is_idempotent_and_uses_stdout():
    import sys
    root = configure_logging()
    n = len(root.handlers)
    configure_logging()
    assert len(root.handlers) == n
    assert any(getattr(h, "stream", None) is sys.stdout for h in root.handlers if hasattr(h, "_catch_json"))
