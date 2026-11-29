import json
import logging

from fishcatch.logging_config import JsonFormatter


def test_each_prediction_writes_one_json_log_line(client, good, caplog):
    with caplog.at_level(logging.INFO, logger="catch.api"):
        assert client.post("/predict", json=good).status_code == 200
    rec = [r for r in caplog.records if getattr(r, "event", "") == "prediction"]
    assert len(rec) == 1
    obj = json.loads(JsonFormatter().format(rec[0]))
    assert obj["event"] == "prediction" and "prediction" in obj and "latency_ms" in obj


def test_rejected_requests_are_not_logged_as_predictions(client, good, caplog):
    good["trip_hours"] = 1.0
    with caplog.at_level(logging.INFO, logger="catch.api"):
        assert client.post("/predict", json=good).status_code == 422
    assert not [r for r in caplog.records if getattr(r, "event", "") == "prediction"]
