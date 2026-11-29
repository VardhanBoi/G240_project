import pytest


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_returns_a_number(client, good):
    r = client.post("/predict", json=good)
    assert r.status_code == 200 and isinstance(r.json()["prediction"], float)


def test_client_rule_distance_above_100_is_rejected(client, good):
    good["distance_from_shore_km"] = 100.5
    assert client.post("/predict", json=good).status_code == 422


def test_client_rule_trip_hours_below_1_5_is_rejected(client, good):
    good["trip_hours"] = 1.4
    assert client.post("/predict", json=good).status_code == 422


@pytest.mark.parametrize("field,value", [("distance_from_shore_km", 100), ("trip_hours", 1.5)])
def test_boundary_values_are_accepted(client, good, field, value):
    good[field] = value
    assert client.post("/predict", json=good).status_code == 200


def test_missing_field_and_extra_field_are_rejected(client, good):
    missing = dict(good); missing.pop("crew")
    assert client.post("/predict", json=missing).status_code == 422
    extra = dict(good, colour="red")
    assert client.post("/predict", json=extra).status_code == 422


def test_spelling_variants_in_requests_are_understood(client, good):
    good["boat"], good["harbour"] = " TRAWLER", "north jetty"
    assert client.post("/predict", json=good).status_code == 200
    good["boat"] = "submarine"
    assert client.post("/predict", json=good).status_code == 422
