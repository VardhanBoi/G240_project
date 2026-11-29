def test_prediction_is_never_negative(client, good):
    good.update(trip_hours=1.5, net_length_m=0, wave_height_m=10, crew=1)
    assert client.post("/predict", json=good).json()["prediction"] >= 0


def test_more_net_means_more_catch_on_the_tiny_model(client, good):
    small = client.post("/predict", json={**good, "net_length_m": 60}).json()["prediction"]
    large = client.post("/predict", json={**good, "net_length_m": 380}).json()["prediction"]
    assert large > small


def test_missing_model_file_gives_503(monkeypatch, good):
    from fastapi.testclient import TestClient
    from app import main
    monkeypatch.setattr(main, "_model", None)
    monkeypatch.setattr(main, "path_of", lambda *a, **k: __import__("pathlib").Path("/nope/model.joblib"))
    assert TestClient(main.app).post("/predict", json=good).status_code == 503
