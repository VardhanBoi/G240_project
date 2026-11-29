"""Run on your laptop / in CI once models/ and predictions/ are committed. Skipped if the file is absent."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import main
from fishcatch.config import load_params, path_of

P = load_params()


@pytest.mark.skipif(not path_of("model_path", P).exists(), reason="models/model.joblib not committed yet")
def test_real_model_file_serves_a_sensible_prediction(good):
    main._model = None                                  # force a real load from models/model.joblib
    r = TestClient(main.app).post("/predict", json=good)
    assert r.status_code == 200 and 0 <= r.json()["prediction"] < 3000


@pytest.mark.skipif(not path_of("predictions_csv", P).exists(), reason="predictions not generated yet")
def test_holdout_predictions_file_format():
    df = pd.read_csv(path_of("predictions_csv", P))
    assert list(df.columns) == ["record_id", "prediction"]
    assert df["record_id"].is_unique and df["prediction"].notna().all() and (df["prediction"] >= 0).all()
