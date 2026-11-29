from fishcatch.config import load_params, path_of


def test_params_load_and_have_core_sections():
    p = load_params()
    for key in ("paths", "data", "mlflow", "training", "monitoring"):
        assert key in p


def test_target_and_features_are_declared():
    d = load_params()["data"]
    assert d["target"] == "catch_kg"
    assert len(d["numeric"]) == 6 and len(d["categorical"]) == 2


def test_path_of_returns_absolute_path():
    assert path_of("train_csv").is_absolute()
