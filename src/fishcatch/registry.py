"""Thin helpers around the MLflow model registry."""
import joblib
import mlflow
from mlflow import MlflowClient

from fishcatch.config import load_params, path_of


def connect(params=None):
    p = params or load_params()
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    return MlflowClient()


def load_version(version, params=None):
    p = params or load_params()
    connect(p)
    return mlflow.sklearn.load_model(f"models:/{p['mlflow']['model_name']}/{version}")


def load_champion(params=None):
    p = params or load_params()
    connect(p)
    return mlflow.sklearn.load_model(f"models:/{p['mlflow']['model_name']}@{p['mlflow']['alias']}")


def champion_version(params=None):
    p = params or load_params()
    mv = connect(p).get_model_version_by_alias(p["mlflow"]["model_name"], p["mlflow"]["alias"])
    return int(mv.version)


def list_versions(params=None):
    p = params or load_params()
    return sorted(int(v.version) for v in connect(p).search_model_versions(f"name='{p['mlflow']['model_name']}'"))


def export_champion(params=None):
    """Write the @champion model to models/model.joblib (what the Docker image loads)."""
    p = params or load_params()
    out = path_of("model_path", p)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(load_champion(p), out)
    return out
