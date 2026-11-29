"""Train v1 with MLflow tracking.   Run from the repo root:  python scripts/train_v1.py
 * one run per experiment in params.yaml (3+), each logging data_sha256 and mae_* metrics
 * best experiment is refit on ALL cleaned train rows -> run 'v1_final' -> registered as version 1
 * alias `champion` -> version 1, and models/model.joblib is exported for the service"""
import sys

import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient

from fishcatch.cleaning import clean_train
from fishcatch.config import load_params, path_of
from fishcatch.modeling import build_pipeline, features_of, fit_and_score, mae, time_split
from fishcatch.utils import read_json, sha256_file, write_json


def select_best(results):
    """Lowest validation MAE wins."""
    return min(results, key=lambda r: r["mae_valid"])


def hp_params(exp):
    return {f"hp_{k}": v for k, v in exp.get("params", {}).items()}


def main(force=False):
    p = load_params()
    d, t, ml = p["data"], p["data"]["target"], p["mlflow"]
    raw = pd.read_csv(path_of("train_csv", p))
    clean = clean_train(raw, read_json(path_of("findings_json", p)), p)
    sha = sha256_file(path_of("train_csv", p))          # hash of the ORIGINAL file

    mlflow.set_tracking_uri(ml["tracking_uri"])
    mlflow.set_experiment(ml["experiment"])
    client = MlflowClient()
    if client.search_model_versions(f"name='{ml['model_name']}'") and not force:
        sys.exit("Model already registered. To start over delete mlflow.db and mlruns/ (or pass --force).")

    tr, va = time_split(clean, d["date_col"], p["training"]["valid_fraction"])
    results = []
    for exp in p["training"]["experiments"]:
        _, m_tr, m_va = fit_and_score(exp, tr, va, p)
        with mlflow.start_run(run_name=exp["name"]) as run:
            mlflow.log_params({"model": exp["model"], **hp_params(exp), "data_sha256": sha,
                               "n_train_rows": len(tr), "stage": "experiment"})
            mlflow.log_metrics({"mae_train": m_tr, "mae_valid": m_va})
        results.append({"exp": exp, "mae_valid": m_va, "mae_train": m_tr, "run_id": run.info.run_id})
        print(f"{exp['name']:<12} mae_train={m_tr:8.2f}  mae_valid={m_va:8.2f}")

    best = select_best(results)
    exp = best["exp"]
    final = build_pipeline(exp["model"], exp.get("params", {}), d["numeric"], d["categorical"],
                           p["training"]["random_state"])
    final.fit(features_of(clean, p), clean[t])
    with mlflow.start_run(run_name="v1_final") as run:
        mlflow.log_params({"model": exp["model"], **hp_params(exp), "data_sha256": sha,
                           "n_train_rows": len(clean), "best_experiment": exp["name"], "stage": "v1"})
        mlflow.log_metrics({"mae_valid": best["mae_valid"],
                            "mae_train_full": mae(clean[t], final.predict(features_of(clean, p)))})
        info = mlflow.sklearn.log_model(final, name="model", serialization_format="cloudpickle")
        mv = mlflow.register_model(info.model_uri, ml["model_name"])
    client.set_registered_model_alias(ml["model_name"], ml["alias"], mv.version)

    out = path_of("model_path", p)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, out)
    write_json({"run_id": run.info.run_id, "version": int(mv.version), "best_experiment": exp,
                "mae_valid": best["mae_valid"], "data_sha256": sha}, path_of("mlflow_summary_json", p))
    print(f"\nBest: {exp['name']}  | v1 run id: {run.info.run_id} | version {mv.version} @ {ml['alias']}")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
