"""Retrain v2 and apply the client's promotion rule.
v2 = best v1 settings, trained on cleaned train + FIRST 70% of later.csv (by date).
Compare v1 and v2 on the LAST 30%. Promote v2 only if its MAE is at least 5% lower."""
import sys

import joblib
import mlflow
import pandas as pd

from fishcatch.cleaning import clean_train
from fishcatch.config import load_params, path_of
from fishcatch.modeling import build_pipeline, features_of, mae
from fishcatch.monitoring import load_later
from fishcatch.registry import connect, list_versions, load_version
from fishcatch.train import hp_params
from fishcatch.utils import read_json, sha256_file, write_json


def split_later(later, fraction):
    """`later` must already be sorted by date. First `fraction` -> training, rest -> check set."""
    n = int(round(len(later) * fraction))
    return later.iloc[:n], later.iloc[n:]


def promotion_decision(mae_v1, mae_v2, min_improvement=0.05):
    improvement = (mae_v1 - mae_v2) / mae_v1
    return {"improvement": improvement, "decision": "promote" if improvement >= min_improvement else "keep"}


def main(force=False):
    p = load_params()
    d, t, ml = p["data"], p["data"]["target"], p["mlflow"]
    client = connect(p)
    if len(list_versions(p)) >= 2 and not force:
        sys.exit("A version 2 already exists. Re-running would register version 3 (use --force if you really want that).")

    later = load_later(p)
    later_a, later_b = split_later(later, p["monitoring"]["later_train_fraction"])
    clean = clean_train(pd.read_csv(path_of("train_csv", p)), read_json(path_of("findings_json", p)), p)
    cols = d["numeric"] + d["categorical"] + [t]
    train2 = pd.concat([clean[cols], later_a[cols]], ignore_index=True)

    exp = read_json(path_of("mlflow_summary_json", p))["best_experiment"]
    v2 = build_pipeline(exp["model"], exp.get("params", {}), d["numeric"], d["categorical"],
                        p["training"]["random_state"]).fit(features_of(train2, p), train2[t])
    v1 = load_version(1, p)
    mae1 = mae(later_b[t], v1.predict(features_of(later_b, p)))
    mae2 = mae(later_b[t], v2.predict(features_of(later_b, p)))
    verdict = promotion_decision(mae1, mae2, p["monitoring"]["promotion_min_improvement"])

    mlflow.set_experiment(ml["experiment"])
    with mlflow.start_run(run_name="v2_retrain") as run:
        mlflow.log_params({"model": exp["model"], **hp_params(exp), "stage": "v2",
                           "data_sha256": sha256_file(path_of("train_csv", p)), "n_train_rows": len(train2),
                           "trained_on": "clean train + first 70% of later"})
        mlflow.log_metrics({"mae_check_v1": mae1, "mae_check_v2": mae2, "improvement": verdict["improvement"]})
        info = mlflow.sklearn.log_model(v2, name="model", serialization_format="cloudpickle")
        mv = mlflow.register_model(info.model_uri, ml["model_name"])
    if verdict["decision"] == "promote":
        client.set_registered_model_alias(ml["model_name"], ml["alias"], mv.version)
        out = path_of("model_path", p)
        joblib.dump(v2, out)
    champion = int(mv.version) if verdict["decision"] == "promote" else 1
    report = {"mae_v1_on_check": mae1, "mae_v2_on_check": mae2, "improvement": verdict["improvement"],
              "decision": verdict["decision"], "min_improvement": p["monitoring"]["promotion_min_improvement"],
              "check_rows": len(later_b), "v2_train_rows": len(train2), "v2_version": int(mv.version),
              "v2_run_id": run.info.run_id, "champion_version": champion}
    write_json(report, path_of("monitoring_json", p))
    print(report)


if __name__ == "__main__":
    main(force="--force" in sys.argv)
