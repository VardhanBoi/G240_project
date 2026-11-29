"""Self-check against handbook sections 5, 11 and 13.   python scripts/preflight.py --stage 4
--stage N only runs the checks that should already pass at that stage (1..4)."""
import argparse
import json
import re
import sqlite3
import subprocess
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = 3          # active members in the group (Himanshu left); change if the group changes
results = []


def check(stage, name, cond, hint=""):
    results.append((stage, name, bool(cond), hint))


def read(rel):
    p = ROOT / rel
    return p.read_text(encoding="utf-8", errors="ignore") if p.exists() else ""


def sql(q):
    db = ROOT / "mlflow.db"
    if not db.exists():
        return []
    con = sqlite3.connect(db)
    try:
        return con.execute(q).fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()


def main(stage):
    readme = read("README.md")
    check(1, "README has group id / problem id filled", readme and "TODO" not in readme, "replace every TODO")
    reqs = [l.strip() for l in read("requirements.txt").splitlines() if l.strip() and not l.startswith("#")]
    check(1, "requirements.txt fully pinned (==)", reqs and all("==" in l for l in reqs))
    check(1, "params.yaml exists", (ROOT / "params.yaml").exists())
    pkgs = [p for p in (ROOT / "src").glob("*") if (p / "__init__.py").exists()]
    mods = [m for p in pkgs for m in p.glob("*.py") if m.name != "__init__.py"]
    check(1, "src/<package> with 2+ modules", len(mods) >= 2)
    tests = list((ROOT / "tests").glob("test_*.py"))
    n_tests = sum(len(re.findall(r"^def test_", t.read_text(encoding="utf-8", errors="ignore"), re.M)) for t in tests)
    check(1, "3+ pytest tests", n_tests >= 3, f"found {n_tests}")
    check(1, "a TestClient test", any("TestClient" in t.read_text(encoding="utf-8", errors="ignore") for t in tests) or "TestClient" in read("tests/conftest.py"))
    check(1, ".dvc/config + train/later .dvc files",
          all((ROOT / f).exists() for f in [".dvc/config", "data/raw/train.csv.dvc", "data/raw/later.csv.dvc"]))
    check(1, "data/raw/holdout_features.csv committed", (ROOT / "data/raw/holdout_features.csv").exists())
    check(1, "CSVs themselves not in git", not subprocess.run(
        ["git", "ls-files", "data/raw/train.csv", "data/raw/later.csv"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    ci = read(".github/workflows/ci.yml")
    check(1, "ci.yml has `on:` + push + pytest", re.search(r"^on:", ci, re.M) and "push" in ci and "pytest" in ci)
    check(1, "findings.yaml exists", (ROOT / "reports/findings.yaml").exists())

    runs = sql("select count(*) from runs")
    check(2, "mlflow.db with 3+ runs", runs and runs[0][0] >= 3)
    shas = sql("select count(distinct run_uuid) from params where key='data_sha256'")
    check(2, "data_sha256 logged in every run", shas and runs and shas[0][0] == runs[0][0])
    check(2, "an MAE metric logged", sql("select 1 from metrics where key like '%mae%' limit 1"))
    check(2, "alias champion set", sql("select 1 from registered_model_aliases where alias='champion'"))
    check(2, "models/model.joblib exists", (ROOT / "models/model.joblib").exists())

    main_py = read("app/main.py")
    check(3, "app has /predict and /health", "/predict" in main_py and "/health" in main_py)
    schema = read("app/schemas.py")
    check(3, "client rules in schema (le=100, ge=1.5)", "le=100" in schema and "ge=1.5" in schema)
    check(3, "logging to stdout, JSON", any("JsonFormatter" in m.read_text(encoding="utf-8") for m in mods))
    df = read("Dockerfile")
    check(3, "Dockerfile: slim, EXPOSE 8000, 0.0.0.0", "python:3.12-slim" in df and "EXPOSE 8000" in df and "0.0.0.0" in df)
    check(3, "Dockerfile installs requirements before copying code",
          0 <= df.find("requirements.txt") < df.find("COPY src") if "COPY src" in df else False)
    check(3, ".dockerignore exists", (ROOT / ".dockerignore").exists())
    try:
        dep = yaml.safe_load(read("k8s/deployment.yaml"))
        svc = yaml.safe_load(read("k8s/service.yaml"))
        c = dep["spec"]["template"]["spec"]["containers"][0]
        check(3, "k8s names/image/replicas", dep["metadata"]["name"] == "mp304-api" and svc["metadata"]["name"] == "mp304-svc"
              and c["image"] == "mp304-api:1.0" and dep["spec"]["replicas"] == 3)
        check(3, "k8s selector matches pod labels", all(dep["spec"]["template"]["metadata"]["labels"].get(k) == v
                                                          for k, v in svc["spec"]["selector"].items()))
        check(3, "k8s probes on /health, liveness waits longer",
              c["readinessProbe"]["httpGet"]["path"] == "/health" and c["livenessProbe"]["httpGet"]["path"] == "/health"
              and c["livenessProbe"]["initialDelaySeconds"] > c["readinessProbe"]["initialDelaySeconds"])
    except Exception as e:  # noqa: BLE001
        check(3, "k8s files parse", False, str(e))

    versions = sql("select count(*) from model_versions")
    check(4, "2+ model versions registered", versions and versions[0][0] >= 2)
    pred, hold = ROOT / "predictions/holdout_predictions.csv", ROOT / "data/raw/holdout_features.csv"
    if pred.exists() and hold.exists():
        a, b = pd.read_csv(pred), pd.read_csv(hold)
        check(4, "holdout predictions: columns", list(a.columns) == ["record_id", "prediction"])
        check(4, "holdout predictions: every record_id", set(a.record_id) == set(b.record_id) and len(a) == len(b))
    else:
        check(4, "holdout predictions file exists", False)
    check(4, "reports/psi.json + monitoring.json", (ROOT / "reports/psi.json").exists() and (ROOT / "reports/monitoring.json").exists())
    try:
        form = yaml.safe_load(read("reports/findings.yaml"))
        di = form["data_issues"]
        ok_form = all(isinstance(v["present"], bool) for v in di.values()) and \
            all(v is not None for v in form["tracking"].values()) and \
            all(v is not None for k, v in form["monitoring"].items() if not isinstance(v, dict)) and \
            all(x is not None for k in ("psi", "mae_by_group") for x in form["monitoring"][k].values())
    except Exception:  # noqa: BLE001
        ok_form = False
    check(4, "findings.yaml complete (present flags, tracking, monitoring)", ok_form, "run scripts/fill_findings.py")
    out = subprocess.run(["git", "shortlog", "-sn", "--all"], cwd=ROOT, capture_output=True, text=True).stdout
    check(4, f"{MEMBERS} different commit authors", len(out.strip().splitlines()) >= MEMBERS, "every active member must commit from their own account")

    shown = [r for r in results if r[0] <= stage]
    for s, name, ok, hint in shown:
        print(("PASS " if ok else "FAIL ") + f"[stage {s}] {name}" + (f"   <- {hint}" if hint and not ok else ""))
    bad = [r for r in shown if not r[2]]
    print(f"\n{len(shown) - len(bad)}/{len(shown)} checks pass")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=4)
    main(ap.parse_args().stage)
