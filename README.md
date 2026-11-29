# MP304 — Catch prediction (Fishing Boat Catch, Dehradun) for the Dehradun Fisherfolk Cooperative

**Group id:** `G240`  **Problem id:** `MP304`

| Member | Enrolment no. | GitHub username | Role |
|---|---|---|---|
| ARYAVARDHANSINGH | S24CSEU0704 | VardhanBoi | Data lead, Service lead |
| AKSHATPANDEY | S24CSEU0285 | akshatpandey0602 | Model lead |
| HirenJain | S24CSEU0719 | Hiren25 | Ops lead |

Former member (left the group, no commits in this repository): HimanshuSinghKumar, S24CSEU0721.

## What this repo does
Predicts `catch_kg` (regression, MAE) for a fishing trip. Pipeline: DVC-tracked data →
seven data checks → cleaning → MLflow-tracked training → FastAPI service → Docker →
GitHub Actions CI → Kubernetes files → drift monitoring and retraining.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install dvc            # CLI tool, not imported by our code
dvc pull                   # only if a remote is configured; otherwise copy the CSVs into data/raw/
```

## Run order
```bash
python scripts/run_data_checks.py      # data lead  -> reports/data_findings.json
python scripts/clean_data.py           # data lead  -> data/processed/train_clean.csv
python scripts/train_v1.py               # model lead -> mlflow.db, models/model.joblib
uvicorn app.main:app --port 8000       # service lead
pytest -q
```

## Layout
See the handbook section 5. Code is in `src/fishcatch/`, service in `app/`, tests in `tests/`.
