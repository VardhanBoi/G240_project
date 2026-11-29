# Submission checklist (Ops lead owns this; every member ticks it)

Run first: `python scripts/preflight.py --stage 4` and `pytest -q` — both must be clean.

- [ ] Repo is **public**; link opens in a private window.
- [ ] README: group id, problem id, the enrolment numbers of the active members and the note about the former member (no TODO left).
- [ ] `reports/findings.yaml` present, filled by `python scripts/fill_findings.py`, and every value re-checked by a human.
- [ ] `mlflow.db` committed; alias `champion` set; versions 1 and 2 both exist.
- [ ] `models/model.joblib` is the champion (`python scripts/export_champion.py`) and is committed.
- [ ] `predictions/holdout_predictions.csv` committed (`record_id,prediction`, 250 rows).
- [ ] `data/raw/train.csv.dvc`, `later.csv.dvc`, `holdout_features.csv` committed; the two big CSVs are NOT in git.
- [ ] GitHub **Actions tab shows a green tick** on the latest commit.
- [ ] Docker image builds: `docker build -t mp304-api:1.0 .` and `scripts/smoke_test.py` passes.
- [ ] Every active member has commits under their own GitHub account (`git shortlog -sn` shows 3 authors).
- [ ] **Every member** submits the form separately, same repo link, own Bennett account, honest roles/hours.
- [ ] Nobody pushes after the last member's form time (that work is ignored).
- [ ] Everyone can explain every file (see each stage's viva notes).
