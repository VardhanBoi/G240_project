# Data card (Data lead fills this in — it is your viva script)

| Question | Your answer (from reports/data_findings.json) |
|---|---|
| Rows in train.csv as given | |
| Which of the 7 problems are present? | |
| For each present problem: column, group, factor, count, dates | |
| How did you confirm each one by eye (plot / value_counts)? | |
| For each ABSENT problem: what exactly did you test? | |
| Order of cleaning steps and why that order | spelling → duplicates → leak → sentinels → units → stuck → typos |
| What happens to rows with a missing feature? | median / "unknown" imputation inside the model pipeline |
| Rows removed by cleaning | |

Be ready to run `python scripts/run_data_checks.py` live in the viva and explain each function in `src/fishcatch/data_checks.py`.
