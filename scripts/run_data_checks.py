"""Runs the seven data checks on YOUR train.csv and writes reports/data_findings.json.
Then copy the numbers into the data part of reports/findings.yaml."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fishcatch.config import load_params, path_of  # noqa: E402
from fishcatch.data_checks import run_all_checks  # noqa: E402


def main():
    p = load_params()
    train = pd.read_csv(path_of("train_csv", p))
    later = pd.read_csv(path_of("later_csv", p))
    holdout = pd.read_csv(path_of("holdout_csv", p))
    report = run_all_checks(train, later, holdout, p)

    out = path_of("findings_json", p)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")

    print(f"rows in train.csv: {report['rows_in_train']}")
    for k in ("leaking_column", "unit_mixup", "sentinel_value", "duplicate_rows",
              "stuck_sensor", "target_typos", "spelling_variants"):
        r = report[k]
        print(f"\n== {k}: present = {r['present']}")
        for key, val in r.items():
            if key != "present":
                print(f"   {key}: {val}")
    print(f"\nSaved {out}. CHECK each finding by eye (plots, value_counts) before you submit it.")


if __name__ == "__main__":
    main()
