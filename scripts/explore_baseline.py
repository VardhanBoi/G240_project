"""Quick look at the target and two naive baselines BEFORE cleaning (to see how much cleaning helps)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fishcatch.config import load_params, path_of  # noqa: E402
from fishcatch.modeling import features_of, fit_and_score, mae, time_split  # noqa: E402

p = load_params()
t = p["data"]["target"]
df = pd.read_csv(path_of("train_csv", p))
print(df[t].describe())
print("\nlargest 15 targets:", sorted(df[t].dropna())[-15:])
tr, va = time_split(df.dropna(subset=[t]), p["data"]["date_col"], 0.2)
print("\nbaseline 1 - always predict the training median: MAE =", round(mae(va[t], [tr[t].median()] * len(va)), 2))
_, _, m = fit_and_score(p["training"]["experiments"][1], tr, va, p)
print("baseline 2 - random forest on the DIRTY data:      MAE =", round(m, 2))
print("Your cleaned-data model (stage 2) should beat both.")
