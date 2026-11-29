"""Cleans train.csv -> data/processed/train_clean.csv (not committed; `dvc repro` can rebuild it)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fishcatch.cleaning import clean_train, cleaning_summary  # noqa: E402
from fishcatch.config import ROOT, load_params, path_of  # noqa: E402
from fishcatch.utils import read_json  # noqa: E402

p = load_params()
raw = pd.read_csv(path_of("train_csv", p))
clean = clean_train(raw, read_json(path_of("findings_json", p)), p)
out = ROOT / "data" / "processed" / "train_clean.csv"
out.parent.mkdir(parents=True, exist_ok=True)
clean.to_csv(out, index=False)
print(cleaning_summary(raw, clean))
print("target after cleaning:\n", clean[p["data"]["target"]].describe())
