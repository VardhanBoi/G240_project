"""Monitoring question 1: PSI per numeric column (cleaned train vs later) -> reports/psi.json"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fishcatch.cleaning import clean_train  # noqa: E402
from fishcatch.config import load_params, path_of  # noqa: E402
from fishcatch.psi import psi_report  # noqa: E402
from fishcatch.utils import read_json, write_json  # noqa: E402

p = load_params()
clean = clean_train(pd.read_csv(path_of("train_csv", p)), read_json(path_of("findings_json", p)), p)
later = pd.read_csv(path_of("later_csv", p))
rep = psi_report(clean, later, p["data"]["numeric"], p["monitoring"]["psi_bins"])
write_json(rep, path_of("psi_json", p))
for c, v in sorted(rep["psi"].items(), key=lambda kv: -kv[1]):
    print(f"{c:<26}{v:8.4f}  {'LARGE' if v > 0.25 else 'moderate' if v > 0.1 else 'stable'}")
print("most drifted:", rep["most_drifted_feature"])
