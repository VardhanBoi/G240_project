"""Predict holdout_features.csv with the @champion model -> predictions/holdout_predictions.csv"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fishcatch.cleaning import normalise_categories  # noqa: E402
from fishcatch.config import load_params, path_of  # noqa: E402
from fishcatch.modeling import features_of  # noqa: E402
from fishcatch.registry import champion_version, load_champion  # noqa: E402

p = load_params()
hold = normalise_categories(pd.read_csv(path_of("holdout_csv", p)), p)
pred = load_champion(p).predict(features_of(hold, p)).clip(min=0)
out = pd.DataFrame({"record_id": hold[p["data"]["id_col"]], "prediction": pred.round(2)})
dest = path_of("predictions_csv", p)
dest.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(dest, index=False)
print(f"champion v{champion_version(p)} -> {len(out)} rows -> {dest}\n", out.describe().T)
