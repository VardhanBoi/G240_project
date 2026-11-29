"""Monitoring question 2: v1's MAE on later.csv, per harbour. Also logs `mae_later` on the v1 run."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fishcatch.config import load_params, path_of  # noqa: E402
from fishcatch.modeling import features_of, mae  # noqa: E402
from fishcatch.monitoring import load_later, mae_by_group, worst_group  # noqa: E402
from fishcatch.registry import connect, load_version  # noqa: E402
from fishcatch.utils import read_json, write_json  # noqa: E402

p = load_params()
later = load_later(p)
v1 = load_version(1, p)
overall = mae(later[p["data"]["target"]], v1.predict(features_of(later, p)))
groups = mae_by_group(v1, later, p)
run_id = read_json(path_of("mlflow_summary_json", p))["run_id"]
connect(p).log_metric(run_id, "mae_later", overall)
report = {"mae_later_overall": overall, "mae_by_group": groups, "worst_served_group": worst_group(groups)}
write_json(report, path_of("monitoring_v1_json", p))
print(report)
