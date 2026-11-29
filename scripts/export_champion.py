"""Copy the @champion model out of MLflow into models/model.joblib (commit that file)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fishcatch.registry import champion_version, export_champion  # noqa: E402

print("champion is version", champion_version(), "->", export_champion())
