"""Monitoring questions 3 and 4: retrain v2, compare on the last 30% of later.csv, apply the 5% rule."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fishcatch.retrain import main  # noqa: E402

if __name__ == "__main__":
    main(force="--force" in sys.argv)
