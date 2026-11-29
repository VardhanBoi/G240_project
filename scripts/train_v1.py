"""Train v1.   python scripts/train_v1.py   (add --force to register again after deleting nothing)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fishcatch.train import main  # noqa: E402

if __name__ == "__main__":
    main(force="--force" in sys.argv)
