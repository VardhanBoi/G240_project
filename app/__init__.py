"""Makes `uvicorn app.main:app` work from the repo root without setting PYTHONPATH
(the Docker image sets PYTHONPATH too, so both ways work)."""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
