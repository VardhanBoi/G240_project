"""Small helpers shared by training, monitoring and the service."""
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    """SHA-256 of a file's raw bytes. Log this as `data_sha256` for the ORIGINAL train.csv."""
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                          encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
