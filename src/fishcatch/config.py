"""Reads params.yaml (one place for every setting) and resolves repo paths."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_params(path=None):
    p = Path(path) if path else ROOT / "params.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_of(key, params=None):
    """Absolute path for an entry of params['paths']."""
    params = params or load_params()
    return ROOT / params["paths"][key]
