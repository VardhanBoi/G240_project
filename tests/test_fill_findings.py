import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("ff", Path(__file__).resolve().parents[1] / "scripts" / "fill_findings.py")
ff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ff)

FORM = """group_id: "G1"
data_issues:
  unit_mixup:
    present: null
    factor: null           # wrong = right x factor
monitoring:
  mae_by_group:
    'Lagoon': null
  decision: null
"""


def test_fill_keeps_comments_and_quotes():
    out = ff.fill(FORM, {("data_issues", "unit_mixup", "present"): True,
                         ("data_issues", "unit_mixup", "factor"): 60,
                         ("monitoring", "mae_by_group", "Lagoon"): 12.5,
                         ("monitoring", "decision"): "keep"})
    assert "present: true" in out and "factor: 60           # wrong = right x factor" in out
    assert "'Lagoon': 12.5" in out and 'decision: "keep"' in out and 'group_id: "G1"' in out


def test_fill_leaves_unknown_keys_null():
    assert "decision: null" in ff.fill(FORM, {})
