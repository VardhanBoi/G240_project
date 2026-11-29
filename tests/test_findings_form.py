"""Guards the form the marking tool reads. Fails if a key is missing or a value is left null by mistake."""
import pytest
import yaml

from fishcatch.config import ROOT, load_params, path_of

FORM = ROOT / "reports" / "findings.yaml"
pytestmark = pytest.mark.skipif(not FORM.exists(), reason="reports/findings.yaml not added yet")
KINDS = {"leaking_column": ["column"], "unit_mixup": ["column", "group_value", "factor"],
         "sentinel_value": ["column", "value", "count"], "duplicate_rows": ["count"],
         "stuck_sensor": ["column", "start_date", "end_date"], "target_typos": ["count"],
         "spelling_variants": ["column", "true_levels"]}


@pytest.fixture(scope="module")
def form():
    return yaml.safe_load(FORM.read_text(encoding="utf-8"))


def test_every_kind_is_answered_with_a_boolean(form):
    for kind in KINDS:
        assert isinstance(form["data_issues"][kind]["present"], bool), kind


def test_details_filled_when_present_and_null_when_absent(form):
    for kind, keys in KINDS.items():
        entry = form["data_issues"][kind]
        for k in keys:
            assert (entry[k] is not None) == entry["present"], f"{kind}.{k}"


def test_tracking_and_monitoring_are_complete(form):
    assert all(v is not None for v in form["tracking"].values())
    m = form["monitoring"]
    assert all(v is not None for v in m["psi"].values()) and all(v is not None for v in m["mae_by_group"].values())
    for k in ("most_drifted_feature", "worst_served_group", "mae_v1_on_check", "mae_v2_on_check", "decision"):
        assert m[k] is not None, k
    assert m["decision"] in ("promote", "keep")


def test_most_drifted_and_worst_group_agree_with_the_numbers(form):
    m = form["monitoring"]
    assert m["most_drifted_feature"] == max(m["psi"], key=m["psi"].get)
    assert m["worst_served_group"] == max(m["mae_by_group"], key=m["mae_by_group"].get)


def test_decision_follows_the_five_percent_rule(form):
    m = form["monitoring"]
    expected = "promote" if (m["mae_v1_on_check"] - m["mae_v2_on_check"]) / m["mae_v1_on_check"] >= 0.05 else "keep"
    assert m["decision"] == expected
