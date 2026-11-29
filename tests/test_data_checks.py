import pandas as pd
import pytest

from fishcatch.config import load_params
from fishcatch.data_checks import run_all_checks
from helpers import make_bundle


@pytest.fixture(scope="module")
def report():
    train, later, holdout = make_bundle()
    return run_all_checks(train, later, holdout, load_params())


def test_leaking_column_found(report):
    assert report["leaking_column"]["present"]
    assert "ticket_weight_kg" in report["leaking_column"]["columns"]


def test_unit_mixup_found_with_exact_factor(report):
    items = report["unit_mixup"]["items"]
    hit = [i for i in items if i["column"] == "distance_from_shore_km" and i["group_value"] == "Lagoon"]
    assert hit and hit[0]["factor"] == 1000 and hit[0]["direction"] == "larger"


def test_sentinel_found(report):
    items = report["sentinel_value"]["items"]
    assert any(i["column"] == "water_temp_c" and i["value"] == -999 and i["count"] == 12 for i in items)


def test_duplicates_counted(report):
    assert report["duplicate_rows"]["count"] == 15


def test_stuck_sensor_dates(report):
    hit = [i for i in report["stuck_sensor"]["items"] if i["column"] == "wave_height_m"]
    assert hit and hit[0]["first_date"] >= "2026-03-03" and hit[0]["last_date"] <= "2026-03-28"


def test_target_typos(report):
    assert report["target_typos"]["present"] and report["target_typos"]["count"] == 8


def test_spelling_variants(report):
    it = report["spelling_variants"]["items"]
    assert it and it[0]["column"] == "boat" and it[0]["true_levels"] == 3


def test_clean_data_reports_nothing():
    from helpers import make_clean
    train = make_clean(500, "2026-01-01", 181, 5)
    later = make_clean(300, "2026-07-01", 62, 6)
    holdout = make_clean(250, "2026-09-01", 30, 7, with_target=False)
    r = run_all_checks(train, later, holdout, load_params())
    for k in ("leaking_column", "unit_mixup", "sentinel_value", "duplicate_rows",
              "stuck_sensor", "target_typos", "spelling_variants"):
        assert not r[k]["present"], k
