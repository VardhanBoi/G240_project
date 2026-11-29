import pytest
from pydantic import ValidationError

from app.schemas import PredictRequest
from fishcatch.predictor import FEATURES, to_frame

FIELDS = {"trip_hours", "distance_from_shore_km", "crew", "wave_height_m",
          "water_temp_c", "net_length_m", "boat", "harbour"}


def test_schema_has_exactly_the_client_fields():
    assert set(PredictRequest.model_fields) == FIELDS


def test_client_rules_are_in_the_schema_metadata():
    f = PredictRequest.model_fields
    assert any(getattr(m, "le", None) == 100 for m in f["distance_from_shore_km"].metadata)
    assert any(getattr(m, "ge", None) == 1.5 for m in f["trip_hours"].metadata)


@pytest.mark.parametrize("field,bad", [("crew", 0), ("wave_height_m", -1), ("net_length_m", -5),
                                       ("water_temp_c", 99), ("trip_hours", "abc")])
def test_other_bad_values_fail_validation(good, field, bad):
    with pytest.raises(ValidationError):
        PredictRequest(**{**good, field: bad})


def test_categories_are_canonicalised(good):
    req = PredictRequest(**{**good, "boat": "Motorised ", "harbour": "SOUTH JETTY"})
    assert (req.boat, req.harbour) == ("motorised", "South Jetty")


def test_to_frame_has_model_columns_in_order(good):
    assert list(to_frame(good).columns) == FEATURES
