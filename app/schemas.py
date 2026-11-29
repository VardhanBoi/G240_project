"""Request/response schema. The client's two rules live HERE so a bad request gets 422
and never reaches the model."""
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fishcatch.categories import canonical
from fishcatch.config import load_params

_LEVELS = load_params()["data"]["categories"]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trip_hours: float = Field(..., ge=1.5, description="Client rule 2: below 1.5 h is a typing mistake")
    distance_from_shore_km: float = Field(..., ge=0, le=100, description="Client rule 1: above 100 km is impossible")
    crew: int = Field(..., ge=1)
    wave_height_m: float = Field(..., ge=0)
    water_temp_c: float = Field(..., ge=-5, le=50)
    net_length_m: float = Field(..., ge=0)
    boat: str
    harbour: str

    @field_validator("boat", "harbour")
    @classmethod
    def _known_level(cls, v, info):
        level = canonical(v, _LEVELS[info.field_name], cutoff=0.8)
        if level is None:
            raise ValueError(f"unknown {info.field_name}: {v!r}; expected one of {_LEVELS[info.field_name]}")
        return level


class PredictResponse(BaseModel):
    prediction: float
